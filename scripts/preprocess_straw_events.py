"""Build a separate event cache from one DriftSim V4 TSV ordered by ev_id."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.preprocess_drift_sim import is_validation_event, iter_complete_events
from scripts.shared_hits import truth_rows
from src.tracknet.data.events import EVENT_FORMAT, HIT_COLUMNS


def encode_event(event):
    hits = torch.from_numpy(event[HIT_COLUMNS].to_numpy(dtype=np.float32, copy=True))
    stations = hits[:, 4]
    if not torch.isfinite(hits).all() or not ((stations == stations.round())
                                              & (stations >= 1) & (stations <= 8)).all():
        raise ValueError("Expected finite measurements and integer station numbers 1..8.")
    # Keep every hit as context, including tracks missing the first station.
    # Only the supervised histories use truth IDs. Row numbers are event-local.
    station_list = stations.tolist()
    rows = truth_rows(event)
    if "tr_ids" in event:
        owners = [list(map(int, str(v).split(","))) for v in event.tr_ids]
        width = max(map(len, owners))
        ids = torch.tensor([v + [-1] * (width - len(v)) for v in owners])
    else:
        ids = torch.from_numpy(event["tr_id"].to_numpy(dtype=np.int64, copy=True))
    tracks = [path for path in rows.values() if any(station_list[i] == 1 for i in path)]
    tracks.extend([i] for i in range(len(event)) if station_list[i] == 1
                  and (ids[i] < 0).all())
    tracks.sort(key=lambda path: next(i for i in path if station_list[i] == 1))
    if not tracks or not (stations > 1).any():
        return None
    paths = torch.full((len(tracks), 8), -1, dtype=torch.long)
    for a, path in enumerate(tracks):
        ordered = sorted(path, key=station_list.__getitem__)
        if len({station_list[i] for i in ordered}) != len(ordered):
            raise ValueError("Expected at most one hit per station for each simulated track.")
        paths[a, :len(ordered)] = torch.tensor(ordered)
    return hits, ids, paths


def preprocess(data: Path, output: Path, *, shard_size=8192, chunk_size=250_000,
               validation_split=0.1, split_seed=42):
    if min(shard_size, chunk_size) < 1 or not 0 < validation_split < 1:
        raise ValueError("Use positive sizes and a validation fraction strictly between 0 and 1.")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty event cache directory: {output}")
    pending = {"train": [], "validation": []}
    counts, shards = Counter(), Counter()
    skipped = 0
    for split in pending:
        (output / split).mkdir()

    def flush(split):
        if not pending[split]:
            return
        events, hits, ids, paths = zip(*pending[split])
        if ids[0].ndim == 2:
            width = max(t.size(1) for t in ids)
            ids = [torch.nn.functional.pad(t, (0, width - t.size(1)), value=-1) for t in ids]
        batch = {
            "event_ids": torch.tensor(events, dtype=torch.long),
            "hits": pad_sequence(hits, batch_first=True),
            "track_ids": pad_sequence(ids, batch_first=True, padding_value=-1),
            "paths": pad_sequence(paths, batch_first=True, padding_value=-1),
        }
        torch.save(batch, output / split / f"shard_{shards[split]:06d}.pt")
        shards[split] += 1
        pending[split].clear()

    previous = None
    for event_id, event in tqdm(iter_complete_events(data, chunk_size, "header"), unit="event"):
        event_id = int(event_id)
        if previous is not None and event_id <= previous:
            raise ValueError("Input TSV must be grouped in increasing ev_id order.")
        previous = event_id
        encoded = encode_event(event)
        if encoded is None:
            skipped += 1
            continue
        split = "validation" if is_validation_event(event_id, validation_split, split_seed) else "train"
        pending[split].append((event_id, *encoded))
        counts[split] += 1
        if len(pending[split]) == shard_size:
            flush(split)
    for split in pending:
        if not counts[split]:
            raise ValueError(f"Empty {split} split. Check the sample size and first-station hits.")
        flush(split)
    metadata = dict(format=EVENT_FORMAT, input_columns=HIT_COLUMNS, source=str(data),
                    validation_split=validation_split, split_seed=split_seed,
                    events=dict(counts), shards=dict(shards), skipped=skipped)
    torch.save(metadata, output / "metadata.pt")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=8192)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    print(preprocess(**vars(parser.parse_args())))
