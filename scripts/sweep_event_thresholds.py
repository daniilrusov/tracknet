"""Track-level PR sweep for greedy, independent single-anchor attention paths."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracknet.data.events import HIT_COLUMNS, StrawEventsDataset
from src.tracknet.event_training import EventTrackNETModule
from src.tracknet.straw_geometry import V3_TUBE_COUNTS


@torch.inference_mode()
def rollout(model, hits, anchors):
    """Return row indices and step probabilities [B,A,8], before thresholding.

    A threshold only stops a path. Until then its sequence of argmax choices
    is independent of the threshold and of all other active candidates.
    """
    local, memory = model.encode_event(hits)
    scores = model.selector.start_tracks(memory, anchors)
    rows = [anchors.clamp_min(0)]
    probs = [(anchors >= 0).float()]
    batch = torch.arange(len(hits), device=hits.device)[:, None]
    state = None
    for station in range(2, len(V3_TUBE_COUNTS) + 1):
        mask = hits[:, None, :, 4] == station
        best, row = scores.masked_fill(~mask, -torch.inf).max(-1)
        probs.append(best.float().sigmoid())
        rows.append(row)
        if station == len(V3_TUBE_COUNTS):
            break
        current = local[batch, row]
        if state is None:
            inputs = torch.stack([local[batch, rows[0]], current], dim=2)
        else:
            inputs = current.unsqueeze(2)
        hidden, state = model.backbone.rnn(inputs.flatten(0, 1), state)
        scores = model.selector(memory, hidden[:, -1].unflatten(0, anchors.shape))
    return torch.stack(rows, -1).cpu().numpy(), torch.stack(probs, -1).cpu().numpy()


def count_thresholds(ids, rows, probs, thresholds, min_hits):
    """Count surviving candidates and exact matches for every threshold.

    A track of length L matches only when we reach its last true hit AND
    do not append a spurious hit at L+1. Distinct anchors imply unique paths.
    """
    bottleneck = np.minimum.accumulate(probs, axis=-1)
    selected = ids[np.arange(len(ids))[:, None, None], rows]
    anchor = selected[..., 0]
    length = (ids[:, None, :] == anchor[..., None]).sum(-1)
    same_track = (selected == anchor[..., None]).cumprod(-1).sum(-1)
    possible = (anchor >= 0) & (length >= min_hits) & (same_track >= length)
    return threshold_counts(bottleneck, bottleneck[possible], length[possible], thresholds, min_hits)


def threshold_counts(bottleneck, matched, lengths, thresholds, min_hits):
    # A missing station has score zero. A sentinel also stops every path at 8.
    scores = np.pad(matched, ((0, 0), (0, 1)))
    last = lengths - 1
    index = np.arange(len(last))

    def survivors(values):
        return values.size - np.searchsorted(np.sort(values.ravel()), thresholds, side="left")

    candidates = survivors(bottleneck[..., min_hits - 1])
    matches = survivors(scores[index, last]) - survivors(scores[index, last + 1])
    return candidates, matches


def truth_paths(frame):
    """Global hit rows indexed by track and station, including shared measurements."""
    if "tr_ids" in frame:
        owners = frame.tr_ids.astype(str)
        shared = owners.str.contains(",").to_numpy()
        multiple = owners.reset_index(drop=True)[shared].str.split(",").explode()
        index = np.r_[np.flatnonzero(~shared), multiple.index.to_numpy(dtype=np.int64)]
        ids = np.r_[owners[~shared].to_numpy(dtype=np.int64), multiple.to_numpy(dtype=np.int64)]
    else:
        index = np.arange(len(frame))
        ids = frame.tr_id.to_numpy(dtype=np.int64)
    valid = ids >= 0
    index = index[valid]
    keys = pd.DataFrame({"event": frame.ev_id.to_numpy()[index], "track": ids[valid]})
    track = keys.groupby(["event", "track"], sort=False).ngroup().to_numpy(dtype=np.int64)
    station = frame.station.to_numpy(dtype=np.int64)[index]
    paths = np.full((track.max(initial=-1) + 1, 8), -1, dtype=np.int64)
    paths[track, station - 1] = index
    if (paths >= 0).sum() != len(index):
        raise ValueError("Expected at most one hit per station per track.")
    return paths


def predict_paths(model, frame, batch_size, device):
    """Return greedy choices in global row numbers, sorted by first hit."""
    event = frame.ev_id.to_numpy()
    if not len(event) or np.any(event[1:] < event[:-1]):
        raise ValueError("Expected nonempty test data in increasing ev_id order.")
    features = frame[HIT_COLUMNS].to_numpy(dtype=np.float32)
    offsets = np.r_[0, np.flatnonzero(event[1:] != event[:-1]) + 1, len(event)]
    paths, scores = [np.empty((0, 8), dtype=np.int64)], [np.empty((0, 8), dtype=np.float32)]
    for first in tqdm(range(0, len(offsets) - 1, batch_size), unit="batch"):
        bounds = offsets[first:first + batch_size + 1]
        lengths = np.diff(bounds)
        positions = np.arange(lengths.max())
        valid = positions < lengths[:, None]
        indices = np.where(valid, bounds[:-1, None] + positions, 0)
        x = features[indices]
        x[~valid] = 0
        starts = x[..., 4] == 1
        width = starts.sum(1).max()
        if not width:
            continue
        # Preserve input order so tied scores select the same hit as single-event inference.
        anchors = np.argsort(~starts, axis=1, kind="stable")[:, :width]
        anchors[np.arange(width) >= starts.sum(1)[:, None]] = -1
        rows, probs = rollout(model, torch.as_tensor(x, device=device),
                              torch.as_tensor(anchors, dtype=torch.long, device=device))
        b, a = np.where(anchors >= 0)
        paths.append(indices[b[:, None], rows[b, a]])
        scores.append(probs[b, a])
    return np.concatenate(paths), np.minimum.accumulate(np.concatenate(scores), axis=1)


def evaluate(model, frame, thresholds, batch_size, min_hits, device):
    paths = truth_paths(frame)
    paths = paths[(paths >= 0).sum(1) >= min_hits]
    truth = len(paths)
    if not truth:
        raise ValueError("No eligible truth tracks.")
    rows, scores = predict_paths(model, frame, batch_size, device)
    # One greedy prediction per anchor. Identical truth paths count separately
    # for recall but that prediction can match only one of them.
    paths = np.unique(paths[paths[:, 0] >= 0], axis=0)
    index = np.searchsorted(rows[:, 0], paths[:, 0])
    length = (paths >= 0).sum(1)
    possible = (rows[index] == paths).cumprod(1).sum(1) == length
    candidates, matches = threshold_counts(scores, scores[index[possible]], length[possible],
                                           thresholds.astype(np.float32), min_hits)
    return pd.DataFrame({
        "threshold": thresholds, "truth_tracks": truth, "candidates": candidates,
        "exact_matches": matches, "false_positives": candidates - matches,
        "false_negatives": truth - matches,
        "precision": matches / np.where(candidates, candidates, np.nan),
        "recall": matches / truth, "f1": 2 * matches / (truth + candidates),
    })


def validation_frame(cache):
    """Read only the measured inputs and labels, never the teacher-forced paths."""
    parts = []
    for batch in StrawEventsDataset(cache, 8192, split="validation"):
        hits = batch["hits"].numpy()
        valid = hits[..., 4] != 0
        part = pd.DataFrame(hits[valid], columns=HIT_COLUMNS)
        part["ev_id"] = np.repeat(batch["event_ids"].numpy(), valid.sum(axis=1))
        ids = batch["track_ids"].numpy()[valid]
        if ids.ndim == 2:
            part["tr_ids"] = [",".join(map(str, row[row >= 0])) or "-1" for row in ids]
        else:
            part["tr_id"] = ids
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--validation-cache", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--min-hits", type=int, choices=range(2, 9), default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = EventTrackNETModule.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.to(args.device).eval()
    if args.validation_cache:
        frame = validation_frame(args.validation_cache)
    else:
        keep = {"ev_id", "tr_id", "tr_ids", *HIT_COLUMNS}
        frame = pd.read_csv(args.data, sep="\t", usecols=keep.__contains__)
    thresholds = np.r_[1e-6, 1e-5, 1e-4, 0.0005, np.arange(1, 1000) / 1000]
    result = evaluate(model, frame, thresholds, args.batch_size, args.min_hits, args.device)
    result.to_csv(args.output_dir / "precision_recall.csv", index=False)
    summary = {
        "data": str((args.data or args.validation_cache / "validation").resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "events": int(frame.ev_id.nunique()), "hits": len(frame), "min_hits": args.min_hits,
        "thresholds": len(result), "batch_size": args.batch_size, "device": args.device,
    }
    for key, i in (("default", result.index[result.threshold == 0.5][0]),
                   ("max_f1", result.f1.idxmax()), ("max_recall", result.recall.idxmax())):
        summary[key] = json.loads(result.loc[[i]].to_json(orient="records"))[0]
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
