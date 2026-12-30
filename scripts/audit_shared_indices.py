"""Check shared measurements and predictions against independent physical tube keys."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.sweep_event_thresholds import predict_paths
from src.tracknet.data.events import HIT_COLUMNS
from src.tracknet.event_inference import EventTrackNETInference
from src.tracknet.event_training import EventTrackNETModule


def validate(raw, hits):
    """Resolve the stored measurement file by physical key, ignoring its row order."""
    keys = ["ev_id", "tube_class_id"]
    keyed = hits.set_index(keys, verify_integrity=True)
    indices = keyed.index.get_indexer(pd.MultiIndex.from_frame(raw[keys]))
    assert (indices >= 0).all() and len(np.unique(indices)) == len(hits)
    for col in ("station", "x0", "y0", "z0"):
        np.testing.assert_allclose(raw[col], hits[col].to_numpy()[indices], rtol=0, atol=1e-10)
    n = np.bincount(indices)
    minima = np.full(len(hits), np.inf)
    np.minimum.at(minima, indices, raw.dr.to_numpy())
    np.testing.assert_allclose(minima, hits.dr, rtol=0, atol=1e-10)
    single = n[indices] == 1
    owners = hits.tr_ids.astype(str).to_numpy()
    np.testing.assert_array_equal(owners[indices[single]].astype(int), raw.tr_id.to_numpy()[single])
    for row, tracks in raw.tr_id[~single].groupby(indices[~single]):
        assert sorted(map(int, owners[row].split(","))) == sorted(tracks.tolist())
    return indices, n


def tube_predictions(model, frame, threshold, device):
    rows, scores = predict_paths(model, frame, 256, device)
    ok = scores >= threshold
    event = frame.ev_id.to_numpy()[rows]
    assert np.all(~ok | (event == event[:, :1]))
    assert np.all(~ok | (frame.station.to_numpy()[rows] == np.arange(1, 9)))
    tubes = np.where(ok, frame.tube_class_id.to_numpy()[rows], -1)
    return pd.DataFrame(tubes, index=pd.MultiIndex.from_arrays([event[:, 0], tubes[:, 0]]))


@torch.inference_mode()
def trace(model, frame, target, device):
    """Record model scores for the same physical hits given the same true prefix."""
    ordered = frame.reset_index(drop=True)
    features = torch.as_tensor(ordered[HIT_COLUMNS].to_numpy(np.float32), device=device)
    local, memory = model.encode_event(features[None])
    lookup = {tube: i for i, tube in enumerate(ordered.tube_class_id)}
    path = [lookup[t] for t in target if t >= 0]
    state, _ = model.backbone.rnn(local[:, path])
    start = model.selector.start_tracks(memory, torch.tensor([[path[0]]], device=device))
    logits = torch.cat([start, model.selector(memory, state[:, 1:-1])], dim=1)
    return [float(logits[0, i, row].sigmoid()) for i, row in enumerate(path[1:])]


def audit(model, raw, hits, threshold, device, samples=100):
    indices, n = validate(raw, hits)
    excess = hits.assign(extra=n-1).groupby("ev_id").extra.sum()
    events = excess[excess == 1].index
    mask = raw.ev_id.isin(events).to_numpy()
    shared = n[indices[mask]] > 1
    raw = raw[mask].reset_index(drop=True)
    min_dr = raw.assign(dr=hits.dr.to_numpy()[indices[mask]])
    hits = hits[hits.ev_id.isin(events)].reset_index(drop=True)
    # Only untouched tracks. Their anchors are unique, even when two other
    # tracks in the event share their first hit.
    grouped = raw.assign(shared=shared).groupby(["ev_id", "tr_id"], sort=False)
    keep = (grouped.size() >= 5) & ~grouped.shared.any()
    target = raw.pivot(index=["ev_id", "tr_id"], columns="station", values="tube_class_id")
    target = target.reindex(columns=range(1, 9)).fillna(-1).astype(int).loc[keep[keep].index]
    anchor = pd.MultiIndex.from_arrays([target.index.get_level_values(0), target[1]])
    assert anchor.is_unique
    by_event = target.groupby(level=0).indices
    masked = min_dr.copy()
    masked.loc[raw.duplicated(["ev_id", "tube_class_id"]), HIT_COLUMNS] = 0
    shuffled = hits.sample(frac=1, random_state=42).sort_values("ev_id", kind="stable")
    variants = dict(original=raw, min_dr=min_dr, masked=masked, merged=hits, shuffled=shuffled)
    result = dict(single_pair_events=len(events), neighbors=len(target), threshold=threshold,
                  neighbor_events=int(target.index.get_level_values(0).nunique()))
    paths, correct = {}, {}
    for key, frame in variants.items():
        pred = tube_predictions(model, frame, threshold, device)
        pred = pred.loc[~pred.index.duplicated()]
        paths[key] = pred.loc[anchor].to_numpy()
        correct[key] = (paths[key] == target.to_numpy()).all(1)
        result[key] = int(correct[key].sum())
    for key in ("masked", "shuffled"):
        result[f"{key}_disagree"] = int((paths[key] != paths["merged"]).any(1).sum())
    lost = correct["original"] & ~correct["merged"]
    gained = ~correct["original"] & correct["merged"]
    result.update(lost=int(lost.sum()), gained=int(gained.sum()),
                  events_with_loss=int(target.index.get_level_values(0)[lost].nunique()))
    # Independent production inference, one event at a time, no padding or truth input.
    infer = EventTrackNETInference(model, threshold=threshold)
    for key in ("original", "merged"):
        checked = mismatch = 0
        for event, group in variants[key].groupby("ev_id", sort=False):
            if event not in by_event:
                continue
            tubes = group.tube_class_id.to_numpy()
            found = {tuple(tubes[path]) for path in infer(group[HIT_COLUMNS])}
            for row in paths[key][by_event[event]]:
                path = tuple(row[row >= 0])
                actual = {p for p in found if p[0] == row[0]}
                mismatch += actual != ({path} if len(path) >= 5 else set())
                checked += 1
            if checked >= samples:
                break
        result[f"{key}_single"] = dict(checked=checked, mismatch=mismatch)
    if lost.any():
        i = np.flatnonzero(lost)[0]
        event, track = target.index[i]
        example = dict(event=int(event), track=int(track), truth=target.iloc[i].tolist())
        example["coincidence"] = hits.loc[(hits.ev_id == event) &
            hits.tr_ids.astype(str).str.contains(","), ["station", "tube_class_id", "tr_ids", "dr"]].to_dict("records")
        for key, frame in variants.items():
            group = frame[frame.ev_id == event]
            example[key] = dict(tubes=paths[key][i].tolist(),
                                true_p=trace(model, group, example["truth"], device))
        result["example"] = example
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=.158)
    args = parser.parse_args()
    model = EventTrackNETModule.load_from_checkpoint(args.checkpoint, map_location="cpu")
    cols = ["ev_id", "tube_class_id", *HIT_COLUMNS]
    raw = pd.read_csv(args.raw, sep="\t", usecols=[*cols, "tr_id"])
    hits = pd.read_csv(args.hits, sep="\t", usecols=[*cols, "tr_ids"])
    result = audit(model.to(args.device).eval(), raw, hits, args.threshold, args.device)
    print(json.dumps(result, indent=2))
