"""Compare row scoring, tube rescoring and inference on averaged V4 measurements."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_event_tracks import metrics
from scripts.shared_hits import MEASUREMENTS, merge_hits
from scripts.sweep_event_thresholds import predict_paths, truth_paths
from src.tracknet.event_training import EventTrackNETModule


def exact_counts(truth, candidates):
    """Compare multisets of global hit sequences, with -1 after termination."""
    keys, group = np.unique(np.concatenate([truth, candidates]), axis=0, return_inverse=True)
    group = group.ravel()
    left = np.bincount(group[:len(truth)], minlength=len(keys))
    right = np.bincount(group[len(truth):], minlength=len(keys))
    return metrics(len(truth), len(candidates), np.minimum(left, right).sum())


def selected(paths, scores, threshold):
    return np.where(scores >= threshold, paths, -1)[scores[:, 4] >= threshold]


def context_recall(tubes, predictions, shared, hit_events):
    """Split by truth sharing, keeping unchanged tracks in affected events separate."""
    affected = np.isin(hit_events[tubes[:, 0]], hit_events[shared])
    direct = np.r_[shared, False][tubes].any(1)
    groups = {"clean_event": ~affected, "only_neighbors": affected & ~direct, "shared": direct}
    # Reuse the one-to-one assignment across groups. Equal hit sequences
    # always belong to the same group, including identical truth tracks.
    all_paths = [tubes, *predictions.values()]
    keys, inverse = np.unique(np.concatenate(all_paths), axis=0, return_inverse=True)
    labels = np.split(inverse.ravel(), np.cumsum(list(map(len, all_paths)))[:-1])
    truth = np.bincount(labels[0], minlength=len(keys))
    output = {name: {"truth": int(mask.sum())} for name, mask in groups.items()}
    for name, rows in zip(predictions, labels[1:]):
        matches = np.minimum(truth, np.bincount(rows, minlength=len(keys)))
        for group, mask in groups.items():
            output[group][name] = int(matches[np.unique(labels[0][mask])].sum())
    return output


def analyze(hits, truth, paths, scores, threshold):
    # Each eligible truth track sees the one prediction from its first tube.
    # For shared starts assign that prediction to the longest matching prefix,
    # preferring a full match. Other tracks lack a separate starting hypothesis.
    index = np.searchsorted(paths[:, 0], truth[:, 0])
    predicted = np.where(scores[index] >= threshold, paths[index], -1)
    prefix = ((truth == predicted) & (truth >= 0)).cumprod(1).sum(1)
    length = (truth >= 0).sum(1)
    end = (predicted >= 0).sum(1)
    exact = (prefix == length) & (length == end)
    order = np.lexsort((-prefix, ~exact, index))
    chosen = order[np.r_[True, np.diff(index[order]) != 0]]
    active = np.zeros(len(truth), dtype=bool)
    active[chosen] = True
    early = active & (prefix < length)
    errors = dict(wrong_tube=early & (end > prefix), stopped=early & (end == prefix),
                  extended=active & (prefix == length) & (end > length))
    missed = {key: int(value.sum()) for key, value in errors.items()}
    missed["shared_start"] = int((~active).sum())
    stages = {key: np.bincount(prefix[value], minlength=8)[1:].tolist()
              for key, value in errors.items()}
    assert len(truth) == sum(missed.values()) + int((active & exact).sum())
    examples = {}
    for key, mask in {"wrong_tube": errors["wrong_tube"] & (prefix == 1) & (end == 8),
                      "stopped": errors["stopped"] & (end >= 5),
                      "extended": errors["extended"], "exact": active & exact,
                      "event101": (hits.ev_id.to_numpy()[truth[:, 0]] == 101) &
                                  (hits.tr_ids.to_numpy()[truth[:, 0]] == "2")}.items():
        choices = np.flatnonzero(mask)
        if not len(choices):
            continue
        i = choices[0]
        def describe(rows):
            return hits.iloc[rows[rows >= 0]][["station", "local_tube_id", "tr_ids", "dr"]].to_dict("records")
        examples[key] = dict(event=int(hits.ev_id.iloc[truth[i, 0]]),
                             truth=describe(truth[i]), prediction=describe(predicted[i]),
                             cumulative_min=scores[index[i]].tolist())
    return dict(missed=missed, first_error_by_station=stages, examples=examples)


def compare(model, frame, batch_size, device, threshold):
    hits, mapping = merge_hits(frame)
    multiplicity = np.bincount(mapping)
    shared = multiplicity > 1
    truth = truth_paths(frame)
    if not np.array_equal(truth >= 0, np.arange(8) < (truth >= 0).sum(1)[:, None]):
        raise ValueError("Requires contiguous V4 tracks from station 1.")
    eligible = truth[(truth >= 0).sum(1) >= 5]
    lookup = np.r_[mapping, -1]
    tubes = lookup[eligible]
    report = dict(events=int(frame.ev_id.nunique()), tracks=len(truth), crossings=len(frame),
                  hits=len(hits), shared_hits=int(shared.sum()), max_owners=int(multiplicity.max()),
                  affected_events=int(hits.ev_id[shared].nunique()),
                  shared_first=int((shared & (hits.station == 1)).sum()),
                  affected_truth=int(np.r_[shared, False][tubes].any(1).sum()),
                  threshold=threshold)
    original, raw_scores = predict_paths(model, frame, batch_size, device)
    old = selected(original, raw_scores, threshold)
    report["original"] = exact_counts(eligible, old)
    report["rescored"] = exact_counts(tubes, lookup[old])
    # Diagnostic control only. Change dr while preserving row multiplicities.
    averaged = frame.assign(dr=hits.dr.to_numpy()[mapping])
    repeated, repeated_scores = predict_paths(model, averaged, batch_size, device)
    same_dr = lookup[selected(repeated, repeated_scores, threshold)]
    report["mean_dr_only"] = exact_counts(tubes, same_dr)
    paths, scores = predict_paths(model, hits, batch_size, device)
    merged = selected(paths, scores, threshold)
    report["merged"] = exact_counts(tubes, merged)
    report["by_context"] = context_recall(
        tubes, dict(rescored=lookup[old], mean_dr_only=same_dr, merged=merged),
        shared, hits.ev_id.to_numpy())
    report["merged_at_half"] = exact_counts(tubes, selected(paths, scores, .5))
    report.update(analyze(hits, tubes, paths, scores, threshold))
    assert sum(report["missed"].values()) == len(tubes) - report["merged"]["matched"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--threshold", default=.158, type=float)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model = EventTrackNETModule.load_from_checkpoint(args.checkpoint, map_location="cpu")
    frame = pd.read_csv(args.data, sep="\t", usecols=[*MEASUREMENTS, "tr_id"])
    report = compare(model.to(args.device).eval(), frame, args.batch_size, args.device, args.threshold)
    report.update(checkpoint=str(args.checkpoint), data=str(args.data))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
