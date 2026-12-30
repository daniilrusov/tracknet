"""Count coincident V4 tube crossings by event, track and station."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.preprocess_drift_sim import is_validation_event


def count(frame):
    if frame.empty:
        return Counter()
    fired = frame.groupby(["ev_id", "tube_class_id"], sort=False)
    owners = fired.tr_id.transform("size").to_numpy()
    first = ~frame.duplicated(["ev_id", "tube_class_id"]).to_numpy()
    common = owners > 1
    if frame.loc[common].duplicated(["ev_id", "tube_class_id", "tr_id"]).any():
        raise ValueError("Duplicate crossing by the same track.")
    tracks = frame.assign(common=common).groupby(["ev_id", "tr_id"], sort=False).common
    shared = tracks.sum().to_numpy()
    eligible = tracks.size().to_numpy() >= 5
    result = Counter(events=frame.ev_id.nunique(), affected_events=frame.ev_id[common].nunique(),
                     crossings=len(frame), hits=first.sum(), shared_hits=(first & common).sum(),
                     tracks=len(shared), affected_tracks=(shared > 0).sum(),
                     eligible=eligible.sum(), affected_eligible=(eligible & (shared > 0)).sum())
    for n, number in enumerate(np.bincount(owners[first])):
        if number:
            result[f"owners_{n}"] = number
    for n, number in enumerate(np.bincount(shared)):
        if number:
            result[f"shared_per_track_{n}"] = number
    for s, number in enumerate(np.bincount(frame.station[first & common])):
        if number:
            result[f"station_{s}"] = number
    return result


def summarize(path, split=False, chunk_size=500_000):
    groups = {"all": Counter()}
    if split:
        groups.update(train=Counter(), validation=Counter())

    def add(frame):
        if not split:
            groups["all"].update(count(frame))
        else:
            val = [e for e in frame.ev_id.unique() if is_validation_event(int(e), .1, 42)]
            mask = frame.ev_id.isin(val)
            for key, part in (("train", frame[~mask]), ("validation", frame[mask])):
                stats = count(part)
                groups[key].update(stats)
                groups["all"].update(stats)

    carry = None
    with pd.read_csv(path, sep="\t", usecols=["ev_id", "tr_id", "station", "tube_class_id"],
                     chunksize=chunk_size) as reader:
        for block in reader:
            frame = pd.concat([carry, block], ignore_index=True)
            if frame.empty:
                continue
            if not frame.ev_id.is_monotonic_increasing:
                raise ValueError("Expected sorted event IDs.")
            end = frame.ev_id.searchsorted(frame.ev_id.iloc[-1])
            add(frame.iloc[:end])
            carry = frame.iloc[end:].copy()
        if carry is not None:
            add(carry)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    report = {"test": summarize(args.test)["all"], **summarize(args.train, split=True)}
    print(json.dumps(report, default=int, indent=2))
