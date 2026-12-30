"""Convert ordered V4 track intersections into one measurement per fired tube."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["ev_id", "tube_class_id"]
HIT_ORDER = ["ev_id", "station", "tube_class_id"]
MEASUREMENTS = [*KEY, "station", "plane", "wireid", "local_tube_id", "x0", "y0", "z0", "dr"]


def merge_hits(frame):
    """Return station-ordered hits and the final hit position of each crossing."""
    groups = frame.groupby(KEY, sort=False)
    index = groups.ngroup().to_numpy()
    first = ~frame.duplicated(KEY).to_numpy()
    hits = frame.loc[first, MEASUREMENTS].reset_index(drop=True)
    # A closer crossing only updates the measurement of the existing tube.
    hits["dr"] = groups.dr.min().to_numpy()
    hits["tr_ids"] = frame.tr_id.to_numpy()[first].astype(str)
    duplicate = frame.duplicated(KEY, keep=False).to_numpy()
    if duplicate.any():
        shared = frame.loc[duplicate, "tr_id"].astype(str)
        owners = shared.groupby(index[duplicate], sort=False).agg(",".join)
        hits.loc[owners.index, "tr_ids"] = owners
    hits.sort_values(HIT_ORDER, inplace=True)
    # The group numbers still refer to first-seen order. Invert the permutation
    # so every crossing, including later owners, points to the sorted hit.
    positions = np.empty(len(hits), dtype=np.int64)
    positions[hits.index.to_numpy()] = np.arange(len(hits))
    return hits.reset_index(drop=True), positions[index]


def truth_rows(event):
    """Map truth IDs to positional rows. Shared hits participate in each track."""
    rows = {}
    if "tr_ids" in event:
        owners = (map(int, str(value).split(",")) for value in event.tr_ids)
    else:
        owners = ((int(value),) for value in event.tr_id)
    for row, tracks in enumerate(owners):
        for track in tracks:
            if track >= 0:
                rows.setdefault(track, []).append(row)
    return rows


def convert(data, output, chunk_size=250_000):
    if data.resolve() == output.resolve():
        raise ValueError("Keep the original track intersections in a separate file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    carry = None
    total = 0
    with pd.read_csv(data, sep="\t", chunksize=chunk_size,
                     usecols=[*MEASUREMENTS, "tr_id"]) as source, output.open(
                         "w", encoding="utf-8", newline="") as stream:
        for chunk in source:
            if carry is not None:
                chunk = pd.concat([carry, chunk], ignore_index=True)
            events = chunk.ev_id.to_numpy()
            if not len(events):
                continue
            if np.any(events[1:] < events[:-1]):
                raise ValueError("Expected increasing ev_id order.")
            end = np.searchsorted(events, events[-1])
            carry = chunk.iloc[end:].copy()
            if end:
                hits, _ = merge_hits(chunk.iloc[:end])
                hits.to_csv(stream, sep="\t", index=False, header=total == 0)
                total += len(hits)
        if carry is None:
            raise ValueError("No intersections found.")
        hits, _ = merge_hits(carry)
        hits.to_csv(stream, sep="\t", index=False, header=total == 0)
        total += len(hits)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print("Measured hits:", convert(args.data, args.output))
