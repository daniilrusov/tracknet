#!/usr/bin/env python
"""Score tube and/or attention checkpoints on the same DriftSim V3/V4 events.

An exact match requires the same hit rows as a truth track. Precision and
efficiency divide exact matches by the number of candidates and truth tracks,
respectively. Only tracks with at least --min-hits enter the metrics.
Latency covers one inference call, including seed construction and branching.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from itertools import chain, islice
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_straw_checkpoint import GEOMETRY_INPUT_COLUMNS, iter_complete_events, load_model
from scripts.shared_hits import truth_rows
from src.tracknet.event_inference import EventTrackNETInference
from src.tracknet.inference import StrawTrackNETInference
from src.tracknet.straw_geometry import V3_TUBE_COUNTS


def score_event(
    event: pd.DataFrame, candidates: list[list[int]], min_hits: int,
) -> tuple[int, int, int]:
    truth = [tuple(rows) for rows in truth_rows(event).values() if len(rows) >= min_hits]
    selected = [tuple(sorted(path)) for path in candidates if len(path) >= min_hits]
    matched = (Counter(truth) & Counter(selected)).values()
    return len(truth), len(selected), sum(matched)


@dataclass
class Run:
    infer: StrawTrackNETInference | EventTrackNETInference
    checkpoint: Path
    latencies: list[float] = field(default_factory=list)
    candidates: int = 0
    truth: int = 0
    scored: int = 0
    matched: int = 0

    def measure(self, event, device, min_hits):
        start = perf_counter()
        paths = self.infer(event)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.latencies.append(perf_counter() - start)
        truth, scored, matched = score_event(event, paths, min_hits)
        self.candidates += len(paths)
        self.truth += truth
        self.scored += scored
        self.matched += matched

    def report(self, args, hits, warmup_events):
        elapsed = sum(self.latencies)
        p50, p95, p99 = np.percentile(np.asarray(self.latencies) * 1000, [50, 95, 99]).tolist()
        recall = self.matched / self.truth if self.truth else None
        precision = self.matched / self.scored if self.scored else None
        support = self.truth + self.scored
        if isinstance(self.infer, EventTrackNETInference):
            settings = {"model": "attention", "threshold": self.infer.threshold}
        else:
            settings = {"model": "tube", "top_k": self.infer.top_k, "batch_size": self.infer.batch_size}
        return {
            **settings,
            "data": str(args.data),
            "checkpoint": str(self.checkpoint),
            "device": str(args.device),
            "min_hits": args.min_hits,
            "events": len(self.latencies),
            "hits": hits,
            "metrics": {
                "truth_tracks": self.truth,
                "all_candidates": self.candidates,
                "scored_candidates": self.scored,
                "exact_matches": self.matched,
                "false_positives": self.scored - self.matched,
                "false_negatives": self.truth - self.matched,
                "track_efficiency": recall,
                "track_recall": recall,
                "track_precision": precision,
                "fake_rate": 1 - precision if precision is not None else None,
                "track_f1": 2 * self.matched / support if support else None,
            },
            "timing": {
                "warmup_events": warmup_events,
                "inference_seconds": elapsed,
                "events_per_second": len(self.latencies) / elapsed,
                "latency_ms": {"mean": elapsed * 1000 / len(self.latencies),
                               "p50": p50, "p95": p95, "p99": p99},
            },
        }


def benchmark(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use a CPU or CUDA device for this benchmark.")

    required = {*GEOMETRY_INPUT_COLUMNS, "ev_id"}
    if args.checkpoint:
        required.add("tube_class_id")
    columns = pd.read_csv(args.data, sep="\t", nrows=0).columns
    if "tr_ids" not in columns:
        required.add("tr_id")
    missing = required.difference(columns)
    if missing:
        raise ValueError(f"Test TSV is missing columns: {', '.join(sorted(missing))}.")

    runs = {}
    if args.checkpoint:
        model, _ = load_model(args.checkpoint, device)
        if model.input_features != len(GEOMETRY_INPUT_COLUMNS):
            raise ValueError("Event inference requires a checkpoint with V3 hit inputs.")
        baseline = StrawTrackNETInference(
            model, batch_size=args.batch_size, top_k=getattr(args, "top_k", 10), min_hits=args.min_hits
        )
        runs["tube"] = Run(baseline, args.checkpoint)
    if getattr(args, "attention_checkpoint", None):
        from src.tracknet.event_training import EventTrackNETModule

        attention = EventTrackNETModule.load_from_checkpoint(args.attention_checkpoint, map_location="cpu")
        selector = EventTrackNETInference(
            attention.to(device), threshold=args.threshold, min_hits=args.min_hits
        )
        runs["attention"] = Run(selector, args.attention_checkpoint)
    if not runs:
        raise ValueError("Provide at least one checkpoint.")
    hits = events_seen = 0
    with closing(iter_complete_events(args.data, args.chunk_size, "v3")) as events:
        selected = islice(events, args.max_events)
        warmup = list(islice(selected, args.warmup_events))
        for _, event in warmup:
            for run in runs.values():
                run.infer(event)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for event_id, event in tqdm(chain(warmup, selected), desc="Evaluating events", unit="event"):
            if args.checkpoint and not event["tube_class_id"].between(0, model.num_tubes - 1).all():
                raise ValueError(f"Event {event_id} has a tube_class_id outside the model's class range.")
            for run in runs.values():
                run.measure(event, device, args.min_hits)
            hits += len(event)
            events_seen += 1

    if not events_seen:
        raise ValueError("Test TSV contains no events.")
    reports = {name: run.report(args, hits, len(warmup)) for name, run in runs.items()}
    if len(reports) == 1:
        return next(iter(reports.values()))
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="V3 output.tsv grouped by ev_id.")
    parser.add_argument("--checkpoint", type=Path, help="Trusted tube Lightning checkpoint.")
    parser.add_argument("--attention-checkpoint", type=Path, help="Trusted EventTrackNETModule checkpoint.")
    parser.add_argument("--threshold", type=float, help="Attention hit threshold (default from checkpoint).")
    parser.add_argument("--top-k", type=int, default=10, help="Global tube choices per prefix.")
    parser.add_argument("--output", type=Path, help="Also save the JSON report to this file.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=512, help="Candidates per model batch.")
    parser.add_argument("--chunk-size", type=int, default=1_000_000, help="TSV rows per read chunk.")
    parser.add_argument("--min-hits", type=int, default=5, help="Minimum length for truth and candidates.")
    parser.add_argument("--max-events", type=int, help="Limit the number of measured events.")
    parser.add_argument("--warmup-events", type=int, default=5, help="Run these events once before timing.")
    args = parser.parse_args()
    if not args.checkpoint and not args.attention_checkpoint:
        parser.error("Provide --checkpoint, --attention-checkpoint or both.")
    if args.threshold is not None and (not args.attention_checkpoint or not 0 < args.threshold < 1):
        parser.error("--threshold requires --attention-checkpoint and a value strictly between 0 and 1.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if args.batch_size < 1 or args.chunk_size < 1:
        parser.error("--batch-size and --chunk-size must be positive.")
    if args.max_events is not None and args.max_events < 1:
        parser.error("--max-events must be positive.")
    if args.warmup_events < 0:
        parser.error("--warmup-events must be non-negative.")
    if not 2 <= args.min_hits <= len(V3_TUBE_COUNTS):
        parser.error(f"--min-hits must be between 2 and {len(V3_TUBE_COUNTS)}.")

    report = json.dumps(benchmark(args), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
