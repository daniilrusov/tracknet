"""Diagnose exact track errors on contiguous, noise-free DriftSim V4 events.

The ordinary greedy path and optional branches never see truth. A separate
teacher-forced pass measures ranking given a correct prefix for each station.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracknet.data.events import HIT_COLUMNS
from src.tracknet.event_training import EventTrackNETModule


STATIONS = np.arange(1, 9)


def decode(model, local, memory, anchors, start, station, choice):
    """Take the specified rank on station 2, then top-1 everywhere else."""
    b = torch.arange(len(local), device=local.device)[:, None]
    selected = [anchors.clamp_min(0)]
    scores = [start]
    state = None
    for step in range(2, 9):
        masked = scores[-1].masked_fill(station[:, None] != step, -torch.inf)
        if step == 2 and choice > 1:
            order = masked.argsort(descending=True, stable=True)
            row = order[..., choice - 1]
        else:
            row = masked.argmax(-1)
        selected.append(row)
        if step == 8:
            break
        new = local[b, row]
        inputs = (torch.stack([local[b, selected[0]], new], 2) if state is None
                  else new.unsqueeze(2))
        hidden, state = model.backbone.rnn(inputs.flatten(0, 1), state)
        scores.append(model.selector(memory, hidden[:, -1].unflatten(0, anchors.shape)))
    return torch.stack(selected, 2), torch.stack(scores, 2).sigmoid()


@torch.inference_mode()
def predict(model, x, anchors, truth, device):
    x = torch.as_tensor(x, device=device)
    anchors = torch.as_tensor(anchors, device=device)
    local, memory = model.encode_event(x)
    start = model.selector.start_tracks(memory, anchors)
    free = []
    for choice in (1, 2, 3):
        rows, scores = decode(model, local, memory, anchors, start, x[..., 4], choice)
        steps = torch.arange(2, 9, device=device)
        mask = x[:, None, None, :, 4] == steps[:, None]
        scores = scores.masked_fill(~mask, 0)
        prob = scores.gather(3, rows[:, :, 1:, None]).squeeze(3)
        if choice == 1:
            actual = scores.cpu().numpy()
        free.append((rows.cpu().numpy(), prob.cpu().numpy()))

    # Truth only enters here. Future states never feed earlier GRU queries.
    truth = torch.as_tensor(truth, device=device)
    b = torch.arange(len(x), device=device)[:, None, None]
    history = local[b, truth[:, :, :-1].clamp_min(0)]
    hidden, _ = model.backbone.rnn(history.flatten(0, 1))
    states = hidden[:, 1:].reshape(len(x), -1, hidden.size(-1))
    refined = model.selector(memory, states).unflatten(1, (anchors.size(1), 6))
    teacher = torch.cat([start.unsqueeze(2), refined], dim=2)
    teacher = teacher.masked_fill(~mask, -torch.inf)
    target = truth[..., 1:].clamp_min(0).unsqueeze(-1)
    true_logit = teacher.gather(3, target)
    earlier = torch.arange(x.size(1), device=device) < target
    rank = 1 + ((teacher > true_logit) | ((teacher == true_logit) & earlier)).sum(-1)
    return (free, actual, rank.cpu().numpy(), true_logit.squeeze(-1).sigmoid().cpu().numpy(),
            teacher.max(-1).values.sigmoid().cpu().numpy(), start.sigmoid().cpu().numpy())


def summarize_paths(length, right, prob, threshold, second_threshold=None):
    """Exclusive first-error accounting. Hit 1 is always the anchor."""
    accept = prob >= threshold
    if second_threshold is not None:
        accept[:, 0] = prob[:, 0] >= second_threshold
    predicted = 1 + accept.cumprod(1).sum(1)
    correct = 1 + right.cumprod(1).sum(1)
    prefix = np.minimum(predicted, correct)
    eligible = length >= 5
    candidate = predicted >= 5
    exact = eligible & (prefix == length) & (predicted == length)
    switched = eligible & (prefix < length) & (predicted > prefix)
    stopped = eligible & (prefix < length) & (predicted == prefix)
    extended = eligible & (prefix == length) & (predicted > length)
    assert np.array_equal(eligible, exact | switched | stopped | extended)
    return dict(predicted=predicted, prefix=prefix, eligible=eligible, candidate=candidate,
                exact=exact, switched=switched, stopped=stopped, extended=extended)


def metrics(truth, candidates, matched):
    return dict(truth=int(truth), candidates=int(candidates), matched=int(matched),
                precision=float(matched / candidates) if candidates else None,
                recall=float(matched / truth) if truth else None,
                f1=float(2 * matched / (truth + candidates)) if truth + candidates else None)


def collect(model, frame, batch_size, device, threshold):
    ids = frame.tr_id.to_numpy(dtype=np.int64)
    stations = frame.station.to_numpy(dtype=np.int64)
    features = frame[HIT_COLUMNS].to_numpy(dtype=np.float32)
    events = frame.ev_id.to_numpy()
    tubes = frame.local_tube_id.to_numpy()
    if (np.diff(events) < 0).any() or (ids < 0).any():
        raise ValueError("Expected ordered V4 events without noise.")
    boundaries = np.r_[0, np.flatnonzero(np.diff(events)) + 1, len(events)]
    chunks, examples = [], {}
    for first in tqdm(range(0, len(boundaries) - 1, batch_size)):
        edge = boundaries[first:first + batch_size + 1]
        sizes = np.diff(edge)
        pos = np.arange(sizes.max())
        valid = pos < sizes[:, None]
        ix = np.where(valid, edge[:-1, None] + pos, 0)
        x = features[ix]
        x[~valid] = 0
        station = np.where(valid, stations[ix], 0)
        labels = np.where(valid, ids[ix], -1)
        starts = station == 1
        n = starts.sum(1)
        anchors = np.argsort(~starts, axis=1, kind="stable")[:, :n.max()]
        anchors[np.arange(n.max()) >= n[:, None]] = -1
        b, a = np.where(anchors >= 0)
        owner = labels[b, anchors[b, a]]
        same = labels[b] == owner[:, None]
        length = same.sum(1)
        truth = np.full((*anchors.shape, 8), -1, dtype=np.int64)
        i, j = np.where(same)
        truth[b[i], a[i], station[b[i], j] - 1] = j
        if (not np.array_equal(truth[b, a] >= 0, STATIONS <= length[:, None])
                or length.sum() != sizes.sum() or length.min() < 4):
            raise ValueError("Requires one hit per station on contiguous tracks starting at 1.")
        free, scores, rank, true_p, teacher_p, initial = predict(model, x, anchors, truth, device)
        rows = np.stack([r[b, a] for r, _ in free], axis=1)
        prob = np.stack([p[b, a] for _, p in free], axis=1)
        right = rows[:, :, 1:] == truth[b, a, None, 1:]
        # No kth hit available on station 2 for events of multiplicity < k.
        prob[n[b, None] < np.arange(1, 4)] = 0
        result = summarize_paths(length, right[:, 0], prob[:, 0], threshold)
        # Compute occupancy and simultaneous claims without using track IDs.
        chosen = rows[:, 0, 1:]
        active = STATIONS[1:] <= result["predicted"][:, None]
        uses = np.zeros_like(labels)
        np.add.at(uses, (b[:, None], chosen), active.astype(int))
        shared = (uses[b[:, None], chosen] > 1) & active
        step2 = station[b] == 2
        second_rows = truth[b, a, 1]
        distance = np.abs(tubes[ix[b]] - tubes[ix[b, second_rows]][:, None])
        other = step2 & (pos != second_rows[:, None])
        nearest = np.where(other, distance, 10000).min(1)
        init = initial[b, a]
        own = truth[b, a, 1:].clip(min=0)
        initial_best = np.stack([np.where(station[b] == s, init, -1).argmax(1)
                                 for s in STATIONS[1:]], axis=1)
        best2 = np.sort(np.where(step2, init, 0), axis=1)[:, -2:]
        chunks.append(dict(length=length, multiplicity=n[b], right=right, prob=prob,
                           rank=rank[b, a], true_p=true_p[b, a], teacher_p=teacher_p[b, a],
                           initial_right=initial_best == own, shared=shared, nearest=nearest,
                           gap=best2[:, 1] - best2[:, 0]))
        if len(examples) < 5:
            for name, mask in (
                ("exact", result["exact"] & (length == 8)),
                ("switch", result["switched"] & result["candidate"] & (result["prefix"] == 1)),
                ("stop", result["stopped"] & (result["prefix"] < 5)),
                ("truncated", result["stopped"] & result["candidate"]),
                ("extended", result["extended"]),
            ):
                picks = np.flatnonzero(mask & (n[b] == 5))
                if name in examples or not len(picks):
                    continue
                k = picks[0]
                e, h = b[k], a[k]
                end = int(result["predicted"][k])
                decision = scores[e, h, :min(end, 7), :sizes[e]]
                examples[name] = dict(
                    event=int(events[edge[e]]), track=int(owner[k]),
                    hits=frame.iloc[edge[e]:edge[e+1]].to_dict("records"),
                    truth=truth[e, h, :length[k]].tolist(), path=rows[k, 0, :end].tolist(),
                    scores=decision.tolist(), initial=initial[e, h, :sizes[e]].tolist())
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}, examples


def summarize(data, threshold):
    length = data["length"]
    right, prob = data["right"], data["prob"]
    base = summarize_paths(length, right[:, 0], prob[:, 0], threshold)
    eligible, exact = base["eligible"], base["exact"]
    predicted, prefix, candidate = base["predicted"], base["prefix"], base["candidate"]
    truth = eligible.sum()
    errors = ("switched", "stopped", "extended")
    fp = candidate & ~exact
    report = dict(threshold=threshold, tracks=len(length),
                  overall=metrics(truth, candidate.sum(), exact.sum()),
                  missed={key: int(base[key].sum()) for key in errors},
                  false={key: int((candidate & base[key]).sum()) for key in errors},
                  returned_wrong=int((fp & eligible).sum()),
                  not_returned=int((~candidate & eligible).sum()),
                  short_seeds=int((fp & ~eligible).sum()))
    report["stations"] = []
    for j, s in enumerate(range(2, 9)):
        target = eligible & (length >= s)
        reaches = target & (prefix >= s - 1)
        passed = target & (prefix >= s)
        first_wrong = base["switched"] & (prefix == s - 1)
        first_stop = base["stopped"] & (prefix == s - 1)
        first_over = base["extended"] & (prefix == s - 1)
        ranked = data["rank"][target, j]
        true_p = data["true_p"][target, j]
        wrong_conf = prob[first_wrong, 0, j]
        report["stations"].append(dict(
            station=s, targets=int(target.sum()), clean_input=int(reaches.sum()),
            switched=int(first_wrong.sum()), stopped=int(first_stop.sum()),
            extended=int(first_over.sum()), clean_output=int(passed.sum()),
            stop_with_correct_top1=int((first_stop & right[:, 0, j]).sum()),
            initial_top1=float(data["initial_right"][target, j].mean()),
            teacher_topk=[float((ranked <= k).mean()) for k in range(1, 4)],
            teacher_accepted=float(((ranked == 1) & (true_p >= threshold)).mean()),
            teacher_true_p=[float(v) for v in np.quantile(true_p, [.1, .5, .9])],
            free_hit=float(((predicted[target] >= s) & right[target, 0, j]).mean()),
            clean_fraction=float(passed.sum()/target.sum()),
            wrong_median=float(np.median(wrong_conf)) if len(wrong_conf) else None,
            shared=int(data["shared"][:, j].sum())))
    report["grouped"] = {}
    for name, group in (("multiplicity", data["multiplicity"]), ("length", length),
                        ("second_gap", np.digitize(data["gap"], [.02, .05, .1, .2, .5])),
                        ("second_distance_tubes", np.digitize(data["nearest"], [1, 2, 4, 8, 16, 10000]))):
        table = []
        for value in np.unique(group):
            mask = group == value
            target = mask & eligible
            c = (predicted == value) & candidate if name == "length" else mask & candidate
            table.append(dict(group=int(value), **metrics(target.sum(), c.sum(), (mask & exact).sum()),
                              second_top1=float(right[target, 0, 0].mean()) if target.any() else None,
                              switched=int((mask & base["switched"]).sum()),
                              stopped=int((mask & base["stopped"]).sum()),
                              extended=int((mask & base["extended"]).sum())))
        report["grouped"][name] = table

    share = data["shared"][:, 0]
    later = STATIONS[2:]
    good_step = (data["rank"][:, 1:] == 1) & (data["true_p"][:, 1:] >= threshold)
    good_suffix = (good_step | (later > length[:, None])).all(1)
    no_extra = ((data["teacher_p"][:, 1:] < threshold) | (later != length[:, None]+1)).all(1)
    report["second"] = dict(
        reached=int((predicted >= 2).sum()), shared=int(share.sum()),
        shared_correct=int((share & right[:, 0, 0]).sum()),
        eligible_wrong_rank=[int(((data["rank"][:, 0] == k) & eligible & (prefix == 1)).sum())
                             for k in range(1, 10)],
        exact_if_true_second=int((eligible & good_suffix & no_extra).sum()))
    report["policies"] = {}
    for name, t2, other, k in [
        ("default", .5, .5, 1), ("greedy", threshold, threshold, 1),
        ("low", .045, .045, 1), ("almost_no_cut", 1e-6, 1e-6, 1),
        ("top2", threshold, threshold, 2), ("top3", threshold, threshold, 3),
        ("top2_low_seed", .045, threshold, 2), ("top3_low_seed", .045, threshold, 3),
        ("top2_low", .045, .045, 2), ("top3_low", .045, .045, 3),
    ]:
        paths = [summarize_paths(length, right[:, i], prob[:, i], other, t2) for i in range(k)]
        hits = np.logical_or.reduce([p["exact"] for p in paths])
        report["policies"][name] = dict(
            **metrics(truth, sum(p["candidate"].sum() for p in paths), hits.sum()),
            second_threshold=t2, threshold=other, k=k,
            **({key: int(paths[0][key].sum()) for key in errors} if k == 1 else {}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=.158)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 < args.threshold < 1:
        parser.error("Invalid batch size or threshold.")
    model = EventTrackNETModule.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.to(args.device).eval()
    columns = ["ev_id", "tr_id", "local_tube_id", "plane", "x", "y", *HIT_COLUMNS]
    frame = pd.read_csv(args.data, sep="\t", usecols=columns)
    data, examples = collect(model, frame, args.batch_size, args.device, args.threshold)
    report = summarize(data, args.threshold)
    report.update(events=int(frame.ev_id.nunique()), data=str(args.data), checkpoint=str(args.checkpoint))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in (("diagnostics", report), ("examples", examples)):
        (args.output_dir / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
