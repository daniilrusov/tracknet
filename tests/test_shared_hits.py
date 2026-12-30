import numpy as np
import pandas as pd
import torch

from scripts.benchmark_straw_inference import score_event
from scripts.compare_shared_hits import compare
from scripts.count_shared_hits import summarize
from scripts.preprocess_straw_events import encode_event
from scripts.shared_hits import convert, merge_hits, truth_rows
from scripts.sweep_event_thresholds import evaluate
from src.tracknet.event_inference import EventTrackNETInference
from src.tracknet.event_training import EventTrackNETModule, prefix_targets


def crossings():
    return pd.DataFrame([
        dict(ev_id=e, tr_id=t, station=s, plane="X", wireid=tube, tube_class_id=tube,
             local_tube_id=tube, x0=tube * 10., y0=0., z0=1200+s*34, dr=[1., 1., 4.][t])
        for e in range(2) for t in range(3) for s in range(1, 6)
        for tube in [s*10 + (0 if s in (1, 2, 4) else t)]
    ])


def test_event_boundaries_and_multiple_owners(tmp_path):
    source, dest = tmp_path / "raw.tsv", tmp_path / "hits.tsv"
    raw = crossings()
    raw.to_csv(source, sep="\t", index=False)
    stats = summarize(source, split=True, chunk_size=4)
    assert stats["all"] == stats["train"] + stats["validation"]
    assert stats["all"]["owners_3"] == stats["all"]["affected_tracks"] == 6
    assert stats["all"]["station_2"] == stats["all"]["affected_events"] == 2
    assert convert(source, dest, chunk_size=4) == 18
    measured = pd.read_csv(dest, sep="\t")
    hits, index = merge_hits(raw)
    pd.testing.assert_frame_equal(hits, measured)
    assert index[0] == index[5] == index[10] != index[15]
    assert hits.iloc[0].tr_ids == "0,1,2"
    assert hits.iloc[0].dr == 2.
    assert hits.iloc[2].dr == 1.
    event = measured[measured.ev_id == 1]
    tracks = list(truth_rows(event).values())
    assert score_event(event, tracks + tracks[:1], 5) == (3, 4, 3)
    identical = event.iloc[tracks[0]].assign(tr_ids="0,1")
    assert score_event(identical, [list(range(5))], 5) == (2, 1, 1)


def test_shared_prefix_and_rejoining_after_divergence():
    hits, _ = merge_hits(crossings())
    features, ids, paths = encode_event(hits[hits.ev_id == 0])
    targets, unique = prefix_targets(paths[None], len(features))
    assert unique[0, :, :3].tolist() == [[True]*3, [False, False, True], [False, False, True]]
    assert targets[0, 0, :2].all()
    # The fourth hit is shared again. The third still determines the fifth.
    assert targets[0, 0, 3, paths[:, 4]].tolist() == [True, False, False]
    model = EventTrackNETModule(hidden_features=16, width=16)
    parts = model.losses(dict(hits=features[None], track_ids=ids[None], paths=paths[None]))
    assert parts["negative"] == 0
    sum(parts.values()).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_sweep_and_diagnostic_agree_with_independent_shared_inference():
    raw = crossings()
    hits, _ = merge_hits(raw)
    model = EventTrackNETModule(hidden_features=16, width=16).eval()
    thresholds = np.array([.001, .5, .999])
    result = evaluate(model, hits, thresholds, 2, 5, "cpu")
    report = compare(model, raw, 2, "cpu", .001)
    assert report["missed"]["shared_start"] == 4
    assert report["merged"]["matched"] == result.exact_matches.iloc[0]
    for row in result.itertuples():
        infer = EventTrackNETInference(model, threshold=row.threshold)
        expected = np.sum([score_event(e, infer(e), 5) for _, e in hits.groupby("ev_id")], axis=0)
        assert (row.truth_tracks, row.candidates, row.exact_matches) == tuple(expected)
