import numpy as np
import pandas as pd
import torch

from scripts.audit_shared_indices import validate
from scripts.benchmark_straw_inference import score_event
from scripts.compare_shared_hits import compare
from scripts.count_shared_hits import summarize
from scripts.preprocess_straw_events import encode_event
from scripts.run_v4_attention_sizes import profiles
from scripts.shared_hits import convert, merge_hits, truth_rows
from scripts.sweep_event_thresholds import evaluate
from src.tracknet.event_inference import EventTrackNETInference
from src.tracknet.event_training import EventTrackNETModule, prefix_targets


def crossings():
    return pd.DataFrame([
        dict(ev_id=e, tr_id=t, station=s, plane="X", wireid=tube, tube_class_id=tube,
             local_tube_id=tube, x0=tube * 10., y0=0., z0=1200+s*34, dr=[3., 1., 4.][t])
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
    assert hits.iloc[0].dr == 1.
    assert hits.iloc[2].dr == 3.
    np.testing.assert_array_equal(validate(raw, measured)[0], index)
    event = measured[measured.ev_id == 1]
    tracks = list(truth_rows(event).values())
    assert score_event(event, tracks + tracks[:1], 5) == (3, 4, 3)
    identical = event.iloc[tracks[0]].assign(tr_ids="0,1")
    assert score_event(identical, [list(range(5))], 5) == (2, 1, 1)


def test_shared_prefix_and_rejoining_after_divergence():
    hits, _ = merge_hits(crossings())
    features, ids, paths = encode_event(hits[hits.ev_id == 0])
    assert features[:, 4].tolist() == [1, 2, 3, 3, 3, 4, 5, 5, 5]
    assert paths[:, :5].tolist() == [[0, 1, 2, 5, 6], [0, 1, 3, 5, 7], [0, 1, 4, 5, 8]]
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


def test_station_order_and_mapping_are_independent_of_crossing_order():
    raw = crossings().sample(frac=1, random_state=12)
    hits, index = merge_hits(raw)
    assert hits.tube_class_id.tolist() == [10, 20, 30, 31, 32, 40, 50, 51, 52] * 2
    np.testing.assert_array_equal(index, validate(raw, hits)[0])
    assert hits.loc[hits.tube_class_id == 40, "dr"].tolist() == [1., 1.]


def test_unsorted_input_reaches_attention_in_station_order_and_keeps_row_ids():
    model = EventTrackNETModule(hidden_features=16, width=16).eval()
    hits = torch.zeros(1, 6, 5)
    hits[0, :, 4] = torch.tensor([3, 1, 0, 2, 1, 2])
    hits[0, :, 0] = torch.arange(6) * 100.
    order = torch.tensor([1, 4, 3, 5, 0, 2])
    observed = []
    hook = model.selector.encoder.register_forward_pre_hook(
        lambda _, inputs: observed.append(inputs[0]))
    with torch.no_grad():
        local, memory = model.encode_event(hits)
        hook.remove()
        valid = hits[..., 4] != 0
        expected = model.selector.embed(local.masked_fill(~valid[..., None], 0))
        torch.testing.assert_close(observed[0], expected[:, order])
        _, sorted_memory = model.encode_event(hits[:, order])
        torch.testing.assert_close(memory.encoded[:, order], sorted_memory.encoded)
        logits = model.selector.start_tracks(memory, torch.tensor([[1, 4]]))
        sorted_logits = model.selector.start_tracks(sorted_memory, torch.tensor([[0, 1]]))
        torch.testing.assert_close(logits[:, :, order], sorted_logits)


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


def test_all_attention_profiles_train_on_shared_hits():
    hits, _ = merge_hits(crossings())
    features, ids, paths = encode_event(hits[hits.ev_id == 0])
    sizes = list(profiles())
    assert len({p["parameters"] for p in sizes}) == 5
    larger = list(profiles(larger=True))
    assert len({p["parameters"] for p in larger}) == 9
    assert min(p["parameters"] for p in larger) > max(p["parameters"] for p in sizes)
    for profile in sizes + larger:
        model = EventTrackNETModule(hidden_features=profile["hidden"], width=profile["width"],
                                    num_heads=profile["heads"], num_layers=profile["gru_layers"],
                                    encoder_layers=profile["encoder_layers"])
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == profile["parameters"]
        parts = model.losses(dict(hits=features[None], track_ids=ids[None], paths=paths[None]))
        sum(parts.values()).backward()
        assert all(p.grad.isfinite().all() for p in model.parameters())
