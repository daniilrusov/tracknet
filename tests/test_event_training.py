from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from scripts import driftsim_v3, driftsim_v4
from scripts.preprocess_drift_sim import is_validation_event
from scripts.preprocess_straw_events import encode_event, preprocess
from src.tracknet.data.events import HIT_COLUMNS, StrawEventsDataset
from src.tracknet.event_training import EventTrackNETModule, masked_bce
from src.tracknet.training import StrawTrackNETModule


def test_event_cache_split_across_chunks_shards_and_workers(tmp_path):
    cfg = driftsim_v4.default_config()
    cfg["events"] = 32
    data = tmp_path / "events.tsv"
    geometry = driftsim_v3.build_detector_geometry(cfg["detector"])
    driftsim_v3.write_data(data, cfg, geometry, resample_misses=True)
    root = tmp_path / "events"
    preprocess(data, root, shard_size=5, chunk_size=23, validation_split=0.3)
    source = pd.read_csv(data, sep="\t")
    seen = []
    for split in ("train", "validation"):
        for worker in range(2):
            dataset = StrawEventsDataset(root, batch_size=3, split=split)
            info = SimpleNamespace(id=worker, num_workers=2)
            with patch("src.tracknet.data.events.get_worker_info", return_value=info):
                for batch in dataset:
                    for i, event_id in enumerate(batch["event_ids"].tolist()):
                        assert is_validation_event(event_id, 0.3, 42) == (split == "validation")
                        seen.append(event_id)
                        frame = source[source.ev_id == event_id]
                        hits = batch["hits"][i]
                        torch.testing.assert_close(
                            hits[hits[:, 4] > 0], torch.tensor(frame[HIT_COLUMNS].values).float()
                        )
                        ids = batch["track_ids"][i]
                        for path in batch["paths"][i]:
                            rows = path[path >= 0]
                            if len(rows):
                                assert (ids[rows] == ids[rows[0]]).all()
                                assert hits[rows[0], 4] == 1
                                assert torch.all(hits[rows, 4].diff() > 0)
    assert sorted(seen) == list(range(32))
    with pytest.raises(FileExistsError):
        preprocess(data, root)


def test_unsorted_event_keeps_context_and_uses_only_first_station_anchors():
    frame = pd.DataFrame({
        "station": [3, 1, 2, 2, 1], "tr_id": [0, 0, 0, 1, -1],
        "x0": 0, "y0": 0, "z0": 1200, "dr": 1,
    })
    hits, _, paths = encode_event(frame)
    assert hits.size(0) == 5
    assert paths[:, :3].tolist() == [[1, 2, 0], [4, -1, -1]]
    assert encode_event(frame[frame.station > 1]) is None


def _batch():
    hits = torch.zeros(1, 8, 5)
    hits[0, :, 4] = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4])
    hits[0, :, 0] = torch.arange(8) * 50.
    hits[0, :, 2] = 1200 + 34 * (hits[0, :, 4] - 1)
    return {
        "hits": hits,
        "track_ids": torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]),
        "paths": torch.tensor([[[0, 1, 2, 3, -1, -1, -1, -1],
                                [4, 5, 6, 7, -1, -1, -1, -1]]]),
    }


@pytest.mark.parametrize("depth", [1, 3])
def test_losses_share_encoder_and_ignore_padding(depth):
    model = EventTrackNETModule(hidden_features=16, width=16, encoder_layers=depth)
    batch = _batch()
    calls = []
    layers = [model.selector.encoder, *model.selector.extra_encoders]
    hooks = [layer.register_forward_hook(lambda module, *_: calls.append(module)) for layer in layers]
    parts = model.losses(batch)
    for hook in hooks:
        hook.remove()
    assert calls == layers and len(set(calls)) == depth
    assert all(v.isfinite() and v > 0 for v in parts.values())
    sum(parts.values()).backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

    batch["hits"] = torch.nn.functional.pad(batch["hits"], (0, 0, 0, 3))
    batch["track_ids"] = torch.nn.functional.pad(batch["track_ids"], (0, 3), value=-1)
    batch["paths"] = torch.nn.functional.pad(batch["paths"], (0, 0, 0, 2), value=-1)
    torch.testing.assert_close(model.losses(batch), parts)


def test_no_false_continuation_and_empty_mask_are_finite():
    batch = _batch()
    batch["hits"] = batch["hits"][:, :4]
    batch["track_ids"] = batch["track_ids"][:, :4]
    batch["paths"] = batch["paths"][:, :1]
    model = EventTrackNETModule(hidden_features=16, width=16)
    assert model.losses(batch)["negative"].item() == 0
    logits = torch.tensor([-torch.inf], requires_grad=True)
    loss = masked_bce(logits, torch.tensor([False]), torch.tensor([False]), torch.tensor(1.))
    loss.backward()
    assert loss.item() == 0 and logits.grad.item() == 0


def test_batched_refinements_equal_scoring_only_the_known_prefix():
    model = EventTrackNETModule(hidden_features=16, width=16, negative_weight=0).eval()
    batch = _batch()
    # The event stays complete. Only the GRU may use ordered track history.
    predictions = []
    hook = model.selector.register_forward_hook(lambda _, args, result: predictions.append(result))
    with torch.inference_mode():
        model.losses(batch)
        hook.remove()
        assert len(predictions) == 1
        local, memory = model.encode_event(batch["hits"])
        for length in (2, 3):
            rows = batch["paths"][0, :, :length]
            history, _ = model.backbone.rnn(local[0, rows])
            expected = model.selector(memory, history[None, :, -1])
            torch.testing.assert_close(predictions[0][:, length - 2::6], expected)


def test_configs_are_independent():
    with initialize(config_path="../configs", version_base=None):
        old = compose(config_name="train_v4_smoke")
        new = compose(config_name="train_v4_events_smoke")
    assert isinstance(instantiate(old.model, num_tubes=1456), StrawTrackNETModule)
    assert isinstance(instantiate(new.model), EventTrackNETModule)
    assert old.dataset._target_ != new.dataset._target_
