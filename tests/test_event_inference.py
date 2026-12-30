from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch import nn

from scripts.benchmark_straw_inference import Run, score_event
from src.tracknet.event_inference import EventTrackNETInference
from src.tracknet.inference import StrawTrackNETInference


def event_with_tracks(*lengths):
    # One measured coordinate identifies a line in this synthetic event.
    return pd.DataFrame([
        dict(ev_id=17, tr_id=t, x0=t * 10., y0=0., z0=1200., dr=1., station=s,
             tube_class_id=s - 1)
        for t, length in enumerate(lengths) for s in range(1, length + 1)
    ]).sample(frac=1, random_state=2)


class MatchingSelector(nn.Module):
    def start_tracks(self, memory, anchors):
        return self(memory, memory[0, anchors])

    def forward(self, memory, hidden):
        same_line = hidden[:, :, :1] == memory[:, None, :, 0]
        return torch.where(same_line, 2., -2.)


class CheckingGRU(nn.Module):
    def forward(self, inputs, state):
        if state is None:
            assert inputs.size(1) == 2
        else:
            assert inputs.size(1) == 1
            torch.testing.assert_close(inputs[:, 0, 0], state[0, :, 0])
        return inputs, inputs[:, -1].unsqueeze(0)


class SyntheticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.hparams = SimpleNamespace(threshold=0.5)
        self.selector = MatchingSelector()
        self.backbone = SimpleNamespace(rnn=CheckingGRU())
        self.calls = 0

    def encode_event(self, hits):
        self.calls += 1
        return hits, hits


def test_rollout_reuses_memory_keeps_surviving_states_and_returns_positions():
    model = SyntheticModel()
    event = event_with_tracks(8, 4, 5, 7)
    measured = event.drop(columns=["tr_id", "tube_class_id"])
    paths = EventTrackNETInference(model)(measured)
    assert model.calls == 1
    assert sorted(map(len, paths)) == [5, 7, 8]
    assert score_event(event, paths, 5) == (3, 3, 3)
    for path in paths:
        assert event.iloc[path].station.tolist() == list(range(1, len(path) + 1))
    assert EventTrackNETInference(model, threshold=0.95)(measured) == []
    all_paths = EventTrackNETInference(model, min_hits=4)(measured)
    assert score_event(event, all_paths, 4) == (4, 4, 4)


def test_missing_hits_stop_a_path_and_unseeded_truth_is_still_counted():
    model = SyntheticModel()
    infer = EventTrackNETInference(model, min_hits=4)
    event = event_with_tracks(8)
    assert infer(event.iloc[:0]) == []
    no_anchor = event[event.station != 1]
    assert score_event(no_anchor, infer(no_anchor), 4) == (1, 0, 0)
    gap = event[event.station != 5]
    paths = infer(gap)
    assert list(map(len, paths)) == [4]
    assert score_event(gap, paths, 4) == (1, 1, 0)
    with pytest.raises(ValueError, match="single event"):
        infer(pd.concat([event, event.assign(ev_id=18)]))


def test_exact_scoring_counts_duplicates_as_extra_candidates_and_ignores_noise():
    event = pd.DataFrame({"tr_id": [0] * 5 + [1] * 6 + [-1] * 5 + [2] * 4})
    paths = [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [5, 6, 7, 8, 9], [16, 17, 18, 19]]
    assert score_event(event, paths, 5) == (2, 3, 1)
    args = SimpleNamespace(data="test.tsv", device="cpu", min_hits=5)
    run = Run(EventTrackNETInference(SyntheticModel()), "test.ckpt", latencies=[0.1])
    run.truth, run.scored, run.matched = score_event(event, paths, 5)
    metrics = run.report(args, len(event), 0)["metrics"]
    assert metrics["track_precision"] == 1 / 3
    assert metrics["track_recall"] == metrics["track_efficiency"] == 0.5
    assert metrics["track_f1"] == 0.4
    assert (metrics["false_positives"], metrics["false_negatives"]) == (2, 1)
    run.scored = run.matched = 0
    metrics = run.report(args, len(event), 0)["metrics"]
    assert metrics["track_precision"] is None and metrics["track_recall"] == 0


def test_tube_top_k_and_minimum_are_configurable():
    class RankedTubes(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, inputs, lengths):
            return {"tube_logits_t1": torch.arange(10.).expand(len(inputs), 1, 10)}

    event = event_with_tracks(4)
    model = RankedTubes()
    assert StrawTrackNETInference(model, top_k=5, min_hits=4)(event) == []
    assert StrawTrackNETInference(model, top_k=10, min_hits=5)(event) == []
    paths = StrawTrackNETInference(model, top_k=10, min_hits=4)(event)
    assert score_event(event, paths, 4) == (1, 1, 1)
