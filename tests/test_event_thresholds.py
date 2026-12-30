import numpy as np
import pandas as pd
import torch

from scripts.benchmark_straw_inference import score_event
from scripts.sweep_event_thresholds import count_thresholds, evaluate
from src.tracknet.event_inference import EventTrackNETInference
from src.tracknet.event_training import EventTrackNETModule


def test_nonmonotone_match_count_and_inclusive_threshold():
    ids = np.array([[0, 0, 0, 0, 0, 1, 1, 1]])
    rows = np.arange(8).reshape(1, 1, 8)
    probs = np.array([[[1, .8, .9, .8, .9, .3, .2, .1]]])
    candidates, matches = count_thresholds(ids, rows, probs, np.array([.3, .5, .8, .9]), 5)
    assert candidates.tolist() == [1, 1, 1, 0]
    assert matches.tolist() == [0, 1, 1, 0]


def test_batched_sweep_agrees_with_independent_track_reconstruction():
    torch.manual_seed(36)
    model = EventTrackNETModule(width=16, hidden_features=16).eval()
    events = []
    for i, lengths in enumerate([(5, 8), (6,), (8, 5, 7), (4, 5), (8,)]):
        frame = pd.DataFrame([
            dict(ev_id=i, tr_id=t, station=s, x0=t * 100., y0=0., z0=1200+s*32, dr=1.)
            for t, length in enumerate(lengths) for s in range(1, length + 1)
            if not (i == 3 and s == 3) and not (i == 4 and s == 1)
        ])
        events.append(frame.sample(frac=1, random_state=i))
    thresholds = np.array([.01, .35, .5, .55, .99])
    result = evaluate(model, pd.concat(events), thresholds, 2, 5, "cpu")
    for row in result.itertuples():
        infer = EventTrackNETInference(model, threshold=row.threshold)
        expected = np.sum([score_event(event, infer(event), 5) for event in events], axis=0)
        assert (row.truth_tracks, row.candidates, row.exact_matches) == tuple(expected)
