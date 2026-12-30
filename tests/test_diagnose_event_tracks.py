import numpy as np

from scripts.diagnose_event_tracks import summarize_paths


def test_account_for_first_error_and_short_tracks():
    length = np.array([8, 5, 6, 7, 8, 4])
    correct = np.arange(2, 9) <= length[:, None]
    correct[2, 0] = False
    probs = np.full((6, 7), .9)
    probs[3, 2] = .01
    probs[4, 4] = .02
    result = summarize_paths(length, correct, probs, .158)
    assert result["exact"].tolist() == [True, False, False, False, False, False]
    assert result["extended"].tolist() == [False, True, False, False, False, False]
    assert result["switched"].tolist() == [False, False, True, False, False, False]
    assert result["stopped"].tolist() == [False, False, False, True, True, False]
    assert result["candidate"].tolist() == [True, True, True, False, True, True]
    assert result["prefix"].tolist() == [8, 5, 1, 3, 5, 4]


def test_secondary_threshold_applies_to_station_two_only():
    length = np.array([8, 8])
    correct = np.ones((2, 7), dtype=bool)
    probs = np.ones((2, 7))
    probs[0, 0] = probs[1, 1] = .1
    result = summarize_paths(length, correct, probs, .158, .045)
    assert result["exact"].tolist() == [True, False]
    assert result["predicted"].tolist() == [8, 2]
