import torch
from torch.nn import functional as F

from src.tracknet.event_model import EventHitSelector, membership_targets
from src.tracknet.model import StrawTrackNET


def test_one_query_per_first_station_hit_with_no_seed_pairs():
    head = EventHitSelector(6, 12, width=16)
    hits = torch.randn(2, 5, 6)
    station = torch.tensor([[1, 1, 2, 2, 3], [2, 1, 3, 0, 0]])
    truth = torch.tensor([[0, 1, 1, 0, 1], [0, 0, 0, -1, -1]])
    anchors = torch.tensor([[0, 1], [1, -1]])
    memory = head.encode_event(hits, station != 0)
    logits = head.start_tracks(memory, anchors)
    assert logits.shape == (2, 2, 5)
    assert torch.isneginf(logits[1, 1]).all()
    assert torch.isneginf(logits[1, 0, 3:]).all()

    target = membership_targets(truth, anchors[..., None])
    assert target[0, 1].tolist() == [False, True, True, False, True]
    assert not target[1, 1].any()
    mask = (anchors[..., None] >= 0) & (station[:, None, :] > 1)
    F.binary_cross_entropy_with_logits(logits[mask], target[mask].float()).backward()
    assert head.encoder.self_attn.in_proj_weight.grad.abs().sum() > 0
    assert head.query.weight.grad is None  # no GRU on the first pass


def test_cached_queries_are_independent_of_batching_and_event_order():
    head = EventHitSelector(6, 12, width=16).eval()
    hits = torch.randn(2, 5, 6)
    valid = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    hidden = torch.randn(2, 4, 12)
    with torch.inference_mode():
        cache = head.encode_event(hits, valid)
        logits = head(cache, hidden)
        assert logits.shape == (2, 4, 5)
        assert torch.isneginf(logits[1, :, 3:]).all()
        pieces = [head(cache, q) for q in hidden.split(2, dim=1)]
        torch.testing.assert_close(logits, torch.cat(pieces, dim=1))

        # Adding padding or other events must not change the real scores.
        single = head.encode_event(hits[1:, :3], valid[1:, :3])
        torch.testing.assert_close(head(single, hidden[1:]), logits[1:, :, :3])
        order = torch.tensor([4, 2, 0, 1, 3])
        shuffled = head.encode_event(hits[:, order], valid[:, order])
        torch.testing.assert_close(head(shuffled, hidden), logits[:, :, order])


def test_membership_supervises_all_matching_hits_and_rejects_mixed_and_noise_seeds():
    truth = torch.tensor([[0, 1, 0, 1, 0, -1, -1], [1, 0, 1, 0, 0, 0, 1]])
    seeds = torch.tensor([[[0, 2], [0, 3], [5, 6]], [[1, 3], [0, 2], [1, 6]]])
    labels = membership_targets(truth, seeds)
    assert labels[0, 0].tolist() == [True, False, True, False, True, False, False]
    assert not labels[0, 1:].any()
    assert torch.equal(labels[1, 0], truth[1] == 0)
    assert torch.equal(labels[1, 1], truth[1] == 1)
    assert not labels[1, 2].any()


def test_shared_event_gradient_and_incremental_branching():
    net = StrawTrackNET(hidden_features=16, num_tubes=1456)
    head = EventHitSelector(net.rnn_input_features, net.rnn.hidden_size, width=16)
    hits = torch.randn(1, 7, 5)
    hits[0, :, 4] = torch.tensor([1, 2, 2, 3, 3, 4, 0])
    truth = torch.tensor([[0, 0, 1, 0, 1, 0, -1]])
    seeds = torch.tensor([[0, 1], [0, 2]])

    local = net.encode_inputs(hits)
    memory = head.encode_event(local, hits[..., 4] != 0)
    prefix, state = net.rnn(local[0, seeds])
    logits = head(memory, prefix[:, -1].unsqueeze(0))
    target = membership_targets(truth, seeds.unsqueeze(0))
    future = (hits[:, None, :, 4] > 2).expand_as(logits)
    loss = F.binary_cross_entropy_with_logits(logits[future], target[future].float())

    # Two children of the same seed reuse its GRU state and the same event.
    rows = torch.tensor([3, 4])
    parents = torch.tensor([0, 0])
    step, _ = net.rnn(local[0, rows, None], state[:, parents].contiguous())
    next_logits = head(memory, step[:, -1].unsqueeze(0))
    paths = torch.cat((seeds[parents], rows[:, None]), dim=1)
    full, _ = net.rnn(local[0, paths])
    torch.testing.assert_close(next_logits, head(memory, full[:, -1].unsqueeze(0)))
    next_target = membership_targets(truth, paths.unsqueeze(0))
    loss = loss + F.binary_cross_entropy_with_logits(
        next_logits[..., 5], next_target[..., 5].float()
    )
    loss.backward()
    for parameter in (net.rnn.weight_ih_l0, net.plane_embedding.weight,
                      head.encoder.self_attn.in_proj_weight, head.key_value.weight,
                      head.hit_head.weight, head.query.weight):
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert net.tube_classifier[0].weight.grad is None
