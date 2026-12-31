"""Hit membership for multiple TrackNET prefixes sharing the same event."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EventMemory:
    """Candidate-independent projections. Keep the batch axis indexed by event."""

    encoded: Tensor       # [B, N, D]
    keys: Tensor          # [B, heads, N, head_dim]
    values: Tensor        # [B, heads, N, head_dim]
    hit_vectors: Tensor   # [B, N, D]
    hit_bias: Tensor      # [B, 1, N]
    valid: Tensor         # [B, N]


class EventHitSelector(nn.Module):
    """Replace the global tube head with independent logits over observed hits.

    Use StrawTrackNET.encode_inputs once for the whole event. start_tracks
    predicts entire masks from individual contextualized hits. Optionally
    refine them with forward using GRU outputs for accepted prefixes.
    """

    def __init__(self, hit_features: int, track_features: int, width: int = 128,
                 num_heads: int = 4, encoder_layers: int = 1):
        super().__init__()
        if num_heads < 1 or width < 1 or width % num_heads:
            raise ValueError("width must be positive and divisible by num_heads.")
        if encoder_layers < 1:
            raise ValueError("At least one event encoder layer is required.")
        self.num_heads = num_heads
        self.embed = nn.Linear(hit_features, width)
        def make_layer():
            return nn.TransformerEncoderLayer(
                width, num_heads, dim_feedforward=4 * width,
                dropout=0.0, activation="gelu", batch_first=True,
            )

        # Preserve the original encoder.* checkpoint keys and initialize each
        # additional layer independently. All layers run once per event batch.
        self.encoder = make_layer()
        self.extra_encoders = nn.ModuleList(make_layer() for _ in range(encoder_layers - 1))
        self.key_value = nn.Linear(width, 2 * width)
        self.hit_head = nn.Linear(width, width + 1)
        self.query = nn.Linear(track_features, width)
        self.context = nn.Linear(width, width)
        self.track_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
            nn.Linear(2 * width, width + 1),
        )

    def _heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def encode_event(self, hits: Tensor, valid: Tensor, *, stations: Tensor | None = None) -> EventMemory:
        """Encode [B, N, hit_features] once per event, before branching.

        valid[b, i] is True for a real hit. Rebuild after each optimizer step.
        """
        if hits.ndim != 3 or valid.shape != hits.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Expected hits [B,N,F] and a boolean mask [B,N].")
        if not valid.any(dim=1).all():
            raise ValueError("Each event must have at least one real hit.")
        x = self.embed(hits.masked_fill(~valid[..., None], 0))
        if stations is not None:
            # Older caches and caller-provided events can use arbitrary row order.
            # Keep padding last and restore indices before looking up anchors or labels.
            order = stations.masked_fill(~valid, 9).argsort(dim=1, stable=True)
            rows = order.unsqueeze(-1).expand_as(x)
            x = x.gather(1, rows)
            padding = ~valid.gather(1, order)
        else:
            padding = ~valid
        encoded = self.encoder(x, src_key_padding_mask=padding)
        for layer in self.extra_encoders:
            encoded = layer(encoded, src_key_padding_mask=padding)
        if stations is not None:
            encoded = torch.empty_like(encoded).scatter_(1, rows, encoded)
        keys, values = self.key_value(encoded).chunk(2, dim=-1)
        scores = self.hit_head(encoded)
        return EventMemory(
            encoded, self._heads(keys), self._heads(values),
            scores[..., :-1], scores[..., -1].unsqueeze(1), valid,
        )

    def start_tracks(self, memory: EventMemory, anchors: Tensor) -> Tensor:
        """One query per anchor row [B,A] -> [B,A,N], without enumerating pairs.

        For a single V4 event use the row indices of station 1. For a batch
        pad the anchor axis with -1 and exclude those rows from the loss.
        """
        if anchors.ndim != 2 or anchors.size(0) != memory.valid.size(0):
            raise ValueError("Expected anchor indices [events, anchors].")
        rows = anchors.clamp_min(0)
        valid = (anchors >= 0) & memory.valid.gather(1, rows)
        query = memory.encoded.gather(
            1, rows[..., None].expand(-1, -1, memory.encoded.size(-1))
        )
        return self._score(memory, query).masked_fill(~valid[..., None], -torch.inf)

    def forward(self, memory: EventMemory, hidden: Tensor) -> Tensor:
        """Score [B, C, GRU_hidden] against shared memory -> [B, C, N].

        C may combine candidates and time steps. Queries never attend to one
        another. Padding scores are -inf and must be excluded before BCE.
        """
        if hidden.ndim != 3 or hidden.size(0) != memory.valid.size(0):
            raise ValueError("Expected [events, candidates, GRU_hidden] for this memory.")
        return self._score(memory, self.query(hidden))

    def _score(self, memory: EventMemory, query: Tensor) -> Tensor:
        context = F.scaled_dot_product_attention(
            self._heads(query), memory.keys, memory.values,
            attn_mask=memory.valid[:, None, None, :],
        ).transpose(1, 2).flatten(2)
        track = self.track_head(query + self.context(context))
        # A separate, unnormalized bilinear classifier can accept zero or many
        # hits. Its track bias can reject an entire false seed.
        logits = track[..., :-1] @ memory.hit_vectors.transpose(1, 2)
        logits = logits / query.size(-1) ** 0.5 + track[..., -1:] + memory.hit_bias
        return logits.masked_fill(~memory.valid[:, None, :], -torch.inf)


def membership_targets(track_ids: Tensor, prefixes: Tensor) -> Tensor:
    """Return [B,C,N] truth for equal-length prefixes of hit indices [B,C,T].

    Each row in track_ids [B,N] belongs to one event. Negative IDs denote
    noise/padding. A mixed prefix has no valid completion under exact matching.
    Use anchors[..., None] for the initial masks. Negative row indices mark
    padded candidates, which must also be excluded from the loss.
    """
    if prefixes.ndim != 3 or not prefixes.size(-1) or track_ids.ndim != 2:
        raise ValueError("Expected track_ids [B,N] and nonempty prefixes [B,C,T].")
    if prefixes.size(0) != track_ids.size(0):
        raise ValueError("Event batch sizes must match.")
    ids = track_ids.gather(1, prefixes.flatten(1).clamp_min(0)).reshape_as(prefixes)
    first = ids[..., :1]
    clean = (first >= 0) & ((prefixes >= 0) & (ids == first)).all(dim=-1, keepdim=True)
    return clean & (track_ids[:, None, :] == first)
