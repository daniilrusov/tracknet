"""Free-running reconstruction from measured hits of a single DriftSim event."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import torch

from .data.events import HIT_COLUMNS
from .straw_geometry import V3_TUBE_COUNTS

if TYPE_CHECKING:
    from .event_training import EventTrackNETModule


class EventTrackNETInference:
    """Start one path per station 1 hit, then keep at most one hit per station.

    Each path stops at the first empty station or failed threshold. Different
    paths can share a hit, as in the tube benchmark. No truth IDs are required.
    """

    def __init__(self, model: EventTrackNETModule, *, threshold: float | None = None,
                 min_hits: int = 5):
        self.threshold = float(model.hparams.threshold if threshold is None else threshold)
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be strictly between 0 and 1.")
        if not 2 <= min_hits <= len(V3_TUBE_COUNTS):
            raise ValueError("min_hits must be between 2 and 8.")
        self.min_hits = min_hits
        self.model = model.eval()

    @torch.inference_mode()
    def __call__(self, event: pd.DataFrame) -> list[list[int]]:
        """Return positional row indices in station order, independent of DataFrame index."""
        if event.empty:
            return []
        if "ev_id" in event and event["ev_id"].nunique() > 1:
            raise ValueError("Expected hits from a single event.")
        station = event["station"].to_numpy()
        rows = [(station == s).nonzero()[0] for s in range(1, len(V3_TUBE_COUNTS) + 1)]
        if not len(rows[0]) or not len(rows[1]):
            return []

        parameter = next(self.model.parameters())
        hits = torch.as_tensor(event[HIT_COLUMNS].to_numpy(), dtype=parameter.dtype,
                               device=parameter.device)
        local, memory = self.model.encode_event(hits[None])
        anchors = torch.as_tensor(rows[0], device=hits.device)
        active = anchors[:, None]
        logits = self.model.selector.start_tracks(memory, anchors[None])[0]
        state = None
        completed = []
        for index, station_rows in enumerate(rows[1:], start=1):
            if not len(station_rows):
                break
            choices = torch.as_tensor(station_rows, device=hits.device)
            best, column = logits.index_select(1, choices).max(dim=1)
            keep = best.float().sigmoid() >= self.threshold
            if active.size(1) >= self.min_hits:
                completed.extend(active[~keep].tolist())
            parents = keep.nonzero(as_tuple=True)[0]
            if not len(parents):
                return completed
            selected = choices[column[parents]]
            active = torch.cat((active[parents], selected[:, None]), dim=1)
            if index == len(rows) - 1 or not len(rows[index + 1]):
                break

            # Seed the GRU with the first two hits. Later calls consume only
            # the new measurement and the state of the surviving parent.
            if state is None:
                inputs = local[0, active]
            else:
                state = state.index_select(1, parents)
                inputs = local[0, selected, None]
            history, state = self.model.backbone.rnn(inputs, state)
            logits = self.model.selector(memory, history[None, :, -1])[0]

        if active.size(1) >= self.min_hits:
            completed.extend(active.tolist())
        return completed
