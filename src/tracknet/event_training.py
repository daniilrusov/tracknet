"""Joint training of first-hit masks and recurrent refinements on whole events."""

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F
from torchmetrics.classification import BinaryPrecision, BinaryRecall

from .event_model import EventHitSelector, membership_targets
from .model import StrawTrackNET


def prefix_targets(paths, hit_count):
    """Union of all compatible tracks, with one loss term per distinct prefix."""
    # [batch, track, other track, prefix length]. Once two paths diverge,
    # sharing a later hit must not make their histories equivalent again.
    rows = paths[..., :-1]
    same = (rows[:, :, None] == rows[:, None, :]).cumprod(-1).bool()
    index = torch.arange(paths.size(1), device=paths.device)
    earlier = index[:, None] > index
    unique = (rows >= 0) & ~(same & earlier[..., None]).any(2)
    members = paths.new_zeros((*paths.shape[:2], hit_count + 1), dtype=torch.float32)
    members.scatter_(2, paths + 1, 1.)
    labels = same.permute(0, 3, 1, 2).float() @ members[:, None, :, 1:]
    return labels.transpose(1, 2) > 0, unique


def masked_bce(logits, labels, valid, positive_weight):
    # Padding has -inf logits. Remove it before BCE, including for empty masks.
    scores = logits.masked_fill(~valid, 0).float()
    loss = F.binary_cross_entropy_with_logits(
        scores, labels.expand_as(scores).float(), reduction="none", pos_weight=positive_weight
    )
    return (loss * valid).sum() / valid.sum().clamp_min(1)


class EventTrackNETModule(pl.LightningModule):
    def __init__(self, hidden_features=256, num_layers=2, width=128, num_heads=4,
                 learning_rate=0.0003, positive_weight=1.0, negative_weight=0.25,
                 threshold=0.5, continuous_feature_center=(0., 0., 1320., 2.5),
                 encoder_layers=1):
        super().__init__()
        if not 0 < threshold < 1 or positive_weight <= 0 or negative_weight < 0:
            raise ValueError("Invalid hit threshold or loss weights.")
        # Keep checkpoint hyperparameters independent of Hydra's ListConfig.
        continuous_feature_center = tuple(continuous_feature_center)
        self.save_hyperparameters()
        self.backbone = StrawTrackNET(
            hidden_features=hidden_features, num_layers=num_layers,
            continuous_feature_center=continuous_feature_center, num_tubes=1456,
        )
        # Reuse the original local hit embedding and GRU only.
        self.backbone.tube_classifier = nn.Identity()
        self.selector = EventHitSelector(
            self.backbone.rnn_input_features, hidden_features, width, num_heads, encoder_layers
        )
        self.register_buffer("pos_weight", torch.tensor(float(positive_weight)))
        self.hit_metrics = nn.ModuleDict({
            f"{stage}_{name}": metric(threshold=threshold)
            for stage in ("start", "next")
            for name, metric in (("precision", BinaryPrecision), ("recall", BinaryRecall))
        })

    def encode_event(self, hits):
        local = self.backbone.encode_inputs(hits)
        stations = hits[..., 4]
        return local, self.selector.encode_event(local, stations != 0, stations=stations)

    def forward(self, hits, anchors):
        """Initial mask logits [events, anchors, hits] without truth input."""
        _, memory = self.encode_event(hits)
        return self.selector.start_tracks(memory, anchors)

    def _log_hit_metrics(self, stage, logits, labels, mask):
        probs = logits[mask].detach().float().sigmoid()
        target = labels.expand_as(logits)[mask].long()
        for name in ("precision", "recall"):
            metric = self.hit_metrics[f"{stage}_{name}"]
            metric.update(probs, target)
            self.log(f"val_{stage}_hit_{name}", metric, on_step=False, on_epoch=True)

    def losses(self, batch, *, metrics=False):
        hits, paths = batch["hits"], batch["paths"]
        station = hits[..., 4]
        local, memory = self.encode_event(hits)
        anchors = paths[..., 0]
        start = self.selector.start_tracks(memory, anchors)
        if batch["track_ids"].ndim == 3:
            targets, unique = prefix_targets(paths, hits.size(1))
            labels, refined_labels = targets[:, :, 0], targets[:, :, 1:]
        else:
            labels = membership_targets(batch["track_ids"], anchors[..., None])
            refined_labels = labels[:, :, None, :]
            unique = paths[..., :-1] >= 0
        valid = unique[..., :1] & (station[:, None, :] > 1)
        initial_loss = masked_bce(start, labels, valid, self.pos_weight)

        # One causal GRU pass covers all true prefixes of lengths 2..7.
        # No future truth information enters an earlier query.
        events = torch.arange(len(hits), device=hits.device)[:, None, None]
        rows = paths[..., :-1]
        history = local[events, rows.clamp_min(0)]
        states, _ = self.backbone.rnn(history.flatten(0, 1))
        states = states[:, 1:].unflatten(0, anchors.shape)
        refined = self.selector(memory, states.flatten(1, 2)).unflatten(1, states.shape[1:3])
        ends = rows[..., 1:]
        last_station = station[events, ends.clamp_min(0)]
        delta = station[:, None, None, :] - last_station[..., None]
        future = unique[..., 1:, None] & (delta > 0)
        refinement_loss = masked_bce(refined, refined_labels, future, self.pos_weight)

        if metrics:
            self._log_hit_metrics("start", start, labels, valid)
            self._log_hit_metrics("next", refined, refined_labels, future & (delta == 1))

        losses = {"start": initial_loss, "refine": refinement_loss}
        if self.hparams.negative_weight:
            # One hard false continuation per anchor, without a Cartesian product.
            # An incorrect prefix must reject every subsequent hit.
            wrong = valid & ~labels & (station[:, None, :] == 2)
            hardest = start.detach().masked_fill(~wrong, -torch.inf).argmax(-1)
            bad_paths = torch.stack((anchors, hardest), dim=-1)
            bad_history = local[events, bad_paths.clamp_min(0)]
            bad_states, _ = self.backbone.rnn(bad_history.flatten(0, 1))
            bad = self.selector(memory, bad_states[:, -1].unflatten(0, anchors.shape))
            mask = wrong.any(-1, keepdim=True) & (station[:, None, :] > 2)
            losses["negative"] = masked_bce(bad, torch.zeros_like(bad), mask, self.pos_weight)
        return losses

    def _step(self, batch, stage):
        parts = self.losses(batch, metrics=stage == "val")
        total = parts["start"] + parts["refine"] + self.hparams.negative_weight * parts.get("negative", 0)
        size = len(batch["hits"])
        self.log(f"{stage}_loss", total, batch_size=size, prog_bar=True,
                 on_step=False, on_epoch=True)
        for name, value in parts.items():
            self.log(f"{stage}_{name}_loss", value, batch_size=size, on_step=False, on_epoch=True)
        return total

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.3, patience=5, threshold=1e-4, threshold_mode="abs", min_lr=1e-6
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}
