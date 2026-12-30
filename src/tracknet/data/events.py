"""Prebatched event shards for the V4 hit selector."""

from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info


EVENT_FORMAT = "straw-events-v1"
HIT_COLUMNS = ["x0", "y0", "z0", "dr", "station"]


class StrawEventsDataset(IterableDataset):
    """One batch axis per event. Padding uses station 0 and row/track ID -1."""

    prebatched = True

    def __init__(self, cache_dir, batch_size, split="train", shuffle=True, seed=42):
        super().__init__()
        if split not in ("train", "validation") or batch_size < 1:
            raise ValueError("Expected train or validation and a positive event batch size.")
        root = Path(cache_dir)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle and split == "train"
        self.seed = seed
        self.iteration = 0
        metadata_path = root / "metadata.pt"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing {metadata_path}. Run scripts/preprocess_straw_events.py.")
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        if metadata.get("format") != EVENT_FORMAT or metadata.get("input_columns") != HIT_COLUMNS:
            raise ValueError("Expected an event cache from scripts/preprocess_straw_events.py.")
        self.shards = sorted((root / split).glob("shard_*.pt"))
        if not self.shards or len(self.shards) != metadata["shards"][split]:
            raise ValueError(f"Missing or inconsistent {split} event shards in {root}.")

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.iteration)
        self.iteration += 1
        shards = self.shards
        if self.shuffle:
            shards = [shards[i] for i in torch.randperm(len(shards), generator=generator)]
        worker = get_worker_info()
        if worker is not None:
            shards = shards[worker.id::worker.num_workers]
        for path in shards:
            data = torch.load(path, map_location="cpu", weights_only=True)
            size = len(data["event_ids"])
            order = torch.randperm(size, generator=generator) if self.shuffle else torch.arange(size)
            for indices in order.split(self.batch_size):
                yield {k: v.index_select(0, indices) for k, v in data.items()}
