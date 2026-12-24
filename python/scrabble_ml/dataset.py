"""Zero-copy memory-mapped PyTorch Dataset for C++ PositionRecord shards.

Why contiguous train/val split (instead of random position-level shuffling)?
    `scrabble_sim` flushes complete games contiguously. Randomly splitting individual
    positions would put Turn 12 of Game #42 in Train and Turn 13 of Game #42 in Val
    (data leakage!). Taking the first (1 - val_ratio) contiguous records for training
    and the last val_ratio for validation keeps entire games strictly separated!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import RECORD_DTYPE, extract_board_planes, extract_scalar_features


class ScrabbleDataset(Dataset):
    """PyTorch Dataset backed by a memory-mapped `.bin` PositionRecord file.

    Using a custom `collate_fn` (or batched `__getitems__`) lets NumPy extract features
    for an entire batch of 1,024 positions in vectorized C instead of 1,024 Python calls!
    """

    def __init__(
        self,
        bin_path: str | Path,
        start_idx: int = 0,
        end_idx: int | None = None,
        include_board: bool = True,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.include_board = include_board
        self._mmap = np.memmap(self.bin_path, dtype=RECORD_DTYPE, mode="r")
        total = len(self._mmap)
        self.start = start_idx
        self.end = total if end_idx is None else min(end_idx, total)
        self.records = self._mmap[self.start : self.end]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.records[idx]

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        """Fast vectorized batch fetch (invoked automatically by PyTorch DataLoader!)."""
        batch = self.records[indices]
        scalars = torch.from_numpy(extract_scalar_features(batch))
        win_target = torch.from_numpy(batch["won"].astype(np.float32) * 0.5)  # {0,1,2} -> {0.0,0.5,1.0}
        spread_target = torch.from_numpy(batch["final_spread"].astype(np.float32) / 100.0)

        out = {
            "scalars": scalars,
            "win": win_target,
            "spread": spread_target,
        }
        if self.include_board:
            out["board"] = torch.from_numpy(extract_board_planes(batch))
        return out


def passthrough_collate(batch):
    """Identity collate_fn used with `ScrabbleDataset.__getitems__`."""
    return batch


def load_train_val_datasets(
    bin_path: str | Path,
    val_ratio: float = 0.1,
    include_board: bool = True,
    max_records: int | None = None,
) -> tuple[ScrabbleDataset, ScrabbleDataset]:
    """Create contiguous, leakage-free train and validation datasets."""
    mmap = np.memmap(bin_path, dtype=RECORD_DTYPE, mode="r")
    total = len(mmap) if max_records is None else min(len(mmap), max_records)
    del mmap

    split_idx = max(1, int(total * (1.0 - val_ratio)))
    train_ds = ScrabbleDataset(bin_path, start_idx=0, end_idx=split_idx, include_board=include_board)
    val_ds = ScrabbleDataset(bin_path, start_idx=split_idx, end_idx=total, include_board=include_board)
    return train_ds, val_ds
