"""PyTorch adapters for Milestone 1 window datasets."""

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .preprocessing import WindowDataset


class WindowAdapter(Dataset):
    """Expose WindowDataset samples as tensors and metadata."""

    def __init__(self, windows: WindowDataset) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Tensor | int | float]:
        sample = self.windows[index]
        return {
            "features": torch.from_numpy(np.asarray(sample.features, dtype=np.float32)),
            "target": torch.tensor(sample.target, dtype=torch.float32),
            "true_rul": torch.tensor(sample.true_rul, dtype=torch.float32),
            "unit": sample.unit,
            "cycle": sample.cycle,
        }


def window_loaders(
    train_windows: WindowDataset,
    validation_windows: WindowDataset,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    """Build reproducible shuffled training and ordered validation loaders."""
    generator = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        WindowAdapter(train_windows),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=pin_memory,
    )
    validation_loader = DataLoader(
        WindowAdapter(validation_windows),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
    return train_loader, validation_loader
