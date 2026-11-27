"""Configuration for FD001 data preparation."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PreparationConfig:
    """Settings for the reproducible FD001 preparation baseline."""

    window_size: int = 30
    train_fraction: float = 0.8
    seed: int = 42
    rul_cap: float | None = None

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be positive")
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be between 0 and 1")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.rul_cap is not None and (
            not math.isfinite(self.rul_cap) or self.rul_cap <= 0
        ):
            raise ValueError("rul_cap must be finite and positive")


@dataclass(frozen=True)
class TCNConfig:
    """Validated configuration for the FD001 TCN baseline."""

    channels: tuple[int, ...] = (15, 32, 32, 32)
    kernel_size: int = 3
    dropout: float = 0.1
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 12
    seed: int = 42
    rul_cap: float | None = None

    def __post_init__(self) -> None:
        if len(self.channels) < 2 or any(channel <= 0 for channel in self.channels):
            raise ValueError("channels must contain at least two positive values")
        if self.channels[0] != 15:
            raise ValueError("the TCN input channel count must be 15")
        if self.kernel_size < 2:
            raise ValueError("kernel_size must be at least 2")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.max_epochs < 1 or self.patience < 1:
            raise ValueError("max_epochs and patience must be positive")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.rul_cap is not None and (
            not math.isfinite(self.rul_cap) or self.rul_cap <= 0
        ):
            raise ValueError("rul_cap must be finite and positive")
