"""Tests for the FD001 temporal convolutional network."""

import pytest
import torch

from functions.turbofan.config import TCNConfig
from functions.turbofan.models.tcn import TemporalBlock, TurbofanTCN


def test_tcn_output_shape_and_receptive_field() -> None:
    model = TurbofanTCN((15, 32, 32, 32), kernel_size=3, dropout=0.1)
    inputs = torch.randn(4, 15, 30)
    assert model(inputs).shape == (4,)
    assert model.receptive_field == 29


def test_tcn_accepts_feature_and_time_dimensions() -> None:
    model = TurbofanTCN((15, 16, 16), kernel_size=3, dropout=0.0)
    output = model(torch.randn(2, 15, 30))
    assert output.shape == (2,)
    assert torch.isfinite(output).all()


def test_tcn_is_causal_at_the_final_output() -> None:
    model = TemporalBlock(15, 16, kernel_size=3, dilation=1, dropout=0.0).eval()
    inputs = torch.randn(1, 15, 30)
    changed = inputs.clone()
    changed[:, :, 26:] = 1000.0
    original = model(inputs)
    altered = model(changed)
    assert torch.allclose(original[:, :, :25], altered[:, :, :25], atol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"channels": (12, 32)}, "15"),
        ({"kernel_size": 1}, "kernel_size"),
        ({"dropout": 1.0}, "dropout"),
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"rul_cap": 0.0}, "rul_cap"),
    ],
)
def test_invalid_tcn_configuration(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TCNConfig(**kwargs)
