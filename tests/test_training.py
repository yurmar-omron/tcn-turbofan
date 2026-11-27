"""Tests for deterministic TCN training."""

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from functions.turbofan import training
from functions.turbofan.config import TCNConfig
from functions.turbofan.evaluation import EvaluationMetrics
from functions.turbofan.training import train_model


def _loader(batch_size: int) -> DataLoader:
    features = torch.randn(8, 15, 30)
    targets = torch.arange(8, dtype=torch.float32)
    return DataLoader(
        [
            {
                "features": features[index],
                "target": targets[index],
                "true_rul": targets[index],
                "unit": index + 1,
                "cycle": 30,
            }
            for index in range(8)
        ],
        batch_size=batch_size,
        shuffle=False,
    )


def test_training_one_epoch_smoke(tmp_path: Path) -> None:
    config = TCNConfig(
        channels=(15, 16, 16),
        batch_size=4,
        max_epochs=1,
        patience=1,
        seed=7,
    )
    result = train_model(
        config,
        _loader(config.batch_size),
        _loader(config.batch_size),
        tmp_path,
    )
    assert result.best_epoch == 1
    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    assert next(result.model.parameters()).device.type == expected_device
    assert result.history[0]["epoch"] == 1
    assert (tmp_path / "model.pt").is_file()
    assert (tmp_path / "training_history.json").is_file()


def test_training_restores_best_epoch_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original_predict = training.predict_batches
    states: list[dict[str, torch.Tensor]] = []

    def capture_predictions(
        model: nn.Module, loader: DataLoader, device: torch.device
    ) -> dict[str, list]:
        states.append({
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        })
        return original_predict(model, loader, device)

    scores = iter((1.0, 2.0))
    monkeypatch.setattr(training, "predict_batches", capture_predictions)
    monkeypatch.setattr(
        training,
        "evaluate_predictions",
        lambda *_: EvaluationMetrics(next(scores), 0.0, 0.0, 0.0),
    )
    config = TCNConfig(channels=(15, 2), max_epochs=2, patience=2, dropout=0.0)
    result = train_model(config, _loader(8), _loader(8), tmp_path)

    assert result.best_epoch == 1
    assert next(result.model.parameters()).device.type == "cpu"
    assert any(
        not torch.equal(states[0][key], states[1][key]) for key in states[0]
    )
    for key, value in result.model.state_dict().items():
        assert torch.equal(value.cpu(), states[0][key])
    saved = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=True)
    for key, value in saved["state_dict"].items():
        assert torch.equal(value, states[0][key])
