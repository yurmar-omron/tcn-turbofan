"""Deterministic PyTorch training for the FD001 TCN baseline."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import TCNConfig
from .evaluation import evaluate_predictions
from .models.tcn import TurbofanTCN


@dataclass(frozen=True)
class TrainingResult:
    """In-memory result from a TCN training run."""

    model: TurbofanTCN
    history: list[dict[str, float | int]]
    best_epoch: int
    best_validation_rmse: float


def set_reproducible_seed(seed: int) -> None:
    """Set seeds and deterministic flags for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends.cudnn, "benchmark"):
        torch.backends.cudnn.benchmark = False


def predict_batches(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, list]:
    """Return predictions and metadata without modifying the model."""
    model.eval()
    predictions: list[float] = []
    true_ruls: list[float] = []
    units: list[int] = []
    cycles: list[int] = []
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device, non_blocking=True)
            outputs = model(features).detach().cpu().numpy()
            predictions.extend(outputs.astype(float).tolist())
            true_ruls.extend(batch["true_rul"].numpy().astype(float).tolist())
            units.extend(int(value) for value in batch["unit"])
            cycles.extend(int(value) for value in batch["cycle"])
    return {
        "units": units,
        "cycles": cycles,
        "true_rul": true_ruls,
        "predicted_rul": predictions,
    }


def train_model(
    config: TCNConfig,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    output_dir: Path,
) -> TrainingResult:
    """Train a TCN, stop early, restore the best model, and save outputs."""
    set_reproducible_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TurbofanTCN(
        config.channels,
        config.kernel_size,
        config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_state = None
    best_epoch = 0
    best_validation_rmse = float("inf")
    patience_counter = 0

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_samples = 0
        for batch in train_loader:
            features = batch["features"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            batch_count = targets.size(0)
            train_loss_total += float(loss.detach().cpu()) * batch_count
            train_samples += batch_count

        validation = predict_batches(model, validation_loader, device)
        validation_metrics = evaluate_predictions(
            np.asarray(validation["true_rul"]),
            np.asarray(validation["predicted_rul"]),
        )
        training_loss = train_loss_total / max(train_samples, 1)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": training_loss,
            "validation_rmse": validation_metrics.rmse,
            "validation_mae": validation_metrics.mae,
            "validation_nasa": validation_metrics.nasa_score,
        }
        history.append(row)
        if validation_metrics.rmse < best_validation_rmse:
            best_validation_rmse = validation_metrics.rmse
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            break

    if best_state is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)

    torch.save({
        "state_dict": best_state,
        "config": asdict(config),
        "best_epoch": best_epoch,
        "best_validation_rmse": best_validation_rmse,
    }, output_dir / "model.pt")
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
        file.write("\n")

    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_rmse=best_validation_rmse,
    )
