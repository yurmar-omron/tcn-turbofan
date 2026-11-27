"""RUL prediction metrics and prediction tables."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvaluationMetrics:
    """Regression metrics for one prediction set."""

    rmse: float
    mae: float
    bias: float
    nasa_score: float


def nasa_score(true_rul: np.ndarray, predicted_rul: np.ndarray) -> float:
    """Calculate the C-MAPSS asymmetric RUL score."""
    true = np.asarray(true_rul, dtype=np.float64)
    predicted = np.asarray(predicted_rul, dtype=np.float64)
    if true.shape != predicted.shape:
        raise ValueError("true and predicted RUL values must have matching shapes")
    errors = predicted - true
    if not np.isfinite(errors).all():
        raise ValueError("RUL values must be finite")
    score = np.where(errors < 0, np.exp(-errors / 13.0) - 1.0,
                     np.exp(errors / 10.0) - 1.0)
    return float(score.sum())


def evaluate_predictions(
    true_rul: np.ndarray,
    predicted_rul: np.ndarray,
) -> EvaluationMetrics:
    """Calculate RMSE, MAE, signed bias, and NASA score."""
    true = np.asarray(true_rul, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted_rul, dtype=np.float64).reshape(-1)
    if true.shape != predicted.shape:
        raise ValueError("true and predicted RUL values must have matching shapes")
    if not true.size:
        raise ValueError("RUL arrays must not be empty")
    if not np.isfinite(true).all() or not np.isfinite(predicted).all():
        raise ValueError("RUL values must be finite")
    errors = predicted - true
    return EvaluationMetrics(
        rmse=float(np.sqrt(np.mean(errors ** 2))),
        mae=float(np.mean(np.abs(errors))),
        bias=float(np.mean(errors)),
        nasa_score=nasa_score(true, predicted),
    )


def prediction_table(
    units: list[int],
    cycles: list[int],
    true_rul: list[float],
    predicted_rul: list[float],
) -> pd.DataFrame:
    """Create one aligned prediction table."""
    lengths = {len(units), len(cycles), len(true_rul), len(predicted_rul)}
    if len(lengths) != 1:
        raise ValueError("prediction columns must have equal lengths")
    if not lengths or 0 in lengths:
        raise ValueError("prediction columns must not be empty")
    values = np.asarray(predicted_rul, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("predicted RUL values must be finite")
    return pd.DataFrame({
        "unit": units,
        "cycle": cycles,
        "true_rul": true_rul,
        "predicted_rul": predicted_rul,
        "error": np.asarray(predicted_rul) - np.asarray(true_rul),
    })
