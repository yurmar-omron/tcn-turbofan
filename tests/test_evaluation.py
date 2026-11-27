"""Tests for FD001 RUL evaluation metrics."""

import numpy as np
import pytest

from functions.turbofan.evaluation import (
    evaluate_predictions,
    nasa_score,
    prediction_table,
)


def test_evaluation_metrics_against_known_values() -> None:
    true = np.array([10.0, 20.0])
    predicted = np.array([12.0, 18.0])
    metrics = evaluate_predictions(true, predicted)
    assert metrics.rmse == pytest.approx(np.sqrt(4.0))
    assert metrics.mae == pytest.approx(2.0)
    assert metrics.bias == pytest.approx(0.0)
    assert metrics.nasa_score > 0.0


def test_prediction_table_aligns_metadata() -> None:
    table = prediction_table(
        [1, 2],
        [30, 31],
        [12.0, 20.0],
        [10.0, 22.0],
    )
    assert table.columns.tolist() == [
        "unit",
        "cycle",
        "true_rul",
        "predicted_rul",
        "error",
    ]
    assert table["error"].tolist() == [-2.0, 2.0]


def test_evaluation_rejects_mismatched_or_empty_values() -> None:
    with pytest.raises(ValueError, match="matching"):
        evaluate_predictions(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="empty"):
        evaluate_predictions(np.array([]), np.array([]))


def test_nasa_score_rejects_broadcastable_shapes() -> None:
    with pytest.raises(ValueError, match="matching"):
        nasa_score(np.array([1.0, 2.0]), np.array(1.0))
