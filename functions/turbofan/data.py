"""Loading and validation for NASA C-MAPSS FD001 data."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SETTING_COLUMNS = tuple(f"setting_{number}" for number in range(1, 4))
SENSOR_COLUMNS = tuple(f"sensor_{number}" for number in range(1, 22))
TRAJECTORY_COLUMNS = ("unit", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS)


@dataclass(frozen=True)
class FD001Data:
    """Validated FD001 trajectories and final test-engine RUL labels."""

    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series


def _read_numeric_table(path: Path, expected_columns: int) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.empty or frame.shape[1] != expected_columns:
        raise ValueError(
            f"{path}: expected a nonempty table with "
            f"{expected_columns} columns; "
            f"got shape {frame.shape}"
        )
    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: non-numeric data") from exc
    if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path}: values must be finite")
    return frame


def _load_trajectories(path: Path) -> pd.DataFrame:
    frame = _read_numeric_table(path, len(TRAJECTORY_COLUMNS))
    frame.columns = TRAJECTORY_COLUMNS
    for column in ("unit", "cycle"):
        values = frame[column].to_numpy(dtype=np.float64)
        if np.any(values <= 0) or np.any(values != np.floor(values)):
            raise ValueError(
                f"{path}: {column} must contain positive integers"
            )
        frame[column] = frame[column].astype(np.int64)
    if frame.duplicated(["unit", "cycle"]).any():
        raise ValueError(f"{path}: duplicate unit/cycle observations")
    frame = frame.sort_values(["unit", "cycle"]).reset_index(drop=True)
    for unit, group in frame.groupby("unit", sort=True):
        cycles = group["cycle"].to_numpy()
        if cycles[0] != 1 or np.any(np.diff(cycles) != 1):
            raise ValueError(
                f"{path}: unit {unit} has nonconsecutive cycles from 1"
            )
    return frame


def load_fd001(data_dir: Path) -> FD001Data:
    """Load FD001 data and align test labels to sorted unit IDs."""
    data_dir = Path(data_dir)
    train = _load_trajectories(data_dir / "train_FD001.txt")
    test = _load_trajectories(data_dir / "test_FD001.txt")
    labels = _read_numeric_table(data_dir / "RUL_FD001.txt", 1).iloc[:, 0]
    units = np.sort(test["unit"].unique())
    if not np.array_equal(units, np.arange(1, len(units) + 1)):
        raise ValueError("test unit IDs must be consecutive starting at 1")
    if len(labels) != len(units):
        raise ValueError(
            "test RUL label count must equal the number of test units"
        )
    if (labels < 0).any() or (labels != np.floor(labels)).any():
        raise ValueError("test RUL labels must be nonnegative integers")
    test_rul = pd.Series(
        labels.to_numpy(dtype=np.int64),
        index=pd.Index(units, name="unit"),
        name="rul",
    )
    return FD001Data(train=train, test=test, test_rul=test_rul)
