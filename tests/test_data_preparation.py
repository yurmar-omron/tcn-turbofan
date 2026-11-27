"""Tests for FD001 data validation and leakage-safe preprocessing."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from functions.turbofan.config import PreparationConfig
from functions.turbofan.data import (
    FD001Data,
    SENSOR_COLUMNS,
    TRAJECTORY_COLUMNS,
    load_fd001,
)
from functions.turbofan.preprocessing import (
    calculate_training_rul,
    load_preparation,
    prepare_fd001,
    save_preparation,
    split_engine_ids,
)


def _trajectories(units: range, cycles: int) -> pd.DataFrame:
    rows = []
    for unit in units:
        for cycle in range(1, cycles + 1):
            sensors = [1.0] * len(SENSOR_COLUMNS)
            sensors[0] = unit * 10 + cycle
            sensors[1] = cycle * 2
            rows.append([unit, cycle, 0.0, 0.0, 0.0, *sensors])
    return pd.DataFrame(rows, columns=TRAJECTORY_COLUMNS)


@pytest.fixture
def data() -> FD001Data:
    return FD001Data(
        train=_trajectories(range(1, 6), 6),
        test=_trajectories(range(1, 3), 2),
        test_rul=pd.Series(
            [7, 11], index=pd.Index([1, 2], name="unit"), name="rul"
        ),
    )


def _write_data(path: Path, data: FD001Data) -> None:
    data.train.to_csv(
        path / "train_FD001.txt", sep=" ", header=False, index=False
    )
    data.test.to_csv(
        path / "test_FD001.txt", sep=" ", header=False, index=False
    )
    data.test_rul.to_csv(path / "RUL_FD001.txt", header=False, index=False)


def test_loads_sorts_and_aligns_labels(
    tmp_path: Path, data: FD001Data
) -> None:
    shuffled = FD001Data(
        data.train.iloc[::-1], data.test.iloc[::-1], data.test_rul
    )
    _write_data(tmp_path, shuffled)
    loaded = load_fd001(tmp_path)
    assert loaded.train[["unit", "cycle"]].iloc[0].tolist() == [1, 1]
    assert loaded.test_rul.to_dict() == {1: 7, 2: 11}
    assert tuple(loaded.train.columns) == TRAJECTORY_COLUMNS


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "duplicate unit/cycle"),
        ("gap", "nonconsecutive"),
        ("nonfinite", "finite"),
        ("noninteger", "positive integers"),
        ("bad_columns", "26 columns"),
        ("missing_label", "label count"),
        ("invalid_label", "nonnegative integers"),
        ("test_ids", "consecutive starting at 1"),
    ],
)
def test_invalid_input_is_rejected(
    tmp_path: Path, data: FD001Data, mutation: str, message: str
) -> None:
    _write_data(tmp_path, data)
    train_path = tmp_path / "train_FD001.txt"
    test_path = tmp_path / "test_FD001.txt"
    if mutation == "duplicate":
        frame = pd.concat(
            [data.train, data.train.iloc[[0]]], ignore_index=True
        )
    elif mutation == "gap":
        frame = data.train.drop(index=1)
    elif mutation == "nonfinite":
        frame = data.train.copy()
        frame["sensor_1"] = frame["sensor_1"].astype(float)
        frame.loc[0, "sensor_1"] = np.inf
    elif mutation == "noninteger":
        frame = data.train.copy()
        frame["cycle"] = frame["cycle"].astype(float)
        frame.loc[0, "cycle"] = 1.5
    elif mutation == "bad_columns":
        frame = data.train.iloc[:, :-1]
    else:
        frame = None
    if frame is not None:
        frame.to_csv(train_path, sep=" ", header=False, index=False)
    if mutation == "missing_label":
        (tmp_path / "RUL_FD001.txt").write_text("7\n", encoding="utf-8")
    elif mutation == "invalid_label":
        (tmp_path / "RUL_FD001.txt").write_text("7\n-1\n", encoding="utf-8")
    elif mutation == "test_ids":
        test = data.test.copy()
        test["unit"] += 1
        test.to_csv(test_path, sep=" ", header=False, index=False)
    with pytest.raises(ValueError, match=message):
        load_fd001(tmp_path)


def test_rul_and_engine_split_are_reproducible(data: FD001Data) -> None:
    labeled = calculate_training_rul(data.train)
    assert "rul" not in data.train
    assert labeled.loc[labeled["unit"] == 1, "rul"].tolist() == [
        5, 4, 3, 2, 1, 0
    ]
    config = PreparationConfig(window_size=3)
    split = split_engine_ids(data.train["unit"].to_numpy(), config)
    assert split == split_engine_ids(data.train["unit"].to_numpy(), config)
    assert len(split[0]) == 4 and len(split[1]) == 1
    assert not set(split[0]) & set(split[1])


def test_fitting_uses_only_training_engines(data: FD001Data) -> None:
    config = PreparationConfig(window_size=3)
    first = prepare_fd001(data, config)
    changed_train = data.train.copy()
    validation_mask = changed_train["unit"].isin(first.validation_units)
    changed_train.loc[validation_mask, "sensor_1"] += 1_000_000
    changed_train.loc[validation_mask, "sensor_3"] = np.arange(
        validation_mask.sum()
    )
    changed = prepare_fd001(
        FD001Data(changed_train, data.test, data.test_rul), config
    )
    assert first.feature_names == ("sensor_1", "sensor_2")
    assert changed.feature_names == first.feature_names
    np.testing.assert_array_equal(changed.scaler.center_, first.scaler.center_)
    np.testing.assert_array_equal(changed.scaler.scale_, first.scaler.scale_)


def test_windows_padding_targets_and_endpoints(data: FD001Data) -> None:
    prepared = prepare_fd001(data, PreparationConfig(window_size=3, rul_cap=2))
    first = prepared.train_windows[0]
    assert first.features.shape == (2, 3)
    np.testing.assert_array_equal(first.features[:, 0], first.features[:, 1])
    np.testing.assert_array_equal(first.features[:, 1], first.features[:, 2])
    assert first.cycle == 1 and first.true_rul == 5 and first.target == 2
    fourth = prepared.train_windows[3]
    assert fourth.unit == first.unit and fourth.cycle == 4
    sequence = prepared.train_windows.sequences[0]
    np.testing.assert_array_equal(fourth.features, sequence.features[1:4].T)
    assert len(prepared.train_windows) == 24
    assert len(prepared.validation_windows) == 6
    assert prepared.validation_windows[0].target == 5
    assert prepared.validation_final_windows[0].true_rul == 0
    truncated = prepared.validation_truncated_windows[0]
    assert 3 <= truncated.cycle < 6
    assert truncated.true_rul == 6 - truncated.cycle
    assert prepared.validation_endpoints[truncated.unit] == truncated.cycle
    test_endpoints = [
        (item.unit, item.cycle, item.true_rul)
        for item in prepared.test_final_windows
    ]
    assert test_endpoints == [
        (1, 2, 7.0), (2, 2, 11.0)
    ]
    test_window = prepared.test_final_windows[0].features
    np.testing.assert_array_equal(test_window[:, 0], test_window[:, 1])


def test_short_validation_engine_fails_explicitly(data: FD001Data) -> None:
    with pytest.raises(ValueError, match="pseudo-truncated"):
        prepare_fd001(data, PreparationConfig(window_size=6))


def test_saved_artifacts_reproduce_windows_and_do_not_overwrite(
    tmp_path: Path, data: FD001Data
) -> None:
    config = PreparationConfig(window_size=3)
    original = prepare_fd001(data, config)
    save_preparation(original, tmp_path)
    metadata = json.loads(
        (tmp_path / "preparation.json").read_text(encoding="utf-8")
    )
    assert metadata["features"] == list(original.feature_names)
    assert isinstance(
        joblib.load(tmp_path / "scaler.joblib").center_, np.ndarray
    )
    artifacts = load_preparation(tmp_path)
    restored = prepare_fd001(data, config, artifacts)
    assert restored.validation_endpoints == original.validation_endpoints
    assert restored.train_units == original.train_units
    for dataset_name in (
        "train_windows", "validation_windows", "validation_final_windows",
        "validation_truncated_windows", "test_final_windows",
    ):
        left = getattr(original, dataset_name)
        right = getattr(restored, dataset_name)
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert (first.unit, first.cycle, first.target) == (
                second.unit, second.cycle, second.target
            )
            np.testing.assert_array_equal(first.features, second.features)
    with pytest.raises(FileExistsError):
        save_preparation(original, tmp_path)
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_fd001(data, PreparationConfig(window_size=2), artifacts)


@pytest.mark.parametrize(
    ("window_size", "train_fraction", "seed", "rul_cap"),
    [(0, 0.8, 42, None), (30, 1.0, 42, None), (30, 0.8, -1, None),
     (30, 0.8, 42, 0.0)],
)
def test_invalid_configuration(
    window_size: int, train_fraction: float, seed: int, rul_cap: float | None
) -> None:
    with pytest.raises(ValueError):
        PreparationConfig(window_size, train_fraction, seed, rul_cap)
