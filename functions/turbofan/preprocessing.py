"""Leakage-safe FD001 splitting, scaling, and sequence generation."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterator

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from .config import PreparationConfig
from .data import FD001Data, SENSOR_COLUMNS


@dataclass(frozen=True)
class WindowSample:
    """One sensor-by-time window with its engine, cycle, and RUL targets."""

    features: np.ndarray
    unit: int
    cycle: int
    target: float
    true_rul: float


@dataclass(frozen=True)
class EngineSequence:
    """Scaled observations and unmodified RUL targets for one engine."""

    unit: int
    cycles: np.ndarray
    features: np.ndarray
    rul: np.ndarray


class WindowDataset:
    """Lazily construct windows without crossing engine boundaries."""

    def __init__(
        self,
        sequences: list[EngineSequence],
        endpoints: list[tuple[int, int]],
        window_size: int,
        rul_cap: float | None = None,
    ) -> None:
        self.sequences = sequences
        self.endpoints = endpoints
        self.window_size = window_size
        self.rul_cap = rul_cap

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.endpoints)

    def __getitem__(self, index: int) -> WindowSample:
        """Return a channel-first window and its endpoint metadata."""
        sequence_index, end = self.endpoints[index]
        sequence = self.sequences[sequence_index]
        start = max(0, end + 1 - self.window_size)
        window = sequence.features[start:end + 1]
        missing = self.window_size - len(window)
        if missing:
            window = np.concatenate(
                (np.repeat(sequence.features[:1], missing, axis=0), window),
                axis=0,
            )
        true_rul = float(sequence.rul[end])
        target = (
            min(true_rul, self.rul_cap)
            if self.rul_cap is not None else true_rul
        )
        return WindowSample(
            features=window.T.copy(),
            unit=sequence.unit,
            cycle=int(sequence.cycles[end]),
            target=target,
            true_rul=true_rul,
        )

    def __iter__(self) -> Iterator[WindowSample]:
        """Iterate through windows in engine and cycle order."""
        for index in range(len(self)):
            yield self[index]


@dataclass(frozen=True)
class PreparationArtifacts:
    """Fitted scaler, feature order, and deterministic engine assignments."""

    config: PreparationConfig
    feature_names: tuple[str, ...]
    scaler: RobustScaler
    train_units: tuple[int, ...]
    validation_units: tuple[int, ...]
    validation_endpoints: dict[int, int]


@dataclass(frozen=True)
class PreparedFD001:
    """Prepared datasets and training-fitted preprocessing artifacts."""

    config: PreparationConfig
    feature_names: tuple[str, ...]
    scaler: RobustScaler
    train_units: tuple[int, ...]
    validation_units: tuple[int, ...]
    validation_endpoints: dict[int, int]
    train_windows: WindowDataset
    validation_windows: WindowDataset
    validation_final_windows: WindowDataset
    validation_truncated_windows: WindowDataset
    test_final_windows: WindowDataset


def calculate_training_rul(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with uncapped RUL relative to each final cycle."""
    result = frame.copy()
    result["rul"] = (
        result.groupby("unit")["cycle"].transform("max") - result["cycle"]
    )
    return result


def split_engine_ids(
    units: np.ndarray, config: PreparationConfig
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Split distinct engine IDs deterministically, never individual rows."""
    unique_units = np.sort(np.unique(units))
    train_count = int(len(unique_units) * config.train_fraction)
    if train_count == 0 or train_count == len(unique_units):
        raise ValueError(
            "split must contain at least one engine in each partition"
        )
    shuffled = np.random.default_rng(config.seed).permutation(unique_units)
    train_units = tuple(sorted(int(unit) for unit in shuffled[:train_count]))
    validation_units = tuple(
        sorted(int(unit) for unit in shuffled[train_count:])
    )
    return train_units, validation_units


def _sequences(
    frame: pd.DataFrame, features: tuple[str, ...], scaler: RobustScaler
) -> list[EngineSequence]:
    result = []
    for unit, group in frame.groupby("unit", sort=True):
        if not isinstance(unit, (int, np.integer)):
            raise ValueError(f"invalid engine unit ID: {unit!r}")
        group = group.sort_values("cycle")
        scaled = scaler.transform(group.loc[:, list(features)]).astype(
            np.float32
        )
        result.append(
            EngineSequence(
                unit=int(unit),
                cycles=group["cycle"].to_numpy(dtype=np.int64),
                features=scaled,
                rul=group["rul"].to_numpy(dtype=np.float64),
            )
        )
    return result


def prepare_fd001(
    data: FD001Data,
    config: PreparationConfig,
    artifacts: PreparationArtifacts | None = None,
) -> PreparedFD001:
    """Prepare FD001 windows using fitted or previously saved artifacts."""
    if artifacts is None:
        train_units, validation_units = split_engine_ids(
            data.train["unit"].to_numpy(), config
        )
    else:
        if artifacts.config != config:
            raise ValueError(
                "configuration differs from saved preparation artifacts"
            )
        train_units = artifacts.train_units
        validation_units = artifacts.validation_units
        all_units = set(int(unit) for unit in data.train["unit"].unique())
        if (
            set(train_units) & set(validation_units)
            or set(train_units) | set(validation_units) != all_units
            or len(set(train_units)) != len(train_units)
            or len(set(validation_units)) != len(validation_units)
            or not train_units
            or not validation_units
        ):
            raise ValueError("saved split does not match the training engines")
    labeled = calculate_training_rul(data.train)
    train = labeled[labeled["unit"].isin(train_units)]
    validation = labeled[labeled["unit"].isin(validation_units)]

    if artifacts is None:
        features = tuple(
            sensor for sensor in SENSOR_COLUMNS if train[sensor].nunique() > 1
        )
        if not features:
            raise ValueError("no nonconstant sensors in training engines")
        scaler = RobustScaler()
        scaler.fit(train.loc[:, list(features)])
    else:
        features = artifacts.feature_names
        scaler = artifacts.scaler
        if (
            not features
            or len(set(features)) != len(features)
            or not set(features).issubset(SENSOR_COLUMNS)
            or tuple(scaler.feature_names_in_) != features
        ):
            raise ValueError("saved features do not match the fitted scaler")

    train_sequences = _sequences(train, features, scaler)
    validation_sequences = _sequences(validation, features, scaler)
    test = data.test.copy()
    test["rul"] = test["unit"].map(data.test_rul)
    if test["rul"].isna().any():
        raise ValueError("missing RUL label for a test engine")
    test_sequences = _sequences(test, features, scaler)

    def all_endpoints(
        sequences: list[EngineSequence],
    ) -> list[tuple[int, int]]:
        return [
            (index, end)
            for index, sequence in enumerate(sequences)
            for end in range(len(sequence.cycles))
        ]

    def final_endpoints(
        sequences: list[EngineSequence],
    ) -> list[tuple[int, int]]:
        return [
            (index, len(sequence.cycles) - 1)
            for index, sequence in enumerate(sequences)
        ]

    rng = np.random.default_rng(config.seed)
    truncated = []
    validation_endpoints = {}
    for index, sequence in enumerate(validation_sequences):
        if len(sequence.cycles) <= config.window_size:
            raise ValueError(
                f"validation unit {sequence.unit} needs more than "
                f"{config.window_size} cycles for a pseudo-truncated endpoint"
            )
        if artifacts is None:
            end = int(
                rng.integers(config.window_size - 1, len(sequence.cycles) - 1)
            )
        else:
            if sequence.unit not in artifacts.validation_endpoints:
                raise ValueError(
                    "missing saved endpoint for validation unit "
                    f"{sequence.unit}"
                )
            matches = np.flatnonzero(
                sequence.cycles
                == artifacts.validation_endpoints[sequence.unit]
            )
            if len(matches) != 1:
                raise ValueError(
                    "invalid saved endpoint for validation unit "
                    f"{sequence.unit}"
                )
            end = int(matches[0])
            if not config.window_size - 1 <= end < len(sequence.cycles) - 1:
                raise ValueError(
                    "saved endpoint outside valid range for unit "
                    f"{sequence.unit}"
                )
        truncated.append((index, end))
        validation_endpoints[sequence.unit] = int(sequence.cycles[end])
    if artifacts is not None and (
        set(artifacts.validation_endpoints) != set(validation_units)
    ):
        raise ValueError("saved endpoints do not match validation engines")

    return PreparedFD001(
        config=config,
        feature_names=features,
        scaler=scaler,
        train_units=train_units,
        validation_units=validation_units,
        validation_endpoints=validation_endpoints,
        train_windows=WindowDataset(
            train_sequences, all_endpoints(train_sequences),
            config.window_size, config.rul_cap,
        ),
        validation_windows=WindowDataset(
            validation_sequences, all_endpoints(validation_sequences),
            config.window_size,
        ),
        validation_final_windows=WindowDataset(
            validation_sequences, final_endpoints(validation_sequences),
            config.window_size,
        ),
        validation_truncated_windows=WindowDataset(
            validation_sequences, truncated, config.window_size,
        ),
        test_final_windows=WindowDataset(
            test_sequences, final_endpoints(test_sequences),
            config.window_size,
        ),
    )


def save_preparation(prepared: PreparedFD001, output_dir: Path) -> None:
    """Save split metadata and scaler without overwriting artifacts."""
    output_dir = Path(output_dir)
    metadata_path = output_dir / "preparation.json"
    scaler_path = output_dir / "scaler.joblib"
    if metadata_path.exists() or scaler_path.exists():
        raise FileExistsError(
            f"preparation artifacts already exist in {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": asdict(prepared.config),
        "features": list(prepared.feature_names),
        "train_units": list(prepared.train_units),
        "validation_units": list(prepared.validation_units),
        "validation_endpoints": prepared.validation_endpoints,
    }
    joblib.dump(prepared.scaler, scaler_path)
    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)
        file.write("\n")


def load_preparation(output_dir: Path) -> PreparationArtifacts:
    """Load trusted artifacts; deserializing joblib files can execute code."""
    output_dir = Path(output_dir)
    with (output_dir / "preparation.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    scaler = joblib.load(output_dir / "scaler.joblib")
    if not isinstance(scaler, RobustScaler):
        raise ValueError("saved scaler is not a RobustScaler")
    return PreparationArtifacts(
        config=PreparationConfig(**metadata["config"]),
        feature_names=tuple(metadata["features"]),
        scaler=scaler,
        train_units=tuple(metadata["train_units"]),
        validation_units=tuple(metadata["validation_units"]),
        validation_endpoints={
            int(unit): int(cycle)
            for unit, cycle in metadata["validation_endpoints"].items()
        },
    )
