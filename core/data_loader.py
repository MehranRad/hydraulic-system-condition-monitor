from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    CHANNELS,
    N_CYCLES,
    PROFILE_COLUMNS,
    SAMPLES_PER_CYCLE,
    VALID_PROFILE_VALUES,
)


@dataclass(frozen=True)
class Dataset:
    signals: dict
    profile: np.ndarray


def required_files():
    return [f"{name}.txt" for name in (*CHANNELS, "profile")]


def _read_matrix(path):
    try:
        data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    except ValueError as error:
        raise ValueError(f"Could not parse {path.name}: {error}") from error
    return data


def load_dataset(data_dir):
    data_dir = Path(data_dir)
    missing = [f for f in required_files() if not (data_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in '{data_dir}': {', '.join(missing)}")
    signals = {channel: _read_matrix(data_dir / f"{channel}.txt") for channel in CHANNELS}
    profile = _read_matrix(data_dir / "profile.txt")
    return Dataset(signals=signals, profile=profile)


def validate_dataset(dataset):
    report = []
    items = [*dataset.signals.items(), ("profile", dataset.profile)]
    for name, array in items:
        array = np.asarray(array)
        if array.ndim != 2:
            array = array.reshape(array.shape[0], -1) if array.size else np.empty((0, 0))
        expected_cols = SAMPLES_PER_CYCLE.get(name, len(PROFILE_COLUMNS))
        n_nan = int(np.isnan(array).sum())
        n_inf = int(np.isinf(array).sum())
        invalid_values = 0
        if name == "profile" and array.shape[1] == len(PROFILE_COLUMNS):
            for j, column in enumerate(PROFILE_COLUMNS):
                invalid_values += int((~np.isin(array[:, j], VALID_PROFILE_VALUES[column])).sum())
        report.append(
            {
                "file": f"{name}.txt",
                "name": name,
                "rows": int(array.shape[0]),
                "cols": int(array.shape[1]),
                "expected_rows": N_CYCLES,
                "expected_cols": expected_cols,
                "nan": n_nan,
                "inf": n_inf,
                "invalid_values": invalid_values,
                "valid": array.shape == (N_CYCLES, expected_cols)
                and n_nan == 0
                and n_inf == 0
                and invalid_values == 0,
            }
        )
    return report


def is_valid(report):
    return all(item["valid"] for item in report)


def ensure_valid(dataset):
    report = validate_dataset(dataset)
    bad = [item["file"] for item in report if not item["valid"]]
    if bad:
        raise ValueError(f"Invalid dataset files: {', '.join(bad)}")
    return report


def to_index(cycle_id, n_cycles=N_CYCLES):
    try:
        cycle_id = int(cycle_id)
    except (TypeError, ValueError) as error:
        raise ValueError("Cycle number must be an integer") from error
    if not 1 <= cycle_id <= n_cycles:
        raise ValueError(f"Cycle number must be between 1 and {n_cycles}")
    return cycle_id - 1


def get_cycle(dataset, cycle_id, n_values=5):
    index = to_index(cycle_id, n_cycles=len(dataset.profile))
    n_values = max(0, int(n_values))
    first_values = {channel: dataset.signals[channel][index, :n_values] for channel in CHANNELS}
    state = {column: int(dataset.profile[index, j]) for j, column in enumerate(PROFILE_COLUMNS)}
    return first_values, state