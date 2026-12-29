from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_SEED, TRAIN_RATIO

CONSTANT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    std: np.ndarray
    constant: np.ndarray

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        safe_std = np.where(self.constant, 1.0, self.std)
        Z = (X - self.mean) / safe_std
        Z[..., self.constant] = 0.0
        return Z


def split_indices(n_samples, train_ratio=TRAIN_RATIO, seed=DEFAULT_SEED):
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if n_samples < 2:
        raise ValueError("At least two samples are required to split")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples)
    n_train = min(max(int(round(n_samples * train_ratio)), 1), n_samples - 1)
    return np.sort(permutation[:n_train]), np.sort(permutation[n_train:])


def fit_scaler(X_train):
    if X_train.shape[0] < 2:
        raise ValueError("At least two training samples are required")
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    constant = std <= CONSTANT_TOLERANCE * np.maximum(np.abs(mean), 1.0)
    return Scaler(mean=mean, std=std, constant=constant)


def verify_standardization(Z_train, scaler):
    active = ~scaler.constant
    if active.any():
        mean_error = float(np.max(np.abs(Z_train[:, active].mean(axis=0))))
        std_error = float(np.max(np.abs(Z_train[:, active].std(axis=0) - 1.0)))
    else:
        mean_error = std_error = 0.0
    return {
        "max_abs_mean": mean_error,
        "max_std_error": std_error,
        "constant_features": int(scaler.constant.sum()),
        "ok": mean_error < 1e-8 and std_error < 1e-8,
    }


def save_preprocessed(path, **arrays):
    np.savez_compressed(path, **arrays)
    return path