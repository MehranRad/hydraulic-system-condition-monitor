from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import alerts, cycle_changes, evaluation, features, healthy_reference, preprocessing, similarity
from .config import DEFAULT_SEED, FEATURE_NAMES, TRAIN_RATIO
from .utils import write_csv


@dataclass(frozen=True)
class Prepared:
    X: np.ndarray
    profile: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    scaler: preprocessing.Scaler
    Z_train: np.ndarray
    Z_test: np.ndarray
    Z_all: np.ndarray

    @property
    def train_ids(self):
        return self.train_idx + 1

    @property
    def test_ids(self):
        return self.test_idx + 1

    @property
    def profile_train(self):
        return self.profile[self.train_idx]

    @property
    def profile_test(self):
        return self.profile[self.test_idx]


@dataclass(frozen=True)
class AlertRun:
    reference: healthy_reference.HealthyReference
    healthy_distances: np.ndarray
    t_low: float
    t_high: float
    test_distances: np.ndarray
    levels: np.ndarray
    metrics: dict


def prepare(X, profile, seed=DEFAULT_SEED):
    X = np.asarray(X, dtype=np.float64)
    profile = np.asarray(profile)
    if X.ndim != 2 or profile.ndim != 2 or len(X) != len(profile):
        raise ValueError("X and profile must be 2D arrays with the same number of cycles")
    train_idx, test_idx = preprocessing.split_indices(len(X), TRAIN_RATIO, seed)
    scaler = preprocessing.fit_scaler(X[train_idx])
    Z_train = scaler.transform(X[train_idx])
    Z_test = scaler.transform(X[test_idx])
    Z_all = np.empty_like(X, dtype=np.float64)
    Z_all[train_idx] = Z_train
    Z_all[test_idx] = Z_test
    return Prepared(X, profile, train_idx, test_idx, scaler, Z_train, Z_test, Z_all)


def run_alerts(prepared, p_low=95.0, p_high=99.0):
    reference = healthy_reference.build_reference(prepared.Z_train, prepared.profile_train, prepared.train_ids)
    train_distances = healthy_reference.distance_to_reference(prepared.Z_train, reference.vector)
    healthy_distances = train_distances[reference.positions]
    t_low, t_high = alerts.compute_thresholds(healthy_distances, p_low, p_high)
    test_distances = healthy_reference.distance_to_reference(prepared.Z_test, reference.vector)
    levels = alerts.classify(test_distances, t_low, t_high)
    metrics = evaluation.evaluate_alerts(levels, prepared.profile_test)
    return AlertRun(reference, healthy_distances, t_low, t_high, test_distances, levels, metrics)


def subset_labels(prepared):
    labels = np.empty(len(prepared.X), dtype=object)
    labels[prepared.train_idx] = "train"
    labels[prepared.test_idx] = "test"
    return labels


def export_all(prepared, out_dir, k=5, p_low=95.0, p_high=99.0):
    out = Path(out_dir)
    run = run_alerts(prepared, p_low, p_high)
    ids = np.arange(1, len(prepared.X) + 1)
    paths = [
        write_csv(out / "features.csv", *features.features_table(prepared.X)),
        preprocessing.save_preprocessed(
            out / "preprocessed.npz",
            Z_train=prepared.Z_train,
            Z_test=prepared.Z_test,
            train_ids=prepared.train_ids,
            test_ids=prepared.test_ids,
            mean=prepared.scaler.mean,
            std=prepared.scaler.std,
            constant=prepared.scaler.constant,
        ),
        write_csv(
            out / "similar_cycles.csv",
            *similarity.similar_cycles_table(
                prepared.Z_test, prepared.test_ids, prepared.Z_train, prepared.train_ids, FEATURE_NAMES, k
            ),
        ),
        write_csv(
            out / "cycle_changes.csv",
            *cycle_changes.changes_table(cycle_changes.top_changes(prepared.Z_all, prepared.profile, FEATURE_NAMES)),
        ),
        write_csv(
            out / "healthy_distances.csv",
            *healthy_reference.distances_table(
                prepared.Z_all, ids, subset_labels(prepared), run.reference.vector, prepared.profile, FEATURE_NAMES
            ),
        ),
        write_csv(
            out / "alerts.csv",
            *alerts.alerts_table(prepared.test_ids, run.test_distances, run.levels, run.t_low, run.t_high),
        ),
        write_csv(
            out / "evaluation.csv",
            *evaluation.evaluation_table(prepared.test_ids, run.test_distances, run.levels, prepared.profile_test),
        ),
        write_csv(out / "evaluation_summary.csv", *evaluation.summary_table(run.metrics)),
    ]
    return paths