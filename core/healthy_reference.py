from dataclasses import dataclass

import numpy as np

from .config import N_EQUIPMENT, OPTIMAL_STATE
from .utils import top_k_indices


@dataclass(frozen=True)
class HealthyReference:
    vector: np.ndarray
    positions: np.ndarray
    cycle_ids: np.ndarray


def healthy_mask(profile):
    return np.all(profile == OPTIMAL_STATE, axis=1)


def faulty_mask(profile):
    return np.any(profile[:, :N_EQUIPMENT] != OPTIMAL_STATE[:N_EQUIPMENT], axis=1)


def build_reference(Z_train, profile_train, train_ids):
    mask = healthy_mask(profile_train)
    if not mask.any():
        raise ValueError("No healthy and stable cycle exists in the training set")
    return HealthyReference(
        vector=Z_train[mask].mean(axis=0),
        positions=np.flatnonzero(mask),
        cycle_ids=train_ids[mask],
    )


def distance_to_reference(Z, reference_vector):
    return np.linalg.norm(Z - reference_vector, axis=1)


def farthest_cycles(Z, ids, reference_vector, names, k=10, n_features=5):
    distances = distance_to_reference(Z, reference_vector)
    results = []
    for position in top_k_indices(distances, k):
        delta = Z[position] - reference_vector
        features = [
            (names[i], float(Z[position, i]), float(reference_vector[i]), float(delta[i]))
            for i in top_k_indices(np.abs(delta), n_features)
        ]
        results.append({"cycle_id": int(ids[position]), "distance": float(distances[position]), "features": features})
    return results


def distances_table(Z, ids, subsets, reference_vector, profile, names):
    header = ["cycle_id", "subset", "distance", "healthy", "top_features"]
    distances = distance_to_reference(Z, reference_vector)
    delta = Z - reference_vector
    order = np.argsort(-np.abs(delta), axis=1, kind="stable")[:, : min(5, delta.shape[1])]
    healthy = healthy_mask(profile)
    rows = []
    for i in range(len(ids)):
        text = "; ".join(f"{names[j]}:{delta[i, j]:+.3f}" for j in order[i])
        rows.append([int(ids[i]), subsets[i], float(distances[i]), bool(healthy[i]), text])
    return header, rows