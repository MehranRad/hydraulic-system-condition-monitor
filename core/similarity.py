from dataclasses import dataclass

import numpy as np

from .utils import top_k_indices


@dataclass(frozen=True)
class NeighborResult:
    positions: np.ndarray
    ids: np.ndarray
    euclidean: np.ndarray
    euclidean_rank: np.ndarray
    cosine: np.ndarray
    cosine_rank: np.ndarray
    cosine_top_ids: np.ndarray
    cosine_top_values: np.ndarray


def euclidean_distances(query, matrix):
    return np.linalg.norm(matrix - query, axis=1)


def cosine_similarity(a, b):
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))


def cosine_similarities(query, matrix):
    denominator = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    safe = np.where(denominator == 0, 1.0, denominator)
    return np.clip(np.where(denominator == 0, 0.0, (matrix @ query) / safe), -1.0, 1.0)


def top_feature_differences(a, b, names, k=5):
    delta = a - b
    indices = top_k_indices(np.abs(delta), k)
    return [(names[i], float(a[i]), float(b[i]), float(delta[i])) for i in indices]


def find_neighbors(query, Z_train, train_ids, k=5):
    k = max(1, min(k, len(train_ids)))
    distances = euclidean_distances(query, Z_train)
    positions = np.argsort(distances, kind="stable")[:k]
    cosines = cosine_similarities(query, Z_train)
    cosine_order = np.argsort(-cosines, kind="stable")
    cosine_rank = np.empty(len(cosines), dtype=int)
    cosine_rank[cosine_order] = np.arange(1, len(cosines) + 1)
    return NeighborResult(
        positions=positions,
        ids=train_ids[positions],
        euclidean=distances[positions],
        euclidean_rank=np.arange(1, k + 1),
        cosine=cosines[positions],
        cosine_rank=cosine_rank[positions],
        cosine_top_ids=train_ids[cosine_order[:k]],
        cosine_top_values=cosines[cosine_order[:k]],
    )


def similar_cycles_table(Z_test, test_ids, Z_train, train_ids, names, k=5):
    header = ["test_cycle", "rank", "train_cycle", "euclidean_distance", "cosine_similarity", "top_diff_features"]
    rows = []
    for query_id, query in zip(test_ids, Z_test):
        result = find_neighbors(query, Z_train, train_ids, k)
        for rank, position in enumerate(result.positions):
            diffs = top_feature_differences(query, Z_train[position], names, 5)
            text = "; ".join(f"{name}:{delta:+.3f}" for name, _, _, delta in diffs)
            rows.append([int(query_id), rank + 1, int(result.ids[rank]), float(result.euclidean[rank]), float(result.cosine[rank]), text])
    return header, rows