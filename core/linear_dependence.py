from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RankReport:
    n_rows: int
    n_cols: int
    rank_raw: int
    rank_standardized: int
    constant_columns: list
    selected: list
    selected_names: list
    dropped_names: list
    residuals: dict
    rank_selected: int
    singular_values: np.ndarray


def select_independent_columns(Z, candidates):
    selected = []
    current_rank = 0
    for j in candidates:
        rank = int(np.linalg.matrix_rank(Z[:, selected + [j]]))
        if rank > current_rank:
            selected.append(j)
            current_rank = rank
    return selected


def relative_residual(basis, column):
    coefficients, *_ = np.linalg.lstsq(basis, column, rcond=None)
    norm = np.linalg.norm(column)
    if norm == 0:
        return 0.0
    return float(np.linalg.norm(column - basis @ coefficients) / norm)


def analyze_rank(X_train, Z_train, scaler, names):
    candidates = [j for j in range(Z_train.shape[1]) if not scaler.constant[j]]
    selected = select_independent_columns(Z_train, candidates)
    basis = Z_train[:, selected]
    dropped = [j for j in candidates if j not in selected]
    return RankReport(
        n_rows=int(Z_train.shape[0]),
        n_cols=int(Z_train.shape[1]),
        rank_raw=int(np.linalg.matrix_rank(X_train)),
        rank_standardized=int(np.linalg.matrix_rank(Z_train)),
        constant_columns=[names[j] for j in np.flatnonzero(scaler.constant)],
        selected=selected,
        selected_names=[names[j] for j in selected],
        dropped_names=[names[j] for j in dropped],
        residuals={names[j]: relative_residual(basis, Z_train[:, j]) for j in dropped},
        rank_selected=int(np.linalg.matrix_rank(basis)),
        singular_values=np.linalg.svd(Z_train, compute_uv=False),
    )


def pair_distance_comparison(Z, selected, n_pairs=6, seed=42):
    rng = np.random.default_rng(seed)
    n_pairs = max(0, min(n_pairs, Z.shape[0] // 2))
    pairs = rng.choice(Z.shape[0], size=2 * n_pairs, replace=False).reshape(n_pairs, 2)
    rows = []
    for a, b in pairs:
        full = float(np.linalg.norm(Z[a] - Z[b]))
        reduced = float(np.linalg.norm(Z[a, selected] - Z[b, selected]))
        rows.append((int(a), int(b), full, reduced))
    return rows