import numpy as np

from .config import N_EQUIPMENT, PROFILE_COLUMNS
from .utils import feature_channel, top_k_indices


def consecutive_distances(Z_all):
    diff = np.diff(Z_all, axis=0)
    return diff, np.linalg.norm(diff, axis=1)


def top_changes(Z_all, profile, names, k=10, n_features=5):
    diff, distances = consecutive_distances(Z_all)
    results = []
    for position in top_k_indices(distances, k):
        feature_idx = top_k_indices(np.abs(diff[position]), n_features)
        features = [(names[i], feature_channel(names[i]), float(diff[position, i])) for i in feature_idx]
        before = profile[position].astype(int)
        after = profile[position + 1].astype(int)
        changed = [PROFILE_COLUMNS[c] for c in range(len(PROFILE_COLUMNS)) if before[c] != after[c]]
        results.append(
            {
                "from_id": int(position + 1),
                "to_id": int(position + 2),
                "distance": float(distances[position]),
                "features": features,
                "state_before": before.tolist(),
                "state_after": after.tolist(),
                "changed": changed,
                "equipment_changed": any(c != "stable" for c in changed),
            }
        )
    return results


def change_summary(Z_all, profile, top_results):
    _, distances = consecutive_distances(Z_all)
    equipment_changed = np.any(profile[1:, :N_EQUIPMENT] != profile[:-1, :N_EQUIPMENT], axis=1)
    return {
        "n_pairs": int(len(distances)),
        "n_equipment_changes": int(equipment_changed.sum()),
        "mean_distance_changed": float(distances[equipment_changed].mean()) if equipment_changed.any() else None,
        "mean_distance_unchanged": float(distances[~equipment_changed].mean()) if (~equipment_changed).any() else None,
        "top_with_change": int(sum(r["equipment_changed"] for r in top_results)),
        "top_count": len(top_results),
    }


def changes_table(results):
    header = [
        "rank", "from_cycle", "to_cycle", "distance", "top_features", "channels",
        "state_from", "state_to", "changed_columns", "equipment_changed",
    ]
    rows = []
    for rank, r in enumerate(results, start=1):
        rows.append(
            [
                rank,
                r["from_id"],
                r["to_id"],
                r["distance"],
                "; ".join(f"{name}:{delta:+.3f}" for name, _, delta in r["features"]),
                "; ".join(dict.fromkeys(channel for _, channel, _ in r["features"])),
                "/".join(str(v) for v in r["state_before"]),
                "/".join(str(v) for v in r["state_after"]),
                "; ".join(r["changed"]),
                r["equipment_changed"],
            ]
        )
    return header, rows
