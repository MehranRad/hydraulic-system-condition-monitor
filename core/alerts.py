import numpy as np

from .config import ALERT_LEVELS


def compute_thresholds(healthy_distances, p_low=95.0, p_high=99.0):
    if not 0.0 < p_low < p_high <= 100.0:
        raise ValueError("Percentiles must satisfy 0 < low < high <= 100")
    if len(healthy_distances) == 0:
        raise ValueError("No healthy distances available")
    low, high = np.percentile(healthy_distances, [p_low, p_high])
    return float(low), float(high)


def classify(distances, t_low, t_high):
    if t_low > t_high:
        raise ValueError("t_low must not exceed t_high")
    distances = np.asarray(distances, dtype=np.float64)
    return (distances > t_low).astype(int) + (distances > t_high).astype(int)


def level_names(levels):
    return [ALERT_LEVELS[level] for level in levels]


def count_levels(levels):
    return [int(np.sum(levels == i)) for i in range(len(ALERT_LEVELS))]


def sweep_low_percentile(healthy_distances, test_distances, p_high, percentiles):
    rows = []
    for p_low in percentiles:
        if p_low >= p_high:
            continue
        t_low, t_high = compute_thresholds(healthy_distances, p_low, p_high)
        levels = classify(test_distances, t_low, t_high)
        rows.append((float(p_low), t_low, int(np.sum(levels > 0))))
    return rows


def alerts_table(test_ids, distances, levels, t_low, t_high):
    header = ["cycle_id", "distance", "alert_code", "alert", "threshold_low", "threshold_high"]
    rows = [
        [int(cid), float(d), int(level), ALERT_LEVELS[level], t_low, t_high]
        for cid, d, level in zip(test_ids, distances, levels)
    ]
    return header, rows
