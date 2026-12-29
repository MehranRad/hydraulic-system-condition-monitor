import numpy as np

from .config import ALERT_LEVELS, PROFILE_COLUMNS
from .healthy_reference import faulty_mask


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate_alerts(levels, profile):
    faulty = faulty_mask(profile)
    alarm = levels > 0
    tp = int(np.sum(faulty & alarm))
    fn = int(np.sum(faulty & ~alarm))
    fp = int(np.sum(~faulty & alarm))
    tn = int(np.sum(~faulty & ~alarm))
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "n_faulty": tp + fn,
        "n_healthy": fp + tn,
        "detection_rate": _ratio(tp, tp + fn),
        "false_alarm_rate": _ratio(fp, fp + tn),
        "accuracy": _ratio(tp + tn, tp + tn + fp + fn),
    }


def outcome_labels(levels, profile):
    faulty = faulty_mask(profile)
    alarm = levels > 0
    return np.select(
        [faulty & alarm, faulty & ~alarm, ~faulty & alarm],
        ["TP", "FN", "FP"],
        default="TN",
    )


def stability_breakdown(levels, profile):
    rows = []
    for value, label in ((0, "stable"), (1, "unstable")):
        mask = profile[:, 4] == value
        n = int(mask.sum())
        rows.append((label, n, int(np.sum(levels[mask] > 0)), _ratio(int(np.sum(levels[mask] > 0)), n)))
    return rows


def select_cases(levels, distances, profile, k=5):
    outcomes = outcome_labels(levels, profile)
    true_positive = np.flatnonzero(outcomes == "TP")
    true_positive = true_positive[np.argsort(-distances[true_positive], kind="stable")][:k]
    false_negative = np.flatnonzero(outcomes == "FN")
    false_negative = false_negative[np.argsort(distances[false_negative], kind="stable")]
    false_positive = np.flatnonzero(outcomes == "FP")
    false_positive = false_positive[np.argsort(-distances[false_positive], kind="stable")]
    wrong = np.concatenate([false_negative, false_positive])[:k]
    return {"correct": true_positive, "wrong": wrong}


def evaluation_table(test_ids, distances, levels, profile):
    header = ["cycle_id", "distance", "alert", *PROFILE_COLUMNS, "faulty", "outcome"]
    faulty = faulty_mask(profile)
    outcomes = outcome_labels(levels, profile)
    rows = []
    for i, cid in enumerate(test_ids):
        rows.append(
            [int(cid), float(distances[i]), ALERT_LEVELS[levels[i]], *profile[i].astype(int).tolist(), bool(faulty[i]), str(outcomes[i])]
        )
    return header, rows


def summary_table(metrics):
    header = ["metric", "value"]
    rows = [[key, "" if value is None else value] for key, value in metrics.items()]
    return header, rows