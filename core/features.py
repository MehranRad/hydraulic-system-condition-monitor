import math

import numpy as np

from .config import CHANNELS, FEATURE_KINDS, FEATURE_NAMES


def extract_features(signal):
    x = np.asarray(signal, dtype=np.float64)
    return np.stack(
        [
            x.mean(axis=-1),
            x.min(axis=-1),
            x.max(axis=-1),
            x.std(axis=-1),
            np.sqrt(np.mean(np.square(x), axis=-1)),
        ],
        axis=-1,
    )


def build_feature_matrix(signals):
    return np.hstack([extract_features(signals[channel]) for channel in CHANNELS])


def manual_features(signal):
    values = [float(v) for v in signal]
    if not values:
        raise ValueError("signal must not be empty")
    n = len(values)
    mean = sum(values) / n
    minimum = min(values)
    maximum = max(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
    rms = math.sqrt(sum(v * v for v in values) / n)
    return dict(zip(FEATURE_KINDS, (mean, minimum, maximum, std, rms)))


def compare_with_numpy(signal):
    manual = manual_features(signal)
    vectorized = dict(zip(FEATURE_KINDS, extract_features(signal).tolist()))
    return [(kind, manual[kind], vectorized[kind], abs(manual[kind] - vectorized[kind])) for kind in FEATURE_KINDS]


def extreme_cycle(X, feature_name):
    if feature_name not in FEATURE_NAMES:
        raise ValueError(f"Unknown feature: {feature_name}")
    column = FEATURE_NAMES.index(feature_name)
    index = int(np.argmax(X[:, column]))
    return index + 1, float(X[index, column])


def features_table(X):
    header = ["cycle_id", *FEATURE_NAMES]
    rows = [[i + 1, *row] for i, row in enumerate(X.tolist())]
    return header, rows