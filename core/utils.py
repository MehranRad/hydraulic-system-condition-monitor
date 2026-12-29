import csv
import io
from pathlib import Path

import numpy as np


def _clean(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def csv_text(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([[_clean(v) for v in row] for row in rows])
    return buffer.getvalue()


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(csv_text(header, rows), encoding="utf-8")
    return path


def top_k_indices(values, k):
    values = np.asarray(values)
    k = max(0, min(int(k), len(values)))
    return np.argsort(-values, kind="stable")[:k]


def feature_channel(feature_name):
    return feature_name.split("_", 1)[0]


def channel_group(channel):
    if channel in ("CE", "CP", "SE"):
        return "PERF"
    return channel.rstrip("0123456789")