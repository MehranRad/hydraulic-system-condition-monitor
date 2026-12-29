import numpy as np

N_CYCLES = 2205
TRAIN_RATIO = 0.8
DEFAULT_SEED = 42
DEFAULT_DATA_DIR = "data"
DEFAULT_OUTPUT_DIR = "outputs"

CHANNELS = (
    "PS1", "PS2", "PS3", "PS4", "PS5", "PS6",
    "EPS1", "FS1", "FS2",
    "TS1", "TS2", "TS3", "TS4",
    "VS1", "CE", "CP", "SE",
)

SAMPLES_PER_CYCLE = {
    **{f"PS{i}": 6000 for i in range(1, 7)},
    "EPS1": 6000,
    "FS1": 600,
    "FS2": 600,
    **{f"TS{i}": 60 for i in range(1, 5)},
    "VS1": 60,
    "CE": 60,
    "CP": 60,
    "SE": 60,
}

FEATURE_KINDS = ("mean", "min", "max", "std", "rms")
FEATURE_NAMES = tuple(f"{channel}_{kind}" for channel in CHANNELS for kind in FEATURE_KINDS)

GROUP_LABELS = {
    "PS": "pressure",
    "EPS": "motor power",
    "FS": "flow",
    "TS": "temperature",
    "VS": "vibration",
    "PERF": "performance index",
}

PROFILE_COLUMNS = ("cooler", "valve", "pump", "accumulator", "stable")
N_EQUIPMENT = 4
OPTIMAL_STATE = np.array([100, 100, 0, 130, 0])
VALID_PROFILE_VALUES = {
    "cooler": (3, 20, 100),
    "valve": (73, 80, 90, 100),
    "pump": (0, 1, 2),
    "accumulator": (90, 100, 115, 130),
    "stable": (0, 1),
}

ALERT_LEVELS = ("normal", "suspicious", "needs_inspection")
