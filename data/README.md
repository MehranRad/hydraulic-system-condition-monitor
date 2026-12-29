# Dataset

This folder is where the sensor files go. They are **not** included in the
repository: together they are roughly 550 MB, which does not belong in git.

## Source

**Condition monitoring of hydraulic systems** — UCI Machine Learning
Repository:
<https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems>

The data come from a hydraulic test rig that repeats 60-second load cycles
while the condition of four components (cooler, valve, pump and accumulator)
is varied. There are 2,205 cycles. Each sensor file is a tab-delimited
matrix: one row per cycle, one column per sample inside the cycle.

Please cite the dataset creators if you use the data in your own work; the
citation request is on the UCI page (Helwig, Pignanelli & Schütze,
I2MTC-2015).

## Files to place here

Download the dataset from UCI, unzip it, and copy these 18 files into this
`data/` folder:

| File | Sensor | Samples per cycle |
|---|---|---|
| `PS1.txt` … `PS6.txt` | pressure (bar), 100 Hz | 6000 |
| `EPS1.txt` | motor power (W), 100 Hz | 6000 |
| `FS1.txt`, `FS2.txt` | volume flow (l/min), 10 Hz | 600 |
| `TS1.txt` … `TS4.txt` | temperature (°C), 1 Hz | 60 |
| `VS1.txt` | vibration (mm/s), 1 Hz | 60 |
| `CE.txt` | cooling efficiency (virtual, %), 1 Hz | 60 |
| `CP.txt` | cooling power (virtual, kW), 1 Hz | 60 |
| `SE.txt` | efficiency factor (%), 1 Hz | 60 |
| `profile.txt` | condition labels, 5 columns | 5 |

`profile.txt` columns are, in order: cooler condition (%), valve condition
(%), internal pump leakage, accumulator pressure (bar) and a stable flag
(0 = conditions were stable, 1 = maybe not yet). The fully healthy and
stable state is `100 100 0 130 0` — and it is rare: only 10 of the 2,205
cycles have it, which matters for the alert thresholds (see the project
report in `docs/`).

After copying the files, run `python cli.py` and choose stage 1, or open
the dashboard with `streamlit run app.py`; both validate every file's shape
before doing anything else.

The notebook in `notebooks/` does **not** need these files — it uses a small
synthetic demo dataset so it can run anywhere.
