# Hydraulic System Condition Monitor

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-core%20logic-013243)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)
![License](https://img.shields.io/badge/License-MIT-green)

A linear algebra project that watches a hydraulic test rig for signs of
trouble. Each 60-second working cycle of the rig becomes one vector in
ℝ⁸⁵, and everything after that is vectors, norms, angles and rank: cycles
that look alike are close together, healthy cycles cluster around a
reference point, and a cycle that drifts far from that point raises an
alert.

The data are the UCI **Condition monitoring of hydraulic systems** dataset
(2,205 cycles, 17 sensors). The core logic is plain NumPy — one module per
stage of the project — with two front ends on top of it: a terminal menu
(`cli.py`) and a Streamlit dashboard (`app.py`).

## How the linear algebra is used

1. **Cycles as vectors.** Every sensor signal in a cycle is summarised by
   five numbers (mean, min, max, std, RMS). With 17 sensors that gives an
   85-dimensional feature vector per cycle, so the whole dataset is a
   2205 × 85 matrix.
2. **Standardisation.** Features live on wildly different scales (motor
   power in watts vs. vibration in mm/s), so each column is centred and
   scaled using training-set statistics only. Constant columns are set to
   zero instead of dividing by ~0.
3. **Similarity.** Similar cycles are found with Euclidean distance, and
   cosine similarity is reported next to it so the two notions of "close"
   can be compared — they do not always agree.
4. **Linear dependence.** The rank of the feature matrix is computed and
   columns are added greedily while they increase the rank. Columns that
   never increase it are linear combinations of earlier ones; their
   least-squares residual shows how exact that dependence is.
5. **Healthy reference.** The mean vector of the healthy-and-stable
   training cycles is the reference pattern. Distance from it is the
   health score.
6. **Alerts.** The 95th and 99th percentiles of healthy distances become
   the *suspicious* and *needs inspection* thresholds.
7. **Evaluation.** Alerts on the test set are scored against the known
   component states in `profile.txt` (detection rate, false-alarm rate).

Consecutive-cycle changes are also analysed: the norm of
`z[t+1] − z[t]` is large exactly where the rig's condition was changed
between cycles.

## Project structure

```text
.
├── app.py                  # Streamlit dashboard entry point
├── cli.py                  # terminal menu, one entry per stage
├── core/                   # all the maths, NumPy only
│   ├── config.py           # channels, feature names, optimal state
│   ├── data_loader.py      # stage 1: load + validate the txt matrices
│   ├── features.py         # stage 2: 17 signals -> 85 features
│   ├── preprocessing.py    # stage 3: train/test split + standardisation
│   ├── similarity.py       # stage 4: Euclidean / cosine neighbours
│   ├── linear_dependence.py# stage 5: rank + independent columns
│   ├── cycle_changes.py    # stage 6: jumps between consecutive cycles
│   ├── healthy_reference.py# stage 7: healthy mean vector + distances
│   ├── alerts.py           # stage 8: percentile thresholds
│   ├── evaluation.py       # stage 9: TP/FP/FN/TN against profile.txt
│   ├── pipeline.py         # prepare() / run_alerts() / CSV export
│   └── utils.py
├── ui/                     # Streamlit pages, theme, cached state
├── notebooks/
│   └── hydraulic_condition_monitoring.ipynb
├── data/                   # dataset files go here (see data/README.md)
├── docs/PROJECT_REPORT.md
├── outputs/                # CSV/NPZ exports land here
└── tests/test_core.py
```

## Installation

```bash
git clone https://github.com/MehranRad/hydraulic-system-condition-monitor.git
cd hydraulic-system-condition-monitor
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Getting the data

The sensor files total about 550 MB, so they are not in this repository.
Download **Condition monitoring of hydraulic systems** from the UCI
Machine Learning Repository
(<https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems>),
unzip it and copy the 17 sensor files plus `profile.txt` into `data/`.
[`data/README.md`](data/README.md) lists the expected files.

## Usage

Terminal version (menu with the nine stages, `0` exports everything to
`outputs/`):

```bash
python cli.py                 # options: --data-dir, --out-dir, --seed
```

Dashboard:

```bash
streamlit run app.py
```

Notebook (runs without the dataset — it builds a small synthetic demo
with planted faults and calls the same `core/` functions):

```bash
jupyter notebook notebooks/hydraulic_condition_monitoring.ipynb
```

Tests:

```bash
python -m pytest tests -q
```

## Example output

From the notebook's synthetic demo (600 generated cycles, 480 train /
120 test, seed 42 — clearly labelled demo data, not the real rig):

```text
Feature matrix: (600, 85)
Healthy and stable training cycles: 195
Thresholds: suspicious > 7.0649   needs_inspection > 8.6666
Alert counts (normal, suspicious, needs_inspection): [51, 9, 60]
TP=68  FN=7  FP=1  TN=44
detection_rate: 90.67%   false_alarm_rate: 2.22%   accuracy: 93.33%
Rank (standardized): 81 of 85 columns
Dropped dependent columns: SE_mean, SE_min, SE_max, SE_std
```

The four dropped columns are there on purpose: the demo generates `SE`
from `CE`, so those features are exact linear combinations of the `CE`
features and the rank analysis finds them.

One real-data fact worth knowing before running the full pipeline: in
`profile.txt` only **10 of the 2,205 cycles** are fully healthy and stable
(`100 100 0 130 0`), and 2,184 cycles have at least one faulty component.
So on the real data the healthy reference and both thresholds rest on
about eight training cycles, and "accuracy" mostly reflects the faulty
majority. The detection and false-alarm rates are the numbers to read.

## Limitations

- Five summary statistics per sensor throw away the shape of the signal
  inside a cycle; two very different pressure curves can share a mean and
  RMS.
- A single distance-to-healthy score cannot say *which* component is
  failing, only that the cycle looks unusual.
- With so few healthy cycles in the real dataset, the percentile
  thresholds are estimates from a handful of points and move a lot with
  the split seed.
- The train/test split is random, so neighbouring (very similar) cycles
  can land on both sides; a time-based split would be a stricter test.
- The dashboard has not been screenshot-tested against the full dataset
  in this repository version; the core pipeline is covered by unit tests
  and the notebook.

## Future work

- Per-component scores (one reference direction per fault type) instead of
  a single distance.
- Richer features per cycle, e.g. a few Fourier coefficients, and checking
  what that does to the rank.
- Comparing the distance score with a simple classifier trained on the
  same 85 features.

## License

MIT — see [LICENSE](LICENSE). The dataset itself belongs to its creators;
see `data/README.md` for the citation request.

## Author

Mehran Rad — computer engineering student. Built as a linear algebra
course project: the point was to see how far vectors, norms, angles and
rank get you on a real monitoring problem before reaching for a
classifier.
