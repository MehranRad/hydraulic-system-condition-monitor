# Project report — Hydraulic System Condition Monitor

## 1. Problem

A hydraulic test rig repeats 60-second load cycles while four components —
cooler, valve, pump and accumulator — are set to different condition
levels, from fully healthy to close to failure. Seventeen sensors record
each cycle. The question for this project: can plain linear algebra
(vectors, norms, cosine similarity, rank) turn those recordings into a
working condition monitor, without training a classifier?

Dataset: *Condition monitoring of hydraulic systems*, UCI Machine Learning
Repository
(<https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems>).
2,205 cycles; pressure and motor-power sensors at 100 Hz (6,000 samples
per cycle), flow at 10 Hz (600), temperature/vibration/efficiency at 1 Hz
(60). `profile.txt` gives the five condition values per cycle.

A fact that shapes everything below, counted directly from `profile.txt`:
only **10 cycles** are fully healthy and stable (`100 100 0 130 0`), 21
have all four components optimal (some while not yet stable), and **2,184
of 2,205** have at least one faulty component. This is not a balanced
healthy-vs-faulty dataset; it is mostly a catalogue of faults.

## 2. Method

The pipeline has nine stages, one module each in `core/`:

1. **Load and validate** (`data_loader.py`) — every file must be
   2205 × (samples per cycle), free of NaN/Inf, and `profile.txt` values
   must be from the documented sets.
2. **Features** (`features.py`) — mean, min, max, std and RMS of each of
   the 17 signals → one 85-vector per cycle, a 2205 × 85 matrix. A manual
   (pure-Python) implementation is kept next to the NumPy one and the two
   are compared, as a sanity check.
3. **Split and standardise** (`preprocessing.py`) — seeded 80/20 random
   split; column mean/std from the training part only; constant columns
   (std ≈ 0) are zeroed rather than divided by. Standardisation is
   verified: training columns end with mean 0 and std 1 (population std,
   `ddof=0`, used consistently in fit and check).
4. **Similar cycles** (`similarity.py`) — Euclidean nearest neighbours of
   a test cycle among training cycles, with cosine similarity and its
   rank reported alongside. The two rankings differ because cosine
   ignores magnitude.
5. **Linear dependence** (`linear_dependence.py`) — rank of the raw and
   standardised matrices; greedy selection of columns that increase the
   rank; for each dropped column, the relative least-squares residual
   ‖x − Bc‖/‖x‖ against the selected basis.
6. **Cycle changes** (`cycle_changes.py`) — ‖z[t+1] − z[t]‖ over
   consecutive cycles, compared with whether the equipment state actually
   changed between those cycles.
7. **Healthy reference** (`healthy_reference.py`) — mean of the
   healthy-and-stable training vectors; every cycle's distance to it.
8. **Alerts** (`alerts.py`) — thresholds at the 95th/99th percentiles of
   healthy training distances → *normal / suspicious / needs inspection*.
9. **Evaluation** (`evaluation.py`) — an alert is a true positive when
   any of the four components is non-optimal in `profile.txt` (the stable
   flag does not count as a fault). Detection rate, false-alarm rate and
   accuracy follow from TP/FP/FN/TN.

Two front ends share this core: `cli.py` (terminal menu, stages 0–9,
stage 0 exports CSV/NPZ files to `outputs/`) and `app.py` (Streamlit
dashboard with a page per stage).

## 3. Implementation notes

- Core logic depends only on NumPy. pandas/Plotly/Streamlit are used by
  the dashboard; matplotlib by the notebook.
- The split, scaler and reference are all fitted on training data only;
  test cycles never influence the thresholds they are judged by.
- Distances are computed on standardised features, so no sensor dominates
  just because of its units.
- Greedy rank selection is order-dependent: which columns are "dropped"
  depends on the order candidates are tried (here, feature order). The
  rank itself and the residuals are the meaningful output, not the
  particular basis.
- `matrix_rank` uses NumPy's default SVD tolerance. Near-dependent (but
  not exact) columns can therefore count as independent; the residual
  values show how close a dropped column is to the span of the basis.

## 4. Results

### 4.1 Synthetic demo (notebook, verified by execution)

The full sensor files (~550 MB) are not in the repository, so the
notebook generates 600 synthetic cycles with the same structure (17
channels, planted cooler/valve/pump/accumulator faults, one planted exact
redundancy: `SE` derived from `CE`) and runs the project's own `core/`
functions on them. Seed 42, 480 train / 120 test. Executed results:

| Quantity | Value |
|---|---|
| Feature matrix | 600 × 85 |
| Healthy-and-stable training cycles | 195 |
| Alert thresholds (95th / 99th pct) | 7.0649 / 8.6666 |
| Test alert counts (normal/suspicious/inspection) | 51 / 9 / 60 |
| TP / FN / FP / TN | 68 / 7 / 1 / 44 |
| Detection rate | 90.67 % |
| False-alarm rate | 2.22 % |
| Accuracy | 93.33 % |
| Rank, standardised | 81 of 85 |
| Dropped dependent columns | `SE_mean`, `SE_min`, `SE_max`, `SE_std` (residuals < 1e-13) |

Per fault type in the demo test set, cooler and accumulator faults were
always caught, pump faults mostly (94.7 %), and valve faults only about
two thirds of the time (66.7 %) — the planted valve fault changes the shape of the
pressure signal more than its summary statistics, which is exactly the
kind of fault five summary features can miss. These numbers describe the
demo generator, not the real rig; they show the pipeline behaving as
designed, nothing more.

### 4.2 Real dataset

Verified from `profile.txt` alone (the only real data file small enough to
check here): 2,205 cycles; cooler 3/20/100 % in 732/732/741 cycles; valve
73/80/90/100 % in 360/360/360/1125; pump leakage 0/1/2 in 1221/492/492;
accumulator 90/100/115/130 bar in 808/399/399/599; stable flag 0/1 in
1449/756; fully healthy and stable: 10 cycles.

**Not verified:** end-to-end metrics on the full real sensor data. The
~550 MB of sensor files were not run through the pipeline for this
repository version, so no real-data detection/false-alarm numbers are
claimed here. Running `python cli.py` with the files in `data/` (stage 0
exports `evaluation_summary.csv`) produces them; expect the thresholds to
be fragile, since with an 80/20 split only about 8 healthy-and-stable
cycles land in training and the 95th/99th percentiles of 8 points are
essentially "near the largest healthy distance".

## 5. Conclusions

- The vector view works: once cycles are standardised 85-vectors,
  distance-to-healthy is a sensible health score and percentile
  thresholds turn it into alerts with a controllable false-alarm rate —
  at least when enough healthy cycles exist to estimate those percentiles.
- Rank analysis is a practical redundancy check: exactly dependent
  features are found with residuals at machine precision, and dropping
  them does not change distances much.
- The weak points are the features and the reference, not the algebra:
  summary statistics can miss shape-only faults, one distance cannot
  identify which component failed, and the real dataset's 10 healthy
  cycles make the healthy reference the scarcest resource in the project.
- Natural next steps: per-component reference directions, a few Fourier
  coefficients per signal, and a time-based split for a stricter
  evaluation.
