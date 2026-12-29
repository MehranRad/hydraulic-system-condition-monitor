import argparse
import sys

import numpy as np

from core import alerts, cycle_changes, evaluation, features, healthy_reference, linear_dependence, preprocessing, similarity
from core.config import ALERT_LEVELS, CHANNELS, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_SEED, FEATURE_NAMES, N_CYCLES, SAMPLES_PER_CYCLE
from core.data_loader import get_cycle, is_valid, load_dataset, validate_dataset
from core.pipeline import export_all, prepare, run_alerts

MENU = """
 0  Run everything and export all files
 1  Inspect a cycle and validate files
 2  Features (extremes and manual check)
 3  Split and standardize
 4  Similar cycles
 5  Linear dependence (rank)
 6  Large changes between consecutive cycles
 7  Healthy reference pattern
 8  Alert system
 9  Evaluation
 q  Quit
"""


def show_table(headers, rows):
    rows = [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in row] for row in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
    print("  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))


def title(text):
    print(f"\n=== {text} ===")


def ask_int(prompt, low, high, default):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter an integer.")
            continue
        if low <= value <= high:
            return value
        print(f"Value must be between {low} and {high}.")


def ask_float(prompt, low, high, default):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if low <= value <= high:
            return value
        print(f"Value must be between {low} and {high}.")


def stage1(state):
    title("Stage 1: files and cycle")
    report = validate_dataset(state["dataset"])
    show_table(
        ["file", "rows", "cols", "expected_cols", "nan", "inf", "valid"],
        [[r["file"], r["rows"], r["cols"], r["expected_cols"], r["nan"], r["inf"], r["valid"]] for r in report],
    )
    cycle = ask_int("Cycle number", 1, N_CYCLES, 100)
    first_values, status = get_cycle(state["dataset"], cycle)
    show_table(
        ["channel", "samples", "v1", "v2", "v3", "v4", "v5"],
        [[ch, SAMPLES_PER_CYCLE[ch], *first_values[ch].tolist()] for ch in CHANNELS],
    )
    print("\nEquipment state:", status)


def stage2(state):
    title("Stage 2: features")
    p = state["prepared"]
    print("Feature matrix shape:", p.X.shape)
    print("Max TS1_mean: cycle %d (%.4f)" % features.extreme_cycle(p.X, "TS1_mean"))
    print("Max VS1_rms : cycle %d (%.4f)" % features.extreme_cycle(p.X, "VS1_rms"))
    channel = input("Channel for manual check [TS1]: ").strip().upper() or "TS1"
    if channel not in CHANNELS:
        print("Unknown channel.")
        return
    cycle = ask_int("Cycle number", 1, N_CYCLES, 1)
    show_table(
        ["feature", "manual", "numpy", "abs_diff"],
        features.compare_with_numpy(state["dataset"].signals[channel][cycle - 1]),
    )


def stage3(state):
    title("Stage 3: split and standardize")
    p = state["prepared"]
    print(f"Train: {len(p.train_idx)}  Test: {len(p.test_idx)}")
    print("Verification:", preprocessing.verify_standardization(p.Z_train, p.scaler))
    idx = [FEATURE_NAMES.index(n) for n in ("PS1_mean", "TS1_std", "VS1_rms")]
    print("\nBefore (first 5 train cycles):")
    show_table([FEATURE_NAMES[i] for i in idx], p.X[p.train_idx][:5][:, idx].tolist())
    print("\nAfter:")
    show_table([FEATURE_NAMES[i] for i in idx], p.Z_train[:5][:, idx].tolist())


def stage4(state):
    title("Stage 4: similar cycles")
    p = state["prepared"]
    print("Example test cycles:", p.test_ids[:10].tolist())
    cycle = ask_int("Test cycle number", 1, N_CYCLES, int(p.test_ids[0]))
    position = np.flatnonzero(p.test_ids == cycle)
    if len(position) == 0:
        print("This cycle is not in the test set.")
        return
    k = ask_int("Number of neighbours", 1, 50, 5)
    query = p.Z_test[position[0]]
    result = similarity.find_neighbors(query, p.Z_train, p.train_ids, k)
    show_table(
        ["euclid_rank", "train_cycle", "euclidean", "cosine", "cosine_rank"],
        [[result.euclidean_rank[i], result.ids[i], result.euclidean[i], result.cosine[i], result.cosine_rank[i]] for i in range(len(result.ids))],
    )
    print("\nTop 5 feature differences vs nearest cycle:")
    show_table(
        ["feature", "query", "neighbour", "diff"],
        similarity.top_feature_differences(query, p.Z_train[result.positions[0]], FEATURE_NAMES, 5),
    )


def stage5(state):
    title("Stage 5: linear dependence")
    p = state["prepared"]
    report = linear_dependence.analyze_rank(p.X[p.train_idx], p.Z_train, p.scaler, FEATURE_NAMES)
    print(f"Matrix: {report.n_rows} x {report.n_cols}")
    print(f"Rank (raw): {report.rank_raw}   Rank (standardized): {report.rank_standardized}")
    print("Constant columns:", report.constant_columns or "none")
    print("Dropped dependent columns:", report.dropped_names or "none")
    print(f"Selected independent columns ({len(report.selected)}), rank {report.rank_selected}:")
    print(", ".join(report.selected_names))
    print("\nDistances: full vs selected columns")
    show_table(["a", "b", "full", "selected"], linear_dependence.pair_distance_comparison(p.Z_train, report.selected))


def stage6(state):
    title("Stage 6: large changes between consecutive cycles")
    p = state["prepared"]
    results = cycle_changes.top_changes(p.Z_all, p.profile, FEATURE_NAMES)
    for rank, r in enumerate(results, start=1):
        print(f"\n#{rank}  cycle {r['from_id']} -> {r['to_id']}  distance {r['distance']:.4f}")
        print("  state before:", r["state_before"], " after:", r["state_after"], " equipment changed:", r["equipment_changed"])
        for name, channel, delta in r["features"]:
            print(f"  {name:<12} channel {channel:<5} change {delta:+.4f}")
    print("\nSummary:", cycle_changes.change_summary(p.Z_all, p.profile, results))


def stage7(state):
    title("Stage 7: healthy reference")
    p = state["prepared"]
    reference = healthy_reference.build_reference(p.Z_train, p.profile_train, p.train_ids)
    print("Healthy and stable training cycles:", len(reference.cycle_ids))
    farthest = healthy_reference.farthest_cycles(p.Z_all, np.arange(1, N_CYCLES + 1), reference.vector, FEATURE_NAMES)
    for r in farthest:
        print(f"\nCycle {r['cycle_id']}  distance {r['distance']:.4f}")
        show_table(["feature", "value", "reference", "diff"], r["features"])


def stage8(state):
    title("Stage 8: alert system")
    p = state["prepared"]
    p_low = ask_float("Suspicious percentile", 1, 99.9, state["p_low"])
    p_high = ask_float("Needs-inspection percentile", 1, 100, state["p_high"])
    if p_low >= p_high:
        print("Low percentile must be smaller than high percentile.")
        return
    state["p_low"], state["p_high"] = p_low, p_high
    run = run_alerts(p, p_low, p_high)
    print(f"Thresholds: suspicious > {run.t_low:.4f}   needs_inspection > {run.t_high:.4f}")
    print("Counts (normal, suspicious, needs_inspection):", alerts.count_levels(run.levels))
    limit = ask_int("How many test cycles to list", 0, len(p.test_ids), 15)
    show_table(
        ["cycle", "distance", "alert"],
        [[p.test_ids[i], run.test_distances[i], ALERT_LEVELS[run.levels[i]]] for i in range(limit)],
    )


def stage9(state):
    title("Stage 9: evaluation")
    p = state["prepared"]
    run = run_alerts(p, state["p_low"], state["p_high"])
    m = run.metrics
    print(f"TP={m['tp']}  FN={m['fn']}  FP={m['fp']}  TN={m['tn']}")
    for key in ("detection_rate", "false_alarm_rate"):
        value = m[key]
        print(f"{key}: {'n/a' if value is None else f'{value * 100:.2f}%'}")
    print("Stability breakdown:", evaluation.stability_breakdown(run.levels, p.profile_test))
    cases = evaluation.select_cases(run.levels, run.test_distances, p.profile_test, 5)
    outcomes = evaluation.outcome_labels(run.levels, p.profile_test)
    for label in ("correct", "wrong"):
        print(f"\n-- {label} cases --")
        for i in cases[label]:
            print(f"cycle {p.test_ids[i]}  {outcomes[i]}  distance {run.test_distances[i]:.4f}  state {p.profile_test[i].astype(int).tolist()}")
            show_table(
                ["feature", "value", "reference", "diff"],
                similarity.top_feature_differences(p.Z_test[i], run.reference.vector, FEATURE_NAMES, 5),
            )


def stage0(state):
    paths = export_all(state["prepared"], state["out_dir"], 5, state["p_low"], state["p_high"])
    print("Files written:")
    for path in paths:
        print(" ", path)


HANDLERS = {"0": stage0, "1": stage1, "2": stage2, "3": stage3, "4": stage4, "5": stage5, "6": stage6, "7": stage7, "8": stage8, "9": stage9}


def main():
    parser = argparse.ArgumentParser(description="Hydraulic system condition monitoring")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    print("Loading dataset ...")
    try:
        dataset = load_dataset(args.data_dir)
    except (FileNotFoundError, ValueError) as error:
        print("Error:", error)
        sys.exit(1)
    report = validate_dataset(dataset)
    if not is_valid(report):
        print("Dataset is invalid. Run stage 1 for the full report.")
        stage1({"dataset": dataset})
        sys.exit(1)
    X = features.build_feature_matrix(dataset.signals)
    state = {
        "dataset": dataset,
        "prepared": prepare(X, dataset.profile, args.seed),
        "out_dir": args.out_dir,
        "p_low": 95.0,
        "p_high": 99.0,
    }
    while True:
        print(MENU)
        try:
            choice = input("Select: ").strip().lower()
        except EOFError:
            break
        if choice == "q":
            break
        handler = HANDLERS.get(choice)
        if handler is None:
            print("Invalid choice.")
            continue
        try:
            handler(state)
        except (ValueError, KeyboardInterrupt, EOFError) as error:
            print("Error:", error)


if __name__ == "__main__":
    main()