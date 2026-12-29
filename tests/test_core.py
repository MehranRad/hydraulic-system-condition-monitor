import numpy as np
import pytest

from core import alerts, evaluation, features, healthy_reference, linear_dependence, preprocessing, similarity
from core.config import FEATURE_NAMES
from core.pipeline import prepare, run_alerts
from core.utils import top_k_indices


def test_extract_features_known_values():
    result = features.extract_features(np.array([[1.0, 2.0, 3.0, 4.0]]))[0]
    mean, minimum, maximum, std, rms = result
    assert mean == pytest.approx(2.5)
    assert minimum == 1.0
    assert maximum == 4.0
    assert std == pytest.approx(np.sqrt(1.25))
    assert rms == pytest.approx(np.sqrt(7.5))


def test_manual_features_match_numpy_and_reject_empty():
    signal = np.array([3.0, -1.0, 4.0, 4.0])
    for _, manual, vectorized, diff in features.compare_with_numpy(signal):
        assert manual == pytest.approx(vectorized)
        assert diff < 1e-12
    with pytest.raises(ValueError):
        features.manual_features([])


def test_feature_matrix_has_85_columns():
    from core.config import CHANNELS

    signals = {channel: np.ones((3, 10)) for channel in CHANNELS}
    X = features.build_feature_matrix(signals)
    assert X.shape == (3, 85)
    assert len(FEATURE_NAMES) == 85


def test_split_is_disjoint_and_keeps_both_sides():
    train, test = preprocessing.split_indices(10, train_ratio=0.8, seed=42)
    assert len(train) == 8
    assert len(test) == 2
    assert set(train).isdisjoint(test)
    train, test = preprocessing.split_indices(2, train_ratio=0.99, seed=1)
    assert len(train) == 1 and len(test) == 1
    with pytest.raises(ValueError):
        preprocessing.split_indices(1)


def test_scaler_standardizes_and_zeroes_constant_columns():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    scaler = preprocessing.fit_scaler(X)
    Z = scaler.transform(X)
    assert Z[:, 0].mean() == pytest.approx(0.0)
    assert Z[:, 0].std() == pytest.approx(1.0)
    assert np.all(Z[:, 1] == 0.0)
    assert preprocessing.verify_standardization(Z, scaler)["ok"]
    # a single cycle (1D) transforms to the same shape
    assert scaler.transform(X[0]).shape == (2,)


def test_cosine_similarity_cases():
    assert similarity.cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert similarity.cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert similarity.cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)
    assert similarity.cosine_similarity(np.zeros(2), np.ones(2)) == 0.0
    values = similarity.cosine_similarities(np.array([1.0, 1.0]), np.eye(2))
    assert np.all(values <= 1.0) and np.all(values >= -1.0)


def test_find_neighbors_orders_by_euclidean_distance():
    Z_train = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
    result = similarity.find_neighbors(np.array([0.1, 0.0]), Z_train, np.array([10, 20, 30]), k=2)
    assert result.ids.tolist() == [10, 30]
    assert result.euclidean.tolist() == pytest.approx([0.1, 0.9])
    assert result.cosine_top_ids[0] == 30


def test_top_k_indices_clamps_k():
    assert top_k_indices(np.array([1.0, 5.0, 3.0]), 2).tolist() == [1, 2]
    assert top_k_indices(np.array([1.0, 5.0]), -1).tolist() == []
    assert top_k_indices(np.array([1.0, 5.0]), 99).tolist() == [1, 0]


def test_rank_selection_drops_exactly_dependent_column():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    Z = np.column_stack([a, b, 2.0 * a - b])
    selected = linear_dependence.select_independent_columns(Z, [0, 1, 2])
    assert selected == [0, 1]
    assert linear_dependence.relative_residual(Z[:, selected], Z[:, 2]) < 1e-10
    assert linear_dependence.relative_residual(Z[:, selected], rng.normal(size=50)) > 0.1


def test_healthy_reference_and_faulty_mask():
    profile = np.array(
        [[100, 100, 0, 130, 0], [100, 100, 0, 130, 1], [3, 100, 0, 130, 0]], dtype=float
    )
    # reference needs healthy *and* stable; faulty only looks at equipment
    assert healthy_reference.healthy_mask(profile).tolist() == [True, False, False]
    assert healthy_reference.faulty_mask(profile).tolist() == [False, False, True]
    Z = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    reference = healthy_reference.build_reference(Z, profile, np.array([1, 2, 3]))
    assert reference.cycle_ids.tolist() == [1]
    assert healthy_reference.distance_to_reference(Z, reference.vector).tolist() == pytest.approx([0.0, 2.0, 3.0])


def test_alert_thresholds_and_classification():
    healthy = np.arange(1.0, 101.0)
    t_low, t_high = alerts.compute_thresholds(healthy, 95.0, 99.0)
    assert t_low == pytest.approx(95.05)
    assert t_high == pytest.approx(99.01)
    levels = alerts.classify(np.array([50.0, 97.0, 150.0]), t_low, t_high)
    assert levels.tolist() == [0, 1, 2]
    assert alerts.count_levels(levels) == [1, 1, 1]
    with pytest.raises(ValueError):
        alerts.classify(np.array([1.0]), 2.0, 1.0)


def test_evaluation_metrics():
    profile = np.array(
        [[3, 100, 0, 130, 0], [3, 100, 0, 130, 0], [100, 100, 0, 130, 0], [100, 100, 0, 130, 0]],
        dtype=float,
    )
    metrics = evaluation.evaluate_alerts(np.array([1, 0, 2, 0]), profile)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (1, 1, 1, 1)
    assert metrics["detection_rate"] == pytest.approx(0.5)
    assert metrics["false_alarm_rate"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.5)


def test_prepare_does_not_truncate_integer_features():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 100, size=(40, 6))
    profile = np.tile([100, 100, 0, 130, 0], (40, 1)).astype(float)
    prepared = prepare(X, profile, seed=42)
    assert prepared.Z_all.dtype == np.float64
    assert np.any(prepared.Z_all != np.round(prepared.Z_all))
    with pytest.raises(ValueError):
        prepare(X, profile[:10])


def test_run_alerts_end_to_end_on_synthetic_features():
    rng = np.random.default_rng(7)
    n_healthy, n_faulty = 80, 40
    X = np.vstack([rng.normal(0, 1, (n_healthy, 10)), rng.normal(4, 1, (n_faulty, 10))])
    profile = np.vstack(
        [np.tile([100, 100, 0, 130, 0], (n_healthy, 1)), np.tile([3, 100, 0, 130, 0], (n_faulty, 1))]
    ).astype(float)
    prepared = prepare(X, profile, seed=42)
    run = run_alerts(prepared)
    assert run.t_low < run.t_high
    assert run.metrics["detection_rate"] > 0.9
    assert run.metrics["false_alarm_rate"] < 0.2
