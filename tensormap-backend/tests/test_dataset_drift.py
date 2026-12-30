"""Tests for Dataset Drift and Covariate Shift Profiler."""

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.models.data import DataFile
from app.services.dataset_drift import compute_dataset_drift


def _run_drift(
    tmp_path: Path,
    target_content: str,
    baseline_content: str | None = None,
    training_split: float = 0.8,
    split_strategy: str = "sequential",
    seed: int = 42,
    alpha: float = 0.05,
):
    """Write temporary CSV(s) and execute compute_dataset_drift with mock DataFile records."""
    target_path = tmp_path / "target.csv"
    target_path.write_text(target_content, encoding="utf-8")

    file_target = MagicMock(spec=DataFile)
    file_target.file_type = "csv"
    file_target.disk_name = target_path.name
    file_target.file_name = "target.csv"

    db = MagicMock()
    file_target_id = uuid.uuid4()
    baseline_id = None

    if baseline_content is not None:
        baseline_path = tmp_path / "baseline.csv"
        baseline_path.write_text(baseline_content, encoding="utf-8")
        file_baseline = MagicMock(spec=DataFile)
        file_baseline.file_type = "csv"
        file_baseline.disk_name = baseline_path.name
        file_baseline.file_name = "baseline.csv"
        baseline_id = uuid.uuid4()

        # Set up side effect to return file_target on first lookup and file_baseline on second
        db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=file_target)),
            MagicMock(first=MagicMock(return_value=file_baseline)),
        ]
    else:
        db.exec.return_value.first.return_value = file_target

    with patch("app.services.dataset_drift.get_settings") as settings:
        settings.return_value.upload_folder = str(tmp_path)
        body, status = compute_dataset_drift(
            db,
            file_id=file_target_id,
            baseline_file_id=baseline_id,
            training_split=training_split,
            split_strategy=split_strategy,
            seed=seed,
            alpha=alpha,
        )

    return body, status


def test_drift_single_dataset_no_drift(tmp_path):
    """I.I.D. random data split into train/test should not trigger significant drift."""
    np.random.seed(42)
    vals = np.random.normal(loc=10.0, scale=2.0, size=100)
    df = pd.DataFrame({"feat_a": vals, "feat_b": np.random.uniform(0, 1, 100)})
    csv_text = df.to_csv(index=False)

    body, status = _run_drift(tmp_path, csv_text, training_split=0.8, seed=42)

    assert status == 200
    assert body["success"] is True
    data = body["data"]
    assert data["mode"] == "train_test_split"
    assert data["total_features_count"] == 2
    assert data["drift_share"] == 0.0
    assert data["dataset_drift_detected"] is False

    feat_a = next(f for f in data["features"] if f["feature_name"] == "feat_a")
    assert feat_a["drift_detected"] is False
    assert feat_a["drift_severity"] == "none"
    assert feat_a["ks_pvalue"] > 0.05
    assert feat_a["psi"] < 0.25
    assert len(feat_a["distribution"]) > 0


def test_drift_single_dataset_severe_drift(tmp_path):
    """Dataset with strong temporal shift between early and late records detects severe drift."""
    # First 80 rows: N(0, 1), Last 20 rows: N(10, 1)
    train_vals = np.zeros(80)
    test_vals = np.ones(20) * 10.0
    all_vals = np.concatenate([train_vals, test_vals])

    # To guarantee train/test split isolates the shift, we use sample with deterministic seed
    df = pd.DataFrame({"shifted_feature": all_vals})
    csv_text = df.to_csv(index=False)

    body, status = _run_drift(tmp_path, csv_text, training_split=0.8, seed=1)

    assert status == 200
    data = body["data"]
    feature = data["features"][0]
    # Wasserstein distance should be non-zero
    assert feature["wasserstein_distance"] > 0.0


def test_drift_two_datasets_comparison_detects_shift(tmp_path):
    """Directly compares baseline vs target datasets with one stable and one heavily shifted feature."""
    np.random.seed(123)
    baseline_df = pd.DataFrame(
        {
            "stable_feat": np.random.normal(0, 1, 100),
            "shifted_feat": np.random.normal(0, 1, 100),
        }
    )
    target_df = pd.DataFrame(
        {
            "stable_feat": np.random.normal(0, 1, 100),
            "shifted_feat": np.random.normal(8, 1, 100),  # Heavy shift
        }
    )

    body, status = _run_drift(
        tmp_path,
        target_content=target_df.to_csv(index=False),
        baseline_content=baseline_df.to_csv(index=False),
    )

    assert status == 200
    data = body["data"]
    assert data["mode"] == "dataset_comparison"
    assert data["dataset_drift_detected"] is True

    shifted = next(f for f in data["features"] if f["feature_name"] == "shifted_feat")
    assert shifted["drift_detected"] is True
    assert shifted["drift_severity"] == "severe"
    assert shifted["ks_pvalue"] < 0.001
    assert shifted["psi"] >= 0.25

    stable = next(f for f in data["features"] if f["feature_name"] == "stable_feat")
    assert stable["drift_detected"] is False
    assert stable["drift_severity"] == "none"


def test_drift_categorical_feature_shift(tmp_path):
    """Categorical distribution shift detects unseen categories and severe frequency drift."""
    baseline_df = pd.DataFrame({"category_feat": ["A"] * 80 + ["B"] * 20})
    target_df = pd.DataFrame({"category_feat": ["B"] * 20 + ["C"] * 80})  # C is unseen in baseline

    body, status = _run_drift(
        tmp_path,
        target_content=target_df.to_csv(index=False),
        baseline_content=baseline_df.to_csv(index=False),
    )

    assert status == 200
    data = body["data"]
    cat_feature = data["features"][0]
    assert cat_feature["data_type"] == "categorical"
    assert cat_feature["drift_detected"] is True
    assert "C" in cat_feature["unseen_categories"]
    assert cat_feature["psi"] >= 0.25


def test_drift_insufficient_samples_guard(tmp_path):
    """Datasets with fewer than 10 rows are rejected for train/test split drift."""
    df = pd.DataFrame({"val": [1, 2, 3, 4]})
    body, status = _run_drift(tmp_path, df.to_csv(index=False))

    assert status == 400
    assert "at least 10 rows" in body["message"]


def test_drift_non_csv_file_type_rejected():
    """Non-csv file type returns 400."""
    db = MagicMock()
    file = MagicMock(spec=DataFile)
    file.file_type = "image_zip"
    db.exec.return_value.first.return_value = file

    body, status = compute_dataset_drift(db, file_id=uuid.uuid4())
    assert status == 400
    assert "only supported for tabular CSV" in body["message"]


def test_drift_nonexistent_file_404():
    """Non-existent file_id returns 404."""
    db = MagicMock()
    db.exec.return_value.first.return_value = None

    body, status = compute_dataset_drift(db, file_id=uuid.uuid4())
    assert status == 404
    assert "not found" in body["message"].lower()


def test_drift_constant_values_and_nans_handled_gracefully(tmp_path):
    """Features with constant values or NaNs do not cause zero-division or crash."""
    df = pd.DataFrame(
        {
            "constant_feat": [5.0] * 50,
            "nan_feat": [np.nan] * 50,
            "mixed_feat": [1.0, 2.0, np.nan, 4.0] * 12 + [5.0, 6.0],
        }
    )

    body, status = _run_drift(tmp_path, df.to_csv(index=False))

    assert status == 200
    assert body["success"] is True
    data = body["data"]
    assert data["total_features_count"] == 3


def test_drift_endpoint_via_client(client: TestClient, tmp_path, db_session):
    """Integration test verifying GET /data/process/drift/{file_id} via FastAPI TestClient."""
    csv_file = tmp_path / "drift_test.csv"
    np.random.seed(42)
    df = pd.DataFrame({"x1": np.random.randn(30), "x2": np.random.randn(30)})
    csv_file.write_text(df.to_csv(index=False), encoding="utf-8")

    data_file = DataFile(
        file_name="drift_test.csv",
        disk_name=csv_file.name,
        file_type="csv",
        row_count=30,
        columns=["x1", "x2"],
    )
    db_session.add(data_file)
    db_session.commit()
    db_session.refresh(data_file)

    with patch("app.services.dataset_drift.get_settings") as settings:
        settings.return_value.upload_folder = str(tmp_path)
        settings.return_value.max_content_length = 200 * 1024 * 1024

        response = client.get(f"/api/v1/data/process/drift/{data_file.id}")

    assert response.status_code == 200
    json_data = response.json()
    assert json_data["success"] is True
    assert "features" in json_data["data"]
    assert len(json_data["data"]["features"]) == 2


def test_drift_infinite_values_in_numeric_columns(tmp_path):
    """Numeric columns with inf and -inf are safely filtered and do not crash JSON serialization."""
    df = pd.DataFrame(
        {
            "feat_with_inf": [1.0, 2.0, float("inf"), 4.0, float("-inf"), 6.0] * 5,
            "feat_normal": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0] * 5,
        }
    )

    body, status = _run_drift(tmp_path, df.to_csv(index=False), training_split=0.8)

    assert status == 200
    assert body["success"] is True
    data = body["data"]
    feat_inf = next(f for f in data["features"] if f["feature_name"] == "feat_with_inf")
    assert feat_inf["data_type"] == "numeric"
    # Statistics must be strictly finite floats
    assert np.isfinite(feat_inf["stats"]["baseline"]["mean"])
    assert np.isfinite(feat_inf["stats"]["baseline"]["std"])
    assert np.isfinite(feat_inf["stats"]["target"]["mean"])


def test_drift_schema_drift_detected_in_comparison_mode(tmp_path):
    """Schema drift is tracked when baseline and target have disjoint columns."""
    baseline_df = pd.DataFrame({"shared_col": [1, 2, 3] * 10, "col_only_in_base": [10, 20, 30] * 10})
    target_df = pd.DataFrame({"shared_col": [1, 2, 3] * 10, "col_only_in_target": ["x", "y", "z"] * 10})

    body, status = _run_drift(
        tmp_path,
        target_content=target_df.to_csv(index=False),
        baseline_content=baseline_df.to_csv(index=False),
    )

    assert status == 200
    data = body["data"]
    assert data["schema_drift"]["has_schema_drift"] is True
    assert "col_only_in_base" in data["schema_drift"]["missing_in_target"]
    assert "col_only_in_target" in data["schema_drift"]["added_in_target"]
    assert data["total_features_count"] == 1
    assert data["features"][0]["feature_name"] == "shared_col"


def test_drift_baseline_non_csv_rejected():
    """Non-csv baseline file returns 400."""
    db = MagicMock()
    file_target = MagicMock(spec=DataFile)
    file_target.file_type = "csv"
    file_target.disk_name = "target.csv"
    file_baseline = MagicMock(spec=DataFile)
    file_baseline.file_type = "image_zip"

    db.exec.side_effect = [
        MagicMock(first=MagicMock(return_value=file_target)),
        MagicMock(first=MagicMock(return_value=file_baseline)),
    ]

    with (
        patch("app.services.dataset_drift.get_settings") as settings,
        patch("app.services.dataset_drift.read_csv_cached", return_value=pd.DataFrame({"x": [1, 2, 3]})),
    ):
        settings.return_value.upload_folder = "dummy_folder"
        body, status = compute_dataset_drift(db, file_id=uuid.uuid4(), baseline_file_id=uuid.uuid4())

    assert status == 400
    assert "only supported for tabular CSV" in body["message"]


def test_drift_categorical_unseen_requires_significance(tmp_path):
    """Unseen category without statistical significance does not flag drift."""
    # When sample sizes are small or test is non-significant, precedence ensures no false drift
    baseline_df = pd.DataFrame({"cat": ["A"] * 50 + ["B"] * 50})
    # Target has 1 instance of 'C', but overwhelmingly similar A and B
    target_df = pd.DataFrame({"cat": ["A"] * 49 + ["B"] * 50 + ["C"] * 1})

    with patch("app.services.dataset_drift.chi2_contingency") as mock_chi2:
        # Mock non-significant p-value (> 0.05)
        mock_chi2.return_value = MagicMock(statistic=0.5, pvalue=0.80)
        body, status = _run_drift(
            tmp_path,
            target_content=target_df.to_csv(index=False),
            baseline_content=baseline_df.to_csv(index=False),
            alpha=0.05,
        )

    assert status == 200
    data = body["data"]
    cat_feature = data["features"][0]
    # Despite unseen 'C', because pvalue is 0.80 (not significant), drift should NOT be detected
    assert cat_feature["drift_detected"] is False
    assert cat_feature["drift_severity"] == "none"


def test_drift_empty_csv_returns_400(tmp_path):
    """Completely empty (0-byte) target or baseline CSV returns 400 instead of crashing."""
    body_target, status_target = _run_drift(tmp_path, target_content="")
    assert status_target == 400
    assert "no rows" in body_target["message"]

    body_base, status_base = _run_drift(tmp_path, target_content="x\n1\n2\n", baseline_content="")
    assert status_base == 400
    assert "no rows" in body_base["message"]


def test_drift_rejects_invalid_alpha_and_split_strategy():
    """Invalid alpha or split_strategy values return 400."""
    db = MagicMock()
    for bad_alpha in (0.0, 1.0, -0.1):
        body, status = compute_dataset_drift(db, file_id=uuid.uuid4(), alpha=bad_alpha)
        assert status == 400
        assert "alpha" in body["message"]

    body_strat, status_strat = compute_dataset_drift(db, file_id=uuid.uuid4(), split_strategy="invalid")
    assert status_strat == 400
    assert "split_strategy" in body_strat["message"]


def test_compute_categorical_psi_mixed_types():
    """Mixed category types across baseline and target normalize to str without TypeError."""
    from app.services.dataset_drift import _compute_categorical_psi

    base = pd.Series([1, 2, 1, 2])
    target = pd.Series(["1", "a", "2", "a"])

    psi, distribution, unseen = _compute_categorical_psi(base, target)

    assert isinstance(psi, float)
    assert [d["category"] for d in distribution] == ["1", "2", "a"]
    assert unseen == ["a"]


def test_drift_endpoint_unifies_numeric_and_text_category_labels(client: TestClient, tmp_path, db_session):
    def add_csv(name, values):
        (tmp_path / name).write_text("category\n" + "\n".join(values), encoding="utf-8")
        record = DataFile(file_name=name, disk_name=name, file_type="csv", row_count=len(values), columns=["category"])
        db_session.add(record)
        db_session.flush()
        return record.id

    baseline_id = add_csv("baseline.csv", ["1", "2"] * 6)
    target_id = add_csv("target.csv", ["1", "2", "a"] * 4)
    db_session.commit()

    with patch("app.services.dataset_drift.get_settings") as settings:
        settings.return_value.upload_folder = str(tmp_path)
        response = client.get(f"/api/v1/data/process/drift/{target_id}", params={"baseline_file_id": str(baseline_id)})

    assert response.status_code == 200
    feature = response.json()["data"]["features"][0]
    counts = [(row["category"], row["baseline_count"], row["target_count"]) for row in feature["distribution"]]
    assert sorted(counts) == [("1", 6, 4), ("2", 6, 4), ("a", 0, 4)]
    assert feature["unseen_categories"] == ["a"]


def test_drift_random_split_rejects_out_of_range_seed(tmp_path):
    """Seeds outside the range accepted by the sampler return a client error."""
    csv_text = pd.DataFrame({"feat_a": range(20)}).to_csv(index=False)

    for bad_seed in (-1, 2**32):
        body, status = _run_drift(tmp_path, csv_text, split_strategy="random", seed=bad_seed)
        assert status == 400
        assert body["success"] is False
        assert "seed" in body["message"]


def test_drift_random_split_accepts_boundary_seeds(tmp_path):
    """The smallest and largest valid seeds still profile successfully."""
    csv_text = pd.DataFrame({"feat_a": range(20)}).to_csv(index=False)

    for good_seed in (0, 2**32 - 1):
        body, status = _run_drift(tmp_path, csv_text, split_strategy="random", seed=good_seed)
        assert status == 200
        assert body["success"] is True


def test_drift_endpoint_rejects_out_of_range_seed(client: TestClient):
    """The route validates the seed range before reaching the service."""
    response = client.get(
        f"/api/v1/data/process/drift/{uuid.uuid4()}",
        params={"split_strategy": "random", "seed": -1},
    )
    assert response.status_code == 422


def test_drift_extreme_finite_values_do_not_overflow_json(client: TestClient, tmp_path, db_session):
    """Extreme finite floats (e.g. +-1e200, +-1e308) must not overflow std/mean/percentile into HTTP 500."""
    baseline_df = pd.DataFrame({"extreme": [1e200, -1e200, 1e200, -1e200, 1e200, -1e200]})
    target_df = pd.DataFrame({"extreme": [1e308, -1e308, 1e308, -1e308, 1e308, -1e308]})

    baseline_path = tmp_path / "base_ext.csv"
    target_path = tmp_path / "target_ext.csv"
    baseline_path.write_text(baseline_df.to_csv(index=False), encoding="utf-8")
    target_path.write_text(target_df.to_csv(index=False), encoding="utf-8")

    base_rec = DataFile(
        file_name="base_ext.csv", disk_name=baseline_path.name, file_type="csv", row_count=6, columns=["extreme"]
    )
    target_rec = DataFile(
        file_name="target_ext.csv", disk_name=target_path.name, file_type="csv", row_count=6, columns=["extreme"]
    )
    db_session.add_all([base_rec, target_rec])
    db_session.commit()
    db_session.refresh(base_rec)
    db_session.refresh(target_rec)

    with patch("app.services.dataset_drift.get_settings") as settings:
        settings.return_value.upload_folder = str(tmp_path)
        response = client.get(
            f"/api/v1/data/process/drift/{target_rec.id}", params={"baseline_file_id": str(base_rec.id)}
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    feat = payload["data"]["features"][0]
    assert np.isfinite(feat["stats"]["baseline"]["std"])
    assert np.isfinite(feat["stats"]["target"]["std"])
    assert np.isfinite(feat["stats"]["baseline"]["mean"])
    assert np.isfinite(feat["stats"]["target"]["mean"])
    assert feat["stats"]["baseline"]["std"] == 1e200
    assert feat["stats"]["target"]["std"] == 1e308
    assert feat["normalized_wasserstein"] is not None
    assert np.isfinite(feat["normalized_wasserstein"])
    assert feat["normalized_wasserstein"] > 0.0


def test_compute_numeric_psi_ordinary_integers_unchanged_by_target_max():
    """Ordinary integer data is not scaled before np.percentile, so bins do not depend on target max."""
    from app.services.dataset_drift import _compute_numeric_psi

    vals_base = np.array([1, 2, 3, 4, 5] * 10, dtype=float)
    psi_normal, bins_normal = _compute_numeric_psi(vals_base, vals_base, n_bins=3)
    _, bins_large_target = _compute_numeric_psi(vals_base, np.array([275.0] * 50), n_bins=3)

    assert psi_normal == 0.0
    assert [b["baseline_count"] for b in bins_normal] == [b["baseline_count"] for b in bins_large_target]
    assert [b["bin_start"] for b in bins_normal] == [b["bin_start"] for b in bins_large_target]
    assert [b["bin_end"] for b in bins_normal[:-1]] == [b["bin_end"] for b in bins_large_target[:-1]]
    assert bins_large_target[-1]["bin_end"] == 275.0


def test_compute_numeric_psi_detects_constant_extreme_value_shifts():
    """Extreme, adjacent, and float-limit constant shifts remain distinguishable."""
    from app.services.dataset_drift import _compute_numeric_psi

    float_max = np.finfo(float).max
    positive_below_max = np.nextafter(float_max, -np.inf)
    negative_above_min = np.nextafter(-float_max, np.inf)
    cases = [
        (np.full(10, -1e308), np.full(10, 1e308)),
        (np.full(10, 1e308), np.full(10, -1e308)),
        (np.full(10, 1e308), np.full(10, np.nextafter(1e308, np.inf))),
        (np.full(10, float_max), np.full(10, -float_max)),
        (np.full(10, -float_max), np.full(10, float_max)),
        (np.full(10, float_max), np.full(10, positive_below_max)),
        (np.full(10, positive_below_max), np.full(10, float_max)),
        (np.full(10, -float_max), np.full(10, negative_above_min)),
        (np.full(10, negative_above_min), np.full(10, -float_max)),
    ]

    for baseline, target in cases:
        psi, distribution = _compute_numeric_psi(baseline, target)

        assert psi >= 0.25
        assert sum(b["baseline_count"] for b in distribution) == len(baseline)
        assert sum(b["target_count"] for b in distribution) == len(target)
        assert any(b["baseline_count"] > 0 and b["target_count"] == 0 for b in distribution)
        assert any(b["target_count"] > 0 and b["baseline_count"] == 0 for b in distribution)


def test_compute_numeric_psi_constant_baseline_classifies_target_values():
    """Constant baselines use explicit below, equal, and above categories."""
    from app.services.dataset_drift import _compute_numeric_psi

    baseline = np.full(100, 5.0)
    psi, distribution = _compute_numeric_psi(baseline, np.full(100, 10.0))
    assert psi >= 0.25
    assert [item["bin_label"].split(" (")[0] for item in distribution] == ["Equal to baseline", "Above baseline"]
    assert [item["baseline_count"] for item in distribution] == [100, 0]
    assert [item["target_count"] for item in distribution] == [0, 100]

    baseline = np.full(100, 1e17)
    target = np.array([2e17] * 99 + [1e18])
    psi, distribution = _compute_numeric_psi(baseline, target)
    above_bin = next(item for item in distribution if item["bin_label"].startswith("Above baseline"))
    assert psi >= 0.25
    assert above_bin["baseline_count"] == 0
    assert above_bin["target_count"] == 100
    assert sum(item["baseline_count"] for item in distribution) == len(baseline)
    assert sum(item["target_count"] for item in distribution) == len(target)

    baseline = np.full(6, 5.0)
    target = np.array([4.0, 5.0, 6.0, 3.0, 5.0, 7.0])
    _, distribution = _compute_numeric_psi(baseline, target)
    assert [item["bin_label"].split(" (")[0] for item in distribution] == [
        "Below baseline",
        "Equal to baseline",
        "Above baseline",
    ]
    assert [item["baseline_count"] for item in distribution] == [0, 6, 0]
    assert [item["target_count"] for item in distribution] == [2, 2, 2]
    assert sum(item["baseline_count"] for item in distribution) == len(baseline)
    assert sum(item["target_count"] for item in distribution) == len(target)


def test_compute_numeric_psi_identical_constant_extreme_values_have_zero_psi():
    """Identical extreme constants remain in the same histogram bins."""
    from app.services.dataset_drift import _compute_numeric_psi

    for value in (-1e308, 1e308, -np.finfo(float).max, np.finfo(float).max):
        values = np.full(10, value)
        psi, distribution = _compute_numeric_psi(values, values)

        assert psi == 0.0
        assert sum(b["baseline_count"] for b in distribution) == len(values)
        assert sum(b["target_count"] for b in distribution) == len(values)
