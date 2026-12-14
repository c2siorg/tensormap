import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.schemas.data_process import TransformationItem
from app.services.data_process import _TRANSFORMATION_REGISTRY, preprocess_data


def _make_db() -> MagicMock:
    file = MagicMock()
    file.file_name = "test"
    file.file_type = "csv"
    db = MagicMock()
    db.exec.return_value.first.return_value = file
    return db


def _run(df: pd.DataFrame, transformation: str, feature: str, params: dict = None):
    db = _make_db()
    items = [TransformationItem(transformation=transformation, feature=feature, params=params)]
    with (
        patch("app.services.data_process.select"),
        patch("app.services.data_process.pd.read_csv", return_value=df.copy()),
        patch("app.services.data_process.get_settings") as mock_settings,
        patch("app.services.data_process.shutil.copy2"),
        patch("app.services.data_process.os.replace"),
        patch("pandas.DataFrame.to_csv"),
    ):
        mock_settings.return_value.upload_folder = "/tmp"
        result, status_code = preprocess_data(db, uuid.uuid4(), items)
    return result, status_code


def _run_df(df: pd.DataFrame, transformation: str, feature: str, params: dict = None) -> pd.DataFrame:
    """Like _run but captures and returns the processed DataFrame."""
    db = _make_db()
    items = [TransformationItem(transformation=transformation, feature=feature, params=params)]
    saved = {}

    def capture(self_df, path, index=False):
        saved["df"] = self_df.copy()

    with (
        patch("app.services.data_process.select"),
        patch("app.services.data_process.pd.read_csv", return_value=df.copy()),
        patch("app.services.data_process.get_settings") as mock_settings,
        patch("app.services.data_process.shutil.copy2"),
        patch("app.services.data_process.os.replace"),
        patch.object(pd.DataFrame, "to_csv", capture),
    ):
        mock_settings.return_value.upload_folder = "/tmp"
        preprocess_data(db, uuid.uuid4(), items)
    return saved["df"]


class TestMinMaxNormalization:
    def test_returns_200(self):
        df = pd.DataFrame({"score": [10, 20, 30, 40, 50]})
        _, status_code = _run(df, "Min-Max Normalization", "score")
        assert status_code == 200

    def test_scales_to_zero_one(self):
        df = pd.DataFrame({"score": [10.0, 20.0, 30.0, 40.0, 50.0]})
        result_df = _run_df(df, "Min-Max Normalization", "score")
        assert result_df["score"].min() == pytest.approx(0.0)
        assert result_df["score"].max() == pytest.approx(1.0)

    def test_constant_column_returns_zeros(self):
        df = pd.DataFrame({"score": [5.0, 5.0, 5.0]})
        result_df = _run_df(df, "Min-Max Normalization", "score")
        assert (result_df["score"] == 0.0).all()

    def test_constant_column_keeps_missing_values_missing(self):
        df = pd.DataFrame({"score": [5.0, None, 5.0]})
        result_df = _run_df(df, "Min-Max Normalization", "score")
        assert result_df["score"].iloc[0] == 0.0
        assert pd.isna(result_df["score"].iloc[1])
        assert result_df["score"].iloc[2] == 0.0


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
class TestScalingOverflow:
    def test_min_max_int64_extremes(self):
        info = np.iinfo(np.int64)
        df = pd.DataFrame({"score": [info.max, info.min, 0]})
        result_df = _run_df(df, "Min-Max Normalization", "score")
        assert result_df["score"].tolist() == pytest.approx([1.0, 0.0, 0.5])

    def test_min_max_range_overflow_rejected(self):
        df = pd.DataFrame({"score": [1e308, -1e308, 5.0]})
        result, status_code = _run(df, "Min-Max Normalization", "score")
        assert status_code == 422
        assert "too large" in result["message"]

    @pytest.mark.parametrize("values", [[1e308, -1e308, 5.0], [1e308, 1e308, 1e308]])
    def test_zscore_overflow_rejected(self, values):
        df = pd.DataFrame({"val": values})
        result, status_code = _run(df, "Z-score Standardization", "val")
        assert status_code == 422
        assert "too large" in result["message"]


class TestZscoreStandardization:
    def test_returns_200(self):
        df = pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
        _, status_code = _run(df, "Z-score Standardization", "val")
        assert status_code == 200

    def test_mean_near_zero_std_near_one(self):
        df = pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result_df = _run_df(df, "Z-score Standardization", "val")
        assert result_df["val"].mean() == pytest.approx(0.0, abs=1e-10)
        assert result_df["val"].std() == pytest.approx(1.0, abs=1e-10)

    def test_constant_column_returns_zeros(self):
        df = pd.DataFrame({"val": [3.0, 3.0, 3.0]})
        result_df = _run_df(df, "Z-score Standardization", "val")
        assert (result_df["val"] == 0.0).all()

    def test_constant_column_keeps_missing_values_missing(self):
        df = pd.DataFrame({"val": [3.0, None, 3.0]})
        result_df = _run_df(df, "Z-score Standardization", "val")
        assert result_df["val"].iloc[0] == 0.0
        assert pd.isna(result_df["val"].iloc[1])
        assert result_df["val"].iloc[2] == 0.0


class TestLogTransform:
    def test_returns_200(self):
        df = pd.DataFrame({"price": [1.0, 10.0, 100.0, 1000.0]})
        _, status_code = _run(df, "Log Transform", "price")
        assert status_code == 200

    def test_applies_log1p(self):
        values = [1.0, 10.0, 100.0, 1000.0]
        df = pd.DataFrame({"price": values})
        result_df = _run_df(df, "Log Transform", "price")
        expected = [np.log1p(v) for v in values]
        for got, exp in zip(result_df["price"], expected, strict=False):
            assert got == pytest.approx(exp)

    def test_zero_input_gives_zero(self):
        df = pd.DataFrame({"price": [0.0]})
        result_df = _run_df(df, "Log Transform", "price")
        assert result_df["price"].iloc[0] == pytest.approx(0.0)

    def test_rejects_values_below_negative_one(self):
        df = pd.DataFrame({"price": [1.0, -2.0, 3.0]})
        result, status_code = _run(df, "Log Transform", "price")
        assert status_code == 422
        assert "below -1" in result["message"]

    def test_rejects_value_of_exactly_negative_one(self):
        # x == -1 makes log(1+x) == log(0) == -inf, which silently corrupts
        # the dataset with infinite values (issue #408).
        df = pd.DataFrame({"price": [1.0, -1.0, 3.0]})
        result, status_code = _run(df, "Log Transform", "price")
        assert status_code == 422
        assert result["success"] is False
        assert "-1" in result["message"]

    def test_accepts_values_just_above_negative_one(self):
        # The domain of log(1+x) is x > -1; values arbitrarily close to -1
        # are finite and must keep working.
        df = pd.DataFrame({"price": [-0.999, 0.0, 3.0]})
        result_df = _run_df(df, "Log Transform", "price")
        assert np.isfinite(result_df["price"]).all()
        assert result_df["price"].iloc[0] == pytest.approx(np.log1p(-0.999))

    @pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
    def test_rejects_infinite_values(self, bad_val):
        df = pd.DataFrame({"price": [1.0, bad_val, 3.0]})
        result, status_code = _run(df, "Log Transform", "price")
        assert status_code == 422
        assert "infinite" in result["message"]


class TestFillMissingValues:
    def test_returns_200(self):
        df = pd.DataFrame({"age": [25.0, None, 35.0, None, 45.0]})
        _, status_code = _run(df, "Fill Missing Values", "age")
        assert status_code == 200

    def test_default_strategy_is_mean(self):
        df = pd.DataFrame({"age": [10.0, None, 30.0]})
        result_df = _run_df(df, "Fill Missing Values", "age")
        assert result_df["age"].isna().sum() == 0
        assert result_df["age"].iloc[1] == pytest.approx(20.0)

    def test_median_strategy(self):
        df = pd.DataFrame({"age": [10.0, None, 30.0, 40.0, 50.0]})
        result_df = _run_df(df, "Fill Missing Values", "age", params={"strategy": "median"})
        assert result_df["age"].isna().sum() == 0
        assert result_df["age"].iloc[1] == pytest.approx(df["age"].median())

    def test_mode_strategy(self):
        df = pd.DataFrame({"val": [1.0, 1.0, None, 2.0]})
        result_df = _run_df(df, "Fill Missing Values", "val", params={"strategy": "mode"})
        assert result_df["val"].isna().sum() == 0
        assert result_df["val"].iloc[2] == pytest.approx(1.0)

    def test_params_none_defaults_to_mean(self):
        df = pd.DataFrame({"age": [10.0, None, 30.0]})
        result_df = _run_df(df, "Fill Missing Values", "age", params=None)
        assert result_df["age"].isna().sum() == 0
        assert result_df["age"].iloc[1] == pytest.approx(20.0)


class TestTransformationValidation:
    """Ensure the registry accepts all valid names and rejects unknown ones."""

    @pytest.mark.parametrize("transformation", list(_TRANSFORMATION_REGISTRY.keys()))
    def test_valid_transformation_accepted(self, transformation):
        df = pd.DataFrame({"col": [1.0, 2.0, 3.0], "other": [4.0, 5.0, 6.0]})
        _, status_code = _run(df, transformation, "col")
        assert status_code != 422, f"{transformation} was rejected as unknown"

    def test_invalid_transformation_rejected(self):
        df = pd.DataFrame({"col": [1.0, 2.0, 3.0]})
        result, status_code = _run(df, "Not A Real Transform", "col")
        assert status_code == 422
        assert result["success"] is False
        assert "Not A Real Transform" in result["message"]
        assert "One Hot Encoding" in result["message"]


class TestTransformationCorrectness:
    """Verify that transformations produce expected observable side-effects."""

    def test_drop_column_actually_drops(self):
        df = pd.DataFrame({"col": [1.0, 2.0], "other": [3.0, 4.0]})
        result_df = _run_df(df, "Drop Column", "col")
        assert "col" not in result_df.columns

    def test_min_max_normalize_produces_unit_range(self):
        df = pd.DataFrame({"col": [0.0, 5.0, 10.0]})
        result_df = _run_df(df, "Min-Max Normalization", "col")
        assert result_df["col"].min() == pytest.approx(0.0)
        assert result_df["col"].max() == pytest.approx(1.0)

    def test_min_max_normalize_small_scale_column(self):
        # Values below np.isclose's default atol (1e-8) must not be treated as constant.
        df = pd.DataFrame({"col": [1e-9, 2e-9, 3e-9]})
        result_df = _run_df(df, "Min-Max Normalization", "col")
        assert result_df["col"].tolist() == pytest.approx([0.0, 0.5, 1.0])

    def test_zscore_small_scale_column(self):
        df = pd.DataFrame({"col": [1e-9, 2e-9, 3e-9]})
        result_df = _run_df(df, "Z-score Standardization", "col")
        assert result_df["col"].tolist() == pytest.approx([-1.0, 0.0, 1.0])

    def test_zscore_constant_column_still_zero(self):
        df = pd.DataFrame({"col": [0.1, 0.1, 0.1]})
        result_df = _run_df(df, "Z-score Standardization", "col")
        assert result_df["col"].tolist() == [0.0, 0.0, 0.0]

    @pytest.mark.parametrize("strategy", ["auto", "mean", "median"])
    @pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
    def test_fill_missing_rejects_infinite_statistics(self, strategy, bad_val):
        df = pd.DataFrame({"col": [10.0, np.nan, bad_val]})
        result, status = _run(df, "Fill Missing Values", "col", params={"strategy": strategy})
        assert status == 422
        assert "non-finite" in result["message"]

    @pytest.mark.parametrize("strategy", ["auto", "mean", "median"])
    def test_fill_missing_allows_nan_with_finite_values(self, strategy):
        df = pd.DataFrame({"col": [10.0, np.nan, 20.0]})
        result = _run_df(df, "Fill Missing Values", "col", params={"strategy": strategy})
        assert result["col"].tolist() == [10.0, 15.0, 20.0]

    def test_fill_missing_unknown_strategy_rejected(self):
        df = pd.DataFrame({"col": [1.0, None, 3.0]})
        result, status_code = _run(df, "Fill Missing Values", "col", params={"strategy": "interpolate"})
        assert status_code == 422
        assert "Unknown fill strategy" in result["message"]

    @pytest.mark.parametrize("strategy", [["mean"], {"strategy": "mean"}, [], {}, 0, False])
    def test_fill_missing_non_string_strategy_rejected(self, strategy):
        df = pd.DataFrame({"col": [1.0, None, 3.0]})
        result, status_code = _run(df, "Fill Missing Values", "col", params={"strategy": strategy})
        assert status_code == 422
        assert "Unknown fill strategy" in result["message"]

    @pytest.mark.parametrize("strategy", [None, ""])
    def test_fill_missing_empty_strategy_still_defaults_to_auto(self, strategy):
        df = pd.DataFrame({"col": [1.0, None, 3.0]})
        result_df = _run_df(df, "Fill Missing Values", "col", params={"strategy": strategy})
        assert result_df["col"].tolist() == [1.0, 2.0, 3.0]

    def test_fill_missing_auto_uses_mode_for_bool_column(self):
        df = pd.DataFrame({"flag": pd.Series([True, None, True, False], dtype="boolean")})
        result_df = _run_df(df, "Fill Missing Values", "flag", params={"strategy": "auto"})
        assert result_df["flag"].tolist() == [True, True, True, False]

    def test_fill_missing_mean_rejects_bool_column(self):
        df = pd.DataFrame({"flag": pd.Series([True, None, False], dtype="boolean")})
        result, status_code = _run(df, "Fill Missing Values", "flag", params={"strategy": "mean"})
        assert status_code == 422
        assert "not numeric" in result["message"]


class TestClipOutliers:
    def test_iqr_clipping(self):
        # Q1 = 10, Q3 = 20, IQR = 10, lower = 10 - 1.5*10 = -5, upper = 20 + 1.5*10 = 35
        df = pd.DataFrame({"val": [-100.0, 10.0, 15.0, 20.0, 100.0]})
        result_df = _run_df(df, "Clip Outliers", "val", params={"method": "iqr", "factor": 1.5})
        assert result_df["val"].min() == pytest.approx(-5.0)
        assert result_df["val"].max() == pytest.approx(35.0)

    def test_default_method_is_iqr(self):
        df = pd.DataFrame({"val": [-100.0, 10.0, 15.0, 20.0, 100.0]})
        result_df = _run_df(df, "Clip Outliers", "val", params=None)
        assert result_df["val"].min() == pytest.approx(-5.0)
        assert result_df["val"].max() == pytest.approx(35.0)

    def test_zscore_clipping(self):
        # Standardize and clip at 3 std
        df = pd.DataFrame({"val": [10.0] * 20 + [1000.0]})
        result_df = _run_df(df, "Clip Outliers", "val", params={"method": "zscore", "threshold": 2.0})
        assert result_df["val"].max() < 1000.0

    def test_percentile_clipping(self):
        df = pd.DataFrame({"val": list(range(101))})
        result_df = _run_df(
            df,
            "Clip Outliers",
            "val",
            params={"method": "percentile", "lower_percentile": 5.0, "upper_percentile": 95.0},
        )
        assert result_df["val"].min() == pytest.approx(5.0)
        assert result_df["val"].max() == pytest.approx(95.0)

    def test_non_numeric_rejected(self):
        df = pd.DataFrame({"label": ["a", "b", "c"]})
        result, status_code = _run(df, "Clip Outliers", "label")
        assert status_code == 422
        assert "not numeric" in result["message"]

    def test_invalid_method_rejected(self):
        df = pd.DataFrame({"val": [1.0, 2.0, 3.0]})
        result, status_code = _run(df, "Clip Outliers", "val", params={"method": "unknown"})
        assert status_code == 422
        assert "Unknown method" in result["message"]


class TestDropMissingRows:
    def test_drops_null_rows(self):
        df = pd.DataFrame({"a": [1.0, None, 3.0, None, 5.0], "b": [10, 20, 30, 40, 50]})
        result_df = _run_df(df, "Drop Missing Rows", "a")
        assert len(result_df) == 3
        assert list(result_df["a"]) == [1.0, 3.0, 5.0]
        assert list(result_df["b"]) == [10, 30, 50]

    def test_rejects_dropping_all_rows(self):
        df = pd.DataFrame({"a": [None, None, None]})
        result, status_code = _run(df, "Drop Missing Rows", "a")
        assert status_code == 422
        assert "removed all rows" in result["message"]


class TestSquareRootTransform:
    def test_applies_sqrt(self):
        df = pd.DataFrame({"val": [0.0, 4.0, 9.0, 16.0]})
        result_df = _run_df(df, "Square Root Transform", "val")
        assert list(result_df["val"]) == pytest.approx([0.0, 2.0, 3.0, 4.0])

    def test_rejects_negative_values(self):
        df = pd.DataFrame({"val": [4.0, -1.0, 9.0]})
        result, status_code = _run(df, "Square Root Transform", "val")
        assert status_code == 422
        assert "negative value(s)" in result["message"]

    def test_rejects_non_numeric(self):
        df = pd.DataFrame({"val": ["cat", "dog"]})
        result, status_code = _run(df, "Square Root Transform", "val")
        assert status_code == 422
        assert "not numeric" in result["message"]

    @pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
    def test_rejects_infinite_values(self, bad_val):
        df = pd.DataFrame({"val": [4.0, bad_val, 9.0]})
        result, status_code = _run(df, "Square Root Transform", "val")
        assert status_code == 422
        assert "infinite" in result["message"]


class TestNumericAndClipGuards:
    @pytest.mark.parametrize(
        ("transformation", "params"),
        [
            ("Min-Max Normalization", None),
            ("Z-score Standardization", None),
            ("Log Transform", None),
            ("Square Root Transform", None),
            ("Clip Outliers", {"method": "iqr"}),
            ("Fill Missing Values", {"strategy": "mean"}),
            ("Fill Missing Values", {"strategy": "median"}),
        ],
    )
    def test_boolean_column_rejected_as_non_numeric(self, transformation, params):
        df = pd.DataFrame({"flag": [True, False, True]})
        result, status_code = _run(df, transformation, "flag", params=params)
        assert status_code == 422
        assert "not numeric" in result["message"]

    @pytest.mark.parametrize(
        "params",
        [
            {"method": "iqr", "factor": -1.0},
            {"method": "iqr", "factor": "bad"},
            {"method": "iqr", "factor": True},
            {"method": "zscore", "threshold": 0.0},
            {"method": "zscore", "threshold": -2.0},
            {"method": "zscore", "threshold": True},
            {"method": "percentile", "lower_percentile": -1.0, "upper_percentile": 95.0},
            {"method": "percentile", "lower_percentile": 5.0, "upper_percentile": 101.0},
            {"method": "percentile", "lower_percentile": 90.0, "upper_percentile": 10.0},
            {"method": "percentile", "lower_percentile": 50.0, "upper_percentile": 50.0},
            {"method": "percentile", "lower_percentile": False, "upper_percentile": 95.0},
            {"method": "percentile", "lower_percentile": 5.0, "upper_percentile": True},
        ],
    )
    def test_clip_outliers_invalid_params_rejected(self, params):
        df = pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result, status_code = _run(df, "Clip Outliers", "val", params=params)
        assert status_code == 422
        assert result["success"] is False


class TestFillMissingAllMissingColumn:
    """Mean/median imputation on an all-missing column must not fake success.

    The mean/median of an all-NaN column is NaN, so fillna leaves every
    value missing while preprocess_data reports success and rewrites the
    CSV unchanged. Mode imputation already rejects this case.
    """

    @pytest.mark.parametrize("strategy", ["auto", "mean", "median"])
    def test_all_missing_column_rejected(self, strategy):
        df = pd.DataFrame({"val": [np.nan, np.nan, np.nan]})
        result, status_code = _run(df, "Fill Missing Values", "val", params={"strategy": strategy})
        assert status_code == 422
        assert "only missing values" in result["message"]

    def test_constant_strategy_still_fills_all_missing_column(self):
        df = pd.DataFrame({"val": [np.nan, np.nan]})
        out = _run_df(df, "Fill Missing Values", "val", params={"strategy": "constant", "fill_value": 7})
        assert out["val"].tolist() == [7, 7]

    def test_partially_missing_column_still_fills_with_mean(self):
        df = pd.DataFrame({"val": [1.0, np.nan, 3.0]})
        out = _run_df(df, "Fill Missing Values", "val", params={"strategy": "mean"})
        assert out["val"].tolist() == [1.0, 2.0, 3.0]


class TestTextTokenization:
    def test_registered_in_registry(self):
        assert "Text Tokenization" in _TRANSFORMATION_REGISTRY

    def test_padding_truncation_and_source_column_dropped(self):
        df = pd.DataFrame(
            {
                "review": ["great movie", "one two three four five six"],
                "label": [1, 0],
            }
        )
        result_df = _run_df(df, "Text Tokenization", "review", params={"max_vocab_size": 50, "max_length": 4})
        assert "review" not in result_df.columns
        assert list(result_df.columns) == ["label", "review_tok_0", "review_tok_1", "review_tok_2", "review_tok_3"]
        # First row has 2 words, so last 2 positions must be 0 (<PAD>)
        assert result_df.loc[0, "review_tok_0"] >= 2
        assert result_df.loc[0, "review_tok_1"] >= 2
        assert result_df.loc[0, "review_tok_2"] == 0
        assert result_df.loc[0, "review_tok_3"] == 0
        # Second row has 6 words, truncated to 4 non-zero IDs
        assert all(result_df.loc[1, f"review_tok_{i}"] >= 2 for i in range(4))

    def test_oov_and_vocab_cap(self):
        # max_vocab_size=10 reserves 0 (<PAD>) and 1 (<OOV>), leaving 8 in-vocab tokens (IDs 2..9)
        common = " ".join(["keep"] * 5)
        rare_words = [f"rare{i}" for i in range(12)]
        df = pd.DataFrame({"text": [common] + rare_words})
        result_df = _run_df(df, "Text Tokenization", "text", params={"max_vocab_size": 10, "max_length": 5})
        # "keep" is the most frequent token so it gets ID 2
        assert list(result_df.loc[0, [f"text_tok_{i}" for i in range(5)]]) == [2, 2, 2, 2, 2]
        # Only 8 distinct rare words fit in vocab (IDs 2..9); at least 5 rare words map to OOV (1)
        first_col_ids = result_df["text_tok_0"].tolist()[1:]
        assert first_col_ids.count(1) >= 5
        assert max(first_col_ids) <= 9

    def test_nan_text_handled_as_padded_sequence(self):
        df = pd.DataFrame({"text": ["hello world", None, np.nan]})
        result_df = _run_df(df, "Text Tokenization", "text", params={"max_length": 3})
        assert list(result_df.loc[1, ["text_tok_0", "text_tok_1", "text_tok_2"]]) == [0, 0, 0]
        assert list(result_df.loc[2, ["text_tok_0", "text_tok_1", "text_tok_2"]]) == [0, 0, 0]

    @pytest.mark.parametrize(
        "params",
        [
            {"max_vocab_size": 2},
            {"max_vocab_size": 9},
            {"max_length": 0},
            {"max_length": -5},
            {"max_length": 513},
            {"max_length": 9999},
        ],
    )
    def test_out_of_range_params_return_422(self, params):
        df = pd.DataFrame({"text": ["hello world"]})
        result, status_code = _run(df, "Text Tokenization", "text", params=params)
        assert status_code == 422
        assert result["success"] is False

    def test_output_cell_limit_returns_422(self):
        df = pd.DataFrame({"text": ["hello world"] * 5000})
        result, status_code = _run(df, "Text Tokenization", "text", params={"max_length": 500})
        assert status_code == 422
        assert result["success"] is False
        assert "exceeds" in result["message"]

    @pytest.mark.parametrize(
        "params",
        [
            {"max_vocab_size": None},
            {"max_length": None},
            {"max_vocab_size": [100]},
            {"max_length": {"value": 10}},
            {"max_vocab_size": "abc"},
            {"max_length": "xyz"},
            {"max_vocab_size": True},
            {"max_length": False},
            {"max_length": 12.5},
        ],
    )
    def test_invalid_params_return_422(self, params):
        df = pd.DataFrame({"text": ["hello world"]})
        result, status_code = _run(df, "Text Tokenization", "text", params=params)
        assert status_code == 422
        assert result["success"] is False

    def test_column_name_collision_returns_422(self):
        df = pd.DataFrame({"text": ["hello world"], "text_tok_0": [99]})
        result, status_code = _run(df, "Text Tokenization", "text", params={"max_length": 2})
        assert status_code == 422
        assert result["success"] is False
        assert "already exist" in result["message"]

    def test_active_target_guard_returns_422(self):
        df = pd.DataFrame({"review": ["good", "bad"], "score": [1, 0]})
        db = _make_db()
        target_record = MagicMock()
        target_record.target = "review"
        # First db.exec(...).first() returns DataFile, second returns DataProcess target_record
        db.exec.return_value.first.side_effect = [db.exec.return_value.first.return_value, target_record]
        items = [TransformationItem(transformation="Text Tokenization", feature="review")]
        with (
            patch("app.services.data_process.select"),
            patch("app.services.data_process.pd.read_csv", return_value=df.copy()),
            patch("app.services.data_process.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            result, status_code = preprocess_data(db, uuid.uuid4(), items)
        assert status_code == 422
        assert result["success"] is False
        assert "active target column" in result["message"]
