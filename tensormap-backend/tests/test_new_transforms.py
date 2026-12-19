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

    _TEXT_TRANSFORMS = frozenset({"Standardize Text Case", "Standardize Dates"})

    @pytest.mark.parametrize("transformation", list(_TRANSFORMATION_REGISTRY.keys()))
    def test_valid_transformation_accepted(self, transformation):
        values = (
            ["2026-01-01", "2026-01-02", "2026-01-03"] if transformation in self._TEXT_TRANSFORMS else [1.0, 2.0, 3.0]
        )
        df = pd.DataFrame({"col": values})
        _, status_code = _run(df, transformation, "col")
        assert status_code == 200, f"{transformation} failed with status {status_code}"

    def test_invalid_transformation_rejected(self):
        df = pd.DataFrame({"col": [1.0, 2.0, 3.0]})
        result, status_code = _run(df, "Not A Real Transform", "col")
        assert status_code == 422
        assert result["success"] is False
        assert "Not A Real Transform" in result["message"]
        assert "One Hot Encoding" in result["message"]
        assert "Standardize Text Case" in result["message"]
        assert "Standardize Dates" in result["message"]
        assert "Drop Duplicates" in result["message"]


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

    def test_fill_missing_unknown_strategy_rejected(self):
        df = pd.DataFrame({"col": [1.0, None, 3.0]})
        result, status_code = _run(df, "Fill Missing Values", "col", params={"strategy": "interpolate"})
        assert status_code == 422
        assert "Unknown fill strategy" in result["message"]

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
            {"method": "zscore", "threshold": 0.0},
            {"method": "zscore", "threshold": -2.0},
            {"method": "percentile", "lower_percentile": -1.0, "upper_percentile": 95.0},
            {"method": "percentile", "lower_percentile": 5.0, "upper_percentile": 101.0},
            {"method": "percentile", "lower_percentile": 90.0, "upper_percentile": 10.0},
            {"method": "percentile", "lower_percentile": 50.0, "upper_percentile": 50.0},
        ],
    )
    def test_clip_outliers_invalid_params_rejected(self, params):
        df = pd.DataFrame({"val": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result, status_code = _run(df, "Clip Outliers", "val", params=params)
        assert status_code == 422
        assert result["success"] is False


class TestStandardizeTextCase:
    def test_defaults_to_lowercase_and_leaves_other_columns_intact(self):
        df = pd.DataFrame({"name": ["ALICE", "BoB", "charlie"], "city": ["NYC", "LA", "SF"]})
        result_df = _run_df(df, "Standardize Text Case", "name")
        assert result_df["name"].tolist() == ["alice", "bob", "charlie"]
        assert result_df["city"].tolist() == ["NYC", "LA", "SF"]

    def test_uppercase_mode(self):
        df = pd.DataFrame({"name": ["alice", "BoB", "CHARLIE"]})
        result_df = _run_df(df, "Standardize Text Case", "name", params={"case": "upper"})
        assert result_df["name"].tolist() == ["ALICE", "BOB", "CHARLIE"]

    def test_title_case_handles_contractions_hyphens_ordinals_unicode_and_whitespace(self):
        df = pd.DataFrame(
            {
                "text": [
                    "don't stop",
                    "ALICE’S CAFE",
                    "rock'n'roll",
                    "jean-luc picard",
                    "1st place",
                    "café au LAIT",
                    "  hello   world  ",
                ]
            }
        )
        result_df = _run_df(df, "Standardize Text Case", "text", params={"case": "title"})
        assert result_df["text"].tolist() == [
            "Don't Stop",
            "Alice’s Cafe",
            "Rock'n'roll",
            "Jean-Luc Picard",
            "1st Place",
            "Café Au Lait",
            "  Hello   World  ",
        ]

    def test_sentence_case_handles_multiple_sentences_unicode_and_leading_spaces(self):
        df = pd.DataFrame(
            {
                "notes": [
                    "HELLO WORLD",
                    "first sentence. SECOND SENTENCE! third?",
                    "  leading space HERE",
                    "ÉCOLE POLYTECHNIQUE",
                    "user@EXAMPLE.com",
                ]
            }
        )
        result_df = _run_df(df, "Standardize Text Case", "notes", params={"case": "sentence"})
        assert result_df["notes"].tolist() == [
            "Hello world",
            "First sentence. Second sentence! Third?",
            "  Leading space here",
            "École polytechnique",
            "User@example.com",
        ]

    def test_preserves_missing_values_without_stringifying_nan(self):
        df = pd.DataFrame({"name": ["ALICE", None, np.nan, "BoB"]})
        result_df = _run_df(df, "Standardize Text Case", "name", params={"case": "lower"})
        assert result_df["name"].iloc[0] == "alice"
        assert pd.isna(result_df["name"].iloc[1])
        assert pd.isna(result_df["name"].iloc[2])
        assert result_df["name"].iloc[3] == "bob"

    def test_categorical_string_column_collapses_duplicate_casing(self):
        df = pd.DataFrame({"status": pd.Categorical(["YES", "yes", "No", None])})
        result_df = _run_df(df, "Standardize Text Case", "status", params={"case": "lower"})
        assert result_df["status"].iloc[0] == "yes"
        assert result_df["status"].iloc[1] == "yes"
        assert result_df["status"].iloc[2] == "no"
        assert pd.isna(result_df["status"].iloc[3])

    def test_all_null_column_succeeds_without_error(self):
        df = pd.DataFrame({"name": [np.nan, np.nan]})
        _, status_code = _run(df, "Standardize Text Case", "name", params={"case": "upper"})
        assert status_code == 200
        result_df = _run_df(df, "Standardize Text Case", "name", params={"case": "upper"})
        assert result_df["name"].isna().all()

    def test_chained_with_one_hot_encoding_merges_case_variants(self):
        df = pd.DataFrame({"answer": ["Yes", "yes", "YES", "No", "no"]})
        db = _make_db()
        items = [
            TransformationItem(transformation="Standardize Text Case", feature="answer", params={"case": "lower"}),
            TransformationItem(transformation="One Hot Encoding", feature="answer"),
        ]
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
            _, status_code = preprocess_data(db, uuid.uuid4(), items)

        assert status_code == 200
        assert sorted(saved["df"].columns.tolist()) == ["answer_no", "answer_yes"]
        assert saved["df"]["answer_yes"].tolist() == [1, 1, 1, 0, 0]

    @pytest.mark.parametrize(
        "series",
        [
            pd.Series([1, 2, 3]),
            pd.Series([1.5, 2.5, 3.5]),
            pd.Series([True, False, True]),
            pd.Series([True, pd.NA, False], dtype="boolean"),
            pd.Series([True, None, False], dtype=object),
            pd.Series(["Alice", 42], dtype=object),
            pd.to_datetime(pd.Series(["2026-01-01", "2026-01-02"])),
            pd.to_timedelta(pd.Series(["1 days", "2 days"])),
        ],
    )
    def test_rejects_non_text_columns(self, series):
        df = pd.DataFrame({"col": series})
        result, status_code = _run(df, "Standardize Text Case", "col", params={"case": "lower"})
        assert status_code == 422
        assert result["success"] is False
        assert "not a text column" in result["message"]

    @pytest.mark.parametrize("bad_case", ["camel", "snake_case", "", 123, True])
    def test_rejects_unknown_case_mode(self, bad_case):
        df = pd.DataFrame({"name": ["Alice", "Bob"]})
        result, status_code = _run(df, "Standardize Text Case", "name", params={"case": bad_case})
        assert status_code == 422
        assert result["success"] is False
        assert "Unknown case" in result["message"]


class TestStandardizeDates:
    def test_defaults_to_iso_format(self):
        df = pd.DataFrame({"d": ["2026/05/20", "26-03-2026"]})
        result_df = _run_df(df, "Standardize Dates", "d")
        assert result_df["d"].tolist() == ["2026-05-20", "2026-03-26"]

    @pytest.mark.parametrize(
        ("output_format", "expected"),
        [
            ("ISO", ["2026-05-20", "2026-03-26"]),
            ("DD-MM-YYYY", ["20-05-2026", "26-03-2026"]),
            ("MM-DD-YYYY", ["05-20-2026", "03-26-2026"]),
            ("dmy", ["20-05-2026", "26-03-2026"]),
            ("mdy", ["05-20-2026", "03-26-2026"]),
        ],
    )
    def test_output_formats(self, output_format, expected):
        df = pd.DataFrame({"d": ["2026-05-20", "2026-03-26"]})
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": output_format})
        assert result_df["d"].tolist() == expected

    def test_mixed_formats_infer_day_first_without_flipping_year_first_rows(self):
        """26-03-2026 disambiguates day-first (03/04 -> 3 Apr), while 2026-03-04 stays 4 Mar."""
        df = pd.DataFrame({"d": ["2026-03-04", "03/04/2026", "26-03-2026"]})
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert result_df["d"].tolist() == ["2026-03-04", "2026-04-03", "2026-03-26"]

    def test_mixed_formats_infer_month_first(self):
        """03/20/2026 disambiguates month-first, so 03/04/2026 resolves to 4 Mar."""
        df = pd.DataFrame({"d": ["2026-05-20", "03/04/2026", "03/20/2026"]})
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert result_df["d"].tolist() == ["2026-05-20", "2026-03-04", "2026-03-20"]

    def test_rejects_conflicting_day_first_and_month_first_conventions(self):
        df = pd.DataFrame({"d": ["26-03-2026", "03/20/2026"]})
        result, status_code = _run(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert status_code == 422
        assert result["success"] is False
        assert "day-first" in result["message"]
        assert "month-first" in result["message"]

    def test_preserves_unparseable_tokens_and_missing_values(self):
        df = pd.DataFrame({"d": ["2026-05-20", "UNKNOWN", np.nan, None, "Yesterday", "26-03-2026"]})
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert result_df["d"].iloc[0] == "2026-05-20"
        assert result_df["d"].iloc[1] == "UNKNOWN"
        assert pd.isna(result_df["d"].iloc[2])
        assert pd.isna(result_df["d"].iloc[3])
        assert result_df["d"].iloc[4] == "Yesterday"
        assert result_df["d"].iloc[5] == "2026-03-26"

    def test_all_null_column_succeeds_without_error(self):
        df = pd.DataFrame({"d": [np.nan, np.nan]})
        _, status_code = _run(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert status_code == 200
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert result_df["d"].isna().all()

    def test_already_datetime_column_with_nat(self):
        df = pd.DataFrame({"d": pd.to_datetime(["2026-01-05", None, "2026-01-07"])})
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": "DD-MM-YYYY"})
        assert result_df["d"].iloc[0] == "05-01-2026"
        assert pd.isna(result_df["d"].iloc[1])
        assert result_df["d"].iloc[2] == "07-01-2026"

    def test_mixed_utc_offsets_preserve_local_calendar_date(self):
        df = pd.DataFrame({"d": ["2026-01-01T02:00:00+05:30", "2026-01-01T10:00:00Z"]})
        result_df = _run_df(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert result_df["d"].tolist() == ["2026-01-01", "2026-01-01"]

    @pytest.mark.parametrize(
        "series",
        [
            pd.Series([20260101, 20260102]),
            pd.Series([1.5, 2.5]),
            pd.Series([True, False]),
            pd.Series([True, pd.NA], dtype="boolean"),
            pd.to_timedelta(pd.Series(["1 days", "2 days"])),
            pd.Series(["2026-05-20", 20260326], dtype=object),
        ],
    )
    def test_rejects_non_string_columns(self, series):
        df = pd.DataFrame({"d": series})
        result, status_code = _run(df, "Standardize Dates", "d", params={"output_format": "ISO"})
        assert status_code == 422
        assert result["success"] is False
        assert "Standardize Dates" in result["message"]

    @pytest.mark.parametrize("bad_fmt", ["unix", "YYYY/MM/DD", "", 123, True])
    def test_rejects_unknown_output_format(self, bad_fmt):
        df = pd.DataFrame({"d": ["2026-05-20", "2026-03-26"]})
        result, status_code = _run(df, "Standardize Dates", "d", params={"output_format": bad_fmt})
        assert status_code == 422
        assert result["success"] is False
        assert "Unknown output_format" in result["message"]


class TestDropDuplicates:
    def test_default_deduplicates_on_selected_column_keeping_first(self):
        df = pd.DataFrame({"email": ["a@x.com", "a@x.com", "b@x.com"], "score": [10, 20, 30]})
        result_df = _run_df(df, "Drop Duplicates", "email")
        assert list(result_df.index) == [0, 1]
        assert result_df["email"].tolist() == ["a@x.com", "b@x.com"]
        assert result_df["score"].tolist() == [10, 30]

    def test_scope_all_deduplicates_only_identical_full_rows(self):
        df = pd.DataFrame(
            {
                "email": ["a@x.com", "a@x.com", "a@x.com", "b@x.com"],
                "score": [10, 20, 10, 30],
            }
        )
        result_df = _run_df(df, "Drop Duplicates", "email", params={"scope": "all"})
        assert len(result_df) == 3
        assert result_df["email"].tolist() == ["a@x.com", "a@x.com", "b@x.com"]
        assert result_df["score"].tolist() == [10, 20, 30]

    def test_keep_last_retains_final_duplicate(self):
        df = pd.DataFrame({"email": ["a@x.com", "a@x.com", "b@x.com"], "score": [10, 20, 30]})
        result_df = _run_df(df, "Drop Duplicates", "email", params={"scope": "column", "keep": "last"})
        assert result_df["email"].tolist() == ["a@x.com", "b@x.com"]
        assert result_df["score"].tolist() == [20, 30]

    def test_keep_false_drops_all_duplicate_occurrences_leaving_unique_rows(self):
        df = pd.DataFrame({"email": ["a@x.com", "a@x.com", "b@x.com"], "score": [10, 20, 30]})
        result_df = _run_df(df, "Drop Duplicates", "email", params={"keep": False})
        assert result_df["email"].tolist() == ["b@x.com"]
        assert result_df["score"].tolist() == [30]

    def test_rejects_keep_false_when_all_rows_are_removed(self):
        df = pd.DataFrame({"email": ["a@x.com", "a@x.com"], "score": [10, 10]})
        result, status_code = _run(df, "Drop Duplicates", "email", params={"keep": False})
        assert status_code == 422
        assert result["success"] is False
        assert "removed all rows" in result["message"]

    def test_updates_datafile_row_count(self, tmp_path):
        csv_path = tmp_path / "dup.csv"
        pd.DataFrame({"id": [1, 1, 2, 2, 3], "val": [10, 10, 20, 25, 30]}).to_csv(csv_path, index=False)

        file_record = MagicMock()
        file_record.id = uuid.uuid4()
        file_record.file_name = "dup"
        file_record.disk_name = "dup.csv"
        file_record.file_type = "csv"
        file_record.row_count = 5

        db = MagicMock()
        db.exec.return_value.first.side_effect = [file_record, None]

        items = [TransformationItem(transformation="Drop Duplicates", feature="id")]
        with patch("app.services.data_process.get_settings") as mock_settings:
            mock_settings.return_value.upload_folder = str(tmp_path)
            result, status_code = preprocess_data(db, file_record.id, items)

        assert status_code == 200
        assert result["success"] is True
        assert file_record.row_count == 3
        written_df = pd.read_csv(csv_path)
        assert len(written_df) == 3
        assert written_df["id"].tolist() == [1, 2, 3]

    @pytest.mark.parametrize(
        "params",
        [
            {"scope": "row"},
            {"scope": 123},
            {"keep": "middle"},
            {"keep": True},
            {"keep": 0},
            {"keep": 1},
        ],
    )
    def test_rejects_invalid_scope_or_keep_params(self, params):
        df = pd.DataFrame({"id": [1, 1, 2], "val": [10, 20, 30]})
        result, status_code = _run(df, "Drop Duplicates", "id", params=params)
        assert status_code == 422
        assert result["success"] is False
