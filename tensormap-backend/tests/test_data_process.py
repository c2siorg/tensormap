import uuid
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.schemas.data_process import TransformationItem
from app.services.data_process import _text_to_sequences, preprocess_data


def _make_db(file_name: str = "test_file", file_type: str = "csv") -> MagicMock:
    file = MagicMock()
    file.file_name = file_name
    file.file_type = file_type
    db = MagicMock()
    db.exec.return_value.first.return_value = file
    return db


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [25, 30, 35],
            "income": [50000, 60000, 70000],
            "category": ["A", "B", "A"],
        }
    )


class TestUnknownTransformation:
    def test_returns_422(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [TransformationItem(transformation="INVALID_OP", feature="age")]
            _, status_code = preprocess_data(db, uuid.uuid4(), items)

        assert status_code == 422

    def test_error_message_contains_bad_name(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [TransformationItem(transformation="INVALID_OP", feature="age")]
            result, _ = preprocess_data(db, uuid.uuid4(), items)

        assert "INVALID_OP" in result["message"]

    def test_error_message_lists_valid_options(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [TransformationItem(transformation="INVALID_OP", feature="age")]
            result, _ = preprocess_data(db, uuid.uuid4(), items)

        assert "Drop Column" in result["message"]
        assert "One Hot Encoding" in result["message"]
        assert "Categorical to Numerical" in result["message"]


class TestColumnNotFound:
    def test_returns_422(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [TransformationItem(transformation="Drop Column", feature="nonexistent_col")]
            _, status_code = preprocess_data(db, uuid.uuid4(), items)

        assert status_code == 422

    def test_error_message_contains_missing_column(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [TransformationItem(transformation="Drop Column", feature="nonexistent_col")]
            result, _ = preprocess_data(db, uuid.uuid4(), items)

        assert "nonexistent_col" in result["message"]

    def test_error_message_lists_available_columns(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [TransformationItem(transformation="Drop Column", feature="nonexistent_col")]
            result, _ = preprocess_data(db, uuid.uuid4(), items)

        assert "age" in result["message"]
        assert "income" in result["message"]
        assert "category" in result["message"]

    def test_second_item_with_bad_column_also_caught(self):
        db = _make_db()
        with patch("app.services.data_process.pd.read_csv", return_value=_sample_df()):
            items = [
                TransformationItem(transformation="Drop Column", feature="age"),
                TransformationItem(transformation="Drop Column", feature="ghost_col"),
            ]
            result, status_code = preprocess_data(db, uuid.uuid4(), items)

        assert status_code == 422
        assert "ghost_col" in result["message"]

    def test_file_not_found_in_db_returns_400(self):
        db = MagicMock()
        db.exec.return_value.first.return_value = None
        items = [TransformationItem(transformation="Drop Column", feature="age")]
        _, status_code = preprocess_data(db, uuid.uuid4(), items)

        assert status_code == 400


class TestTextToSequences:
    def test_builds_bounded_vocabulary_and_post_padded_token_columns(self):
        frame = pd.DataFrame(
            {
                "review": ["Great movie!", "great acting, great", "unseen words"],
                "sentiment": [1, 0, 1],
            }
        )

        result = _text_to_sequences(
            frame,
            "review",
            {"max_vocab_size": 4, "sequence_length": 3, "padding": "post", "truncation": "post"},
        )

        assert result.columns.tolist() == ["sentiment", "review_token_1", "review_token_2", "review_token_3"]
        assert result[["review_token_1", "review_token_2", "review_token_3"]].values.tolist() == [
            [2, 1, 0],
            [2, 3, 2],
            [1, 1, 0],
        ]
        assert pd.api.types.is_integer_dtype(result["review_token_1"])

    def test_supports_pre_padding_and_pre_truncation(self):
        frame = pd.DataFrame({"text": ["one two three four", "two"]})

        result = _text_to_sequences(
            frame,
            "text",
            {"max_vocab_size": 10, "sequence_length": 3, "padding": "pre", "truncation": "pre"},
        )

        assert result.values.tolist() == [[2, 5, 3], [0, 0, 2]]

    def test_rejects_non_text_columns_and_invalid_options(self):
        with pytest.raises(ValueError, match="must contain text values"):
            _text_to_sequences(pd.DataFrame({"text": [1, 2]}), "text", None)

        with pytest.raises(ValueError, match="sequence_length"):
            _text_to_sequences(pd.DataFrame({"text": ["hello"]}), "text", {"sequence_length": 0})

    def test_rejects_generated_column_collisions(self):
        frame = pd.DataFrame({"text": ["hello"], "text_token_1": [7]})

        with pytest.raises(ValueError, match="column names already exist"):
            _text_to_sequences(frame, "text", {"sequence_length": 1})
