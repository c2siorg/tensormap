"""Tests for learning rate range test profiler and optimal lr finder."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tensorflow as tf

from app.callbacks.lr_finder import LRFinderCallback, _extract_lr
from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.services.lr_finder import find_optimal_learning_rate


class TestLRFinderCallback:
    def test_multiplier_calculation(self):
        cb = LRFinderCallback(start_lr=1e-5, end_lr=1e-1, num_batches=100)
        expected_mult = (1e-1 / 1e-5) ** (1.0 / 99)
        assert abs(cb.lr_multiplier - expected_mult) < 1e-9
        assert cb.start_lr * (cb.lr_multiplier**99) == pytest.approx(cb.end_lr)

    def test_callback_recovers_per_batch_loss_from_running_mean(self):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")

        cb = LRFinderCallback(start_lr=1e-4, end_lr=1e-1, num_batches=10, beta=0.0)
        cb.set_model(model)
        cb.on_train_begin()

        # Epoch 0: true batch losses [2.0, 1.0, 3.0] -> Keras running means [2.0, 1.5, 2.0]
        cb.on_epoch_begin(0)
        cb.on_train_batch_end(0, logs={"loss": 2.0})
        cb.on_train_batch_end(1, logs={"loss": 1.5})
        cb.on_train_batch_end(2, logs={"loss": 2.0})

        # Epoch 1: true batch loss [0.5] -> Keras resets running mean to 0.5
        cb.on_epoch_begin(1)
        cb.on_train_batch_end(0, logs={"loss": 0.5})

        recorded_losses = [pt["loss"] for pt in cb.history]
        assert recorded_losses == pytest.approx([2.0, 1.0, 3.0, 0.5])

    def test_callback_records_history_and_restores_weights_and_lr(self):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")
        initial_weights = [w.copy() for w in model.get_weights()]

        cb = LRFinderCallback(start_lr=1e-4, end_lr=1e-1, num_batches=10)
        cb.set_model(model)

        cb.on_train_begin()
        assert _extract_lr(model.optimizer) == pytest.approx(1e-4)

        # Mutate weights during simulated batches
        model.set_weights([w + 1.0 for w in initial_weights])
        for i in range(5):
            cb.on_train_batch_end(i, logs={"loss": 1.0 - (i * 0.1)})

        assert len(cb.history) == 5
        assert cb.diverged is False

        # End training: initial lr and weights restored
        cb.on_train_end()
        assert _extract_lr(model.optimizer) == pytest.approx(0.01)
        for init_w, restored_w in zip(initial_weights, model.get_weights(), strict=True):
            assert np.allclose(init_w, restored_w)

    def test_callback_stops_early_on_divergence(self):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")

        cb = LRFinderCallback(start_lr=1e-3, end_lr=1.0, num_batches=50, stop_factor=3.0)
        cb.set_model(model)
        cb.on_train_begin()

        cb.on_train_batch_end(0, logs={"loss": 0.5})
        cb.on_train_batch_end(1, logs={"loss": 20.0})

        assert cb.diverged is True
        assert getattr(model, "stop_training", False) is True

    @pytest.mark.parametrize("bad_loss", [float("nan"), float("inf"), float("-inf"), None])
    def test_callback_stops_early_on_non_finite_loss(self, bad_loss):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")

        cb = LRFinderCallback(start_lr=1e-3, end_lr=1.0, num_batches=50)
        cb.set_model(model)
        cb.on_train_begin()

        cb.on_train_batch_end(0, logs={"loss": 1.0})
        cb.on_train_batch_end(1, logs={"loss": bad_loss})

        assert cb.diverged is True
        assert getattr(model, "stop_training", False) is True

    def test_callback_computes_suggested_lr(self):
        cb = LRFinderCallback()
        synthetic_lrs = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        synthetic_losses = [2.0, 1.8, 1.2, 0.4, 0.2, 3.5]
        cb.history = [
            {"learning_rate": lr, "loss": loss} for lr, loss in zip(synthetic_lrs, synthetic_losses, strict=True)
        ]
        cb.batch_count = len(synthetic_lrs)

        results = cb.get_results()
        assert results["suggested_lr"] == pytest.approx(1e-3)
        assert results["min_loss"] == pytest.approx(0.2)
        assert results["diverged"] is False

    def test_callback_suggested_lr_when_min_loss_at_index_zero(self):
        cb = LRFinderCallback()
        synthetic_lrs = [1e-4, 1e-3, 1e-2, 1e-1]
        # Minimum loss is at index 0, but steepest descent/flatness shouldn't restrict slice to [:0]
        synthetic_losses = [0.2, 0.3, 0.5, 1.0]
        cb.history = [
            {"learning_rate": lr, "loss": loss} for lr, loss in zip(synthetic_lrs, synthetic_losses, strict=True)
        ]
        cb.batch_count = len(synthetic_lrs)

        results = cb.get_results()
        assert results["suggested_lr"] is None
        assert results["min_loss"] == pytest.approx(0.2)

    def test_callback_stops_cooperatively_on_timeout(self):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")

        cb = LRFinderCallback(start_lr=1e-3, end_lr=1.0, num_batches=50, timeout_seconds=0.0)
        cb.set_model(model)
        cb.on_train_begin()
        cb.on_train_batch_end(0, logs={"loss": 1.0})

        assert cb.timed_out is True
        assert getattr(model, "stop_training", False) is True
        assert cb.get_results()["timed_out"] is True

    def test_get_results_empty_history(self):
        cb = LRFinderCallback()
        results = cb.get_results()
        assert results["history"] == []
        assert results["suggested_lr"] is None
        assert results["min_loss"] is None
        assert results["num_batches_completed"] == 0


class TestLRFinderService:
    def test_find_optimal_learning_rate_model_not_found(self):
        db = MagicMock()
        db.exec.return_value.first.return_value = None

        with pytest.raises(AppException) as exc_info:
            find_optimal_learning_rate("nonexistent", db)
        assert exc_info.value.status_code == 404
        assert "not found" in exc_info.value.message

    def test_find_optimal_learning_rate_missing_file_id(self):
        db = MagicMock()
        model_config = MagicMock(spec=ModelBasic)
        model_config.file_id = None
        db.exec.return_value.first.return_value = model_config

        with pytest.raises(AppException) as exc_info:
            find_optimal_learning_rate("test_model", db)
        assert exc_info.value.status_code == 400
        assert "Dataset not linked" in exc_info.value.message

    def test_find_optimal_learning_rate_missing_csv_file(self, tmp_path):
        db = MagicMock()
        model_config = MagicMock(spec=ModelBasic)
        model_config.file_id = "fake-file-id"
        db.exec.return_value.first.return_value = model_config

        missing_csv = tmp_path / "does_not_exist.csv"
        with (
            patch("app.services.lr_finder._helper_generate_file_location", return_value=str(missing_csv)),
            pytest.raises(AppException) as exc_info,
        ):
            find_optimal_learning_rate("test_model", db)
        assert exc_info.value.status_code == 404
        assert "Dataset file not found" in exc_info.value.message

    def test_find_optimal_learning_rate_invalid_target_raises_400(self, tmp_path):
        db = MagicMock()
        model_config = MagicMock(spec=ModelBasic)
        model_config.file_id = "fake-file-id"
        model_config.target_field = "missing_col"
        model_config.training_split = 80.0
        db.exec.return_value.first.return_value = model_config

        csv_path = tmp_path / "data.csv"
        csv_path.write_text("x1,x2,label\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n", encoding="utf-8")

        with (
            patch("app.services.lr_finder._helper_generate_file_location", return_value=str(csv_path)),
            pytest.raises(AppException) as exc_info,
        ):
            find_optimal_learning_rate("test_model", db)
        assert exc_info.value.status_code == 400

    def test_find_optimal_learning_rate_end_to_end(self, tmp_path):
        db = MagicMock()
        model_config = MagicMock(spec=ModelBasic)
        model_config.file_id = "fake-file-id"
        model_config.model_name = "test_model"
        model_config.target_field = "label"
        model_config.training_split = 80.0
        model_config.optimizer = "adam"
        model_config.loss = "sparse_categorical_crossentropy"
        model_config.metric = "accuracy"
        model_config.batch_size = 4
        db.exec.return_value.first.return_value = model_config

        rows = ["x1,x2,label"] + [f"{i},{i * 2},{i % 2}" for i in range(40)]
        csv_path = tmp_path / "data.csv"
        csv_path.write_text("\n".join(rows), encoding="utf-8")

        tf.keras.utils.set_random_seed(42)
        mock_keras_model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(2)])
        json_path = tmp_path / "model.json"
        json_path.write_text(mock_keras_model.to_json(), encoding="utf-8")

        with (
            patch("app.services.lr_finder._helper_generate_file_location", return_value=str(csv_path)),
            patch("app.services.lr_finder._helper_generate_json_model_file_location", return_value=str(json_path)),
        ):
            results = find_optimal_learning_rate("test_model", db, start_lr=1e-4, end_lr=1e-1, num_batches=10)

        assert len(results["history"]) >= 1
        assert results["min_loss"] is not None
        if not results["diverged"]:
            assert len(results["history"]) == 10
            assert results["num_batches_completed"] == 10
            assert results["history"][-1]["learning_rate"] == pytest.approx(1e-1, rel=1e-3)
        else:
            assert results["num_batches_completed"] >= len(results["history"])


class TestLRFinderRouter:
    def test_lr_find_endpoint_success(self, client):
        payload = {
            "model_name": "test_model",
            "start_lr": 1e-5,
            "end_lr": 0.1,
            "num_batches": 20,
        }
        mock_results = {
            "history": [{"learning_rate": 1e-5, "loss": 1.2}],
            "suggested_lr": 1e-4,
            "min_loss": 0.8,
            "diverged": False,
            "num_batches_completed": 20,
        }

        with (
            patch("app.routers.training.reserve_ephemeral_slot") as mock_slot,
            patch("app.routers.training.find_optimal_learning_rate", return_value=mock_results),
        ):
            mock_slot.return_value.__enter__ = MagicMock(return_value=None)
            mock_slot.return_value.__exit__ = MagicMock(return_value=False)
            response = client.post("/api/v1/model/lr-find", json=payload)

        mock_slot.assert_called_once()
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["data"]["suggested_lr"] == 1e-4
        assert body["data"]["num_batches_completed"] == 20

    def test_lr_find_endpoint_concurrency_limit_429(self, client):
        payload = {
            "model_name": "test_model",
            "start_lr": 1e-5,
            "end_lr": 0.1,
            "num_batches": 20,
        }
        with patch("app.services.training_service.MAX_CONCURRENT_TRAINING_JOBS", 0):
            response = client.post("/api/v1/model/lr-find", json=payload)
        assert response.status_code == 429

    def test_lr_find_endpoint_timeout_504(self, client, tmp_path):
        csv_path = tmp_path / "data.csv"
        csv_path.write_text("x1,x2,y\n" + "\n".join(f"{i},{i * 2},{i % 2}" for i in range(40)))
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1, activation="sigmoid")])
        model_json_path = tmp_path / "model.json"
        model_json_path.write_text(model.to_json())

        mock_config = ModelBasic(
            model_name="timeout_model",
            file_id=1,
            target_field="y",
            training_split=80.0,
            optimizer="adam",
            loss="binary_crossentropy",
            metric="accuracy",
            batch_size=8,
        )
        db = MagicMock()
        db.exec.return_value.first.return_value = mock_config

        with (
            patch("app.services.lr_finder._helper_generate_file_location", return_value=str(csv_path)),
            patch(
                "app.services.lr_finder._helper_generate_json_model_file_location", return_value=str(model_json_path)
            ),
            pytest.raises(AppException) as exc_info,
        ):
            find_optimal_learning_rate("timeout_model", db, num_batches=10, timeout_seconds=0.0)
        assert exc_info.value.status_code == 504

    def test_reserve_lr_finder_slot_counts_active_jobs_and_slots(self):
        from app.services.training_service import check_concurrency_limit, create_training_job, reserve_ephemeral_slot

        db = MagicMock()
        db.exec.return_value.all.return_value = [MagicMock()]  # 1 active training job

        with patch("app.services.training_service.MAX_CONCURRENT_TRAINING_JOBS", 2), reserve_ephemeral_slot(db):
            # 1 active DB job + 1 active LR finder slot == 2 -> second slot rejected
            with pytest.raises(AppException) as exc_info, reserve_ephemeral_slot(db):
                pass
            assert exc_info.value.status_code == 429

            # Normal training start/resume path also sees the active LR finder slot
            with pytest.raises(AppException) as train_exc:
                check_concurrency_limit(db)
            assert train_exc.value.status_code == 429

            # Atomic job creation at the end of training start also rejects when slot is held
            with pytest.raises(AppException) as create_exc:
                create_training_job(model_id=1, project_id=None, hyperparams={}, session=db, enforce_limit=True)
            assert create_exc.value.status_code == 429

        # Once the LR finder slot is released, normal training admission succeeds
        with patch("app.services.training_service.MAX_CONCURRENT_TRAINING_JOBS", 2):
            check_concurrency_limit(db)

    def test_callback_short_history_returns_none_suggested_lr(self):
        cb = LRFinderCallback(start_lr=1e-4, end_lr=1e-1, num_batches=10)
        cb.history = [
            {"learning_rate": 1e-4, "loss": 1.0},
            {"learning_rate": 1e-3, "loss": 1.2},
            {"learning_rate": 1e-2, "loss": 1.5},
        ]
        cb.batch_count = 3
        results = cb.get_results()
        assert results["suggested_lr"] is None

    def test_find_optimal_learning_rate_rejects_image_model_with_400(self):
        from app.shared.enums import ProblemType

        mock_config = ModelBasic(
            model_name="img_model",
            model_type=ProblemType.IMAGE_CLASSIFICATION,
            file_id=1,
            target_field="label",
            optimizer="adam",
            loss="categorical_crossentropy",
            metric="accuracy",
        )
        db = MagicMock()
        db.exec.return_value.first.return_value = mock_config

        with pytest.raises(AppException) as exc_info:
            find_optimal_learning_rate("img_model", db)
        assert exc_info.value.status_code == 400

    def test_find_optimal_learning_rate_translates_missing_datafile_and_bad_model_json(self, tmp_path):
        from app.services.model_run import ModelRunError

        mock_config = ModelBasic(
            model_name="bad_model",
            file_id=999,
            target_field="y",
            optimizer="adam",
            loss="binary_crossentropy",
            metric="accuracy",
        )
        db = MagicMock()
        db.exec.return_value.first.return_value = mock_config

        with (
            patch(
                "app.services.lr_finder._helper_generate_file_location", side_effect=ModelRunError("DataFile missing")
            ),
            pytest.raises(AppException) as missing_exc,
        ):
            find_optimal_learning_rate("bad_model", db)
        assert missing_exc.value.status_code == 404

        csv_path = tmp_path / "ok.csv"
        csv_path.write_text("x1,y\n1,0\n2,1\n3,0\n4,1\n5,0\n")
        bad_json_path = tmp_path / "bad.json"
        bad_json_path.write_text("{not valid keras json")

        with (
            patch("app.services.lr_finder._helper_generate_file_location", return_value=str(csv_path)),
            patch("app.services.lr_finder._helper_generate_json_model_file_location", return_value=str(bad_json_path)),
            pytest.raises(AppException) as json_exc,
        ):
            find_optimal_learning_rate("bad_model", db)
        assert json_exc.value.status_code == 400

    def test_find_optimal_learning_rate_encodes_categorical_crossentropy_targets(self, tmp_path):
        csv_path = tmp_path / "cat.csv"
        csv_path.write_text("x1,x2,y\n" + "\n".join(f"{i},{i * 2},{i % 3}" for i in range(60)))
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(3, activation="softmax")])
        model_json_path = tmp_path / "cat_model.json"
        model_json_path.write_text(model.to_json())

        mock_config = ModelBasic(
            model_name="cat_model",
            file_id=1,
            target_field="y",
            training_split=80.0,
            optimizer="adam",
            loss="categorical_crossentropy",
            metric="accuracy",
            batch_size=8,
        )
        db = MagicMock()
        db.exec.return_value.first.return_value = mock_config

        with (
            patch("app.services.lr_finder._helper_generate_file_location", return_value=str(csv_path)),
            patch(
                "app.services.lr_finder._helper_generate_json_model_file_location", return_value=str(model_json_path)
            ),
        ):
            results = find_optimal_learning_rate("cat_model", db, start_lr=1e-5, end_lr=1e-1, num_batches=10)

        assert results["num_batches_completed"] > 0

    def test_callback_recovers_per_batch_loss_with_short_final_batch(self):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss="mse")

        # 5 samples with batch_size=4 -> batch 0 has 4 examples, batch 1 (short final batch) has 1 example
        cb = LRFinderCallback(
            start_lr=1e-4,
            end_lr=1e-1,
            num_batches=10,
            beta=0.0,
            batch_size=4,
            num_samples=5,
        )
        cb.set_model(model)
        cb.on_train_begin()
        cb.on_epoch_begin(0)

        # True batch losses: [2.0 (4 examples), 7.0 (1 example)] -> Keras weighted mean = (4*2 + 1*7)/5 = 3.0
        cb.on_train_batch_end(0, logs={"loss": 2.0})
        cb.on_train_batch_end(1, logs={"loss": 3.0})

        assert [pt["loss"] for pt in cb.history] == pytest.approx([2.0, 7.0])

    @pytest.mark.parametrize(
        ("start_lr", "end_lr"),
        [(0.1, 0.1), (0.5, 0.01)],
    )
    def test_lr_find_endpoint_rejects_invalid_lr_range(self, client, start_lr, end_lr):
        payload = {
            "model_name": "test_model",
            "start_lr": start_lr,
            "end_lr": end_lr,
            "num_batches": 20,
        }
        response = client.post("/api/v1/model/lr-find", json=payload)
        assert response.status_code == 422
