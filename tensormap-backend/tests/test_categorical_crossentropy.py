"""Tests for categorical_crossentropy target encoding and image label_mode alignment."""

import numpy as np
import pytest
import tensorflow as tf

from app.services.model_run import _encode_targets_for_loss, _resolve_image_label_mode


class TestEncodeTargetsForLoss:
    """Verify one-hot encoding for categorical_crossentropy and passthrough for other losses."""

    def test_one_hot_encodes_1d_targets_for_categorical_crossentropy(self):
        y_train = np.array([0, 1, 2, 1])
        y_test = np.array([2, 0])

        y_tr_out, y_te_out = _encode_targets_for_loss(y_train, y_test, "categorical_crossentropy", num_classes=3)

        assert y_tr_out.shape == (4, 3)
        assert y_te_out.shape == (2, 3)
        np.testing.assert_array_equal(y_tr_out[0], [1.0, 0.0, 0.0])
        np.testing.assert_array_equal(y_tr_out[2], [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(y_te_out[0], [0.0, 0.0, 1.0])

    def test_infers_num_classes_when_output_shape_unavailable(self):
        y_train = np.array([0, 1])
        y_test = np.array([2])

        y_tr_out, y_te_out = _encode_targets_for_loss(y_train, y_test, "categorical_crossentropy", num_classes=None)

        assert y_tr_out.shape == (2, 3)
        assert y_te_out.shape == (1, 3)

    def test_leaves_sparse_and_other_losses_unchanged(self):
        y_train = np.array([0, 1, 2])
        y_test = np.array([1, 2])

        y_tr_out, y_te_out = _encode_targets_for_loss(y_train, y_test, "sparse_categorical_crossentropy", num_classes=3)

        assert y_tr_out is y_train
        assert y_te_out is y_test

    def test_preserves_already_one_hot_targets(self):
        y_train = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_test = np.array([[0.0, 1.0]])

        y_tr_out, y_te_out = _encode_targets_for_loss(y_train, y_test, "categorical_crossentropy", num_classes=2)

        assert y_tr_out is y_train
        assert y_te_out is y_test

    def test_real_keras_model_fit_succeeds_with_categorical_crossentropy(self):
        x_train = np.random.default_rng(42).normal(size=(12, 4)).astype(np.float32)
        y_train = np.array([0, 1, 2] * 4)
        x_test = np.random.default_rng(7).normal(size=(6, 4)).astype(np.float32)
        y_test = np.array([0, 1, 2] * 2)

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(4,)),
                tf.keras.layers.Dense(3, activation="softmax"),
            ]
        )
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

        y_tr_enc, y_te_enc = _encode_targets_for_loss(
            y_train, y_test, "categorical_crossentropy", num_classes=model.output_shape[-1]
        )
        history = model.fit(x_train, y_tr_enc, validation_data=(x_test, y_te_enc), epochs=1, verbose=0)
        assert "loss" in history.history


class TestResolveImageLabelMode:
    """Verify image dataset label_mode aligns with the selected loss function."""

    @pytest.mark.parametrize(
        "configured,loss,expected",
        [
            ("int", "categorical_crossentropy", "categorical"),
            ("categorical", "sparse_categorical_crossentropy", "int"),
            ("binary", "binary_crossentropy", "binary"),
            ("int", "binary_crossentropy", "int"),
        ],
    )
    def test_aligns_label_mode_with_loss(self, configured, loss, expected):
        assert _resolve_image_label_mode(configured, loss) == expected
