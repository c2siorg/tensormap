import numpy as np
import pandas as pd
import tensorflow as tf


def deep_learning_model():
    features = pd.read_csv("{{data.dataset.file_name}}")
    features["{{data.dataset.target_field}}"] = pd.to_numeric(
        features["{{data.dataset.target_field}}"], errors="coerce"
    )
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.dropna(inplace=True)
    features = features.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split Training and testing sets
    X = features.drop("{{data.dataset.target_field}}", axis=1)
    X = pd.get_dummies(X, dtype="float32").astype("float32")
    y = features["{{data.dataset.target_field}}"].astype("float32")

    split_index = int(len(X) * {{data.dataset.training_split | default(80, true)}} / 100)

    x_training = X[:split_index]
    y_training = y[:split_index]
    x_testing = X[split_index:]
    y_testing = y[split_index:]

    with open("{{data.dl_model.json_file}}") as f:
        json_string = f.read()
    model = tf.keras.models.model_from_json(json_string, custom_objects=None)

    model.compile(
        optimizer="{{data.dl_model.optimizer | default('adam', true)}}",
        loss={{data.dl_model.loss_expression}},
        metrics=["{{data.dl_model.metric | default('mse', true)}}"],
    )

    history = model.fit(
        x_training,
        y_training,
        epochs={{data.dl_model.epochs | default(10, true)}},
        batch_size={{data.dl_model.batch_size | default(32, true)}},
    )

    test_loss = model.evaluate(x_testing, y_testing, verbose=2) if len(x_testing) > 0 else None

    return history, test_loss


print("Starting")
history, test_loss = deep_learning_model()
print("Finish")
