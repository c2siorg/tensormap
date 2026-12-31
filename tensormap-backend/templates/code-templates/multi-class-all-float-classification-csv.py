import numpy as np
import pandas as pd
import tensorflow as tf


def deep_learning_model():
    features = pd.read_csv({{csv_path | default('"' + data.dataset.file_name + '"')}})
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.dropna(inplace=True)
    features = features.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split Training and testing sets
    X = features.drop({{target_literal | default('"' + data.dataset.target_field + '"')}}, axis=1)
    X = pd.get_dummies(X, dtype="float32").astype("float32")
    y = features[{{target_literal | default('"' + data.dataset.target_field + '"')}}]

    with {{model_open | default('open("' + data.dl_model.json_file + '")')}} as f:
        json_string = f.read()
    model = tf.keras.models.model_from_json(json_string, custom_objects=None)

    # CategoricalCrossentropy requires one-hot encoded targets matching model output width;
    # SparseCategoricalCrossentropy uses integer labels
    if "{{data.dl_model.loss}}" == "categorical_crossentropy":
        if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
            y = pd.Categorical(y).codes
        y_arr = np.asarray(y)
        out_shape = getattr(model, "output_shape", None)
        num_classes = out_shape[-1] if isinstance(out_shape, tuple) and len(out_shape) >= 2 else None
        if not num_classes or num_classes < 2:
            num_classes = (int(np.max(y_arr)) if y_arr.size > 0 else 0) + 1
        y = tf.keras.utils.to_categorical(y_arr.ravel().astype(int), num_classes=num_classes).astype("float32")
    elif not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        target_dtype = "float32" if "{{data.dl_model.loss}}" == "binary_crossentropy" else "int64"
        y = pd.Series(pd.Categorical(y).codes, index=y.index, dtype=target_dtype)

    split_index = int(len(X) * {{data.dataset.training_split | default(80, true)}} / 100)

    x_training = X[:split_index]
    y_training = y[:split_index]
    x_testing = X[split_index:]
    y_testing = y[split_index:]

    model.compile(
        optimizer="{{data.dl_model.optimizer | default('adam', true)}}",
        loss={{data.dl_model.loss_expression}},
        metrics=["{{data.dl_model.metric | default('accuracy', true)}}"],
    )

    class_weight_mode = "{{data.dl_model.class_weight_mode}}"
    class_weights = None
    if class_weight_mode == "balanced":
        if hasattr(y_training, "ndim") and y_training.ndim > 1 and y_training.shape[1] > 1:
            y_counts = np.sum(np.asarray(y_training), axis=0)
            n_samples = float(len(y_training))
            n_classes = float(y_training.shape[1])
            class_weights = {
                int(c): float(n_samples / (n_classes * count)) for c, count in enumerate(y_counts) if count > 0
            }
        else:
            y_flat = np.asarray(y_training).ravel()
            if y_flat.dtype.kind in {"U", "S", "O"}:
                _, inv = np.unique(y_flat, return_inverse=True)
                counts = np.bincount(inv)
                classes = np.arange(len(counts))
            else:
                classes, counts = np.unique(y_flat, return_counts=True)
            n_samples = float(len(y_flat))
            n_classes = float(len(classes))
            class_weights = {
                int(c): float(n_samples / (n_classes * count))
                for c, count in zip(classes, counts, strict=False)
                if count > 0
            }

    history = model.fit(
        x_training,
        y_training,
        epochs={{data.dl_model.epochs | default(10, true)}},
        batch_size={{data.dl_model.batch_size | default(32, true)}},
        class_weight=class_weights,
    )

    if len(x_testing) > 0:
        test_loss, test_acc = model.evaluate(x_testing, y_testing, verbose=2)
    else:
        test_loss, test_acc = None, None

    return history, test_loss, test_acc


print("Starting")
history, test_loss, test_acc = deep_learning_model()
print("Finish")
