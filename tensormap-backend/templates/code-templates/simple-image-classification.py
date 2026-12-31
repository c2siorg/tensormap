import tensorflow as tf


def deep_learning_model():
    image_size = ({{data.dataset.image_size | default(224, true)}}, {{data.dataset.image_size | default(224, true)}})
    batch_size = {{data.dataset.batch_size | default(data.dl_model.batch_size, true) | default(32, true)}}
    color_mode = "{{data.dataset.color_mode | default('rgb', true)}}"
    label_mode = "{{data.dataset.label_mode}}"
    if not label_mode:
        if "{{data.dl_model.loss}}" == "categorical_crossentropy":
            label_mode = "categorical"
        elif "{{data.dl_model.loss}}" == "sparse_categorical_crossentropy":
            label_mode = "int"
        else:
            label_mode = "int"

    directory = "{{data.dataset.file_name}}"
    validation_split = 1 - ({{data.dataset.training_split | default(80, true)}} / 100)
    dataset_kwargs = {
        "seed": 123,
        "image_size": image_size,
        "batch_size": batch_size,
        "color_mode": color_mode,
        "label_mode": label_mode,
    }
    if validation_split > 0:
        train_data = tf.keras.utils.image_dataset_from_directory(
            directory,
            validation_split=validation_split,
            subset="training",
            **dataset_kwargs,
        )
        test_data = tf.keras.utils.image_dataset_from_directory(
            directory,
            validation_split=validation_split,
            subset="validation",
            **dataset_kwargs,
        )
    else:
        train_data = tf.keras.utils.image_dataset_from_directory(directory, **dataset_kwargs)
        test_data = None

    with open("{{data.dl_model.json_file}}") as f:
        json_string = f.read()
    model = tf.keras.models.model_from_json(json_string, custom_objects=None)

    model.compile(
        optimizer="{{data.dl_model.optimizer | default('adam', true)}}",
        loss={{data.dl_model.loss_expression}},
        metrics=["{{data.dl_model.metric | default('accuracy', true)}}"],
    )

    class_weight_mode = "{{data.dl_model.class_weight_mode}}"
    class_weights = None
    if class_weight_mode == "balanced":
        import numpy as np

        y_train_list = [y.numpy() for _, y in train_data]
        if y_train_list:
            y_train = np.concatenate(y_train_list, axis=0)
            if y_train.ndim > 1:
                y_train = np.argmax(y_train, axis=1) if y_train.shape[1] > 1 else y_train.ravel()
            y_flat = y_train.ravel()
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

    history = model.fit(train_data, epochs={{data.dl_model.epochs | default(10, true)}}, class_weight=class_weights)

    if test_data is not None:
        test_loss, test_acc = model.evaluate(test_data, verbose=2)
    else:
        test_loss, test_acc = None, None

    return history, test_loss, test_acc


print("Starting")
history, test_loss, test_acc = deep_learning_model()
print("Finish")
