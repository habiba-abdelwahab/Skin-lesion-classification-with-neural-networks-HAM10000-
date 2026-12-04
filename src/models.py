"""Baselines and neural architectures.

Owners: Baseline & Analysis Engineer (baselines, Model A), Model Architect (Models B and C).
"""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras


# ---------------------------------------------------------------- baselines (spec 3.3)

def build_baseline(name, cfg):
    """Return an (unfitted) scikit-learn baseline.

    majority: always predicts the most common class (nv). Its balanced accuracy is 1/7 = 0.143,
              which is the "do nothing" score every model must beat.
    logreg:   logistic regression on 32x32x3 flattened pixels. The StandardScaler is inside
              the pipeline, so `.fit(X_train)` fits it on the training set only (no leakage).
              class_weight="balanced" handles the imbalance.
    """
    seed = cfg["run"]["seed"]
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        weight = "balanced" if cfg["data"]["class_weights"] else None
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, C=0.01, class_weight=weight,
                                                random_state=seed))  # GUESS: C=0.01, tune on val
    raise ValueError(f"unknown baseline: {name}")


# ---------------------------------------------------------------- neural models (spec 3.4)
# Every model ends with Dense(7, softmax) + sparse categorical cross-entropy:
# one probability per class, the 7 classes are mutually exclusive, labels are integers 0..6.

def build_custom_cnn(cfg, n_classes):
    """Model A (owner: Tech Lead): a small CNN trained from scratch.

    3x3 kernels with 'same' padding (keeps the size, so only pooling shrinks it);
    the number of filters doubles after each 2x2 max-pooling (32 -> 64 -> 128 -> 256),
    because the image gets smaller while the patterns get more complex.
    GlobalAveragePooling instead of Flatten keeps the Dense layer small (fewer parameters,
    less overfitting). Dropout before the classifier, early stopping in train.py.
    """
    m, size = cfg["model"], cfg["data"]["image_size"]
    init = m.get("initializer", "he_normal")        # He init suits ReLU
    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = inputs
    for i, filters in enumerate(m.get("filters", [32, 64, 128, 256])):
        x = keras.layers.Conv2D(filters, 3, padding="same", kernel_initializer=init,
                                name=f"conv{i + 1}")(x)
        if m.get("batch_norm"):
            x = keras.layers.BatchNormalization(name=f"bn{i + 1}")(x)
        x = keras.layers.Activation(m.get("activation", "relu"), name=f"act{i + 1}")(x)
        x = keras.layers.MaxPooling2D(2, name=f"pool{i + 1}")(x)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(m.get("dropout", 0.3), name="dropout1")(x)
    x = keras.layers.Dense(m.get("dense_units", 128), activation="relu",
                           kernel_initializer=init, name="dense")(x)
    x = keras.layers.Dropout(m.get("dropout", 0.3), name="dropout2")(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax", name="output")(x)
    return keras.Model(inputs, outputs, name="model_a_custom_cnn")


def build_vgg16(cfg, n_classes, is_model_c=False):
    """Model B (frozen) and Model C (fine-tuned), owner: Model Architect.

    The VGG16 convolution base (ImageNet weights) turns each image into feature maps;
    we add our own small classifier on top. Model B trains only the classifier.
    Model C is trained in two phases (see train.py): first exactly like Model B, then the last
    block (block5) is unfrozen and trained with a 100x smaller learning rate, so the pretrained
    filters adapt a little to skin images without being destroyed by large early gradients.
    """
    m, size = cfg["model"], cfg["data"]["image_size"]
    base = keras.applications.VGG16(include_top=False, weights=m.get("pretrained_weights", "imagenet"),
                                    input_shape=(size, size, 3))
    base.trainable = False   # Model C starts frozen too; train.py unfreezes block5 in phase 2
    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = base(inputs, training=False)          # keep the base in inference mode
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(m.get("dropout", 0.3), name="dropout1")(x)
    x = keras.layers.Dense(m.get("dense_units", 256), activation="relu", name="dense")(x)
    x = keras.layers.Dropout(m.get("dropout", 0.3), name="dropout2")(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax", name="output")(x)
    name = "model_c_vgg16_finetune" if is_model_c else "model_b_vgg16_frozen"
    return keras.Model(inputs, outputs, name=name)


def build_model(cfg, n_classes=7):
    """Return the Keras model named in cfg['model']['name']."""
    name = cfg["model"]["name"]
    if name == "custom_cnn":
        return build_custom_cnn(cfg, n_classes)
    if name == "vgg16_frozen":
        return build_vgg16(cfg, n_classes, is_model_c=False)
    if name == "vgg16_finetune":
        return build_vgg16(cfg, n_classes, is_model_c=True)
    raise ValueError(f"unknown model: {name}")


def fine_tune(model, cfg, train_ds, val_ds, class_weight, callbacks):
    """Model C, phase 2: unfreeze VGG16 block5 and train again with a 100x smaller learning rate.

    The model must be recompiled after changing `trainable`, otherwise Keras ignores it.
    Returns the history of this phase.
    """
    base = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    t = cfg["train"]
    small = dict(cfg, train={**t, "learning_rate": t["fine_tune_learning_rate"]})
    model.compile(optimizer=build_optimizer(small), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model.fit(train_ds, validation_data=val_ds, epochs=t["fine_tune_epochs"],
                     class_weight=class_weight, callbacks=callbacks, verbose=2).history


# ---------------------------------------------------------------- hand parameter counts

def hand_count(layer, in_channels):
    """Parameter count of one layer with the formulas from the spec (3.4).

    Conv2D: (F * F * C_in + 1) * filters      Dense: inputs * units + units
    BatchNormalization: 4 * channels (gamma, beta, moving mean, moving variance)
    Pooling, Dropout, Activation, GlobalAveragePooling: 0 (nothing to learn)
    """
    if isinstance(layer, keras.layers.Conv2D):
        f = layer.kernel_size[0]
        return (f * f * in_channels + 1) * layer.filters
    if isinstance(layer, keras.layers.Dense):
        return in_channels * layer.units + layer.units
    if isinstance(layer, keras.layers.BatchNormalization):
        return 4 * in_channels
    return 0


def param_table(model):
    """Table: layer, output shape, hand count, Keras count, match? (to paste in the report)."""
    import pandas as pd
    rows = []
    for layer in model.layers[1:]:                       # skip the Input layer
        in_ch = layer.input.shape[-1]
        if isinstance(layer, keras.Model):                # the whole VGG16 base as one row
            hand = sum(hand_count(l, l.input.shape[-1]) for l in layer.layers[1:])
        else:
            hand = hand_count(layer, in_ch)
        rows.append({"layer": layer.name, "output shape": str(tuple(layer.output.shape)),
                     "hand count": hand, "keras count": layer.count_params(),
                     "trainable": layer.trainable})
    table = pd.DataFrame(rows)
    table["match"] = table["hand count"] == table["keras count"]
    return table


def build_optimizer(cfg):
    """SGD, SGD with momentum or Adam (spec 3.4 asks to compare all three)."""
    t = cfg["train"]
    if t["optimizer"] == "sgd":
        return keras.optimizers.SGD(learning_rate=t["learning_rate"])
    if t["optimizer"] == "sgd_momentum":
        return keras.optimizers.SGD(learning_rate=t["learning_rate"], momentum=t["momentum"])
    if t["optimizer"] == "adam":
        return keras.optimizers.Adam(learning_rate=t["learning_rate"])
    raise ValueError(f"unknown optimizer: {t['optimizer']}")
