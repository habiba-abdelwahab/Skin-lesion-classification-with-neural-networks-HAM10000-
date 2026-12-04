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


def build_model(cfg, n_classes=7):
    """Return the Keras model named in cfg['model']['name']."""
    name = cfg["model"]["name"]
    if name == "custom_cnn":
        return build_custom_cnn(cfg, n_classes)
    # TODO(Model Architect): vgg16_frozen (Model B) and vgg16_finetune (Model C)
    raise ValueError(f"unknown model: {name}")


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
