"""One training step written by hand with tf.GradientTape (spec 3.4). Owner: Model Architect."""
import tensorflow as tf
from tensorflow import keras


def manual_train_step(model, optimizer, x, y):
    """Do ONE training step by hand and return the loss.

    1. forward pass: predictions = model(x)
    2. loss: how wrong the predictions are (sparse categorical cross-entropy)
    3. gradients: d(loss) / d(each trainable weight), recorded by the tape
    4. update: the optimizer moves every weight a small step against its gradient
    This is exactly what model.fit() does for every batch.
    """
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    with tf.GradientTape() as tape:
        predictions = model(x, training=True)                         # 1. forward pass
        loss = loss_fn(y, predictions)                                # 2. loss
    grads = tape.gradient(loss, model.trainable_variables)            # 3. gradients
    optimizer.apply_gradients(zip(grads, model.trainable_variables))  # 4. update
    return float(loss)


def demo(model, batch, steps=20, learning_rate=1e-3):
    """Repeat the manual step on ONE batch and return the losses: they should go down,
    which shows the four steps above really train the model."""
    x, y = batch
    optimizer = keras.optimizers.Adam(learning_rate)
    return [manual_train_step(model, optimizer, x, y) for _ in range(steps)]
