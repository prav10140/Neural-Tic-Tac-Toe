"""Trains the network and saves it as ttt.keras (+ loss_curve.png).

Usage:
    python train.py                      # normal training on all boards
    python train.py --val 0.1            # hold out 10% to see overfitting on the graph
    python train.py --units 16           # experiment: smaller network
    python train.py --dropout 0.2        # experiment: add Dropout
    python train.py --optimizer sgd      # experiment: plain SGD instead of Adam
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")                           # save the plot; never blocks or needs a screen
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from dataset import build_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "ttt.keras")
PLOT_PATH = os.path.join(HERE, "loss_curve.png")


def best_move_accuracy(y_true, y_pred):
    """1 if the cell the network ranks highest is one of the teacher's best moves.
    (Plain 'accuracy' under-reports because several moves can be equally good.)"""
    picked = tf.argmax(y_pred, axis=1)
    return tf.cast(tf.gather(y_true, picked, batch_dims=1) > 0, tf.float32)


def build_model(units=128, dropout=0.0, optimizer="adam"):
    stack = [layers.Input(shape=(9,)),
             layers.Dense(units, activation="relu", kernel_initializer="he_normal")]
    if dropout:
        stack.append(layers.Dropout(dropout))
    stack.append(layers.Dense(units, activation="relu", kernel_initializer="he_normal"))
    if dropout:
        stack.append(layers.Dropout(dropout))
    stack.append(layers.Dense(9, activation="softmax"))
    model = keras.Sequential(stack)

    opt = keras.optimizers.SGD(learning_rate=0.05) if optimizer == "sgd" \
        else keras.optimizers.Adam(learning_rate=0.002)
    model.compile(optimizer=opt, loss="categorical_crossentropy",
                  metrics=[best_move_accuracy])
    return model


def train_model(epochs=150, batch_size=32, units=128, dropout=0.0,
                val_split=0.0, optimizer="adam", verbose=2):
    X, Y = build_dataset()
    print(f"Dataset: {X.shape[0]} boards")
    model = build_model(units, dropout, optimizer)
    model.summary()
    # Halve the learning rate when the loss stops improving, so the weights settle
    # precisely at the end of training (this fixes the last few wrong boards).
    lr_decay = keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5,
                                                 patience=6, min_lr=1e-5)
    history = model.fit(X, Y, epochs=epochs, batch_size=batch_size,
                        validation_split=val_split, verbose=verbose,
                        callbacks=[lr_decay])
    model.save(MODEL_PATH)
    print("Saved model to", MODEL_PATH)

    h = history.history
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h["loss"], label="train loss")
    if "val_loss" in h:
        ax[0].plot(h["val_loss"], label="validation loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(h["best_move_accuracy"], label="train")
    if "val_best_move_accuracy" in h:
        ax[1].plot(h["val_best_move_accuracy"], label="validation")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("best-move accuracy"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=120)
    print("Saved graphs to", PLOT_PATH)
    # exact check on every board after training (the epoch numbers above are running averages)
    pred = model(X, training=False).numpy()
    ok = sum(Y[i][pred[i].argmax()] > 0 for i in range(len(X)))
    print("Final check: best move found on %d of %d boards (%.2f%%)" % (ok, len(X), 100 * ok / len(X)))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--units", type=int, default=128, help="neurons per hidden layer")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--val", type=float, default=0.0, help="fraction of boards held out for validation")
    ap.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    a = ap.parse_args()
    train_model(epochs=a.epochs, units=a.units, dropout=a.dropout,
                val_split=a.val, optimizer=a.optimizer)
