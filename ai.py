"""Loads the trained model and chooses moves. Shared by play.py and test_ai.py."""
import os

import numpy as np
from tensorflow import keras

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ttt.keras")
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            print("No trained model found - training one now (takes about a minute)...")
            from train import train_model
            _model = train_model(verbose=0)
        else:
            try:
                _model = keras.models.load_model(MODEL_PATH, compile=False)
            except Exception as e:          # e.g. saved with a different TensorFlow version
                print("Could not load ttt.keras (%s) - retraining..." % e)
                from train import train_model
                _model = train_model(verbose=0)
    return _model


def ai_move(board, ai_sym):
    """board: list of 9 values (1 = X, -1 = O, 0 = empty). ai_sym: 1 or -1.
    Returns (best_cell, probabilities_for_all_9_cells)."""
    x = np.array(board, dtype="float32") * ai_sym          # mover's view
    p = get_model()(x.reshape(1, 9), training=False).numpy()[0]
    masked = p.copy()
    for i in range(9):
        if board[i] != 0:
            masked[i] = -1                                  # taken cell: illegal
    return int(np.argmax(masked)), p
