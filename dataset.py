"""Builds the training data: every reachable, unfinished board + the best move(s).

X : board from the mover's view          shape (N, 9)
Y : probability of each cell being best  shape (N, 9)  (ties share the probability)
"""
from functools import lru_cache

import numpy as np

from game import winner, is_full


@lru_cache(maxsize=None)
def solve(b):
    """Minimax from the mover's point of view.

    Returns (value, scores). value: +1 mover wins, 0 draw, -1 mover loses.
    scores: per-cell value of playing there (None for taken cells), or None if game over.
    """
    w = winner(b)
    if w != 0 or is_full(b):
        return w, None
    scores = [None] * 9
    for m in range(9):
        if b[m] == 0:
            nb = list(b)
            nb[m] = 1
            nb = tuple(-x for x in nb)          # flip view for the opponent
            scores[m] = -solve(nb)[0]
    best = max(s for s in scores if s is not None)
    return best, tuple(scores)


def build_dataset(shuffle=True, seed=42):
    seen, X, Y = set(), [], []

    def walk(b):
        if b in seen:
            return
        seen.add(b)
        _, scores = solve(b)
        if scores is None:                      # game already over
            return
        best = max(s for s in scores if s is not None)
        y = np.array([1.0 if s == best else 0.0 for s in scores])
        X.append(b)
        Y.append(y / y.sum())                   # ties share probability
        for m in range(9):
            if b[m] == 0:
                nb = list(b)
                nb[m] = 1
                walk(tuple(-x for x in nb))

    walk((0,) * 9)
    X = np.array(X, dtype="float32")
    Y = np.array(Y, dtype="float32")
    if shuffle:                                 # IMPORTANT: otherwise validation_split
        idx = np.random.default_rng(seed).permutation(len(X))   # takes the LAST 10% only
        X, Y = X[idx], Y[idx]
    return X, Y


if __name__ == "__main__":
    X, Y = build_dataset()
    print("X shape:", X.shape, " Y shape:", Y.shape)
    for i in range(3):
        print("board:", X[i].astype(int).tolist(), "-> best-move probabilities:", np.round(Y[i], 2).tolist())
