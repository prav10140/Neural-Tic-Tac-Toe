"""Plays the AI against a random player and against a perfect (minimax) player."""
import random

from game import winner
from ai import ai_move
from dataset import solve


def random_move(b):
    return random.choice([i for i in range(9) if b[i] == 0])


def perfect_move(b, sym):
    """A perfect opponent (the minimax teacher), picking randomly among best moves."""
    _, scores = solve(tuple(v * sym for v in b))
    best = max(s for s in scores if s is not None)
    return random.choice([i for i, s in enumerate(scores) if s == best])


def play(opponent, n=200):
    w = d = l = 0
    for g in range(n):
        ai = 1 if g % 2 == 0 else -1           # alternate sides
        b, turn = [0] * 9, 1                   # X (1) always moves first
        while winner(b) == 0 and 0 in b:
            if turn == ai:
                m, _ = ai_move(b, ai)
            else:
                m = opponent(b, turn)
            b[m] = turn
            turn = -turn
        r = winner(b)
        w += r == ai
        l += r == -ai
        d += r == 0
    return w, d, l


if __name__ == "__main__":
    w, d, l = play(lambda b, s: random_move(b))
    print(f"vs RANDOM player (200 games):  AI wins {w}  draws {d}  losses {l}")
    w, d, l = play(perfect_move)
    print(f"vs PERFECT player (200 games): AI wins {w}  draws {d}  losses {l}")
    print("Good result: ~0 losses vs random, and mostly draws vs perfect.")
