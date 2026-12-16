"""Board helpers.

The board is a tuple/list of 9 numbers (cells 0..8, left-to-right, top-to-bottom):
    1  = the player whose turn it is ("me")
   -1  = the opponent
    0  = empty
Writing the board from the mover's point of view lets ONE network play both X and O.
"""

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),
         (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6)]


def winner(b):
    """Return 1 or -1 if that side has three in a row, else 0."""
    for a, c, d in LINES:
        if b[a] != 0 and b[a] == b[c] == b[d]:
            return b[a]
    return 0


def winning_line(b):
    """Return the winning (a, b, c) cells, or None."""
    for line in LINES:
        a, c, d = line
        if b[a] != 0 and b[a] == b[c] == b[d]:
            return line
    return None


def is_full(b):
    return 0 not in b
