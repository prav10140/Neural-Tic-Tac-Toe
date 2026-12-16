# Neural Tic-Tac-Toe

A neural network (9 -> 128 ReLU -> 128 ReLU -> 9 softmax) that learned to play
Tic-Tac-Toe by copying a minimax "teacher". You play it in a Tkinter window.
A trained model (`ttt.keras`) is already included, so you can play right away.

## 1. Setup (once)

Use **Python 3.10, 3.11 or 3.12** (TensorFlow does not support very new versions yet).
Check with `python --version`.

### Windows (Command Prompt or PowerShell)
```
cd tictactoe
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux
```
cd tictactoe
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Tkinter (the game window) comes with Python on Windows. If you get
`No module named 'tkinter'`:
- Ubuntu/Debian: `sudo apt install python3-tk`
- macOS (Homebrew Python): `brew install python-tk`

### Conda alternative
```
conda create -n ttt python=3.11 -y
conda activate ttt
pip install -r requirements.txt
```

## 2. Play

```
python play.py
```
(or double-click `run_game.bat` on Windows / run `./run_game.sh` on macOS/Linux)

Choose "I am X (go first)" or "I am O (go second)". The right-hand grid shows the
probability the network gave every cell for its last move.

## 3. Other commands

| Command | What it does |
|---|---|
| `python dataset.py` | Builds the dataset and prints its shape (4520 boards) |
| `python train.py` | Trains a new model, saves `ttt.keras` and `loss_curve.png` (about 1-2 min) |
| `python test_ai.py` | 200 games vs a random player and 200 vs a perfect player |

## 4. Experiments (re-run `train.py` then `test_ai.py` after each)

```
python train.py --units 16            # smaller network
python train.py --epochs 10           # much less training
python train.py --optimizer sgd       # SGD instead of Adam
python train.py --dropout 0.2         # add Dropout
python train.py --val 0.1             # hold out 10% to see train vs validation loss
```
Delete `ttt.keras` and run `python play.py` to make the game train a fresh one itself.

## Files

- `game.py` - board helpers (win check)
- `dataset.py` - minimax teacher -> training data (X boards, Y best moves)
- `train.py` - builds, trains and saves the Keras model
- `ai.py` - loads the model and picks a move
- `play.py` - the game window
- `test_ai.py` - evaluation
