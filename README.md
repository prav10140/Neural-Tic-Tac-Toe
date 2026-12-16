# Neural Tic-Tac-Toe

**A Tic-Tac-Toe game where the opponent is a neural network that learned to play by copying a perfect minimax teacher.**

Built with Python, TensorFlow/Keras and Tkinter. You play against the AI in a desktop window, and a side panel shows how confident the network was about each cell.

---

## Highlights

- Neural network built with Keras: `9 -> 128 (ReLU) -> 128 (ReLU) -> 9 (softmax)`
- Training data created from scratch: **4,520 board positions**, each labelled with the best move(s) by a minimax solver
- **Never loses**: 0 losses against a random player and 0 losses against a perfect player
- Play as **X (first)** or **O (second)**, with a scoreboard and winning-line highlight
- "What the AI is thinking" grid shows the softmax probability for every cell
- Pre-trained model included, so you can play right away
- Built-in experiments: change network size, optimizer or Dropout from the command line

---

## How it works

```
Minimax teacher  ->  Dataset (X = boards, Y = best moves)  ->  Train neural network
      ->  Save model (ttt.keras)  ->  Game window loads it and plays you
```

1. **Board as numbers.** Each board is 9 numbers: `1` = the player about to move, `-1` = the opponent, `0` = empty. The board is always written from the mover's point of view, so **one network plays both X and O**.
2. **Dataset from minimax.** Every reachable, unfinished board is generated. Minimax scores each move (+1 win, 0 draw, -1 loss), and the best move(s) become the label. If several moves tie, the probability is shared between them (soft labels).
3. **Model.** Two hidden Dense layers with ReLU and He initialization, and a 9-neuron softmax output (one probability per cell). 18,953 trainable parameters.
4. **Training.** Categorical cross-entropy loss, Adam optimizer (learning rate 0.002, halved automatically when the loss stalls), batch size 32, 150 epochs.
5. **Playing.** The network predicts 9 probabilities, cells that are already taken are blocked, and the highest remaining probability is played.

![Training curves](loss_curve.png)

---

## Results

| Test | AI wins | Draws | AI losses |
|---|---|---|---|
| 200 games vs a random player | 178 | 22 | 0 |
| 200 games vs a perfect (minimax) player | 0 | 200 | 0 |

The best move is found on 4,520 of 4,520 boards. Against a perfect player, a draw is the best any player can do. Exact game counts vary slightly each time you retrain.

---

## Project structure

```
neural-tictactoe/
├── game.py            # board helpers (winner, winning line, full board)
├── dataset.py         # minimax teacher -> X (boards) and Y (best moves)
├── train.py           # builds, trains and saves the Keras model
├── ai.py              # loads the model and picks a move
├── play.py            # Tkinter game window
├── test_ai.py         # plays test games vs random and perfect players
├── ttt.keras          # trained model (created by train.py)
├── loss_curve.png     # training graphs (created by train.py)
├── requirements.txt
├── run_game.bat       # Windows shortcut
└── run_game.sh        # macOS / Linux shortcut
```

---

## Setup

Use **Python 3.10, 3.11 or 3.12** (TensorFlow does not support very new Python versions yet). Check with `python --version`.

### Windows

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Conda (alternative)

```
conda create -n ttt python=3.11 -y
conda activate ttt
pip install -r requirements.txt
```

> **Tkinter** comes with Python on Windows. If you see `No module named 'tkinter'`:
> Ubuntu/Debian: `sudo apt install python3-tk` | macOS (Homebrew): `brew install python-tk`

---

## Play

```
python play.py
```

Or double-click `run_game.bat` (Windows) / run `./run_game.sh` (macOS/Linux).

Choose **"I am X (go first)"** or **"I am O (go second)"**. If `ttt.keras` is missing, the game trains a new model automatically (about a minute).

---

## Other commands

| Command | What it does |
|---|---|
| `python dataset.py` | Builds the dataset and prints its shape (4520 x 9) |
| `python train.py` | Trains a new model, saves `ttt.keras` and `loss_curve.png` |
| `python test_ai.py` | Plays 200 games vs a random player and 200 vs a perfect player |

---

## Experiments

Re-run `python train.py` and then `python test_ai.py` after each change to see its effect.

```
python train.py --units 16          # smaller network
python train.py --epochs 10         # much less training
python train.py --optimizer sgd     # SGD instead of Adam
python train.py --dropout 0.2       # add Dropout
python train.py --val 0.1           # hold out 10% to compare train vs validation loss
```

---

## Deep learning concepts used

Neurons and layers, forward propagation, backpropagation (chain rule), ReLU and softmax activations, He weight initialization, categorical cross-entropy loss, Adam optimizer, mini-batch training, learning-rate decay, validation split and overfitting.

---

## Notes and limitations

- The network **copies** minimax, so it cannot be better than its teacher. It did not discover the strategy itself.
- It is trained on every possible board, so there is no unseen test data. The real test is playing games.
- Tic-Tac-Toe is a solved game, so a neural network is not needed to play it well. This project is for learning how datasets, models and training fit together.
- It works for the 3x3 board only. Other board sizes need new data and a new network.

## Ideas for next steps

- Reinforcement learning (self-play with Q-learning) so the AI learns without a teacher
- A difficulty setting that samples moves from the probabilities instead of always taking the top one
- A harder game such as Connect Four, where a CNN is genuinely useful
- A web version using Gradio or Streamlit

---

## Tech stack

Python - TensorFlow / Keras - NumPy - Matplotlib - Tkinter
