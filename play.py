"""Play Tic-Tac-Toe against the neural network.  Run:  python play.py"""
import tkinter as tk

from game import winner, winning_line
from ai import ai_move, get_model

BG, PANEL = "#f4f1ea", "#ffffff"
X_COL, O_COL, WIN_COL = "#d4572a", "#2a6fd4", "#ffe9a8"


class App:
    def __init__(self, root):
        self.root = root
        root.title("Neural Tic-Tac-Toe")
        root.configure(bg=BG, padx=14, pady=12)
        self.score = {"you": 0, "draw": 0, "ai": 0}
        self.human_sym = 1
        self.ai_sym = -1

        tk.Label(root, text="Neural Tic-Tac-Toe", font=("Arial", 18, "bold"),
                 bg=BG).grid(row=0, column=0, columnspan=2)

        # --- board ---
        left = tk.Frame(root, bg=BG)
        left.grid(row=1, column=0, padx=(0, 16), pady=8)
        self.buttons = []
        for i in range(9):
            b = tk.Button(left, text="", font=("Arial", 34, "bold"), width=3, height=1,
                          bg=PANEL, activebackground="#eee", relief="groove",
                          command=lambda i=i: self.human(i))
            b.grid(row=i // 3, column=i % 3, padx=3, pady=3)
            self.buttons.append(b)

        # --- AI thinking panel ---
        right = tk.Frame(root, bg=BG)
        right.grid(row=1, column=1, sticky="n", pady=8)
        tk.Label(right, text="What the AI is thinking", font=("Arial", 12, "bold"),
                 bg=BG).pack()
        tk.Label(right, text="probability the network gave each cell",
                 font=("Arial", 9), bg=BG, fg="#666").pack()
        grid = tk.Frame(right, bg=BG)
        grid.pack(pady=6)
        self.minis = []
        for i in range(9):
            m = tk.Label(grid, text="-", font=("Arial", 11), width=6, height=2,
                         bg=PANEL, relief="solid", bd=1)
            m.grid(row=i // 3, column=i % 3, padx=2, pady=2)
            self.minis.append(m)

        self.score_lbl = tk.Label(right, font=("Arial", 11), bg=BG, justify="left")
        self.score_lbl.pack(pady=(10, 0))

        # --- status + controls ---
        self.info = tk.Label(root, font=("Arial", 13), bg=BG)
        self.info.grid(row=2, column=0, columnspan=2, pady=4)
        ctrl = tk.Frame(root, bg=BG)
        ctrl.grid(row=3, column=0, columnspan=2)
        tk.Button(ctrl, text="New game - I am X (go first)",
                  command=lambda: self.reset(1)).pack(side="left", padx=4)
        tk.Button(ctrl, text="New game - I am O (go second)",
                  command=lambda: self.reset(-1)).pack(side="left", padx=4)

        self.reset(1)

    # ---------------------------------------------------------------- game flow
    def reset(self, human_sym):
        self.human_sym, self.ai_sym = human_sym, -human_sym
        self.board = [0] * 9
        self.turn = 1                       # X always moves first
        self.over = False
        self.busy = False
        for m in self.minis:
            m.config(text="-", bg=PANEL)
        self.draw()
        self.update_score()
        if self.turn == self.ai_sym:
            self.start_ai()
        else:
            self.info.config(text="Your move (%s)" % self.name(self.human_sym))

    @staticmethod
    def name(v):
        return "X" if v == 1 else "O"

    def draw(self, win=None):
        for i, b in enumerate(self.buttons):
            v = self.board[i]
            b.config(text=self.name(v) if v else "",
                     fg=X_COL if v == 1 else O_COL,
                     bg=WIN_COL if win and i in win else PANEL,
                     disabledforeground=X_COL if v == 1 else O_COL)

    def update_score(self):
        s = self.score
        self.score_lbl.config(text="You: %d    Draws: %d    AI: %d" % (s["you"], s["draw"], s["ai"]))

    def human(self, i):
        if self.over or self.busy or self.board[i] != 0 or self.turn != self.human_sym:
            return
        self.board[i] = self.human_sym
        self.turn = self.ai_sym
        self.draw()
        if self.check():
            return
        self.start_ai()

    def start_ai(self):
        self.busy = True
        self.info.config(text="AI is thinking...")
        self.root.after(400, self.ai)

    def ai(self):
        m, p = ai_move(self.board, self.ai_sym)
        for i, lbl in enumerate(self.minis):
            if self.board[i] != 0:
                lbl.config(text=self.name(self.board[i]), bg="#e8e8e8")
            else:
                lbl.config(text="%.0f%%" % (p[i] * 100),
                           bg="#bfe8c9" if i == m else PANEL)
        self.board[m] = self.ai_sym
        self.turn = self.human_sym
        self.busy = False
        self.draw()
        if not self.check():
            self.info.config(text="AI chose cell %d (%.0f%% sure). Your move (%s)"
                             % (m, p[m] * 100, self.name(self.human_sym)))

    def check(self):
        w = winner(self.board)
        if w == 0 and 0 in self.board:
            return False
        self.over = True
        self.draw(winning_line(self.board))
        if w == 0:
            self.score["draw"] += 1
            self.info.config(text="Draw!")
        elif w == self.human_sym:
            self.score["you"] += 1
            self.info.config(text="You win!")
        else:
            self.score["ai"] += 1
            self.info.config(text="AI wins!")
        self.update_score()
        return True


if __name__ == "__main__":
    print("Loading the neural network...")
    get_model()                              # loads (or trains once if ttt.keras is missing)
    root = tk.Tk()
    App(root)
    root.mainloop()
