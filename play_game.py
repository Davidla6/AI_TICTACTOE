"""
Demo Interaktif Tic-Tac-Toe 6x6 (Menang 4 Berturut-turut) dengan Tkinter.
Tanpa library tambahan (cukup Python bawaan + NumPy).

Fitur:
- Langsung memuat semua checkpoint DQN (.npz) dari results/checkpoints/
  (atau results_test/checkpoints/).
- Bisa bermain melawan Random, Minimax Alpha-Beta (MM1-MM4), atau agen DQN
  dengan pilihan mode: pure, taktis1, taktis2.
- Menampilkan waktu keputusan AI (ms), jumlah simpul Minimax, penanda langkah
  terakhir, dan sorotan 4 petak pemenang.
- Menyimpan otomatis riwayat setiap pertandingan ke results/play_history.csv
  (satu folder dengan hasil turnamen & checkpoint).

Jalankan:
  python play_game.py
"""

from __future__ import annotations
import csv
from datetime import datetime
import glob
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.dqn_numpy import ConvDQNNumPy
from core.tictactoe_env import (
    BOARD_SIZE,
    MinimaxAlphaBeta,
    NUM_ACTIONS,
    TicTacToe6x6,
    WINDOWS_54,
    apply_tactical_overlay,
    classify_threat_state,
    encode_state,
    legal_mask,
)

HISTORY_CSV = os.path.join("results", "play_history.csv")


def append_match_history(
    opponent: str,
    dqn_mode: str,
    human_side: str,
    result: str,
    moves: int,
    avg_ai_ms: float,
    csv_path: str = HISTORY_CSV,
) -> None:
    """Simpan hasil pertandingan GUI ke satu file CSV di folder results/."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp",
                "opponent",
                "dqn_mode",
                "human_side",
                "result",
                "moves",
                "avg_ai_ms",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "opponent": opponent,
                "dqn_mode": dqn_mode,
                "human_side": human_side,
                "result": result,
                "moves": moves,
                "avg_ai_ms": round(avg_ai_ms, 3),
            }
        )


def find_checkpoints() -> Dict[str, str]:
    """Cari file model .npz di folder results/checkpoints/ atau results_test/checkpoints/."""
    found: Dict[str, str] = {}
    for folder in ("results/checkpoints", "results_test/checkpoints", "."):
        if not os.path.isdir(folder):
            continue
        for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
            label = os.path.splitext(os.path.basename(path))[0]
            if label not in found:
                found[label] = path
    return found


def find_winning_line(board: np.ndarray, player: int) -> Optional[Tuple[int, int, int, int]]:
    for w in WINDOWS_54:
        if (
            board[w[0]] == player
            and board[w[1]] == player
            and board[w[2]] == player
            and board[w[3]] == player
        ):
            return w
    return None


class TicTacToeGUI:
    CELL_SIZE = 74
    PAD = 14

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Tic-Tac-Toe 6×6 (k=4) — Demo AI Final Proyek")
        self.root.resizable(False, False)
        self.root.configure(bg="#F5F7FA")

        self.env = TicTacToe6x6()
        self.rng = np.random.default_rng()
        self.checkpoints: Dict[str, str] = {}
        self.loaded_net: Optional[ConvDQNNumPy] = None
        self.loaded_net_path: Optional[str] = None

        self.human_side = 1  # 1 = X (jalan dulu), -1 = O (jalan kedua)
        self.last_move: Optional[int] = None
        self.winning_line: Optional[Tuple[int, int, int, int]] = None
        self.game_over = False
        self.ai_thinking = False
        self.ai_times_ms: List[float] = []
        self.session_stats = {"win": 0, "draw": 0, "loss": 0}

        # Palet warna bersih
        self.c_bg = "#F5F7FA"
        self.c_panel = "#FFFFFF"
        self.c_board_bg = "#DCE3EC"
        self.c_cell = "#FFFFFF"
        self.c_cell_last = "#FEF3C7"
        self.c_cell_win = "#BBF7D0"
        self.c_x = "#1D4ED8"
        self.c_o = "#DC2626"
        self.c_text = "#1E293B"
        self.c_muted = "#64748B"

        self._build_ui()
        self._refresh_models()
        self.new_game()

    def _build_ui(self) -> None:
        outer = tk.Frame(self.root, bg=self.c_bg, padx=16, pady=16)
        outer.pack()

        # Header
        tk.Label(
            outer,
            text="Tic-Tac-Toe 6×6 — Menang 4 Berturut-turut",
            font=("Segoe UI", 14, "bold"),
            bg=self.c_bg,
            fg=self.c_text,
        ).pack(anchor="w")

        tk.Label(
            outer,
            text="Lawan Random, Minimax Alpha-Beta (MM1–MM4), atau model CNN-DQN hasil training",
            font=("Segoe UI", 9),
            bg=self.c_bg,
            fg=self.c_muted,
        ).pack(anchor="w", pady=(0, 12))

        body = tk.Frame(outer, bg=self.c_bg)
        body.pack()

        # Kanvas papan 6x6
        canvas_size = BOARD_SIZE * self.CELL_SIZE + self.PAD * 2
        self.canvas = tk.Canvas(
            body,
            width=canvas_size,
            height=canvas_size,
            bg=self.c_board_bg,
            highlightthickness=0,
            cursor="hand2",
        )
        self.canvas.grid(row=0, column=0, padx=(0, 16))
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Panel kontrol di kanan
        panel = tk.Frame(body, bg=self.c_panel, padx=14, pady=14, relief="solid", bd=1)
        panel.grid(row=0, column=1, sticky="ns")

        tk.Label(panel, text="Lawan AI", font=("Segoe UI", 9, "bold"), bg=self.c_panel, fg=self.c_text).pack(anchor="w")
        self.opp_var = tk.StringVar(value="Minimax MM2")
        self.opp_combo = ttk.Combobox(panel, textvariable=self.opp_var, state="readonly", width=22)
        self.opp_combo.pack(anchor="w", pady=(2, 8))
        self.opp_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_setting_change())

        tk.Label(panel, text="Mode DQN", font=("Segoe UI", 9, "bold"), bg=self.c_panel, fg=self.c_text).pack(anchor="w")
        self.mode_var = tk.StringVar(value="pure")
        self.mode_combo = ttk.Combobox(
            panel,
            textvariable=self.mode_var,
            values=["pure", "taktis1", "taktis2"],
            state="readonly",
            width=22,
        )
        self.mode_combo.pack(anchor="w", pady=(2, 8))

        tk.Label(panel, text="Kamu Main Sebagai", font=("Segoe UI", 9, "bold"), bg=self.c_panel, fg=self.c_text).pack(anchor="w")
        self.side_var = tk.StringVar(value="X (Jalan Pertama)")
        self.side_combo = ttk.Combobox(
            panel,
            textvariable=self.side_var,
            values=["X (Jalan Pertama)", "O (Jalan Kedua)"],
            state="readonly",
            width=22,
        )
        self.side_combo.pack(anchor="w", pady=(2, 12))
        self.side_combo.bind("<<ComboboxSelected>>", lambda _e: self.new_game())

        # Tombol aksi
        btn_row = tk.Frame(panel, bg=self.c_panel)
        btn_row.pack(fill="x", pady=(0, 12))
        tk.Button(
            btn_row,
            text="Mulai Ulang",
            command=self.new_game,
            bg="#2563EB",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=6,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))

        tk.Button(
            btn_row,
            text="Refresh",
            command=self._refresh_models,
            bg="#E2E8F0",
            fg=self.c_text,
            font=("Segoe UI", 9),
            relief="flat",
            padx=8,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        # Divider
        tk.Frame(panel, height=1, bg="#E2E8F0").pack(fill="x", pady=8)

        # Status & telemetri
        self.status_var = tk.StringVar(value="Siap bermain!")
        tk.Label(
            panel,
            textvariable=self.status_var,
            font=("Segoe UI", 10, "bold"),
            bg=self.c_panel,
            fg=self.c_text,
            wraplength=190,
            justify="left",
        ).pack(anchor="w", pady=(0, 8))

        self.info_var = tk.StringVar(value="Waktu AI: -\nSimpul: -\nAncaman papan: -")
        tk.Label(
            panel,
            textvariable=self.info_var,
            font=("Consolas", 9),
            bg="#F8FAFC",
            fg=self.c_text,
            justify="left",
            padx=8,
            pady=8,
            relief="flat",
            width=24,
            anchor="w",
        ).pack(fill="x", pady=(0, 10))

        self.score_var = tk.StringVar(value="Sesi: M 0 | S 0 | K 0")
        tk.Label(
            panel,
            textvariable=self.score_var,
            font=("Segoe UI", 9, "bold"),
            bg=self.c_panel,
            fg=self.c_muted,
        ).pack(anchor="w")

        self.saved_var = tk.StringVar(value="Riwayat: results/play_history.csv")
        tk.Label(
            panel,
            textvariable=self.saved_var,
            font=("Segoe UI", 8),
            bg=self.c_panel,
            fg="#0F766E",
            wraplength=190,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        self.models_count_var = tk.StringVar(value="")
        tk.Label(
            panel,
            textvariable=self.models_count_var,
            font=("Segoe UI", 8),
            bg=self.c_panel,
            fg=self.c_muted,
            wraplength=190,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def _refresh_models(self) -> None:
        self.checkpoints = find_checkpoints()
        options = ["Random", "Minimax MM1", "Minimax MM2", "Minimax MM3", "Minimax MM4"]
        for name in sorted(self.checkpoints.keys()):
            options.append(f"DQN: {name}")
        current = self.opp_var.get()
        self.opp_combo["values"] = options
        if current not in options:
            self.opp_var.set("Minimax MM2")
        self.models_count_var.set(
            f"Checkpoint DQN ditemukan: {len(self.checkpoints)} model"
        )
        self._on_setting_change()

    def _on_setting_change(self) -> None:
        is_dqn = self.opp_var.get().startswith("DQN: ")
        self.mode_combo.configure(state="readonly" if is_dqn else "disabled")

    def _load_dqn(self, label: str) -> ConvDQNNumPy:
        path = self.checkpoints[label]
        if self.loaded_net is None or self.loaded_net_path != path:
            data = np.load(path)
            net = ConvDQNNumPy(seed=0)
            net.set_weights({k: data[k] for k in data.files})
            self.loaded_net = net
            self.loaded_net_path = path
        return self.loaded_net

    def new_game(self) -> None:
        self.human_side = 1 if self.side_var.get().startswith("X") else -1
        self.env.reset(first_player=1)
        self.last_move = None
        self.winning_line = None
        self.game_over = False
        self.ai_thinking = False
        self.ai_times_ms = []
        self.info_var.set("Waktu AI: -\nSimpul: -\nAncaman papan: -")
        self._draw_board()
        if self.env.current_player == self.human_side:
            sym = "X" if self.human_side == 1 else "O"
            self.status_var.set(f"Giliran kamu ({sym})")
        else:
            self.status_var.set("AI berpikir...")
            self.ai_thinking = True
            self.root.after(180, self._ai_move)

    def _draw_board(self) -> None:
        self.canvas.delete("all")
        win_set = set(self.winning_line) if self.winning_line else set()

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                idx = r * BOARD_SIZE + c
                x0 = self.PAD + c * self.CELL_SIZE + 2
                y0 = self.PAD + r * self.CELL_SIZE + 2
                x1 = x0 + self.CELL_SIZE - 4
                y1 = y0 + self.CELL_SIZE - 4

                fill = self.c_cell
                if idx in win_set:
                    fill = self.c_cell_win
                elif idx == self.last_move:
                    fill = self.c_cell_last

                self.canvas.create_rectangle(
                    x0, y0, x1, y1, fill=fill, outline="#CBD5E1", width=1
                )

                val = int(self.env.board[idx])
                cx = (x0 + x1) / 2
                cy = (y0 + y1) / 2
                rad = self.CELL_SIZE * 0.27
                if val == 1:
                    self.canvas.create_line(
                        cx - rad, cy - rad, cx + rad, cy + rad,
                        fill=self.c_x, width=5, capstyle="round"
                    )
                    self.canvas.create_line(
                        cx + rad, cy - rad, cx - rad, cy + rad,
                        fill=self.c_x, width=5, capstyle="round"
                    )
                elif val == -1:
                    self.canvas.create_oval(
                        cx - rad, cy - rad, cx + rad, cy + rad,
                        outline=self.c_o, width=5
                    )

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self.game_over or self.ai_thinking:
            return
        if self.env.current_player != self.human_side:
            return

        c = int((event.x - self.PAD) // self.CELL_SIZE)
        r = int((event.y - self.PAD) // self.CELL_SIZE)
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
            return

        action = r * BOARD_SIZE + c
        if self.env.board[action] != 0:
            return

        self._apply_move(action)
        if not self.game_over:
            self.status_var.set("AI berpikir...")
            self.ai_thinking = True
            self.root.after(120, self._ai_move)

    def _ai_move(self) -> None:
        if self.game_over:
            self.ai_thinking = False
            return

        opp_name = self.opp_var.get()
        ai_player = self.env.current_player
        threat = classify_threat_state(self.env.board, -ai_player) or "Aman"
        nodes_str = "-"

        t0 = time.perf_counter()
        if opp_name == "Random":
            legal = np.flatnonzero(legal_mask(self.env.board))
            action = int(self.rng.choice(legal))
        elif opp_name.startswith("Minimax MM"):
            depth = int(opp_name[-1])
            mm = MinimaxAlphaBeta(depth=depth)
            action = mm.select_action(self.env.board, ai_player)
            nodes_str = f"{mm.last_nodes:,}"
        else:
            label = opp_name.replace("DQN: ", "", 1)
            try:
                net = self._load_dqn(label)
            except Exception as exc:
                self.ai_thinking = False
                messagebox.showerror("Gagal Memuat Model", str(exc))
                return
            st = encode_state(self.env.board, ai_player)
            q = net.forward(st)[0]
            action = apply_tactical_overlay(
                self.env.board, ai_player, q, mode=self.mode_var.get()
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.ai_times_ms.append(dt_ms)

        self.info_var.set(
            f"Waktu AI: {dt_ms:.2f} ms\nSimpul: {nodes_str}\nAncaman papan: {threat}"
        )
        self.ai_thinking = False
        self._apply_move(action)

    def _apply_move(self, action: int) -> None:
        _, _, done, winner = self.env.step(action)
        self.last_move = action

        if done:
            self.game_over = True
            if winner != 0:
                self.winning_line = find_winning_line(self.env.board, winner)
            self._draw_board()
            if winner == self.human_side:
                self.session_stats["win"] += 1
                result_label = "MENANG"
                self.status_var.set("Kamu menang! 🎉")
            elif winner == 0:
                self.session_stats["draw"] += 1
                result_label = "SERI"
                self.status_var.set("Hasil seri!")
            else:
                self.session_stats["loss"] += 1
                result_label = "KALAH"
                self.status_var.set("AI menang!")
            st = self.session_stats
            self.score_var.set(f"Sesi: M {st['win']} | S {st['draw']} | K {st['loss']}")

            # Simpan otomatis ke results/play_history.csv
            opp_name = self.opp_var.get()
            dqn_mode = self.mode_var.get() if opp_name.startswith("DQN: ") else "-"
            human_sym = "X" if self.human_side == 1 else "O"
            avg_ms = float(np.mean(self.ai_times_ms)) if self.ai_times_ms else 0.0
            try:
                append_match_history(
                    opponent=opp_name,
                    dqn_mode=dqn_mode,
                    human_side=human_sym,
                    result=result_label,
                    moves=self.env.moves_played,
                    avg_ai_ms=avg_ms,
                )
                self.saved_var.set(f"Tersimpan: {HISTORY_CSV}")
            except Exception as exc:
                self.saved_var.set(f"Gagal simpan CSV: {exc}")
        else:
            self._draw_board()
            if self.env.current_player == self.human_side:
                sym = "X" if self.human_side == 1 else "O"
                self.status_var.set(f"Giliran kamu ({sym})")


def main() -> None:
    root = tk.Tk()
    TicTacToeGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()