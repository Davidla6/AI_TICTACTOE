"""
Kemampuan DQN murni memblokir ancaman langsung (Tabel 3.13 laporan).

Kesempatan blokir = giliran agen saat lawan punya tepat satu petak menang dan agen
tidak bisa menang langsung. Gagal = agen tidak mengisi petak itu. Diukur pada
pertandingan melawan MM1-MM4 (pembuka sama dengan turnamen) dan pada posisi sintetis.

Jalankan:
  python -m evaluation.evaluate_blocking --regimes T3 T4 T5 T6
Hasil: results/tables/table_3_13.csv
"""

from __future__ import annotations
import argparse
import csv
import os
from typing import List, Tuple

import numpy as np

from core.c_backend import backend_name
from core.dqn_numpy import ConvDQNNumPy
from core.tictactoe_env import (
    MinimaxAlphaBeta,
    TicTacToe6x6,
    apply_tactical_overlay,
    encode_state,
    generate_openings,
    immediate_winning_moves,
    synthetic_threat_board,
)


def dqn_action(net: ConvDQNNumPy, board: np.ndarray, player: int) -> int:
    return apply_tactical_overlay(board, player, net.forward(encode_state(board, player))[0], "pure")


def blocking_in_games(net: ConvDQNNumPy, openings: List[Tuple[int, int]]) -> Tuple[int, int, int]:
    """(kesempatan, gagal, kekalahan Kelas A) pada pertandingan melawan MM1-MM4."""
    chances = failures = class_a = 0
    for depth in (1, 2, 3, 4):
        mm = MinimaxAlphaBeta(depth=depth)
        for a1, a2 in openings:
            for side in (1, -1):
                env = TicTacToe6x6()
                env.step(a1)
                env.step(a2)
                done, winner = False, 0
                threats: List[int] = []
                while not done:
                    player = env.current_player
                    if player == side:
                        threats = immediate_winning_moves(env.board, -player)
                        action = dqn_action(net, env.board, player)
                        if len(threats) == 1 and not immediate_winning_moves(env.board, player):
                            chances += 1
                            failures += action != threats[0]
                    else:
                        action = mm.select_action(env.board, player)
                    _, _, done, winner = env.step(action)
                if winner == -side and len(threats) == 1:
                    class_a += 1
    return chances, failures, class_a


def synthetic_block_rate(net: ConvDQNNumPy, count: int, seed: int = 5) -> float:
    rng = np.random.default_rng(seed)
    blocked = 0
    for _ in range(count):
        board = synthetic_threat_board(rng, 1)
        blocked += dqn_action(net, board, 1) == immediate_winning_moves(board, -1)[0]
    return blocked / count


def main() -> None:
    parser = argparse.ArgumentParser(description="Kemampuan memblokir ancaman langsung")
    parser.add_argument("--ckpt-dir", type=str, default="results/checkpoints")
    parser.add_argument("--regimes", nargs="+", default=["T3", "T4", "T5", "T6"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--openings", type=int, default=100)
    parser.add_argument("--synthetic", type=int, default=2000)
    parser.add_argument("--out-csv", type=str, default="results/tables/table_3_13.csv")
    args = parser.parse_args()
    print(f"Backend Minimax/taktis: {backend_name()}")

    openings = generate_openings(args.openings, seed=1234)
    rows = []
    for regime in args.regimes:
        totals = np.zeros(3, dtype=int)
        synthetic = []
        for seed in args.seeds:
            path = os.path.join(args.ckpt_dir, f"{regime}_seed{seed}.npz")
            if not os.path.exists(path):
                print(f"[SKIP] Checkpoint tidak ditemukan: {path}")
                continue
            data = np.load(path)
            net = ConvDQNNumPy()
            net.set_weights({k: data[k] for k in data.files})
            totals += np.array(blocking_in_games(net, openings))
            synthetic.append(synthetic_block_rate(net, args.synthetic))
        if not synthetic:
            continue
        chances, failures, class_a = (int(v) for v in totals)
        rows.append(
            {"regime": regime, "seeds": len(synthetic), "chances": chances, "failures": failures,
             "failure_rate": round(failures / chances, 4) if chances else "",
             "loss_A": class_a,
             "synthetic_min": round(min(synthetic), 4), "synthetic_max": round(max(synthetic), 4),
             "synthetic_mean": round(float(np.mean(synthetic)), 4)}
        )
        print(rows[-1])

    if rows:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Hasil disimpan ke {args.out_csv}")


if __name__ == "__main__":
    main()
