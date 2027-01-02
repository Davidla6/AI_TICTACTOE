"""
Pengukuran Minimax dan waktu keputusan untuk laporan:
  3.2  waktu dan simpul per langkah menurut kedalaman dan urutan langkah
  3.7  turnamen baseline Minimax (vs Random dan antar-kedalaman)
  3.8  waktu keputusan semua agen pada posisi dari pertandingan sungguhan

Jalankan:
  python -m evaluation.benchmark_minimax
  python -m evaluation.benchmark_minimax --tables 3.2
Hasil: results/tables/table_3_2.csv, table_3_7.csv, table_3_8.csv
"""

from __future__ import annotations
import argparse
import csv
import os
import time
from typing import Callable, List, Tuple

import numpy as np

from core.c_backend import backend_name
from core.dqn_numpy import ConvDQNNumPy
from evaluation.evaluate_tournament import wilson_ci_95
from core.tictactoe_env import (
    MinimaxAlphaBeta,
    TicTacToe6x6,
    WINDOWS_54,
    apply_tactical_overlay,
    encode_state,
    generate_openings,
)

Policy = Callable[[np.ndarray, int], int]


def write_csv(path: str, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Disimpan: {path}")


def random_policy(seed: int) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda board, player: int(rng.choice(np.flatnonzero(board == 0)))


def random_positions(count: int, seed: int) -> List[Tuple[np.ndarray, int]]:
    """Posisi acak berisi 2-7 tanda tanpa pemenang, beserta pemain yang melangkah."""
    rng = np.random.default_rng(seed)
    out: List[Tuple[np.ndarray, int]] = []
    while len(out) < count:
        marks = int(rng.integers(2, 8))
        cells = rng.permutation(36)[:marks]
        board = np.zeros(36, dtype=np.int8)
        board[cells[::2]] = 1
        board[cells[1::2]] = -1
        if not any(abs(int(sum(board[i] for i in w))) == 4 for w in WINDOWS_54):
            out.append((board, 1 if marks % 2 == 0 else -1))
    return out


def timed_ms(policy: Policy, board: np.ndarray, player: int, repeats: int) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        policy(board, player)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def table_3_2() -> List[dict]:
    positions = random_positions(30, seed=0)
    rows = []
    for depth in range(1, 7):
        row: dict = {"depth": depth}
        for order in MinimaxAlphaBeta.ORDERS:
            if order == "none" and depth == 6:  # terlalu lama, sama seperti laporan
                row[f"ms_{order}"] = row[f"nodes_{order}"] = ""
                continue
            mm = MinimaxAlphaBeta(depth=depth, order=order)
            times, nodes = [], []
            for board, player in positions:
                times.append(timed_ms(mm.select_action, board, player, 50 if depth <= 3 else 1))
                nodes.append(mm.last_nodes)
            row[f"ms_{order}"] = round(float(np.mean(times)), 3)
            row[f"nodes_{order}"] = round(float(np.mean(nodes)))
        rows.append(row)
        print(row)
    return rows


def table_3_7() -> List[dict]:
    openings = generate_openings(100, seed=1234)
    mm = {d: MinimaxAlphaBeta(depth=d).select_action for d in (1, 2, 3, 4)}
    pairs = [(f"MM{d} vs Random", mm[d], random_policy(1234)) for d in mm]
    pairs += [(f"MM{d} vs MM{d - 1}", mm[d], mm[d - 1]) for d in (2, 3, 4)]
    rows = []
    for name, agent, opponent in pairs:
        result = {1: 0, 0: 0, -1: 0}
        for a1, a2 in openings:
            for side in (1, -1):
                env = TicTacToe6x6()
                env.step(a1)
                env.step(a2)
                done, winner = False, 0
                while not done:
                    policy = agent if env.current_player == side else opponent
                    _, _, done, winner = env.step(policy(env.board, env.current_player))
                result[winner * side] += 1
        score, lo, hi = wilson_ci_95(result[1] + 0.5 * result[0], sum(result.values()))
        rows.append(
            {"match": name, "M": result[1], "S": result[0], "K": result[-1],
             "score": round(score, 4), "ci_95_lo": round(lo, 4), "ci_95_hi": round(hi, 4)}
        )
        print(rows[-1])
    return rows


def dqn_policy(net: ConvDQNNumPy, mode: str) -> Policy:
    def act(board: np.ndarray, player: int) -> int:
        return apply_tactical_overlay(board, player, net.forward(encode_state(board, player))[0], mode)

    return act


def table_3_8(checkpoint: str) -> List[dict]:
    data = np.load(checkpoint)
    net = ConvDQNNumPy()
    net.set_weights({k: data[k] for k in data.files})

    # Posisi giliran DQN dari pertandingan melawan Random dan MM1-MM4
    pool: List[Tuple[np.ndarray, int]] = []
    pure = dqn_policy(net, "pure")
    opponents = [random_policy(0)] + [MinimaxAlphaBeta(depth=d).select_action for d in (1, 2, 3, 4)]
    for opponent in opponents:
        for i, (a1, a2) in enumerate(generate_openings(30, seed=1234)):
            side = 1 if i % 2 == 0 else -1
            env = TicTacToe6x6()
            env.step(a1)
            env.step(a2)
            done = False
            while not done:
                player = env.current_player
                if player == side:
                    pool.append((env.board.copy(), player))
                _, _, done, _ = env.step((pure if player == side else opponent)(env.board, player))
    picks = np.random.default_rng(0).choice(len(pool), size=300, replace=False)
    positions = [pool[int(i)] for i in picks]

    agents: List[Tuple[str, Policy, MinimaxAlphaBeta | None]] = [
        ("Random", random_policy(1), None),
        ("DQN", pure, None),
        ("DQN + taktis 1", dqn_policy(net, "taktis1"), None),
        ("DQN + taktis 2", dqn_policy(net, "taktis2"), None),
    ]
    for depth in (1, 2, 3, 4):
        mm = MinimaxAlphaBeta(depth=depth)
        agents.append((f"Minimax {depth}", mm.select_action, mm))
    mm5 = MinimaxAlphaBeta(depth=5, order="eval")
    agents.append(("Minimax 5 (urut nilai)", mm5.select_action, mm5))

    rows = []
    for name, policy, mm_agent in agents:
        policy(*positions[0])  # pemanasan
        times, nodes = [], []
        for board, player in positions:
            times.append(timed_ms(policy, board, player, 1))
            if mm_agent is not None:
                nodes.append(mm_agent.last_nodes)
        rows.append(
            {"agent": name, "mean_ms": round(float(np.mean(times)), 3),
             "sd_ms": round(float(np.std(times)), 3),
             "p95_ms": round(float(np.percentile(times, 95)), 3),
             "max_ms": round(float(np.max(times)), 3),
             "nodes": round(float(np.mean(nodes))) if nodes else ""}
        )
        print(rows[-1])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Tabel 3.2, 3.7, dan 3.8 laporan")
    parser.add_argument("--tables", nargs="+", default=["3.2", "3.7", "3.8"], choices=["3.2", "3.7", "3.8"])
    parser.add_argument("--ckpt", type=str, default="results/checkpoints/T6_seed0.npz")
    parser.add_argument("--out-dir", type=str, default="results/tables")
    args = parser.parse_args()
    print(f"Backend Minimax/taktis: {backend_name()}")
    os.makedirs(args.out_dir, exist_ok=True)

    if "3.2" in args.tables:
        write_csv(os.path.join(args.out_dir, "table_3_2.csv"), table_3_2())
    if "3.7" in args.tables:
        write_csv(os.path.join(args.out_dir, "table_3_7.csv"), table_3_7())
    if "3.8" in args.tables:
        if os.path.exists(args.ckpt):
            write_csv(os.path.join(args.out_dir, "table_3_8.csv"), table_3_8(args.ckpt))
        else:
            print(f"[SKIP] Tabel 3.8: checkpoint tidak ditemukan: {args.ckpt}")


if __name__ == "__main__":
    main()
