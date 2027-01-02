"""
Evaluasi turnamen multi-seed, interval kepercayaan Wilson 95%, benchmark waktu keputusan,
serta analisis pola kekalahan (Kelas A, B1, B2) dan perbandingan mode:
  - pure    : DQN murni (argmax Q-value dengan action mask)
  - taktis1 : DQN + aturan taktis 1 langkah (menang / blokir Kelas A)
  - taktis2 : DQN + aturan taktis 2 langkah (+ hindari ancaman ganda Kelas B)

Contoh penggunaan:
  python -m evaluation.evaluate_tournament --ckpt-dir results/checkpoints \
    --regimes T3 T3+sym T3+ddqn T3+mm30 T4 T4_fixA \
    --modes pure taktis1 taktis2 \
    --opponents random mm1 mm2 mm3 mm4 \
    --seeds 0 1 2 --openings 100
"""

from __future__ import annotations
import argparse
import csv
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from core.c_backend import backend_name
from core.dqn_numpy import ConvDQNNumPy
from core.tictactoe_env import (
    MinimaxAlphaBeta,
    TicTacToe6x6,
    apply_tactical_overlay,
    classify_threat_state,
    encode_state,
    generate_openings,
    has_double_threat_reply,
    immediate_winning_moves,
    legal_mask,
)


def wilson_ci_95(score_sum: float, n: int) -> Tuple[float, float, float]:
    """
    Hitung skor = (menang + 0.5*seri)/n dan interval kepercayaan Wilson 95%.
    """
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = score_sum / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def double_threat_avoidable(board: np.ndarray, agent: int) -> bool:
    """
    True jika agen punya langkah di `board` yang langsung menang, atau yang membuat
    lawan tidak bisa menang langsung maupun membentuk ancaman ganda di giliran berikutnya.
    """
    if immediate_winning_moves(board, agent):
        return True
    b = board.copy()
    for cand in np.flatnonzero(legal_mask(b)):
        b[cand] = agent
        safe = not immediate_winning_moves(b, -agent) and not has_double_threat_reply(b, -agent)
        b[cand] = 0
        if safe:
            return True
    return False


def evaluate_pair(
    net: ConvDQNNumPy,
    opponent: str,
    mode: str,
    openings: List[Tuple[int, int]],
    seed: int = 1234,
) -> dict:
    """
    Jalankan 2 pertandingan per pembuka (agen sebagai pemain 1 dan pemain 2).
    Mengembalikan M/S/K, klasifikasi kekalahan (A, B1, B2), dan apakah B
    dapat dihindari 1 giliran sebelumnya.
    """
    rng = np.random.default_rng(seed)
    env = TicTacToe6x6()
    mm = MinimaxAlphaBeta(depth=int(opponent[2:])) if opponent.startswith("mm") else None

    wins = 0
    wins_first = 0  # kemenangan saat agen menjadi pemain pertama
    draws = 0
    losses = 0
    loss_a = 0
    loss_b1 = 0
    loss_b2 = 0
    b_avoidable = 0
    loss_lengths: List[int] = []
    decision_times_ms: List[float] = []

    for a1, a2 in openings:
        for agent_side in (1, -1):
            env.reset(first_player=1)
            env.step(a1)
            env.step(a2)
            done = False
            winner = 0
            last_agent_threat: str | None = None
            # Papan pada giliran agen yang terakhir, dan satu giliran agen sebelumnya
            last_board: np.ndarray | None = None
            prev_board: np.ndarray | None = None

            while not done:
                if env.current_player == agent_side:
                    board_before = env.board.copy()
                    threat_now = classify_threat_state(board_before, -agent_side)
                    prev_board, last_board = last_board, board_before
                    last_agent_threat = threat_now

                    t0 = time.perf_counter()
                    st = encode_state(env.board, env.current_player)
                    q = net.forward(st)[0]
                    action = apply_tactical_overlay(env.board, env.current_player, q, mode=mode)
                    decision_times_ms.append((time.perf_counter() - t0) * 1000.0)
                else:
                    if opponent == "random":
                        legal = np.flatnonzero(legal_mask(env.board))
                        action = int(rng.choice(legal))
                    else:
                        assert mm is not None
                        action = mm.select_action(env.board, env.current_player)

                _, _, done, winner = env.step(action)

            if winner == agent_side:
                wins += 1
                wins_first += agent_side == 1
            elif winner == 0:
                draws += 1
            else:
                losses += 1
                loss_lengths.append(env.moves_played)
                if last_agent_threat == "A":
                    loss_a += 1
                elif last_agent_threat == "B1":
                    loss_b1 += 1
                elif last_agent_threat == "B2":
                    loss_b2 += 1
                else:
                    # Jika sebelum langkah terakhir agen belum ada ancaman,
                    # klasifikasikan ulang sebagai A (gagal menutup ancaman yang muncul)
                    loss_a += 1

                if last_agent_threat in ("B1", "B2") and prev_board is not None:
                    if double_threat_avoidable(prev_board, agent_side):
                        b_avoidable += 1

    total = wins + draws + losses
    score_sum = wins + 0.5 * draws
    score, ci_lo, ci_hi = wilson_ci_95(score_sum, total)
    return {
        "wins": wins,
        "wins_first": wins_first,
        "loss_len_sum": sum(loss_lengths),
        "draws": draws,
        "losses": losses,
        "total": total,
        "score": score,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "loss_A": loss_a,
        "loss_B1": loss_b1,
        "loss_B2": loss_b2,
        "b_avoidable": b_avoidable,
        "avg_loss_len": float(np.mean(loss_lengths)) if loss_lengths else 0.0,
        "avg_ms": float(np.mean(decision_times_ms)) if decision_times_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Turnamen Evaluasi Multi-Seed Tic-Tac-Toe 6x6")
    parser.add_argument("--ckpt-dir", type=str, default="results/checkpoints")
    parser.add_argument("--regimes", nargs="+", default=["T3", "T4", "T4_fixA"])
    parser.add_argument("--modes", nargs="+", default=["pure", "taktis1", "taktis2"])
    parser.add_argument("--opponents", nargs="+", default=["random", "mm1", "mm2", "mm3", "mm4"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--openings", type=int, default=100)
    parser.add_argument("--out-csv", type=str, default="results/tables/tournament_summary.csv")
    args = parser.parse_args()
    print(f"Backend Minimax/taktis: {backend_name()}")

    openings = generate_openings(args.openings, seed=1234)
    rows: List[dict] = []

    for r_name in args.regimes:
        for mode in args.modes:
            for opp in args.opponents:
                agg = {
                    "wins": 0, "draws": 0, "losses": 0, "total": 0,
                    "loss_A": 0, "loss_B1": 0, "loss_B2": 0, "b_avoidable": 0,
                    "wins_first": 0, "loss_len_sum": 0,
                }
                seed_scores: List[float] = []
                ms_list: List[float] = []
                for s in args.seeds:
                    ckpt = os.path.join(args.ckpt_dir, f"{r_name}_seed{s}.npz")
                    if not os.path.exists(ckpt):
                        print(f"[SKIP] Checkpoint tidak ditemukan: {ckpt}")
                        continue
                    data = np.load(ckpt)
                    net = ConvDQNNumPy(seed=s)
                    net.set_weights({k: data[k] for k in data.files})
                    res = evaluate_pair(net, opp, mode, openings, seed=1234 + s)
                    seed_scores.append(res["score"])
                    ms_list.append(res["avg_ms"])
                    for k in agg:
                        agg[k] += res[k]

                if agg["total"] == 0:
                    continue
                score, ci_lo, ci_hi = wilson_ci_95(agg["wins"] + 0.5 * agg["draws"], agg["total"])
                row = {
                    "regime": r_name,
                    "mode": mode,
                    "opponent": opp,
                    "M": agg["wins"],
                    "S": agg["draws"],
                    "K": agg["losses"],
                    "total": agg["total"],
                    "score": round(score, 4),
                    "ci_95_lo": round(ci_lo, 4),
                    "ci_95_hi": round(ci_hi, 4),
                    "sd_seed": round(float(np.std(seed_scores)), 4),
                    "loss_A": agg["loss_A"],
                    "loss_B1": agg["loss_B1"],
                    "loss_B2": agg["loss_B2"],
                    "b_avoidable": agg["b_avoidable"],
                    "wins_first": agg["wins_first"],
                    "avg_loss_len": (
                        round(agg["loss_len_sum"] / agg["losses"], 2) if agg["losses"] else ""
                    ),
                    "avg_ms": round(float(np.mean(ms_list)), 4),
                }
                rows.append(row)
                print(
                    f"{r_name:8s} | {mode:7s} | vs {opp:6s} | "
                    f"M/S/K={row['M']}/{row['S']}/{row['K']} | "
                    f"skor={row['score']:.3f} [{row['ci_95_lo']:.3f}; {row['ci_95_hi']:.3f}] | "
                    f"A={row['loss_A']} B1={row['loss_B1']} B2={row['loss_B2']}"
                )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    if rows:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Hasil turnamen disimpan ke {args.out_csv}")


if __name__ == "__main__":
    main()