"""
Skrip pelatihan dan eksperimen ablasi T4 (menjawab revisi dosen Progres 3):
1. Memisahkan setiap komponen T4 secara independen:
   - T3          : Opponent pool dasar (40% pool, 30% salinan, 20% Random, 10% MM1-2 noise 10%)
   - T3+sym      : T3 + augmentasi simetri 8 arah (D4)
   - T3+ddqn     : T3 + Double DQN
   - T3+mm30     : T3 + lawan Minimax 30% (tanpa Random)
   - T4          : Gabungan ketiga komponen (40% pool, 30% salinan, 30% MM1-2 + sym + ddqn)
   - T4-sym      : Leave-one-out tanpa augmentasi simetri
   - T4-ddqn     : Leave-one-out tanpa Double DQN
   - T4-mm30     : Leave-one-out memakai komposisi T3 (20% Random, 10% MM1-2 noise 10%)
2. Perbaikan regresi blokir 1 langkah / Kelas A di sisi pelatihan (opsional):
   - T4_fixA     : T4 + penalti reward shaping saat agen melewatkan blokir 1 langkah (Kelas A)
                   + oversampling transisi blokir Kelas A ke replay buffer.
   Catatan: Reward shaping dilabeli terpisah agar perbandingan DQN murni (sparse reward)
   tetap transparan dan adil.
3. Kurikulum ancaman (Kelas A) di atas konfigurasi L3 = T4-mm30:
   - T5 (p=0.25), T6 (p=0.50): dengan peluang p, episode dimulai dari posisi sintetis
     di mana lawan punya tepat satu petak menang, dan lawan pada episode itu selalu
     menyelesaikan kemenangan jika bisa. Reward tetap +1/-1/0 dan agen tetap DQN
     murni saat bermain.

Contoh penggunaan:
  python -m training.train_ablation --regimes T3 T3+sym T3+ddqn T3+mm30 T4 T4_fixA --episodes 15000 --seeds 0 1 2
  python -m training.train_ablation --regimes T3 T4 T4_fixA --episodes 200 --seeds 0 --quick
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.c_backend import backend_name
from core.dqn_numpy import ConvDQNNumPy, ReplayBuffer, compute_dqn_targets
from core.tictactoe_env import (
    MinimaxAlphaBeta,
    NUM_ACTIONS,
    TicTacToe6x6,
    apply_tactical_overlay,
    augment_transition_d4,
    encode_state,
    generate_openings,
    immediate_winning_moves,
    legal_mask,
    synthetic_threat_board,
)


@dataclass
class RegimeConfig:
    name: str
    pool_prob: float
    latest_prob: float
    random_prob: float
    minimax_prob: float
    minimax_noise: float
    use_symmetry: bool
    use_double_dqn: bool
    use_pool: bool
    # Perbaikan Kelas A di sisi training (reward shaping + oversampling)
    class_a_penalty: float = 0.0
    class_a_oversample: int = 1
    win_immediate_bonus: float = 0.0
    # Kurikulum ancaman: peluang episode dimulai dari posisi sintetis
    threat_prob: float = 0.0


REGIMES: Dict[str, RegimeConfig] = {
    "T1": RegimeConfig("T1", 0.0, 0.0, 1.0, 0.0, 0.0, False, False, False),
    "T2": RegimeConfig("T2", 0.0, 1.0, 0.0, 0.0, 0.0, False, False, False),
    "T3": RegimeConfig("T3", 0.40, 0.30, 0.20, 0.10, 0.10, False, False, True),
    # Ablasi komponen tunggal (add-one dari T3)
    "T3+sym": RegimeConfig("T3+sym", 0.40, 0.30, 0.20, 0.10, 0.10, True, False, True),
    "T3+ddqn": RegimeConfig("T3+ddqn", 0.40, 0.30, 0.20, 0.10, 0.10, False, True, True),
    "T3+mm30": RegimeConfig("T3+mm30", 0.40, 0.30, 0.00, 0.30, 0.00, False, False, True),
    # T4 penuh
    "T4": RegimeConfig("T4", 0.40, 0.30, 0.00, 0.30, 0.00, True, True, True),
    # Ablasi leave-one-out dari T4
    "T4-sym": RegimeConfig("T4-sym", 0.40, 0.30, 0.00, 0.30, 0.00, False, True, True),
    "T4-ddqn": RegimeConfig("T4-ddqn", 0.40, 0.30, 0.00, 0.30, 0.00, True, False, True),
    "T4-mm30": RegimeConfig("T4-mm30", 0.40, 0.30, 0.20, 0.10, 0.10, True, True, True),
    # Kurikulum ancaman di atas L3 (T4-mm30)
    "T5": RegimeConfig("T5", 0.40, 0.30, 0.20, 0.10, 0.10, True, True, True, threat_prob=0.25),
    "T6": RegimeConfig("T6", 0.40, 0.30, 0.20, 0.10, 0.10, True, True, True, threat_prob=0.50),
    # Perbaikan regresi blokir 1 langkah (Kelas A) di sisi pelatihan
    "T4_fixA": RegimeConfig(
        "T4_fixA",
        pool_prob=0.40,
        latest_prob=0.30,
        random_prob=0.00,
        minimax_prob=0.30,
        minimax_noise=0.00,
        use_symmetry=True,
        use_double_dqn=True,
        use_pool=True,
        class_a_penalty=-0.25,
        class_a_oversample=3,
        win_immediate_bonus=0.05,
    ),
}


def epsilon_schedule(episode: int, total_episodes: int, eps_start: float = 1.0, eps_end: float = 0.05) -> float:
    """Peluruhan eksponensial 1.0 -> 0.05 hingga 50% episode."""
    half = max(1, total_episodes // 2)
    if episode >= half:
        return eps_end
    ratio = episode / float(half)
    return float(eps_start * ((eps_end / eps_start) ** ratio))


def select_dqn_action(net: ConvDQNNumPy, board: np.ndarray, player: int, eps: float, rng: np.random.Generator) -> int:
    mask = legal_mask(board)
    legal = np.flatnonzero(mask)
    if eps > 0.0 and rng.random() < eps:
        return int(rng.choice(legal))
    state = encode_state(board, player)
    q = net.forward(state)[0]
    masked_q = np.where(mask, q, -1e9)
    return int(np.argmax(masked_q))


def eval_vs_random(
    net: ConvDQNNumPy,
    openings: List[Tuple[int, int]],
    rng_seed: int = 999,
    tactical_mode: str = "pure",
) -> float:
    """Evaluasi agen melawan Random pada set validasi tetap (2 sisi per pembuka)."""
    rng = np.random.default_rng(rng_seed)
    env = TicTacToe6x6()
    score_sum = 0.0
    total = 0

    for a1, a2 in openings:
        for agent_side in (1, -1):
            env.reset(first_player=1)
            env.step(a1)
            env.step(a2)
            done = False
            while not done:
                if env.current_player == agent_side:
                    st = encode_state(env.board, env.current_player)
                    q = net.forward(st)[0]
                    action = apply_tactical_overlay(env.board, env.current_player, q, mode=tactical_mode)
                else:
                    legal = np.flatnonzero(legal_mask(env.board))
                    action = int(rng.choice(legal))
                _, _, done, winner = env.step(action)
            if winner == agent_side:
                score_sum += 1.0
            elif winner == 0:
                score_sum += 0.5
            total += 1
    return score_sum / float(total)


def head_to_head_score(
    cand_net: ConvDQNNumPy,
    ref_net: ConvDQNNumPy,
    openings: List[Tuple[int, int]],
) -> float:
    """Uji kelayakan masuk opponent pool: skor >= 0.55 dalam 50 pertandingan (25 pembuka x 2)."""
    env = TicTacToe6x6()
    score_sum = 0.0
    total = 0
    for a1, a2 in openings:
        for cand_side in (1, -1):
            env.reset(first_player=1)
            env.step(a1)
            env.step(a2)
            done = False
            while not done:
                st = encode_state(env.board, env.current_player)
                if env.current_player == cand_side:
                    q = cand_net.forward(st)[0]
                else:
                    q = ref_net.forward(st)[0]
                mask = legal_mask(env.board)
                action = int(np.argmax(np.where(mask, q, -1e9)))
                _, _, done, winner = env.step(action)
            if winner == cand_side:
                score_sum += 1.0
            elif winner == 0:
                score_sum += 0.5
            total += 1
    return score_sum / float(total)


def _store_transition(
    buffer: ReplayBuffer,
    state: np.ndarray,
    action: int,
    reward: float,
    next_state: np.ndarray,
    next_mask: np.ndarray,
    done: bool,
    use_symmetry: bool,
    repeat: int = 1,
) -> None:
    if use_symmetry:
        aug = augment_transition_d4(state, action, next_state, next_mask)
        for _ in range(repeat):
            for s_t, a_t, ns_t, nm_t in aug:
                buffer.push(s_t, a_t, reward, ns_t, nm_t, done)
    else:
        for _ in range(repeat):
            buffer.push(state, action, reward, next_state, next_mask, done)


def train_one_run(
    cfg: RegimeConfig,
    seed: int,
    episodes: int,
    out_dir: str,
    eval_every: int = 1500,
    batch_size: int = 64,
    buffer_capacity: int = 50_000,
    lr: float = 0.001,
    gamma: float = 0.99,
    update_every: int = 4,
    target_sync_every: int = 500,
    latest_sync_every: int = 250,
    pool_eval_games: int = 50,
) -> dict:
    rng = np.random.default_rng(seed)
    online = ConvDQNNumPy(seed=seed)
    target = ConvDQNNumPy(seed=seed)
    target.copy_from(online)

    latest_copy = ConvDQNNumPy(seed=seed)
    latest_copy.copy_from(online)
    pool: List[dict] = [online.get_weights()] if cfg.use_pool else []

    opp_net = ConvDQNNumPy(seed=seed + 1000)
    buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)
    mm1 = MinimaxAlphaBeta(depth=1, noise=cfg.minimax_noise, seed=seed + 10)
    mm2 = MinimaxAlphaBeta(depth=2, noise=cfg.minimax_noise, seed=seed + 20)

    val_openings = generate_openings(50, seed=999)
    pool_openings = generate_openings(max(1, pool_eval_games // 2), seed=777 + seed)

    env = TicTacToe6x6()
    agent_steps = 0
    updates = 0
    class_a_misses = 0
    curve: List[Tuple[int, float]] = []

    t0 = time.perf_counter()
    eval_sec = 0.0  # evaluasi berkala tidak dihitung sebagai waktu latih

    for ep in range(1, episodes + 1):
        first_player = 1 if (ep % 2 == 1) else -1
        agent_side = 1 if (ep % 2 == 1) else -1
        env.reset(first_player=first_player)
        eps = epsilon_schedule(ep - 1, episodes)

        # Pilih lawan episode ini
        u = rng.random()
        if cfg.use_pool and u < cfg.pool_prob:
            opp_kind = "pool"
            chosen_w = pool[int(rng.integers(0, len(pool)))]
            opp_net.set_weights(chosen_w)
        elif u < cfg.pool_prob + cfg.latest_prob:
            opp_kind = "latest"
        elif u < cfg.pool_prob + cfg.latest_prob + cfg.random_prob:
            opp_kind = "random"
        else:
            opp_kind = "mm1" if rng.random() < 0.5 else "mm2"

        # Rezim tanpa kurikulum tidak mengambil angka acak di sini, sehingga hasilnya tidak berubah
        threat_episode = cfg.threat_prob > 0.0 and rng.random() < cfg.threat_prob
        if threat_episode:
            env.set_position(synthetic_threat_board(rng, agent_side), agent_side)

        pending_agent: Optional[Tuple[np.ndarray, int, float, int]] = None  # (s, a, shaping, repeat)
        done = False

        while not done:
            cur_player = env.current_player
            if cur_player == agent_side:
                s = encode_state(env.board, cur_player)
                # Deteksi ancaman blokir 1 langkah (Kelas A) sebelum agen melangkah
                opp_wins = immediate_winning_moves(env.board, -cur_player)
                my_wins = immediate_winning_moves(env.board, cur_player)
                action = select_dqn_action(online, env.board, cur_player, eps, rng)

                shaping = 0.0
                repeat = 1
                if cfg.class_a_penalty != 0.0 and len(opp_wins) >= 1 and len(my_wins) == 0:
                    if action not in opp_wins:
                        shaping += cfg.class_a_penalty
                        class_a_misses += 1
                        repeat = cfg.class_a_oversample
                if cfg.win_immediate_bonus != 0.0 and action in my_wins:
                    shaping += cfg.win_immediate_bonus

                ns, r, done, _ = env.step(action)
                agent_steps += 1

                if done:
                    # Agen langsung menang atau seri
                    _store_transition(
                        buffer,
                        s,
                        action,
                        r + shaping,
                        ns,
                        legal_mask(env.board),
                        True,
                        cfg.use_symmetry,
                        repeat=repeat,
                    )
                    pending_agent = None
                else:
                    pending_agent = (s, action, shaping, repeat)
            else:
                # Giliran lawan
                finishing = immediate_winning_moves(env.board, cur_player) if threat_episode else []
                if finishing:
                    opp_action = finishing[0]
                elif opp_kind == "random":
                    legal = np.flatnonzero(legal_mask(env.board))
                    opp_action = int(rng.choice(legal))
                elif opp_kind == "latest":
                    opp_action = select_dqn_action(latest_copy, env.board, cur_player, 0.1, rng)
                elif opp_kind == "pool":
                    opp_action = select_dqn_action(opp_net, env.board, cur_player, 0.05, rng)
                elif opp_kind == "mm1":
                    opp_action = mm1.select_action(env.board, cur_player)
                else:
                    opp_action = mm2.select_action(env.board, cur_player)

                ns_after_opp, r_opp, done, _ = env.step(opp_action)

                if pending_agent is not None:
                    s_prev, a_prev, shaping_prev, rep_prev = pending_agent
                    # Jika lawan menang -> reward agen -1.0; jika seri atau lanjut -> 0.0
                    r_agent = (-1.0 if r_opp > 0.0 else 0.0) + shaping_prev
                    _store_transition(
                        buffer,
                        s_prev,
                        a_prev,
                        r_agent,
                        ns_after_opp,
                        legal_mask(env.board),
                        done,
                        cfg.use_symmetry,
                        repeat=rep_prev,
                    )
                    pending_agent = None

            # Update DQN setiap `update_every` langkah agen
            if cur_player == agent_side and agent_steps % update_every == 0 and buffer.size >= batch_size:
                bs, ba, br, bns, bnm, bd = buffer.sample(batch_size)
                targets = compute_dqn_targets(
                    online,
                    target,
                    br,
                    bns,
                    bnm,
                    bd,
                    gamma=gamma,
                    double_dqn=cfg.use_double_dqn,
                    zero_sum_negate=False,  # Transisi sudah dari perspektif agen setelah lawan melangkah
                )
                q_pred, ctx = online.forward(bs, cache=True)
                _, grads = online.backward_huber(q_pred, ba, targets, ctx, delta=1.0)
                online.adam_step(grads, lr=lr)
                updates += 1

                if updates % target_sync_every == 0:
                    target.copy_from(online)

        if ep % latest_sync_every == 0:
            latest_copy.copy_from(online)

        if ep % eval_every == 0 or ep == episodes:
            t_eval = time.perf_counter()
            val_score = eval_vs_random(online, val_openings, rng_seed=999, tactical_mode="pure")
            curve.append((ep, val_score))

            if cfg.use_pool:
                ref = ConvDQNNumPy(seed=seed)
                ref.set_weights(pool[-1])
                win_rate_pool = head_to_head_score(online, ref, pool_openings)
                if win_rate_pool >= 0.55:
                    pool.append(online.get_weights())

            print(
                f"[{cfg.name} | seed={seed}] ep={ep:5d}/{episodes} "
                f"val_vs_rand={val_score:.3f} pool={len(pool)} upd={updates} "
                f"classA_miss={class_a_misses}"
            )
            eval_sec += time.perf_counter() - t_eval

    train_sec = time.perf_counter() - t0 - eval_sec
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, f"{cfg.name}_seed{seed}.npz")
    np.savez(ckpt_path, **online.get_weights())

    return {
        "regime": cfg.name,
        "seed": seed,
        "episodes": episodes,
        "train_seconds": round(train_sec, 2),
        "updates": updates,
        "agent_steps": agent_steps,
        "pool_size": len(pool),
        "final_val_vs_random": round(curve[-1][1], 4),
        "class_a_misses_train": class_a_misses,
        "curve": curve,
        "checkpoint": ckpt_path,
        "config": asdict(cfg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Training & Ablasi T4 Tic-Tac-Toe 6x6")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["T3", "T3+sym", "T3+ddqn", "T3+mm30", "T4", "T4_fixA"],
        choices=list(REGIMES.keys()),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=15000)
    parser.add_argument("--eval-every", type=int, default=1500)
    parser.add_argument("--out-dir", type=str, default="results/checkpoints")
    parser.add_argument("--quick", action="store_true", help="Mode smoke-test cepat")
    args = parser.parse_args()
    print(f"Backend Minimax/taktis: {backend_name()}")

    eval_every = max(50, args.episodes // 3) if args.quick else args.eval_every
    pool_games = 10 if args.quick else 50

    all_logs = []
    curve_rows = []
    for r_name in args.regimes:
        cfg = REGIMES[r_name]
        for s in args.seeds:
            res = train_one_run(
                cfg=cfg,
                seed=s,
                episodes=args.episodes,
                out_dir=args.out_dir,
                eval_every=eval_every,
                pool_eval_games=pool_games,
            )
            all_logs.append(res)
            for ep, sc in res["curve"]:
                curve_rows.append({"regime": r_name, "seed": s, "episode": ep, "val_vs_random": sc})

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_logs, f, indent=2)
    with open(os.path.join(args.out_dir, "learning_curves.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["regime", "seed", "episode", "val_vs_random"])
        writer.writeheader()
        writer.writerows(curve_rows)
    print(f"Selesai. Ringkasan disimpan di {args.out_dir}/train_summary.json")


if __name__ == "__main__":
    main()