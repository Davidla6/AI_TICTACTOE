"""
Q-learning tabular pada papan kecil (laporan §3.3):
- 3x3 (k=3, 20.000 episode) dan 4x4 (k=3, 60.000 episode).
- Lawan latih: 50% Random + 50% salinan diri, atau varian 30% Minimax kedalaman 2
  (sisanya dibagi rata Random dan salinan diri).
- Uji (greedy, bergantian jalan pertama): melawan Random dan Minimax sempurna.
- Pertumbuhan state 6x6 (k=4) dari permainan acak: alasan tabel tidak dapat dipakai.

State = papan dari sudut pandang pemain yang melangkah (1 = milik sendiri, -1 = lawan).
Reward: +1 menang, -1 kalah, 0 seri atau langkah antara.

Jalankan:
  python -m training.qlearning_tabular
Hasil: results/tables/qlearning_summary.csv, qlearning_curve.csv, state_growth_6x6.csv
"""

from __future__ import annotations
import argparse
import csv
import itertools
import operator
import os
import random
import statistics
import time
from typing import Callable, Dict, List, Optional, Tuple

State = Tuple[int, ...]
QTable = Dict[State, Dict[int, float]]
Policy = Callable[[List[int], int], int]

ALPHA = 0.3
GAMMA = 0.99
EPS_START, EPS_END = 1.0, 0.05  # turun eksponensial hingga 50% episode, sama seperti DQN
COPY_SYNC_EVERY = 1000
COPY_EPS = 0.1


class Game:
    """Aturan papan n x n dengan syarat menang k berurutan. Papan = list 0/1/-1."""

    def __init__(self, n: int, k: int) -> None:
        self.n, self.k, self.cells = n, k, n * n
        self.windows: List[Tuple[int, ...]] = []
        for r in range(n):
            for c in range(n):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    if 0 <= r + (k - 1) * dr < n and 0 <= c + (k - 1) * dc < n:
                        self.windows.append(tuple((r + i * dr) * n + c + i * dc for i in range(k)))
        self.by_cell = [[w for w in self.windows if a in w] for a in range(self.cells)]

    def legal(self, board: List[int]) -> List[int]:
        return [a for a in range(self.cells) if board[a] == 0]

    def wins_at(self, board: List[int], action: int, player: int) -> bool:
        return any(all(board[i] == player for i in w) for w in self.by_cell[action])

    def winning_moves(self, board: List[int], player: int) -> List[int]:
        return [
            a
            for a in self.legal(board)
            if any(all(i == a or board[i] == player for i in w) for w in self.by_cell[a])
        ]


def make_state(board: List[int], player: int) -> State:
    return tuple(board) if player == 1 else tuple(-v for v in board)


def random_policy(game: Game, rng: random.Random) -> Policy:
    return lambda board, player: rng.choice(game.legal(board))


def greedy_action(game: Game, q: QTable, board: List[int], player: int, rng: random.Random) -> int:
    """Aksi dengan Q tertinggi; aksi yang belum pernah dicoba bernilai 0, seri diacak."""
    legal = game.legal(board)
    values = q.get(make_state(board, player), {})
    best = max(values.get(a, 0.0) for a in legal)
    return rng.choice([a for a in legal if values.get(a, 0.0) == best])


class DepthMinimax:
    """Minimax kedalaman terbatas; evaluasi 10^(tanda-1) per jendela tak terblokir."""

    def __init__(self, game: Game, depth: int, rng: random.Random) -> None:
        self.game, self.depth, self.rng = game, depth, rng
        self.best_moves: Dict[State, List[int]] = {}
        self.getters = [operator.itemgetter(*w) for w in game.windows]
        # Skor tiap kemungkinan isi jendela dari sudut pandang pemain 1
        self.window_score: Dict[State, int] = {}
        for cells in itertools.product((0, 1, -1), repeat=game.k):
            own, opp = cells.count(1), cells.count(-1)
            self.window_score[cells] = (
                10 ** (own - 1) if own and not opp else -(10 ** (opp - 1)) if opp and not own else 0
            )

    def _evaluate(self, board: List[int], player: int) -> float:
        return player * sum(self.window_score[get(board)] for get in self.getters)

    def _negamax(self, board: List[int], player: int, depth: int) -> float:
        legal = self.game.legal(board)
        if not legal:
            return 0
        if depth == 0:
            return self._evaluate(board, player)
        return max(self._value(board, a, player, depth) for a in legal)

    def _value(self, board: List[int], action: int, player: int, depth: int) -> float:
        board[action] = player
        if self.game.wins_at(board, action, player):
            value: float = 100_000 + depth
        else:
            value = -self._negamax(board, -player, depth - 1)
        board[action] = 0
        return value

    def __call__(self, board: List[int], player: int) -> int:
        key = make_state(board, player)
        if key not in self.best_moves:
            values = {a: self._value(board, a, player, self.depth) for a in self.game.legal(board)}
            best = max(values.values())
            self.best_moves[key] = [a for a, v in values.items() if v == best]
        return self.rng.choice(self.best_moves[key])


class PerfectMinimax:
    """
    Minimax penuh dengan memo; langkah setara dipilih acak. Menang secepat mungkin dan
    menunda kekalahan selama mungkin, sehingga tetap melawan di posisi yang sudah kalah.
    """

    WIN = 100

    def __init__(self, game: Game, rng: random.Random) -> None:
        self.game, self.rng = game, rng
        self.memo: Dict[State, int] = {}

    def value(self, board: List[int], player: int) -> int:
        """Nilai untuk `player` yang akan melangkah: +(WIN - n) menang atau -(WIN - n) kalah dalam n langkah, 0 seri."""
        key = make_state(board, player)
        if key in self.memo:
            return self.memo[key]
        moves = self._relevant_moves(board, player)
        result = max((self._after(board, a, player) for a in moves), default=0)
        self.memo[key] = result
        return result

    def _relevant_moves(self, board: List[int], player: int) -> List[int]:
        # Menang langsung bila bisa; jika lawan mengancam, langkah selain blokir pasti kalah
        return (
            self.game.winning_moves(board, player)
            or self.game.winning_moves(board, -player)
            or self.game.legal(board)
        )

    def _after(self, board: List[int], action: int, player: int) -> int:
        board[action] = player
        if self.game.wins_at(board, action, player):
            result = self.WIN - 1
        else:
            later = self.value(board, -player)
            # Satu langkah lebih jauh dari akhir permainan
            result = 0 if later == 0 else (1 - later if later > 0 else -1 - later)
        board[action] = 0
        return result

    def __call__(self, board: List[int], player: int) -> int:
        values = {a: self._after(board, a, player) for a in self._relevant_moves(board, player)}
        best = max(values.values())
        return self.rng.choice([a for a, v in values.items() if v == best])


def play(game: Game, first: Policy, second: Policy) -> int:
    """Kembalikan 1 jika pemain pertama menang, -1 jika kedua, 0 jika seri."""
    board = [0] * game.cells
    player = 1
    for _ in range(game.cells):
        action = (first if player == 1 else second)(board, player)
        board[action] = player
        if game.wins_at(board, action, player):
            return player
        player = -player
    return 0


def evaluate(game: Game, agent: Policy, opponent: Policy, games: int) -> float:
    """Skor = (menang + 0,5 x seri) / total, bergantian jalan pertama."""
    score = 0.0
    for g in range(games):
        result = play(game, agent, opponent) if g % 2 == 0 else -play(game, opponent, agent)
        score += (result + 1) / 2
    return score / games


def train(
    game: Game,
    episodes: int,
    minimax_prob: float,
    seed: int,
    on_checkpoint: Optional[Callable[[int, QTable], None]] = None,
    checkpoint_every: int = 0,
) -> Tuple[QTable, float]:
    """Latih satu tabel Q. Mengembalikan tabel dan waktu latih murni (detik)."""
    rng = random.Random(seed)
    q: QTable = {}
    copy: QTable = {}
    rand = random_policy(game, rng)
    minimax = DepthMinimax(game, 2, rng)

    def copy_policy(board: List[int], player: int) -> int:
        if rng.random() < COPY_EPS:
            return rand(board, player)
        return greedy_action(game, copy, board, player, rng)

    half = max(1, episodes // 2)
    seconds = 0.0
    start = time.perf_counter()
    for ep in range(1, episodes + 1):
        eps = EPS_START * (EPS_END / EPS_START) ** min(1.0, (ep - 1) / half)
        u = rng.random()
        if u < minimax_prob:
            opponent: Policy = minimax
        else:
            opponent = rand if rng.random() < 0.5 else copy_policy

        board = [0] * game.cells
        agent = 1 if ep % 2 else -1
        player = 1
        pending: Optional[Tuple[State, int]] = None

        def update(reward: float, future: float) -> None:
            assert pending is not None
            state, action = pending
            old = q[state].get(action, 0.0)
            q[state][action] = old + ALPHA * (reward + GAMMA * future - old)

        for move in range(game.cells):
            if player == agent:
                state = make_state(board, agent)
                values = q.setdefault(state, {})
                if pending is not None:
                    update(0.0, max(values.get(a, 0.0) for a in game.legal(board)))
                if rng.random() < eps:
                    action = rand(board, agent)
                else:
                    action = greedy_action(game, q, board, agent, rng)
                pending = (state, action)
            else:
                action = opponent(board, player)
            board[action] = player
            if game.wins_at(board, action, player):
                if pending is not None:
                    update(1.0 if player == agent else -1.0, 0.0)
                break
            if move == game.cells - 1 and pending is not None:
                update(0.0, 0.0)
            player = -player

        if ep % COPY_SYNC_EVERY == 0:
            copy = {s: dict(v) for s, v in q.items()}
        if on_checkpoint and checkpoint_every and ep % checkpoint_every == 0:
            seconds += time.perf_counter() - start
            on_checkpoint(ep, q)
            start = time.perf_counter()
    return q, seconds + time.perf_counter() - start


def state_growth(games: int, seed: int, every: int = 1000) -> List[dict]:
    """State 6x6 (k=4) yang dikunjungi pada permainan acak: total dan unik."""
    game = Game(6, 4)
    rng = random.Random(seed)
    seen = set()
    visited = 0
    rows = []
    for g in range(1, games + 1):
        board = [0] * game.cells
        player = 1
        for _ in range(game.cells):
            seen.add(make_state(board, player))
            visited += 1
            action = rng.choice(game.legal(board))
            board[action] = player
            if game.wins_at(board, action, player):
                break
            player = -player
        if g % every == 0:
            rows.append(
                {"games": g, "visited": visited, "unique": len(seen),
                 "unique_ratio": round(len(seen) / visited, 4)}
            )
    return rows


def write_csv(path: str, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Q-learning tabular 3x3 dan 4x4")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes-3x3", type=int, default=20_000)
    parser.add_argument("--episodes-4x4", type=int, default=60_000)
    parser.add_argument("--eval-games", type=int, default=1000)
    parser.add_argument("--growth-games", type=int, default=20_000)
    parser.add_argument("--out-dir", type=str, default="results/tables")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    summary, curve = [], []
    for n, episodes in ((3, args.episodes_3x3), (4, args.episodes_4x4)):
        game = Game(n, 3)
        eval_rng = random.Random(1234)
        perfect = PerfectMinimax(game, eval_rng)
        rand = random_policy(game, eval_rng)
        for minimax_prob in (0.0, 0.3):
            results = []
            for seed in args.seeds:
                def record(ep: int, q: QTable) -> None:
                    policy: Policy = lambda b, p: greedy_action(game, q, b, p, eval_rng)
                    curve.append(
                        {"board": f"{n}x{n}", "minimax_prob": minimax_prob, "seed": seed,
                         "episode": ep, "states": len(q),
                         "vs_random": evaluate(game, policy, rand, 200)}
                    )

                q, seconds = train(game, episodes, minimax_prob, seed, record, max(1, episodes // 10))
                agent: Policy = lambda b, p: greedy_action(game, q, b, p, eval_rng)
                results.append(
                    (len(q), evaluate(game, agent, rand, args.eval_games),
                     evaluate(game, agent, perfect, args.eval_games), seconds)
                )
            states, vs_random, vs_perfect, secs = zip(*results)
            row = {
                "board": f"{n}x{n}", "minimax_prob": minimax_prob, "episodes": episodes,
                "seeds": len(results), "states_mean": round(statistics.mean(states)),
                "vs_random": round(statistics.mean(vs_random), 4),
                "vs_random_sd": round(statistics.pstdev(vs_random), 4),
                "vs_perfect": round(statistics.mean(vs_perfect), 4),
                "vs_perfect_sd": round(statistics.pstdev(vs_perfect), 4),
                "train_seconds": round(statistics.mean(secs), 1),
            }
            summary.append(row)
            print(row)

    growth = state_growth(args.growth_games, seed=0, every=max(1, args.growth_games // 20))
    print("6x6 acak:", growth[-1])
    write_csv(os.path.join(args.out_dir, "qlearning_summary.csv"), summary)
    write_csv(os.path.join(args.out_dir, "qlearning_curve.csv"), curve)
    write_csv(os.path.join(args.out_dir, "state_growth_6x6.csv"), growth)
    print(f"Hasil disimpan di {args.out_dir}/")


if __name__ == "__main__":
    main()
