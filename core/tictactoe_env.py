"""
Environment Tic-Tac-Toe 6x6 (k=4), Minimax Alpha-Beta (54 jendela 4 petak),
augmentasi simetri 8 arah (D4), lapisan taktis 1/2 langkah, dan klasifikasi
pola kekalahan (A, B1, B2).

Disesuaikan persis dengan spesifikasi Progres 3 Proyek Akhir AI:
- Papan 6x6, menang 4 berturut-turut (k=4) -> tepat 54 jendela kemenangan.
- Evaluasi non-terminal Minimax: bobot (1, 10, 100) untuk 1/2/3 tanda tak terblokir
  + bonus 4 petak tengah; nilai terminal +/-(100_000 - depth).
- Urutan langkah alpha-beta: tengah dulu (center-first), kedalaman maks 4.
"""

from __future__ import annotations
import ctypes

import numpy as np
from typing import List, Optional, Tuple

from core import c_backend

BOARD_SIZE = 6
WIN_K = 4
NUM_ACTIONS = BOARD_SIZE * BOARD_SIZE
TERMINAL_SCORE = 100_000

CENTER_CELLS = [(2, 2), (2, 3), (3, 2), (3, 3)]
CENTER_INDICES = {r * BOARD_SIZE + c for r, c in CENTER_CELLS}


def _build_windows() -> List[Tuple[int, int, int, int]]:
    """Bangun tepat 54 jendela 4 petak (18 horiz + 18 vert + 18 diag)."""
    windows: List[Tuple[int, int, int, int]] = []
    # Horizontal (6 * 3 = 18)
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE - WIN_K + 1):
            windows.append(tuple(r * BOARD_SIZE + (c + i) for i in range(WIN_K)))
    # Vertical (6 * 3 = 18)
    for r in range(BOARD_SIZE - WIN_K + 1):
        for c in range(BOARD_SIZE):
            windows.append(tuple((r + i) * BOARD_SIZE + c for i in range(WIN_K)))
    # Diagonal turun-kanan (3 * 3 = 9)
    for r in range(BOARD_SIZE - WIN_K + 1):
        for c in range(BOARD_SIZE - WIN_K + 1):
            windows.append(tuple((r + i) * BOARD_SIZE + (c + i) for i in range(WIN_K)))
    # Diagonal naik-kanan (3 * 3 = 9)
    for r in range(WIN_K - 1, BOARD_SIZE):
        for c in range(BOARD_SIZE - WIN_K + 1):
            windows.append(tuple((r - i) * BOARD_SIZE + (c + i) for i in range(WIN_K)))
    assert len(windows) == 54, f"Harus 54 jendela, ditemukan {len(windows)}"
    return windows


WINDOWS_54: List[Tuple[int, int, int, int]] = _build_windows()
WINDOWS_BY_CELL: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(NUM_ACTIONS)]
for _w in WINDOWS_54:
    for _idx in _w:
        WINDOWS_BY_CELL[_idx].append(_w)


def _build_center_first_order() -> List[int]:
    """Urutkan 36 petak dari yang paling dekat ke pusat papan (2.5, 2.5)."""
    cells = list(range(NUM_ACTIONS))
    cells.sort(
        key=lambda a: (
            (a // BOARD_SIZE - 2.5) ** 2 + (a % BOARD_SIZE - 2.5) ** 2,
            a,
        )
    )
    return cells


CENTER_FIRST_ORDER: List[int] = _build_center_first_order()


def _build_d4_action_maps() -> List[np.ndarray]:
    """8 pemetaan indeks aksi untuk simetri dihedral D4 (4 rotasi x 2 flip)."""
    base = np.arange(NUM_ACTIONS, dtype=np.int32).reshape(BOARD_SIZE, BOARD_SIZE)
    maps: List[np.ndarray] = []
    for k in range(4):
        rot = np.rot90(base, k)
        maps.append(rot.reshape(-1).copy())
        maps.append(np.fliplr(rot).reshape(-1).copy())
    return maps


D4_MAPS: List[np.ndarray] = _build_d4_action_maps()


def encode_state(board: np.ndarray, current_player: int) -> np.ndarray:
    """
    Representasi state 2 kanal (2, 6, 6) float32:
      - Kanal 0: petak milik current_player
      - Kanal 1: petak milik lawan (-current_player)
    """
    b2d = board.reshape(BOARD_SIZE, BOARD_SIZE)
    state = np.empty((2, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    state[0] = (b2d == current_player).astype(np.float32)
    state[1] = (b2d == -current_player).astype(np.float32)
    return state


def legal_mask(board: np.ndarray) -> np.ndarray:
    """Boolean mask ukuran (36,): True jika petak kosong/legal."""
    return board == 0


def augment_transition_d4(
    state: np.ndarray,
    action: int,
    next_state: np.ndarray,
    next_mask: np.ndarray,
) -> List[Tuple[np.ndarray, int, np.ndarray, np.ndarray]]:
    """
    Augmentasi simetri 8 arah untuk (s, a, s', next_mask).
    Mengembalikan tepat 8 pasangan simetris.
    """
    results = []
    for k in range(4):
        for flip in (False, True):
            s_t = np.rot90(state, k, axes=(1, 2))
            ns_t = np.rot90(next_state, k, axes=(1, 2))
            nm_2d = np.rot90(next_mask.reshape(BOARD_SIZE, BOARD_SIZE), k)

            a_grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
            a_grid[action // BOARD_SIZE, action % BOARD_SIZE] = 1
            a_grid = np.rot90(a_grid, k)

            if flip:
                s_t = s_t[:, :, ::-1]
                ns_t = ns_t[:, :, ::-1]
                nm_2d = nm_2d[:, ::-1]
                a_grid = a_grid[:, ::-1]

            a_t = int(np.argmax(a_grid))
            results.append(
                (
                    np.ascontiguousarray(s_t, dtype=np.float32),
                    a_t,
                    np.ascontiguousarray(ns_t, dtype=np.float32),
                    np.ascontiguousarray(nm_2d.reshape(-1), dtype=bool),
                )
            )
    return results


class TicTacToe6x6:
    """Environment permainan Tic-Tac-Toe 6x6 dengan syarat menang 4 berurutan."""

    def __init__(self) -> None:
        self.board = np.zeros(NUM_ACTIONS, dtype=np.int8)
        self.current_player = 1
        self.moves_played = 0
        self.winner: Optional[int] = None  # 1, -1, 0 (seri), atau None (berjalan)

    def reset(self, first_player: int = 1) -> np.ndarray:
        self.board.fill(0)
        self.current_player = first_player
        self.moves_played = 0
        self.winner = None
        return encode_state(self.board, self.current_player)

    def set_position(self, board: np.ndarray, current_player: int) -> None:
        """Mulai dari posisi tertentu yang belum selesai (dipakai kurikulum ancaman)."""
        self.board[:] = board
        self.current_player = current_player
        self.moves_played = int(np.count_nonzero(board))
        self.winner = None

    def copy(self) -> "TicTacToe6x6":
        env = TicTacToe6x6()
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.moves_played = self.moves_played
        env.winner = self.winner
        return env

    def legal_actions(self) -> List[int]:
        return [a for a in CENTER_FIRST_ORDER if self.board[a] == 0]

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, int]:
        """
        Jalankan satu langkah untuk self.current_player.
        Reward selalu dari sudut pandang pemain yang baru melangkah:
          +1 jika menang, 0 jika seri atau belum selesai.
        Mengembalikan (next_state_dari_perspektif_pemain_berikutnya, reward, done, winner).
        """
        if self.board[action] != 0:
            raise ValueError(f"Aksi ilegal: petak {action} sudah terisi.")

        player = self.current_player
        self.board[action] = player
        self.moves_played += 1

        # Cek menang hanya pada jendela yang memuat aksi terakhir (cepat)
        won = False
        for w in WINDOWS_BY_CELL[action]:
            if (
                self.board[w[0]] == player
                and self.board[w[1]] == player
                and self.board[w[2]] == player
                and self.board[w[3]] == player
            ):
                won = True
                break

        if won:
            self.winner = player
            self.current_player = -player
            return encode_state(self.board, self.current_player), 1.0, True, player

        if self.moves_played >= NUM_ACTIONS:
            self.winner = 0
            self.current_player = -player
            return encode_state(self.board, self.current_player), 0.0, True, 0

        self.current_player = -player
        return encode_state(self.board, self.current_player), 0.0, False, 0


# ---------------------------------------------------------------------------
# Fungsi Evaluasi & Minimax Alpha-Beta (sesuai Progres 3 §3.1 & §3.2)
# ---------------------------------------------------------------------------

def evaluate_board(board: np.ndarray, player: int) -> int:
    """
    E(s) = skor 54 jendela 4 petak (bobot 1, 10, 100 untuk 1, 2, 3 tanda)
           dikurangi skor lawan, ditambah bonus 4 petak tengah (+3 per tanda).
    """
    if c_backend.lib is not None:
        return c_backend.lib.evaluate_board_c(board, player)
    score = 0
    opp = -player
    b = board
    for w0, w1, w2, w3 in WINDOWS_54:
        p_cnt = 0
        o_cnt = 0
        for idx in (w0, w1, w2, w3):
            v = b[idx]
            if v == player:
                p_cnt += 1
            elif v == opp:
                o_cnt += 1
        if p_cnt > 0 and o_cnt == 0:
            if p_cnt == 1:
                score += 1
            elif p_cnt == 2:
                score += 10
            elif p_cnt == 3:
                score += 100
        elif o_cnt > 0 and p_cnt == 0:
            if o_cnt == 1:
                score -= 1
            elif o_cnt == 2:
                score -= 10
            elif o_cnt == 3:
                score -= 100

    for idx in CENTER_INDICES:
        if b[idx] == player:
            score += 3
        elif b[idx] == opp:
            score -= 3
    return score


def _check_win_at(board: np.ndarray, action: int, player: int) -> bool:
    for w0, w1, w2, w3 in WINDOWS_BY_CELL[action]:
        if (
            board[w0] == player
            and board[w1] == player
            and board[w2] == player
            and board[w3] == player
        ):
            return True
    return False


class MinimaxAlphaBeta:
    """
    Agen Minimax alpha-beta dengan batas kedalaman. Urutan langkah (`order`):
    'none' (indeks petak), 'center' (tengah dulu, konfigurasi final), 'eval' (urut nilai).
    """

    ORDERS = ("none", "center", "eval")

    def __init__(
        self, depth: int = 2, noise: float = 0.0, seed: int = 0, order: str = "center"
    ) -> None:
        self.order = self.ORDERS.index(order)
        self.depth = depth
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.last_nodes = 0

    def _ordered_moves(self, board: np.ndarray, turn: int) -> List[int]:
        if self.order == 0:
            return [a for a in range(NUM_ACTIONS) if board[a] == 0]
        moves = [a for a in CENTER_FIRST_ORDER if board[a] == 0]
        if self.order == 2:
            keys = {}
            for a in moves:
                board[a] = turn
                win = _check_win_at(board, a, turn)
                keys[a] = TERMINAL_SCORE if win else evaluate_board(board, turn)
                board[a] = 0
            moves.sort(key=lambda a: -keys[a])
        return moves

    def _alphabeta(
        self,
        board: np.ndarray,
        depth: int,
        alpha: int,
        beta: int,
        maximizing: bool,
        root_player: int,
        moves_played: int,
    ) -> int:
        self.last_nodes += 1
        if depth == 0 or moves_played >= NUM_ACTIONS:
            return evaluate_board(board, root_player)

        turn = root_player if maximizing else -root_player
        best = -10_000_000 if maximizing else 10_000_000

        for a in self._ordered_moves(board, turn):
            board[a] = turn
            if _check_win_at(board, a, turn):
                val = (
                    (TERMINAL_SCORE - (self.depth - depth + 1))
                    if maximizing
                    else -(TERMINAL_SCORE - (self.depth - depth + 1))
                )
            else:
                val = self._alphabeta(
                    board, depth - 1, alpha, beta, not maximizing, root_player, moves_played + 1
                )
            board[a] = 0

            if maximizing:
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
            else:
                if val < best:
                    best = val
                if best < beta:
                    beta = best
            if beta <= alpha:
                break
        return best

    def select_action(self, board: np.ndarray, player: int) -> int:
        self.last_nodes = 0
        legal = [a for a in CENTER_FIRST_ORDER if board[a] == 0]
        if not legal:
            raise ValueError("Tidak ada langkah legal.")

        # Noise untuk lawan latih T3 (mis. noise=0.10)
        if self.noise > 0.0 and self.rng.random() < self.noise:
            return int(self.rng.choice(legal))

        b = board.copy()
        if c_backend.lib is not None:
            nodes = ctypes.c_longlong(0)
            action = c_backend.lib.minimax_best_move(
                b, player, self.depth, self.order, ctypes.byref(nodes)
            )
            self.last_nodes = nodes.value
            return action

        moves_played = int(np.count_nonzero(b))
        best_val = -10_000_000
        best_action = legal[0]
        alpha = -10_000_000
        beta = 10_000_000

        for a in self._ordered_moves(b, player):
            b[a] = player
            if _check_win_at(b, a, player):
                val = TERMINAL_SCORE - 1
            else:
                val = self._alphabeta(
                    b, self.depth - 1, alpha, beta, False, player, moves_played + 1
                )
            b[a] = 0
            if val > best_val:
                best_val = val
                best_action = a
            if best_val > alpha:
                alpha = best_val
        return best_action


# ---------------------------------------------------------------------------
# Detektor Taktis (Kelas A / B1 / B2) & Lapisan Aturan 1-Langkah / 2-Langkah
# ---------------------------------------------------------------------------

def immediate_winning_moves(board: np.ndarray, player: int) -> List[int]:
    """Semua petak kosong yang langsung memberi kemenangan 4-berurutan untuk player."""
    if c_backend.lib is not None:
        out = np.empty(NUM_ACTIONS, dtype=np.int32)
        count = c_backend.lib.winning_moves_c(board, player, out)
        return out[:count].tolist()
    wins: List[int] = []
    for a in CENTER_FIRST_ORDER:
        if board[a] != 0:
            continue
        board[a] = player
        is_win = _check_win_at(board, a, player)
        board[a] = 0
        if is_win:
            wins.append(a)
    return wins


def synthetic_threat_board(rng: np.random.Generator, agent: int) -> np.ndarray:
    """
    Posisi sintetis kurikulum ancaman (T5/T6), giliran `agent`: lawan punya 3 tanda
    dalam satu jendela 4 petak dan tepat satu petak kemenangan langsung, ditambah
    0-2 tanda acak milik agen.
    """
    while True:
        board = np.zeros(NUM_ACTIONS, dtype=np.int8)
        window = WINDOWS_54[int(rng.integers(len(WINDOWS_54)))]
        gap = int(rng.integers(WIN_K))
        for i, cell in enumerate(window):
            if i != gap:
                board[cell] = -agent
        extra = int(rng.integers(3))
        board[rng.choice(np.flatnonzero(board == 0), size=extra, replace=False)] = agent
        # Tolak tiga terbuka (dua petak menang) dan ancaman yang sudah terblokir
        if len(immediate_winning_moves(board, -agent)) == 1:
            return board


def is_open_three_threat(board: np.ndarray, opp: int, opp_wins: List[int]) -> bool:
    """
    True (B1) jika >= 2 petak kemenangan lawan berada pada satu garis lurus
    (mis. tiga terbuka: _XXX_ -> dua ujung sama-sama menang).
    """
    if len(opp_wins) < 2:
        return False
    # Jendela ancaman: 3 tanda lawan + 1 petak kosong (petak kemenangan)
    threats = []
    for w in WINDOWS_54:
        empty = [idx for idx in w if board[idx] == 0]
        if len(empty) == 1 and all(board[idx] == opp for idx in w if idx != empty[0]):
            threats.append((set(w), empty[0]))
    # Pada papan 6x6, dua jendela berbagi >= 2 petak hanya jika segaris
    for i, (w1, e1) in enumerate(threats):
        for w2, e2 in threats[i + 1 :]:
            if e1 != e2 and len(w1 & w2) >= 2:
                return True
    return False


def classify_threat_state(board: np.ndarray, opp: int) -> Optional[str]:
    """
    Klasifikasi ancaman saat giliran agen (sebelum langkah terakhir agen):
      - 'A'  : lawan punya tepat 1 petak kemenangan langsung
      - 'B1' : lawan punya >=2 petak kemenangan sejajar satu garis (tiga terbuka)
      - 'B2' : lawan punya >=2 petak kemenangan dari dua garis berbeda
      - None : belum ada ancaman menang 1 langkah dari lawan
    """
    opp_wins = immediate_winning_moves(board, opp)
    if len(opp_wins) == 0:
        return None
    if len(opp_wins) == 1:
        return "A"
    if is_open_three_threat(board, opp, opp_wins):
        return "B1"
    return "B2"


def has_double_threat_reply(board: np.ndarray, opp: int) -> bool:
    """True jika lawan dapat membentuk >=2 petak kemenangan hanya dengan 1 langkah."""
    b = board.copy()
    if c_backend.lib is not None:
        return bool(c_backend.lib.double_threat_reply_c(b, opp))
    for a in CENTER_FIRST_ORDER:
        if b[a] != 0:
            continue
        b[a] = opp
        if len(immediate_winning_moves(b, opp)) >= 2:
            b[a] = 0
            return True
        b[a] = 0
    return False


def apply_tactical_overlay(
    board: np.ndarray,
    player: int,
    q_values: np.ndarray,
    mode: str = "pure",
) -> int:
    """
    Pilih aksi berdasarkan q_values DQN dan mode lapisan taktis:
      - 'pure'    : argmax Q-value pada petak legal (DQN murni)
      - 'taktis1' : menang 1 langkah jika bisa, blokir 1 langkah lawan (Kelas A),
                    selain itu pilih DQN
      - 'taktis2' : taktis1 + hindari langkah yang membiarkan lawan membentuk
                    ancaman ganda (Kelas B) pada giliran berikutnya
    """
    mask = legal_mask(board)
    masked_q = np.where(mask, q_values, -1e9)
    dqn_action = int(np.argmax(masked_q))

    if mode == "pure":
        return dqn_action

    # 1) Menang langsung 1 langkah
    my_wins = immediate_winning_moves(board, player)
    if my_wins:
        return my_wins[0]

    # 2) Blokir ancaman menang langsung lawan (Kelas A)
    opp = -player
    opp_wins = immediate_winning_moves(board, opp)
    if opp_wins:
        return opp_wins[0]

    if mode == "taktis1":
        return dqn_action

    if mode == "taktis2":
        # Urutkan kandidat dari Q tertinggi ke terendah
        ranked = [int(a) for a in np.argsort(-masked_q) if mask[a]]
        b = board.copy()
        for a in ranked:
            b[a] = player
            # Hindari langkah yang memberi lawan peluang menang langsung atau ancaman ganda
            creates_double = has_double_threat_reply(b, opp)
            b[a] = 0
            if not creates_double:
                return a
        return dqn_action

    raise ValueError(f"Mode taktis tidak dikenal: {mode}")


def generate_openings(num_openings: int, seed: int) -> List[Tuple[int, int]]:
    """
    Bangkitkan posisi pembuka tetap (2 langkah acak berbeda) sesuai Progres 3:
    - Set uji: num_openings=100, seed=1234
    - Set validasi: num_openings=50, seed=999
    """
    rng = np.random.default_rng(seed)
    openings: List[Tuple[int, int]] = []
    seen = set()
    while len(openings) < num_openings:
        a1, a2 = rng.choice(NUM_ACTIONS, size=2, replace=False)
        pair = (int(a1), int(a2))
        if pair not in seen:
            seen.add(pair)
            openings.append(pair)
    return openings