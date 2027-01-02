"""Uji Q-learning tabular. Jalankan: python -m unittest tests.test_qlearning -v"""

import random
import unittest

from training import qlearning_tabular as ql
from core.tictactoe_env import WINDOWS_54


def nilai_penuh(game, board, player, memo):
    """Minimax tanpa pemangkasan, sebagai pembanding PerfectMinimax."""
    kunci = ql.make_state(board, player)
    if kunci not in memo:
        nilai = []
        for a in game.legal(board):
            board[a] = player
            if game.wins_at(board, a, player):
                nilai.append(99)
            else:
                lanjut = nilai_penuh(game, board, -player, memo)
                nilai.append(0 if lanjut == 0 else -(abs(lanjut) - 1) * (1 if lanjut > 0 else -1))
            board[a] = 0
        memo[kunci] = max(nilai) if nilai else 0
    return memo[kunci]


class TestAturan(unittest.TestCase):
    def test_jendela(self):
        self.assertEqual(len(ql.Game(3, 3).windows), 8)
        self.assertEqual(len(ql.Game(4, 3).windows), 24)
        self.assertEqual(
            {frozenset(w) for w in ql.Game(6, 4).windows}, {frozenset(w) for w in WINDOWS_54}
        )


class TestMinimaxSempurna(unittest.TestCase):
    def test_sama_dengan_minimax_penuh_3x3(self):
        game = ql.Game(3, 3)
        sempurna = ql.PerfectMinimax(game, random.Random(0))
        memo = {}
        nilai_penuh(game, [0] * 9, 1, memo)
        for state, nilai in memo.items():
            self.assertEqual(sempurna.value(list(state), 1), nilai, state)

    def test_nilai_awal(self):
        # 3x3 seri; 4x4 dengan k=3 dimenangkan pemain pertama
        for n, tanda in ((3, 0), (4, 1)):
            game = ql.Game(n, 3)
            sempurna = ql.PerfectMinimax(game, random.Random(0))
            nilai = sempurna.value([0] * game.cells, 1)
            self.assertEqual((nilai > 0) - (nilai < 0), tanda)


class TestPelatihan(unittest.TestCase):
    def test_reproduksibel_dan_belajar(self):
        game = ql.Game(3, 3)
        q1, _ = ql.train(game, 5000, 0.0, seed=0)
        q2, _ = ql.train(game, 5000, 0.0, seed=0)
        self.assertEqual(q1, q2)
        rng = random.Random(0)
        rand = ql.random_policy(game, rng)
        skor = ql.evaluate(game, lambda b, p: ql.greedy_action(game, q1, b, p, rng), rand, 500)
        self.assertGreater(skor, 0.8)
        self.assertTrue(all(-1.0 <= v <= 1.0 for aksi in q1.values() for v in aksi.values()))


if __name__ == "__main__":
    unittest.main()
