"""Uji kurikulum ancaman T5/T6. Jalankan: python -m unittest tests.test_kurikulum -v"""

import unittest
from dataclasses import replace

import numpy as np

from core.tictactoe_env import TicTacToe6x6, immediate_winning_moves, synthetic_threat_board
from training.train_ablation import REGIMES


class TestPosisiSintetis(unittest.TestCase):
    def test_tepat_satu_ancaman_dan_bisa_diblokir(self):
        rng = np.random.default_rng(0)
        jumlah_tanda_agen = set()
        for i in range(1000):
            agen = 1 if i % 2 else -1
            b = synthetic_threat_board(rng, agen)
            menang = immediate_winning_moves(b, -agen)
            self.assertEqual(len(menang), 1)
            self.assertEqual(int(np.sum(b == -agen)), 3)
            self.assertEqual(immediate_winning_moves(b, agen), [])
            jumlah_tanda_agen.add(int(np.sum(b == agen)))
            b[menang[0]] = agen
            self.assertEqual(immediate_winning_moves(b, -agen), [])
        self.assertEqual(jumlah_tanda_agen, {0, 1, 2})

    def test_env_lanjut_dari_posisi(self):
        b = synthetic_threat_board(np.random.default_rng(1), 1)
        petak = immediate_winning_moves(b, -1)[0]
        env = TicTacToe6x6()
        env.set_position(b, -1)
        self.assertEqual(env.moves_played, int(np.count_nonzero(b)))
        _, _, selesai, pemenang = env.step(petak)
        self.assertTrue(selesai)
        self.assertEqual(pemenang, -1)


class TestRezim(unittest.TestCase):
    def test_t5_t6_hanya_menambah_kurikulum_pada_l3(self):
        for nama, p in (("T5", 0.25), ("T6", 0.5)):
            self.assertEqual(REGIMES[nama], replace(REGIMES["T4-mm30"], name=nama, threat_prob=p))


if __name__ == "__main__":
    unittest.main()
