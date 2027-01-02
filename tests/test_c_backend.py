"""Uji bahwa versi C dan Python identik. Jalankan: python -m unittest tests.test_c_backend -v"""

import unittest
from unittest import mock

import numpy as np

from core import c_backend
from core import tictactoe_env as env


def posisi_acak(jumlah: int, seed: int = 0):
    """Papan acak 0-20 tanda tanpa pemenang."""
    rng = np.random.default_rng(seed)
    hasil = []
    while len(hasil) < jumlah:
        b = np.zeros(36, dtype=np.int8)
        n = int(rng.integers(0, 21))
        petak = rng.permutation(36)[:n]
        b[petak[::2]] = 1
        b[petak[1::2]] = -1
        if not any(abs(int(sum(b[i] for i in w))) == 4 for w in env.WINDOWS_54):
            hasil.append(b)
    return hasil


@unittest.skipIf(c_backend.lib is None, "library C belum dikompilasi: python -m core.c_backend")
class TestCSamaDenganPython(unittest.TestCase):
    def bandingkan(self, fungsi, papan):
        for b in papan:
            for pemain in (1, -1):
                asli = b.copy()
                hasil_c = fungsi(b, pemain)
                np.testing.assert_array_equal(b, asli, "papan berubah oleh C")
                with mock.patch.object(c_backend, "lib", None):
                    hasil_py = fungsi(b, pemain)
                self.assertEqual(hasil_c, hasil_py, f"pemain={pemain} papan={b.tolist()}")

    def test_evaluasi(self):
        self.bandingkan(env.evaluate_board, posisi_acak(300))

    def test_petak_menang(self):
        self.bandingkan(env.immediate_winning_moves, posisi_acak(300))

    def test_ancaman_ganda(self):
        self.bandingkan(env.has_double_threat_reply, posisi_acak(200))

    def test_minimax_langkah_dan_simpul(self):
        for depth, jumlah in ((1, 100), (2, 60), (3, 15), (4, 4)):
            def pilih(b, pemain):
                mm = env.MinimaxAlphaBeta(depth=depth)
                return mm.select_action(b, pemain), mm.last_nodes

            with self.subTest(depth=depth):
                self.bandingkan(pilih, posisi_acak(jumlah, seed=depth))

    def test_urutan_langkah(self):
        for order in env.MinimaxAlphaBeta.ORDERS:
            def pilih(b, pemain):
                mm = env.MinimaxAlphaBeta(depth=3, order=order)
                return mm.select_action(b, pemain), mm.last_nodes

            with self.subTest(order=order):
                self.bandingkan(pilih, posisi_acak(5, seed=7))


if __name__ == "__main__":
    unittest.main()
