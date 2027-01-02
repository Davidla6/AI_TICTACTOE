"""Uji klasifikasi pola kekalahan. Jalankan: python -m unittest tests.test_klasifikasi -v"""

import unittest

import numpy as np

from evaluation import evaluate_tournament as ev
from core.tictactoe_env import classify_threat_state

AGEN, LAWAN = 1, -1


def papan(*baris: str) -> np.ndarray:
    """'O' = lawan, 'X' = agen, '.' = kosong."""
    nilai = {"O": LAWAN, "X": AGEN, ".": 0}
    return np.array([nilai[c] for c in "".join(baris)], dtype=np.int8)


class TestKelasAncaman(unittest.TestCase):
    def test_tiga_terbuka_adalah_b1(self):
        b = papan("......", ".OOO..", "......", "......", "......", "......")
        self.assertEqual(classify_threat_state(b, LAWAN), "B1")

    def test_satu_petak_menang_adalah_a(self):
        b = papan("......", "XOOO..", "......", "......", "......", "......")
        self.assertEqual(classify_threat_state(b, LAWAN), "A")

    def test_petak_bersebelahan_dari_dua_garis_adalah_b2(self):
        # Dua kolom sejajar: petak menang (3,0) dan (3,1) bersebelahan, garisnya berbeda.
        b = papan("OO....", "OO....", "OO....", "......", "......", "......")
        self.assertEqual(classify_threat_state(b, LAWAN), "B2")


class TestDapatDihindari(unittest.TestCase):
    def test_dua_terbuka_dapat_dihindari(self):
        b = papan("......", "......", "..OO..", "......", "......", "......")
        self.assertTrue(ev.double_threat_avoidable(b, AGEN))

    def test_tiga_terbuka_sudah_terlambat(self):
        b = papan("......", "......", ".OOO..", "......", "......", "......")
        self.assertFalse(ev.double_threat_avoidable(b, AGEN))

    def test_agen_bisa_menang_langsung(self):
        b = papan("XXX...", "......", ".OOO..", "......", "......", "......")
        self.assertTrue(ev.double_threat_avoidable(b, AGEN))


if __name__ == "__main__":
    unittest.main()
