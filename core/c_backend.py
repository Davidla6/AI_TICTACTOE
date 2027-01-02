"""
Penghubung Python ke tictactoe_c.c lewat ctypes.

Kompilasi (butuh gcc di PATH, cukup sekali dan setiap kali tictactoe_c.c berubah):
  python -m core.c_backend

Jika library belum dikompilasi, `lib` bernilai None dan tictactoe_env.py memakai
versi Python yang hasilnya sama tetapi jauh lebih lambat.
"""

from __future__ import annotations
import ctypes
import os
import shutil
import subprocess
import sys
from typing import Optional

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(_DIR, "tictactoe_c.c")
LIBRARY = os.path.join(_DIR, "libtictactoe.dll" if os.name == "nt" else "libtictactoe.so")

API_VERSION = 1  # harus sama dengan api_version() di tictactoe_c.c


def _load() -> Optional[ctypes.CDLL]:
    if not os.path.exists(LIBRARY):
        return None
    board_t = np.ctypeslib.ndpointer(dtype=np.int8, ndim=1, shape=(36,), flags="C_CONTIGUOUS")
    moves_t = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, shape=(36,), flags="C_CONTIGUOUS")
    try:
        lib = ctypes.CDLL(LIBRARY)
        if lib.api_version() != API_VERSION:
            raise OSError("versi library tidak cocok, jalankan: python -m core.c_backend")
        lib.minimax_best_move.argtypes = [
            board_t, ctypes.c_int8, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)
        ]
        lib.minimax_best_move.restype = ctypes.c_int
        lib.evaluate_board_c.argtypes = [board_t, ctypes.c_int8]
        lib.evaluate_board_c.restype = ctypes.c_int
        lib.winning_moves_c.argtypes = [board_t, ctypes.c_int8, moves_t]
        lib.winning_moves_c.restype = ctypes.c_int
        lib.double_threat_reply_c.argtypes = [board_t, ctypes.c_int8]
        lib.double_threat_reply_c.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        print(f"[PERINGATAN] {LIBRARY} gagal dimuat, memakai Python: {exc}", file=sys.stderr)
        return None
    return lib


# Saat mengompilasi, jangan muat DLL lama: Windows mengunci DLL yang sedang dipakai
lib = None if __name__ == "__main__" else _load()


def backend_name() -> str:
    return "C" if lib is not None else "Python (lambat; kompilasi dengan: python -m core.c_backend)"


def build() -> None:
    gcc = shutil.which("gcc")
    if gcc is None:
        sys.exit("gcc tidak ditemukan di PATH. Program tetap jalan memakai versi Python.")
    cmd = [gcc, "-O3", "-shared", SOURCE, "-o", LIBRARY]
    if os.name != "nt":
        cmd.insert(3, "-fPIC")
    subprocess.run(cmd, check=True)
    if _load() is None:
        sys.exit("Kompilasi selesai, tetapi library tidak dapat dimuat.")
    print(f"Berhasil: {LIBRARY}")


if __name__ == "__main__":
    build()
