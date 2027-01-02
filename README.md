# Tic-Tac-Toe 6×6 (k = 4): Proyek Akhir Kecerdasan Buatan (Progres 4)

Proyek ini membandingkan agen **Minimax alpha-beta**, **Q-learning tabular**, dan **Deep Q-Network (DQN)** dengan self-play pada Tic-Tac-Toe papan **6×6**, menang dengan **4 berturut-turut**. DQN ditulis dengan NumPy, tanpa PyTorch dan tanpa GPU. Q-learning tabular diuji pada papan 3×3 dan 4×4, karena jumlah state 6×6 terlalu besar untuk tabel.

Laporan lengkap ada di folder `docs/`.

## Hasil utama

DQN murni, 15.000 episode, 3 seed, 600 pertandingan melawan Random dan 2.400 melawan Minimax kedalaman 1–4:

| Agen | Skor vs Random (CI 95%) | Menang vs Minimax | Gagal blokir ancaman langsung |
| --- | --- | --- | --- |
| T3 (opponent pool) | 0,641 [0,602; 0,678] | 1 | 94,2% |
| T4 (T3 + simetri + Double DQN + 30% Minimax) | 0,850 [0,819; 0,876] | 43 | 88,0% |
| T5 (kurikulum ancaman, p = 0,25) | 0,912 [0,886; 0,932] | 28 | 62,4% |
| **T6 (kurikulum ancaman, p = 0,5)** | **0,963 [0,945; 0,976]** | **168** | **51,6%** |

- Augmentasi simetri adalah komponen T4 yang paling berpengaruh.
- T6 adalah agen DQN terbaik, tetapi masih kalah 2.228 dari 2.400 pertandingan (92,8%) melawan Minimax.

## 1. Struktur folder

```
├── play_game.py                    demo GUI
├── core/
│   ├── tictactoe_env.py            aturan 6×6, Minimax, lapisan taktis, klasifikasi kekalahan
│   ├── dqn_numpy.py                jaringan DQN (78.804 parameter), Adam, replay buffer
│   ├── c_backend.py                kompilasi dan pemuatan kode C
│   └── tictactoe_c.c               Minimax dan cek taktis dalam C
├── training/
│   ├── train_ablation.py           pelatihan DQN untuk semua rezim
│   └── qlearning_tabular.py        Q-learning tabular 3×3 dan 4×4
├── evaluation/
│   ├── evaluate_tournament.py      turnamen multi-seed dan pola kekalahan
│   ├── evaluate_blocking.py        kemampuan memblokir ancaman langsung
│   ├── benchmark_minimax.py        urutan langkah, baseline Minimax, waktu keputusan
│   └── make_figures.py             grafik laporan dari hasil CSV
├── tests/                          uji otomatis
├── results/
│   ├── checkpoints/                36 model dan catatan pelatihan
│   ├── tables/                     hasil evaluasi (CSV)
│   └── figures/                    grafik laporan
└── docs/                           laporan
```

## 2. Instalasi

Jalankan semua perintah dari **folder utama proyek** (folder yang berisi `README.md`).

1. Pasang Python 3.10 atau lebih baru. Di Windows, centang "Add python.exe to PATH" saat instalasi.
2. Pasang NumPy:

   ```
   pip install numpy
   ```

3. Kompilasi kode C (disarankan, butuh `gcc`):

   ```
   python -m core.c_backend
   ```

   Tanpa langkah ini program tetap berjalan dengan hasil yang sama, tetapi Minimax jauh lebih lambat. Ulangi setiap kali `tictactoe_c.c` berubah.

4. Pastikan semuanya berfungsi:

   ```
   python -m unittest
   ```

   Semua tes harus lulus. Jika kode C belum dikompilasi, tes perbandingan C dan Python dilewati.

## 3. Bermain melawan AI

```
python play_game.py
```

- **Lawan:** Random, Minimax MM1–MM4, atau model DQN. Untuk DQN terbaik, pilih `DQN: T6_seed0`.
- **Mode DQN:** `pure` (DQN murni), `taktis1` (menang atau blokir satu langkah), `taktis2` (ditambah menghindari ancaman ganda).
- Hasil setiap permainan disimpan ke `results/play_history.csv`.

## 4. Rezim pelatihan

| Nama di kode | Nama di laporan | Isi |
| --- | --- | --- |
| `T1` | T1 | 100% lawan Random |
| `T2` | T2 | 100% salinan terkini |
| `T3` | T3 | 40% pool, 30% salinan, 20% Random, 10% Minimax kedalaman 1–2 |
| `T3+sym` | A1 | T3 + augmentasi simetri |
| `T3+ddqn` | A2 | T3 + Double DQN |
| `T3+mm30` | A3 | T3 dengan komposisi lawan T4 (30% Minimax, tanpa Random) |
| `T4-sym` | L1 | T4 tanpa augmentasi simetri |
| `T4-ddqn` | L2 | T4 tanpa Double DQN |
| `T4-mm30` | L3 | T4 dengan komposisi lawan T3 |
| `T4` | T4 | T3 + ketiga komponen |
| `T5` | T5 | L3 + kurikulum ancaman, p = 0,25 |
| `T6` | T6 | L3 + kurikulum ancaman, p = 0,5 |

`T4_fixA` (penalti reward dan pengulangan transisi Kelas A) juga tersedia di kode, tetapi tidak dilatih penuh dan tidak dipakai di laporan.

## 5. Mengulang eksperimen

Model hasil pelatihan sudah tersedia, jadi evaluasi bisa langsung dijalankan tanpa melatih ulang.

### Uji cepat

```
python -m training.train_ablation --regimes T3 T6 --episodes 100 --seeds 0 --quick --out-dir results_test/checkpoints
python -m evaluation.evaluate_tournament --ckpt-dir results_test/checkpoints --regimes T3 T6 --opponents random mm1 --seeds 0 --openings 10 --out-csv results_test/summary.csv
```

### Pelatihan DQN penuh

```
python -m training.train_ablation --regimes T1 T2 T3 T3+sym T3+ddqn T3+mm30 T4-sym T4-ddqn T4-mm30 T4 T5 T6 --seeds 0 1 2 --out-dir results_test/full
```

Satu model (15.000 episode) butuh sekitar 5–10 menit, tergantung komputer. Untuk mempercepat, jalankan beberapa rezim di terminal berbeda dengan `--out-dir` yang berbeda, supaya `train_summary.json` dan `learning_curves.csv` tidak saling menimpa.

**Perhatian:** tanpa `--out-dir`, hasil pelatihan menimpa model di `results/checkpoints/`.

### Evaluasi

| Perintah | Hasil di `results/tables/` | Bagian laporan |
| --- | --- | --- |
| `python -m evaluation.evaluate_tournament --regimes T1 T2 T3 T3+sym T3+ddqn T3+mm30 T4-sym T4-ddqn T4-mm30 T4 T5 T6` | `tournament_summary.csv` | Tabel 3.5, 3.6, 3.10–3.12, 3.14 |
| `python -m evaluation.evaluate_blocking --regimes T3 T4 T4-mm30 T5 T6` | `table_3_13.csv` | Tabel 3.13 |
| `python -m evaluation.benchmark_minimax` | `table_3_2.csv`, `table_3_7.csv`, `table_3_8.csv` | Tabel 3.2, 3.7, 3.8 |
| `python -m training.qlearning_tabular` | `qlearning_summary.csv`, `qlearning_curve.csv`, `state_growth_6x6.csv` | Tabel 3.3, Gambar 3.2 |

Grafik laporan (Gambar 3.1–3.7) dibuat dengan `python -m evaluation.make_figures`, yang membutuhkan `pip install matplotlib`. Hasilnya ada di `results/figures/`.

Catatan pelatihan untuk Tabel 3.4 dan 3.9 serta Gambar 3.3 ada di `results/checkpoints/train_summary.json` dan `learning_curves.csv`.

Dengan seed yang sama, skor turnamen dapat diulang. Angka waktu berubah menurut komputer dan bebannya, jadi tutup aplikasi lain saat mengukur.

## 6. Masalah umum

- **`python` tidak dikenali:** ganti `python` dengan `py`.
- **`ModuleNotFoundError: No module named 'core'`:** jalankan dari folder utama dengan `python -m`, misalnya `python -m training.train_ablation`, bukan `python training/train_ablation.py`.
- **Muncul "Backend Minimax/taktis: Python (lambat ...)" atau peringatan versi library:** jalankan `python -m core.c_backend`.
- **`gcc tidak ditemukan di PATH`:** pasang MinGW-w64 (misalnya lewat MSYS2) dan tambahkan folder `bin`-nya ke PATH, atau lanjutkan dengan versi Python.
- **Kompilasi gagal dengan `ld returned 5 exit status`:** DLL sedang dipakai. Tutup `play_game.py` dan pelatihan yang berjalan, lalu coba lagi.
- **Terminal diam saat pelatihan:** log muncul tiap 1.500 episode. Tambahkan `--eval-every 500` untuk lebih sering.
- **Model tidak muncul di GUI:** pastikan file `.npz` ada di `results/checkpoints/`, lalu klik **Refresh**.
