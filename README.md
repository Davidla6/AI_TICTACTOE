# Tic-Tac-Toe 6×6 (k=4) — Proyek Akhir Kecerdasan Buatan (Revisi Progres 3)

Proyek ini membandingkan agen **Minimax Alpha-Beta** dan **Deep Q-Network (DQN) berbasis NumPy** pada permainan Tic-Tac-Toe papan **6×6** dengan syarat menang **4 berturut-turut** (`k = 4`, tepat 54 jendela kemenangan).

Kode ini mencakup seluruh revisi dari dosen pengampu (Progres 3 → Final Proyek):

1. **Eksperimen ablasi terpisah untuk komponen T4** (`T3+sym`, `T3+ddqn`, `T3+mm30`, `T4`, dan *leave-one-out* `T4-sym`, `T4-ddqn`, `T4-mm30`).

2. **Perbaikan regresi blokir 1 langkah / Kelas A** (`T4_fixA` dengan *reward shaping* dan *oversampling* transisi Kelas A).

3. **Perbandingan transparan DQN murni vs lapisan taktis** (`--modes pure taktis1 taktis2`) serta **demo bermain interaktif (`play_game.py`)**.

## 1. Struktur Folder

Jalankan semua perintah dari folder utama proyek (folder yang berisi `README.md`):

| File | Fungsi | 
| ----- | ----- | 
| `core/tictactoe_env.py` | Environment 6×6 (k=4), 54 jendela kemenangan, augmentasi simetri 8 arah (D4), Minimax alpha-beta (*center-first*, maks kedalaman 4), lapisan taktis 1/2 langkah, dan klasifikasi kekalahan (`A`, `B1`, `B2`). | 
| `core/dqn_numpy.py` | Model CNN-DQN NumPy (`Conv 3×3 (16) → ReLU → FC 128 → ReLU → FC 36`, tepat **78.804 parameter**), Adam, Huber loss, replay buffer `50.000`, Double DQN, dan uji gradien numerik. | 
| `training/train_ablation.py` | Pelatihan multi-seed dan eksperimen ablasi T3/T4/T4_fixA dengan *opponent pool*. | 
| `evaluation/evaluate_tournament.py` | Evaluasi turnamen multi-seed (set pembuka tetap, Wilson CI 95%), benchmark waktu keputusan (ms), dan tabel klasifikasi kekalahan (`A`, `B1`, `B2`, `b_avoidable`). | 
| `play_game.py` | Game GUI interaktif berbasis `tkinter` untuk bermain langsung melawan Random, Minimax (`MM1–MM4`), atau model DQN hasil training. | 
| `core/tictactoe_c.c`, `core/c_backend.py` | Minimax dan cek taktis versi C beserta penghubungnya ke Python. Tanpa kompilasi, program memakai versi Python yang lebih lambat. | 
| `training/qlearning_tabular.py` | Q-learning tabular 3×3 dan 4×4. | 
| `evaluation/evaluate_blocking.py` | Kemampuan memblokir ancaman langsung. | 
| `evaluation/benchmark_minimax.py` | Urutan langkah Minimax, baseline Minimax, dan waktu keputusan. | 
| `tests/` | Uji otomatis: `python -m unittest` (sekitar 2 menit). | 
| `results/` | `checkpoints/` (model), `tables/` (CSV hasil), `play_history.csv`. | 
| `docs/` | Laporan proyek. | 

## 2. Prasyarat & Instalasi

### A. Pastikan Python sudah terpasang

Buka terminal (PowerShell / Command Prompt / Terminal di VS Code), lalu cek versi Python:

```
python --version

```

Jika muncul pesan `python is not recognized`, coba:

```
py --version

```

Jika belum terpasang, unduh **Python 3.10+** dari situs resmi Python dan centang **"Add python.exe to PATH"** saat instalasi. *(Untuk pengguna Windows, `tkinter` sudah otomatis ikut terpasang bersama Python.)*

### B. Install library yang dibutuhkana

Proyek ini **tidak memerlukan PyTorch, TensorFlow, atau GPU**. Cukup install NumPy:

```
pip install numpy

```

*(Opsional: jika nanti ingin membuat grafik dari CSV dengan Python, bisa install `pip install matplotlib pandas`.)*

### C. Masuk ke folder proyek

Di VS Code, cukup buka menu **File → Open Folder...** lalu pilih folder proyek (mis. `TICTACTOE`), kemudian buka terminal (**Terminal → New Terminal**).

## 3. Verifikasi Awal

Jalankan uji arsitektur dan gradien numerik CNN-DQN:

```
python -m core.dqn_numpy

```

Output yang diharapkan:

* `Total parameter CNN-DQN: 78,804`

* `Max relative gradient error` bernilai kecil (kisaran `1e-3` atau lebih kecil).

## 4. Uji Cepat (Smoke Test)

Jalankan ini terlebih dahulu untuk memastikan seluruh alur berjalan normal (hanya beberapa detik):

```
python -m training.train_ablation --regimes T3 T4 T4_fixA --episodes 100 --seeds 0 --quick --out-dir results_test/checkpoints
python -m evaluation.evaluate_tournament --ckpt-dir results_test/checkpoints --regimes T3 T4 T4_fixA --modes pure taktis1 taktis2 --opponents random mm1 --seeds 0 --openings 10 --out-csv results_test/summary.csv

```

## 5. Menjalankan Eksperimen Penuh (15.000 Episode, 3 Seed)

### Opsi A — Berurutan dalam satu terminal

```
python -m training.train_ablation --regimes T3 T3+sym T3+ddqn T3+mm30 T4 T4_fixA --episodes 15000 --seeds 0 1 2 --out-dir results/checkpoints

```

Estimasi waktu di Python murni: sekitar **4–5 menit per 1 run** (\~75–90 menit untuk 18 run). Log tercetak setiap `1.500` episode secara default (tambahkan `--eval-every 500` jika ingin melihat progres lebih sering).

### Opsi B — Paralel di beberapa terminal (lebih cepat)

Buka beberapa tab terminal di VS Code (ikon `+`), lalu jalankan masing-masing di tab berbeda:

```
python -m training.train_ablation --regimes T3 --seeds 0 1 2 --episodes 15000 --out-dir results/T3
python -m training.train_ablation --regimes T3+sym --seeds 0 1 2 --episodes 15000 --out-dir results/T3_sym
python -m training.train_ablation --regimes T3+ddqn --seeds 0 1 2 --episodes 15000 --out-dir results/T3_ddqn
python -m training.train_ablation --regimes T3+mm30 --seeds 0 1 2 --episodes 15000 --out-dir results/T3_mm30
python -m training.train_ablation --regimes T4 --seeds 0 1 2 --episodes 15000 --out-dir results/T4
python -m training.train_ablation --regimes T4_fixA --seeds 0 1 2 --episodes 15000 --out-dir results/T4_fixA

```

Memakai subfolder terpisah mencegah `train_summary.json` dan `learning_curves.csv` saling menimpa. Setelah selesai, salin seluruh file `*.npz` dari subfolder tersebut ke `results/checkpoints/` sebelum menjalankan evaluasi.

*(Opsional)* Jika ingin menjalankan ablasi *leave-one-out* juga, gunakan rezim: `T4-sym`, `T4-ddqn`, `T4-mm30`.

## 6. Menjalankan Evaluasi Turnamen Multi-Seed

Setelah file `.npz` terkumpul di `results/checkpoints/`, jalankan turnamen resmi (100 pembuka × 2 sisi = 200 pertandingan/lawan/seed, atau **600 pertandingan total** untuk 3 seed):

```
python -m evaluation.evaluate_tournament --ckpt-dir results/checkpoints --regimes T3 T3+sym T3+ddqn T3+mm30 T4 T4_fixA --modes pure taktis1 taktis2 --opponents random mm1 mm2 mm3 mm4 --seeds 0 1 2 --openings 100 --out-csv results/tables/tournament_summary.csv

```

## 7. Bermain Langsung (GUI Game)

Untuk mencoba bermain Tic-Tac-Toe 6×6 melawan AI secara langsung:

```
python play_game.py

```

* Pilih lawan: **Random**, **Minimax MM1–MM4**, atau model **DQN** (`*.npz` yang ditemukan di `results/checkpoints/`).

* Pilih mode DQN: `pure`, `taktis1`, atau `taktis2`.

* Klik **Refresh** jika ada model `.npz` baru yang baru selesai dilatih.

## 8. Lokasi File Hasil

| Lokasi | Isi | 
| ----- | ----- | 
| `results/checkpoints/*.npz` | Bobot model DQN hasil training (dipakai evaluasi & `play_game.py`). | 
| `results/checkpoints/train_summary.json` | Waktu latih, jumlah update, ukuran *opponent pool*, dan skor validasi akhir. | 
| `results/checkpoints/learning_curves.csv` | Data kurva belajar (`episode` vs `val_vs_random`) per rezim & seed. | 
| `results/tables/tournament_summary.csv` | Skor turnamen `M/S/K`, Wilson CI 95%, simpangan baku antar-seed, `avg_ms`, `loss_A`, `loss_B1`, `loss_B2`, dan `b_avoidable`. | 
| `results_test/` | Output sementara uji cepat (*smoke test*), aman dihapus. | 

## 9. Pemecahan Masalah Umum

* **`python` tidak dikenali**: ganti `python` menjadi `py` di setiap perintah.

* **Tanda merah pada `tictactoe_c.c` di VS Code (`stdint.h` / `stdlib.h` not found)**: hanya peringatan IntelliSense ekstensi C/C++ karena compiler C belum terkonfigurasi di Windows. Tidak memengaruhi skrip Python; aman diabaikan atau dihapus sementara.

* **Terminal terlihat diam saat training**: secara default log baru tercetak setiap `1.500` episode. Gunakan `--eval-every 500` untuk melihat progres lebih sering.

* **Model DQN tidak muncul di `play_game.py`**: pastikan file `*.npz` berada di `results/checkpoints/`, lalu klik tombol **Refresh**.

* **Opsional kompilasi C (jika MinGW/GCC terpasang)**:

  * Semua OS: `python -m core.c_backend`