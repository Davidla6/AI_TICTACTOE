"""
Membuat Gambar 3.1-3.7 laporan dari CSV di results/ (butuh: pip install matplotlib).

Jalankan:
  python -m evaluation.make_figures
Hasil: results/figures/gambar_3_1.png ... gambar_3_7.png
"""

from __future__ import annotations
import csv
import os
from collections import defaultdict
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

TABLES = os.path.join("results", "tables")
OUT = os.path.join("results", "figures")
GRAY, BLUE, ORANGE, GREEN = "#8a94a0", "#4c78a8", "#f58518", "#54a24b"
PURPLE, RED, DARK_GREEN, DARK_RED = "#b279a2", "#e45756", "#2e7d32", "#c0392b"
LABELS = {
    "T3": "T3", "T3+sym": "A1", "T3+ddqn": "A2", "T3+mm30": "A3", "T4-sym": "L1",
    "T4-ddqn": "L2", "T4-mm30": "L3", "T4": "T4", "T5": "T5", "T6": "T6",
}


def read(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def comma(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def thousands(value: float, _pos: object = None) -> str:
    return f"{value:,.0f}".replace(",", ".")


def save(fig: plt.Figure, number: int) -> None:
    fig.tight_layout()
    path = os.path.join(OUT, f"gambar_3_{number}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Disimpan: {path}")


def error_bars(rows: List[Dict[str, str]]) -> np.ndarray:
    score = np.array([float(r["score"]) for r in rows])
    low = np.array([float(r["ci_95_lo"]) for r in rows])
    high = np.array([float(r["ci_95_hi"]) for r in rows])
    return np.array([np.maximum(score - low, 0), np.maximum(high - score, 0)])


def figure_1() -> None:
    rows = read(os.path.join(TABLES, "table_3_2.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.575))
    for ax, key in zip(axes, ("nodes", "ms")):
        for order, label, color in (
            ("none", "Tanpa urutan", GRAY), ("center", "Tengah dulu", GREEN), ("eval", "Urut nilai evaluasi", RED)
        ):
            points = [(int(r["depth"]), float(r[f"{key}_{order}"])) for r in rows if r[f"{key}_{order}"]]
            ax.plot(*zip(*points), "o-", color=color, label=label, markersize=3.5)
        ax.set_yscale("log")
        ax.set_xlabel("Kedalaman pencarian")
    axes[0].set(title="Simpul yang ditelusuri", ylabel="simpul (rata-rata)")
    axes[1].set(title="Waktu per langkah", ylabel="ms (rata-rata)")
    axes[0].legend()
    axes[1].axvline(4.5, color="black", linestyle=":", linewidth=1)
    axes[1].text(4.6, axes[1].get_ylim()[0] * 1.6, "batas\nkedalaman\nfinal = 4", fontsize=7)
    save(fig, 1)


def figure_2() -> None:
    curve = read(os.path.join(TABLES, "qlearning_curve.csv"))
    growth = read(os.path.join(TABLES, "state_growth_6x6.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.575))
    for board, color in (("3x3", BLUE), ("4x4", ORANGE)):
        scores = defaultdict(list)
        for r in curve:
            if r["board"] == board and float(r["minimax_prob"]) == 0.0:
                scores[int(r["episode"])].append(float(r["vs_random"]))
        episodes = sorted(scores)
        axes[0].plot(episodes, [np.mean(scores[e]) for e in episodes], "o-", color=color,
                     label=f"{board.replace('x', '×')} (k = 3)", markersize=3.5)
    axes[0].set(title="Q-learning tabular", xlabel="Episode", ylabel="Skor vs Random", ylim=(0.4, 1.0))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 1)))
    axes[0].xaxis.set_major_formatter(FuncFormatter(thousands))
    axes[0].set_xticks(range(0, 60_001, 20_000))
    axes[0].legend(loc="lower right")
    visited = [int(r["visited"]) for r in growth]
    axes[1].plot(visited, visited, "--", color=GRAY, label="state dikunjungi")
    axes[1].plot(visited, [int(r["unique"]) for r in growth], "-", color=RED, label="state unik")
    axes[1].set(title="Pertumbuhan state 6×6", xlabel="State dikunjungi (permainan acak)", ylabel="State")
    for axis in (axes[1].xaxis, axes[1].yaxis):
        axis.set_major_formatter(FuncFormatter(thousands))
    axes[1].set_xticks([0, 200_000, 400_000])
    axes[1].legend()
    save(fig, 2)


def figure_3() -> None:
    rows = read(os.path.join("results", "checkpoints", "learning_curves.csv"))
    fig, ax = plt.subplots(figsize=(6.5, 2.6875))
    for regime, label, color in (
        ("T1", "T1 (lawan Random)", GRAY), ("T2", "T2 (self-play murni)", BLUE),
        ("T3", "T3 (opponent pool)", ORANGE), ("T4", "T4 (T3 diperbaiki)", GREEN),
    ):
        scores = defaultdict(list)
        for r in rows:
            if r["regime"] == regime:
                scores[int(r["episode"])].append(float(r["val_vs_random"]))
        episodes = sorted(scores)
        mean = np.array([np.mean(scores[e]) for e in episodes])
        sd = np.array([np.std(scores[e]) for e in episodes])
        ax.plot(episodes, mean, "o-", color=color, label=label, markersize=3.5)
        ax.fill_between(episodes, mean - sd, mean + sd, color=color, alpha=0.15)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1)
    ax.set(xlabel="Episode pelatihan", ylabel="Skor vs Random (validasi)", ylim=(0.25, 1.0))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 1)))
    ax.xaxis.set_major_formatter(FuncFormatter(thousands))
    ax.legend(ncol=2, loc="lower right")
    save(fig, 3)


def figure_4(results: Dict[tuple, Dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), gridspec_kw={"width_ratios": [1.15, 1]})
    agents = [
        ("T1", "pure", "T1", GRAY), ("T2", "pure", "T2", BLUE), ("T3", "pure", "T3", ORANGE),
        ("T4", "pure", "T4", GREEN), ("T4", "taktis1", "T4+\ntaktis1", PURPLE), ("T4", "taktis2", "T4+\ntaktis2", RED),
    ]
    rows = [results[(a[0], a[1], "random")] for a in agents]
    scores = [float(r["score"]) for r in rows]
    bars = axes[0].bar([a[2] for a in agents], scores, color=[a[3] for a in agents], yerr=error_bars(rows), capsize=2)
    axes[0].bar_label(bars, [comma(s) for s in scores], fontsize=7, padding=1)
    axes[0].set(title="Melawan Random (600 pertandingan)", ylabel="Skor (menang + 0,5×seri)", ylim=(0, 1.12))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 1)))
    for i, (regime, mode, label, color) in enumerate(agents[2:]):
        rows = [results[(regime, mode, f"mm{d}")] for d in (1, 2, 3, 4)]
        axes[1].bar(np.arange(4) + (i - 1.5) * 0.2, [float(r["score"]) for r in rows], 0.2, color=color,
                    yerr=error_bars(rows), capsize=1.5, label=label.replace("\n", ""))
    axes[1].set_xticks(range(4), ["MM1", "MM2", "MM3", "MM4"])
    axes[1].set(title="Melawan Minimax (600 pertandingan)")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v)))
    axes[1].legend()
    save(fig, 4)


def figure_5(results: Dict[tuple, Dict[str, str]]) -> None:
    agents = [("T3", "pure", "T3"), ("T4", "pure", "T4"), ("T4", "taktis1", "T4+taktis1"), ("T4", "taktis2", "T4+taktis2")]
    fig, ax = plt.subplots(figsize=(6, 3.2625))
    left = np.zeros(4)
    totals = []
    for key, label, color in (
        ("loss_A", "A: gagal memblokir ancaman langsung", RED),
        ("loss_B1", "B1: tiga terbuka (ancaman ganda satu garis)", BLUE),
        ("loss_B2", "B2: ancaman ganda dua garis", ORANGE),
    ):
        counts = np.array([sum(int(results[(r, m, f"mm{d}")][key]) for d in (1, 2, 3, 4)) for r, m, _ in agents])
        totals = [sum(int(results[(r, m, f"mm{d}")]["K"]) for d in (1, 2, 3, 4)) for r, m, _ in agents]
        share = 100 * counts / np.array(totals)
        ax.barh([a[2] for a in agents], share, left=left, color=color, label=label)
        left += share
    for i, total in enumerate(totals):
        ax.text(101, i, f"{thousands(total)} kalah", va="center", fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel="Persentase kekalahan (melawan Minimax)", xlim=(0, 118))
    ax.set_xticks(range(0, 101, 20))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    save(fig, 5)


def figure_6(results: Dict[tuple, Dict[str, str]]) -> None:
    colors = [ORANGE, BLUE, "#72b7b2", "#9d755d", "#bab0ac", PURPLE, GREEN, DARK_GREEN, RED, DARK_RED]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), gridspec_kw={"width_ratios": [1.5, 1]})
    rows = [results[(r, "pure", "random")] for r in LABELS]
    scores = [float(r["score"]) for r in rows]
    bars = axes[0].bar(list(LABELS.values()), scores, color=colors, yerr=error_bars(rows), capsize=2)
    axes[0].bar_label(bars, [comma(s) for s in scores], fontsize=7, padding=1)
    axes[0].set(title="Ablasi dan perbaikan (600 pertandingan)", ylabel="Skor vs Random", ylim=(0.4, 1.05))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 1)))
    shown = ["T3", "T4-mm30", "T4", "T5", "T6"]
    wins = [sum(int(results[(r, "pure", f"mm{d}")]["M"]) for d in (1, 2, 3, 4)) for r in shown]
    bars = axes[1].bar([LABELS[r] for r in shown], wins, color=[colors[list(LABELS).index(r)] for r in shown])
    axes[1].bar_label(bars, fontsize=7, padding=1)
    axes[1].set(title="Melawan Minimax", ylabel="Menang dari 2.400", ylim=(0, max(wins) * 1.12))
    save(fig, 6)


def figure_7() -> None:
    rows = [r for r in read(os.path.join(TABLES, "table_3_13.csv")) if r["regime"] in ("T3", "T4", "T5", "T6")]
    names = [r["regime"] for r in rows]
    colors = [ORANGE, DARK_GREEN, RED, DARK_RED]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.575))
    failure = [100 * int(r["failures"]) / int(r["chances"]) for r in rows]
    bars = axes[0].bar(names, failure, color=colors)
    axes[0].bar_label(bars, [comma(v, 1) for v in failure], fontsize=7, padding=1)
    axes[0].set(title="Gagal blokir melawan Minimax", ylabel="% gagal memblokir", ylim=(0, 110))
    mean = np.array([100 * float(r["synthetic_mean"]) for r in rows])
    spread = np.array([mean - [100 * float(r["synthetic_min"]) for r in rows],
                       [100 * float(r["synthetic_max"]) for r in rows] - mean])
    bars = axes[1].bar(names, mean, color=colors, yerr=spread, capsize=3)
    axes[1].bar_label(bars, [comma(v, 1) for v in mean], fontsize=7, padding=1)
    axes[1].set(title="Posisi ancaman sintetis", ylabel="% berhasil memblokir", ylim=(0, 110))
    save(fig, 7)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    })
    tournament = read(os.path.join(TABLES, "tournament_summary.csv"))
    results = {(r["regime"], r["mode"], r["opponent"]): r for r in tournament}
    figure_1()
    figure_2()
    figure_3()
    figure_4(results)
    figure_5(results)
    figure_6(results)
    figure_7()


if __name__ == "__main__":
    main()
