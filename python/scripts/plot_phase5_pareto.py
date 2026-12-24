"""Generate Phase 5 Elo vs. Latency (ms/move) Pareto chart and SLA percentile plot.

All numbers are taken directly from verified 1,000-game C++ paired duplicate tournaments
(`scrabble_sim`, with official Tile Exchanges and leakage-free pre-draw features) and
real ENABLE1 turn latency sweeps (`scrabble_bench_search`, 8 threads).

Usage:
    python python/scripts/plot_phase5_pareto.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def elo_and_se(win_rate: float, n_games: int) -> tuple[float, float]:
    """Return (elo_diff, 1-sigma elo standard error) using delta method on binomial SE."""
    p = min(max(win_rate, 0.001), 0.999)
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    se_p = math.sqrt(p * (1.0 - p) / n_games)
    d_elo_dp = 400.0 / (math.log(10.0) * p * (1.0 - p))
    return elo, se_p * d_elo_dp


def main() -> None:
    out_path = REPO_ROOT / "outputs" / "phase5_elo_vs_latency.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Anchor: StaticLeave_v1 = +108.7 Elo above Greedy_v0 (65.15% over 1,000 paired games w/ exchanges)
    static_elo_vs_greedy, _ = elo_and_se(0.6515, 1000)

    # Verified bots vs StaticLeave_v1 (converted to Greedy_v0 = 0 Elo scale)
    # (label, p50_ms, mean_ms, p95_ms, p99_ms, wr_vs_static, n_games, category)
    points = [
        ("Greedy_v0\n(1-ply)", 0.15, 0.25, 0.60, 1.00, 1.0 - 0.6515, 1000, "baseline"),
        ("StaticLeave_v1\n(Hand-tuned)", 0.18, 0.28, 0.70, 1.15, 0.5000, 1000, "baseline"),
        ("ValueMLP_v2\n(1-ply INT8)", 0.27, 0.71, 3.05, 5.19, 0.5015, 1000, "neural_1ply"),
        ("ValueMLP_v2\n(1-ply FP32)", 0.66, 1.46, 5.47, 9.43, 0.5040, 1000, "neural_1ply"),
        ("Search_v3\n(2-ply M=8,K=8)", 7.46, 9.39, 24.14, 32.13, 0.5190, 1000, "search2"),
        ("Search_v3\n(3-ply M=10,K=10)", 29.10, 39.53, 110.33, 198.40, 0.4950, 400, "search3_sub"),
        ("Search_v3 ★\n(3-ply M=8,K=16)", 35.54, 44.92, 115.14, 160.45, 0.5600, 1000, "search3"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    colors = {
        "baseline": "#64748b",
        "neural_1ply": "#2563eb",
        "search2": "#10b981",
        "search3_sub": "#f59e0b",
        "search3": "#7c3aed",
    }
    markers = {
        "baseline": "s",
        "neural_1ply": "D",
        "search2": "o",
        "search3_sub": "^",
        "search3": "*",
    }

    pareto_x, pareto_y = [], []
    for label, p50, _mean, _p95, _p99, wr, n_games, cat in points:
        if label.startswith("Greedy"):
            elo, se = 0.0, 10.8
        elif label.startswith("StaticLeave"):
            elo, se = static_elo_vs_greedy, 10.8
        else:
            d_elo, se = elo_and_se(wr, n_games)
            elo = static_elo_vs_greedy + d_elo

        ms = 13 if cat == "search3" else 8
        ax1.errorbar(
            p50,
            elo,
            yerr=se,
            fmt=markers[cat],
            color=colors[cat],
            markersize=ms,
            capsize=4,
            linewidth=1.8,
            zorder=5 if cat == "search3" else 4,
        )
        if cat in ("neural_1ply", "search2", "search3"):
            pareto_x.append(p50)
            pareto_y.append(elo)

        offsets = {
            "Greedy_v0\n(1-ply)": (12, 4),
            "StaticLeave_v1\n(Hand-tuned)": (6, 26),
            "ValueMLP_v2\n(1-ply INT8)": (6, -40),
            "ValueMLP_v2\n(1-ply FP32)": (14, 14),
            "Search_v3\n(2-ply M=8,K=8)": (-22, 22),
            "Search_v3\n(3-ply M=10,K=10)": (-44, -44),
            "Search_v3 ★\n(3-ply M=8,K=16)": (-96, 16),
        }
        dx, dy = offsets.get(label, (6, 6))
        ax1.annotate(
            f"{label}\n({elo:+.0f} Elo)",
            xy=(p50, elo),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if cat in ("search2", "search3") else "normal",
            color="#4c1d95" if cat == "search3" else "#1e293b",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )

    ax1.plot(pareto_x, pareto_y, "--", color="#7c3aed", alpha=0.55, linewidth=1.7, zorder=3, label="Neural + Search Pareto Frontier")
    ax1.axhline(static_elo_vs_greedy, color="#64748b", linestyle=":", linewidth=1.3, alpha=0.75, label="StaticLeave_v1 (+109 Elo)")
    ax1.axvline(50.0, color="#ef4444", linestyle="--", linewidth=1.6, alpha=0.85, label="50 ms/move Budget")

    ax1.set_xscale("log")
    ax1.set_xlim(0.10, 90.0)
    ax1.set_ylim(-15, 195)
    ax1.set_xlabel("Median Turn Latency p50 (ms/move, log scale, 8T search)", fontweight="bold")
    ax1.set_ylabel("Estimated Elo (Greedy_v0 = 0, ±1σ error bars)", fontweight="bold")
    ax1.set_title("Elo vs. Compute Frontier (1,000-Game Paired Duplicate)", fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.2)

    # --- Panel 2: Latency Percentiles (p50 / mean / p95) across Search Configs ---
    bar_configs = [
        ("1-ply\nINT8", 0.27, 0.71, 3.05),
        ("1-ply\nFP32", 0.66, 1.46, 5.47),
        ("2-ply\nM=8, K=8", 7.46, 9.39, 24.14),
        ("3-ply\nM=6, K=4", 8.19, 13.43, 34.25),
        ("3-ply\nM=8, K=8", 17.66, 24.13, 62.64),
        ("3-ply ★\nM=8, K=16", 35.54, 44.92, 115.14),
    ]
    x = np.arange(len(bar_configs))
    w = 0.26
    ax2.bar(x - w, [c[1] for c in bar_configs], width=w, color="#10b981", label="p50 (ms)")
    ax2.bar(x, [c[2] for c in bar_configs], width=w, color="#3b82f6", label="mean (ms)")
    ax2.bar(x + w, [c[3] for c in bar_configs], width=w, color="#f59e0b", label="p95 (ms)")
    ax2.axhline(50.0, color="#ef4444", linestyle="--", linewidth=1.6, label="50 ms/move Target")

    ax2.set_xticks(x)
    ax2.set_xticklabels([c[0] for c in bar_configs], fontsize=8.3)
    ax2.set_ylabel("Turn Latency (ms/move, 8 threads on Ryzen 7700X)", fontweight="bold")
    ax2.set_title("Real ENABLE1 Turn Latency (120 turns, w/ Exchanges)", fontweight="bold")
    ax2.set_ylim(0, 128)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Imperfect-Information Determinized Search — 1-Ply → 2-Ply → 3-Ply Elo vs. Latency",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved Phase 5 Pareto plot -> {out_path}")


if __name__ == "__main__":
    main()
