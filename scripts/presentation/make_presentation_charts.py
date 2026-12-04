#!/usr/bin/env python3
"""Regenerate speaker-tagged presentation charts under assets/presentation/.

Usage (from repo root):
  python3 scripts/presentation/make_presentation_charts.py

Optional:
  --data PATH   JSON with chart inputs (default: assets/presentation/chart_data.json)
  --out DIR     Output directory (default: assets/presentation)

Filenames start with the speaker they support (kai_, jason_, rankin_, chelsea_).
Edit chart_data.json or this script, then re-run to refresh the PNGs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "assets" / "presentation" / "chart_data.json"
DEFAULT_OUT = ROOT / "assets" / "presentation"

NAVY = "#1B3A4B"
TEAL = "#0E7C7B"
ORANGE = "#C45C26"
GOLD = "#C4A35A"
GRAY = "#6B7280"
RED = "#B42318"
GREEN = "#1F7A4D"


def style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#222222",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "medium",
            "axes.labelsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, out: Path, name: str) -> Path:
    path = out / name
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def chart_jason_cost(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    Ns = np.array([10, 50, 100, 200, 500, 1000, 5000, 34000])
    nodes = (Ns + 1) * (Ns + 2) / 2
    ax.plot(Ns, nodes, color=NAVY, lw=2.5, marker="o", ms=5)
    ax.axvline(500, color=ORANGE, ls="--", lw=1.4, label="Typical CRR for ~¢1 RMS (N≈500)")
    ax.axvline(34000, color=RED, ls=":", lw=1.6, label="Naïve CRR for ~$0.0001 (N≈34k)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tree steps N")
    ax.set_ylabel("Lattice nodes  (N+1)(N+2)/2")
    ax.set_title("Jason — Why naïve binomial trees get expensive")
    ax.legend(frameon=False, loc="upper left")
    ax.annotate(
        "O(N²) nodes per option",
        xy=(200, nodes[3]),
        xytext=(30, 2e7),
        arrowprops=dict(arrowstyle="->", color=GRAY),
        color=GRAY,
    )
    save(fig, out, "jason_why_naive_trees_are_expensive.png")


def chart_jason_mental_model(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_title("Jason — American options need a tree (or PDE)", fontsize=15)
    pts = {
        (0, 3): "S",
        (2, 4.2): "Su",
        (2, 1.8): "Sd",
        (4, 5.0): "Su²",
        (4, 3.0): "Sud",
        (4, 1.0): "Sd²",
    }
    for (x, y), lab in pts.items():
        ax.scatter([x], [y], s=120, color=TEAL, zorder=3)
        ax.text(x, y + 0.35, lab, ha="center", fontsize=11)
    for a, b in [
        ((0, 3), (2, 4.2)),
        ((0, 3), (2, 1.8)),
        ((2, 4.2), (4, 5.0)),
        ((2, 4.2), (4, 3.0)),
        ((2, 1.8), (4, 3.0)),
        ((2, 1.8), (4, 1.0)),
    ]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=NAVY, lw=1.5)
    ax.text(
        7.2,
        4.5,
        "At each node:\nmax( exercise,\ncontinuation )",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.4", fc="#F5F7F8", ec=NAVY),
    )
    ax.text(
        7.2,
        2.0,
        "No closed form for\nfinite-maturity American\n→ numerical methods",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.4", fc="#FFF7F0", ec=ORANGE),
    )
    save(fig, out, "jason_american_tree_mental_model.png")


def chart_rankin_ladder(out: Path, data: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    stages = data["enhancement_ladder_speedup_vs_v01"]["labels"]
    speedups = np.array(data["enhancement_ladder_speedup_vs_v01"]["speedups"], dtype=float)
    y = np.arange(len(stages))
    colors = [GRAY] + [TEAL] * (len(stages) - 2) + [ORANGE]
    bars = ax.barh(y, speedups, color=colors, height=0.65)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xlabel("Speedup vs textbook pure-Python CRR (log scale)")
    ax.set_title("Rankin — Enhancement ladder: stacking made the tree fast")
    for bar, s in zip(bars, speedups):
        ax.text(s * 1.15, bar.get_y() + bar.get_height() / 2, f"{s:,.0f}×", va="center", fontsize=10)
    ax.set_xlim(0.5, speedups.max() * 8)
    save(fig, out, "rankin_enhancement_speedup_ladder.png")


def chart_rankin_nodes(out: Path, data: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    labels = ["CRR\nN=500\n(~¢1 RMS)", "LR + Richardson\nN=31 (+ N_half=15)\n(~¢1 RMS)"]
    vals = [
        data["nodes_at_cent_rms"]["crr_N500"],
        data["nodes_at_cent_rms"]["lr_richardson_N31"],
    ]
    bars = ax.bar(labels, vals, color=[ORANGE, TEAL], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Lattice nodes evaluated")
    ax.set_title("Rankin — Same accuracy band, far fewer nodes")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:,}", ha="center", fontsize=12)
    ax.text(
        0.5,
        np.sqrt(vals[0] * vals[1]),
        "~189× fewer nodes",
        ha="center",
        va="center",
        fontsize=13,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=NAVY),
    )
    save(fig, out, "rankin_why_LR_richardson_uses_fewer_nodes.png")


def chart_kai_roadmap(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.axis("off")
    ax.set_title("Kai — Talk roadmap (~8 minutes)", pad=14)
    steps = [
        (0.04, "Jason\n1 min", "Problem:\ntrees & CRR"),
        (0.28, "Rankin\n3 min", "How:\nstack & math"),
        (0.52, "Kai\n2 min", "Results:\nwhat worked"),
        (0.76, "Chelsea\n2 min", "Meaning:\nwho benefits"),
    ]
    for i, (x0, who, what) in enumerate(steps):
        ax.add_patch(
            plt.Rectangle(
                (x0, 0.35),
                0.20,
                0.45,
                fill=True,
                facecolor="#F5F7F8",
                edgecolor=NAVY,
                lw=1.5,
                transform=ax.transAxes,
            )
        )
        ax.text(x0 + 0.10, 0.68, who, ha="center", va="center", fontsize=12, color=NAVY, transform=ax.transAxes)
        ax.text(x0 + 0.10, 0.48, what, ha="center", va="center", fontsize=11, color="#333", transform=ax.transAxes)
        if i < 3:
            ax.annotate(
                "",
                xy=(x0 + 0.22, 0.57),
                xytext=(x0 + 0.205, 0.57),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2),
            )
    save(fig, out, "kai_intro_talk_roadmap.png")


def chart_kai_headlines(out: Path, data: dict) -> None:
    local = data["spy_local_v14r_vs_quantlib"]["cases"]
    gpu = data["gpu_headlines"]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    names = [
        "QuantLib QD+\n(SPY, serial)",
        "QuantLib QdFp-fast\n(SPY, serial)",
        "v14r N=51\n(SPY, 18t local)",
        "v14r tol=1e-3\n(SPY, 18t local)",
        "v16 N=51\n(SPY, 1×H100)",
        "v16 N=51\n(Market 226k, 8×H100)",
    ]
    walls_ms = np.array(
        [
            local["ql_qdplus"]["wall_median_ms"],
            local["ql_qdfp_fast"]["wall_median_ms"],
            local["v14r_N51"]["wall_median_ms"],
            local["v14r_tol1e-3"]["wall_median_ms"],
            gpu["spy_1xH100_N51_wall_ms"],
            gpu["market_8xH100_N51_wall_ms"],
        ]
    )
    colors = [GRAY, GRAY, TEAL, TEAL, ORANGE, ORANGE]
    y = np.arange(len(names))
    bars = ax.barh(y, walls_ms, color=colors, height=0.62)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Warm wall time (ms, log scale)")
    ax.set_title("Kai — What the clocks said (SPY local + GPU headlines)")
    for bar, v in zip(bars, walls_ms):
        ax.text(v * 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.3g} ms", va="center", fontsize=10)
    ax.set_xlim(0.05, walls_ms.max() * 6)
    save(fig, out, "kai_headline_wall_times_spy_and_gpu.png")


def chart_kai_same_mac(out: Path, data: dict) -> None:
    by = data["spy_local_v14r_vs_quantlib"]["cases"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    order = [
        ("v14r_N51", "v14r N=51\n18 threads"),
        ("v14r_tol1e-3", "v14r tol=1e-3\n18 threads"),
        ("v14r_tol1e-4", "v14r tol=1e-4\n18 threads"),
        ("v14r_N51_1t", "v14r N=51\n1 thread"),
        ("ql_qdplus", "QuantLib\nQD+"),
        ("ql_qdfp_fast", "QuantLib\nQdFp-fast"),
        ("ql_qdfp_accurate", "QuantLib\nQdFp-accurate"),
    ]
    labels = [lab for _, lab in order]
    walls = [by[k]["wall_median_ms"] for k, _ in order]
    rms = [by[k]["rms"] for k, _ in order]
    cols = [TEAL, TEAL, TEAL, TEAL, GRAY, ORANGE, GOLD]
    x = np.arange(len(labels))
    bars = ax.bar(x, walls, color=cols, width=0.7)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Warm wall time (ms)")
    ax.set_title("Kai — Same Mac: v14r vs QuantLib QD+ / QdFp (SPY)")
    for b, w, r in zip(bars, walls, rms):
        ax.text(
            b.get_x() + b.get_width() / 2,
            w * 1.35,
            f"{w:.2g} ms\nRMS ${r:.2g}",
            ha="center",
            fontsize=8,
            color="#333",
        )
    save(fig, out, "kai_same_mac_v14r_vs_quantlib_spy.png")


def chart_kai_worked_failed(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.3))
    items = [
        ("Tian 3-moment", "Failed", "Worse than CRR+BBS"),
        ("Shared CRR lattice", "Failed", "~15× slower than LR"),
        ("Intra-tree AVX", "Failed", "No win at small N"),
        ("LR + Richardson", "Worked", "~189× fewer nodes"),
        ("OpenMP / Rust threads", "Worked", "Multi-core batching"),
        ("CUDA v16 stack", "Worked", "ms-scale market day"),
    ]
    y = np.arange(len(items))
    colors = [RED if s == "Failed" else GREEN for _, s, _ in items]
    ax.barh(y, [1] * len(items), color=colors, height=0.7, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in items])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(0, 1.7)
    for i, (_, status, note) in enumerate(items):
        ax.text(1.05, i, f"{status}: {note}", va="center", fontsize=11)
    ax.set_title("Kai — What worked and what did not")
    ax.spines["bottom"].set_visible(False)
    save(fig, out, "kai_what_worked_and_what_failed.png")


def chart_chelsea_pareto(out: Path, data: dict) -> None:
    by = data["spy_local_v14r_vs_quantlib"]["cases"]
    gpu = data["gpu_headlines"]
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    pts = [
        (by["ql_qdplus"]["wall_median_ms"], by["ql_qdplus"]["rms"], "QD+", GRAY),
        (by["ql_qdfp_fast"]["wall_median_ms"], by["ql_qdfp_fast"]["rms"], "QdFp-fast", ORANGE),
        (by["ql_qdfp_accurate"]["wall_median_ms"], by["ql_qdfp_accurate"]["rms"], "QdFp-acc", GOLD),
        (by["v14r_N51"]["wall_median_ms"], by["v14r_N51"]["rms"], "v14r N51", TEAL),
        (by["v14r_tol1e-3"]["wall_median_ms"], by["v14r_tol1e-3"]["rms"], "v14r 1e-3", TEAL),
        (by["v14r_tol1e-4"]["wall_median_ms"], by["v14r_tol1e-4"]["rms"], "v14r 1e-4", NAVY),
        (gpu["spy_1xH100_N51_wall_ms"], gpu["spy_1xH100_N51_rms"], "v16 1×H100 N51", RED),
    ]
    for xv, yv, lab, c in pts:
        ax.scatter(xv, yv, s=90, color=c, zorder=3)
        ax.annotate(lab, (xv, yv), textcoords="offset points", xytext=(6, 5), fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Warm wall time (ms) → slower")
    ax.set_ylabel("Portfolio RMS vs PDE ($) → worse")
    ax.set_title("Chelsea — Accuracy vs speed (SPY, same oracle)")
    ax.axhline(0.001, color=GRAY, ls="--", lw=1, alpha=0.7)
    ax.text(0.25, 0.00115, "RMS = $0.001", fontsize=9, color=GRAY)
    ax.annotate(
        "Better",
        xy=(0.5, 4e-5),
        xytext=(10, 2e-3),
        fontsize=11,
        color=GREEN,
        arrowprops=dict(arrowstyle="->", color=GREEN),
    )
    save(fig, out, "chelsea_accuracy_vs_speed_pareto_spy.png")


def chart_chelsea_democratization(out: Path, data: dict) -> None:
    gpu = data["gpu_headlines"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    cats = [
        "SPY chain\nv14r local\n~0.7–2 ms",
        "Market day\n8×H100 N=51\n1.10 ms",
        f"Both scen.\nP99 ≤ $0.001\n{gpu['both_scen_p99_0p001_wall_ms']} ms\n~${gpu['both_scen_p99_0p001_cost_usd']}",
        f"18y 3-ETF\n8×H200\n{gpu['etf_18y_8xH200_wall_s']} s\n~${gpu['etf_18y_8xH200_cost_usd']}",
    ]
    walls_s = np.array(
        [
            0.001,
            gpu["market_8xH100_N51_wall_ms"] / 1000.0,
            gpu["both_scen_p99_0p001_wall_ms"] / 1000.0,
            gpu["etf_18y_8xH200_wall_s"],
        ]
    )
    cols = [TEAL, ORANGE, ORANGE, NAVY]
    bars = ax.bar(np.arange(len(cats)), walls_s, color=cols, width=0.65)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Wall time (seconds, log)")
    ax.set_title("Chelsea — Pricing compute is no longer the scarce resource")
    for b, v in zip(bars, walls_s):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.4, f"{v:.3g} s", ha="center", fontsize=10)
    ax.text(
        0.5,
        -0.22,
        "Laptop + rented cloud GPUs → students, individuals, small teams can run American trees at scale",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color=NAVY,
    )
    save(fig, out, "chelsea_democratization_wall_times_across_scales.png")


def chart_chelsea_who_benefits(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axis("off")
    ax.set_title("Chelsea — Who benefits when trees are this fast", pad=12)
    boxes = [
        (0.05, 0.35, 0.28, 0.45, "Individuals &\nstudents", "Full SPY chains\nin ~1 ms on a laptop"),
        (0.36, 0.35, 0.28, 0.45, "Small research\nteams", "WRDS market day\nin ~1–6 ms on cloud"),
        (0.67, 0.35, 0.28, 0.45, "Trading &\nrisk desks", "History-scale panels\nin <1 s for cents"),
    ]
    for x0, y0, w, h, title, body in boxes:
        ax.add_patch(
            plt.Rectangle(
                (x0, y0),
                w,
                h,
                fill=True,
                facecolor="#F5F7F8",
                edgecolor=NAVY,
                lw=1.5,
                transform=ax.transAxes,
            )
        )
        ax.text(x0 + w / 2, y0 + h * 0.72, title, ha="center", va="center", fontsize=12, color=NAVY, transform=ax.transAxes)
        ax.text(x0 + w / 2, y0 + h * 0.32, body, ha="center", va="center", fontsize=10, color="#333", transform=ax.transAxes)
    ax.text(
        0.5,
        0.12,
        "Limit: relative speedups start from textbook CRR — absolute times & cloud economics are the real story.",
        ha="center",
        fontsize=10,
        color=GRAY,
        transform=ax.transAxes,
    )
    save(fig, out, "chelsea_who_benefits_from_fast_trees.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    data = json.loads(args.data.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    style()

    chart_kai_roadmap(args.out)
    chart_jason_mental_model(args.out)
    chart_jason_cost(args.out)
    chart_rankin_ladder(args.out, data)
    chart_rankin_nodes(args.out, data)
    chart_kai_headlines(args.out, data)
    chart_kai_same_mac(args.out, data)
    chart_kai_worked_failed(args.out)
    chart_chelsea_pareto(args.out, data)
    chart_chelsea_democratization(args.out, data)
    chart_chelsea_who_benefits(args.out)
    print(f"\nDone. Charts in {args.out}")


if __name__ == "__main__":
    main()
