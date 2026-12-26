#!/usr/bin/env python3
"""
Supplementary Figure S2 — Alignment-Free Evolutionary Physics & Zero-Bit Abstention
Across 607 Structural Protein Benchmarks (Track 2B Twilight Zone).
"""

from __future__ import annotations

import csv
import os
import math
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
})

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
TRACK2B_CSV = ROOT / "benchmarks/silverback_overnight/aggregated/track2b_protein_structural.csv"
OUT_DIR = ROOT / "paper/figures"
ARTIFACT_DIR = Path(os.environ["SQUINT_ARTIFACT_DIR"]) if os.environ.get("SQUINT_ARTIFACT_DIR") else None

INK = "#1E293B"
SUBINK = "#475569"
BLUE = "#2B4C7E"


def load_track2b_curves():
    rows = list(csv.DictReader(open(TRACK2B_CSV)))
    bins = [(0, 15, "<15%"), (15, 25, "15-25%"), (25, 40, "25-40%"), (40, 60, "40-60%"), (60, 100, "60-100%")]
    tools = ["squint", "muscle5", "mafft_linsi", "famsa", "prank_prot"]
    res = {t: [] for t in tools}
    counts_twilight = {}
    for t in tools:
        sub = [r for r in rows if r["tool"] == t and r["status"] == "ok" and r["Prec_core"]]
        for lo, hi, lbl in bins:
            vals = [float(r["Prec_core"]) * 100.0 for r in sub if lo <= float(r["pct_id"]) < hi]
            mean_v = float(np.mean(vals)) if vals else np.nan
            se_v = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
            res[t].append((mean_v, se_v, len(vals)))
        counts_twilight[t] = res[t][0][2]
    return [b[2] for b in bins], res, counts_twilight


def main():
    bin_labels, curves, twi_n = load_track2b_curves()
    x_bins = np.arange(len(bin_labels))

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300, facecolor="white")
    styles = [
        ("squint", "SQUINT", BLUE, 2.3, "o", 5.8, 5),
        ("muscle5", "MUSCLE5", "#475569", 1.4, "s", 4.2, 4),
        ("mafft_linsi", "MAFFT L-INS-i", "#64748B", 1.4, "^", 4.4, 3),
        ("famsa", "FAMSA", "#94A3B8", 1.2, "D", 3.8, 2),
        ("prank_prot", "PRANK", "#CBD5E1", 1.2, "v", 4.0, 1),
    ]
    for tool, lbl, col, lw, mk, ms, zo in styles:
        ys = [v[0] for v in curves[tool]]
        ses = [v[1] for v in curves[tool]]
        ax.errorbar(
            x_bins, ys, yerr=ses, color=col, lw=lw, marker=mk, markersize=ms,
            capsize=2.2, elinewidth=0.85, zorder=zo,
        )
        y0 = ys[0]
        dy = {"squint": 0.0, "muscle5": 2.4, "mafft_linsi": 0.3, "famsa": -2.2, "prank_prot": -2.5}[tool]
        ax.text(
            -0.14, y0 + dy, f"{lbl} ({y0:.1f}%)",
            ha="right", va="center", fontsize=7.6,
            fontweight="bold" if tool == "squint" else "normal",
            color=BLUE if tool == "squint" else SUBINK,
        )

    ax.axvspan(-0.32, 0.48, color="#EDF2F8", alpha=0.75, zorder=0)
    ax.set_xlim(-1.85, 4.25)
    ax.set_xticks(x_bins)
    ax.set_xticklabels(bin_labels)
    ax.set_ylim(28, 104)
    ax.set_xlabel("Reference sequence identity bin (607 structural benchmarks)")
    ax.set_ylabel("Core alignment precision (%)")
    ax.set_title("Alignment-free evolutionary physics and zero-bit abstention across the twilight zone",
                 loc="left", fontweight="bold", color=INK, pad=9)
    ax.text(
        0.97, 0.10,
        f"Below 15% identity, SQUINT declines {85 - twi_n['squint']}/85\n"
        f"saturated alignments ($\\Delta L \\leq 0$) instead of\n"
        f"forcing false matches (certified n = {twi_n['squint']}).",
        transform=ax.transAxes, fontsize=7.6, color=SUBINK, ha="right", va="bottom",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "figS2_twilight_precision.pdf"
    png_out = OUT_DIR / "figS2_twilight_precision.png"
    fig.savefig(pdf_out, bbox_inches="tight", dpi=300)
    fig.savefig(png_out, bbox_inches="tight", dpi=260)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, ARTIFACT_DIR / "figS2_twilight_precision.png")
    plt.close(fig)
    print(f"Wrote {pdf_out}")


if __name__ == "__main__":
    main()
