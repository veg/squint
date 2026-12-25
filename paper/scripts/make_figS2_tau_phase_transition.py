#!/usr/bin/env python3
"""
Supplementary Figure S2 — Known-Truth Simulation Phase Transition Across Saturation
-----------------------------------------------------------------------------------
100% authentic data from benchmarks/tau_phase_transition_summary.json (132 AliSim cohorts,
5 generative models, 3 seeds each). Styled in our muted Nature editorial palette matching Fig. 1.
  Panel A: Matched-rate Structured LG+C60 vs. Homogeneous LG precision & recall across tau.
  Panel B: Gap-packing twilight mirage — MAFFT apparent % ID vs. true oracle % ID & precision.
  Panel C: Information-theoretic cliff on Homogeneous LG (Delta L_KT vs. SQUINT components K).
  Panel D: Hierarchical binary tree stepwise fission (K = 1 -> 2 -> 4 -> 8) & pair precision.
"""

from __future__ import annotations

import os
import json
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
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.68,
})

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
JSON_PATH = ROOT / "benchmarks/tau_phase_transition_summary.json"
OUT_DIR = ROOT / "paper/figures"
ARTIFACT_DIR = Path(os.environ["SQUINT_ARTIFACT_DIR"]) if os.environ.get("SQUINT_ARTIFACT_DIR") else None

# Unified muted Nature editorial palette (matching Figure 1)
INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
INDIGO = "#2B4C7E"
SAGE = "#2E7D73"
OCHRE = "#C2882A"
TERRA = "#B5493A"
PLUM = "#6C5B7B"


def extract(rows, tool, key):
    taus = np.array([r["tau"] for r in rows], dtype=float)
    means = np.array([r["tools"][tool][key]["mean"] for r in rows], dtype=float)
    sds = np.array([r["tools"][tool][key]["sd"] for r in rows], dtype=float)
    return taus, means, sds


def main():
    d = json.load(open(JSON_PATH))
    m1 = d["by_model"]["M1_Homog_AA_Poisson"]
    m2 = d["by_model"]["M2_Homog_AA_LG"]
    m3 = d["by_model"]["M3_Homog_DNA_JC"]
    m4 = d["by_model"]["M4_StructFold_AA_LG_C60"]
    m5 = d["by_model"]["M5_HierTree_AA_Poisson"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=300, facecolor="white")
    plt.subplots_adjust(left=0.07, right=0.93, top=0.93, bottom=0.08, wspace=0.28, hspace=0.33)

    # Panel A: Matched-rate Structured LG+C60 vs Homogeneous LG
    ax = axes[0, 0]
    t, y, s = extract(m4, "squint", "Pair_Prec")
    ax.plot(t, y * 100, color=SAGE, lw=2.1, marker="o", ms=4.5, label="SQUINT structured (LG+C60) prec.")
    ax.fill_between(t, np.clip((y - s) * 100, 0, 100), np.clip((y + s) * 100, 0, 100), color=SAGE, alpha=0.14)
    _, q, _ = extract(m4, "squint", "Pair_Recall_Q")
    ax.plot(t, q * 100, color=SAGE, lw=1.2, ls="--", marker=".", ms=3.5, label="SQUINT structured recall Q")

    t, y, s = extract(m4, "mafft", "Pair_Prec")
    ax.plot(t, y * 100, color=INDIGO, lw=1.7, marker="s", ms=4.0, label="MAFFT structured prec.")
    ax.fill_between(t, np.clip((y - s) * 100, 0, 100), np.clip((y + s) * 100, 0, 100), color=INDIGO, alpha=0.12)

    t, y, s = extract(m2, "squint", "Pair_Prec")
    ax.plot(t, y * 100, color=TERRA, lw=2.0, marker="o", ms=4.5, label="SQUINT homogeneous (LG) prec.")
    ax.fill_between(t, np.clip((y - s) * 100, 0, 100), np.clip((y + s) * 100, 0, 100), color=TERRA, alpha=0.12)
    _, q, _ = extract(m2, "squint", "Pair_Recall_Q")
    ax.plot(t, q * 100, color=TERRA, lw=1.2, ls="--", marker=".", ms=3.5, label="SQUINT homogeneous recall Q")

    t, y, s = extract(m2, "mafft", "Pair_Prec")
    ax.plot(t, y * 100, color=OCHRE, lw=1.7, marker="^", ms=4.2, label="MAFFT homogeneous prec.")
    ax.fill_between(t, np.clip((y - s) * 100, 0, 100), np.clip((y + s) * 100, 0, 100), color=OCHRE, alpha=0.14)

    ax.set_xlabel(r"Pairwise branch divergence $\tau$ (substitutions / site)")
    ax.set_ylabel("Pair precision / recall (%)")
    ax.set_ylim(-3, 106)
    ax.set_title("A   Homogeneous LG cliff vs. matched-rate structured LG+C60", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.0, loc="lower left")

    # Panel B: Gap-packing twilight mirage
    ax = axes[0, 1]
    t, y_or, _ = extract(m1, "oracle", "Apparent_Pct_ID")
    _, y_mf, _ = extract(m1, "mafft", "Apparent_Pct_ID")
    _, p_mf, _ = extract(m1, "mafft", "Pair_Prec")
    ax.plot(t, y_or, color=INK, lw=1.4, ls=":", marker=".", ms=4, label="AA Poisson true oracle % ID")
    ax.plot(t, y_mf, color=INDIGO, lw=1.9, marker="s", ms=4.2, label="AA MAFFT apparent % ID")
    ax.plot(t, p_mf * 100, color=INDIGO, lw=1.2, ls="--", label="AA MAFFT true precision (%)")

    t3, y3_or, _ = extract(m3, "oracle", "Apparent_Pct_ID")
    _, y3_mf, _ = extract(m3, "mafft", "Apparent_Pct_ID")
    _, p3_mf, _ = extract(m3, "mafft", "Pair_Prec")
    ax.plot(t3, y3_or, color=TERRA, lw=1.4, ls=":", marker=".", ms=4, label="DNA JC true oracle % ID")
    ax.plot(t3, y3_mf, color=OCHRE, lw=1.9, marker="^", ms=4.3, label="DNA MAFFT apparent % ID")
    ax.plot(t3, p3_mf * 100, color=OCHRE, lw=1.2, ls="--", label="DNA MAFFT true precision (%)")

    ax.set_xlabel(r"Pairwise branch divergence $\tau$ (substitutions / site)")
    ax.set_ylabel("Identity or precision (%)")
    ax.set_ylim(-3, 106)
    ax.set_title("B   Gap-packing twilight mirage in forced alignments", loc="left", fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")

    # Panel C: Information-theoretic cliff on Homogeneous LG (Delta L_KT vs K)
    ax = axes[1, 0]
    t, d_or, _ = extract(m2, "oracle", "delta_L_KT_nats")
    _, d_sq, _ = extract(m2, "squint", "delta_L_KT_nats")
    _, d_mf, _ = extract(m2, "mafft", "delta_L_KT_nats")
    _, k_sq, _ = extract(m2, "squint", "num_components")

    ax.axhline(0, color=TERRA, lw=1.0, ls="--", alpha=0.75)
    l1, = ax.plot(t, d_or, color=INK, lw=1.7, marker="o", ms=4.0, label=r"AliSim oracle $\Delta L_{\mathrm{KT}}$")
    l2, = ax.plot(t, d_sq, color=SAGE, lw=2.0, marker="s", ms=4.2, label=r"SQUINT $\Delta L_{\mathrm{KT}}$")
    l3, = ax.plot(t, d_mf, color=OCHRE, lw=1.7, marker="^", ms=4.2, label=r"MAFFT $\Delta L_{\mathrm{KT}}$")
    ax.set_xlabel(r"Pairwise branch divergence $\tau$ (substitutions / site)")
    ax.set_ylabel(r"Universal lossless gain $\Delta L_{\mathrm{KT}}$ (nats)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(PLUM)
    l4, = ax2.plot(t, k_sq, color=PLUM, lw=2.1, ls="-.", marker="D", ms=4.5, label="SQUINT components K (1 -> 8)")
    ax2.set_ylabel("SQUINT components K", color=PLUM)
    ax2.tick_params(axis="y", colors=PLUM)
    ax2.set_ylim(0.5, 8.6)
    ax2.set_yticks([1, 2, 4, 6, 8])

    ax.set_title("C   Phase transition at the zero-bit horizon (Homogeneous LG)", loc="left", fontweight="bold", color=INK)
    ax.legend(handles=[l1, l2, l3, l4], frameon=False, fontsize=7.0, loc="upper right", bbox_to_anchor=(0.99, 0.86))

    # Panel D: Hierarchical tree stepwise fission (K = 1 -> 2 -> 4 -> 8) & precision
    ax = axes[1, 1]
    t, k_h, _ = extract(m5, "squint", "num_components")
    _, p_sq, _ = extract(m5, "squint", "Pair_Prec")
    _, p_mf, _ = extract(m5, "mafft", "Pair_Prec")
    _, p_mu, _ = extract(m5, "muscle", "Pair_Prec")
    _, p_cl, _ = extract(m5, "clustalo", "Pair_Prec")

    l1, = ax.plot(t, p_sq * 100, color=SAGE, lw=2.2, marker="o", ms=4.2, label="SQUINT pair precision (%)")
    l2, = ax.plot(t, p_mf * 100, color=INDIGO, lw=1.6, ls="--", label="MAFFT pair precision (%)")
    l3, = ax.plot(t, p_mu * 100, color=TERRA, lw=1.6, ls=":", label="MUSCLE pair precision (%)")
    l4, = ax.plot(t, p_cl * 100, color=OCHRE, lw=1.5, ls="-.", label="Clustal Omega precision (%)")
    ax.set_xlabel(r"Root-spanning divergence $\tau = 6b$ (substitutions / site)")
    ax.set_ylabel("Pair precision vs. oracle (%)")
    ax.set_ylim(-3, 106)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(PLUM)
    l5, = ax2.plot(t, k_h, color=PLUM, lw=2.2, marker="D", ms=4.5, label="SQUINT components K (1 -> 2 -> 4 -> 8)")
    ax2.set_ylabel("SQUINT components K", color=PLUM)
    ax2.tick_params(axis="y", colors=PLUM)
    ax2.set_ylim(0.5, 8.6)
    ax2.set_yticks([1, 2, 4, 8])

    ax.set_title("D   Hierarchical tree stepwise fission & precision", loc="left", fontweight="bold", color=INK)
    ax.legend(handles=[l1, l2, l3, l4, l5], frameon=False, fontsize=7.0, loc="center right")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "figS2_tau_phase_transition.pdf"
    png_out = OUT_DIR / "figS2_tau_phase_transition.png"
    fig.savefig(pdf_out, bbox_inches="tight", dpi=300)
    fig.savefig(png_out, bbox_inches="tight", dpi=260)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, ARTIFACT_DIR / "figS2_tau_phase_transition.png")
    plt.close(fig)
    print(f"Wrote {pdf_out}")


if __name__ == "__main__":
    main()
