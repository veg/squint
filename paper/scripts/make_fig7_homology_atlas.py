#!/usr/bin/env python3
"""
Figure 7 (main.tex \label{fig:atlas}) — Hierarchical Homology Atlas Across Life
100% authentic mutually exclusive residue composition across:
  A  Representative Tetrapod Orders (3,000 orthologs, 450 Myr) & Deep Viral Families
  B  Human Proteome Functional Classes (19,846 GRCh38-verified TOGA2 genes)

Reads strictly from:
  benchmarks/horizon_experiments/homology_atlas_fractions.json
"""
from __future__ import annotations

import os
import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
DATA_JSON = ROOT / "benchmarks/horizon_experiments/homology_atlas_fractions.json"
OUT_PDF = ROOT / "paper/figures/fig8_homology_atlas.pdf"
OUT_PNG = ROOT / "paper/figures/fig8_homology_atlas.png"
ART_PNG = Path(os.environ["SQUINT_ARTIFACT_DIR"]) / "fig8_homology_atlas.png" if os.environ.get("SQUINT_ARTIFACT_DIR") else None

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "font.size": 8.2,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.70,
    "xtick.major.width": 0.60,
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
})

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"
SAGE = "#2E7D73"
OCHRE = "#C2882A"


def draw_stacked_panel(ax, rows, y_positions, right_col_x=109.0, show_divider_y=None):
    cats = [
        ("core", INDIGO, "white"),
        ("clade", SAGE, "white"),
        ("bubble", OCHRE, "white"),
        ("unaligned", MUTED, INK),
    ]
    for yi, row in zip(y_positions, rows):
        left = 0.0
        for key, col, tcol in cats:
            val = float(row[key])
            if val <= 0.0:
                continue
            ax.barh(yi, val, left=left, height=0.66, color=col, edgecolor="white", lw=0.45, zorder=3)
            if val >= 9.0:
                ax.text(
                    left + val / 2.0, yi, f"{val:.0f}%",
                    ha="center", va="center", fontsize=6.7, fontweight="bold", color=tcol, zorder=4,
                )
            elif val >= 5.2:
                ax.text(
                    left + val / 2.0, yi, f"{val:.0f}",
                    ha="center", va="center", fontsize=6.2, fontweight="bold", color=tcol, zorder=4,
                )
            left += val

        non_core = 100.0 - float(row["core"])
        ax.text(
            right_col_x, yi, f"{non_core:.1f}%",
            ha="center", va="center", fontsize=7.0,
            color=INK if non_core >= 18.0 else SUBINK,
            fontweight="bold" if non_core >= 18.0 else "normal",
        )

    if show_divider_y is not None:
        ax.plot([0.0, 115.0], [show_divider_y, show_divider_y], color=HAIR, lw=0.85, zorder=2)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=7.35, color=INK)
    ax.set_xlim(0.0, 117.0)
    ax.spines["bottom"].set_bounds(0.0, 100.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of amino-acid residues (%)", fontsize=7.8, color=SUBINK, labelpad=3)
    ax.xaxis.set_label_coords(0.43, -0.095)


def main():
    d = json.loads(DATA_JSON.read_text())

    fig = plt.figure(figsize=(12.6, 5.15), dpi=300, facecolor="white")

    # Shared top header legend
    legend_handles = [
        Patch(facecolor=INDIGO, label="Universal core (aligned across clade)"),
        Patch(facecolor=SAGE, label="Clade-restricted block (lineage-scoped)"),
        Patch(facecolor=OCHRE, label="Anchored bubble (comp. / switch)"),
        Patch(facecolor=MUTED, label="Unaligned / terminal"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.51, 0.995),
        ncol=4, frameon=False, fontsize=7.8, columnspacing=1.5, handlelength=1.4, handleheight=0.9,
    )

    # =========================================================================
    # PANEL A: Tetrapod Orders (450 Myr) & Deep Viral Families
    # =========================================================================
    fig.text(0.012, 0.922, "A   Hierarchical homology across tetrapod orders and viral families",
             fontsize=10.0, fontweight="bold", color=INK, ha="left", va="top")
    axA = fig.add_axes([0.145, 0.115, 0.340, 0.720])

    rowsA = d["tetrapod_orders"] + d["viral_families"]
    yA = [12.3, 11.3, 10.3, 9.3, 8.3, 7.3, 6.3, 5.3, 3.3, 2.3, 1.3, 0.3]
    draw_stacked_panel(axA, rowsA, yA, right_col_x=108.5, show_divider_y=4.35)
    axA.set_ylim(-0.45, 13.3)
    axA.text(1.5, 13.05, "3,000 tetrapod orthologs (450 Myr)", fontsize=6.6, style="italic", color=SUBINK, ha="left", va="bottom")
    axA.text(1.5, 4.10, "Rapidly evolving viral proteomes", fontsize=6.6, style="italic", color=SUBINK, ha="left", va="top")
    axA.text(108.5, 13.05, "Non-core", fontsize=6.8, fontweight="bold", color=SUBINK, ha="center", va="bottom")

    # =========================================================================
    # PANEL B: Human Proteome Classes (19,846 GRCh38-Verified Genes)
    # =========================================================================
    fig.text(0.518, 0.922, "B   Human proteome regime shares by biology (19,846 genes)",
             fontsize=10.0, fontweight="bold", color=INK, ha="left", va="top")
    axB = fig.add_axes([0.670, 0.115, 0.320, 0.720])

    # Order cleanly from conserved core down to adaptive/disordered classes
    h_map = {r["label"]: r for r in d["human_classes"]}
    rowsB = [
        h_map["Housekeeping proteins"],
        h_map["Olfaction & GPCRs"],
        h_map["Immune CD markers"],
        h_map["Haploinsufficient (LOEUF<0.35)"],
        h_map["All human genes (19,846)"],
        h_map["Testis-enriched"],
        h_map["Top-decile disorder (TOP-IDP)"],
    ]
    yB = np.linspace(6.2, 0.4, len(rowsB))
    draw_stacked_panel(axB, rowsB, yB, right_col_x=108.5)
    axB.set_ylim(-0.35, 7.15)
    axB.text(1.5, 6.95, "Up to 862 placental mammals (11.1M human residues)", fontsize=6.6, style="italic", color=SUBINK, ha="left", va="bottom")
    axB.text(108.5, 6.95, "Non-core", fontsize=6.8, fontweight="bold", color=SUBINK, ha="center", va="bottom")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=260)
    if ART_PNG is not None:
        ART_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_PNG, ART_PNG)
    plt.close(fig)
    print("Wrote:", OUT_PDF, OUT_PNG)


if __name__ == "__main__":
    main()
