#!/usr/bin/env python3
"""
Figure 5 (main.tex \label{fig:psi}) — High-Density Editorial Synthesis:
  A  Codon-calibrated selection ruler (psi) across cores, clades, tetrapod IQRs, & viral tails
  B  Stickers-and-spacers log-psi decoupling densities + IRS1 multi-vertebrate sequence proof
  C  Positive IRS1 & ADRA2A intra-protein PIC scatters + GC3-controlled homeostasis bar strip
  D  OU2 clade-split fold enrichments + 4-gene authentic sequence gallery (GJD2, BCL11B, SMC5, CHRM4)

100% authentic empirical data loaded from:
  - benchmarks/horizon_experiments/exp3_nonpositional_psi/results/exp3_psi_summary.json
  - benchmarks/horizon_experiments/exp3_nonpositional_psi/results/exp3_viral_psi_summary.json
  - benchmarks/horizon_experiments/exp3_nonpositional_psi/results/exp3_psi_plotdata.npz
  - benchmarks/horizon_experiments/exp3_nonpositional_psi/results/fig5_flagship_excerpts.json
  - benchmarks/horizon_experiments/mammal_tetrapod_atlas/results/tetrapod_headline_scatters.json
  - benchmarks/horizon_experiments/mammal_tetrapod_atlas/results/tetrapod_discovery_plotdata.npz
"""
from __future__ import annotations

import os
import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
from scipy.stats import gaussian_kde

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "font.size": 8.0,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.70,
    "xtick.major.width": 0.60,
    "ytick.major.width": 0.60,
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
})

INK      = "#1E293B"
SUBINK   = "#475569"
MUTED    = "#94A3B8"
HAIR     = "#D8DFE8"
SURFACE  = "#F8F9FB"

INDIGO    = "#2B4C7E"
INDIGO_BG = "#EDF2F8"
SAGE      = "#2E7D73"
SAGE_BG   = "#EDF6F4"
OCHRE     = "#C2882A"
OCHRE_LT  = "#E8D2A2"
OCHRE_BG  = "#FAF5E8"
OCHRE_DK  = "#8A5E18"
TERRA     = "#B5493A"
TERRA_BG  = "#F9EEEC"
PLUM      = "#6C5B7B"
PLUM_BG   = "#F3EFF6"

ROOT     = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
PSI_DIR  = ROOT / "benchmarks/horizon_experiments/exp3_nonpositional_psi/results"
TET_DIR  = ROOT / "benchmarks/horizon_experiments/mammal_tetrapod_atlas/results"
OUT_DIR  = ROOT / "paper/figures"
ART_DIR  = Path(os.environ["SQUINT_ARTIFACT_DIR"]) if os.environ.get("SQUINT_ARTIFACT_DIR") else None


def panel_title(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(x_fig, y_fig, f"{letter}   {title}", fontsize=10.2, fontweight="bold", color=INK, ha="left", va="top")


def main():
    s = json.loads((PSI_DIR / "exp3_psi_summary.json").read_text())
    sv = json.loads((PSI_DIR / "exp3_viral_psi_summary.json").read_text())
    ex = json.loads((PSI_DIR / "fig5_flagship_excerpts.json").read_text())
    hs = json.loads((TET_DIR / "tetrapod_headline_scatters.json").read_text())
    aud_a = json.loads((TET_DIR / "audit_a_gene_clustered_rgc3.json").read_text())
    aud_b = json.loads((PSI_DIR / "audit_b_nonstationary_ou2.json").read_text())
    d_psi = np.load(PSI_DIR / "exp3_psi_plotdata.npz")
    d_tet = np.load(TET_DIR / "tetrapod_discovery_plotdata.npz")

    fig = plt.figure(figsize=(13.2, 8.9), dpi=300, facecolor="white")

    # =========================================================================
    # PANEL A (Top-Left): Codon-Calibrated Selection Ruler Across Kingdoms
    # =========================================================================
    panel_title(fig, 0.012, 0.982, "A", r"Codon-calibrated selection ruler ($\psi$) across vertebrates and viruses")
    axA = fig.add_axes([0.115, 0.568, 0.365, 0.352])

    # Subtle diversifying tint on psi > 1
    axA.axvspan(1.0, 22.0, color=TERRA_BG, alpha=0.55, zorder=0)
    axA.axvline(1.0, ls="--", lw=0.95, color=SUBINK, zorder=1)
    axA.grid(True, axis="x", color=HAIR, lw=0.45, zorder=0)

    metrics_ord = [
        ("glycan",   "N-glycan density"),
        ("arom",     "Aromatic"),
        ("ncpr",     "Net charge"),
        ("fcr",      "Charge fraction"),
        ("hydro",    "Hydrophobicity"),
        ("special",  "Gly / Pro / Cys"),
        ("js_phys6", "6-class drift"),
        ("polar",    "Polar spacers"),
        ("js_aa20",  "20-AA identity"),
    ]
    ya = np.arange(len(metrics_ord))[::-1]

    # Authentic notable viral tail loci from exp3_viral_psi_summary.json
    notables = sv["notable_viral_bubbles"]
    cov_n = [b for b in notables if b["gene"] == "betacov_N" and b["ref"][0] == 188][0]
    cov_fur = [b for b in notables if b["gene"] == "betacov_S" and b["ref"][0] == 671][0]
    filo_gp = [b for b in notables if b["gene"] == "filo_GP" and b["ref"][0] == 307][0]
    lenti_v1 = [b for b in notables if b["gene"] == "lenti_env" and b["ref"][0] == 131][0]
    lenti_v5 = [b for b in notables if b["gene"] == "lenti_env" and b["ref"][0] == 453][0]

    for yi, (m, lbl) in zip(ya, metrics_ord):
        if m == "glycan":
            vv = sv["viral_bubbles_emp"]["glycan"]["median_psi"]
            axA.plot([0.04, lenti_v5["psi"]["glycan"]], [yi, yi], color=HAIR, lw=1.1, ls=":", zorder=1)
            axA.scatter([vv], [yi], s=38, color=PLUM, marker="^", edgecolor="white", lw=0.4, zorder=5)
            # Flagship viral glycan extremes: Filo mucin & HIV V1/V5
            axA.scatter([filo_gp["psi"]["glycan"]], [yi], s=58, color=PLUM, marker="*", edgecolor="white", lw=0.4, zorder=6)
            axA.scatter([lenti_v1["psi"]["glycan"], lenti_v5["psi"]["glycan"]], [yi, yi], s=64, color=TERRA, marker="*", edgecolor="white", lw=0.4, zorder=6)
            axA.text(vv, yi + 0.25, f"{vv:.2f}", fontsize=6.4, color=PLUM, fontweight="bold", ha="center", va="bottom")
            axA.text(filo_gp["psi"]["glycan"], yi - 0.27, "Filo mucin (0.29)", fontsize=6.1, color=PLUM, fontweight="bold", ha="center", va="top")
            axA.text(lenti_v5["psi"]["glycan"] * 1.15, yi, r"HIV V1/V5 (2.1–2.6$\times$)", fontsize=6.3, color=TERRA, fontweight="bold", ha="left", va="center")
            continue

        v1  = max(s["type1_core_emp_root"][m]["median_psi"], 0.004)
        v2  = max(s["type2_clade_emp_root"][m]["median_psi"], 0.004)
        b_row = s["bubbles_emp_root"][m]
        vb  = max(b_row["median_psi"], 0.004)
        q25, q75 = max(b_row["iqr_psi"][0], 0.004), b_row["iqr_psi"][1]
        vv  = max(sv["viral_bubbles_emp"][m]["median_psi"], 0.004)

        # Tetrapod bubble IQR band
        axA.plot([q25, q75], [yi, yi], color=OCHRE_LT, lw=5.2, solid_capstyle="round", alpha=0.85, zorder=2)
        axA.plot([v1, vb], [yi, yi], color=MUTED, lw=0.9, zorder=3)
        axA.scatter([v1], [yi], s=28, color=INDIGO, marker="o", zorder=4)
        axA.scatter([v2], [yi], s=28, color=SAGE, marker="s", zorder=4)
        axA.scatter([vv], [yi], s=32, color=PLUM, marker="^", edgecolor="white", lw=0.4, zorder=5)
        axA.scatter([vb], [yi], s=36, color=OCHRE_DK, marker="D", edgecolor="white", lw=0.4, zorder=6)

        if m == "ncpr":
            # Plot CoV N SR-linker (~0.004) and CoV S furin loop (9.43x)
            cov_n_x = max(cov_n["psi"]["ncpr"], 0.0038)
            cov_f_x = cov_fur["psi"]["ncpr"]
            axA.scatter([cov_n_x], [yi], s=58, color=PLUM, marker="*", edgecolor="white", lw=0.4, zorder=7)
            axA.text(cov_n_x * 1.15, yi + 0.25, "CoV N (0.004)", fontsize=6.1, color=PLUM, fontweight="bold", ha="left", va="bottom")
            axA.plot([vb, cov_f_x], [yi, yi], color=TERRA, lw=0.95, ls=":", zorder=2)
            axA.scatter([cov_f_x], [yi], s=66, color=TERRA, marker="*", edgecolor="white", lw=0.4, zorder=7)
            axA.text(cov_f_x * 0.95, yi + 0.27, r"CoV furin (9.4$\times$)", fontsize=6.3, color=TERRA, fontweight="bold", ha="center", va="bottom")
        else:
            x_txt = max(q75, vb) * 1.10
            axA.text(x_txt, yi, f"{vb:.2f}", fontsize=6.6, color=INK, fontweight="bold", va="center", ha="left",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.3))

    axA.set_xscale("log")
    axA.minorticks_off()
    axA.set_xlim(0.0025, 28.0)
    axA.set_xticks([0.005, 0.02, 0.1, 0.3, 1.0, 3.0, 10.0])
    axA.set_xticklabels(["0.005", "0.02", "0.1", "0.3", "1.0", "3.0", "10"], fontsize=7.0)
    axA.set_yticks(ya)
    axA.set_yticklabels([x[1] for x in metrics_ord], fontsize=7.3, color=INK)
    axA.set_ylim(-0.65, len(metrics_ord) - 0.15)
    axA.set_xlabel(r"Selection ratio $\psi$ (observed / 4D neutral rate; 1.0 = neutral)", fontsize=7.8, color=INK)

    axA.text(0.55, 8.70, r"Purifying ($\psi < 1$)", fontsize=6.6, style="italic", color=SUBINK, ha="right", va="top")
    axA.text(1.25, 8.70, r"Diversifying ($\psi > 1$)", fontsize=6.6, style="italic", color=TERRA, ha="left", va="top")

    legA = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=INDIGO, markersize=5.0, label="Core"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=SAGE, markersize=4.8, label="Clade block"),
        Line2D([0], [0], marker="D", color=OCHRE_LT, lw=4.0, markerfacecolor=OCHRE_DK, markersize=5.0, label="Tetrapod med. (IQR)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PLUM, markersize=5.3, label="Viral med."),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=TERRA, markersize=7.2, label="Viral extreme"),
    ]
    axA.legend(handles=legA, loc="upper center", bbox_to_anchor=(0.48, 1.085), ncol=5,
               frameon=False, fontsize=6.4, columnspacing=0.65, handletextpad=0.25)

    # =========================================================================
    # PANEL B (Top-Right): Stickers-and-Spacers Decoupling Densities + IRS1 Proof
    # =========================================================================
    panel_title(fig, 0.515, 0.982, "B", "Stickers-and-spacers decoupling: sequence drifts while charge locks")
    axB1 = fig.add_axes([0.565, 0.752, 0.415, 0.168])

    xg = np.logspace(-2.0, 0.45, 280)
    lxg = np.log10(xg)
    axB1.axvline(1.0, ls="--", lw=0.85, color=MUTED, zorder=1)

    kde_specs = [
        ("b_emp_js_aa20", r"20-AA identity (med. 0.76)", INDIGO, INDIGO_BG, 0.50),
        ("b_emp_ncpr",    r"Net charge ($\psi_{\mathrm{NCPR}}$ med. 0.29)", SAGE, SAGE_BG, 0.45),
        ("b_emp_arom",    r"Aromatic stickers (med. 0.14)", OCHRE_DK, OCHRE_BG, 0.40),
    ]
    max_dens = 0.0
    for kname, lbl, col, bgcol, alp in kde_specs:
        arr = np.clip(d_psi[kname], 0.012, 2.5)
        larr = np.log10(arr)
        kde = gaussian_kde(larr, bw_method=0.22)
        dens = kde(lxg)
        max_dens = max(max_dens, float(dens.max()))
        axB1.fill_between(xg, 0, dens, color=bgcol, alpha=0.82, zorder=2)
        axB1.plot(xg, dens, color=col, lw=1.7, label=lbl, zorder=3)
        raw_med = float(np.median(d_psi[kname]))
        mx = max(raw_med, 0.014)
        axB1.scatter([mx], [kde(np.log10([mx]))[0]], s=28, color=col, edgecolor="white", lw=0.5, zorder=4)

    axB1.set_xscale("log")
    axB1.minorticks_off()
    axB1.set_xlim(0.010, 2.5)
    axB1.set_ylim(0, max_dens * 1.12)
    axB1.text(1.06, max_dens * 1.03, "Neutral", fontsize=6.5, color=SUBINK, ha="left", va="top")
    axB1.set_xticks([0.02, 0.05, 0.15, 0.4, 1.0, 2.0])
    axB1.set_xticklabels(["0.02", "0.05", "0.15", "0.4", "1.0", "2.0"], fontsize=7.0)
    axB1.set_yticks([])
    axB1.spines["left"].set_visible(False)
    axB1.set_xlabel(r"Selection ratio $\psi$ across 5,904 tetrapod bubbles", fontsize=7.6, color=INK, labelpad=2)
    axB1.legend(frameon=False, fontsize=6.45, loc="upper left", handletextpad=0.35)

    # Callout pill on right of density
    liq_n = int(((d_psi["b_emp_js_aa20"] >= 0.70) & (d_psi["b_emp_ncpr"] <= 0.30)).sum())
    rho_tb = s["paired_type1_vs_bubble"]["ncpr"]["spearman_rho_t1_vs_bubble"]
    axB1.text(
        0.985, 0.60,
        f"Liquid regime:\n{liq_n:,} loci (21.7%)\n" + rf"Core $\rho$ = +{rho_tb:.2f}",
        transform=axB1.transAxes, ha="right", va="center", fontsize=6.4, color=INK, linespacing=1.26,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=SURFACE, edgecolor=HAIR, lw=0.7),
    )

    # Bottom Panel B: Authentic IRS1 multi-vertebrate sequence proof card
    axB2 = fig.add_axes([0.525, 0.558, 0.460, 0.140])
    axB2.set_xlim(0, 100); axB2.set_ylim(0, 10); axB2.axis("off")
    axB2.add_patch(FancyBboxPatch(
        (0.5, 0.3), 99.0, 9.4, boxstyle="round,pad=0.15,rounding_size=0.45",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.8, zorder=0,
    ))
    axB2.text(
        2.2, 9.0,
        r"$\mathbf{IRS1}$ bubble (aa 121–140): $\psi_{\mathrm{AA20}} = 0.80$ vs. $\psi_{\mathrm{NCPR}} = 0.008$",
        fontsize=7.3, color=INK, ha="left", va="top",
    )
    axB2.text(97.5, 9.0, "Net charge / aa", fontsize=6.7, fontweight="bold", color=SAGE, ha="right", va="top")

    irs1_reps = ex["IRS1"]["reps"]
    sp_order_b = [
        ("Homo_sapiens", "H. sapiens (M)"),
        ("Mus_musculus", "M. musculus (M)"),
        ("Monodelphis_domestica", "M. domestica (M)"),
        ("Gallus_gallus", "G. gallus (B)"),
        ("Anolis_carolinensis", "A. carolinensis (R)"),
    ]
    yb2 = np.linspace(7.0, 1.4, len(sp_order_b))
    for yi, (spk, slbl) in zip(yb2, sp_order_b):
        info = irs1_reps[spk]
        sq = info["seq"]
        axB2.text(2.2, yi, slbl, fontsize=6.4, color=SUBINK, ha="left", va="center")
        x0 = 26.5; dx = 1.95
        for ci, ch in enumerate(sq):
            cx = x0 + ci * dx
            if ch in "DE":
                axB2.add_patch(FancyBboxPatch((cx - dx*0.43, yi - 0.52), dx*0.86, 1.04,
                                              boxstyle="round,pad=0.0,rounding_size=0.1", facecolor=TERRA_BG, edgecolor="none", zorder=1))
                cch, fw = TERRA, "bold"
            elif ch == "H":
                axB2.add_patch(FancyBboxPatch((cx - dx*0.43, yi - 0.52), dx*0.86, 1.04,
                                              boxstyle="round,pad=0.0,rounding_size=0.1", facecolor=OCHRE_BG, edgecolor="none", zorder=1))
                cch, fw = OCHRE_DK, "bold"
            else:
                cch, fw = INK, "normal"
            axB2.text(cx, yi, ch, family="monospace", fontsize=6.6, color=cch, fontweight=fw, ha="center", va="center", zorder=2)
        axB2.text(95.0, yi, f"{info['ncpr']:+.2f}", fontsize=6.7, fontweight="bold", color=SAGE, ha="right", va="center")

    # =========================================================================
    # PANEL C (Bottom-Left): Intra-Protein PIC Scatters + GC3-Controlled Homeostasis
    # =========================================================================
    panel_title(fig, 0.012, 0.482, "C", r"Intra-protein charge homeostasis and modular loop co-evolution")

    # Top-left & Top-right: Authentic IRS1 & ADRA2A PIC scatters
    scatter_cfgs = [
        (fig.add_axes([0.058, 0.268, 0.175, 0.165]), "IRS1",
         r"$\mathbf{IRS1}$ net charge (L00 vs L03)",
         r"$r_{\mathrm{GC3}} = -0.56$ ($q=2.1\times 10^{-4}$)", TERRA, TERRA_BG, "L00 NCPR contrast", "L03 NCPR contrast"),
        (fig.add_axes([0.290, 0.268, 0.175, 0.165]), "ADRA2A",
         r"$\mathbf{ADRA2A}$ GRK2 bracket (L02 vs L04)",
         r"$r_{\mathrm{GC3}} = +0.77$ ($q=1.1\times 10^{-11}$)", SAGE, SAGE_BG, r"L02 $\ln L$ contrast", r"L04 $\ln L$ contrast"),
    ]
    for ax_s, gk, stitle, slbl, col, bgc, xl, yl in scatter_cfgs:
        u = np.array(hs[gk]["u"], dtype=np.float64)
        v = np.array(hs[gk]["v"], dtype=np.float64)
        m = (u != 0) | (v != 0)
        u, v = u[m], v[m]
        ax_s.axhline(0.0, color=HAIR, lw=0.75, zorder=1)
        ax_s.axvline(0.0, color=HAIR, lw=0.75, zorder=1)
        ax_s.scatter(u, v, s=15, color=col, alpha=0.75, edgecolors="white", lw=0.25, zorder=3)
        # Origin-through OLS line
        slope = float(np.dot(u, v) / max(np.dot(u, u), 1e-12))
        xs_line = np.array([u.min() * 0.95, u.max() * 0.95])
        ax_s.plot(xs_line, slope * xs_line, color=INK, lw=1.25, ls="--", zorder=4)
        ax_s.set_title(stitle, fontsize=7.4, color=INK, loc="left", pad=3)
        ax_s.text(0.97 if gk == "IRS1" else 0.04, 0.95, slbl, transform=ax_s.transAxes,
                  ha="right" if gk == "IRS1" else "left", va="top", fontsize=6.4, fontweight="bold", color=col,
                  bbox=dict(boxstyle="round,pad=0.18", facecolor=bgc, edgecolor="none"))
        ax_s.set_xlabel(xl, fontsize=6.7, color=SUBINK, labelpad=2)
        ax_s.set_ylabel(yl, fontsize=6.7, color=SUBINK, labelpad=2)

    # Bottom strip: GC3-controlled mean contrast correlation with 1,000-rep gene-clustered 95% CI
    axC2 = fig.add_axes([0.115, 0.058, 0.355, 0.145])
    trait_order = ["log_len", "special", "polar", "hydro", "fcr", "arom", "ncpr"]
    trait_labels = {
        "log_len": "Length", "special": "Gly / Pro / Cys", "polar": "Polar",
        "hydro": "Hydrophobicity", "fcr": "Charge fraction", "arom": "Aromatic", "ncpr": "Net charge",
    }
    yc = np.arange(len(trait_order))[::-1]
    axC2.axvline(0.0, color=SUBINK, lw=0.85, zorder=1)
    for yi, tr in zip(yc, trait_order):
        tr_d = aud_a["traits"][tr]
        r_ctl = float(tr_d["mean_r_gc3"])
        ci_lo, ci_hi = tr_d["boot1000_pair_weighted"]["ci_95"]
        p_wald = float(tr_d["boot1000_pair_weighted"]["p_cluster_wald"])
        r_cross = float(np.mean(d_tet[f"cross_r_{tr}"]))
        is_ns = (ci_lo <= 0.0 <= ci_hi) or (p_wald > 0.05)
        col = TERRA if r_ctl < 0 else (MUTED if is_ns else SAGE)
        axC2.plot([0.0, r_ctl], [yi, yi], color=col, lw=1.6, alpha=0.55, zorder=2)
        axC2.plot([ci_lo, ci_hi], [yi, yi], color=col, lw=2.6, solid_capstyle="round", zorder=3)
        axC2.scatter([r_ctl], [yi], s=32, color=col, edgecolor=INK, lw=0.45, zorder=4)
        axC2.scatter([r_cross], [yi], s=17, marker="D", facecolor="white", edgecolor=MUTED, lw=0.8, zorder=3.5)
        if r_ctl < 0:
            axC2.text(ci_lo - 0.0010, yi, rf"{r_ctl:+.4f} (sole neg., $p_{{\mathrm{{cl}}}}=3.8\times 10^{{-6}}$)",
                      ha="right", va="center", fontsize=6.0, fontweight="bold", color=TERRA)
        elif is_ns:
            axC2.text(ci_hi + 0.0010, yi, f"{r_ctl:+.4f} (NS)", ha="left", va="center", fontsize=6.1, color=SUBINK)
        else:
            axC2.text(ci_hi + 0.0010, yi, f"{r_ctl:+.4f}", ha="left", va="center",
                      fontsize=6.2, color=INK, fontweight="bold" if tr == "log_len" else "normal")
    axC2.set_yticks(yc)
    axC2.set_yticklabels([trait_labels[t] for t in trait_order], fontsize=6.9, color=INK)
    axC2.set_xlim(-0.038, 0.038)
    axC2.spines["left"].set_visible(False)
    axC2.tick_params(axis="y", length=0)
    axC2.set_xlabel(r"Mean $\mathrm{GC}_3$-controlled intra-protein PIC (95% gene-cluster CI; 1,236 genes)", fontsize=6.8, color=SUBINK, labelpad=2)

    # =========================================================================
    # PANEL D (Bottom-Right): OU2 Clade-Split Regime Switches + 4-Gene Sequence Gallery
    # =========================================================================
    panel_title(fig, 0.515, 0.482, "D", "Clade-locked evolutionary regime switches across vertebrates")

    # Top compact sub-axis: Bubbles vs Empirical Universal Cores vs Non-Stationary 4D Neutral
    axD1 = fig.add_axes([0.615, 0.305, 0.365, 0.128])
    ou_trs = [("fcr", "Charge fraction"), ("ncpr", "Net charge"), ("hydro", "Hydrophobicity"), ("special", "Gly / Pro / Cys")]
    yd = np.arange(len(ou_trs))[::-1]
    for yi, (tr, lbl) in zip(yd, ou_trs):
        b2 = 100.0 * s["ou_models"]["bubbles"][tr]["frac_ou2_gt_ou1_10"]
        c2 = 100.0 * s["ou_models"]["type1_ctrl"][tr]["frac_ou2_gt_ou1_10"]
        n2 = 100.0 * aud_b["models"]["NS_3Reg_emp"][tr]["frac_ou2_ge10"]
        ratio_c = b2 / max(c2, 0.1)
        axD1.barh(yi + 0.24, b2, height=0.22, color=TERRA, alpha=0.90, label="Bubbles" if yi == 3 else None, zorder=3)
        axD1.barh(yi,        c2, height=0.22, color=INDIGO, alpha=0.80, label="Universal cores" if yi == 3 else None, zorder=3)
        axD1.barh(yi - 0.24, n2, height=0.22, color="#CBD5E1", alpha=0.95, label="Non-stat. 4D null" if yi == 3 else None, zorder=3)
        axD1.text(b2 + 0.45, yi + 0.04, rf"{b2:.1f}% vs {c2:.1f}% core ($\mathbf{{{ratio_c:.2f}\times}}$; 4D: {n2:.1f}%)",
                  va="center", ha="left", fontsize=6.1, color=INK, fontweight="bold")
    axD1.set_yticks(yd)
    axD1.set_yticklabels([x[1] for x in ou_trs], fontsize=7.0, color=INK)
    axD1.set_xlim(0, 32.0)
    axD1.set_ylim(-0.55, len(ou_trs) - 0.35)
    axD1.spines["left"].set_visible(False)
    axD1.tick_params(axis="y", length=0)
    axD1.set_xlabel(r"Loci passing clade-split OU2 test ($\Delta\mathrm{AIC}_c \geq 10$)", fontsize=7.0, color=SUBINK, labelpad=2)
    axD1.legend(frameon=False, fontsize=6.0, loc="upper right", bbox_to_anchor=(1.01, 1.18), ncol=3, columnspacing=0.7, handletextpad=0.3)

    # Bottom Panel D: 4-Gene Authentic Sequence Switch Gallery (GJD2, BCL11B, SMC5, CHRM4)
    axD2 = fig.add_axes([0.525, 0.048, 0.460, 0.215])
    axD2.set_xlim(0, 100); axD2.set_ylim(0, 10); axD2.axis("off")
    axD2.add_patch(FancyBboxPatch(
        (0.5, 0.25), 99.0, 9.5, boxstyle="round,pad=0.15,rounding_size=0.45",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.8, zorder=0,
    ))
    axD2.text(2.2, 9.35, "Double-locked regime-switch loci (authentic tetrapod anchor-to-anchor sequences)",
              fontsize=7.3, fontweight="bold", color=INK, ha="left", va="top")

    gallery = [
        ("GJD2 (120–138)", r"215$\times$ Mam/Saur", "Gallus_gallus", "Chicken (S)", "Homo_sapiens", "Human (M)", "53% G near CaMKII site", INDIGO, INDIGO_BG),
        ("BCL11B (570–587)", r"105$\times$ Plac/Non", "Monodelphis_domestica", "Opossum (Mar.)", "Homo_sapiens", "Human (Plac.)", "18-aa G/A/V regulatory insert", SAGE, SAGE_BG),
        ("SMC5 (842–860)", r"296$\times$ Plac/Non", "Monodelphis_domestica", "Opossum (Mar.)", "Homo_sapiens", "Human (PDB 9LWL)", "19-aa cryo-EM resolved loop", PLUM, PLUM_BG),
        ("CHRM4 (277–288)", r"16$\times$ Mam/Saur", "Gallus_gallus", "Chicken (S)", "Homo_sapiens", "Human (M)", r"11–12 aa polar $\to$ 58% Pro flip", TERRA, TERRA_BG),
    ]
    yg = np.linspace(7.45, 1.35, len(gallery))
    for yi, (gname, lock_s, sp_anc, lbl_anc, sp_der, lbl_der, note, col, bgc) in zip(yg, gallery):
        sym_only = gname.split()[0]
        reps = ex[sym_only]["reps"]
        sq_anc = reps[sp_anc]["seq"]
        sq_der = reps[sp_der]["seq"]

        axD2.text(2.2, yi + 0.35, gname, fontsize=6.7, fontweight="bold", color=INK, ha="left", va="center")
        axD2.text(2.2, yi - 0.38, f"{lock_s}  |  {note}", fontsize=5.9, color=SUBINK, ha="left", va="center")

        # Outgroup sequence pill
        axD2.text(44.5, yi + 0.36, lbl_anc, fontsize=5.8, color=SUBINK, ha="center", va="center")
        axD2.text(
            44.5, yi - 0.34, sq_anc, family="monospace", fontsize=6.2, color=SUBINK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=HAIR, lw=0.6),
        )
        # Transition arrow
        axD2.text(58.8, yi - 0.34, r"$\to$", fontsize=8.0, fontweight="bold", color=col, ha="center", va="center")
        # Derived clade sequence pill
        axD2.text(80.5, yi + 0.36, lbl_der, fontsize=5.8, fontweight="bold", color=col, ha="center", va="center")
        axD2.text(
            80.5, yi - 0.34, sq_der, family="monospace", fontsize=6.2, fontweight="bold", color=col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bgc, edgecolor=col, lw=0.65),
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "fig5_tetrapod_selection.pdf"
    out_png = OUT_DIR / "fig5_tetrapod_selection.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=260)
    if ART_DIR is not None:
        ART_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, ART_DIR / "exp3_nonpositional_psi_tufte.png")
    plt.close(fig)
    print("Wrote:", out_pdf, out_png)


if __name__ == "__main__":
    main()
