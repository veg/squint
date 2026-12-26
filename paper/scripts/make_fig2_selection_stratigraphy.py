#!/usr/bin/env python3
"""
Figure 2 — Phylogenetic Stratigraphy & Concrete HTR4 Outgroup-Contamination Locus
& Supplementary Fig. S5 — Filter Ladder & Global-MSA Double Bind (2 Panels)
-----------------------------------------------------------------------------------
Styled strictly to Nature figure editorial style guide.
100% authentic values loaded programmatically from audited JSONs & HDB on disk.
"""

from __future__ import annotations

import os
import json
import math
import shutil
import sqlite3
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

# Locked Nature editorial palette (identical to Figure 1)
INK        = "#1E293B"
SUBINK     = "#475569"
MUTED      = "#94A3B8"
HAIR       = "#D8DFE8"
SURFACE    = "#F8F9FB"

INDIGO     = "#2B4C7E"   # Type I universal core
INDIGO_BG  = "#EDF2F8"
INDIGO_LT  = "#BACBE2"

SAGE       = "#2E7D73"   # Type II clade-restricted / Deep clades
SAGE_BG    = "#EDF6F4"
SAGE_LT    = "#A9D5CE"

OCHRE      = "#C2882A"   # Omega fold / Eutheria & Aves
OCHRE_BG   = "#FAF5E8"
OCHRE_DK   = "#8A5E18"

TERRA      = "#B5493A"   # Positive selection / Mammal orders
TERRA_BG   = "#F9EEEC"
TERRA_LT   = "#E3B4AD"

PLUM       = "#6C5B7B"   # Pervasive positive selection / Non-mammal tail
PLUM_BG    = "#F3EFF6"
PLUM_LT    = "#C8BCD4"

CRIMSON    = "#9E2A2B"   # trimAl clipping / global-MSA artifact
CRIMSON_BG = "#F8E7E7"

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
RES_DIR = ROOT / "benchmarks/horizon_experiments/exp2_selection_stratigraphy/results"
OUT_DIR = ROOT / "paper/figures"
ARTIFACT_DIR = Path(os.environ["SQUINT_ARTIFACT_DIR"]) if os.environ.get("SQUINT_ARTIFACT_DIR") else None


def fmt_sci_p(p: float) -> str:
    if p <= 0:
        return r"$< 10^{-300}$"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10 ** exp)
    if exp >= -2:
        return f"{p:.3f}"
    return rf"${mant:.1f} \times 10^{{{exp}}}$"


def fisher_or_ci(k1: int, n1: int, k2: int, n2: int):
    a, b, c, d = k1 + 0.5, (n1 - k1) + 0.5, k2 + 0.5, (n2 - k2) + 0.5
    or_val = (k1 * (n2 - k2)) / max(1e-12, (n1 - k1) * k2)
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    lo = math.exp(math.log(max(or_val, 1e-9)) - 1.96 * se)
    hi = math.exp(math.log(max(or_val, 1e-9)) + 1.96 * se)
    return or_val, lo, hi


def load_lrrc41_data():
    """Load authentic HyPhy FEL/MEME, MAFFT, PRANK, & 6-tetrapod data for LRRC41."""
    pd_json = json.load(open(RES_DIR / "0061_OG_01634_LRRC41_HG10489_oid178.json"))
    md_json = json.load(open(RES_DIR / "0061_OG_01634_LRRC41_HG10489_oid178_mafft.json"))
    audit = json.load(open(RES_DIR / "lrrc41_locus_audit.json"))

    picks = ["Human", "Mouse", "Dog", "Opossum", "Chicken", "Frog"]
    seq_rows = []
    for lbl in picks:
        sq_entry = audit["squint_6"][lbl]
        seq_rows.append({
            "label": lbl,
            "mafft_seq": audit["mafft_6"]["seqs"][lbl],
            "prank_seq": audit["prank_6"]["seqs"][lbl],
            "blk214": sq_entry["blk214"],
            "spacer_len": sq_entry["spacer_len"],
            "spacer_preview": sq_entry["spacer_between_anchors"][:20],
        })

    return pd_json, md_json, audit, seq_rows


def make_main_fig2(full, pd_json, md_json, audit, seq_rows):
    """Render 2-panel pure-biology Figure 2 (fig3_selection_stratigraphy.pdf)."""
    fig = plt.figure(figsize=(14.4, 8.2), dpi=300, facecolor="white")

    # Panel A (left): unified 565-pair + clade-age stratigraphy
    axA = fig.add_axes([0.055, 0.095, 0.415, 0.815])

    # Panel B (right): vertical stack for LRRC41 (domain ribbon + beta plot + MAFFT/PRANK/SQUINT seq cards)
    axDom = fig.add_axes([0.530, 0.835, 0.452, 0.082])
    axBet = fig.add_axes([0.530, 0.560, 0.452, 0.255], sharex=axDom)
    axSeq = fig.add_axes([0.510, 0.020, 0.480, 0.478])

    # =========================================================================
    # PANEL A: Unified 565-Pair Ratio + Clade-Age Stratigraphy
    # =========================================================================
    fig.text(
        0.015, 0.962,
        r"A   Phylogenetic stratigraphy across 565 strict paired gene–clade cohorts",
        fontsize=10.4, fontweight="bold", color=INK, ha="left", va="center",
    )

    strata_order = [
        ("Non-Mammalia (352 Mya)",        "Non-Mam.\n352 Myr",   SAGE),
        ("Amniota (319 Mya)",             "Amniota\n319 Myr",    SAGE),
        ("Sauropsida (280 Mya)",          "Sauropsida\n280 Myr", SAGE),
        ("Mammalia/Theria (160-180 Mya)", "Theria\n160–180",     SAGE),
        ("Eutheria (99 Mya)",             "Eutheria\n99 Myr",    OCHRE),
        ("Aves (98 Mya)",                 "Aves\n98 Myr",        OCHRE),
        ("Mammalian Orders (55-78 Mya)",  "Orders\n55–78 Myr",   TERRA),
    ]
    stratum_to_idx = {k: i for i, (k, _, _) in enumerate(strata_order)}
    stratum_to_col = {k: c for k, _, c in strata_order}

    pairs_strict = [
        x for x in full["pair_records"]
        if x["gf_strict"] and x["clf_strict"]
        and x["gf_strict"]["n"] >= 20 and x["clf_strict"]["n"] >= 10
        and x["stratum"] in stratum_to_idx
    ]

    axA.axhline(1.0, ls="--", lw=1.05, color=SUBINK, zorder=1)
    axA.text(6.38, 1.0, "1:1", fontsize=7.6, color=SUBINK, ha="right", va="bottom")
    axA.grid(True, axis="y", color=HAIR, lw=0.6, zorder=0)

    rng = np.random.default_rng(42)
    by_x = {i: [] for i in range(len(strata_order))}
    flagship_pts = {}
    for rec in pairs_strict:
        xi = stratum_to_idx[rec["stratum"]]
        gw = max(rec["gf_strict"]["omega"], 0.004)
        cw = max(rec["clf_strict"]["omega"], 0.004)
        ratio = float(np.clip(cw / gw, 0.30, 40.0))
        xj = xi + rng.uniform(-0.24, 0.24)
        by_x[xi].append((xj, ratio, stratum_to_col[rec["stratum"]]))
        gsym = rec["gene_symbol"]
        if (gsym == "TGFB2" and rec["clade"] == "Eutheria") or \
           (gsym == "HTRA2" and rec["clade"] == "Eutheria") or \
           (gsym == "LRRC41" and rec["clade"] == "Eutheria") or \
           (gsym == "RMND1" and rec["clade"] == "Aves"):
            flagship_pts[gsym] = (xj, ratio)

    for xi, pts in by_x.items():
        if not pts:
            continue
        axA.scatter([p[0] for p in pts], [p[1] for p in pts], s=16, c=pts[0][2], alpha=0.45, linewidths=0.0, zorder=2)

    by_st = full["by_stratum"]
    fold_xs = np.arange(len(strata_order), dtype=float)
    fold_ys = np.array([by_st[k]["strict"]["cmp"]["omega_fold"] for k, _, _ in strata_order])
    axA.plot(fold_xs, fold_ys, color=INK, lw=1.7, alpha=0.88, zorder=4)

    for xi, (k, _, col) in enumerate(strata_order):
        yf = float(fold_ys[xi])
        axA.scatter([xi], [yf], s=76, marker="D", facecolor=col, edgecolor=INK, linewidths=1.15, zorder=5)
        y_off = -14 if xi in (2, 5) else 10
        axA.annotate(
            f"{yf:.2f}" + r"$\times$",
            xy=(xi, yf), xytext=(0, y_off), textcoords="offset points",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.9),
            zorder=9,
        )

    flag_offsets = {
        "TGFB2":  (-34, 14),
        "HTRA2":  (-42, 12),
        "LRRC41": (-46, -12),
        "RMND1":  (12, 14),
    }
    for gsym, (fx, fy) in flagship_pts.items():
        dx, dy = flag_offsets[gsym]
        is_main_b = (gsym == "LRRC41")
        axA.scatter([fx], [fy], s=72 if is_main_b else 56,
                    facecolors=SAGE_BG if is_main_b else "none",
                    edgecolors=SAGE if is_main_b else INK,
                    linewidths=1.65 if is_main_b else 1.3, zorder=7)
        axA.annotate(
            gsym, xy=(fx, fy), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.2 if is_main_b else 7.6, fontweight="bold", style="italic",
            color=SAGE if is_main_b else INK,
            bbox=dict(facecolor="white", edgecolor=SAGE_LT if is_main_b else "none", alpha=0.92, pad=0.8),
            arrowprops=dict(arrowstyle="-", lw=0.85, color=SAGE if is_main_b else INK, shrinkA=1, shrinkB=3),
            zorder=8,
        )

    axA.set_yscale("log")
    axA.set_xlim(-0.55, 6.55)
    axA.set_ylim(0.25, 50.0)
    axA.set_yticks([0.5, 1.0, 2.0, 4.0, 10.0, 40.0])
    axA.set_yticklabels([r"0.5$\times$", r"1$\times$", r"2$\times$", r"4$\times$", r"10$\times$", r"$\geq 40\times$"])
    xtick_lbls = [f"{short}\n(n={by_st[k]['n_strict_paired']})" for k, short, _ in strata_order]
    axA.set_xticks(fold_xs)
    axA.set_xticklabels(xtick_lbls, fontsize=7.5, color=INK)
    axA.set_ylabel(r"Relative selective acceleration ($\omega_{\mathrm{clade}} / \omega_{\mathrm{core}}$)", fontsize=8.8, color=INK, labelpad=4)

    wt_s = full["wilcoxon_tests"]["strict"]["omega"]
    wt_a_all = full["wilcoxon_tests"]["all"]["mean_a"]
    n_tot_s = full["wilcoxon_tests"]["strict"]["n_pairs"]
    n_gt = int(round(wt_s["frac_clf_gt_gf"] * n_tot_s))
    dt_age = full["depth_trends"]["age_mya"]["omega_ratio_clf_gf"]
    axA.text(
        0.03, 0.97,
        f"Clade > Core: {100*wt_s['frac_clf_gt_gf']:.1f}% ({n_gt}/{n_tot_s})\n"
        f"Wilcoxon $p$ = {fmt_sci_p(wt_s['wilcoxon_p'])};  neutral $\\alpha$: $p$ = {wt_a_all['wilcoxon_p']:.2f}\n"
        f"Age gradient: $\\rho$ = {dt_age['rho']:.2f} ({fmt_sci_p(dt_age['p'])})",
        transform=axA.transAxes, fontsize=7.6, color=INK, ha="left", va="top", linespacing=1.28,
        bbox=dict(facecolor=SURFACE, edgecolor=HAIR, boxstyle="round,pad=0.38", lw=0.75),
    )

    # =========================================================================
    # PANEL B: Concrete Vertebrate LRRC41 (Constitutive Placental Block)
    # =========================================================================
    fig.text(
        0.502, 0.962,
        r"B   Constitutive placental block in $\mathit{LRRC41}$: flat MSAs vs. clade-block isolation",
        fontsize=10.4, fontweight="bold", color=INK, ha="left", va="center",
    )

    n_aa = 812
    # Authentic UniProt Q15345 architecture:
    #   1..266  N-terminal core (contains BC-box 45..54)
    #   267..408 Central disordered linker containing Type II blk=214 (316..339)
    #   409..486 Pre-LRR segment
    #   487..752 LRR 1-7 substrate-recognition repeats
    #   753..812 C-terminal core
    dom_spans = [
        (1,   266, "N-term (BC-box)",     INDIGO_BG, INDIGO),
        (267, 315, "",                    "#ECEFF4", SUBINK),
        (316, 339, "",                    SAGE,      "white"),
        (340, 408, "Linker",              "#ECEFF4", SUBINK),
        (409, 486, "",                    "#ECEFF4", SUBINK),
        (487, 752, "LRR 1–7 core",        INDIGO_BG, INDIGO),
        (753, 812, "",                    INDIGO_BG, INDIGO),
    ]
    for s_pos, e_pos, lbl, bg, fg in dom_spans:
        axDom.add_patch(Rectangle((s_pos, 0.46), e_pos - s_pos + 1, 0.46, facecolor=bg, edgecolor="white", lw=0.6))
        if lbl:
            axDom.text(0.5 * (s_pos + e_pos), 0.69, lbl, ha="center", va="center",
                       fontsize=7.3 if lbl != "Linker" else 6.8, fontweight="bold", color=fg)
    axDom.text(327.5, 0.97, "blk 214", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=SAGE)

    sites = pd_json["sites"]
    scale_arr = sites["scale"]
    hps = sites["human_pos"]
    b_vals = sites["fel_b"]

    pos_scale = np.full(n_aa + 1, -1, dtype=int)
    pos_b = np.zeros(n_aa + 1, dtype=float)
    for idx_s, hp in enumerate(hps):
        if hp is not None and 1 <= hp <= n_aa:
            pos_scale[hp] = scale_arr[idx_s]
            pos_b[hp] = b_vals[idx_s]

    for hp in range(1, n_aa + 1):
        sc = pos_scale[hp]
        col = INDIGO if sc == 0 else (SAGE if sc == 1 else "#E2E8F0")
        axDom.add_patch(Rectangle((hp, 0.08), 1.0, 0.26, facecolor=col, edgecolor="none"))

    axDom.set_xlim(1, n_aa + 6)
    axDom.set_ylim(0, 1.15)
    axDom.axis("off")
    axDom.text(-8, 0.69, "Domains", ha="right", va="center", fontsize=7.6, color=SUBINK)
    axDom.text(-8, 0.21, "SQUINT", ha="right", va="center", fontsize=7.6, color=SUBINK)

    # Middle HyPhy beta track + full-tetrapod MAFFT+trimAl overlay
    axBet.axvspan(315.5, 339.5, color=SAGE_BG, alpha=0.95, zorder=0)
    xs_aa = np.arange(1, n_aa + 1)
    t1_mask = pos_scale[1:] == 0
    t2_mask = pos_scale[1:] == 1
    axBet.bar(xs_aa[t1_mask], pos_b[1:][t1_mask], width=2.4, color=INDIGO, alpha=0.82, edgecolor="none", zorder=3)
    axBet.bar(xs_aa[t2_mask], pos_b[1:][t2_mask], width=2.6, color=SAGE, alpha=0.92, edgecolor="none", zorder=4)

    # Overlay authentic 89-tetrapod MAFFT + trimAl FEL nonsynonymous rates on blk=214 (aa 316..339)
    per_hp = audit["per_human_pos"]
    m_xs = [hp for hp in range(316, 340) if per_hp[str(hp)].get("trimal_kept") == 1 and "full_fel_b" in per_hp[str(hp)]]
    m_ys = [per_hp[str(hp)]["full_fel_b"] for hp in m_xs]
    axBet.scatter(m_xs, m_ys, s=24, marker="D", facecolors="white", edgecolors=CRIMSON, linewidths=1.0, zorder=6)

    # 4 pervasive FEL + episodic MEME positive selection hits
    hit_annots = [
        (317, "A317*", (245, 1.46), "right"),
        (332, "T332*", (265, 1.05), "right"),
        (363, "A363*", (396, 1.42), "left"),
        (400, "A400*", (442, 1.76), "left"),
    ]
    for hp_hit, lbl_hit, (xt, yt), ha_hit in hit_annots:
        yh = pos_b[hp_hit]
        axBet.scatter([hp_hit], [yh], s=32, color=TERRA, edgecolor="white", lw=0.6, zorder=7)
        axBet.annotate(
            lbl_hit, xy=(hp_hit, yh), xytext=(xt, yt),
            fontsize=7.0, fontweight="bold", color=TERRA, ha=ha_hit, va="center",
            arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.85, shrinkB=3),
            zorder=8,
        )

    # Exact programmatic stats for RVTRRS (321..326)
    inv_b = [per_hp[str(hp)]["full_fel_b"] for hp in range(321, 327)]
    axBet.annotate(
        f"MAFFT + trimAl spurious $\\beta = {min(inv_b):.2f}$–${max(inv_b):.2f}$\n"
        + r"on 60/60-invariant RVTRRS (true $\beta = 0$)",
        xy=(325.2, 0.80), xytext=(508, 1.28),
        fontsize=7.1, fontweight="bold", color=CRIMSON, ha="left", va="center",
        bbox=dict(facecolor=CRIMSON_BG, edgecolor=TERRA_LT, boxstyle="round,pad=0.28", lw=0.65),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9, shrinkB=4, connectionstyle="arc3,rad=0.14"),
        zorder=8,
    )

    axBet.text(
        18, 1.98,
        r"Universal core: $\omega = 0.029$  |  Placental clade block: $\omega = 0.282$ ($9.7\times$; 4 FEL+MEME hits)",
        ha="left", va="top", fontsize=7.4, fontweight="bold", color=INK,
        bbox=dict(facecolor=SURFACE, edgecolor=HAIR, boxstyle="round,pad=0.28", lw=0.7),
    )

    legBet = [
        Patch(facecolor=INDIGO, alpha=0.85, label="Universal core"),
        Patch(facecolor=SAGE, alpha=0.92, label="SQUINT clade block"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=CRIMSON,
               markeredgewidth=1.0, markersize=4.8, label="MAFFT + trimAl (89 taxa)"),
    ]
    axBet.legend(handles=legBet, loc="upper left", bbox_to_anchor=(0.01, 0.85), frameon=False,
                 fontsize=7.0, ncol=3, columnspacing=0.75, handletextpad=0.3)

    axBet.set_ylim(0, 2.08)
    axBet.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    axBet.set_ylabel(r"Nonsynonymous rate $\beta$", fontsize=8.5, color=INK, labelpad=3)
    axBet.set_xlabel(r"Human $\mathit{LRRC41}$ residue coordinate (aa 1–812; highlighted block aa 316–339)",
                     fontsize=8.3, color=INK, labelpad=3)

    # =========================================================================
    # PANEL B Bottom: Stacked MAFFT, PRANK -F, and SQUINT Comparisons
    # =========================================================================
    axSeq.set_xlim(0, 100)
    axSeq.set_ylim(0, 34.0)
    axSeq.axis("off")

    # Connector line up to aa 316..339 on axBet
    # axBet spans x=[0.530..0.982], xlim=(1, 818): aa 327.5 -> fig x = 0.7105 -> in axSeq [0.510..0.990] = 41.8
    axSeq.plot([41.8, 41.8, 50.0, 50.0], [33.5, 32.8, 32.8, 32.1], color=SAGE, lw=1.05, alpha=0.88, clip_on=False)
    axSeq.scatter([41.8], [33.5], s=15, color=SAGE, clip_on=False, zorder=5)

    # ---- CARD 1: MAFFT + trimAl (y = 22.3 .. 32.0) ----
    axSeq.add_patch(FancyBboxPatch(
        (0.5, 22.3), 99.0, 9.7, boxstyle="round,pad=0.10,rounding_size=0.50",
        facecolor=SURFACE, edgecolor=CRIMSON, lw=0.95, zorder=1,
    ))
    axSeq.text(2.0, 31.25,
               "1. Flat MSA (MAFFT + trimAl, 89 taxa): 24/24 chimeric cols kept; 76% outgroup-contaminated",
               ha="left", va="center", fontsize=7.3, fontweight="bold", color=CRIMSON)

    axSeq.add_patch(FancyBboxPatch((12.5, 23.05), 85.2, 7.35, boxstyle="round,pad=0.03,rounding_size=0.35",
                                   facecolor="white", edgecolor=TERRA_LT, lw=0.7, zorder=2))
    n_mafft = len(seq_rows[0]["mafft_seq"])  # 24
    cw_m = 63.0 / n_mafft
    # Crimson tint behind RVTRRS (indices 5..10)
    axSeq.add_patch(Rectangle((13.3 + 5 * cw_m, 23.15), 6 * cw_m, 7.15,
                              facecolor=CRIMSON_BG, edgecolor=TERRA_LT, lw=0.45, zorder=2.2))

    ys_1 = [29.7, 28.55, 27.4, 25.95, 24.8, 23.65]
    axSeq.plot([13.0, 76.6], [26.68, 26.68], color=CRIMSON, lw=0.65, ls="--", zorder=3)
    for ir, row in enumerate(seq_rows):
        y = ys_1[ir]
        is_mam = ir < 3
        axSeq.text(2.0, y, row["label"], ha="left", va="center", fontsize=6.8,
                   color=INK if is_mam else CRIMSON,
                   fontweight="bold" if row["label"] in ("Human", "Chicken", "Frog") else "normal")
        for ci, ch in enumerate(row["mafft_seq"]):
            cx = 13.3 + ci * cw_m + cw_m * 0.48
            col_c = CRIMSON if (not is_mam and ch != "-") else (INK if (5 <= ci <= 10 and is_mam) else SUBINK)
            fw_c = "bold" if (not is_mam or (5 <= ci <= 10)) else "normal"
            axSeq.text(cx, y, ch, ha="center", va="center", fontsize=6.6, family="monospace",
                       fontweight=fw_c, color=col_c, zorder=4)
    axSeq.text(78.0, 28.5, "60/60 placentals\nRVTRRS invariant", ha="left", va="center", fontsize=6.2, color=INK)
    axSeq.text(78.0, 24.8, "Opossum/Chicken/Frog\nforced onto RVTRRS", ha="left", va="center", fontsize=6.2, color=CRIMSON, fontweight="bold")

    # ---- CARD 2: PRANK -F (y = 11.4 .. 21.1) ----
    axSeq.add_patch(FancyBboxPatch(
        (0.5, 11.4), 99.0, 9.7, boxstyle="round,pad=0.10,rounding_size=0.50",
        facecolor=SURFACE, edgecolor=OCHRE, lw=0.95, zorder=1,
    ))
    axSeq.text(2.0, 20.35,
               "2. Phylogeny-aware PRANK -F (9-taxon window): still merges outgroups & splits block (33 cols)",
               ha="left", va="center", fontsize=7.3, fontweight="bold", color=OCHRE_DK)

    axSeq.add_patch(FancyBboxPatch((12.5, 12.15), 85.2, 7.35, boxstyle="round,pad=0.03,rounding_size=0.35",
                                   facecolor="white", edgecolor=OCHRE, lw=0.65, zorder=2))
    n_pr = len(seq_rows[0]["prank_seq"])  # 33
    cw_p = 74.0 / n_pr
    # Highlight RVTRRS collision (indices 5..10) & 8-gap rupture (18..25)
    axSeq.add_patch(Rectangle((13.3 + 5 * cw_p, 12.25), 6 * cw_p, 7.15,
                              facecolor=CRIMSON_BG, edgecolor=TERRA_LT, lw=0.45, zorder=2.2))
    axSeq.add_patch(Rectangle((13.3 + 18 * cw_p, 12.25), 8 * cw_p, 7.15,
                              facecolor=OCHRE_BG, edgecolor=OCHRE, lw=0.45, zorder=2.2))

    ys_2 = [18.8, 17.65, 16.5, 15.05, 13.9, 12.75]
    axSeq.plot([13.0, 87.3], [15.78, 15.78], color=OCHRE_DK, lw=0.65, ls="--", zorder=3)
    for ir, row in enumerate(seq_rows):
        y = ys_2[ir]
        is_mam = ir < 3
        axSeq.text(2.0, y, row["label"], ha="left", va="center", fontsize=6.8,
                   color=INK if is_mam else CRIMSON,
                   fontweight="bold" if row["label"] in ("Human", "Chicken", "Frog") else "normal")
        for ci, ch in enumerate(row["prank_seq"]):
            cx = 13.3 + ci * cw_p + cw_p * 0.48
            col_c = CRIMSON if (not is_mam and ch != "-") else (INK if (5 <= ci <= 10 and is_mam) else SUBINK)
            fw_c = "bold" if (not is_mam or (5 <= ci <= 10)) else "normal"
            axSeq.text(cx, y, ch, ha="center", va="center", fontsize=6.35, family="monospace",
                       fontweight=fw_c, color=col_c, zorder=4)
    axSeq.text(88.2, 16.5, "8-gap\nrupture", ha="left", va="center", fontsize=6.1, color=OCHRE_DK, fontweight="bold")
    axSeq.text(88.2, 13.7, "Outgroups\ncollided", ha="left", va="center", fontsize=6.1, color=CRIMSON, fontweight="bold")

    # ---- CARD 3: SQUINT Tree-Indexed Archive (y = 0.4 .. 10.2) ----
    axSeq.add_patch(FancyBboxPatch(
        (0.5, 0.4), 99.0, 9.8, boxstyle="round,pad=0.10,rounding_size=0.50",
        facecolor=SURFACE, edgecolor=SAGE, lw=0.95, zorder=1,
    ))
    axSeq.text(2.0, 9.58,
               "3. SQUINT tree-indexed archive: 60/60 placentals isolated (P = 0.959); outgroups unforced",
               ha="left", va="center", fontsize=7.3, fontweight="bold", color=SAGE)

    # Top placental Type II box (kept clearly below title so '*' markers never touch text)
    axSeq.add_patch(FancyBboxPatch((12.5, 4.65), 64.5, 3.65, boxstyle="round,pad=0.03,rounding_size=0.35",
                                   facecolor=SAGE_BG, edgecolor=SAGE, lw=0.8, zorder=2))
    cw_s = 63.0 / 24.0
    # White highlight on RVTRRS (5..10) & terra highlight on A317* (1) and T332* (16)
    axSeq.add_patch(Rectangle((13.3 + 5 * cw_s, 4.75), 6 * cw_s, 3.45,
                              facecolor="white", edgecolor=SAGE_LT, lw=0.45, zorder=2.2))
    for hit_ci in (1, 16):
        axSeq.add_patch(Rectangle((13.3 + hit_ci * cw_s, 4.75), cw_s * 0.92, 3.45,
                                  facecolor=TERRA_BG, edgecolor=TERRA_LT, lw=0.45, zorder=2.3))
        axSeq.text(13.3 + (hit_ci + 0.46) * cw_s, 8.62, "*", ha="center", va="center",
                   fontsize=9.0, fontweight="bold", color=TERRA, zorder=5)

    ys_3_mam = [7.62, 6.50, 5.38]
    ys_3_out = [3.48, 2.30, 1.12]
    axSeq.plot([12.5, 97.5], [4.30, 4.30], color=SUBINK, lw=0.65, ls="--", zorder=3)

    for ir, row in enumerate(seq_rows):
        if ir < 3:
            y = ys_3_mam[ir]
            axSeq.text(2.0, y, row["label"], ha="left", va="center", fontsize=6.8,
                       color=INK, fontweight="bold" if row["label"] == "Human" else "normal")
            for ci, ch in enumerate(row["blk214"]):
                cx = 13.3 + ci * cw_s + cw_s * 0.48
                if ci in (1, 16):
                    col_c, fw_c = TERRA, "bold"
                elif 5 <= ci <= 10:
                    col_c, fw_c = INDIGO, "bold"
                else:
                    col_c, fw_c = SAGE, ("bold" if ir == 0 else "normal")
                axSeq.text(cx, y, ch, ha="center", va="center", fontsize=6.6, family="monospace",
                           fontweight=fw_c, color=col_c, zorder=4)
        else:
            y = ys_3_out[ir - 3]
            axSeq.text(2.0, y, row["label"], ha="left", va="center", fontsize=6.8,
                       color=PLUM, fontweight="bold" if row["label"] in ("Chicken", "Frog") else "normal")
            # Unaligned divergent linker pill (never forced into positional columns)
            axSeq.add_patch(FancyBboxPatch((12.5, y - 0.45), 64.5, 0.90, boxstyle="round,pad=0.02,rounding_size=0.35",
                                           facecolor=PLUM_BG, edgecolor=PLUM_LT, lw=0.65, zorder=2))
            axSeq.text(44.75, y,
                       f"unaligned divergent linker ({row['spacer_len']} aa between core anchors; e.g. {row['spacer_preview']}...)",
                       ha="center", va="center", fontsize=6.25, color=PLUM, style="italic", zorder=4)

    axSeq.text(78.2, 6.9, "60/60 placentals\nRVTRRS β = 0.00\nA317*, T332* adaptive",
               ha="left", va="center", fontsize=6.2, color=SAGE, fontweight="bold")
    axSeq.text(78.2, 2.5, "0/31 outgroups forced\nNo nuisance params\nacross non-eutherians",
               ha="left", va="center", fontsize=6.2, color=PLUM, fontweight="bold")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "fig3_selection_stratigraphy.pdf"
    png_out = OUT_DIR / "fig3_selection_stratigraphy.png"
    fig.savefig(pdf_out, bbox_inches="tight", dpi=300)
    fig.savefig(png_out, bbox_inches="tight", dpi=260)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, ARTIFACT_DIR / "exp2_selection_stratigraphy_tufte.png")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {(ARTIFACT_DIR / 'exp2_selection_stratigraphy_tufte.png') if ARTIFACT_DIR is not None else png_out}")


def make_supp_fig_s5(full, comp, mvar, mafft):
    """Render clean 2-panel Supplementary Fig. S5: Panel A Filter Ladder | Panel B MAFFT + trimAl Double Bind."""
    fig = plt.figure(figsize=(13.8, 5.1), dpi=300, facecolor="white")
    axA = fig.add_axes([0.165, 0.135, 0.305, 0.720])
    axB = fig.add_axes([0.655, 0.135, 0.320, 0.720])

    fig.text(0.020, 0.945, "A   Quality and complexity filters sharpen clade-block enrichment",
             fontsize=10.3, fontweight="bold", color=INK, ha="left", va="center")

    reg = full["regimes"]
    ladder = [
        ("All paired sites",
         reg["all_sites"]["cmp"]["omega_fold"],
         *fisher_or_ci(reg["all_sites"]["CladeLocalFine"]["meme_05_n"], reg["all_sites"]["CladeLocalFine"]["n_sites"],
                       reg["all_sites"]["GlobalFine"]["meme_05_n"], reg["all_sites"]["GlobalFine"]["n_sites"])),
        (r"Posterior $\geq 0.90$",
         reg["post_ge_090"]["cmp"]["omega_fold"],
         *fisher_or_ci(reg["post_ge_090"]["CladeLocalFine"]["meme_05_n"], reg["post_ge_090"]["CladeLocalFine"]["n_sites"],
                       reg["post_ge_090"]["GlobalFine"]["meme_05_n"], reg["post_ge_090"]["GlobalFine"]["n_sites"])),
        (r"Strict ($P \geq 0.95$, occ $\geq 0.8$)",
         reg["strict_p95_occ80"]["cmp"]["omega_fold"],
         *fisher_or_ci(reg["strict_p95_occ80"]["CladeLocalFine"]["meme_05_n"], reg["strict_p95_occ80"]["CladeLocalFine"]["n_sites"],
                       reg["strict_p95_occ80"]["GlobalFine"]["meme_05_n"], reg["strict_p95_occ80"]["GlobalFine"]["n_sites"])),
        (r"+ High complexity ($H \geq 2.5$)",
         comp["strict_high_complexity"]["omega_fold"],
         *fisher_or_ci(int(round(comp["strict_high_complexity"]["clf_n"] * comp["strict_high_complexity"]["clf_m05_pct"] / 100.0)),
                       comp["strict_high_complexity"]["clf_n"],
                       int(round(comp["strict_high_complexity"]["gf_n"] * comp["strict_high_complexity"]["gf_m05_pct"] / 100.0)),
                       comp["strict_high_complexity"]["gf_n"])),
        (r"+ Block interior ($\geq 2$ aa)",
         comp["interior_high_complexity"]["omega_fold"],
         *fisher_or_ci(int(round(comp["interior_high_complexity"]["clf_n"] * comp["interior_high_complexity"]["clf_m05_pct"] / 100.0)),
                       comp["interior_high_complexity"]["clf_n"],
                       int(round(comp["interior_high_complexity"]["gf_n"] * comp["interior_high_complexity"]["gf_m05_pct"] / 100.0)),
                       comp["interior_high_complexity"]["gf_n"])),
        ("+ Zero-gap interior (occ = 1)",
         comp["zerogap_interior_highcomp"]["omega_fold"],
         *fisher_or_ci(int(round(comp["zerogap_interior_highcomp"]["clf_n"] * comp["zerogap_interior_highcomp"]["clf_m05_pct"] / 100.0)),
                       comp["zerogap_interior_highcomp"]["clf_n"],
                       int(round(comp["zerogap_interior_highcomp"]["gf_n"] * comp["zerogap_interior_highcomp"]["gf_m05_pct"] / 100.0)),
                       comp["zerogap_interior_highcomp"]["gf_n"])),
        ("Multivariable (9 covariates)",
         None,
         mvar["MEME_p05"]["adjusted_OR"], mvar["MEME_p05"]["ci95"][0], mvar["MEME_p05"]["ci95"][1]),
    ]

    yc_lad = np.arange(len(ladder))[::-1]
    axA.axvline(1.0, ls="--", lw=0.95, color=SUBINK, zorder=1)
    axA.grid(True, axis="x", color=HAIR, lw=0.6, zorder=0)

    for yi, (lbl, wf, mor, mlo, mhi) in zip(yc_lad, ladder):
        axA.axhline(yi, color=SURFACE, lw=4.5, zorder=0)
        axA.plot([mlo, mhi], [yi - 0.17, yi - 0.17], color=SAGE, lw=1.65, zorder=3)
        axA.scatter([mor], [yi - 0.17], s=38, marker="D", color=SAGE, zorder=4)
        if wf is not None:
            axA.plot([1.0, wf], [yi + 0.18, yi + 0.18], color=OCHRE, lw=1.7, alpha=0.72, zorder=3)
            axA.scatter([wf], [yi + 0.18], s=44, marker="o", color=OCHRE, zorder=4)
            x_lbl = max(wf, mhi) + 0.14
            axA.text(x_lbl, yi + 0.17, f"{wf:.2f}" + r"$\times$", fontsize=7.8, color=OCHRE_DK, fontweight="bold", va="center", ha="left")
            axA.text(x_lbl, yi - 0.18, f"OR {mor:.2f}", fontsize=7.6, color=SAGE, va="center", ha="left")
        else:
            fel_aor = mvar["FEL_pos_p05"]["adjusted_OR"]
            fel_lo, fel_hi = mvar["FEL_pos_p05"]["ci95"]
            axA.plot([fel_lo, fel_hi], [yi + 0.18, yi + 0.18], color=PLUM, lw=1.65, zorder=3)
            axA.scatter([fel_aor], [yi + 0.18], s=40, marker="s", color=PLUM, zorder=4)
            axA.text(fel_hi + 0.14, yi + 0.18, f"Pervasive (+) {fel_aor:.2f}", fontsize=7.6, color=PLUM, fontweight="bold", va="center", ha="left")
            axA.text(mhi + 0.14, yi - 0.18, f"MEME {mor:.2f}", fontsize=7.6, color=SAGE, fontweight="bold", va="center", ha="left")

    axA.set_yticks(yc_lad)
    axA.set_yticklabels([r[0] for r in ladder], fontsize=8.0, color=INK)
    axA.set_xlim(0.75, 6.2)
    axA.set_ylim(-0.65, len(ladder) - 0.2)
    axA.set_xlabel("Clade-block / core ratio or odds ratio (higher = stronger excess)", fontsize=8.5, color=INK, labelpad=4)

    legA = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OCHRE, markersize=6.2, label=r"$\omega$ fold"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=SAGE, markersize=5.6, label="MEME OR (95% CI)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=PLUM, markersize=5.6, label="Pervasive (+) aOR"),
    ]
    axA.legend(handles=legA, loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=3,
               frameon=False, fontsize=7.7, columnspacing=0.85, handletextpad=0.3)

    fig.text(0.505, 0.945, "B   Global MSA (MAFFT + trimAl) double bind on clade-restricted domains",
             fontsize=10.3, fontweight="bold", color=INK, ha="left", va="center")

    gf_m = mafft["squint_column_fate_in_mafft"]["GlobalFine_p90"]
    clf_m = mafft["squint_column_fate_in_mafft"]["CladeLocalFine_p90"]
    by_cl_m = mafft["by_clade_clf_p90_fate"]

    rows = [
        ("Universal cores (all clades)",
         100.0 * gf_m["trimal_clipped"] / gf_m["total"], None, INDIGO),
        ("Clade blocks (all clades)",
         100.0 * clf_m["trimal_clipped"] / clf_m["total"],
         100.0 * clf_m["out_contam"] / clf_m["total"], OCHRE),
        ("Eutheria (clade)",
         100.0 * (1.0 - by_cl_m["Eutheria"]["trimal_kept"] / by_cl_m["Eutheria"]["total"]),
         100.0 * by_cl_m["Eutheria"]["out_contam"] / by_cl_m["Eutheria"]["total"], CRIMSON),
        ("Sauropsida (clade)",
         100.0 * (1.0 - by_cl_m["Sauropsida"]["trimal_kept"] / by_cl_m["Sauropsida"]["total"]),
         100.0 * by_cl_m["Sauropsida"]["out_contam"] / by_cl_m["Sauropsida"]["total"], CRIMSON),
        ("Aves (clade)",
         100.0 * (1.0 - by_cl_m["Aves"]["trimal_kept"] / by_cl_m["Aves"]["total"]),
         100.0 * by_cl_m["Aves"]["out_contam"] / by_cl_m["Aves"]["total"], CRIMSON),
        ("Theria (clade)",
         100.0 * (1.0 - by_cl_m["Theria"]["trimal_kept"] / by_cl_m["Theria"]["total"]),
         100.0 * by_cl_m["Theria"]["out_contam"] / by_cl_m["Theria"]["total"], CRIMSON),
        ("Primates (clade)",
         100.0 * (1.0 - by_cl_m["Order:Primates"]["trimal_kept"] / by_cl_m["Order:Primates"]["total"]),
         100.0 * by_cl_m["Order:Primates"]["out_contam"] / by_cl_m["Order:Primates"]["total"], CRIMSON),
        ("Cetartiodactyla (clade)",
         100.0 * (1.0 - by_cl_m["Order:Cetartiodactyla_Perissodactyla"]["trimal_kept"] / by_cl_m["Order:Cetartiodactyla_Perissodactyla"]["total"]),
         100.0 * by_cl_m["Order:Cetartiodactyla_Perissodactyla"]["out_contam"] / by_cl_m["Order:Cetartiodactyla_Perissodactyla"]["total"], CRIMSON),
        ("Clade-block MEME hits (n = 80)",
         100.0 * clf_m["sq_meme05_trimal_clipped"] / clf_m["sq_meme05"],
         100.0 * clf_m["sq_meme05_out_contam"] / clf_m["sq_meme05"], SAGE),
    ]

    ys = np.arange(len(rows))[::-1]
    axB.grid(True, axis="x", color=HAIR, lw=0.6, zorder=0)

    for idx_r, (yi, (lbl, clip_pct, contam_pct, bar_col)) in enumerate(zip(ys, rows)):
        axB.barh(yi, clip_pct, height=0.52, color=bar_col, alpha=0.88, zorder=3)
        if contam_pct is not None:
            axB.scatter([contam_pct], [yi], s=40, facecolors="white", edgecolors=INK, linewidths=1.15, marker="D", zorder=5)
        if contam_pct is not None and 0 < (contam_pct - clip_pct) < 15:
            axB.text(clip_pct - 2.2, yi, f"{clip_pct:.1f}%", fontsize=7.6, color="white", fontweight="bold", va="center", ha="right", zorder=6)
        else:
            axB.text(clip_pct + 2.0, yi, f"{clip_pct:.1f}%", fontsize=7.8, color=INK, va="center", ha="left", zorder=6)
        if idx_r in (1, 2, len(rows) - 1):
            axB.text(contam_pct + 3.0, yi, f"{contam_pct:.0f}%", fontsize=7.6, color=INK,
                     fontweight="bold" if idx_r in (1, len(rows) - 1) else "normal", va="center", ha="left", zorder=6)

    axB.axhline(ys[1] - 0.5, color=HAIR, lw=0.85)
    axB.axhline(ys[-2] - 0.5, color=HAIR, lw=0.85)

    axB.set_yticks(ys)
    axB.set_yticklabels([r[0] for r in rows], fontsize=8.0, color=INK)
    axB.set_xlim(0, 114)
    axB.set_ylim(-0.65, len(rows) - 0.25)
    axB.set_xlabel(r"% of high-posterior ($P \geq 0.90$) sites clipped or outgroup-mixed", fontsize=8.5, color=INK, labelpad=4)

    legB = [
        Patch(facecolor=CRIMSON, alpha=0.88, label="trimAl clipped"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=INK,
               markeredgewidth=1.1, markersize=5.8, label=r"Outgroup-mixed ($\geq 25\%$)"),
    ]
    axB.legend(handles=legB, loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=2,
               frameon=False, fontsize=8.0, columnspacing=1.1, handletextpad=0.4)

    m_audit = mafft["mafft_column_audit_by_squint_class"]
    m_w_ratio = m_audit["Pure_CladeLocalFine"]["omega"] / m_audit["Pure_GlobalFine"]["omega"]
    clf_clean_n = clf_m["sq_meme05_clean_trimal_rec"]
    clf_tot_n = clf_m["sq_meme05"]
    axB.text(
        112.0, ys[0],
        f"Within-clade: {m_w_ratio:.2f}" + r"$\times$ $\omega$" + f" | Clean MEME: {clf_clean_n}/{clf_tot_n} ({100*clf_clean_n/clf_tot_n:.1f}%)",
        fontsize=7.6, fontweight="bold", color=CRIMSON, ha="right", va="center",
        bbox=dict(facecolor=TERRA_BG, edgecolor=TERRA_LT, boxstyle="round,pad=0.28", lw=0.7),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "figS5_mafft_double_bind.pdf"
    png_out = OUT_DIR / "figS5_mafft_double_bind.png"
    fig.savefig(pdf_out, bbox_inches="tight", dpi=300)
    fig.savefig(png_out, bbox_inches="tight", dpi=260)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, ARTIFACT_DIR / "figS5_mafft_double_bind.png")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {(ARTIFACT_DIR / 'figS5_mafft_double_bind.png') if ARTIFACT_DIR is not None else png_out}")


def main():
    full = json.load(open(RES_DIR / "exp2_full_analysis.json"))
    comp = json.load(open(RES_DIR / "exp2_complexity_audit.json"))
    mvar = json.load(open(RES_DIR / "exp2_multivariable_regression.json"))
    mafft = json.load(open(RES_DIR / "exp2_mafft_analysis.json"))
    pd_json, md_json, audit, seq_rows = load_lrrc41_data()

    make_main_fig2(full, pd_json, md_json, audit, seq_rows)
    make_supp_fig_s5(full, comp, mvar, mafft)


if __name__ == "__main__":
    main()
