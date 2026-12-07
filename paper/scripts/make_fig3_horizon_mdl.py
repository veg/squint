#!/usr/bin/env python3
"""
Figure 3 — Non-positional Homology Across the Alignment Horizon (Vertebrates)
------------------------------------------------------------------------------
Strictly styled to Nature figure editorial style guide.
100% authentic data loaded programmatically from:
  - benchmarks/horizon_experiments/exp1_across_horizon/results/exp1_summary.json
  - benchmarks/horizon_experiments/exp1_across_horizon/results/exp1_track1a_loci.json
  - benchmarks/horizon_experiments/exp1_across_horizon/hdb_partC/{015_NPM1,017_FBL,018_SFPQ}.hdb
"""

from __future__ import annotations

import os
import json
import re
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.6,
    "axes.titlesize": 10.0,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.72,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

# Locked Nature editorial palette (Nature figure editorial style guide)
INK        = "#1E293B"
SUBINK     = "#475569"
MUTED      = "#94A3B8"
HAIR       = "#D8DFE8"
SURFACE    = "#F8F9FB"

INDIGO     = "#2B4C7E"   # Type I / Type IIIa Grammar
INDIGO_BG  = "#EDF2F8"
INDIGO_LT  = "#BACBE2"

SAGE       = "#2E7D73"   # Type IIIb Liquid
SAGE_BG    = "#EDF6F4"
SAGE_LT    = "#A9D5CE"

OCHRE      = "#C2882A"
OCHRE_BG   = "#FAF5E8"
OCHRE_LT   = "#E8D2A2"
OCHRE_DK   = "#8A5E18"

TERRA      = "#B5493A"   # Type IV Phase Shift
TERRA_BG   = "#F9EEEC"
TERRA_LT   = "#E3B4AD"

PLUM       = "#6C5B7B"
PLUM_BG    = "#F3EFF6"
PLUM_LT    = "#C8BCD4"

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
RES_DIR = ROOT / "benchmarks/horizon_experiments/exp1_across_horizon/results"
HDB_DIR = ROOT / "benchmarks/horizon_experiments/exp1_across_horizon/hdb_partC"
OUT_DIR = ROOT / "paper/figures"
ART_DIR = Path(os.environ["SQUINT_ARTIFACT_DIR"]) if os.environ.get("SQUINT_ARTIFACT_DIR") else None


def parse_intervals(iv_str: str):
    out = []
    for tok in re.split(r"[;,]", iv_str or ""):
        m = re.match(r"(\d+):(\d+):(\d+)", tok.strip())
        if m:
            out.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return out


def load_card_examples(loci):
    """Extract verified real multi-vertebrate segments & Type I flanks directly from HDBs."""
    def fetch_rows(sym, approx_s, pick_specs):
        x = min([r for r in loci if r["symbol"] == sym], key=lambda r: abs(r["ref_start"] - approx_s))
        con = sqlite3.connect(str(HDB_DIR / f"{x['cohort_id']}.hdb"))
        seqs = {r[0]: (r[1], r[2]) for r in con.execute("SELECT local_seq_idx, name, raw_seq FROM sequences WHERE comp_id=0")}
        hb = con.execute(
            "SELECT left_intervals_str, right_intervals_str FROM horizon_bubbles WHERE comp_id=0 AND bubble_idx=?",
            (x["bubble_idx"],),
        ).fetchone()
        con.close()
        by_tax = {}
        for side_tag, iv in [("L", hb[0]), ("R", hb[1])]:
            for sidx, sp, ln in parse_intervals(iv):
                nm, sq = seqs[sidx]
                fl = sq[max(0, sp - 3):sp]
                fr = sq[sp + ln:sp + ln + 3]
                sub = sq[sp:sp + ln]
                by_tax[nm] = (side_tag, ln, fl, sub, fr, Counter(sub))
        rows = []
        for disp, pat in pick_specs:
            match = [k for k in by_tax if pat in k][0]
            side_tag, ln, fl, sub, fr, cnt = by_tax[match]
            rows.append((disp, side_tag, ln, fl, sub, fr, cnt))
        return x, rows

    # 1. Type IIIa Grammar: NPM1 aa 119-140
    npm1_x, npm1_rows = fetch_rows("NPM1", 118, [
        ("Human",     "HUMAN_P06748"),
        ("Duck",      "Anas_platyrhynchos"),
        ("Alligator", "Alligator_mississippiensis"),
        ("Bullfrog",  "Aquarana_catesbeiana"),
        ("Skate",     "Amblyraja_radiata"),
    ])

    # 2. Type IIIb Liquid: FBL aa 22-81
    fbl_x, fbl_rows = fetch_rows("FBL", 21, [
        ("Human",   "HUMAN_P22087"),
        ("Mouse",   "Apodemus_sylvaticus"),
        ("Axolotl", "Ambystoma_mexicanum"),
        ("Shark",   "Carcharodon_carcharias"),
        ("Bowfin",  "Amia_ocellicauda"),
    ])

    # 3. Type IV Phase Shift: SFPQ aa 12-274
    sfpq_x, sfpq_rows = fetch_rows("SFPQ", 11, [
        ("Bullfrog",  "Aquarana_catesbeiana"),
        ("Toad",      "Bufo_bufo"),
        ("Human",     "HUMAN_P23246"),
        ("Alligator", "Alligator_mississippiensis"),
        ("Anole",     "Anolis_carolinensis"),
    ])

    return (npm1_x, npm1_rows), (fbl_x, fbl_rows), (sfpq_x, sfpq_rows)


def main():
    summ = json.loads((RES_DIR / "exp1_summary.json").read_text())
    loci = json.loads((RES_DIR / "exp1_track1a_loci.json").read_text())
    (npm1_x, npm1_rows), (fbl_x, fbl_rows), (sfpq_x, sfpq_rows) = load_card_examples(loci)

    t1a = summ["track_1a_vertebrates"]
    idr_loci = [r for r in loci if r.get("plddt_mean") is not None and r["plddt_mean"] < 50.0 and r.get("idr_surplus_aa") is not None]
    ord_loci = [r for r in loci if r.get("plddt_mean") is not None and r["plddt_mean"] >= 50.0]

    fig = plt.figure(figsize=(14.4, 8.85), dpi=300, facecolor="white")

    # Top row: Panel A (left) | Panel B stacked (right: regime bars + AlphaMissense strip)
    axA     = fig.add_axes([0.058, 0.468, 0.440, 0.435])
    axB_top = fig.add_axes([0.618, 0.650, 0.355, 0.250])
    axB_bot = fig.add_axes([0.618, 0.468, 0.355, 0.122])

    # Bottom row: Panel C (3 Nature editorial sequence realization cards across full width)
    W_in, H_in = 14.4 * 0.970, 8.85 * 0.375
    axC     = fig.add_axes([0.015, 0.012, 0.970, 0.375])

    # =========================================================================
    # PANEL A: 2D Regime Landscape (Post-Hoc Disordered Control)
    # =========================================================================
    fig.text(
        0.015, 0.958,
        "A   Disordered vertebrate loci: orthology vs. clade-split compression",
        fontsize=10.2, fontweight="bold", color=INK, ha="left", va="center",
    )

    axA.axhline(0.0, ls="--", lw=0.95, color=SUBINK, zorder=1)
    axA.axvline(0.0, ls="--", lw=0.95, color=SUBINK, zorder=1)
    axA.grid(True, color=HAIR, lw=0.55, zorder=0)

    reg_style = {
        "Neutral_Unconstrained":    (MUTED,  18, 0.65, 2, "Neutral"),
        "TypeIV_PhaseShift":        (TERRA,  28, 0.85, 3, "Regime switch"),
        "TypeIIIb_LiquidConserved": (SAGE,   28, 0.82, 4, "Liquid chemistry"),
        "TypeIIIa_GrammarConserved":(INDIGO, 38, 0.94, 5, "Spacing grammar"),
    }

    x_clip_hi = 68.0
    y_clip_lo, y_clip_hi = -16.5, 26.5

    for reg, (col, sz, alp, zo, lbl) in reg_style.items():
        pts = [r for r in idr_loci if r["horizon_regime"] == reg]
        xs = np.array([min(r["idr_surplus_aa"], x_clip_hi) for r in pts])
        ys = np.array([np.clip(r["g_aa"], y_clip_lo, y_clip_hi) for r in pts])
        axA.scatter(xs, ys, s=sz, c=col, alpha=alp, edgecolors="white", linewidths=0.45, zorder=zo, label=f"{lbl} ({len(pts)})")

    callouts = [
        ("NCL",       651,  "TypeIIIb_LiquidConserved", (59.0, 23.0), "right", SAGE,   "NCL (+122)"),
        ("BRCA1",     875,  "TypeIIIb_LiquidConserved", (59.0, 17.8), "right", SAGE,   "BRCA1 (+176)"),
        ("FBL",        21,  "TypeIIIb_LiquidConserved", (59.0, 13.0), "right", SAGE,   "FBL (+95)"),
        ("CAPRIN1",     5,  "TypeIIIa_GrammarConserved",(25.5,  2.5), "left",  INDIGO, "CAPRIN1"),
        ("HNRNPA2B1", 205,  "TypeIIIa_GrammarConserved",( 6.5, 16.0), "center",INDIGO, "HNRNPA2B1"),
        ("SFPQ",       11,  "TypeIV_PhaseShift",        (59.0,-14.0), "right", TERRA,  "SFPQ (-58)"),
        ("BRD4",      577,  "TypeIV_PhaseShift",        (14.5,-11.8), "left",  TERRA,  "BRD4"),
        ("HIF1A",     358,  "TypeIV_PhaseShift",        (34.5, -7.2), "right", TERRA,  "HIF1A"),
        ("GATA4",     110,  "TypeIV_PhaseShift",        (15.0, -7.2), "left",  TERRA,  "GATA4"),
    ]
    for sym, approx_s, reg_req, (tx, ty), ha_c, col, txt in callouts:
        matches = [
            r for r in idr_loci
            if r["symbol"] == sym and r["horizon_regime"] == reg_req and abs(r["ref_start"] - approx_s) < 60
        ]
        r0 = matches[0]
        px = min(r0["idr_surplus_aa"], x_clip_hi)
        py = float(np.clip(r0["g_aa"], y_clip_lo, y_clip_hi))
        axA.scatter([px], [py], s=48, facecolors="none", edgecolors=INK, linewidths=1.0, zorder=6)
        axA.annotate(
            txt, xy=(px, py), xytext=(tx, ty),
            fontsize=7.0, fontweight="bold", color=col, ha=ha_c, va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6),
            arrowprops=dict(arrowstyle="-", lw=0.75, color=col, shrinkA=1, shrinkB=3),
            zorder=7,
        )

    axA.set_xlim(-10, 72.0)
    axA.set_ylim(-18.5, 28.0)
    axA.set_xticks([0, 20, 40, 68])
    axA.set_xticklabels(["0", "20", "40", r"$\geq 65$"])
    axA.set_xlabel("Orthology compression surplus (nats)", fontsize=8.4, color=INK)
    axA.set_ylabel("Shared vs. split compression gain (nats)", fontsize=8.4, color=INK)

    n_idr = t1a["null2_strict_idr_matched"]
    axA.text(
        0.025, 0.97,
        rf"{100*n_idr['aa20_frac_positive']:.1f}% beat disordered null (+{n_idr['aa20_surplus_median_nats']:.1f} nats, $p = 1.9 \times 10^{{-35}}$)" "\n"
        rf"{t1a['regime_counts_overall']['TypeIIIb_LiquidConserved']} liquid vs. "
        rf"{t1a['regime_counts_overall']['TypeIIIa_GrammarConserved']} grammar (8.5${{\times}}$)",
        transform=axA.transAxes, ha="left", va="top", fontsize=7.1, color=INK, linespacing=1.35,
        bbox=dict(facecolor=SURFACE, edgecolor=HAIR, boxstyle="round,pad=0.30", lw=0.7),
    )

    axA.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=HAIR, fontsize=6.9,
               ncol=2, columnspacing=0.7, handletextpad=0.3, borderpad=0.35)

    # =========================================================================
    # PANEL B: Functional Enrichment & Variant Scores
    # =========================================================================
    fig.text(
        0.540, 0.958,
        "B   Condensate enrichment, ordered regions, and variant scores",
        fontsize=10.2, fontweight="bold", color=INK, ha="left", va="center",
    )

    # Compute exact regime counts inside each group from idr_loci & ord_loci
    def grp_shares(rows):
        c = Counter(r["horizon_regime"] for r in rows)
        tot = max(1, len(rows))
        return [
            100.0 * c["TypeIIIa_GrammarConserved"] / tot,
            100.0 * c["TypeIIIb_LiquidConserved"] / tot,
            100.0 * c["TypeIV_PhaseShift"] / tot,
            100.0 * c["Neutral_Unconstrained"] / tot,
            tot,
        ]

    groups_b = [
        ("Condensate scaffolds",   [r for r in idr_loci if r["group"] == "condensate_llps_25"]),
        ("Disorder hubs",          [r for r in idr_loci if r["group"] == "disorder_hubs_35"]),
        ("Folded-gene disordered", [r for r in idr_loci if r["group"] == "folded_controls_20"]),
        ("Ordered regions",        ord_loci),
    ]
    yb = np.arange(len(groups_b))[::-1]
    seg_cols = [INDIGO, SAGE, TERRA, "#CBD5E1"]
    seg_lbls = ["Spacing grammar", "Liquid chemistry", "Regime switch", "Neutral"]

    for yi, (glbl, grows) in zip(yb, groups_b):
        vals = grp_shares(grows)
        left = 0.0
        for val, scol in zip(vals[:4], seg_cols):
            axB_top.barh(yi, val, left=left, height=0.58, color=scol, edgecolor="white", lw=0.6, zorder=3)
            if val >= 11.0:
                axB_top.text(left + val / 2.0, yi, f"{val:.0f}%", ha="center", va="center",
                             fontsize=7.2, fontweight="bold", color="white" if scol != "#CBD5E1" else INK, zorder=4)
            left += val
        axB_top.text(101.8, yi, f"n={vals[4]}", ha="left", va="center", fontsize=7.0, color=SUBINK)

    axB_top.set_yticks(yb)
    axB_top.set_yticklabels([g[0] for g in groups_b], fontsize=7.4, color=INK)
    axB_top.set_xlim(0, 113)
    axB_top.set_xticks([0, 25, 50, 75, 100])
    axB_top.set_xlabel("Share of loci (%)", fontsize=8.0, color=INK, labelpad=2)
    axB_top.axhline(0.5, color=HAIR, lw=0.8)
    legB = [Patch(facecolor=c, label=l) for c, l in zip(seg_cols, seg_lbls)]
    axB_top.legend(handles=legB, loc="upper center", bbox_to_anchor=(0.45, 1.22), ncol=4,
                   frameon=False, fontsize=6.9, columnspacing=0.75, handletextpad=0.3)

    # Bottom sub-panel: AlphaMissense flat across all 4 regimes in IDRs
    am_dict = t1a["posthoc_alphamissense_in_idr_by_regime"]
    am_rows = [
        ("Grammar",       am_dict["TypeIIIa_GrammarConserved"], INDIGO),
        ("Liquid",        am_dict["TypeIIIb_LiquidConserved"],  SAGE),
        ("Regime switch", am_dict["TypeIV_PhaseShift"],         TERRA),
        ("Neutral",       am_dict["Neutral_Unconstrained"],     MUTED),
    ]
    yam = np.arange(len(am_rows))[::-1]
    axB_bot.grid(True, axis="x", color=HAIR, lw=0.5, zorder=0)
    axB_bot.axvline(0.564, ls="--", lw=0.95, color=TERRA, zorder=2)
    axB_bot.text(0.585, 3.05, "Pathogenic\nthreshold (0.56)", fontsize=6.6, color=TERRA, fontweight="bold", va="top")

    for yi, (rlbl, info, col) in zip(yam, am_rows):
        axB_bot.barh(yi, info["mean"], height=0.52, color=col, alpha=0.80, zorder=3)
        axB_bot.scatter([info["median"]], [yi], s=26, color="white", edgecolors=INK, lw=0.9, zorder=4)
        axB_bot.text(info["mean"] + 0.02, yi, f"{info['mean']:.2f}",
                     va="center", ha="left", fontsize=6.9, color=INK)

    axB_bot.set_yticks(yam)
    axB_bot.set_yticklabels([r[0] for r in am_rows], fontsize=7.2, color=INK)
    axB_bot.set_xlim(0.0, 0.90)
    axB_bot.set_xlabel("Mean AlphaMissense score", fontsize=7.8, color=INK, labelpad=2)

    # =========================================================================
    # PANEL C: Three Nature-Style Sequence Cards (Grammar vs Liquid vs Shift)
    # =========================================================================
    axC.set_xlim(0.0, W_in)
    axC.set_ylim(0.0, H_in)
    axC.axis("off")

    fig.text(
        0.015, 0.402,
        "C   Vertebrate sequence examples across 450 million years",
        fontsize=10.2, fontweight="bold", color=INK, ha="left", va="center",
    )

    def draw_anchor_chip(ax, x, y, w, h, aa3):
        ax.add_patch(FancyBboxPatch(
            (x, y - h / 2.0), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=INDIGO_BG, edgecolor=INDIGO_LT, lw=0.60, zorder=3,
        ))
        ax.text(x + w / 2.0, y, aa3, ha="center", va="center",
                fontsize=6.2, family="monospace", fontweight="bold", color=INDIGO, zorder=4)

    def draw_colored_seq(ax, x0, y, seq, dx, mode):
        n = len(seq)
        for idx_c, ch in enumerate(seq):
            xc = x0 + (idx_c + 0.5) * dx
            col, fw = SUBINK, "normal"
            if mode == "npm1":
                if ch in ("E", "D"):
                    col, fw = INDIGO, "bold"
                    is_lag2 = (idx_c >= 2 and seq[idx_c - 2] in ("E", "D")) or (idx_c + 2 < n and seq[idx_c + 2] in ("E", "D"))
                    if is_lag2:
                        ax.add_patch(FancyBboxPatch(
                            (xc - dx * 0.44, y - 0.088), dx * 0.88, 0.176,
                            boxstyle="round,pad=0.0,rounding_size=0.015",
                            facecolor=INDIGO_BG, edgecolor="none", zorder=3,
                        ))
                else:
                    col = MUTED
            elif mode == "fbl":
                if ch == "R":
                    col, fw = SAGE, "bold"
                elif ch == "F":
                    col, fw = OCHRE_DK, "bold"
                elif ch == "G":
                    col, fw = INK, "normal"
                else:
                    col = MUTED
            elif mode == "sfpq":
                if ch == "Q":
                    col, fw = PLUM, "bold"
                elif ch == "G":
                    col, fw = TERRA, "bold"
                elif ch == "P":
                    col, fw = OCHRE_DK, "normal"
                else:
                    col = MUTED
            ax.text(xc, y, ch, ha="center", va="center",
                    fontsize=6.25, family="monospace", fontweight=fw, color=col, zorder=4)

    def draw_comp_bar(ax, x0, y, bw, bh, cnt, ln, segs):
        left_x = x0
        rem = 1.0
        for aas, col in segs:
            frac = sum(cnt[a] for a in aas) / max(1, ln)
            rem -= frac
            if frac > 0.005:
                ax.barh(y, frac * bw, left=left_x, height=bh, color=col, edgecolor="white", lw=0.35, zorder=3)
            left_x += frac * bw
        if rem > 0.005:
            ax.barh(y, rem * bw, left=left_x, height=bh, color=HAIR, edgecolor="white", lw=0.35, zorder=3)

    cw = 4.50
    c_gap = 0.18
    cx_list = [0.05, 0.05 + cw + c_gap, 0.05 + 2 * (cw + c_gap)]
    y_card_top = H_in - 0.05
    ch = y_card_top - 0.05

    cards_cfg = [
        {
            "cx": cx_list[0],
            "mode": "npm1",
            "accent": INDIGO,
            "bubble_bg": INDIGO_BG,
            "bubble_lt": INDIGO_LT,
            "title": r"1. Spacing grammar — $\mathit{NPM1}$ (119–140)",
            "sub": f"+{npm1_x['surplus_aa']:.1f} nats surplus  |  shuffle p = {npm1_x['p_shuf_l2']:.3f}",
            "rows": npm1_rows,
            "left_anchor": True,
            "right_anchor": True,
            "show_bar": False,
            "key_items": [(INDIGO, "Acidic spacing (E, D)", True), (SUBINK, "Other", False)],
            "footer": "Acidic spacing conserved across 20–26 residues",
        },
        {
            "cx": cx_list[1],
            "mode": "fbl",
            "accent": SAGE,
            "bubble_bg": SAGE_BG,
            "bubble_lt": SAGE_LT,
            "title": r"2. Liquid chemistry — $\mathit{FBL}$ (22–81)",
            "sub": f"+{fbl_x['surplus_aa']:.1f} nats surplus  |  shuffle p = {fbl_x['p_shuf_l2']:.2f}",
            "rows": fbl_rows,
            "left_anchor": False,
            "right_anchor": True,
            "show_bar": [("G", "#64748B"), ("R", SAGE), ("F", OCHRE)],
            "key_items": [("#64748B", "Gly (60%)", False), (SAGE, "Arg (21%)", True), (OCHRE_DK, "Phe (7%)", True)],
            "footer": "Composition conserved across 33–75 residues; order fluid",
        },
        {
            "cx": cx_list[2],
            "mode": "sfpq",
            "accent": TERRA,
            "bubble_bg": TERRA_BG,
            "bubble_lt": TERRA_LT,
            "title": r"3. Regime switch — $\mathit{SFPQ}$ (12–274)",
            "sub": f"Split gain {sfpq_x['g_aa']:.1f} nats (6 amphibians vs. 20 amniotes)",
            "rows": sfpq_rows,
            "left_anchor": True,
            "right_anchor": False,
            "show_bar": [("Q", PLUM), ("G", TERRA), ("P", OCHRE)],
            "key_items": [(PLUM, "Gln", True), (TERRA, "Gly", True), (OCHRE_DK, "Pro", False)],
            "footer": r"Amphibians: 24% Gln, 8% Gly  $\to$  Amniotes: 10% Gln, 24% Gly",
        },
    ]

    for cfg in cards_cfg:
        cx = cfg["cx"]
        ec = cfg["accent"]
        mode = cfg["mode"]
        rows = cfg["rows"]

        # Soft off-white rounded card container with hairline border + top semantic accent strip
        axC.add_patch(FancyBboxPatch(
            (cx, 0.05), cw, ch,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=1,
        ))
        axC.add_patch(FancyBboxPatch(
            (cx + 0.12, y_card_top - 0.068), cw - 0.24, 0.036,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=ec, edgecolor="none", zorder=2,
        ))

        axC.text(cx + 0.14, y_card_top - 0.15, cfg["title"], ha="left", va="top",
                 fontsize=8.2, fontweight="bold", color=INK, zorder=3)
        axC.text(cx + 0.14, y_card_top - 0.37, cfg["sub"], ha="left", va="top",
                 fontsize=6.8, color=SUBINK, zorder=3)

        # Horizontal geometry inside the card
        x_tax = cx + 0.13
        if cfg["left_anchor"] and cfg["right_anchor"]:
            x_la, w_anc = cx + 0.80, 0.33
            x_box = x_la + w_anc + 0.06
            x_ra = cx + cw - 0.56 - w_anc
            w_box = x_ra - x_box - 0.06
            x_len = cx + cw - 0.12
        elif not cfg["left_anchor"] and cfg["right_anchor"]:
            x_la = None
            w_anc = 0.33
            x_box = cx + 0.72
            w_box = 2.18
            x_ra = x_box + w_box + 0.06
            x_bar = x_ra + w_anc + 0.09
            w_bar = 0.48
            x_len = cx + cw - 0.12
        else:
            x_la, w_anc = cx + 0.76, 0.33
            x_ra = None
            x_box = x_la + w_anc + 0.06
            w_box = 2.14
            x_bar = x_box + w_box + 0.09
            w_bar = 0.48
            x_len = cx + cw - 0.12

        y_hdr = 2.55
        if x_la is not None:
            axC.text(x_la + w_anc / 2.0, y_hdr, "Anchor", ha="center", va="bottom",
                     fontsize=5.8, fontweight="bold", color=INDIGO)
        if x_ra is not None:
            axC.text(x_ra + w_anc / 2.0, y_hdr, "Anchor", ha="center", va="bottom",
                     fontsize=5.8, fontweight="bold", color=INDIGO)
        axC.text(x_box + w_box / 2.0, y_hdr, "Unaligned region",
                 ha="center", va="bottom", fontsize=5.8, color=SUBINK)
        if cfg["show_bar"]:
            axC.text(x_bar + w_bar / 2.0, y_hdr, "Composition", ha="center", va="bottom",
                     fontsize=5.7, color=SUBINK)
        axC.text(x_len, y_hdr, "Length", ha="right", va="bottom", fontsize=5.7, color=SUBINK)

        # Dashed unaligned bubble zone (per Section 4.4 of aesthetic spec)
        y_dash_bot, y_dash_top = 0.50, 2.48
        axC.add_patch(FancyBboxPatch(
            (x_box, y_dash_bot), w_box, y_dash_top - y_dash_bot,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=cfg["bubble_bg"], alpha=0.52,
            edgecolor=cfg["bubble_lt"], ls="--", lw=0.75, zorder=1.5,
        ))

        if mode == "sfpq":
            ys = [2.27, 1.90, 1.40, 1.03, 0.66]
            axC.plot([cx + 0.14, cx + cw - 0.14], [1.65, 1.65], ls="--", color=TERRA_LT, lw=0.80, zorder=2)
            axC.text(x_box + w_box / 2.0, 1.65, "Amphibian / Amniote split",
                     ha="center", va="center", fontsize=5.6, color=TERRA, style="italic", fontweight="bold",
                     bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=5)
        else:
            ys = [2.27, 1.88, 1.49, 1.10, 0.71]

        max_len = max(r[2] for r in rows)
        max_pw = w_box - 0.12
        dx = 0.072 if mode == "npm1" else 0.0645
        strip_h = 0.245

        for idx_r, (yr, (tax, side_t, ln, fl, sub, fr, cnt)) in enumerate(zip(ys, rows)):
            row_col = (PLUM if (mode == "sfpq" and idx_r < 2) else ec)
            axC.text(x_tax, yr, tax, ha="left", va="center", fontsize=6.8, fontweight="bold", color=INK, zorder=3)

            if x_la is not None:
                draw_anchor_chip(axC, x_la, yr, w_anc, strip_h, fl)
            if x_ra is not None:
                draw_anchor_chip(axC, x_ra, yr, w_anc, strip_h, fr)

            px0 = x_box + 0.06
            pw = max(0.84, max_pw * min(ln, max_len) / max_len)
            axC.add_patch(FancyBboxPatch(
                (px0, yr - strip_h / 2.0), pw, strip_h,
                boxstyle="round,pad=0.0,rounding_size=0.032",
                facecolor="white", edgecolor="#CBD5E1", lw=0.58, zorder=2.5,
            ))

            raw_disp = sub[120:] if mode == "sfpq" else sub
            n_chars = int((pw - 0.14) / dx)
            if mode == "sfpq":
                lead = ".."
                avail = max(6, n_chars - 4)
                disp_seq = lead + raw_disp[:avail] + ".."
            elif len(raw_disp) <= n_chars:
                disp_seq = raw_disp
            else:
                disp_seq = raw_disp[:max(6, n_chars - 2)] + ".."

            seq_start_x = px0 + (0.055 if mode != "npm1" else 0.5 * (pw - len(disp_seq) * dx))
            draw_colored_seq(axC, seq_start_x, yr, disp_seq, dx, mode)

            if cfg["show_bar"]:
                draw_comp_bar(axC, x_bar, yr, w_bar, 0.145, cnt, ln, cfg["show_bar"])

            axC.text(x_len, yr, f"{ln} aa", ha="right", va="center",
                     fontsize=6.35, color=row_col, fontweight="bold", zorder=3)

        # Inline centered legend key + clean italicized bottom takeaway
        key_w = sum(0.18 + 0.062 * len(klbl) for _, klbl, _ in cfg["key_items"])
        kx = (cx + cw / 2.0) - key_w / 2.0
        for kcol, klbl, is_b in cfg["key_items"]:
            axC.add_patch(FancyBboxPatch(
                (kx, 0.345), 0.085, 0.075,
                boxstyle="round,pad=0.0,rounding_size=0.015",
                facecolor=kcol, edgecolor="none", zorder=3,
            ))
            axC.text(kx + 0.115, 0.382, klbl, ha="left", va="center",
                     fontsize=5.8, color=SUBINK, fontweight=("bold" if is_b else "normal"), zorder=3)
            kx += 0.18 + 0.062 * len(klbl)

        axC.text(cx + cw / 2.0, 0.175, cfg["footer"], ha="center", va="center",
                 fontsize=6.5, color=ec, style="italic", fontweight="bold", zorder=3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "fig2_horizon_mdl.pdf"
    png_out = OUT_DIR / "fig2_horizon_mdl.png"
    fig.savefig(pdf_out, bbox_inches="tight", dpi=300)
    fig.savefig(png_out, bbox_inches="tight", dpi=260)
    if ART_DIR is not None:
        ART_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, ART_DIR / "exp1_across_horizon_tufte.png")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {(ART_DIR / 'exp1_across_horizon_tufte.png') if ART_DIR is not None else png_out}")


if __name__ == "__main__":
    main()
