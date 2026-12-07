#!/usr/bin/env python3
"""
3-panel Nature-style synthesis figure for Section 6:
Human Population Constraint, TOGA2+SQUINT Concordance, Liquid-Chemistry Charge
Disruption, and Controlled Pathway Anatomy across Homology Regimes.

Reads 100% authentic verified outputs from:
  - benchmarks/toga2_human_genetics/{toga2_section6_summary.json,module1_regimes.csv,
    module2_toga_annotation.csv,module3_clade_stratigraphy.csv,module4_biological_anatomy.csv}
  - benchmarks/horizon_experiments/human_genetics_audit/human_genetics_summary.json
  - benchmarks/horizon_experiments/biological_anatomy/tables/enrich_type4_dl_*.csv
"""
from __future__ import annotations

import csv
import os
import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
TOGA_DIR = ROOT / "benchmarks/toga2_human_genetics"
HG_JSON = ROOT / "benchmarks/horizon_experiments/human_genetics_audit/human_genetics_summary.json"
BA_TABLES = ROOT / "benchmarks/horizon_experiments/biological_anatomy/tables"
OUT_PDF = ROOT / "paper/figures/fig7_human_genetics.pdf"
OUT_PNG = ROOT / "paper/figures/fig7_human_genetics.png"
ART_PNG = Path(os.environ["SQUINT_ARTIFACT_DIR"]) / "human_genetics_tufte.png" if os.environ.get("SQUINT_ARTIFACT_DIR") else None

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
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 0.0,
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
})

# Locked Nature editorial palette
INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"
SAGE = "#2E7D73"
OCHRE = "#C2882A"
OCHRE_DK = "#8A5E18"
TERRA = "#B5493A"
PLUM = "#6C5B7B"


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(
        x_fig, y_fig, f"{letter}   {title}",
        fontsize=10.0, fontweight="bold", color=INK, ha="left", va="top",
    )


def load_csv_map(path: Path, key_col: str = "stratum"):
    with open(path) as f:
        return {row[key_col]: row for row in csv.DictReader(f)}


def lookup_m4(rows, phenotype: str, term_sub: str):
    matches = [
        r for r in rows
        if r["phenotype"] == phenotype and term_sub.lower() in r["term"].lower()
    ]
    if not matches:
        raise KeyError(f"{phenotype}/{term_sub} not found in module4_biological_anatomy.csv")
    # Prefer exact-ish shortest term match if multiple
    matches.sort(key=lambda r: len(r["term"]))
    r = matches[0]
    aor = float(r["aOR"])
    lo = float(r["aOR_lo"])
    hi = float(r["aOR_hi"])
    qv = float(r["q_adj"])
    assert qv <= 1e-4, f"Expected strong q <= 1e-4, got {qv} for {phenotype}/{r['term']}"
    return aor, lo, hi, qv


def lookup_tetrapod_switch(csv_name: str, family: str, term_sub: str):
    with open(BA_TABLES / csv_name) as f:
        for row in csv.DictReader(f):
            if row["family"] == family and term_sub.lower() in row["term"].lower():
                aor = float(row["aor_adj"])
                qv = float(row["q_adj"])
                assert qv <= 0.015, f"Unexpected q={qv} for {family}/{row['term']}"
                return aor, qv
    raise KeyError(f"{family}/{term_sub} not found in {csv_name}")


def main():
    with open(TOGA_DIR / "toga2_section6_summary.json") as f:
        toga_sum = json.load(f)
    m1 = load_csv_map(TOGA_DIR / "module1_regimes.csv")
    m2 = load_csv_map(TOGA_DIR / "module2_toga_annotation.csv")
    m3 = load_csv_map(TOGA_DIR / "module3_clade_stratigraphy.csv")
    with open(TOGA_DIR / "module4_biological_anatomy.csv") as f:
        m4_rows = list(csv.DictReader(f))
    with open(HG_JSON) as f:
        hg = json.load(f)

    cal_clean = toga_sum["calibration"]["synonymous_clean"]

    fig = plt.figure(figsize=(11.6, 4.35), facecolor="white")

    # =========================================================================
    # PANEL A: Whole-proteome clean gnomAD MAPS (19,846 genes)
    # =========================================================================
    draw_panel_header(fig, 0.012, 0.965, "A", "Whole-proteome gnomAD MAPS (19,846 genes)")
    ax_a = fig.add_axes([0.165, 0.145, 0.215, 0.720])

    def row_from_csv(lbl, row, col, bold=False, clinvar_na=False):
        return (
            lbl,
            float(row["clean_mis_maps"]),
            float(row["clean_ci_lo"]),
            float(row["clean_ci_hi"]),
            float(row["clinvar_path_frac"]) * 100.0 if not clinvar_na else None,
            col,
            bold,
        )

    rows_a = [
        row_from_csv("Universal core (strict)", m1["core_strict"], INDIGO, bold=True),
        row_from_csv("Concordant TOGA2 core", m2["tc_0"], INDIGO),
        row_from_csv(r"Core near $\geq$5 mammal FS", m2["fs_ge5_core"], PLUM),
        row_from_csv("Register-shifted core", m2["tc_1"], PLUM),
        row_from_csv("Anchored bubble", m1["anchored_bubble"], OCHRE_DK),
        # divider at y after index 4
        row_from_csv("Boreoeutheria (~94 Myr)", m3["tier_6"], SAGE),
        row_from_csv("Simiiformes (~43 Myr)", m3["tier_3"], SAGE),
        row_from_csv("Hominidae (~18 Myr)", m3["tier_1"], SAGE),
        # divider at y after index 7
        row_from_csv("Lineage-private (clean)", m1["private_all"], MUTED),
        ("Synonymous (null calib.)", float(cal_clean["maps"]), float(cal_clean["ci_lo"]), float(cal_clean["ci_hi"]), None, MUTED, False),
    ]

    # Add subtle vertical spacing gaps at section boundaries
    y_positions = [10.8, 9.75, 8.70, 7.65, 6.60, 4.85, 3.80, 2.75, 1.00, -0.05]

    ax_a.plot([0.0, 0.0], [-0.55, 11.3], color=MUTED, lw=0.85, ls="--", zorder=1)

    # Section dividers & subtle group labels
    for y_div, tag in [(5.82, "Placental clade stratigraphy"), (1.96, "Neutral controls")]:
        ax_a.plot([-0.032, 0.103], [y_div, y_div], color=HAIR, lw=0.75, zorder=1)
        ax_a.text(-0.031, y_div - 0.16, tag, fontsize=6.5, style="italic", color=SUBINK, ha="left", va="top")

    ax_a.text(-0.031, 11.55, "Clean non-LCR/SegDup MAPS", fontsize=6.6, style="italic", color=SUBINK, ha="left", va="bottom")
    ax_a.text(0.068, 11.55, "MAPS", fontsize=6.7, fontweight="bold", color=SUBINK, ha="center", va="bottom")
    ax_a.text(0.095, 11.55, "ClinVar", fontsize=6.7, fontweight="bold", color=SUBINK, ha="center", va="bottom")

    for yi, (lbl, val, lo, hi, cv_pct, col, is_bold) in zip(y_positions, rows_a):
        ax_a.plot([lo, hi], [yi, yi], color=col, lw=1.7, solid_capstyle="round", zorder=3)
        ax_a.scatter([val], [yi], s=32, color=col, zorder=4)
        val_txt = "0.000" if abs(val) < 0.0005 else f"{val:+.3f}"
        ax_a.text(
            0.068, yi, val_txt, ha="center", va="center", fontsize=7.0,
            color=INK if is_bold else SUBINK, fontweight="bold" if is_bold else "normal",
        )
        cv_txt = "---" if cv_pct is None else f"{cv_pct:.1f}%"
        ax_a.text(
            0.095, yi, cv_txt, ha="center", va="center", fontsize=6.9,
            color=INDIGO if (cv_pct is not None and cv_pct > 25) else SUBINK,
            fontweight="bold" if is_bold else "normal",
        )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=7.35, color=INK)
    ax_a.set_xlim(-0.032, 0.106)
    ax_a.set_ylim(-0.65, 11.85)
    ax_a.spines["bottom"].set_bounds(-0.03, 0.06)
    ax_a.set_xticks([-0.03, 0.0, 0.03, 0.06])
    ax_a.set_xticklabels(["-0.03", "0.00", "+0.03", "+0.06"], fontsize=7.3)
    ax_a.set_xlabel("Clean gnomAD missense MAPS (95% CI)", fontsize=7.8, color=SUBINK, labelpad=4)
    ax_a.xaxis.set_label_coords(0.35, -0.10)
    ax_a.spines["left"].set_visible(False)

    # =========================================================================
    # PANEL B: Charge disruption in anchored liquid bubbles
    # =========================================================================
    draw_panel_header(fig, 0.398, 0.965, "B", "Charge disruption in anchored bubbles")
    ax_b = fig.add_axes([0.488, 0.145, 0.185, 0.720])

    t2 = hg["test2_liquid_homology_bubbles"]
    nc_cp_am = t2["charge_nocpg_sensitivity_maps"]["cpur_nonCpG_AM_lt034"]
    nc_ctl_am = t2["charge_nocpg_sensitivity_maps"]["cneut_nonCpG_AM_lt034"]
    all_cp = t2["charge_purified_all"]
    all_ctl = t2["charge_neutral_ctrl_all"]

    p_dq2 = t2["charge_glms_and_interaction"]["dq_eq_2"]["interaction_glm_all"]["p_interaction_cluster"]
    p_closs = t2["charge_nocpg_and_closs_glms"]["charge_loss_qne0_to_0_nonCpG"]["interaction_glm_am_benign_lt034"]["p_interaction_cluster"]
    p_dqge1 = t2["charge_nocpg_and_closs_glms"]["dq_ge_1_nonCpG"]["interaction_glm_am_benign_lt034"]["p_interaction_cluster"]

    groups_b = [
        ("Charge flip\n" + r"($|\Delta q|=2$, all)", all_cp["charge_reversing_dq2"]["maps"], all_ctl["charge_reversing_dq2"]["maps"], f"$p={p_dq2:.3f}$"),
        ("Charge loss\n(AM < 0.34)", nc_cp_am["charge_loss"], nc_ctl_am["charge_loss"], f"$p={p_closs:.3f}$"),
        ("Charge alt.\n(AM < 0.34)", nc_cp_am["dqge1"], nc_ctl_am["dqge1"], f"$p={p_dqge1:.3f}$"),
    ]

    yb = np.array([2.25, 1.25, 0.25])
    ax_b.plot([0.0, 0.0], [-0.30, 2.75], color=MUTED, lw=0.85, ls="--", zorder=1)
    for yi, (glbl, cp_m, ctl_m, ptxt) in zip(yb, groups_b):
        v1, lo1, hi1 = cp_m["maps"], cp_m["ci_lo"], cp_m["ci_hi"]
        v0, lo0, hi0 = ctl_m["maps"], ctl_m["ci_lo"], ctl_m["ci_hi"]
        ax_b.plot([lo1, hi1], [yi + 0.14, yi + 0.14], color=SAGE, lw=1.8, solid_capstyle="round", zorder=3)
        ax_b.scatter([v1], [yi + 0.14], s=36, color=SAGE, zorder=4)
        ax_b.plot([lo0, hi0], [yi - 0.14, yi - 0.14], color=MUTED, lw=1.4, solid_capstyle="round", zorder=2)
        ax_b.scatter([v0], [yi - 0.14], s=28, facecolors="white", edgecolors=SUBINK, linewidths=1.0, zorder=4)
        ax_b.text(max(hi1, hi0) + 0.004, yi + 0.01, ptxt, ha="left", va="center", fontsize=6.9, color=SAGE, fontweight="bold")

    # Top inline legend
    ax_b.scatter([-0.036], [2.98], s=28, color=SAGE, clip_on=False)
    ax_b.text(-0.029, 2.98, r"Charge-purified ($\psi_{\mathrm{NCPR}}\leq 0.3$)", ha="left", va="center", fontsize=6.7, color=INK, clip_on=False)
    ax_b.scatter([-0.036], [2.74], s=24, facecolors="white", edgecolors=SUBINK, linewidths=1.0, clip_on=False)
    ax_b.text(-0.029, 2.74, r"Neutral control ($\psi_{\mathrm{NCPR}}>0.7$)", ha="left", va="center", fontsize=6.7, color=SUBINK, clip_on=False)

    # Bottom rounded SURFACE card for ClinVar 5.59x result
    cv_t = all_cp["tests"]["clinvar_dqge1_vs_dq0"]
    cv_n = all_ctl["tests"]["clinvar_dqge1_vs_dq0"]
    cv_am = t2["charge_purified_am_benign_lt034"]["tests"]["clinvar_dqge1_vs_dq0"]
    card_txt = (
        r"$\mathbf{ClinVar}\;(|\Delta q|\geq 1\;\mathrm{vs.}\;\Delta q=0):$" + "\n"
        + rf"Purified: $\mathbf{{OR = {cv_t['fisher_or']:.2f}}}$$\times$ ($p = {cv_t['fisher_p']:.4f}$)" + "\n"
        + rf"  (AM < 0.34: OR = {cv_am['fisher_or']:.2f}$\times$)" + "\n"
        + rf"Neutral ctrl: OR = {cv_n['fisher_or']:.2f} ($p = {cv_n['fisher_p']:.2f}$, NS)"
    )
    ax_b.text(
        0.02, 0.03, card_txt,
        transform=ax_b.transAxes, ha="left", va="bottom", fontsize=6.6, color=INK, linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.25", facecolor=SURFACE, edgecolor=HAIR, lw=0.8),
    )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([g[0] for g in groups_b], fontsize=7.35, color=INK)
    ax_b.set_xlim(-0.040, 0.095)
    ax_b.set_ylim(-1.45, 3.12)
    ax_b.spines["bottom"].set_bounds(-0.03, 0.06)
    ax_b.set_xticks([-0.03, 0.0, 0.03, 0.06])
    ax_b.set_xticklabels(["-0.03", "0.00", "+0.03", "+0.06"], fontsize=7.3)
    ax_b.set_xlabel("gnomAD MAPS (interaction $p$)", fontsize=7.8, color=SUBINK, labelpad=4)
    ax_b.xaxis.set_label_coords(0.38, -0.10)
    ax_b.spines["left"].set_visible(False)

    # =========================================================================
    # PANEL C: Controlled Biological Pathway & Constraint Anatomy (aOR)
    # =========================================================================
    draw_panel_header(fig, 0.695, 0.965, "C", "Controlled pathway anatomy (aOR)")
    ax_c = fig.add_axes([0.825, 0.145, 0.160, 0.720])

    # Load verified whole-proteome Module 4 items + tetrapod deep-switch items
    wp_specs = [
        ("Core pure: Haploinsufficient", "core_pure_ge98pct", "Haploinsufficient", INDIGO),
        ("Core pure: Housekeeping", "core_pure_ge98pct", "Housekeeping", INDIGO),
        ("Bubble-rich: Olfaction", "bubble_rich_ge10pct", "Olfaction", OCHRE),
        ("Bubble-rich: GPCRs", "bubble_rich_ge10pct", "G-protein coupled receptors", OCHRE),
        ("Clade-restr.: CD markers", "clade_strict_ge10", "CD markers", SAGE),
        ("Clade-restr.: Testis", "clade_strict_ge10", "testis", SAGE),
        ("FS hotspot: Cytokines", "high_fs_neighborhood", "Cytokine", PLUM),
        ("Clade-restr.: Housekeeping", "clade_strict_ge10", "Housekeeping", MUTED),
    ]
    sw_specs = [
        ("Mam. switch: Brain/CNS", "enrich_type4_dl_mammal_vs_1878.csv", "HPA_Tissue", "Brain / CNS", TERRA),
        ("Plac. switch: Pol II TF", "enrich_type4_dl_placental_vs_1878.csv", "GO_MF", "GO:0000978", TERRA),
    ]

    items_c = []
    for lbl, ph, term, col in wp_specs:
        aor, lo, hi, qv = lookup_m4(m4_rows, ph, term)
        items_c.append((lbl, aor, lo, hi, col, True))
    for lbl, fn, fam, term, col in sw_specs:
        aor, qv = lookup_tetrapod_switch(fn, fam, term)
        items_c.append((lbl, aor, None, None, col, False))

    yc = [10.8, 9.75, 8.70, 7.65, 6.60, 5.55, 4.50, 3.45, 1.35, 0.30]
    ax_c.plot([1.0, 1.0], [-0.45, 11.3], color=MUTED, lw=0.85, ls="--", zorder=1)
    ax_c.plot([0.26, 9.5], [2.42, 2.42], color=HAIR, lw=0.75, zorder=1)
    ax_c.text(0.26, 2.22, "3,000-tetrapod switches", fontsize=6.4, style="italic", color=SUBINK, ha="left", va="top")
    ax_c.text(0.26, 11.55, "19,846-gene proteome (FDR q<1e-5)", fontsize=6.4, style="italic", color=SUBINK, ha="left", va="bottom")

    for yi, (lbl, aor, lo, hi, col, has_ci) in zip(yc, items_c):
        ax_c.plot([1.0, aor], [yi, yi], color=col, lw=1.7, zorder=2)
        if has_ci and lo is not None and hi is not None:
            ax_c.plot([lo, hi], [yi, yi], color=col, lw=1.1, alpha=0.65, zorder=3)
        ax_c.scatter([aor], [yi], s=32, color=col, zorder=4)
        anchor_x = hi if (has_ci and hi is not None and aor >= 1.0) else aor
        if aor >= 1.0:
            ax_c.text(anchor_x * 1.12, yi, rf"{aor:.2f}$\times$", ha="left", va="center", fontsize=6.9, color=INK, fontweight="bold")
        else:
            anchor_lo = lo if (has_ci and lo is not None) else aor
            ax_c.text(anchor_lo * 0.88, yi, rf"{aor:.2f}$\times$", ha="right", va="center", fontsize=6.9, color=SUBINK)

    ax_c.set_xscale("log")
    ax_c.minorticks_off()
    ax_c.set_xlim(0.24, 12.5)
    ax_c.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    ax_c.set_xticklabels(["0.5", "1", "2", "4", "8"], fontsize=7.3)
    ax_c.spines["bottom"].set_bounds(0.35, 8.0)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[0] for x in items_c], fontsize=7.25, color=INK)
    ax_c.set_ylim(-0.65, 11.85)
    ax_c.set_xlabel(r"Adjusted odds ratio ($q \leq 0.007$)", fontsize=7.8, color=SUBINK, labelpad=4)
    ax_c.spines["left"].set_visible(False)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=320, bbox_inches="tight")
    plt.close(fig)
    if ART_PNG is not None:
        ART_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(OUT_PNG, ART_PNG)
    print("Wrote:", OUT_PDF, OUT_PNG, ART_PNG)


if __name__ == "__main__":
    main()
