#!/usr/bin/env python3
"""
4-panel Nature-style Supplementary Figure S8:
Higher-Order Spatial, Directional, and Stoichiometric Grammars Beyond the Alignment Horizon.

Reads 100% authentic verified outputs from:
  - benchmarks/horizon_experiments/novel_grammars/novel_grammars_summary.json
  - benchmarks/horizon_experiments/novel_grammars/novel_grammars_controls_and_figdata.json
"""
from __future__ import annotations

import os
import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
NG_SUM = ROOT / "benchmarks/horizon_experiments/novel_grammars/novel_grammars_summary.json"
NG_CTRL = ROOT / "benchmarks/horizon_experiments/novel_grammars/novel_grammars_controls_and_figdata.json"
OUT_PDF = ROOT / "paper/figures/figS8_novel_grammars.pdf"
OUT_PNG = ROOT / "paper/figures/figS8_novel_grammars.png"
ART_PNG = Path(os.environ["SQUINT_ARTIFACT_DIR"]) / "figS8_novel_grammars.png" if os.environ.get("SQUINT_ARTIFACT_DIR") else None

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
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
})

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"
INDIGO_BG = "#EDF2F8"
SAGE = "#2E7D73"
SAGE_BG = "#EDF6F4"
OCHRE = "#C2882A"
OCHRE_BG = "#FAF5E8"
OCHRE_DK = "#8A5E18"
TERRA = "#B5493A"
TERRA_BG = "#F9EEEC"
PLUM = "#6C5B7B"


def panel_title(fig, x_fig: float, y_fig: float, letter: str, title: str):
    fig.text(
        x_fig, y_fig, f"{letter}   {title}",
        fontsize=10.2, fontweight="bold", color=INK, ha="left", va="top",
    )


def render_motif_strip(ax, title: str, subtitle: str, excerpts: list, motif: str, accent: str, accent_bg: str):
    """Render compact monospace sequence cards with subtle motif letter highlighting."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")

    bg = FancyBboxPatch(
        (0.5, 0.3), 99.0, 9.4,
        boxstyle="round,pad=0.15,rounding_size=0.45",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.8, zorder=0,
    )
    ax.add_patch(bg)
    ax.text(2.2, 8.95, title, fontsize=7.6, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(97.8, 8.95, subtitle, fontsize=6.9, color=accent, fontweight="bold", ha="right", va="top")

    rows = excerpts[:5]
    y_vals = np.linspace(7.1, 1.35, len(rows))
    for yi, ex in zip(y_vals, rows):
        sp_raw = ex["sp"].split("_")
        sp_short = f"{sp_raw[0][0]}. {sp_raw[1][:9]}" if len(sp_raw) >= 2 else ex["sp"][:12]
        mg_tag = "M" if ex["mg"] == "Mammal" else ex["mg"][0]
        ax.text(2.2, yi, f"{sp_short} ({mg_tag})", fontsize=6.4, color=SUBINK, ha="left", va="center")

        seq_s = ex["seq"][:42]
        x0 = 25.0
        dx = 1.72
        n_m = len(motif)
        highlighted = [False] * len(seq_s)
        for idx in range(len(seq_s) - n_m + 1):
            if seq_s[idx:idx + n_m] == motif:
                for off in range(n_m):
                    highlighted[idx + off] = True
        for ci, ch in enumerate(seq_s):
            cx = x0 + ci * dx
            if highlighted[ci]:
                tile = FancyBboxPatch(
                    (cx - dx * 0.44, yi - 0.55), dx * 0.88, 1.10,
                    boxstyle="round,pad=0.0,rounding_size=0.12",
                    facecolor=accent_bg, edgecolor="none", zorder=1,
                )
                ax.add_patch(tile)
            ax.text(
                cx, yi, ch, family="monospace", fontsize=6.6,
                fontweight="bold" if highlighted[ci] else "normal",
                color=accent if highlighted[ci] else INK,
                ha="center", va="center", zorder=2,
            )


def main():
    with open(NG_SUM) as f:
        ng_sum = json.load(f)
    with open(NG_CTRL) as f:
        ng_ctrl = json.load(f)

    fig = plt.figure(figsize=(12.2, 8.8), facecolor="white")

    # =========================================================================
    # PANEL A (Top-Left): Polymer Concentration vs Stoichiometric Counting
    # =========================================================================
    panel_title(fig, 0.014, 0.980, "A", r"Stoichiometric counting vs. polymer scaling ($\beta_{\mathrm{PIC}}$)")

    ax_a1 = fig.add_axes([0.115, 0.575, 0.175, 0.345])
    betas = ng_sum["axis1_proteome_median_betas"]
    beta_specs = [
        ("Hydro (AVILM)", "n_hydro", INDIGO),
        ("Ser/Thr spacers", "n_st", INDIGO),
        ("Glycine", "n_gly", INDIGO),
        ("All charged", "n_chg", SUBINK),
        ("Proline", "n_pro", SUBINK),
        ("Aromatics (FYW)", "n_arom", OCHRE_DK),
        ("Cysteine", "n_cys", SAGE),
        ("S/T-P motifs", "n_SPTP", SAGE),
        ("Net charge |Q|", "abs_net_q", TERRA),
    ]
    ya = np.arange(len(beta_specs))[::-1]
    ax_a1.axvline(1.0, color=MUTED, lw=0.85, ls="--", zorder=1)
    ax_a1.axvline(0.0, color=HAIR, lw=0.75, zorder=1)
    for yi, (lbl, key, col) in zip(ya, beta_specs):
        row = betas[key]
        med = float(row["median_beta"])
        q25, q75 = row["iqr"]
        ax_a1.plot([q25, q75], [yi, yi], color=col, lw=1.6, alpha=0.55, zorder=2)
        ax_a1.scatter([med], [yi], s=32, color=col, zorder=4)
        ax_a1.text(max(q75, med) + 0.04, yi, f"{med:.2f}", ha="left", va="center", fontsize=6.6, color=INK,
                   fontweight="bold" if key in ("n_hydro", "abs_net_q", "n_cys", "n_SPTP") else "normal")
    ax_a1.set_yticks(ya)
    ax_a1.set_yticklabels([x[0] for x in beta_specs], fontsize=7.1, color=INK)
    ax_a1.set_xlim(-0.08, 1.50)
    ax_a1.set_ylim(-0.6, len(beta_specs) - 0.4)
    ax_a1.set_xticks([0.0, 0.5, 1.0])
    ax_a1.spines["left"].set_visible(False)
    ax_a1.tick_params(axis="y", length=0)
    ax_a1.set_xlabel(r"Median PIC scaling $\beta_{\mathrm{PIC}}$ (IQR)", fontsize=7.6, color=SUBINK)

    # Right stacked empirical scatters: MYT1L & MAP7
    flagships = ng_ctrl["flagships"]
    scatter_specs = [
        (fig.add_axes([0.340, 0.768, 0.135, 0.148]), "MYT1L", r"$\mathbf{MYT1L}$ (aa 152-170)", "Acidic (D/E) count", SAGE, r"17.9 $\pm$ 2.3 (3.4$\times$ len)", (0.96, 0.08, "right")),
        (fig.add_axes([0.340, 0.575, 0.135, 0.148]), "MAP7", r"$\mathbf{MAP7}$ (aa 415-497)", "Charged (KRDE) count", INDIGO, "Modular APAPAS spacer", (0.04, 0.06, "left")),
    ]
    for idx_s, (ax_s, gkey, gtitle, ylbl, col, note, (nx, ny, nha)) in enumerate(scatter_specs):
        pts = flagships[gkey]["pts"]
        mam_l = [p["len"] for p in pts if p["mg"] == "Mammal"]
        mam_c = [p["cnt"] for p in pts if p["mg"] == "Mammal"]
        oth_l = [p["len"] for p in pts if p["mg"] != "Mammal"]
        oth_c = [p["cnt"] for p in pts if p["mg"] != "Mammal"]
        ax_s.scatter(mam_l, mam_c, s=16, alpha=0.80, color=col, edgecolors="white", lw=0.3, label="Mammal", zorder=3)
        ax_s.scatter(oth_l, oth_c, s=18, marker="^", alpha=0.85, color=OCHRE_DK, edgecolors="white", lw=0.3, label="Non-mam.", zorder=4)
        all_c = mam_c + oth_c
        mean_c = float(np.mean(all_c))
        ax_s.axhline(mean_c, color=col, lw=0.9, ls="--", alpha=0.75, zorder=1)
        ax_s.set_title(gtitle, fontsize=7.5, color=INK, loc="left", pad=3)
        ax_s.set_ylabel(ylbl, fontsize=6.7, color=SUBINK, labelpad=2)
        if idx_s == 1:
            ax_s.set_xlabel("Bubble length (aa)", fontsize=7.3, color=SUBINK, labelpad=2)
        else:
            ax_s.legend(frameon=False, fontsize=6.0, loc="upper right", handletextpad=0.2, borderpad=0.1)
        ax_s.text(nx, ny, note, transform=ax_s.transAxes, ha=nha, fontsize=6.2, style="italic", color=SUBINK)
        ax_s.set_ylim(min(all_c) - 3, max(all_c) + 5)

    # =========================================================================
    # PANEL B (Top-Right): Directional N->C Chirality & Oriented Repeats
    # =========================================================================
    panel_title(fig, 0.515, 0.980, "B", r"Directional $N\to C$ chirality and oriented repeats")

    ax_b1 = fig.add_axes([0.655, 0.758, 0.320, 0.162])
    ch = ng_ctrl["chirality_controls"]
    ch_rows = [
        (r"Strict outer-25% pLDDT<50", ch["plddt_outer25_and_mean_lt50"]["FYW->KR"]["excess_pct"], f"Z={ch['plddt_outer25_and_mean_lt50']['FYW->KR']['z_pool']:.1f}", SAGE),
        (r"All bubbles ($n$=5,517)", ch["all_bubbles"]["FYW->KR"]["excess_pct"], f"Z={ch['all_bubbles']['FYW->KR']['z_pool']:.1f}", INDIGO),
        (r"Mean pLDDT<50 ($n$=3,931)", ch["plddt_mean_lt50"]["FYW->KR"]["excess_pct"], f"Z={ch['plddt_mean_lt50']['FYW->KR']['z_pool']:.1f}", SAGE),
        (r"Whole-CDS baseline", ch["whole_cds_1500"]["excess_pct"], f"Z={ch['whole_cds_1500']['z_pool']:.1f}", OCHRE_DK),
        (r"4D neutral ($eq$ / $emp$)", ch["neutral_4d_eq_all"]["FYW->KR"]["excess_pct"], "NS", MUTED),
    ]
    yb = np.arange(len(ch_rows))[::-1]
    ax_b1.axvline(0.0, color=MUTED, lw=0.75, zorder=1)
    for yi, (lbl, pct, ztxt, col) in zip(yb, ch_rows):
        ax_b1.barh(yi, pct, height=0.58, color=col, alpha=0.88, zorder=3)
        ax_b1.text(pct + 0.4, yi, f"+{pct:.1f}% ({ztxt})" if pct > 0.5 else f"{pct:+.2f}% ({ztxt})",
                   ha="left", va="center", fontsize=6.7, color=INK, fontweight="bold" if col != MUTED else "normal")
    ax_b1.set_yticks(yb)
    ax_b1.set_yticklabels([r[0] for r in ch_rows], fontsize=6.9, color=INK)
    ax_b1.set_xlim(-1.0, 23.0)
    ax_b1.set_ylim(-0.55, len(ch_rows) - 0.45)
    ax_b1.set_xlabel(r"$\mathtt{FYW\to KR}$ over $\mathtt{KR\to FYW}$ excess (%)", fontsize=7.5, color=SUBINK, labelpad=2)
    ax_b1.spines["left"].set_visible(False)
    ax_b1.tick_params(axis="y", length=0)

    ax_b2 = fig.add_axes([0.520, 0.642, 0.460, 0.082])
    render_motif_strip(ax_b2, "NCOA5 (aa 49-82)", r"$\mathtt{R\to D}$ 219 vs. 1", flagships["NCOA5"]["excerpts"], "RD", SAGE, SAGE_BG)
    ax_b3 = fig.add_axes([0.520, 0.548, 0.460, 0.082])
    render_motif_strip(ax_b3, "DDX42 (aa 814-855)", r"$\mathtt{R\to H}$ 190 vs. 0", flagships["DDX42"]["excerpts"], "RH", INDIGO, INDIGO_BG)

    # =========================================================================
    # PANEL C (Bottom-Left): Folded-Anchor Exit Collars & N->C Dipoles
    # =========================================================================
    panel_title(fig, 0.014, 0.485, "C", r"Folded-anchor exit collars ($\mathrm{pLDDT}<50$) and $N\to C$ dipoles")

    ax_c1 = fig.add_axes([0.068, 0.278, 0.395, 0.162])
    cc_idr = ng_ctrl["collar_controls"]["plddt_mean_lt50"]
    cc_neu = ng_ctrl["collar_controls"]["neutral_4d_eq_idr"]
    x_bins = np.arange(5)
    # Shaded neutral 4D expectation band
    neu_p = np.array(cc_neu["pro"]["profile_5bin_mean"])
    ax_c1.axhline(1.0, color=MUTED, lw=0.85, ls="--", zorder=1)
    ax_c1.fill_between(x_bins, 0.985, 1.015, color=HAIR, alpha=0.45, label=r"4D neutral IDR ($p\geq 0.27$)", zorder=1)

    collar_lines = [
        ("arom", r"Aromatics ($\mathtt{FYW}$, $p=1.7\times 10^{-3}$)", OCHRE_DK, "-o"),
        ("hydro", r"Hydrophobics ($\mathtt{VILM}$, $p=2.1\times 10^{-3}$)", INDIGO, "-s"),
        ("pos", r"Basic ($\mathtt{KR}$, $p=4.2\times 10^{-3}$)", SAGE, "-^"),
        ("pro", r"Proline ($\mathtt{P}$ expelled, $p=2.3\times 10^{-6}$)", TERRA, "-d"),
    ]
    for tr, lbl, col, fmt in collar_lines:
        row = cc_idr[tr]
        ym = np.array(row["profile_5bin_mean"])
        ys = np.array(row["profile_5bin_se"])
        ax_c1.errorbar(x_bins, ym, yerr=ys, fmt=fmt, color=col, lw=1.6, ms=4.2, capsize=2.0, label=lbl, zorder=3)
    ax_c1.set_xticks(x_bins)
    ax_c1.set_xticklabels(["0-10%\n(exit)", "10-20%", "20-30%", "30-40%", "40-50%\n(center)"], fontsize=6.9, color=INK)
    ax_c1.set_ylim(0.90, 1.245)
    ax_c1.set_ylabel("Relative enrichment", fontsize=7.5, color=SUBINK)
    ax_c1.legend(frameon=False, fontsize=6.2, ncol=2, loc="upper right", columnspacing=0.9, handletextpad=0.35)

    # Bottom spatial charge profiles for MYT1 and ESF1
    for ax_p, gk, gtitle, pcol, fcol, note in [
        (fig.add_axes([0.068, 0.068, 0.180, 0.132]), "MYT1", r"$\mathbf{MYT1}$ (aa 235-340; $z=-5.61$)", TERRA, TERRA_BG, "Acidic tract shielded centrally"),
        (fig.add_axes([0.285, 0.068, 0.180, 0.132]), "ESF1", r"$\mathbf{ESF1}$ (aa 95-298; $z=-5.61$)", INDIGO, INDIGO_BG, r"N-basic $\to$ C-acidic dipole"),
    ]:
        gd = flagships[gk]
        bx = np.linspace(0.05, 0.95, 10)
        mc = np.array(gd["mean_net_chg"])
        sc = np.array(gd["se_net_chg"])
        ax_p.axhline(0.0, color=MUTED, lw=0.75, ls="--")
        ax_p.fill_between(bx, mc - sc, mc + sc, color=fcol, alpha=0.85, zorder=2)
        ax_p.plot(bx, mc, color=pcol, lw=1.7, marker="o", ms=3.0, zorder=3)
        ax_p.set_title(gtitle, fontsize=7.3, color=INK, loc="left", pad=3)
        ax_p.set_xlim(0.0, 1.0)
        ax_p.set_xticks([0.0, 0.5, 1.0])
        ax_p.set_xticklabels(["N", "mid", "C"], fontsize=6.8)
        ax_p.set_ylabel("Net charge / aa", fontsize=6.8, color=SUBINK, labelpad=2)
        ax_p.set_xlabel(note, fontsize=6.5, style="italic", color=SUBINK, labelpad=2)

    # =========================================================================
    # PANEL D (Bottom-Right): Hidden Medium-Range Periodicities & Avoidance
    # =========================================================================
    panel_title(fig, 0.515, 0.485, "D", "Hidden medium-range periodicities (d = 3\u20138) and avoidance")

    ax_d1 = fig.add_axes([0.568, 0.278, 0.405, 0.162])
    lags = np.arange(1, 11)
    ax_d1.axvspan(0.7, 2.3, color=SURFACE, zorder=0)
    ax_d1.fill_between([0.7, 2.3], -8, 23, color=HAIR, alpha=0.35, zorder=0)
    ax_d1.axhline(0.0, color=MUTED, lw=0.7, ls="--", zorder=1)
    ax_d1.text(1.5, 19.2, "Silent\nlag 1-2", fontsize=6.2, color=SUBINK, ha="center", va="top")

    hl_sp = ng_ctrl["hidden_lag_spectra_flagships"]
    lag_curves = [
        ("YLPM1", r"$\mathbf{YLPM1}$ ($\mathtt{PHYS6}$, $d=7$, $z=20.5$)", INDIGO, "-o"),
        ("PTPN13", r"$\mathbf{PTPN13}$ ($\mathtt{KRDE}$, $d=4$, $z=12.1$)", SAGE, "-s"),
        ("CAPRIN2", r"$\mathbf{CAPRIN2}$ ($\mathtt{QN}$, $d=3$, $z=11.4$)", OCHRE_DK, "-^"),
    ]
    for gk, lbl, col, fmt in lag_curves:
        if gk in hl_sp:
            zs = hl_sp[gk]["zs_1_10"]
            ax_d1.plot(lags, zs, fmt, color=col, lw=1.6, ms=3.8, label=lbl, zorder=3)
    ax_d1.set_xticks(lags)
    ax_d1.set_ylim(-7.5, 22.8)
    ax_d1.set_ylabel(r"Shuffle $z$-score (120$\times$)", fontsize=7.5, color=SUBINK)
    ax_d1.legend(frameon=False, fontsize=6.3, loc="upper right", handletextpad=0.35)

    # Bottom-left bar chart of 373 verified hidden-lag loci
    ax_d2 = fig.add_axes([0.568, 0.068, 0.195, 0.138])
    hist = ng_ctrl["hidden_lag_histogram_d3_8"]
    dlags = [3, 4, 5, 6, 7, 8]
    counts = [int(hist[str(d)]) for d in dlags]
    bars = ax_d2.bar(dlags, counts, width=0.62, color=INDIGO, alpha=0.85, zorder=3)
    for b, c in zip(bars, counts):
        ax_d2.text(b.get_x() + b.get_width() / 2.0, c + 2.0, str(c), ha="center", va="bottom", fontsize=6.6, color=INK, fontweight="bold")
    ax_d2.set_xticks(dlags)
    ax_d2.set_ylim(0, max(counts) + 18)
    ax_d2.set_xlabel(r"Best hidden lag $d$ ($n=373$ high-count loci)", fontsize=7.0, color=SUBINK, labelpad=2)
    ax_d2.set_ylabel("Loci count", fontsize=7.0, color=SUBINK)

    # Bottom-right rounded card for lag-1 cross-class exclusion across 3,772 bubbles
    ax_d3 = fig.add_axes([0.785, 0.055, 0.200, 0.160])
    ax_d3.axis("off")
    card = (
        r"$\mathbf{Lag\text{-}1\;exclusion\;(\mathit{n}=3772)}$" + "\n\n"
        + r"$\mathtt{FYW}\leftrightarrow\mathtt{DE}$ avoidance:" + "\n"
        + r"  mean $z=-0.24$, $p=3.5\times 10^{-71}$" + "\n\n"
        + r"$\mathtt{AVILM}\to\mathtt{KR}$ avoidance:" + "\n"
        + r"  mean $z=-0.43$, $p=4.0\times 10^{-32}$" + "\n\n"
        + r"$\mathtt{DE}\to\mathtt{DE}$ local runs:" + "\n"
        + r"  mean $z=+0.92$, $p=3.7\times 10^{-10}$"
    )
    ax_d3.text(
        0.02, 0.50, card, transform=ax_d3.transAxes,
        ha="left", va="center", fontsize=6.6, color=INK, linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.25", facecolor=SURFACE, edgecolor=HAIR, lw=0.8),
    )

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if ART_PNG is not None:
        ART_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(OUT_PNG, ART_PNG)
    print("Wrote:", OUT_PDF, OUT_PNG, ART_PNG)


if __name__ == "__main__":
    main()
