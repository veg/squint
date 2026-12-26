#!/usr/bin/env python3
"""
Deterministic Tufte small-multiples Figure 1 (Option A: horizontal triptych)
for the SQUINT manuscript:

Compares the unaligned HIV-1/HIV-2 central accessory architecture (Strip A)
against MAFFT L-INS-i (B), MAFFT --auto (C), and SQUINT MDL compression (D)
across the 18-genome `C1B_Lentivirus_HIV1_HIV2_SIV_18` cohort.
Single-taxon `LineagePrivate` insertion columns (652 cols in the HXB2
5,350..6,500 window) are omitted from Panel D for visual clarity and noted in
the caption.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("HIV_DATA_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "benchmarks" / "external_data" / "hiv_data"))

ROOT_DIR = pathlib.Path(os.environ.get("SQUINT_ROOT", str(pathlib.Path(__file__).resolve().parents[2])))
BENCH_DIR = ROOT_DIR / "benchmarks"
PAPER_DIR = ROOT_DIR / "paper"
OUT_PDF = PAPER_DIR / "figures" / "fig1_vpu_vpx_stage.pdf"
OUT_PNG = PAPER_DIR / "figures" / "fig1_vpu_vpx_stage.png"
ARTIFACT_PNG = pathlib.Path(os.environ["SQUINT_ARTIFACT_DIR"]) / "fig1_vpu_vpx_stage.png" if os.environ.get("SQUINT_ARTIFACT_DIR") else None

sys.path.insert(0, str(BENCH_DIR))
from run_difficult_genomes_benchmark import WORK_DIR, build_c1b_dataset  # noqa: E402
from run_easy_msa_benchmark import parse_fasta  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "font.size": 6.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.50,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    }
)

# Quiet context, vivid focal signal (Tufte Layering & Separation)
INK = "#0F172A"
SUBINK = "#475569"
SHARED_GRAY = "#94A3B8"   # Conserved shared ORFs: vif, vpr, tat, rev, env
UNANN_GRAY = "#CBD5E1"    # Unannotated/intergenic (e.g. X61240.1 upstream)
GAP_GUIDE = "#F1F5F9"     # Ultra-faint row baseline
TEAL = "#0D9488"          # Focal HIV-2/SIVsmm-restricted vpx
VIOLET = "#7C3AED"        # Focal HIV-1/SIVcpz-restricted vpu
ROSE = "#E11D48"          # Status bar: chimeric cross-clade collisions
AMBER = "#D97706"         # Status bar: <50% occupancy deleted cols
DARK_SLATE = "#1E293B"    # Status bar: SQUINT Universal Core (GlobalFine)
CLADE_SLATE = "#CBD5E1"   # Status bar: SQUINT Clade-Local tier track

CLASS_COLOR = {
    "shared": SHARED_GRAY,
    "vpx": TEAL,
    "vpu": VIOLET,
    "unann": UNANN_GRAY,
}


def gene_class(gset: frozenset[str]) -> str:
    """Map nucleotide GenBank annotation set to muted vs. focal display class."""
    if "vpx" in gset:
        return "vpx"
    if "vpu" in gset:
        return "vpu"
    if gset & {"vif", "vpr", "tat", "rev", "env", "pol", "gag", "nef"}:
        return "shared"
    return "unann"


def find_hxb2_col(aln_dict: dict[str, str], target_nt_0based: int) -> int:
    row = aln_dict["K03455.1"]
    p = 0
    for c, ch in enumerate(row):
        if ch != "-":
            if p == target_nt_0based:
                return c
            p += 1
    return len(row) - 1


def contiguous_spans(mask: list[bool], offset: int = 0) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            spans.append((offset + start, idx - start))
            start = None
    if start is not None:
        spans.append((offset + start, len(mask) - start))
    return spans


def extract_window_tracks(
    aln_dict: dict[str, str],
    row_order: list[str],
    ds: dict,
    c0: int,
    c1: int,
    omit_col_mask: list[bool] | None = None,
) -> dict:
    """
    Extract row horizontal spans + column fates across c0..c1 (inclusive).
    If `omit_col_mask` has True at index (c - c0), exclude that column from
    displayed coordinates while still advancing sequence coordinate pointers.
    """
    labels = ds["labels"]
    clade1 = ds["clade1"]
    n_seq = len(row_order)
    raw_w = c1 - c0 + 1

    pos = {sid: sum(1 for ch in aln_dict[sid][:c0] if ch != "-") for sid in row_order}

    kept_codes: list[list[str | None]] = [[] for _ in range(n_seq)]
    col_occ: list[float] = []
    col_has_vpx: list[bool] = []
    col_has_vpu: list[bool] = []
    col_collision: list[bool] = []
    col_vpx_erased: list[bool] = []

    for ci in range(raw_w):
        c = c0 + ci
        omit = omit_col_mask[ci] if omit_col_mask is not None else False
        n_pres = 0
        genes_c1: set[str] = set()
        genes_c2: set[str] = set()
        has_vpx = False
        has_vpu = False
        row_c: list[str | None] = [None] * n_seq

        for ri, sid in enumerate(row_order):
            ch = aln_dict[sid][c]
            if ch != "-":
                n_pres += 1
                p = pos[sid]
                pos[sid] = p + 1
                gset = labels[sid][p]
                row_c[ri] = gene_class(gset)
                if sid in clade1:
                    genes_c1 |= set(gset)
                else:
                    genes_c2 |= set(gset)
                if "vpx" in gset:
                    has_vpx = True
                if "vpu" in gset:
                    has_vpu = True

        if omit:
            continue

        occ_pct = 100.0 * n_pres / n_seq
        is_coll = (has_vpx and bool(genes_c1)) or (has_vpu and bool(genes_c2))
        col_occ.append(occ_pct)
        col_has_vpx.append(has_vpx)
        col_has_vpu.append(has_vpu)
        col_collision.append(is_coll)
        col_vpx_erased.append(has_vpx and occ_pct < 50.0)
        for ri in range(n_seq):
            kept_codes[ri].append(row_c[ri])

    w = len(col_occ)
    row_runs: list[dict[str, list[tuple[int, int]]]] = []
    for ri in range(n_seq):
        runs_by_cls: dict[str, list[tuple[int, int]]] = {k: [] for k in CLASS_COLOR}
        cur_cls = None
        cur_start = 0
        for ci, code in enumerate(kept_codes[ri]):
            if code != cur_cls:
                if cur_cls is not None:
                    runs_by_cls[cur_cls].append((cur_start, ci - cur_start))
                cur_cls = code
                cur_start = ci
        if cur_cls is not None:
            runs_by_cls[cur_cls].append((cur_start, w - cur_start))
        row_runs.append(runs_by_cls)

    return {
        "width": w,
        "row_runs": row_runs,
        "collision_spans": contiguous_spans(col_collision, 0),
        "vpx_erased_spans": contiguous_spans(col_vpx_erased, 0),
        "n_collision_cols": sum(col_collision),
        "n_vpx_erased_cols": sum(col_vpx_erased),
    }


def draw_tufte_matrix(
    ax,
    track: dict,
    n_clade1: int,
    n_clade2: int,
    status_spans: list[tuple[str, list[tuple[int, int]]]],
) -> None:
    """Draw whitespace-separated HIV-1/HIV-2 rows plus a minimal 3-pt bottom status bar."""
    w = track["width"]
    gap_sep = 0.90  # Clean whitespace separation instead of dashed divider line

    for ri in range(n_clade2 + n_clade1):
        y_center = float(ri) if ri < n_clade2 else float(ri) + gap_sep
        ax.plot([0, w], [y_center, y_center], color=GAP_GUIDE, lw=0.40, zorder=0)
        for cls_name, segs in track["row_runs"][ri].items():
            if segs:
                ax.broken_barh(
                    segs,
                    (y_center - 0.35, 0.70),
                    facecolors=CLASS_COLOR[cls_name],
                    edgecolors="none",
                    zorder=2,
                )

    # Bottom 3-pt column fate status bar at y = -1.35 (height 0.58)
    ax.broken_barh([(0, w)], (-1.64, 0.58), facecolors="#F1F5F9", edgecolors="none", zorder=1)
    for col_hex, segs in status_spans:
        if segs:
            ax.broken_barh(segs, (-1.64, 0.58), facecolors=col_hex, edgecolors="none", zorder=3)

    ax.set_xlim(0, w)
    ax.set_ylim(-1.85, (n_clade2 + n_clade1 - 1) + gap_sep + 0.50)
    ax.axis("off")


def main() -> None:
    ds = build_c1b_dataset()
    sids_sorted = sorted(ds["orig_seqs"].keys())
    alias_to_id = {f"SEQ_{i:05d}": acc for i, acc in enumerate(sids_sorted)}

    clade2_order = ["X61240.1", "X14307.1", "M33262.1", "U27200.1", "M15390.1", "NC_001722.1"]
    clade1_others = sorted(s for s in ds["clade1"] if s != "K03455.1")
    row_order = clade2_order + clade1_others + ["K03455.1"]
    n_clade2 = len(clade2_order)
    n_clade1 = len(row_order) - n_clade2

    with open(BENCH_DIR / "difficult_genomes_summary.json") as fh:
        summ = json.load(fh)
    c1b_rows = {r["tool"]: r for r in summ["rows"] if r["dataset"] == "C1B_Lentivirus_HIV1_HIV2_SIV_18"}

    aln_linsi = {
        alias_to_id[k]: v
        for k, v in parse_fasta((WORK_DIR / "C1B_Lentivirus_HIV1_HIV2_SIV_18.mafft_linsi.aliased.fa").read_text()).items()
    }
    aln_auto = {
        alias_to_id[k]: v
        for k, v in parse_fasta((WORK_DIR / "C1B_Lentivirus_HIV1_HIV2_SIV_18.mafft_auto.aliased.fa").read_text()).items()
    }
    with open(WORK_DIR / "C1B_Lentivirus_HIV1_HIV2_SIV_18.ledger.json") as fh:
        led = json.load(fh)
    comp = led["components"][0]
    aln_squint = {sid: seq for sid, seq in comp["aligned_fasta"]}
    sq_cols = comp["columns"]

    tr_linsi = extract_window_tracks(
        aln_linsi, row_order, ds, find_hxb2_col(aln_linsi, 5350), find_hxb2_col(aln_linsi, 6500)
    )
    tr_auto = extract_window_tracks(
        aln_auto, row_order, ds, find_hxb2_col(aln_auto, 5350), find_hxb2_col(aln_auto, 6500)
    )

    sq_c0 = find_hxb2_col(aln_squint, 5350)
    sq_c1 = find_hxb2_col(aln_squint, 6500)
    omit_lp = [c["scale"] == "LineagePrivate" for c in sq_cols[sq_c0 : sq_c1 + 1]]
    tr_squint = extract_window_tracks(
        aln_squint, row_order, ds, sq_c0, sq_c1, omit_col_mask=omit_lp
    )

    kept_scales = [c["scale"] for c in sq_cols[sq_c0 : sq_c1 + 1] if c["scale"] != "LineagePrivate"]
    gf_spans = contiguous_spans([s == "GlobalFine" for s in kept_scales], 0)
    cl_spans = contiguous_spans([s == "CladeLocalFine" for s in kept_scales], 0)

    print(
        f"Triptych widths: L-INS-i={tr_linsi['width']} (coll={tr_linsi['n_collision_cols']}), "
        f"MAFFT--auto={tr_auto['width']} (vpx_erased={tr_auto['n_vpx_erased_cols']}, coll={tr_auto['n_collision_cols']}), "
        f"SQUINT={tr_squint['width']} (coll={tr_squint['n_collision_cols']})"
    )

    fig = plt.figure(figsize=(7.25, 2.95))

    # =========================================================================
    # STRIP A: Unaligned Physical Genomic Organization (5.0 - 7.1 kb)
    # =========================================================================
    fig.text(0.012, 0.955, "A", fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(
        0.033, 0.955,
        "Unaligned accessory architecture (5.0–7.1 kb): conserved ORFs in gray, clade-restricted vpx (teal) and vpu (violet)",
        fontsize=6.5, fontweight="bold", color="#1E293B", ha="left", va="center",
    )

    ax_a = fig.add_axes([0.125, 0.728, 0.855, 0.188])

    def get_gene_intervals(acc: str, gname: str) -> list[tuple[int, int]]:
        mask = [gname in gs for gs in ds["labels"][acc]]
        return contiguous_spans(mask, 0)

    def plot_ref_orf(y0: float, h: float, acc: str, gname: str, col: str, label_txt: str | None = None, italic: bool = True) -> None:
        segs_kb = []
        for s0, ln in get_gene_intervals(acc, gname):
            a = max(4.95, s0 / 1000.0)
            b = min(7.15, (s0 + ln) / 1000.0)
            if b > a + 0.01:
                segs_kb.append((a, b - a))
        if not segs_kb:
            return
        ax_a.broken_barh(segs_kb, (y0, h), facecolors=col, edgecolors="white", lw=0.45)
        if label_txt:
            sx, sw = segs_kb[0]
            cx = sx + 0.5 * sw
            tcol = "white"
            ax_a.text(
                cx, y0 + 0.5 * h, label_txt,
                ha="center", va="center", fontsize=5.2, fontweight="bold",
                color=tcol, style="italic" if italic else "normal",
            )

    # HIV-1 HXB2 upper lanes
    plot_ref_orf(1.52, 0.24, "K03455.1", "vif", SHARED_GRAY, "vif")
    plot_ref_orf(1.24, 0.24, "K03455.1", "vpr", SHARED_GRAY, "vpr")
    plot_ref_orf(1.01, 0.18, "K03455.1", "tat", SHARED_GRAY, None)
    ax_a.text(5.79, 1.10, "tat/rev", ha="right", va="center", fontsize=4.6, color=SUBINK, style="italic")
    plot_ref_orf(1.52, 0.24, "K03455.1", "vpu", VIOLET, "vpu")
    plot_ref_orf(1.24, 0.24, "K03455.1", "env", SHARED_GRAY, "env")

    # HIV-2 Ben lower lanes (raised cleanly above x-axis line)
    plot_ref_orf(0.50, 0.24, "NC_001722.1", "vif", SHARED_GRAY, "vif")
    plot_ref_orf(0.50, 0.24, "NC_001722.1", "vpx", TEAL, "vpx")
    plot_ref_orf(0.22, 0.24, "NC_001722.1", "vpr", SHARED_GRAY, "vpr")
    plot_ref_orf(0.22, 0.24, "NC_001722.1", "env", SHARED_GRAY, "env")
    plot_ref_orf(0.02, 0.16, "NC_001722.1", "tat", SHARED_GRAY, None)
    ax_a.text(6.35, 0.10, "tat/rev", ha="right", va="center", fontsize=4.6, color=SUBINK, style="italic")

    # Minimal window bracket highlighting 5.35..6.50 kb shown in B-D
    ax_a.plot([5.35, 6.50], [1.90, 1.90], color=SUBINK, lw=0.75)
    ax_a.plot([5.35, 5.35], [1.82, 1.90], color=SUBINK, lw=0.75)
    ax_a.plot([6.50, 6.50], [1.82, 1.90], color=SUBINK, lw=0.75)
    ax_a.text(5.925, 1.96, "vif–env alignment window shown in B–D (HXB2 5.35–6.50 kb)", ha="center", va="bottom", fontsize=5.0, color=SUBINK)

    ax_a.set_xlim(4.95, 7.15)
    ax_a.set_ylim(-0.10, 2.08)
    ax_a.set_yticks([0.46, 1.48])
    ax_a.set_yticklabels(["HIV-2 Ben\n(n = 6 clade)", "HIV-1 HXB2\n(n = 12 clade)"], fontsize=5.3, color=SUBINK)
    ax_a.set_xticks([5.0, 5.5, 6.0, 6.5, 7.0])
    ax_a.set_xticklabels(["5.0", "5.5", "6.0", "6.5", "7.0 kb"], fontsize=5.2, color=SUBINK)
    ax_a.tick_params(axis="y", length=0)
    ax_a.spines["left"].set_visible(False)

    # Subtle separator beneath Strip A
    fig.add_artist(plt.Line2D([0.012, 0.988], [0.642, 0.642], color="#E2E8F0", lw=0.60, transform=fig.transFigure))

    # =========================================================================
    # SMALL-MULTIPLE TRIPTYCH (B | C | D) SHARING ONE LEFT Y-AXIS
    # =========================================================================
    panels = [
        {
            "letter": "B",
            "title": "MAFFT L-INS-i (1,305 cols)",
            "subtitle": f"{100*c1b_rows['mafft_linsi']['Vpx_Vpu_False_Align_Rate']:.1f}% chimeric (ClustalO {100*c1b_rows['clustalo']['Vpx_Vpu_False_Align_Rate']:.1f}%) · 84–96% occ.",
            "left": 0.125,
            "width": 0.268,
            "track": tr_linsi,
            "status": [(ROSE, tr_linsi["collision_spans"])],
            "footer": "Chimeric cols retained by ≥50% mask",
            "footer_col": ROSE,
        },
        {
            "letter": "C",
            "title": "MAFFT --auto (1,568 cols)",
            "subtitle": f"{100*c1b_rows['mafft_auto']['Vpx_Vpu_False_Align_Rate']:.1f}% chimeric · vpx at 43.9% mean occ.",
            "left": 0.418,
            "width": 0.268,
            "track": tr_auto,
            "status": [(AMBER, tr_auto["vpx_erased_spans"]), (ROSE, tr_auto["collision_spans"])],
            "footer": "vpx erased (<50% occ.) · 118 chimeric cols",
            "footer_col": AMBER,
        },
        {
            "letter": "D",
            "title": "SQUINT MDL (2,600 cols)",
            "subtitle": "0.0% chimeric (0/2,744 nt) · clades intact",
            "left": 0.711,
            "width": 0.269,
            "track": tr_squint,
            "status": [(CLADE_SLATE, cl_spans), (DARK_SLATE, gf_spans)],
            "footer": "303 Universal Core · 2,297 Clade-Local cols",
            "footer_col": DARK_SLATE,
        },
    ]

    # Single shared left-hand y-axis labels aligned to the row centers of B..D
    bottom_ax = 0.088
    height_ax = 0.440
    # Wait: compute exact normalized y of HIV-2 center (row 2.5) and HIV-1 center (row 6+0.9+5.5 = 12.4)
    ymin_ax = -1.85
    ymax_ax = (n_clade2 + n_clade1 - 1) + 0.90 + 0.50
    y_h2_fig = bottom_ax + height_ax * (2.5 - ymin_ax) / (ymax_ax - ymin_ax)
    y_h1_fig = bottom_ax + height_ax * (12.4 - ymin_ax) / (ymax_ax - ymin_ax)
    y_stat_fig = bottom_ax + height_ax * (-1.35 - ymin_ax) / (ymax_ax - ymin_ax)

    fig.text(0.114, y_h1_fig, "HIV-1 / SIVcpz\n(n = 12)", fontsize=5.3, color=SUBINK, ha="right", va="center")
    fig.text(0.114, y_h2_fig, "HIV-2 / SIVsmm\n(n = 6)", fontsize=5.3, color=SUBINK, ha="right", va="center")
    fig.text(0.114, y_stat_fig, "Column fate", fontsize=5.1, fontweight="bold", color=SUBINK, ha="right", va="center")

    for p in panels:
        x0 = p["left"]
        fig.text(x0, 0.598, p["letter"], fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")
        fig.text(x0 + 0.020, 0.598, p["title"], fontsize=6.4, fontweight="bold", color="#1E293B", ha="left", va="center")
        fig.text(x0, 0.556, p["subtitle"], fontsize=5.2, color=SUBINK, ha="left", va="center")

        ax = fig.add_axes([x0, bottom_ax, p["width"], height_ax])
        draw_tufte_matrix(ax, p["track"], n_clade1, n_clade2, p["status"])

        fig.text(
            x0 + 0.5 * p["width"], 0.042, p["footer"],
            fontsize=5.2, fontweight="bold", color=p["footer_col"], ha="center", va="center",
        )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=350)
    if ARTIFACT_PNG is not None:
        ARTIFACT_PNG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OUT_PNG, ARTIFACT_PNG)
    plt.close(fig)
    print("Wrote:", OUT_PDF)


if __name__ == "__main__":
    main()
