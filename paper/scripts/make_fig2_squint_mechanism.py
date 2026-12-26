#!/usr/bin/env python3
"""
Figure 1 — Nature-Style Conceptual, Visual-Algorithmic, and Empirical Overview of SQUINT
----------------------------------------------------------------------------------------
Muted, publication-grade Nature editorial palette across all three panels:
  Deep Slate-Indigo (#2B4C7E): Type I   — Universal positional core
  Muted Sage-Teal   (#2E7D73): Type II  — Clade-restricted positional block
  Warm Ochre        (#C2882A): Type III — Anchored bubble (conserved chemistry)
  Terracotta        (#B5493A): Type IV  — Clade phase switch (mammal state)
  Dusty Plum        (#6C5B7B): Type IV  — Clade phase switch (outgroup state)

  Panel A: Representation shift — Standard flat rectangular MSA vs. SQUINT tree-indexed
           multi-scale archive separating Types I–IV.
  Panel B: Visual algorithmic schematic (graphic-first, minimal concise labels, >=8.5 pt)
           showing (1) Pairwise MDL & Forward-Backward corridor + zero-bit horizon,
           (2) Homology graph -> BioNJ guide tree -> topology-free bipartition refinement,
           (3) Tree-indexed projection into Types I–IV.
  Panel C: Authentic empirical vertebrate FUS trace (33 species, 450 Myr; 000_FUS.hdb)
           with large readable typography and lean annotations.
"""

from __future__ import annotations

import os
import math
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
})

ROOT = Path(os.environ.get("SQUINT_ROOT", str(Path(__file__).resolve().parents[2])))
FUS_HDB = ROOT / "benchmarks/horizon_experiments/exp1_across_horizon/hdb_partC/000_FUS.hdb"
OUT_DIR = ROOT / "paper/figures"
ARTIFACT_DIR = Path(os.environ["SQUINT_ARTIFACT_DIR"]) if os.environ.get("SQUINT_ARTIFACT_DIR") else None

# Esteemed Nature editorial palette (desaturated, print-safe, colorblind-friendly)
INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"

INDIGO = "#2B4C7E"      # Type I  (Universal positional core)
INDIGO_BG = "#EDF2F8"
INDIGO_LT = "#BACBE2"

SAGE = "#2E7D73"        # Type II (Clade-restricted positional block)
SAGE_BG = "#EDF6F4"
SAGE_LT = "#A9D5CE"

OCHRE = "#C2882A"       # Type III (Anchored bubble, conserved chemistry)
OCHRE_BG = "#FAF5E8"
OCHRE_LT = "#E8D2A2"

TERRA = "#B5493A"       # Type IV (Clade phase switch — Mammal state)
TERRA_BG = "#F9EEEC"
TERRA_LT = "#E3B4AD"

PLUM = "#6C5B7B"        # Type IV (Clade phase switch — Fish state)
PLUM_BG = "#F3EFF6"
PLUM_LT = "#C8BCD4"

CRIMSON = "#9E2A2B"     # Outgroup contamination / column trimming error


def local_null_code_length_bits(seq: str, win: int = 21) -> np.ndarray:
    """Local independent code length (bits/aa): min of KT composition & period 1..12 repeat code."""
    n = len(seq)
    half = win // 2
    out = np.zeros(n, dtype=float)
    alpha = 0.5
    k = 20.0
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        sub = seq[lo:hi]
        m = len(sub)
        cnts = Counter(sub)
        lg_num = math.lgamma(m + k * alpha) - math.lgamma(k * alpha)
        lg_den = sum(math.lgamma(c + alpha) - math.lgamma(alpha) for c in cnts.values())
        l_comp = (lg_num - lg_den) / (m * math.log(2.0))

        best_rep = l_comp
        for p in range(1, min(13, m // 2 + 1)):
            matches = sum(1 for j in range(p, m) if sub[j] == sub[j - p])
            trials = m - p
            if trials < 4:
                continue
            rate = (matches + 0.5) / (trials + 1.0)
            h_bin = -(rate * math.log2(rate) + (1.0 - rate) * math.log2(1.0 - rate))
            cost_tail = trials * (h_bin + (1.0 - rate) * math.log2(19.0))
            cost_tot = (p * l_comp + cost_tail + math.log2(12.0)) / m
            if cost_tot < best_rep:
                best_rep = cost_tot
        out[i] = min(l_comp, best_rep)
    return out


def load_fus_tracks():
    """Load authentic 33-species vertebrate FUS tracks & 5-species sequence excerpts from 000_FUS.hdb."""
    con = sqlite3.connect(str(FUS_HDB))
    cur = con.cursor()
    cid = cur.execute("SELECT comp_id FROM components LIMIT 1").fetchone()[0]
    seqs = cur.execute("SELECT local_seq_idx, name, raw_seq FROM sequences WHERE comp_id=?", (cid,)).fetchall()
    seq_by_idx = {r[0]: (r[1], r[2]) for r in seqs}
    h_si, h_name, h_seq = [r for r in seqs if "HUMAN" in r[1]][0]
    n = len(h_seq)

    scale_arr = np.zeros(n, dtype=int)
    post_arr = np.zeros(n, dtype=float)

    blocks = cur.execute(
        "SELECT block_id, scale, fine_posteriors_csv FROM blocks WHERE comp_id=?", (cid,)
    ).fetchall()
    binfo = {bid: (sc, [float(x) for x in fp.split(",") if x] if fp else []) for bid, sc, fp in blocks}

    for bid, st, en in cur.execute(
        "SELECT block_id, start_pos, end_pos FROM block_segments WHERE comp_id=? AND local_seq_idx=?",
        (cid, h_si),
    ):
        sc, fps = binfo[bid]
        if sc == "GlobalFine":
            for k, pos in enumerate(range(st, en)):
                if 0 <= pos < n:
                    scale_arr[pos] = 1
                    p_val = fps[k] if k < len(fps) else (float(np.mean(fps)) if fps else 0.95)
                    post_arr[pos] = max(post_arr[pos], p_val)
        elif sc == "CladeLocalFine":
            for k, pos in enumerate(range(st, en)):
                if 0 <= pos < n and scale_arr[pos] == 0:
                    scale_arr[pos] = 2
                    p_val = fps[k] if k < len(fps) else (float(np.mean(fps)) if fps else 0.80)
                    post_arr[pos] = max(post_arr[pos], p_val)

    t3_mask = np.zeros(n, dtype=bool)
    t4_mask = np.zeros(n, dtype=bool)
    for li, ri, gain in cur.execute(
        "SELECT left_intervals_str, right_intervals_str, macro_biophys_gain_nats FROM horizon_bubbles WHERE comp_id=?",
        (cid,),
    ):
        for s in (li, ri):
            if not s:
                continue
            for p in s.split(","):
                if not p:
                    continue
                si, st, ln = map(int, p.split(":"))
                if si == h_si:
                    if gain <= -5.0:
                        t4_mask[st : min(n, st + ln)] = True
                    elif gain > 0.0:
                        t3_mask[st : min(n, st + ln)] = True

    # Extract authentic 5-vertebrate sequence excerpts directly from 000_FUS.hdb
    # Representative taxa spanning 450 Myr: Human, Mouse (Apodemus), Chicken, Zebrafish, Great white shark
    pick_specs = [
        ("Human", "HUMAN_P35637"),
        ("Mouse", "Apodemus_sylvaticus"),
        ("Chicken", "Gallus_gallus"),
        ("Zebrafish", "Danio_rerio"),
        ("Shark", "Carcharodon_carcharias"),
    ]
    pick_ids = []
    for lbl, pat in pick_specs:
        si = [k for k, (nm, _) in seq_by_idx.items() if pat in nm][0]
        pick_ids.append((lbl, si))

    def fetch_anchor(col_exact):
        rows = cur.execute(
            "SELECT bs.local_seq_idx, bs.start_pos, bs.end_pos FROM blocks b "
            "JOIN block_segments bs ON b.comp_id=bs.comp_id AND b.block_id=bs.block_id "
            "WHERE b.comp_id=? AND b.col_start=?",
            (cid, col_exact),
        ).fetchall()
        return {r[0]: (r[1], r[2], seq_by_idx[r[0]][1][r[1]:r[2]]) for r in rows}

    # 1) Type II clade-restricted block (exact SQUINT columns 1049..1086: human aa 133-146, amniote-aligned)
    t2_rows = cur.execute(
        "SELECT b.col_start, b.col_len, b.scale, bs.local_seq_idx, bs.start_pos, bs.end_pos "
        "FROM blocks b JOIN block_segments bs ON b.comp_id=bs.comp_id AND b.block_id=bs.block_id "
        "WHERE b.comp_id=? AND b.col_start >= 1049 AND b.col_start <= 1086 AND b.scale='CladeLocalFine' "
        "ORDER BY b.col_start",
        (cid,),
    ).fetchall()
    t2_cols = {}
    for cs, cl, sc, si, sp, ep in t2_rows:
        sub = seq_by_idx[si][1][sp:ep]
        for i in range(cl):
            t2_cols.setdefault(cs + i, {})[si] = sub[i] if i < len(sub) else "-"
    amniote_sis = [pick_ids[0][1], pick_ids[1][1], pick_ids[2][1]]
    t2_col_keys = [c for c in sorted(t2_cols) if all(s in t2_cols[c] for s in amniote_sis)]
    t2_excerpt = []
    for lbl, si in pick_ids:
        if si in amniote_sis:
            t2_excerpt.append((lbl, "".join(t2_cols[c].get(si, "-") for c in t2_col_keys)))
        else:
            t2_excerpt.append((lbl, None))  # Unpaired in fishes

    # 2) Type III/IV anchored RGG1 bubble (between locked GlobalFine anchors col 1157 'NQY' and col 1832 'SDRG')
    anc_l = fetch_anchor(1157)
    anc_r = fetch_anchor(1832)
    t3_excerpt = []
    for lbl, si in pick_ids:
        sl = anc_l[si]
        sr = anc_r[si]
        raw_mid = seq_by_idx[si][1][sl[1]:sr[0]]
        t3_excerpt.append((lbl, sl[2], raw_mid, sr[2]))

    # 3) Type I universal folded RRM core (block col_start 1954, offset +2..+22 -> human aa 286-305, P_pos=0.998)
    anc_rrm = fetch_anchor(1954)
    t1_excerpt = []
    for lbl, si in pick_ids:
        _, _, s = anc_rrm[si]
        t1_excerpt.append((lbl, s[2:22]))  # 20 conserved RRM columns: TIFVQGLGENVTIESVADYF

    con.close()

    l_ind = local_null_code_length_bits(h_seq, win=21)
    excerpts = {"type2": t2_excerpt, "type3": t3_excerpt, "type1": t1_excerpt}
    return h_seq, l_ind, post_arr, scale_arr, t3_mask, t4_mask, excerpts


def draw_cladogram(ax, x0, x1, ys, root_col=INK, mam_col=SAGE, fish_col=SUBINK):
    """Clean 6-taxon rooted tree (top 3 = Mammals, bottom 3 = Fishes)."""
    xm_root = x0 + 0.10 * (x1 - x0)
    xm_clade = x0 + 0.42 * (x1 - x0)
    xm_sub = x0 + 0.72 * (x1 - x0)

    y_mam_top = 0.5 * (ys[0] + ys[1])
    y_mam = 0.5 * (y_mam_top + ys[2])
    y_fish_top = 0.5 * (ys[3] + ys[4])
    y_fish = 0.5 * (y_fish_top + ys[5])
    y_root = 0.5 * (y_mam + y_fish)

    ax.plot([x0, xm_root], [y_root, y_root], color=root_col, lw=1.35)
    ax.plot([xm_root, xm_root], [y_fish, y_mam], color=root_col, lw=1.25)
    ax.plot([xm_root, xm_clade], [y_mam, y_mam], color=mam_col, lw=1.35)
    ax.plot([xm_clade, xm_clade], [ys[2], y_mam_top], color=mam_col, lw=1.2)
    ax.plot([xm_clade, xm_sub], [y_mam_top, y_mam_top], color=mam_col, lw=1.1)
    ax.plot([xm_sub, xm_sub], [ys[1], ys[0]], color=mam_col, lw=1.1)
    ax.plot([xm_sub, x1], [ys[0], ys[0]], color=mam_col, lw=1.1)
    ax.plot([xm_sub, x1], [ys[1], ys[1]], color=mam_col, lw=1.1)
    ax.plot([xm_clade, x1], [ys[2], ys[2]], color=mam_col, lw=1.1)

    ax.plot([xm_root, xm_clade], [y_fish, y_fish], color=fish_col, lw=1.2)
    ax.plot([xm_clade, xm_clade], [ys[5], y_fish_top], color=fish_col, lw=1.1)
    ax.plot([xm_clade, xm_sub], [y_fish_top, y_fish_top], color=fish_col, lw=1.05)
    ax.plot([xm_sub, xm_sub], [ys[4], ys[3]], color=fish_col, lw=1.05)
    ax.plot([xm_sub, x1], [ys[3], ys[3]], color=fish_col, lw=1.05)
    ax.plot([xm_sub, x1], [ys[4], ys[4]], color=fish_col, lw=1.05)
    ax.plot([xm_clade, x1], [ys[5], ys[5]], color=fish_col, lw=1.05)

    return (xm_root, y_root), (xm_clade, y_mam)


def draw_panel_a(ax):
    """Panel A: Standard Flat MSA vs. SQUINT Tree-Indexed Archive (muted Nature palette)."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 35.5)
    ax.axis("off")

    ax.text(
        0.0, 34.4,
        "A   Flat rectangular alignment versus SQUINT tree-indexed multi-scale homology",
        fontsize=10.4, fontweight="bold", color=INK, va="center",
    )

    ys = [23.6, 20.6, 17.6, 12.7, 9.7, 6.7]
    row_h = 2.0
    taxa = ["Human", "Mouse", "Bat", "Zebrafish", "Fugu", "Shark"]

    # Left container: Standard Flat MSA
    ax.add_patch(FancyBboxPatch(
        (0.4, 1.0), 44.6, 31.3, boxstyle="round,pad=0.3,rounding_size=0.7",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=0,
    ))
    ax.text(22.7, 30.8, "Standard flat MSA", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=INK)

    draw_cladogram(ax, 1.2, 4.9, ys, root_col=SUBINK, mam_col=SUBINK, fish_col=SUBINK)
    for y, name in zip(ys, taxa):
        ax.text(5.3, y, name, ha="left", va="center", fontsize=7.6, color=SUBINK)
    ax.text(2.1, 26.3, "Mammals", ha="left", va="center", fontsize=7.2, color=SUBINK, style="italic")
    ax.text(2.1, 4.0, "Fishes", ha="left", va="center", fontsize=7.2, color=SUBINK, style="italic")

    ax.add_patch(Rectangle((12.4, 5.1), 31.4, 20.1, facecolor="white", edgecolor="#CBD5E1", lw=0.8, zorder=1))

    # Core 1
    for y in ys:
        ax.add_patch(Rectangle((12.8, y - row_h / 2), 4.4, row_h, facecolor=INDIGO, alpha=0.90, edgecolor="white", lw=0.4, zorder=2))
        for cx in np.linspace(13.5, 16.5, 4):
            ax.plot([cx, cx], [y - row_h / 2 + 0.15, y + row_h / 2 - 0.15], color="white", lw=0.45, alpha=0.45, zorder=3)

    # Contaminated clade block
    for idx, y in enumerate(ys):
        if idx < 3:
            ax.add_patch(Rectangle((17.7, y - row_h / 2), 5.6, row_h, facecolor=SAGE, alpha=0.88, edgecolor="white", lw=0.4, zorder=2))
        else:
            ax.add_patch(Rectangle((17.7, y - row_h / 2), 5.6, row_h, facecolor="#F8E7E7", edgecolor=CRIMSON, lw=0.55, hatch="///", alpha=0.90, zorder=2))
            ax.plot([18.5, 20.0], [y, y], color=CRIMSON, lw=1.05, zorder=3)
            ax.plot([21.3, 22.5], [y, y], color=CRIMSON, lw=1.05, zorder=3)

    ax.plot([17.55, 17.55], [4.5, 25.8], color=CRIMSON, lw=0.95, ls="--", zorder=5)
    ax.plot([23.45, 23.45], [4.5, 25.8], color=CRIMSON, lw=0.95, ls="--", zorder=5)
    ax.text(20.5, 26.2, "Column trimmer\nerases clade block", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color=CRIMSON, linespacing=1.05)

    # Core 2
    for y in ys:
        ax.add_patch(Rectangle((23.8, y - row_h / 2), 3.2, row_h, facecolor=INDIGO, alpha=0.90, edgecolor="white", lw=0.4, zorder=2))

    # Shattered unalignable region
    rng_bars = [
        [(27.6, 1.5, OCHRE), (30.0, 2.2, OCHRE), (33.3, 1.8, TERRA), (36.3, 1.6, TERRA)],
        [(27.9, 2.0, OCHRE), (30.8, 1.6, OCHRE), (33.8, 2.0, TERRA), (36.7, 1.3, TERRA)],
        [(27.5, 1.3, OCHRE), (29.6, 2.3, OCHRE), (33.0, 1.7, TERRA), (35.7, 2.1, TERRA)],
        [(28.3, 1.8, OCHRE), (31.3, 1.5, OCHRE), (33.6, 1.6, PLUM), (36.4, 1.5, PLUM)],
        [(27.7, 1.6, OCHRE), (30.5, 1.9, OCHRE), (34.2, 1.8, PLUM), (36.9, 1.1, PLUM)],
        [(28.1, 1.4, OCHRE), (31.0, 2.1, OCHRE), (33.4, 1.9, PLUM), (36.1, 1.8, PLUM)],
    ]
    for y, segs in zip(ys, rng_bars):
        ax.plot([27.5, 38.2], [y, y], color=MUTED, lw=0.8, zorder=2)
        for sx, sw, sc in segs:
            ax.add_patch(Rectangle((sx, y - row_h * 0.42), sw, row_h * 0.84, facecolor=sc, alpha=0.82, edgecolor="white", lw=0.35, zorder=3))

    # Core 3
    for y in ys:
        ax.add_patch(Rectangle((38.8, y - row_h / 2), 4.5, row_h, facecolor=INDIGO, alpha=0.90, edgecolor="white", lw=0.4, zorder=2))

    ax.text(20.5, 2.8, "Outgroup\ncontamination", ha="center", va="center", fontsize=7.4, color=CRIMSON, fontweight="bold", linespacing=1.08)
    ax.text(33.1, 2.8, "Spurious gaps & pairing\nacross unalignable loops", ha="center", va="center", fontsize=7.4, color=SUBINK, linespacing=1.08)

    # Center arrow
    ax.add_patch(FancyArrowPatch(
        (45.5, 16.0), (49.3, 16.0),
        arrowstyle="-|>,head_length=5.5,head_width=3.8", color=INK, lw=1.4, zorder=4,
    ))
    ax.text(47.4, 18.2, "MDL", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)

    # Right container: SQUINT Tree-Indexed Archive
    ax.add_patch(FancyBboxPatch(
        (49.8, 1.0), 49.8, 31.3, boxstyle="round,pad=0.3,rounding_size=0.7",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=0,
    ))
    ax.text(74.7, 30.8, "SQUINT tree-indexed archive", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=INK)

    (rx, ry), (mx, my) = draw_cladogram(ax, 51.0, 54.6, ys, root_col=INDIGO, mam_col=SAGE, fish_col=SUBINK)
    ax.scatter([rx], [ry], s=28, color=INDIGO, zorder=6)
    ax.scatter([mx], [my], s=28, color=SAGE, zorder=6)
    ax.text(rx + 0.5, ry + 0.1, "Root", ha="left", va="center", fontsize=6.9, fontweight="bold", color=INDIGO,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.35))
    ax.text(mx - 0.1, 26.3, "Clade u", ha="center", va="center", fontsize=6.9, fontweight="bold", color=SAGE)

    for y, name in zip(ys, taxa):
        ax.text(55.0, y, name, ha="left", va="center", fontsize=7.6, color=SUBINK)

    # Core Anchor 1
    ax.add_patch(FancyBboxPatch((62.0, 5.2), 4.6, 19.9, boxstyle="round,pad=0.08,rounding_size=0.45",
                                facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.85, zorder=1))
    for y in ys:
        ax.add_patch(Rectangle((62.35, y - row_h / 2), 3.9, row_h, facecolor=INDIGO, alpha=0.92, edgecolor="white", lw=0.4, zorder=2))
    ax.text(64.3, 26.3, "Core", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INDIGO)
    ax.text(64.3, 2.8, "Universal\ncore", ha="center", va="center", fontsize=7.2, color=INDIGO, linespacing=1.08)

    # Clade-restricted block
    ax.add_patch(FancyBboxPatch((67.3, 16.1), 5.8, 9.0, boxstyle="round,pad=0.08,rounding_size=0.45",
                                facecolor=SAGE_BG, edgecolor=SAGE, lw=0.9, zorder=1))
    for y in ys[:3]:
        ax.add_patch(Rectangle((67.65, y - row_h / 2), 5.1, row_h, facecolor=SAGE, alpha=0.92, edgecolor="white", lw=0.4, zorder=2))
    for y in ys[3:]:
        ax.plot([66.6, 73.9], [y, y], color="#CBD5E1", lw=1.0, ls=":", zorder=1)
    ax.text(70.2, 9.7, "Unpaired\nin fishes", ha="center", va="center", fontsize=7.0, color=SUBINK, style="italic", linespacing=1.08)
    ax.text(70.2, 26.3, "Clade", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=SAGE)
    ax.text(70.2, 2.8, "Clade-restricted\nblock", ha="center", va="center", fontsize=7.2, color=SAGE, linespacing=1.08)

    # Core Anchor 2
    ax.add_patch(FancyBboxPatch((73.8, 5.2), 3.0, 19.9, boxstyle="round,pad=0.08,rounding_size=0.45",
                                facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.85, zorder=1))
    for y in ys:
        ax.add_patch(Rectangle((74.1, y - row_h / 2), 2.4, row_h, facecolor=INDIGO, alpha=0.92, edgecolor="white", lw=0.4, zorder=2))

    # Compositional bubble
    ax.add_patch(FancyBboxPatch((77.5, 5.2), 7.8, 19.9, boxstyle="round,pad=0.08,rounding_size=1.1",
                                facecolor=OCHRE_BG, edgecolor=OCHRE, lw=0.95, zorder=1))
    t3_lens = [5.8, 6.7, 5.0, 6.9, 5.3, 6.2]
    dot_pal = [OCHRE, "#9A6B1E", "#4A7C9B", OCHRE, "#9A6B1E", "#4A7C9B"]
    rng_offsets = [
        [0.12, 0.30, 0.50, 0.72, 0.88],
        [0.18, 0.38, 0.55, 0.78, 0.91],
        [0.14, 0.42, 0.62, 0.84],
        [0.10, 0.28, 0.48, 0.68, 0.89],
        [0.20, 0.44, 0.66, 0.86],
        [0.15, 0.34, 0.58, 0.76, 0.90],
    ]
    for i, (y, ln, offs) in enumerate(zip(ys, t3_lens, rng_offsets)):
        sx = 81.4 - ln / 2.0
        ax.plot([sx, sx + ln], [y, y], color=OCHRE_LT, lw=2.6, solid_capstyle="round", zorder=2)
        for k, f in enumerate(offs):
            c = dot_pal[(k + i) % len(dot_pal)]
            ax.scatter([sx + f * ln], [y], s=15, color=c, edgecolor="white", lw=0.3, zorder=3)
    ax.text(81.4, 26.3, "Bubble", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OCHRE)
    ax.text(81.4, 2.8, "Compositional\nbubble", ha="center", va="center", fontsize=7.2, color="#8A5E18", linespacing=1.08)

    # Core Anchor 3
    ax.add_patch(FancyBboxPatch((86.0, 5.2), 2.1, 19.9, boxstyle="round,pad=0.08,rounding_size=0.35",
                                facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.85, zorder=1))
    for y in ys:
        ax.add_patch(Rectangle((86.25, y - row_h / 2), 1.6, row_h, facecolor=INDIGO, alpha=0.92, edgecolor="white", lw=0.35, zorder=2))

    # Regime switch
    ax.add_patch(FancyBboxPatch((88.7, 16.1), 7.3, 9.0, boxstyle="round,pad=0.08,rounding_size=0.95",
                                facecolor=TERRA_BG, edgecolor=TERRA, lw=0.95, zorder=1))
    ax.add_patch(FancyBboxPatch((88.7, 5.2), 7.3, 9.0, boxstyle="round,pad=0.08,rounding_size=0.95",
                                facecolor=PLUM_BG, edgecolor=PLUM, lw=0.95, zorder=1))
    ax.plot([89.2, 95.5], [15.15, 15.15], color=TERRA, lw=0.85, ls="--", zorder=2)
    for i, y in enumerate(ys):
        ln = [5.5, 6.2, 5.1, 6.0, 4.9, 5.8][i]
        sx = 92.35 - ln / 2.0
        if i < 3:
            ax.plot([sx, sx + ln], [y, y], color=TERRA_LT, lw=2.6, solid_capstyle="round", zorder=2)
            for f in [0.18, 0.45, 0.72, 0.90]:
                ax.scatter([sx + f * ln], [y], s=15, color=TERRA, edgecolor="white", lw=0.3, zorder=3)
        else:
            ax.plot([sx, sx + ln], [y, y], color=PLUM_LT, lw=2.6, solid_capstyle="round", zorder=2)
            for f in [0.15, 0.40, 0.68, 0.88]:
                ax.scatter([sx + f * ln], [y], s=15, color=PLUM, edgecolor="white", lw=0.3, zorder=3)
    ax.text(92.35, 26.3, "Switch", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TERRA)
    ax.text(92.35, 2.8, "Regime\nswitch", ha="center", va="center", fontsize=7.2, color=TERRA, linespacing=1.08)

    # Type I Anchor 4
    ax.add_patch(FancyBboxPatch((96.6, 5.2), 2.3, 19.9, boxstyle="round,pad=0.08,rounding_size=0.35",
                                facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.85, zorder=1))
    for y in ys:
        ax.add_patch(Rectangle((96.85, y - row_h / 2), 1.8, row_h, facecolor=INDIGO, alpha=0.92, edgecolor="white", lw=0.35, zorder=2))


def draw_panel_b(ax):
    """
    Panel B: True graphic-first visual algorithmic schematic (NO text walls, NO bullet lists!).
    Shows visually:
      (1) Pairwise MDL bit comparison + Forward-Backward corridor + zero-bit horizon gauge
      (2) Sparse homology graph (separating unrelated families) -> BioNJ + bipartition re-split
      (3) Visual tree-to-4-tier icon projection
    """
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 28.5)
    ax.axis("off")

    ax.text(
        0.0, 27.4,
        "B   Visual workflow: pairwise compression, guide-tree refinement, and tree projection",
        fontsize=10.4, fontweight="bold", color=INK, va="center",
    )

    # =========================================================================
    # MODULE 1: Pairwise Compression & Corridor (x = 0.4 .. 34.8)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.4, 0.8), 34.4, 24.4, boxstyle="round,pad=0.25,rounding_size=0.7",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=0,
    ))
    ax.text(1.6, 23.6, "1  Pairwise compression & horizon", ha="left", va="center",
            fontsize=9.0, fontweight="bold", color=INK)

    # Graphic 1A: Visual bit-length comparison bars (left side)
    ax.text(9.0, 21.0, "Independent vs. joint bits", ha="center", va="center", fontsize=7.9, color=SUBINK)
    # Core pair: L_ind long, L_joint shorter -> ΔL > 0
    ax.text(1.8, 18.2, "Core", ha="left", va="center", fontsize=7.7, fontweight="bold", color=INDIGO)
    ax.add_patch(Rectangle((5.7, 18.35), 9.0, 1.35, facecolor=OCHRE_LT, edgecolor=OCHRE, lw=0.7))
    ax.text(10.2, 19.02, r"$L_{\mathrm{ind}}$", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#7A5012")
    ax.add_patch(Rectangle((5.7, 16.65), 4.7, 1.35, facecolor=INDIGO, alpha=0.90, edgecolor="none"))
    ax.text(8.05, 17.32, r"$L_{\mathrm{joint}}$", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")
    ax.add_patch(Rectangle((10.4, 16.65), 4.3, 1.35, facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.75, ls="--"))
    ax.text(12.55, 17.32, r"$\Delta L>0$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INDIGO)

    # Repeat pair: L_ind already short (repeat compressor!) -> L_joint >= L_ind -> abstain
    ax.text(1.8, 13.4, "Repeat", ha="left", va="center", fontsize=7.7, fontweight="bold", color="#8A5E18")
    ax.add_patch(Rectangle((5.7, 13.55), 4.9, 1.35, facecolor=OCHRE, alpha=0.86, edgecolor="none"))
    ax.text(8.15, 14.22, r"$L_{\mathrm{ind}}$", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white")
    ax.add_patch(Rectangle((5.7, 11.85), 5.6, 1.35, facecolor="#CBD5E1", edgecolor=SUBINK, lw=0.6))
    ax.text(11.8, 12.52, r"$\Delta L \leq 0$", ha="left", va="center", fontsize=7.2, fontweight="bold", color="#8A5E18")

    # Graphic 1B: Mini 2D Forward-Backward corridor + frameshift path matrix
    mx0, my0, mw, mh = 19.8, 11.2, 13.0, 9.2
    ax.add_patch(Rectangle((mx0, my0), mw, mh, facecolor="white", edgecolor="#CBD5E1", lw=0.8, zorder=1))
    corridor_x = np.linspace(0, 1, 20)
    top_y = np.clip(corridor_x + 0.22, 0, 1)
    bot_y = np.clip(corridor_x - 0.22, 0, 1)
    poly_x = np.concatenate([mx0 + corridor_x * mw, mx0 + corridor_x[::-1] * mw])
    poly_y = np.concatenate([my0 + (1 - top_y) * mh, my0 + (1 - bot_y[::-1]) * mh])
    ax.fill(poly_x, poly_y, color=INDIGO_BG, alpha=0.95, zorder=2)
    for offset, alph, lww in [(-0.04, 0.35, 1.2), (0.04, 0.35, 1.2), (0.0, 0.95, 1.8)]:
        px = mx0 + np.array([0.05, 0.28, 0.45, 0.55, 0.72, 0.95]) * mw
        py = my0 + (1.0 - np.array([0.06, 0.30, 0.44 + offset, 0.58 + offset, 0.72, 0.94])) * mh
        ax.plot(px, py, color=INDIGO, alpha=alph, lw=lww, zorder=3)
    ax.add_patch(Circle((mx0 + 0.50 * mw, my0 + 0.49 * mh), 1.12, facecolor=OCHRE_BG, edgecolor=OCHRE, lw=0.9, ls="--", zorder=4))
    ax.text(mx0 + mw / 2, my0 + mh + 0.85, "Forward–Backward sum", ha="center", va="bottom", fontsize=7.9, color=SUBINK)
    ax.text(mx0 + mw / 2, my0 - 0.65, "Seq X", ha="center", va="top", fontsize=7.1, color=SUBINK)
    ax.text(mx0 - 0.65, my0 + mh / 2, "Seq Y", ha="right", va="center", fontsize=7.1, color=SUBINK, rotation=90)

    # Bottom visual strip: Divergence-time t grid & zero-bit horizon pill
    ax.text(1.8, 7.6, "First-principles rates", ha="left", va="center", fontsize=7.8, fontweight="bold", color=INK)
    ax.text(1.8, 5.5, "Genetic code + 5 properties", ha="left", va="center", fontsize=7.4, color=SUBINK)
    ax.text(1.8, 3.1, "Divergence grid:", ha="left", va="center", fontsize=7.4, color=SUBINK)
    # Visual discrete grid dots for t
    txs = np.linspace(12.2, 23.2, 7)
    ax.plot([txs[0], txs[-1]], [3.1, 3.1], color=INDIGO_LT, lw=1.4, zorder=2)
    sizes = [14, 22, 34, 48, 34, 22, 14]
    for tx, sz in zip(txs, sizes):
        ax.scatter([tx], [3.1], s=sz, color=INDIGO, edgecolor="white", lw=0.4, zorder=3)
    ax.text(17.7, 1.5, "marginalize t", ha="center", va="center", fontsize=7.1, color=INDIGO, style="italic")

    # Small frameshift icon pill bottom-right
    ax.add_patch(FancyBboxPatch((25.0, 2.0), 8.6, 5.2, boxstyle="round,pad=0.15,rounding_size=0.5",
                                facecolor="white", edgecolor=INDIGO_LT, lw=0.8, zorder=2))
    ax.text(29.3, 5.5, "+frameshift", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INDIGO)
    ax.text(29.3, 3.3, "repair states", ha="center", va="center", fontsize=7.2, color=SUBINK)

    # Connector 1 -> 2
    ax.add_patch(FancyArrowPatch((35.1, 13.0), (37.2, 13.0), arrowstyle="-|>,head_length=5,head_width=3.5", color=INK, lw=1.35, zorder=4))

    # =========================================================================
    # MODULE 2: Homology Graph -> BioNJ -> Topology-Free Refinement (x = 37.5 .. 69.2)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (37.5, 0.8), 31.7, 24.4, boxstyle="round,pad=0.25,rounding_size=0.7",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=0,
    ))
    ax.text(38.7, 23.6, "2  Guide tree & refinement", ha="left", va="center",
            fontsize=9.0, fontweight="bold", color=INK)

    # Graphic 2A: Sparse homology graph (left) — 1 connected blue cluster + 1 disconnected grey family!
    gx = [40.2, 43.2, 41.0, 44.3, 46.2]
    gy = [18.8, 19.6, 15.6, 16.0, 18.0]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 4)]
    for u, v in edges:
        ax.plot([gx[u], gx[v]], [gy[u], gy[v]], color=INDIGO, lw=1.2, alpha=0.75, zorder=2)
    ax.scatter(gx, gy, s=36, color=INDIGO, edgecolor="white", lw=0.6, zorder=3)
    # Disconnected unrelated family below (grey, ΔL <= 0!)
    ux, uy = [40.8, 44.2], [11.2, 10.6]
    ax.plot(ux, uy, color=MUTED, lw=1.1, zorder=2)
    ax.scatter(ux, uy, s=32, color=MUTED, edgecolor="white", lw=0.6, zorder=3)
    ax.plot([39.2, 46.6], [13.3, 13.3], color=OCHRE, lw=0.9, ls=":", zorder=2)
    ax.text(43.2, 8.6, "Unrelated\n(ΔL ≤ 0)", ha="center", va="center", fontsize=7.0, color=SUBINK, linespacing=1.05)
    ax.text(43.2, 21.3, "Homology graph", ha="center", va="center", fontsize=7.9, color=SUBINK)

    # Small arrow graph -> tree
    ax.add_patch(FancyArrowPatch((47.3, 16.2), (49.4, 16.2), arrowstyle="-|>,head_length=4,head_width=2.8", color=SUBINK, lw=1.1, zorder=3))

    # Graphic 2B: Provisional BioNJ tree + Bipartition re-split refinement (right)
    tx0, tx1 = 50.2, 56.2
    tys = [19.4, 17.2, 14.8, 12.6, 10.4]
    # Simple clean BioNJ tree
    ax.plot([tx0, tx0 + 1.4], [14.9, 14.9], color=INK, lw=1.2)
    ax.plot([tx0 + 1.4, tx0 + 1.4], [11.5, 18.3], color=INK, lw=1.1)
    ax.plot([tx0 + 1.4, tx0 + 3.2], [18.3, 18.3], color=SAGE, lw=1.2)
    ax.plot([tx0 + 3.2, tx0 + 3.2], [17.2, 19.4], color=SAGE, lw=1.1)
    ax.plot([tx0 + 3.2, tx1], [19.4, 19.4], color=SAGE, lw=1.1)
    ax.plot([tx0 + 3.2, tx1], [17.2, 17.2], color=SAGE, lw=1.1)
    ax.plot([tx0 + 1.4, tx0 + 3.2], [11.5, 11.5], color=SUBINK, lw=1.1)
    ax.plot([tx0 + 3.2, tx0 + 3.2], [10.4, 14.8], color=SUBINK, lw=1.05)
    for ty in tys[2:]:
        ax.plot([tx0 + 3.2, tx1], [ty, ty], color=SUBINK, lw=1.05)
    ax.text(53.4, 21.3, "Provisional BioNJ", ha="center", va="center", fontsize=7.9, color=SUBINK)

    # Visual bipartition split + curved iterative feedback loop (ample vertical gap for <-> arrow)
    ax.add_patch(FancyBboxPatch((58.4, 16.5), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.5",
                                facecolor=SAGE_BG, edgecolor=SAGE, lw=0.95, zorder=2))
    ax.text(63.0, 18.3, "Subgroup A", ha="center", va="center", fontsize=7.6, fontweight="bold", color=SAGE)

    ax.add_patch(FancyBboxPatch((58.4, 9.6), 9.2, 3.6, boxstyle="round,pad=0.15,rounding_size=0.5",
                                facecolor=INDIGO_BG, edgecolor=INDIGO, lw=0.95, zorder=2))
    ax.text(63.0, 11.4, "Subgroup B", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INDIGO)

    ax.add_patch(FancyArrowPatch((63.0, 16.25), (63.0, 13.45), arrowstyle="<->,head_length=3.8,head_width=2.6", color=INK, lw=1.1, zorder=4))
    # Curved loop indicating iterative refinement back to tree
    ax.add_patch(FancyArrowPatch(
        (65.8, 9.6), (52.5, 9.4),
        connectionstyle="arc3,rad=-0.28",
        arrowstyle="-|>,head_length=4.2,head_width=2.8",
        color=SAGE, lw=1.2, ls="--", zorder=4,
    ))
    ax.text(63.0, 21.3, "Bipartition split", ha="center", va="center", fontsize=7.9, color=SAGE, fontweight="bold")
    ax.text(58.5, 4.9, "Topology-free refinement", ha="center", va="center", fontsize=7.8, fontweight="bold", color=SAGE)
    ax.text(53.4, 2.5, "Breaks guide-tree lock-in; updates tree from cores", ha="center", va="center", fontsize=7.3, color=SUBINK)

    # Connector 2 -> 3
    ax.add_patch(FancyArrowPatch((69.5, 13.0), (71.6, 13.0), arrowstyle="-|>,head_length=5,head_width=3.5", color=INK, lw=1.35, zorder=4))

    # =========================================================================
    # MODULE 3: Visual Tree Projection into Types I–IV (x = 71.9 .. 99.6)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (71.9, 0.8), 27.7, 24.4, boxstyle="round,pad=0.25,rounding_size=0.7",
        facecolor=SURFACE, edgecolor=HAIR, lw=0.85, zorder=0,
    ))
    ax.text(73.1, 23.6, "3  Tree-indexed output (.hdb)", ha="left", va="center",
            fontsize=9.0, fontweight="bold", color=INK)

    # Four visual icon rows (mini-graphic swatch on left + short bold label on right)
    rows = [
        (17.7, INDIGO, INDIGO_BG, "Universal core", "Root positional"),
        (12.6, SAGE, SAGE_BG, "Clade-restricted", "Lineage-scoped"),
        (7.5, OCHRE, OCHRE_BG, "Comp. bubble", "Shared chemistry"),
        (2.4, TERRA, TERRA_BG, "Regime switch", "Clade-locked shift"),
    ]
    for ry, fg, bg, tname, tdesc in rows:
        # Clean icon container on left (x = 73.1 .. 81.8)
        ax.add_patch(FancyBboxPatch((73.1, ry), 8.7, 3.8, boxstyle="round,pad=0.1,rounding_size=0.45",
                                    facecolor=bg, edgecolor=fg, lw=0.85, zorder=2))
        if tname == "Universal core":
            for dy in [0.7, 1.5, 2.3, 3.1]:
                ax.add_patch(Rectangle((74.0, ry + dy - 0.25), 6.9, 0.48, facecolor=INDIGO, alpha=0.9, zorder=3))
        elif tname == "Clade-restricted":
            for dy in [2.3, 3.1]:
                ax.add_patch(Rectangle((74.0, ry + dy - 0.25), 6.9, 0.48, facecolor=SAGE, alpha=0.9, zorder=3))
            for dy in [0.7, 1.5]:
                ax.plot([74.0, 80.9], [ry + dy, ry + dy], color="#CBD5E1", lw=0.9, ls=":", zorder=3)
        elif tname == "Comp. bubble":
            for idx, dy in enumerate([0.8, 1.9, 3.0]):
                ax.plot([74.2 + idx * 0.3, 80.5 - idx * 0.2], [ry + dy, ry + dy], color=OCHRE_LT, lw=1.9, zorder=3)
                ax.scatter([75.3 + idx * 0.5, 77.6 - idx * 0.3, 79.4], [ry + dy] * 3, s=11, color=[OCHRE, "#4A7C9B", OCHRE], zorder=4)
        else:
            ax.plot([74.2, 80.7], [ry + 2.8, ry + 2.8], color=TERRA_LT, lw=2.0, zorder=3)
            ax.scatter([75.4, 77.4, 79.5], [ry + 2.8] * 3, s=11, color=TERRA, zorder=4)
            ax.plot([74.0, 80.9], [ry + 1.9, ry + 1.9], color=TERRA, lw=0.7, ls="--", zorder=3)
            ax.plot([74.2, 80.7], [ry + 1.0, ry + 1.0], color=PLUM_LT, lw=2.0, zorder=3)
            ax.scatter([75.2, 77.6, 79.6], [ry + 1.0] * 3, s=11, color=PLUM, zorder=4)

        # Short, crisp, large label on right
        ax.text(83.0, ry + 2.55, tname, ha="left", va="center", fontsize=8.4, fontweight="bold", color=fg)
        ax.text(83.0, ry + 0.95, tdesc, ha="left", va="center", fontsize=7.9, color=INK)


def draw_sequence_cards(ax_seq, excerpts):
    """Draw 3 side-by-side real FUS sequence zoom-in cards (Type II | Unaligned Type III/IV Bubble | Type I Core)."""
    ax_seq.set_xlim(0, 100)
    ax_seq.set_ylim(0, 15.2)
    ax_seq.axis("off")

    # Subtle connector leader lines from top of each card up toward its Panel C coordinate
    # (kept cleanly below the centered x-axis title)
    def aa_to_x(aa):
        return (aa - 1.0) / 525.0 * 100.0

    connectors = [
        (aa_to_x(139), 13.4, SAGE),     # Type II amniote block (aa 133-146)
        (aa_to_x(209), 49.8, OCHRE),    # Type III/IV RGG1 bubble (aa 161-256)
        (aa_to_x(295), 86.4, INDIGO),   # Type I RRM core (aa 286-305)
    ]
    for x_top, x_card, col in connectors:
        ax_seq.plot([x_top, x_top, x_card, x_card], [14.1, 13.45, 13.45, 12.65],
                    color=col, lw=1.0, ls="-", alpha=0.82, clip_on=False, zorder=1)
        ax_seq.scatter([x_top], [14.1], s=14, color=col, clip_on=False, zorder=5)

    ys = [9.85, 8.20, 6.55, 4.90, 3.25]
    row_h = 1.30

    # =========================================================================
    # CARD 1: Type II Clade-Restricted Block (x = 0.0 .. 26.8)
    # =========================================================================
    c1_x0, c1_w = 0.0, 26.8
    ax_seq.add_patch(FancyBboxPatch(
        (c1_x0, 0.35), c1_w, 12.25, boxstyle="round,pad=0.12,rounding_size=0.55",
        facecolor=SURFACE, edgecolor=SAGE, lw=0.95, zorder=1,
    ))
    ax_seq.text(c1_x0 + 0.9, 11.65, "Clade-restricted: amniote block (aa 133–146)",
                ha="left", va="center", fontsize=7.9, fontweight="bold", color=SAGE)

    t2_rows = excerpts["type2"]
    amniote_strs = [s for _, s in t2_rows if s is not None]
    n_t2 = len(amniote_strs[0])
    gx0 = c1_x0 + 6.9
    cw1 = (c1_w - 7.7) / n_t2

    for idx, (lbl, seq) in enumerate(t2_rows):
        y = ys[idx]
        ax_seq.text(c1_x0 + 0.9, y, lbl, ha="left", va="center", fontsize=7.2,
                    color=INK if seq is not None else SUBINK, fontweight="bold" if lbl == "Human" else "normal")
        if seq is not None:
            for ci, ch in enumerate(seq):
                col_chars = [s[ci] for s in amniote_strs]
                is_cons = (col_chars.count(ch) >= 2)
                cx = gx0 + ci * cw1
                if is_cons:
                    ax_seq.add_patch(Rectangle(
                        (cx, y - row_h / 2), cw1 * 0.92, row_h,
                        facecolor=SAGE_BG, edgecolor=SAGE_LT, lw=0.35, zorder=2,
                    ))
                ax_seq.text(cx + cw1 * 0.46, y, ch, ha="center", va="center",
                            fontsize=7.3, family="monospace",
                            fontweight="bold" if is_cons else "normal",
                            color=SAGE if is_cons else SUBINK, zorder=3)
        else:
            ax_seq.plot([gx0, c1_x0 + c1_w - 0.9], [y, y], color="#CBD5E1", lw=0.9, ls=":", zorder=2)
            if idx == 3:
                ax_seq.text(gx0 + (c1_w - 7.7) * 0.5, 4.08, "unpaired in fishes (no forced columns)",
                            ha="center", va="center", fontsize=6.9, style="italic", color=SUBINK,
                            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=4)
    ax_seq.text(c1_x0 + c1_w * 0.5, 1.25, "Aligned within amniotes; zero outgroup forcing",
                ha="center", va="center", fontsize=6.5, color=SAGE, style="italic")

    # =========================================================================
    # CARD 2: Type III/IV Anchored RGG1 Bubble — DELIBERATELY UNALIGNED! (x = 28.4 .. 71.2)
    # =========================================================================
    c2_x0, c2_w = 28.4, 42.8
    ax_seq.add_patch(FancyBboxPatch(
        (c2_x0, 0.35), c2_w, 12.25, boxstyle="round,pad=0.12,rounding_size=0.55",
        facecolor=SURFACE, edgecolor=OCHRE, lw=0.95, zorder=1,
    ))
    ax_seq.text(c2_x0 + 0.9, 11.65, "Anchored RGG1 bubble (aa 161–256) — deliberately unaligned",
                ha="left", va="center", fontsize=7.9, fontweight="bold", color="#8A5E18")

    t3_rows = excerpts["type3"]
    ax_seq.add_patch(FancyBboxPatch(
        (c2_x0 + 6.6, 2.25), 4.0, 8.55, boxstyle="round,pad=0.04,rounding_size=0.35",
        facecolor=INDIGO_BG, edgecolor=INDIGO_LT, lw=0.65, zorder=2,
    ))
    ax_seq.add_patch(FancyBboxPatch(
        (c2_x0 + 11.1, 2.25), 25.0, 8.55, boxstyle="round,pad=0.04,rounding_size=0.65",
        facecolor=OCHRE_BG, edgecolor=OCHRE, lw=0.8, ls="--", zorder=2,
    ))
    ax_seq.add_patch(FancyBboxPatch(
        (c2_x0 + 36.6, 2.25), 5.3, 8.55, boxstyle="round,pad=0.04,rounding_size=0.35",
        facecolor=INDIGO_BG, edgecolor=INDIGO_LT, lw=0.65, zorder=2,
    ))
    ax_seq.text(c2_x0 + 8.6, 1.25, "Anchor", ha="center", va="center", fontsize=6.5, color=INDIGO, fontweight="bold")
    ax_seq.text(c2_x0 + 23.6, 1.25, "Raw variable-length strings (zero gaps; conserved G/Y/R chemistry)",
                ha="center", va="center", fontsize=6.5, color="#8A5E18", style="italic")
    ax_seq.text(c2_x0 + 39.25, 1.25, "Anchor", ha="center", va="center", fontsize=6.5, color=INDIGO, fontweight="bold")

    max_len = max(len(m) for _, _, m, _ in t3_rows)
    for idx, (lbl, anc_l, mid, anc_r) in enumerate(t3_rows):
        y = ys[idx]
        ax_seq.text(c2_x0 + 0.9, y, lbl, ha="left", va="center", fontsize=7.2,
                    color=INK, fontweight="bold" if lbl == "Human" else "normal")
        for ci, ch in enumerate(anc_l):
            ax_seq.text(c2_x0 + 7.25 + ci * 1.15, y, ch, ha="center", va="center",
                        fontsize=7.2, family="monospace", fontweight="bold", color=INDIGO, zorder=3)
        n_show = int(round(17 + 7 * (len(mid) / max_len)))
        snippet = mid[:n_show]
        pill_w = 13.8 + 9.8 * (len(mid) / max_len)
        ax_seq.add_patch(FancyBboxPatch(
            (c2_x0 + 11.6, y - 0.56), pill_w, 1.12, boxstyle="round,pad=0.04,rounding_size=0.45",
            facecolor="white", edgecolor=OCHRE_LT, lw=0.6, zorder=3,
        ))
        ax_seq.text(c2_x0 + 12.05, y, f"{snippet}...", ha="left", va="center",
                    fontsize=6.65, family="monospace", color="#7A5012", zorder=4)
        ax_seq.text(c2_x0 + 11.6 + pill_w - 0.35, y, f"{len(mid)} aa", ha="right", va="center",
                    fontsize=6.4, fontweight="bold", color=TERRA if len(mid) >= 85 else "#8A5E18", zorder=4)
        for ci, ch in enumerate(anc_r):
            ax_seq.text(c2_x0 + 37.25 + ci * 1.18, y, ch, ha="center", va="center",
                        fontsize=7.2, family="monospace", fontweight="bold", color=INDIGO, zorder=3)

    # =========================================================================
    # CARD 3: Type I Universal Folded RRM Core (x = 72.8 .. 100.0)
    # =========================================================================
    c3_x0, c3_w = 72.8, 27.2
    ax_seq.add_patch(FancyBboxPatch(
        (c3_x0, 0.35), c3_w, 12.25, boxstyle="round,pad=0.12,rounding_size=0.55",
        facecolor=SURFACE, edgecolor=INDIGO, lw=0.95, zorder=1,
    ))
    ax_seq.text(c3_x0 + 0.9, 11.65, "Universal core: RRM (aa 286–305, P = 0.998)",
                ha="left", va="center", fontsize=7.9, fontweight="bold", color=INDIGO)

    t1_rows = excerpts["type1"]
    n_t1 = len(t1_rows[0][1])
    gx3 = c3_x0 + 6.7
    cw3 = (c3_w - 7.4) / n_t1
    all_t1 = [s for _, s in t1_rows]

    for idx, (lbl, seq) in enumerate(t1_rows):
        y = ys[idx]
        ax_seq.text(c3_x0 + 0.9, y, lbl, ha="left", va="center", fontsize=7.2,
                    color=INK, fontweight="bold" if lbl == "Human" else "normal")
        for ci, ch in enumerate(seq):
            col_chars = [s[ci] for s in all_t1]
            is_id = (len(set(col_chars)) == 1)
            is_maj = (col_chars.count(ch) >= 3)
            cx = gx3 + ci * cw3
            if is_id:
                ax_seq.add_patch(Rectangle(
                    (cx, y - row_h / 2), cw3 * 0.92, row_h,
                    facecolor=INDIGO_BG, edgecolor=INDIGO_LT, lw=0.32, zorder=2,
                ))
            ax_seq.text(cx + cw3 * 0.46, y, ch, ha="center", va="center",
                        fontsize=7.0, family="monospace",
                        fontweight="bold" if is_maj else "normal",
                        color=INDIGO if is_maj else SUBINK, zorder=3)
    ax_seq.text(c3_x0 + c3_w * 0.5, 1.25, "Column-locked across 450 Myr (Human to Shark)",
                ha="center", va="center", fontsize=6.5, color=INDIGO, style="italic")


def draw_panel_c(fig, gs_slot, h_seq, l_ind, post_arr, scale_arr, t3_mask, t4_mask, excerpts):
    """Panel C: Vertebrate FUS (33 species, 450 Myr) + 3 real sequence zoom-in cards."""
    n = len(h_seq)
    xs = np.arange(1, n + 1)

    gs_c = gs_slot.subgridspec(4, 1, height_ratios=[0.36, 0.80, 0.74, 1.10], hspace=0.22)
    ax_dom = fig.add_subplot(gs_c[0, 0])
    ax_bit = fig.add_subplot(gs_c[1, 0], sharex=ax_dom)
    ax_pos = fig.add_subplot(gs_c[2, 0], sharex=ax_dom)
    ax_seq = fig.add_subplot(gs_c[3, 0])

    domains = [
        (1, 165, "QGSY (IDR)", OCHRE_BG, "#8A5E18"),
        (166, 267, "RGG1", OCHRE_LT, "#7A5012"),
        (284, 375, "RRM (folded)", INDIGO_BG, INDIGO),
        (376, 417, "RGG2", OCHRE_LT, "#7A5012"),
        (418, 453, "ZnF", INDIGO_BG, INDIGO),
        (454, 501, "RGG3", OCHRE_LT, "#7A5012"),
        (502, 526, "NLS", INDIGO_BG, INDIGO),
    ]
    for s, e, lbl, bg, fg in domains:
        ax_dom.add_patch(Rectangle((s, 0.50), e - s, 0.46, facecolor=bg, edgecolor="white", lw=0.6))
        ax_dom.text(0.5 * (s + e), 0.73, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color=fg)
        if lbl in ("RRM (folded)", "ZnF", "NLS"):
            ax_bit.axvspan(s, e, color=INDIGO_BG, alpha=0.80, zorder=0)
            ax_pos.axvspan(s, e, color=INDIGO_BG, alpha=0.80, zorder=0)

    for pos in range(n):
        if t4_mask[pos]:
            col = TERRA
        elif scale_arr[pos] == 1:
            col = INDIGO
        elif scale_arr[pos] == 2:
            col = SAGE
        elif t3_mask[pos]:
            col = OCHRE
        else:
            col = "#E2E8F0"
        ax_dom.add_patch(Rectangle((pos + 1, 0.08), 1.0, 0.30, facecolor=col, edgecolor="none"))

    ax_dom.set_xlim(1, n)
    ax_dom.set_ylim(0, 1.05)
    ax_dom.axis("off")
    ax_dom.text(-8, 0.73, "Domains", ha="right", va="center", fontsize=8.4, color=SUBINK)
    ax_dom.text(-8, 0.23, "SQUINT", ha="right", va="center", fontsize=8.4, color=SUBINK)
    ax_dom.set_title(
        "C   Vertebrate FUS (33 species, 450 Myr): repeat-aware horizon resolves all four regimes",
        loc="left", fontweight="bold", color=INK, fontsize=10.4, pad=9,
    )

    # Compact color-chip legend on top right of Panel C
    leg_items = [(INDIGO, "Core", 40.0), (SAGE, "Clade block", 59.0), (OCHRE, "Comp. bubble", 66.0), (TERRA, "Regime switch", 55.0)]
    lx = 311.0
    for col, lbl, step_x in leg_items:
        ax_dom.add_patch(Rectangle((lx, 1.15), 8.0, 0.22, facecolor=col, edgecolor="none", clip_on=False))
        ax_dom.text(lx + 10.0, 1.26, lbl, ha="left", va="center", fontsize=7.6, color=INK, clip_on=False)
        lx += step_x

    # Track 1: Real L_ind(i) bits/aa
    unif_bits = math.log2(20.0)
    rgg1_min_idx = 165 + int(np.argmin(l_ind[165:260]))
    rgg1_min_val = float(l_ind[rgg1_min_idx])
    rrm_mean_val = float(np.mean(l_ind[284:375]))
    ax_bit.axhline(unif_bits, color=MUTED, lw=0.9, ls="--", zorder=1)
    ax_bit.text(n - 3, unif_bits + 0.09, "Uniform null (4.32)", ha="right", va="bottom", fontsize=7.8, color=SUBINK)
    ax_bit.fill_between(xs, l_ind, unif_bits, color=OCHRE_LT, alpha=0.42, zorder=2)
    ax_bit.plot(xs, l_ind, color="#8A5E18", lw=1.3, zorder=3)
    ax_bit.set_ylabel(r"$L_{\mathrm{ind}}$ (bits/aa)", fontsize=8.6)
    ax_bit.set_ylim(1.25, 4.85)
    ax_bit.set_yticks([1.5, 2.5, 3.5, 4.32])
    ax_bit.set_yticklabels(["1.5", "2.5", "3.5", "4.3"])
    plt.setp(ax_bit.get_xticklabels(), visible=False)

    ax_bit.annotate(
        f"Gly repeats ({rgg1_min_val:.1f} bits/aa)",
        xy=(rgg1_min_idx + 1, rgg1_min_val), xytext=(116, 1.65),
        fontsize=8.1, color="#8A5E18", fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color="#8A5E18", lw=0.95),
    )
    ax_bit.text(330, 3.05, f"Folded core\n({rrm_mean_val:.1f} bits/aa)",
                fontsize=8.1, color=INDIGO, fontweight="bold", ha="center")

    # Track 2: Exact SQUINT marginal positional posterior P_pos(i) + Type III/IV bubbles
    t1_post = np.where((scale_arr == 1) & (~t4_mask), post_arr, 0.0)
    t2_post = np.where((scale_arr == 2) & (~t4_mask), post_arr, 0.0)
    ax_pos.bar(xs, t1_post, width=1.0, color=INDIGO, alpha=0.90, edgecolor="none", zorder=3)
    ax_pos.bar(xs, t2_post, width=1.0, color=SAGE, alpha=0.90, edgecolor="none", zorder=3)

    t3_y = np.where((scale_arr == 0) & t3_mask & (~t4_mask), 0.19, 0.0)
    t4_y = np.where(t4_mask, 0.27, 0.0)
    ax_pos.bar(xs, t3_y, width=1.0, color=OCHRE, alpha=0.95, edgecolor="none", zorder=4)
    ax_pos.bar(xs, t4_y, width=1.0, color=TERRA, alpha=0.96, edgecolor="none", zorder=5)

    ax_pos.axhline(0.5, color=HAIR, lw=0.75, ls=":", zorder=1)
    ax_pos.set_ylabel(r"Posterior $P_{\mathrm{pos}}$", fontsize=8.6)
    ax_pos.set_xlabel("Human FUS residue coordinate (UniProt P35637)", fontsize=8.6, labelpad=2)
    ax_pos.set_ylim(0, 1.18)
    ax_pos.set_yticks([0.0, 0.5, 1.0])

    ax_pos.text(330, 0.54, "Core\n(0.998)", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    ax_pos.text(435.5, 0.54, "ZnF", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
    ax_pos.annotate(
        "Compositional bubbles",
        xy=(225, 0.20), xytext=(135, 0.99),
        ha="center", va="center", fontsize=7.7, color="#8A5E18", fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.2),
        arrowprops=dict(arrowstyle="->", color=OCHRE, lw=0.95),
        zorder=7,
    )
    ax_pos.annotate(
        "Regime switches",
        xy=(275, 0.28), xytext=(248, 0.99),
        ha="center", va="center", fontsize=7.7, color=TERRA, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.2),
        arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.95),
        zorder=7,
    )
    ax_pos.annotate(
        "",
        xy=(196, 0.28), xytext=(233, 0.89),
        arrowprops=dict(arrowstyle="->", color=TERRA, lw=0.85, alpha=0.90),
        zorder=6,
    )

    # Track 3: Real 5-vertebrate FUS sequence zoom-in cards
    draw_sequence_cards(ax_seq, excerpts)


def main():
    h_seq, l_ind, post_arr, scale_arr, t3_mask, t4_mask, excerpts = load_fus_tracks()

    fig = plt.figure(figsize=(13.8, 12.1), dpi=300, facecolor="white")
    gs = GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.02, 0.82, 1.68],
        left=0.068, right=0.985, top=0.980, bottom=0.020, hspace=0.20,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_a(ax_a)

    ax_b = fig.add_subplot(gs[1, 0])
    draw_panel_b(ax_b)

    draw_panel_c(fig, gs[2, 0], h_seq, l_ind, post_arr, scale_arr, t3_mask, t4_mask, excerpts)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = OUT_DIR / "fig2_squint_mechanism.pdf"
    png_out = OUT_DIR / "fig2_squint_mechanism.png"
    fig.savefig(pdf_out, bbox_inches="tight", dpi=300)
    fig.savefig(png_out, bbox_inches="tight", dpi=260)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, ARTIFACT_DIR / "fig2_squint_mechanism.png")
    plt.close(fig)
    print(f"Wrote {pdf_out} and {(ARTIFACT_DIR / 'fig2_squint_mechanism.png') if ARTIFACT_DIR is not None else png_out}")


if __name__ == "__main__":
    main()
