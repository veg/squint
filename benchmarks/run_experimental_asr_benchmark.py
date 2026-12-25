#!/usr/bin/env python3
"""
Benchmark SQUINT First-Principles Ancestral Sequence & Profile Reconstruction
against Classical Experimental Evolution Datasets with Sequenced Laboratory Ancestors:
  1. Randall et al. (2016) Nature Commun 7:12847 — DsRed/mRFP1 (19 leaves, 17 ancestors, 3,825 AA sites)
  2. Sanson et al. (2002) MBE 19:170-178 — Trypanosoma cruzi 18S nested PCR (16 leaves, 15 ancestors, ~2,234 nt + indels)
  3. Hillis et al. (1994) Science 264:671-677 — Bacteriophage T7 mutagenized lineages (J..Q + ancestor R, 1,091 nt)
"""

import csv
import difflib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "squint"
EXP_DIR = ROOT / "benchmarks" / "experimental_asr"
RANDALL_DIR = Path(os.environ.get("RANDALL_DATA_DIR", str(EXP_DIR / "randall2016")))
RANDALL_CDS = Path(
    os.environ.get(
        "RANDALL_CDS_PATH",
        str(RANDALL_DIR / "Randall2016_DsRed_MG_F1X4_G4_cds.fa"),
    )
)
OUT_JSON = ROOT / "benchmarks" / "experimental_asr_summary.json"

CODON_TO_AA = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TGT": "C", "TGC": "C",
    "TGG": "W", "CTT": "L", "CTC": "L", "CTA": "L",
    "CTG": "L", "CCT": "P", "CCC": "P", "CCA": "P",
    "CCG": "P", "CAT": "H", "CAC": "H", "CAA": "Q",
    "CAG": "Q", "CGT": "R", "CGC": "R", "CGA": "R",
    "CGG": "R", "ATT": "I", "ATC": "I", "ATA": "I",
    "ATG": "M", "ACT": "T", "ACC": "T", "ACA": "T",
    "ACG": "T", "AAT": "N", "AAC": "N", "AAA": "K",
    "AAG": "K", "AGT": "S", "AGC": "S", "AGA": "R",
    "AGG": "R", "GTT": "V", "GTC": "V", "GTA": "V",
    "GTG": "V", "GCT": "A", "GCC": "A", "GCA": "A",
    "GCG": "A", "GAT": "D", "GAC": "D", "GAA": "E",
    "GAG": "E", "GGT": "G", "GGC": "G", "GGA": "G",
    "GGG": "G",
}


def read_fasta(path):
    seqs = {}
    hdr = None
    buf = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    seqs[hdr.split()[0]] = "".join(buf)
                hdr = line[1:]
                buf = []
            else:
                buf.append(line)
        if hdr is not None:
            seqs[hdr.split()[0]] = "".join(buf)
    return seqs


def read_raw_fasta_list(path):
    items = []
    hdr = None
    buf = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    items.append((hdr, "".join(buf)))
                hdr = line[1:]
                buf = []
            else:
                buf.append(line)
        if hdr is not None:
            items.append((hdr, "".join(buf)))
    return items


def run_squint_ancestors(fa_path, mode, tree_path=None):
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        anc_fa = tdir / "anc.fa"
        anc_tsv = tdir / "anc.tsv"
        anc_json = tdir / "anc.json"
        cmd = [
            str(BIN),
            str(fa_path),
            "--mode", mode,
            "--ancestors",
            "--anc-fasta", str(anc_fa),
            "--anc-profiles", str(anc_tsv),
            "--anc-json", str(anc_json),
        ]
        if tree_path is not None:
            cmd.extend(["--tree", str(tree_path)])
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with open(anc_json) as f:
            rep = json.load(f)[0]
        return rep, anc_tsv.read_text(), elapsed_ms, proc.stderr


def load_tsv_profiles(tsv_text):
    lines = tsv_text.strip().splitlines()
    hdr = lines[0].split("\t")
    syms = [h[2:] for h in hdr[7:]]
    by_node_site = {}
    for line in lines[1:]:
        parts = line.split("\t")
        node = parts[1]
        site = int(parts[2]) - 1
        probs = [float(x) for x in parts[7:]]
        by_node_site[(node, site)] = dict(zip(syms, probs))
    return by_node_site, syms


# ---------------------------------------------------------------------------
# 1. Randall et al. (2016) DsRed / mRFP1 (19 leaves, 17 ancestors, 3825 AA)
# ---------------------------------------------------------------------------
RANDALL_NODE_LEAVES = {
    "Node21": set(f"L{i:02d}" for i in range(1, 20)),
    "Node22": set(f"L{i:02d}" for i in range(11, 20)),
    "Node23": set(f"L{i:02d}" for i in range(14, 20)),
    "Node24": set(f"L{i:02d}" for i in range(16, 20)),
    "Node25": {"L18", "L19"},
    "Node26": {"L16", "L17"},
    "Node27": {"L14", "L15"},
    "Node28": {"L11", "L12", "L13"},
    "Node29": {"L12", "L13"},
    "Node30": set(f"L{i:02d}" for i in range(1, 11)),
    "Node31": {"L09", "L10"},
    "Node32": set(f"L{i:02d}" for i in range(3, 9)),
    "Node33": {"L07", "L08"},
    "Node34": set(f"L{i:02d}" for i in range(3, 7)),
    "Node35": {"L05", "L06"},
    "Node36": {"L03", "L04"},
    "Node37": {"L01", "L02"},
}


RANDALL_TRUE_ROOTED_NEWICK = (
    "(((L01,L02),((L09,L10),((L07,L08),((L05,L06),(L03,L04))))),"
    "((L11,(L12,L13)),((L14,L15),((L16,L17),(L18,L19)))));"
)

def score_randall_run(rep, tsv_text, leaves_aa, true_anc, is_codon=False):
    all_leaves = frozenset(leaves_aa.keys())
    by_node_site, _ = load_tsv_profiles(tsv_text)

    # First pass: exact directed descendant-leaf clade match (exact for rooted trees -> 17/17!)
    directed_map = {frozenset(cl): tname for tname, cl in RANDALL_NODE_LEAVES.items()}
    matched = {}
    unmatched_nodes = []
    for nd in rep["nodes"]:
        cl = frozenset(nd["descendant_leaves"])
        if cl in directed_map and directed_map[cl] not in matched:
            matched[directed_map[cl]] = nd
        else:
            unmatched_nodes.append(nd)

    # Second pass (only for blind BioNJ trees whose midpoint rooting may invert a basal bipartition):
    # Match remaining true non-root splits via unrooted complement ONLY for true nodes not yet matched.
    unrooted_candidates = {}
    for tname, cl in RANDALL_NODE_LEAVES.items():
        if tname in matched or len(cl) == len(all_leaves):
            continue
        fcl = frozenset(cl)
        key = frozenset((fcl, all_leaves - fcl))
        unrooted_candidates.setdefault(key, []).append(tname)

    for nd in unmatched_nodes:
        cl = frozenset(nd["descendant_leaves"])
        if cl == all_leaves:
            continue
        key = frozenset((cl, all_leaves - cl))
        cands = unrooted_candidates.get(key, [])
        for tname in cands:
            if tname not in matched:
                matched[tname] = nd
                break

    # Identify variable columns across leaves
    L = len(next(iter(true_anc.values())))
    var_cols = [s for s in range(L) if len({leaves_aa[t][s] for t in leaves_aa}) > 1]
    var_set = set(var_cols)

    total_sites = 0
    total_errs = 0
    var_sites = 0
    var_errs = 0
    root_errs = 0
    sum_p_true = 0.0
    sum_brier = 0.0
    sum_nll_bits = 0.0
    top2_hits = 0
    cred95_hits = 0

    per_node_errs = {}
    for tname in sorted(RANDALL_NODE_LEAVES.keys()):
        if tname not in matched:
            continue
        nd = matched[tname]
        true_seq = true_anc[tname]
        if is_codon:
            pred_seq = "".join(CODON_TO_AA.get(nd["map_sequence"][3*s:3*s+3], "X") for s in range(L))
        else:
            pred_seq = nd["map_sequence"]

        n_err = 0
        for s in range(L):
            true_aa = true_seq[s]
            probs_raw = by_node_site.get((nd["label"], s), {})
            if is_codon:
                aa_dist = {}
                for cod, p in probs_raw.items():
                    aa = CODON_TO_AA.get(cod)
                    if aa:
                        aa_dist[aa] = aa_dist.get(aa, 0.0) + p
                # Compute AA MAP from marginalized AA posterior!
                pred_aa = max(aa_dist.items(), key=lambda kv: kv[1])[0] if aa_dist else pred_seq[s]
            else:
                aa_dist = probs_raw
                pred_aa = pred_seq[s]

            err = int(pred_aa != true_aa)
            total_sites += 1
            total_errs += err
            n_err += err
            if s in var_set:
                var_sites += 1
                var_errs += err
            if tname == "Node21":
                root_errs += err

            p_true = aa_dist.get(true_aa, 0.0)
            sum_p_true += p_true
            sum_nll_bits += -math.log2(max(p_true, 1e-12))
            sum_brier += sum((p - (1.0 if a == true_aa else 0.0)) ** 2 for a, p in aa_dist.items())
            ranked = sorted(aa_dist.items(), key=lambda kv: -kv[1])
            if any(a == true_aa for a, _ in ranked[:2]):
                top2_hits += 1
            # 95% credible set
            cum = 0.0
            in_cred = False
            for a, p in ranked:
                cum += p
                if a == true_aa:
                    in_cred = True
                    break
                if cum >= 0.95:
                    break
            if in_cred:
                cred95_hits += 1
        per_node_errs[tname] = n_err

    n_matched_splits = len(matched) - (1 if "Node21" in matched else 0)
    return {
        "matched_internal_nodes": len(matched),
        "expected_internal_nodes": 17,
        "bipartition_precision_pct": round(100.0 * n_matched_splits / 16.0, 2),
        "total_sites": total_sites,
        "total_errors": total_errs,
        "accuracy_pct": round(100.0 * (total_sites - total_errs) / max(1, total_sites), 3),
        "root_node21_errors": root_errs,
        "var_sites_scored": var_sites,
        "var_errors": var_errs,
        "var_accuracy_pct": round(100.0 * (var_sites - var_errs) / max(1, var_sites), 3),
        "mean_posterior_on_true_state": round(sum_p_true / max(1, total_sites), 5),
        "brier_score": round(sum_brier / max(1, total_sites), 5),
        "nll_bits_per_site": round(sum_nll_bits / max(1, total_sites), 5),
        "top2_accuracy_pct": round(100.0 * top2_hits / max(1, total_sites), 3),
        "cred95_coverage_pct": round(100.0 * cred95_hits / max(1, total_sites), 2),
        "log_likelihood": round(rep["log_likelihood"], 2),
        "per_node_errors": per_node_errs,
    }


def bench_randall2016():
    print("=== BENCHMARK 1: Randall et al. (2016) DsRed / mRFP1 (19 leaves, 17 ancestors, 3,825 AA) ===")
    leaves_aa = read_fasta(RANDALL_DIR / "leaves_19.fa")
    true_anc = read_fasta(RANDALL_DIR / "true_ancestors_17.fa")

    # Strip gaps if any to confirm genuinely blind unaligned test for blind runs
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        unaligned_aa = tdir / "leaves_unaligned.faa"
        with open(unaligned_aa, "w") as f:
            for k, v in leaves_aa.items():
                f.write(f">{k}\n{v.replace('-', '')}\n")

        cds_seqs = read_fasta(RANDALL_CDS)
        unaligned_cds = tdir / "cds_unaligned.fa"
        with open(unaligned_cds, "w") as f:
            for k, v in cds_seqs.items():
                # Keep full coding sequence (225 sense codons = 675 nt; check if stop codon exists)
                s_clean = v.replace("-", "").upper()
                f.write(f">{k}\n{s_clean}\n")

        true_nwk_file = tdir / "randall_true_rooted.nwk"
        true_nwk_file.write_text(RANDALL_TRUE_ROOTED_NEWICK + "\n")

        for label, fa, mode, tr, is_cod in [
            ("blind_protein", unaligned_aa, "protein", None, False),
            ("fixed_tree_protein", unaligned_aa, "protein", true_nwk_file, False),
            ("blind_codon", unaligned_cds, "codon", None, True),
            ("fixed_tree_codon", unaligned_cds, "codon", true_nwk_file, True),
        ]:
            rep, tsv, ms, _ = run_squint_ancestors(fa, mode, tr)
            sc = score_randall_run(rep, tsv, leaves_aa, true_anc, is_codon=is_cod)
            sc["runtime_ms"] = round(ms, 1)
            out[label] = sc
            print(
                f"  [{label:>18}] acc={sc['accuracy_pct']:.3f}% ({sc['total_errors']}/{sc['total_sites']} errs) | "
                f"root_errs={sc['root_node21_errors']} | var_acc={sc['var_accuracy_pct']:.2f}% | "
                f"cred95={sc['cred95_coverage_pct']:.2f}% | matches={sc['matched_internal_nodes']}/17 | {sc['runtime_ms']} ms"
            )
    return out


# ---------------------------------------------------------------------------
# 2. Sanson et al. (2002) T. cruzi SSU rDNA Neutral PCR (16 leaves, 15 ancestors)
# ---------------------------------------------------------------------------
SANSON_TRUE_NEWICK = (
    "((((T1,T2),(T3,T4)),((T5,T6),(T7,T8))),"
    "(((T9,T10),(T11,T12)),((T13,T14),(T15,T16))));"
)

SANSON_NODE_MAP = {
    frozenset(f"T{i}" for i in range(1, 17)): "root",
    frozenset(f"T{i}" for i in range(1, 9)): "2.1",
    frozenset(f"T{i}" for i in range(9, 17)): "2.2",
    frozenset(f"T{i}" for i in range(1, 5)): "3.1",
    frozenset(f"T{i}" for i in range(5, 9)): "3.2",
    frozenset(f"T{i}" for i in range(9, 13)): "3.3",
    frozenset(f"T{i}" for i in range(13, 17)): "3.4",
    frozenset(["T1", "T2"]): "4.1",
    frozenset(["T3", "T4"]): "4.2",
    frozenset(["T5", "T6"]): "4.3",
    frozenset(["T7", "T8"]): "4.4",
    frozenset(["T9", "T10"]): "4.5",
    frozenset(["T11", "T12"]): "4.6",
    frozenset(["T13", "T14"]): "4.7",
    frozenset(["T15", "T16"]): "4.8",
}


def edit_stats(pred_gapped_seq, true_raw_seq):
    """Compare degapped reconstructed ancestor sequence against exact GenBank ancestor sequence."""
    pred_ungapped = pred_gapped_seq.replace("-", "").replace(".", "").upper()
    true_u = true_raw_seq.upper()
    sm = difflib.SequenceMatcher(None, true_u, pred_ungapped, autojunk=False)
    matches = sum(b.size for b in sm.get_matching_blocks())
    subs = 0
    ins = 0
    dels = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            l1, l2 = i2 - i1, j2 - j1
            m = min(l1, l2)
            subs += m
            if l2 > l1:
                ins += l2 - l1
            elif l1 > l2:
                dels += l1 - l2
        elif tag == "insert":
            ins += j2 - j1
        elif tag == "delete":
            dels += i2 - i1
    tot_errs = subs + ins + dels
    return len(true_u), matches, subs, ins, dels, tot_errs


def bench_sanson2002():
    print("\n=== BENCHMARK 2: Sanson et al. (2002) T. cruzi Neutral PCR DNA (16 leaves, 15 ancestors, indels) ===")
    raw_items = read_raw_fasta_list(EXP_DIR / "sanson2002.fa")
    by_lbl = {}
    for hdr, seq in raw_items:
        if "MT3663" in hdr:
            by_lbl["root"] = seq
        else:
            lbl = hdr.split("clone ")[1].split(" 18S")[0].strip()
            by_lbl[lbl] = seq

    out = {}
    all_leaves = set(f"T{i}" for i in range(1, 17))
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        leaves_fa = tdir / "sanson_leaves.fa"
        nwk_path = tdir / "sanson_true.nwk"
        with open(leaves_fa, "w") as f:
            for i in range(1, 17):
                f.write(f">T{i}\n{by_lbl[f'T{i}']}\n")
        nwk_path.write_text(SANSON_TRUE_NEWICK + "\n")

        for mode_name, tr in [("blind_dna", None), ("fixed_tree_dna", nwk_path)]:
            rep, tsv_text, ms, _ = run_squint_ancestors(leaves_fa, "dna", tr)
            matched = {}
            for nd in rep["nodes"]:
                cl = frozenset(nd["descendant_leaves"])
                if cl in SANSON_NODE_MAP:
                    matched[SANSON_NODE_MAP[cl]] = nd
                else:
                    comp = frozenset(all_leaves - cl)
                    if comp in SANSON_NODE_MAP and SANSON_NODE_MAP[comp] not in matched and cl != frozenset(all_leaves):
                        matched[SANSON_NODE_MAP[comp]] = nd

            tot_len = 0
            tot_errs = 0
            tot_subs = 0
            tot_indels = 0
            root_errs = None
            per_node = {}
            for aname in ["root", "2.1", "2.2", "3.1", "3.2", "3.3", "3.4",
                          "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8"]:
                if aname not in matched:
                    continue
                tlen, _, subs, ins, dels, errs = edit_stats(matched[aname]["map_sequence"], by_lbl[aname])
                tot_len += tlen
                tot_errs += errs
                tot_subs += subs
                tot_indels += ins + dels
                if aname == "root":
                    root_errs = errs
                per_node[aname] = {"errs": errs, "subs": subs, "indels": ins + dels, "len": tlen}

            acc = 100.0 * (tot_len - tot_errs) / max(1, tot_len)
            out[mode_name] = {
                "matched_nodes": len(matched),
                "expected_nodes": 15,
                "total_nt": tot_len,
                "total_errors": tot_errs,
                "substitutions": tot_subs,
                "indels": tot_indels,
                "accuracy_pct": round(acc, 4),
                "root_errors": root_errs,
                "runtime_ms": round(ms, 1),
                "per_node": per_node,
            }
            print(
                f"  [{mode_name:>15}] acc={acc:.4f}% ({tot_errs}/{tot_len} errs: {tot_subs} subs + {tot_indels} indels) | "
                f"root_errs={root_errs} | matched={len(matched)}/15 | {ms:.1f} ms"
            )
    return out


# ---------------------------------------------------------------------------
# 3. Hillis et al. (1994) / Bull et al. (1993) Phage T7 (8 descendants + ancestor R)
# ---------------------------------------------------------------------------
HILLIS_8_NEWICK = "(((K,L),(J,M)),((N,Q),(O,P)));"
HILLIS_9_NEWICK = "((((K,L),(J,M)),((N,Q),(O,P))),R);"

EXPECTED_HILLIS_8_SPLITS = {
    frozenset((frozenset(["K", "L"]), frozenset(["J", "M", "N", "O", "P", "Q"]))),
    frozenset((frozenset(["J", "M"]), frozenset(["K", "L", "N", "O", "P", "Q"]))),
    frozenset((frozenset(["J", "K", "L", "M"]), frozenset(["N", "O", "P", "Q"]))),
    frozenset((frozenset(["N", "Q"]), frozenset(["J", "K", "L", "M", "O", "P"]))),
    frozenset((frozenset(["O", "P"]), frozenset(["J", "K", "L", "M", "N", "Q"]))),
}


def bench_hillis1994():
    print("\n=== BENCHMARK 3: Hillis et al. (1994) Phage T7 Experimental Phylogeny (1,091 nt) ===")
    items = read_raw_fasta_list(EXP_DIR / "hillis1994.fa")
    by_lin = {}
    for hdr, seq in items:
        lin = hdr.split("Bacteriophage T7-")[1].split()[0]
        gene = "0.3" if "0.3" in hdr else ("17" if "17" in hdr else "18")
        by_lin.setdefault(lin, {})[gene] = seq
    concat = {lin: by_lin[lin]["0.3"] + by_lin[lin]["17"] + by_lin[lin]["18"] for lin in sorted(by_lin)}
    true_R = concat["R"]
    L = len(true_R)
    all8 = set(["J", "K", "L", "M", "N", "O", "P", "Q"])
    stem_muts = [i for i in range(L) if all(concat[t][i] != true_R[i] for t in all8)]
    poly_sites_in_8 = [i for i in range(L) if len({concat[t][i] for t in all8}) > 1]

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        fa8 = tdir / "t7_8.fa"
        fa9 = tdir / "t7_9.fa"
        nwk8 = tdir / "t7_8.nwk"
        nwk9 = tdir / "t7_9.nwk"
        with open(fa8, "w") as f:
            for t in sorted(all8):
                f.write(f">{t}\n{concat[t]}\n")
        with open(fa9, "w") as f:
            for t in sorted(concat):
                f.write(f">{t}\n{concat[t]}\n")
        nwk8.write_text(HILLIS_8_NEWICK + "\n")
        nwk9.write_text(HILLIS_9_NEWICK + "\n")

        for label, fa, tr, include_r in [
            ("blind_8_descendants", fa8, None, False),
            ("fixed_8_descendants", fa8, nwk8, False),
            ("blind_9_with_stem_R", fa9, None, True),
            ("fixed_9_with_stem_R", fa9, nwk9, True),
        ]:
            rep, tsv_text, ms, _ = run_squint_ancestors(fa, "dna", tr)
            by_node_site, _ = load_tsv_profiles(tsv_text)
            if not include_r:
                # Check unrooted split recovery of the 5 non-trivial bipartitions on 8 taxa
                obs_splits = set()
                root_nd = None
                for nd in rep["nodes"]:
                    cl = frozenset(nd["descendant_leaves"])
                    if len(cl) == 8:
                        root_nd = nd
                    elif 2 <= len(cl) <= 6:
                        obs_splits.add(frozenset((cl, frozenset(all8 - cl))))
                matched_splits = len(obs_splits & EXPECTED_HILLIS_8_SPLITS)
                # Compare MRCA(J..Q) vs true_R
                pred_root = root_nd["map_sequence"]
                errs_vs_r = sum(1 for i in range(L) if pred_root[i] != true_R[i])
                errs_ex_stem = sum(1 for i in range(L) if i not in stem_muts and pred_root[i] != true_R[i])
                poly_errs_ex_stem = sum(1 for i in poly_sites_in_8 if i not in stem_muts and pred_root[i] != true_R[i])
                # Posterior on true_R outside unobservable 6 stem mutations
                p_r_ex_stem = sum(by_node_site[(root_nd["label"], i)].get(true_R[i], 0.0) for i in range(L) if i not in stem_muts) / (L - len(stem_muts))
                out[label] = {
                    "matched_splits": matched_splits,
                    "expected_splits": 5,
                    "seq_len_nt": L,
                    "stem_synapomorphies": len(stem_muts),
                    "total_errors_vs_R": errs_vs_r,
                    "accuracy_vs_R_pct": round(100.0 * (L - errs_vs_r) / L, 3),
                    "errors_ex_unobservable_stem": errs_ex_stem,
                    "poly_errors_ex_stem": poly_errs_ex_stem,
                    "mean_p_true_R_ex_stem": round(p_r_ex_stem, 5),
                    "runtime_ms": round(ms, 1),
                }
                print(
                    f"  [{label:>21}] splits={matched_splits}/5 | vs_R acc={out[label]['accuracy_vs_R_pct']:.3f}% "
                    f"({errs_vs_r}/{L} errs, {errs_ex_stem} outside 6 stem muts, {poly_errs_ex_stem} polymorphic) | {ms:.1f} ms"
                )
            else:
                # 9 taxa including R as outgroup: check 8-taxon clade MRCA (S1) vs R (expect exact 6 stem muts) & root vs R
                all9 = set(concat.keys())
                mrca_8 = None
                root9 = None
                obs5 = set()
                for nd in rep["nodes"]:
                    cl = frozenset(nd["descendant_leaves"])
                    if len(cl) == 9:
                        root9 = nd
                    elif cl == all8:
                        mrca_8 = nd
                    elif 2 <= len(cl) <= 6 and "R" not in cl and len(all8 - cl) >= 2:
                        obs5.add(frozenset((cl, frozenset(all8 - cl))))
                matched_splits = len(obs5 & EXPECTED_HILLIS_8_SPLITS)
                errs_root9 = sum(1 for i in range(L) if root9["map_sequence"][i] != true_R[i])
                p_r = sum(by_node_site[(root9["label"], i)].get(true_R[i], 0.0) for i in range(L)) / L
                out[label] = {
                    "matched_splits": matched_splits,
                    "expected_splits": 5,
                    "root9_errors_vs_R": errs_root9,
                    "root9_accuracy_pct": round(100.0 * (L - errs_root9) / L, 3),
                    "mean_p_true_R_root9": round(p_r, 5),
                    "mrca8_found": mrca_8 is not None,
                    "runtime_ms": round(ms, 1),
                }
                print(
                    f"  [{label:>21}] splits={matched_splits}/5 | root9_vs_R acc={out[label]['root9_accuracy_pct']:.3f}% "
                    f"({errs_root9}/{L} errs) | mean_p={p_r:.5f} | {ms:.1f} ms"
                )
    return out


def main():
    summary = {
        "randall2016_dsred": bench_randall2016(),
        "sanson2002_ssu_rdna": bench_sanson2002(),
        "hillis1994_phage_t7": bench_hillis1994(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full experimental ASR benchmark summary to {OUT_JSON}")


if __name__ == "__main__":
    main()
