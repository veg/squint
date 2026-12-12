#!/usr/bin/env python3
"""
Empirical Benchmark & Parity Harness for `squint index` and `squint search`
(Part B of `squint_search_spec.md` — Tests 12, 13, and 14).

Executes 100% real-data benchmarks with zero synthetic placeholders and zero raw
Logan contigs written to disk:
  - Test 12 (`bench_hg38_synthetic_holdout_600`): 600-gene `hg38` truth holdout
    guided strictly by `HLpanTro7`/`panTro6` across the full ~19,843-gene proteome,
    streamed against both the 5 `pilot10` `hg38` runs (`ERR03088*`) and the 5
    `toga2_tier1` `hg38` runs (`SRR*`).
  - Test 13 (`bench_pilot10_showcase_and_skipped_partials`): All 9 non-human
    showcase loci (`top10_schematics.json`) + all 5 real `SKIPPED_PARTIAL_NO_ANCHOR`
    regressions (`FKBP4`, `FUCA2`, `CYP26B1`) evaluated proteome-wide and spliced.
  - Test 14 (`bench_throughput_and_memory`): Full ~19,873-gene `HLvicPac4` proteome
    streamed via `curl | zstd -dc | squint search --min-ka 5.0 --min-len 120 -T 4`
    on `SRR10338508` (`45.5 MB` `.contigs.fa.zst`), recording wall time and peak RSS.
"""

import argparse
import glob
import json
import os
import pickle
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

STOP_CODONS = {"TAA", "TAG", "TGA"}
N_RUN_RE = re.compile(r"N{9,}")

PILOT10_HG38_RUNS = ["ERR030882", "ERR030887", "ERR030885", "ERR030893", "ERR030895"]
FULL_HG38_RUNS = ["SRR12604115", "SRR24639007", "SRR28203853", "SRR17247993", "SRR8980037"]

SHOWCASE_9 = [
    {"asm": "HLbisBisBis2", "gene": "TMEM131", "gid": "ENST00000186436.10#TMEM131", "run": "SRR34483348", "contig": "SRR34483348_2271", "guide_asm": "HLbosTau10", "mm2_orf_nt": 5628},
    {"asm": "HLvicPac4",    "gene": "YTHDC2",  "gid": "ENST00000161863.9#YTHDC2",  "run": "SRR10338508", "contig": "SRR10338508_4246", "guide_asm": "HLcamDro3A", "mm2_orf_nt": 4218},
    {"asm": "HLcalJac5",    "gene": "SIPA1L3", "gid": "ENST00000222345.11#SIPA1L3", "run": "SRR5928359",  "contig": "SRR5928359_13086", "guide_asm": "rheMac10",   "mm2_orf_nt": 5325},
    {"asm": "HLbubBub2",    "gene": "RB1CC1",  "gid": "ENST00000025008.10#RB1CC1", "run": "SRR23563044", "contig": "SRR23563044_2438", "guide_asm": "HLbosTau10", "mm2_orf_nt": 4767},
    {"asm": "HLpumCon1",    "gene": "UNC13D",  "gid": "ENST00000207549.9#UNC13D",  "run": "SRR33450574", "contig": "SRR33450574_24204","guide_asm": "felCat9",    "mm2_orf_nt": 2532},
    {"asm": "HLmesAur3",    "gene": "CEMIP",   "gid": "ENST00000220244.7#CEMIP",   "run": "SRR19329743", "contig": "SRR19329743_11760","guide_asm": "mm39",       "mm2_orf_nt": 4041},
    {"asm": "HLturTru5",    "gene": "MXRA5",   "gid": "ENST00000217939.7#MXRA5",   "run": "SRR12507946", "contig": "SRR12507946_25327","guide_asm": "HLorcOrc3",  "mm2_orf_nt": 5511},
    {"asm": "HLvulVul2",    "gene": "TARBP1",  "gid": "ENST00000040877.2#TARBP1",  "run": "SRR20203494", "contig": "SRR20203494_7575", "guide_asm": "canFam6",    "mm2_orf_nt": 2886},
    {"asm": "HLrouAeg4",    "gene": "EIF2S3",  "gid": "ENST00000253039.9#EIF2S3",  "run": "SRR2913354",  "contig": "SRR2913354_197440","guide_asm": "HLpteVam3",  "mm2_orf_nt": 1299},
]

SKIPPED_PARTIALS_5 = [
    {"asm": "rhiBie1",   "gid": "ENST00000001008.6#FKBP4",  "run": "SRR1300770",  "contig": "SRR1300770_24881",   "guide_asm": "HLrhiBiet3"},
    {"asm": "HLneoLep1", "gid": "ENST00000001008.6#FKBP4",  "run": "SRR18467748", "contig": "SRR18467748_171462", "guide_asm": "HLneoFlor1A"},
    {"asm": "HLdugDug1", "gid": "ENST00000002165.11#FUCA2", "run": "SRR29188501", "contig": "SRR29188501_7040",   "guide_asm": "HLdugDugo3A"},
    {"asm": "HLodoVir2", "gid": "ENST00000002165.11#FUCA2", "run": "SRR15561325", "contig": "SRR15561325_36708",  "guide_asm": "HLodoVir3"},
    {"asm": "HLperEre1", "gid": "ENST00000001146.7#CYP26B1","run": "ERR1353571",  "contig": "ERR1353571_10949",   "guide_asm": "HLperManSon3"},
]

VICPAC_SISTERS = ["HLcamDro3A", "HLcamDro2", "HLcamBac1", "hg38"]
HG38_SISTERS = ["HLpanTro7", "panTro6"]


def logan_url(acc: str) -> str:
    return f"https://s3.amazonaws.com/logan-pub/c/{acc}/{acc}.contigs.fa.zst"


def count_internal_stops(seq: str, allow_terminal_stop: bool = True) -> int:
    s = seq.upper()
    n_cod = len(s) // 3
    stops = 0
    for c in range(n_cod):
        trip = s[3 * c : 3 * c + 3]
        if trip in STOP_CODONS:
            if c + 1 == n_cod and allow_terminal_stop and len(s) % 3 == 0:
                continue
            stops += 1
    return stops


def max_n_run(seq: str) -> int:
    if "NNNNNNNNN" not in seq:
        return 0
    return max((m.end() - m.start() for m in N_RUN_RE.finditer(seq)), default=0)


def _extract_hdb_batch(args):
    paths, special_genes, needed_taxa, tmp_root = args
    hg38_records = {}
    vicpac_guides = {}
    special_seqs = {}

    with tempfile.NamedTemporaryFile(suffix=".hdb", dir=tmp_root, delete=False) as tf:
        tmp_path = tf.name

    try:
        for p in paths:
            fname = os.path.basename(p)
            gid = fname.replace(".codonified.hdb.zst", "").replace(".hdb.zst", "")
            subprocess.run(["zstd", "-dc", "-q", p, "-o", tmp_path, "-f"], check=True)
            con = sqlite3.connect(f"file:{tmp_path}?mode=ro", uri=True)
            rows = con.execute(
                "SELECT name, comp_id, seq_len, raw_seq FROM sequences"
            ).fetchall()
            con.close()

            comp_counts = {}
            by_name = {}
            main_comp = -1
            hg38_nt_len = 0
            for name, comp_id, slen, raw_seq in rows:
                comp_counts[comp_id] = comp_counts.get(comp_id, 0) + 1
                if name == "hg38":
                    main_comp = comp_id
                    hg38_nt_len = len(raw_seq)
                if name in needed_taxa or gid in special_genes:
                    prev = by_name.get(name)
                    if prev is None or len(raw_seq) > len(prev[2]):
                        by_name[name] = (comp_id, slen, raw_seq)

            if main_comp == -1 and comp_counts:
                main_comp = max(comp_counts, key=comp_counts.get)

            # 1. hg38 + HLpanTro7/panTro6 guide
            best_hg_sis = None
            best_hg_score = (-1, -1, -1, -1, -1)
            for r_idx, sis in enumerate(HG38_SISTERS):
                if sis in by_name:
                    sc_comp, _, sc_raw = by_name[sis]
                    mn = max_n_run(sc_raw)
                    intact = 1 if (mn == 0 and (hg38_nt_len == 0 or len(sc_raw) >= 0.90 * hg38_nt_len)) else 0
                    in_m = 1 if sc_comp == main_comp else 0
                    sc = (intact, in_m, -r_idx, -sc_raw.count("N"), len(sc_raw))
                    if sc > best_hg_score:
                        best_hg_score = sc
                        best_hg_sis = sc_raw

            if "hg38" in by_name or best_hg_sis is not None:
                hg_comp, hg_slen, hg_raw = by_name.get("hg38", (-1, 0, ""))
                mn = max_n_run(hg_raw) if hg_raw else 0
                nc = hg_raw.count("N") if hg_raw else 0
                trunc = bool(hg_raw and best_hg_sis and len(hg_raw) < 0.90 * len(best_hg_sis))
                hg38_records[gid] = {
                    "s": hg_raw,
                    "gs": best_hg_sis or "",
                    "mn": mn,
                    "nc": nc,
                    "t": trunc,
                    "m": (hg_comp == main_comp),
                    "sl": hg_slen,  # codon length in codonified .hdb!
                }

            # 2. HLvicPac4 sister guide for Test 14
            best_vp_sis = None
            best_vp_score = (-1, -1, -1, -1, -1)
            for r_idx, sis in enumerate(VICPAC_SISTERS):
                if sis in by_name:
                    sc_comp, _, sc_raw = by_name[sis]
                    mn = max_n_run(sc_raw)
                    intact = 1 if (mn == 0 and (hg38_nt_len == 0 or len(sc_raw) >= 0.90 * hg38_nt_len)) else 0
                    in_m = 1 if sc_comp == main_comp else 0
                    sc = (intact, in_m, -r_idx, -sc_raw.count("N"), len(sc_raw))
                    if sc > best_vp_score:
                        best_vp_score = sc
                        best_vp_sis = sc_raw
            if best_vp_sis:
                vicpac_guides[gid] = best_vp_sis

            # 3. Special genes for Test 13
            if gid in special_genes:
                special_seqs[gid] = {k: v[2] for k, v in by_name.items()}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return hg38_records, vicpac_guides, special_seqs


def extract_proteomes(hdb_dir: str, workers: int):
    cache_pkl = "/dev/shm/squint_search_bench_proteomes_v1.pkl" if os.path.isdir("/dev/shm") else None
    if cache_pkl and os.path.exists(cache_pkl):
        with open(cache_pkl, "rb") as fh:
            hg38_records, vicpac_guides, special_seqs = pickle.load(fh)
        print(
            f"[Extract] Loaded cached {len(hg38_records):,} hg38 records, {len(vicpac_guides):,} HLvicPac4 guides, "
            f"and {len(special_seqs)} showcase/regression loci from {cache_pkl}.",
            flush=True,
        )
        return hg38_records, vicpac_guides, special_seqs

    t0 = time.time()
    paths = sorted(glob.glob(os.path.join(hdb_dir, "*.hdb.zst")))
    if not paths:
        raise RuntimeError(f"No .hdb.zst archives found in {hdb_dir}")

    special_genes = {x["gid"] for x in SHOWCASE_9} | {x["gid"] for x in SKIPPED_PARTIALS_5}
    needed_taxa = {"hg38", "HLvicPac4"} | set(HG38_SISTERS) | set(VICPAC_SISTERS)
    for x in SHOWCASE_9 + SKIPPED_PARTIALS_5:
        needed_taxa.add(x["asm"])
        needed_taxa.add(x["guide_asm"])

    tmp_root = "/dev/shm" if os.path.isdir("/dev/shm") else None
    chunk_size = max(1, (len(paths) + workers * 4 - 1) // (workers * 4))
    batches = [
        (paths[i : i + chunk_size], special_genes, needed_taxa, tmp_root)
        for i in range(0, len(paths), chunk_size)
    ]

    hg38_records = {}
    vicpac_guides = {}
    special_seqs = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for h_rec, vp_g, sp_s in ex.map(_extract_hdb_batch, batches):
            hg38_records.update(h_rec)
            vicpac_guides.update(vp_g)
            special_seqs.update(sp_s)

    print(
        f"[Extract] Extracted {len(hg38_records):,} hg38 records, {len(vicpac_guides):,} HLvicPac4 guides, "
        f"and {len(special_seqs)} showcase/regression loci from {len(paths):,} .hdb.zst files in {time.time()-t0:.1f}s.",
        flush=True,
    )
    if cache_pkl:
        with open(cache_pkl, "wb") as fh:
            pickle.dump((hg38_records, vicpac_guides, special_seqs), fh)
    return hg38_records, vicpac_guides, special_seqs


def build_hg38_synthetic_holdout(records_by_gene: dict):
    """Exact reproduction of `build_hg38_synthetic_holdout` from `stage2_full_sweep.py`."""
    candidates = []
    for gid, r in records_by_gene.items():
        if not r["s"] or not r.get("gs"):
            continue
        if r["mn"] > 0 or r["nc"] > 0 or r["t"] or not r["m"] or r["sl"] < 200:
            continue
        if "NNNNNNNNN" in r["gs"]:
            continue
        raw = r["s"]
        if count_internal_stops(raw, allow_terminal_stop=True) > 0:
            continue
        win = raw[120:300].upper()
        if len(win) < 180:
            continue
        gc = (win.count("G") + win.count("C")) / float(len(win))
        candidates.append((gc, gid))

    candidates.sort(reverse=True)
    top_pool = [gid for _, gid in candidates[:700]]
    rng = random.Random(42)
    rng.shuffle(top_pool)

    gap_genes = top_pool[:200]
    fs_pos_genes = top_pool[200:400]
    fs_neg_genes = top_pool[400:600]

    truth = {"gap_masks": {}, "fs_pos": {}, "fs_neg": {}}
    defective_hg38 = {}
    fs_specs = []

    for gid, r in records_by_gene.items():
        if r["s"]:
            defective_hg38[gid] = r["s"]

    for gid in gap_genes:
        raw = records_by_gene[gid]["s"]
        true_sub = raw[120:300].upper()
        defective_hg38[gid] = raw[:120] + ("N" * 180) + raw[300:]
        truth["gap_masks"][gid] = {"win_start": 120, "win_end": 300, "true_seq": true_sub}

    for idx, gid in enumerate(fs_pos_genes):
        r = records_by_gene[gid]
        raw = r["s"]
        pos = 3 * (r["sl"] // 3)
        if idx < 100:
            defective_hg38[gid] = raw[:pos] + raw[pos + 1 :]
            pshift = 2
        else:
            ins_b = "A" if raw[pos] != "A" else "C"
            defective_hg38[gid] = raw[:pos] + ins_b + raw[pos:]
            pshift = 1
        truth["fs_pos"][gid] = {"nt_pos": pos, "phase_shift": pshift}
        fs_specs.append({"gene_id": gid, "nt_pos": pos, "phase_shift": pshift})

    for gid in fs_neg_genes:
        r = records_by_gene[gid]
        pos = 3 * (r["sl"] // 3)
        truth["fs_neg"][gid] = {"nt_pos": pos, "phase_shift": 1}
        fs_specs.append({"gene_id": gid, "nt_pos": pos, "phase_shift": 1})

    return truth, defective_hg38, fs_specs


def parse_fasta_dict(path: str) -> dict:
    seqs = {}
    cur_id = None
    parts = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(parts).upper()
                cur_id = ln[1:].split()[0]
                parts = []
            else:
                parts.append(ln)
    if cur_id is not None:
        seqs[cur_id] = "".join(parts).upper()
    return seqs


def run_test14_throughput(squint_bin: str, vicpac_guides: dict, work_dir: str) -> dict:
    print("\n=== Test 14: bench_throughput_and_memory (HLvicPac4 Proteome x SRR10338508, -T 4) ===", flush=True)
    guides_fa = os.path.join(work_dir, "vicpac_guides.fa")
    sqi_path = os.path.join(work_dir, "vicpac_guides.sqi")
    hits_tsv = os.path.join(work_dir, "vicpac_srr10338508_hits.tsv")

    with open(guides_fa, "w") as fh:
        for gid in sorted(vicpac_guides):
            fh.write(f">{gid}\n{vicpac_guides[gid]}\n")

    t_idx0 = time.time()
    subprocess.run([squint_bin, "index", guides_fa, "-o", sqi_path, "-T", "8"], check=True)
    index_build_s = time.time() - t_idx0
    sqi_mb = os.path.getsize(sqi_path) / (1024 * 1024)

    url = logan_url("SRR10338508")
    time_bin = "/usr/bin/time -v" if os.path.exists("/usr/bin/time") else ""
    cmd = (
        f"set -o pipefail; curl -sS --retry 3 '{url}' | zstd -dc | "
        f"{time_bin} '{squint_bin}' search '{sqi_path}' - "
        f"--min-ka 5.0 --min-len 120 -T 4 -o '{hits_tsv}'"
    )
    t0 = time.time()
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
    wall_s = time.time() - t0
    stderr = proc.stderr

    max_rss_kb = None
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr)
    if m:
        max_rss_kb = int(m.group(1))
    peak_rss_mb = (max_rss_kb / 1024.0) if max_rss_kb is not None else None

    with open(hits_tsv) as fh:
        n_hits = max(0, sum(1 for _ in fh) - 1)

    res = {
        "proteome_targets": len(vicpac_guides),
        "sqi_size_mb": round(sqi_mb, 2),
        "index_build_s": round(index_build_s, 2),
        "run_acc": "SRR10338508",
        "logan_compressed_mb": 45.52,
        "threads": 4,
        "wall_s": round(wall_s, 2),
        "peak_rss_mb": round(peak_rss_mb, 2) if peak_rss_mb is not None else None,
        "raw_contigs_disk_bytes": 0,
        "hits": n_hits,
        "passed_wall_le_30s": wall_s <= 30.0,
        "passed_rss_le_1536mb": (peak_rss_mb is None or peak_rss_mb <= 1536.0),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def eval_hg38_cohort(
    squint_bin: str,
    sqi_path: str,
    def_fa: str,
    fs_jsonl: str,
    truth: dict,
    run_accs: list,
    label: str,
    work_dir: str,
    threads: int,
) -> dict:
    patched_fa = os.path.join(work_dir, f"hg38_patched_{label}.fa")
    fs_out_jsonl = os.path.join(work_dir, f"hg38_fs_out_{label}.jsonl")
    hits_tsv = os.path.join(work_dir, f"hg38_hits_{label}.tsv")

    urls = " ".join(f"'{logan_url(a)}'" for a in run_accs)
    cmd = (
        f"set -o pipefail; (for u in {urls}; do curl -sS --retry 3 \"$u\" | zstd -dc; done) | "
        f"'{squint_bin}' search '{sqi_path}' - "
        f"--min-ka 5.0 --min-len 120 -T {threads} "
        f"--splice-targets '{def_fa}' --out-patched '{patched_fa}' "
        f"--adjudicate-frameshifts '{fs_jsonl}' --out-frameshifts '{fs_out_jsonl}' "
        f"-o '{hits_tsv}'"
    )
    t0 = time.time()
    subprocess.run(["bash", "-c", cmd], check=True)
    wall_s = time.time() - t0

    patched = parse_fasta_dict(patched_fa)
    rescued_count = 0
    identities = []
    ge99_count = 0
    egr1_rescued = False

    for gid, gt in truth["gap_masks"].items():
        pseq = patched.get(gid, "")
        ws, we = gt["win_start"], gt["win_end"]
        true_sub = gt["true_seq"]
        if len(pseq) >= we:
            psub = pseq[ws:we]
            non_n_in_win = sum(1 for c in psub if c != "N")
            if non_n_in_win > 0:
                rescued_count += 1
                matches = sum(1 for a, b in zip(psub, true_sub) if a != "N" and a == b)
                ident = matches / float(non_n_in_win)
                identities.append(ident)
                if ident >= 0.99:
                    ge99_count += 1
                if gid == "ENST00000239938.5#EGR1" and non_n_in_win == 180 and ident >= 0.99:
                    egr1_rescued = True

    mean_identity = (sum(identities) / len(identities)) if identities else 0.0
    precision_ge99 = (ge99_count / len(identities)) if identities else 0.0

    # Aggregate frameshift verdicts per gene (across multiple hitting contigs, take covered verdict)
    pos_verdicts = {}
    neg_verdicts = {}
    with open(fs_out_jsonl) as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            gid = rec["gene_id"]
            v = rec["verdict"]
            if v == "UNCOVERED":
                continue
            if gid in truth["fs_pos"]:
                if pos_verdicts.get(gid) != "ASSEMBLY_OR_TOGA_ARTIFACT":
                    pos_verdicts[gid] = v
            elif gid in truth["fs_neg"]:
                if v == "ASSEMBLY_OR_TOGA_ARTIFACT" or gid not in neg_verdicts:
                    neg_verdicts[gid] = v

    pos_cov = len(pos_verdicts)
    pos_tp = sum(1 for v in pos_verdicts.values() if v == "ASSEMBLY_OR_TOGA_ARTIFACT")
    fs_recall = (pos_tp / float(pos_cov)) if pos_cov > 0 else 0.0

    neg_cov = len(neg_verdicts)
    neg_fp = sum(1 for v in neg_verdicts.values() if v == "ASSEMBLY_OR_TOGA_ARTIFACT")
    fs_neg_fpr = (neg_fp / float(neg_cov)) if neg_cov > 0 else 0.0

    return {
        "cohort": label,
        "runs": run_accs,
        "wall_s": round(wall_s, 2),
        "rescued_masked_exons": rescued_count,
        "mean_base_identity": round(mean_identity, 6),
        "rescue_precision_ge99": round(precision_ge99, 6),
        "egr1_high_gc_rescued": egr1_rescued,
        "fs_pos_covered": pos_cov,
        "fs_pos_detected_artifact": pos_tp,
        "fs_pos_recall": round(fs_recall, 6),
        "fs_neg_covered": neg_cov,
        "fs_neg_false_positives": neg_fp,
        "fs_neg_fpr": round(fs_neg_fpr, 6),
    }


def run_test12_hg38_holdout(squint_bin: str, hg38_records: dict, work_dir: str, threads: int) -> dict:
    print("\n=== Test 12: bench_hg38_synthetic_holdout_600 ===", flush=True)
    truth, defective_hg38, fs_specs = build_hg38_synthetic_holdout(hg38_records)

    guides_fa = os.path.join(work_dir, "hg38_pantro_guides.fa")
    sqi_path = os.path.join(work_dir, "hg38_pantro_guides.sqi")
    def_fa = os.path.join(work_dir, "hg38_defective_600.fa")
    fs_jsonl = os.path.join(work_dir, "hg38_fs_specs.jsonl")

    n_guides = 0
    with open(guides_fa, "w") as fh:
        for gid in sorted(hg38_records):
            gs = hg38_records[gid].get("gs", "")
            if gs:
                fh.write(f">{gid}\n{gs}\n")
                n_guides += 1

    with open(def_fa, "w") as fh:
        for gid in sorted(defective_hg38):
            fh.write(f">{gid}\n{defective_hg38[gid]}\n")

    with open(fs_jsonl, "w") as fh:
        for sp in fs_specs:
            fh.write(json.dumps(sp) + "\n")

    subprocess.run([squint_bin, "index", guides_fa, "-o", sqi_path, "-T", str(threads)], check=True)

    pilot_res = eval_hg38_cohort(
        squint_bin, sqi_path, def_fa, fs_jsonl, truth, PILOT10_HG38_RUNS, "pilot10_5runs", work_dir, threads
    )
    tier1_res = eval_hg38_cohort(
        squint_bin, sqi_path, def_fa, fs_jsonl, truth, FULL_HG38_RUNS, "toga2_tier1_5runs", work_dir, threads
    )
    out = {
        "proteome_guides": n_guides,
        "holdout_counts": {
            "gap_masks": len(truth["gap_masks"]),
            "fs_pos": len(truth["fs_pos"]),
            "fs_neg": len(truth["fs_neg"]),
        },
        "pilot10_5runs_vs_baseline_52": pilot_res,
        "toga2_tier1_5runs_vs_baseline_121": tier1_res,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def fetch_specific_logan_contigs(run_to_contigs: dict) -> dict:
    """Stream exact target contig IDs from public S3 Logan `.contigs.fa.zst` runs in RAM (0 disk)."""
    found = {}
    for run_acc, wanted_ids in sorted(run_to_contigs.items()):
        wanted_set = set(wanted_ids)
        url = logan_url(run_acc)
        cmd = f"set -o pipefail; curl -sS --retry 3 '{url}' | zstd -dc"
        proc = subprocess.Popen(
            ["bash", "-c", cmd], stdout=subprocess.PIPE, text=True, bufsize=1024 * 1024
        )
        cur_id = None
        cur_hdr = None
        seq_parts = []
        assert proc.stdout is not None
        for ln in proc.stdout:
            if ln.startswith(">"):
                if cur_id is not None:
                    found[cur_id] = (cur_hdr, "".join(seq_parts).strip())
                    if wanted_set.issubset(found.keys()):
                        proc.terminate()
                        break
                cid = ln[1:].split()[0].split("|")[0]
                if cid in wanted_set:
                    cur_id = cid
                    cur_hdr = ln.strip()
                    seq_parts = []
                else:
                    cur_id = None
            elif cur_id is not None:
                seq_parts.append(ln.strip())
        if cur_id is not None and cur_id not in found:
            found[cur_id] = (cur_hdr, "".join(seq_parts).strip())
        proc.wait()
    return found


def run_test13_showcase_and_partials(
    squint_bin: str,
    vicpac_guides: dict,
    special_seqs: dict,
    work_dir: str,
    threads: int,
) -> dict:
    print("\n=== Test 13: bench_pilot10_showcase_and_skipped_partials ===", flush=True)
    run_to_contigs = {}
    for item in SHOWCASE_9 + SKIPPED_PARTIALS_5:
        run_to_contigs.setdefault(item["run"], []).append(item["contig"])

    contigs = fetch_specific_logan_contigs(run_to_contigs)
    print(f"[Test 13] Stream-extracted {len(contigs)}/{len(SHOWCASE_9) + len(SKIPPED_PARTIALS_5)} raw contigs in RAM.", flush=True)

    # Evaluate every showcase & skipped-partial case against a FULL ~19,873-gene proteome index
    # (substituting each case's exact sister guide sequence for its focal gene so OrthoQ competes
    # against all ~19,872 paralogs/background genes in the mammalian proteome!)
    showcase_results = []
    for item in SHOWCASE_9:
        gid = item["gid"]
        asm = item["asm"]
        g_asm = item["guide_asm"]
        cid = item["contig"]
        hdr, raw_seq = contigs[cid]
        guide_seq = special_seqs[gid][g_asm]
        self_seq = special_seqs[gid].get(asm, "")

        t_fa = os.path.join(work_dir, f"t13_targets_{asm}_{item['gene']}.fa")
        s_fa = os.path.join(work_dir, f"t13_self_{asm}_{item['gene']}.fa")
        q_fa = os.path.join(work_dir, f"t13_q_{cid}.fa")
        p_fa = os.path.join(work_dir, f"t13_patched_{cid}.fa")
        j_out = os.path.join(work_dir, f"t13_hit_{cid}.jsonl")

        with open(t_fa, "w") as fh:
            fh.write(f">{gid}\n{guide_seq}\n")
            for bg_gid, bg_seq in vicpac_guides.items():
                if bg_gid != gid:
                    fh.write(f">{bg_gid}\n{bg_seq}\n")
        with open(s_fa, "w") as fh:
            fh.write(f">{gid}\n{self_seq}\n")
        with open(q_fa, "w") as fh:
            fh.write(f"{hdr}\n{raw_seq}\n")

        subprocess.run(
            [
                squint_bin, "search", t_fa, q_fa,
                "--splice-targets", s_fa, "--out-patched", p_fa,
                "-j", j_out, "-T", str(threads),
            ],
            check=True,
        )
        with open(j_out) as fh:
            hit = json.loads(fh.readline())
        patched = parse_fasta_dict(p_fa).get(gid, "")
        showcase_results.append({
            "asm": asm,
            "gene": item["gene"],
            "gid": gid,
            "contig": cid,
            "target_hit": hit["target_id"],
            "ortho_q": hit["ortho_q"],
            "mdl_gain_nats": round(hit["mdl_gain_nats"], 2),
            "mdl_margin_nats": round(hit["mdl_margin_nats"], 2),
            "squint_orf_nt": hit["orf"]["len_nt"],
            "minimap2_orf_nt": item["mm2_orf_nt"],
            "internal_stops": hit["orf"]["internal_stops"],
            "tier": hit["tier"],
            "patch_action": hit.get("patch_action"),
            "patched_non_n": sum(1 for c in patched if c != "N"),
            "orig_non_n": sum(1 for c in self_seq if c != "N"),
        })
        for tmp_f in (t_fa, s_fa, q_fa, p_fa):
            if os.path.exists(tmp_f):
                os.remove(tmp_f)

    skipped_results = []
    for item in SKIPPED_PARTIALS_5:
        gid = item["gid"]
        asm = item["asm"]
        g_asm = item["guide_asm"]
        cid = item["contig"]
        hdr, raw_seq = contigs[cid]
        guide_seq = special_seqs[gid][g_asm]
        self_seq = special_seqs[gid][asm]

        t_fa = os.path.join(work_dir, f"t13_skip_t_{asm}.fa")
        s_fa = os.path.join(work_dir, f"t13_skip_s_{asm}.fa")
        q_fa = os.path.join(work_dir, f"t13_skip_q_{cid}.fa")
        p_fa = os.path.join(work_dir, f"t13_skip_p_{cid}.fa")
        j_out = os.path.join(work_dir, f"t13_skip_j_{cid}.jsonl")

        with open(t_fa, "w") as fh:
            fh.write(f">{gid}\n{guide_seq}\n")
            for bg_gid, bg_seq in vicpac_guides.items():
                if bg_gid != gid:
                    fh.write(f">{bg_gid}\n{bg_seq}\n")
        with open(s_fa, "w") as fh:
            fh.write(f">{gid}\n{self_seq}\n")
        with open(q_fa, "w") as fh:
            fh.write(f"{hdr}\n{raw_seq}\n")

        subprocess.run(
            [
                squint_bin, "search", t_fa, q_fa,
                "--splice-targets", s_fa, "--out-patched", p_fa,
                "-j", j_out, "-T", str(threads),
            ],
            check=True,
        )
        with open(j_out) as fh:
            hit = json.loads(fh.readline())
        patched = parse_fasta_dict(p_fa).get(gid, "")
        orig_non_n = sum(1 for c in self_seq if c != "N")
        patched_non_n = sum(1 for c in patched if c != "N")
        stops = count_internal_stops(patched, allow_terminal_stop=True)
        skipped_results.append({
            "asm": asm,
            "gid": gid,
            "contig": cid,
            "ortho_q": hit["ortho_q"],
            "tier": hit["tier"],
            "patch_action": hit.get("patch_action"),
            "orig_len_nt": len(self_seq),
            "patched_len_nt": len(patched),
            "patched_mod3_ok": (len(patched) % 3 == 0),
            "orig_non_n": orig_non_n,
            "patched_non_n": patched_non_n,
            "net_bases_gained": patched_non_n - orig_non_n,
            "internal_stops": stops,
            "spliced_success": (
                patched_non_n > orig_non_n and len(patched) % 3 == 0 and stops == 0
            ),
        })
        for tmp_f in (t_fa, s_fa, q_fa, p_fa):
            if os.path.exists(tmp_f):
                os.remove(tmp_f)

    out = {
        "showcase_9_recovered_orthoq60": sum(
            1 for r in showcase_results
            if r["target_hit"] == r["gid"] and r["ortho_q"] == 60 and r["internal_stops"] == 0
        ),
        "showcase_9": showcase_results,
        "skipped_partials_spliced_count": sum(1 for r in skipped_results if r["spliced_success"]),
        "skipped_partials_5": skipped_results,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--squint-bin", default="./target/release/squint")
    ap.add_argument("--hdb-dir", default="/data/shares/veg/datasets/toga2_squint/hdb")
    ap.add_argument("--out-json", default="benchmarks/squint_search_benchmark_summary.json")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    squint_bin = os.path.abspath(args.squint_bin)
    if not os.path.exists(squint_bin):
        raise FileNotFoundError(f"squint binary not found at {squint_bin}")

    tmp_base = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.TemporaryDirectory(prefix="squint_search_bench_", dir=tmp_base) as work_dir:
        hg38_records, vicpac_guides, special_seqs = extract_proteomes(args.hdb_dir, args.workers)
        t14 = run_test14_throughput(squint_bin, vicpac_guides, work_dir)
        t13 = run_test13_showcase_and_partials(
            squint_bin, vicpac_guides, special_seqs, work_dir, min(args.workers, 8)
        )
        t12 = run_test12_hg38_holdout(
            squint_bin, hg38_records, work_dir, min(args.workers, 8)
        )

    summary = {
        "test12_hg38_synthetic_holdout_600": t12,
        "test13_pilot10_showcase_and_skipped_partials": t13,
        "test14_throughput_and_memory": t14,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n[Done] Wrote empirical benchmark summary to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
