# SQUINT Search, Run Fingerprinting & Transcript Rescue (`squint index`, `squint search`, `squint fingerprint`)

`squint index`, `squint search`, and `squint fingerprint` provide native proteome-scale, zero-empirical-matrix homology search, automated run-level sample QC / contamination screening (`Gate 1`), paralog-aware ortholog assignment (`OrthoQ`), coding ORF extraction, defective CDS splicing, frameshift adjudication, and horizon bubble validation over streaming FASTA inputs (`stdin` or files).

All scoring uses SQUINT's first-principles Markov kernels (`Codon`, `Hybrid`, `Protein`, `Dna`), exact/Kraft-tight Forward–Backward path partitions, and Fixed-Share $M_0$ repeat deflation — with zero `BLOSUM`/`PAM`/`LG08` lookup tables and deterministic byte-for-byte output across thread counts (`-T`).

---

## Architecture Overview

1. **Dual-Alphabet CSR Index (`squint index` $\to$ `.sqi`):**
   - Stores nucleotide minimizers (`k = 15`, `w = 10` by default) and 3-frame biophysical 6-class (`aa6`: hydrophobic, polar, basic, acidic, aromatic, proline/glycine/cysteine; `aa_k = 10`, `aa_w = 5`) minimizers in compact Compressed Sparse Row tables with 20-bit prefix lookup buckets (`bucket_lut`), plus logical gene grouping (`gene::rep` $\to$ `gene`).
2. **Stage 1 — Sparse Colinear Diagonal Chaining:**
   - Parses incoming FASTA records in parallel batches (filtering `ka:f:<float>` / `|ka=<float>` Logan depth tags and length before allocation), extracts strand-specific minimizers, and links colinear anchors (`nt` and, on deeper divergence, `aa6`) into candidate gene chains.
3. **Stage 2 Phase A — Kraft-Tight Bracketed Transducer Scoring & `OrthoQ`:**
   - Routes coding-frame-consistent candidates to an accelerated `SeqMode::Codon` fast path and frameshifted/intronic candidates to `SeqMode::Hybrid`, evaluating the top `max_candidates` chains per query against `min_mdl`.
   - Competes distinct `logical_gene_id` targets against each other (`--top-k 1` with runner-up tracking) to compute $\Delta L_{\text{margin}} = \Delta L_1 - \max(\Delta L_2, 0)$ and Phred-scaled `ortho_q` ($\lfloor 10 \cdot \Delta L_{\text{margin}} / \ln 10 \rfloor$, clamped to `[0, 60]`).
4. **Stage 2 Phase B — Sole-Winner Posterior Extraction, Self-Anchor, Splicing & Adjudication:**
   - Computes forward–backward posteriors only for surviving winning hits (`>= min_mdl`), trims flanking UTRs / introns cleanly into in-frame coding ORFs, checks internal stop codons, audits self-anchor agreement (`--self-anchor` or `--splice-targets`) and optional contamination (`--contam-db`), splices rescued sequence into defective N-gap targets (`--out-patched`), and adjudicates frameshift loci (`--adjudicate-frameshifts`) or hypervariable horizon bubbles (`--adjudicate-bubbles`).

---

## CLI Reference

### `squint index`

Build a reusable binary `.sqi` index from target sequences (`.fa`, `.hnex`, `.hdb`, or an `.hdb` manifest file).

```text
squint index <targets.fa|hdb_manifest.txt> -o <db.sqi> \
  [--mode codon|protein|dna|hybrid] \
  [--seed-mode nt|aa6|both] \
  [--k 15] [--w 10] [--aa-k 10] [--aa-w 5] \
  [--max-occ 0] \
  [--hdb-target auto|ancestral|representative] \
  [--mito-tga-trp] [-T threads]
```

| Flag | Default | Description |
| :--- | :---: | :--- |
| `-o, --output <db.sqi>` | *required* | Output binary `.sqi` search index path. |
| `--mode` | `hybrid` | Target alignment mode (`codon`, `protein`, `dna`, `hybrid`; auto-switches to `protein` if input targets are amino-acid). |
| `--seed-mode` | `both` | Indexed seed alphabet: `nt`, `aa6`, or `both` (dual nucleotide + 6-class biophysical seeds). |
| `--k`, `--w` | `15`, `10` | Nucleotide minimizer k-mer length (`1..=31`) and window size (`>= 1`). |
| `--aa-k`, `--aa-w` | `10`, `5` | 6-class biophysical (`aa6`) minimizer k-mer length (`1..=25`) and window size (`>= 1`). |
| `--max-occ <n>` | `0` | Prune over-abundant minimizers occurring $> n$ times across targets (`0` = keep all). |
| `--hdb-target` | `auto` | Representative selection policy when indexing `.hdb`/`.hnex` archives or manifests (`auto`, `ancestral`, `representative`). |
| `--mito-tga-trp` | `false` | Use vertebrate mitochondrial genetic code (`TGA` = Trp). |
| `-T, --threads <n>` | Rayon default | Number of indexing worker threads (`>= 1`). |

---

### `squint search`

Stream nucleotide or protein queries (file path or `-` for `stdin`) against a `.sqi` index, target FASTA, or `.hdb` manifest.

```text
squint search <targets.fa|db.sqi|hdb_manifest.txt> <queries.fa|-> \
  [-o hits.tsv] [-j hits.jsonl] [--extract-orf orfs.fa] \
  [--mode auto|codon|protein|dna|hybrid] \
  [--seed-mode auto|nt|aa6|both] \
  [--strand both|plus|minus] \
  [--min-ka 0.0] [--min-len 0] [--relative-ka-frac 0.0] \
  [--min-mdl 10.0] [--min-margin 10.0] \
  [--max-candidates 4] [--top-k 1] [--flank-bp 180] \
  [--self-anchor self.fa] \
  [--contam-db contam.fa] [--allow-contam-species csv] \
  [--clade-presence-tsv tsv] [--clade-presence-min N] \
  [--phylo-place pan.fa --expected-order ORD --taxonomy asm_order.tsv] \
  [--splice-targets defective.fa --out-patched patched.fa [--merge-all-contigs] [--allow-one-sided-internal]] \
  [--adjudicate-bubbles bubbles.jsonl --out-bubbles bub_out.jsonl] \
  [--adjudicate-frameshifts fs.jsonl --out-frameshifts fs_out.jsonl] \
  [--mito-tga-trp] [-T threads] [--batch-size 2048]
```

| Flag | Default | Description |
| :--- | :---: | :--- |
| `-o, --output <path>` | `stdout` (when no `-j`/`--extract-orf`/`--out-patched`) | Write 22-column tab-separated hit records. |
| `-j, --jsonl <path>` | `none` | Write full structured `SearchHitRecord` JSON Lines (1 object per hit). |
| `--extract-orf <path>` | `none` | Write extracted non-empty query ORFs as FASTA with hit metadata in headers. |
| `--mode` | `auto` | Search transducer mode (`auto` inherits index/target mode: `codon`, `protein`, `dna`, `hybrid`). |
| `--seed-mode` | `auto` | Seed strategy (`auto` uses `both` if indexed with `nt` + `aa6`, else `nt`, `aa6`, `both`). |
| `--strand` | `both` | Query strands to search (`both`, `plus`, `minus`). |
| `--min-ka <float>` | `0.0` | Filter out contigs whose parsed Logan `ka:f:` / `\|ka=` value is below threshold (or missing when $> 0$). |
| `--min-len <usize>` | `0` | Filter out contigs shorter than `<usize>` sanitized bases/residues during streaming. |
| `--relative-ka-frac <float>` | `0.0` | Downgrade Tier 1B `rescued_guide_only` hits with `ka < frac * median_run_ka` to `low_expression_rejected` (`Gate 5`). |
| `--min-mdl <float>` | `10.0` | Minimum positive compression gain $\Delta L$ (nats) required to emit a hit. |
| `--min-margin <float>` | `10.0` | Minimum paralog separation $\Delta L_{\text{margin}}$ (nats) required for clean rescue & splicing tiers (`paralog_ambiguous` below threshold). |
| `--max-candidates <usize>` | `4` | Maximum distinct Stage-1 chains evaluated per query (`>= 2` automatically when `--min-margin > 0` so runner-up paralogs compete). |
| `--top-k <usize>` | `1` | Emit top $K$ distinct winning genes per query. |
| `--flank-bp <usize>` | `180` | Maximum unseeded flank extension (bp) around Stage-1 anchor bounds when localizing query/target DP windows. |
| `--self-anchor <fa>` | `none` | Reference genomic CDS sequences for the target assembly to verify self-consistency (`>= 97%` identity when `>= 45` non-`N` bases overlap, or `>= 99%` with `>= 24` compared & `>= 60` N-bases filled). |
| `--contam-db <fa>` | `none` | Cross-species contaminant database keyed by `>logical_gene_id::species_label` or `>species_label\|logical_gene_id` matching the exact target `--db` `logical_gene_id` (since `split_logical_gene_id` only strips `::rep`, not `__asm`). Rejects guide-only hits matching a contaminant much more closely than the guide OR where an outgroup guide itself is `>= 98%` identical to the contaminant (`t_contam < 0.015`). |
| `--allow-contam-species <csv>` | `none` | Comma-separated species labels excluded from `--contam-db` flagging (e.g., `hg38` for genuine human/hominid target rescues). |
| `--clade-presence-tsv <tsv>` | `none` | Tab-separated `logical_gene_id\tintact_in_order\tintact_in_clade` table; unanchored hits with `intact_in_order < --clade-presence-min` are rejected as `clade_absent_rejected` (`Gate 2`). Anchored hits (`rescued_anchored`) remain exempt. |
| `--clade-presence-min <usize>` | `1` (with TSV) | Minimum intact in-order assemblies required for unanchored `rescued_guide_only` rescues when `--clade-presence-tsv` is provided. |
| `--phylo-place <fa>` | `none` | Pan-species ortholog FASTA for gap-excluded evolutionary placement on surviving `rescued_guide_only` hits (`Gate 4`, requires `--expected-order` and `--taxonomy`). Rejects foreign placement as `phylo_rejected` while preserving ultra-conserved cross-order ties. |
| `--expected-order <str>` | `none` | Expected taxonomic order for `--phylo-place`. |
| `--taxonomy <tsv>` | `none` | Two-column `assembly\torder` TSV mapping reference species IDs to taxonomic orders. |
| `--splice-targets <fa>` | `none` | Defective genomic target CDS FASTA to patch (also automatically seeds `--self-anchor` if `--self-anchor` is not separately provided). |
| `--out-patched <fa>` | `none` | Write patched FASTA preserving input target order and enforcing `len % 3 == 0`, strict non-`N` gain, and non-increasing internal stops. |
| `--merge-all-contigs` | `false` | Opt in to tiling multiple non-conflicting contigs across residual `N`-gaps on the same gene instead of single-best non-chimeric patching. |
| `--allow-one-sided-internal` | `false` | Opt in to hardened Pass-2 one-sided partial internal `N`-gap fills (`>= 36` non-`N` flank bases at `>= 98%` id, no competing diagonal within `+-300 bp`, non-repetitive 6-mer complexity & tandem periodicity checks). Disabled by default (`v0.2.1`) to eliminate tandem-repeat drift. |
| `--adjudicate-bubbles <jsonl>` | `none` | Input JSONL of `HorizonBubbleSpec` loci to adjudicate against hitting ORFs. |
| `--out-bubbles <jsonl>` | `none` | Output JSONL of `HorizonBubbleAdjudication` records. |
| `--adjudicate-frameshifts <jsonl>` | `none` | Input JSONL of `FrameshiftLocusSpec` coordinates to adjudicate against `--self-anchor` and expressed query ORFs. |
| `--out-frameshifts <jsonl>` | `none` | Output JSONL of `FrameshiftAdjudicationRecord` verdicts. |
| `--mito-tga-trp` | `false` | Use vertebrate mitochondrial genetic code (`TGA` = Trp). |
| `-T, --threads <usize>` | Rayon default | Number of search worker threads (`>= 1`). Outputs remain deterministic regardless of `-T`. |
| `--batch-size <usize>` | `2048` | Query records buffered per parallel streaming batch. |

---

### `squint fingerprint`

Fast sample-QC & contamination screening (`Gate 1`) combining a pan-order sentinel database (`.sqi` or `.fa`) with optional native `--target-sentinels` via two-index winner-take-all scoring per contig (eliminating clade-spill false positives when the target species lacks a sentinel representative in the pan-order panel).

```text
squint fingerprint \
  --db <pan_order_sentinels.sqi|fa> \
  [--target-sentinels <target_intact_cds.fa>] \
  --query <reads.fa|reads.fa.zst|-> \
  --expected-species <TARGET_ASM> \
  --expected-order <TARGET_ORDER> \
  [--taxonomy <asm_to_order.tsv>] \
  [-o run_qc.json] [-T threads]
```

Emits JSON with `verdict` (`PASS`, `LOW_YIELD`, `QUARANTINE_MISLABELED`, or `QUARANTINE_CONTAMINATED`), `target_tight_hits`, `expected_order_tight_hits`, `foreign_order_tight_hits`, `top_foreign_species`, `contamination_ratio`, `species_tight_counts`, and `order_tight_counts`.

---

## Common Workflows

### 1. Index a Proteome and Stream Contigs Directly from AWS S3 Logan (`0 B` Raw Contig Disk)

```bash
# Step 1: Index 20k reference coding guides (~2s)
./target/release/squint index vicpac_guides.fa -o vicpac_guides.sqi -T 8

# Step 2: Stream zstd-compressed Logan contigs through stdin with ka/length pre-filtering
curl -sS --retry 3 https://s3.amazonaws.com/logan-pub/c/SRR10338508/SRR10338508.contigs.fa.zst \
  | zstd -dc \
  | ./target/release/squint search vicpac_guides.sqi - \
      --min-ka 5.0 --min-len 120 -T 4 \
      -o srr10338508_hits.tsv \
      -j srr10338508_hits.jsonl
```

### 2. Defective CDS Gap Splicing & Full-ORF Rescue

```bash
./target/release/squint search sister_guides.sqi rnaseq_contigs.fa \
  --min-ka 5.0 --min-len 120 -T 8 \
  --splice-targets defective_targets.fa \
  --out-patched rescued_targets.fa \
  -o search_hits.tsv
```

- Pass 1 prioritizes full-ORF replacements (without truncating partial defective CDSs unless supplied a complete `ATG..STOP` ORF), two-sided internal `N`-gap bridges, and coordinate/length-preserving terminal `5'`/`3'` `N`-run fills.
- Pass `--allow-one-sided-internal` only if you want hardened partial internal one-sided `N`-fills enabled (off by default in `v0.2.1`); pass `--merge-all-contigs` to tile multiple non-conflicting partial contigs across remaining `N`-runs on the same gene.

### 3. Frameshift Artifact vs. Expressed Frameshift Adjudication

Prepare `fs_loci.jsonl` (one object per suspected frameshift site):

```json
{"gene_id": "ENST00000123456.1#GENE1", "nt_pos": 210, "phase_shift": 1}
```

Run `squint search` with `--splice-targets` (or `--self-anchor`) and `--adjudicate-frameshifts`:

```bash
./target/release/squint search sister_guides.sqi contigs.fa \
  --splice-targets defective_targets.fa \
  --adjudicate-frameshifts fs_loci.jsonl \
  --out-frameshifts fs_verdicts.jsonl \
  -o hits.tsv
```

Emitted `verdict` values in `fs_verdicts.jsonl`:
- `ASSEMBLY_OR_TOGA_ARTIFACT` — expressed query ORF has `0` internal stops and `0` frameshifts vs. the intact guide, while aligning the intact ORF back onto `self_cds` reveals a compensating $+1/+2$ frameshift near `locus_nt_pos` ($\Delta L > 0$).
- `CONFIRMED_EXPRESSED_FRAMESHIFT` — expressed contig carries the same frameshift/stop and aligns colinearly across `locus_nt_pos ± 24 bp` on `self_cds`.
- `INTACT_NO_FRAMESHIFT` — expressed ORF is intact and covers `locus_nt_pos ± 24 bp` without a compensating shift.
- `UNCOVERED` — locus is not sufficiently spanned by qualifying clean reads.

### 4. Horizon Bubble Adjudication

Prepare `bubbles.jsonl` with `HorizonBubbleSpec` entries (`gene_id`, `bubble_idx`, `self_bubble_seq`, `other_bubble_seq`, and optional `left_flank_seq`, `right_flank_seq`, `target_bubble_start_nt`, `target_bubble_end_nt`), then run:

```bash
./target/release/squint search sister_guides.sqi contigs.fa \
  --adjudicate-bubbles bubbles.jsonl \
  --out-bubbles bubble_verdicts.jsonl \
  -o hits.tsv
```

Emitted `verdict` values in `bubble_verdicts.jsonl`: `VALIDATED_CLADE_EXON`, `PROJECTION_ARTIFACT`, `SPLICE_SKIP_OR_ISOFORM`, or `INDETERMINATE`.

---

## Output Schemas

### 22-Column Hit Table (`-o hits.tsv`)

```text
query_id	query_len_nt	ka	strand	target_id	target_len_nt	q_start	q_end	t_start	t_end	mdl_gain_nats	runner_up_id	mdl_margin_nats	ortho_q	est_t_primary	est_t_syn	orf_len_nt	internal_stops	frameshifts	self_non_n_compared	self_non_n_identity	tier
```

- Coordinates (`q_start..q_end`, `t_start..t_end`) are 0-based half-open intervals; `q_start..q_end` is mapped back to forward query strand coordinates.
- `ortho_q` ranges from `0` to `60`.
- `tier` (`RescueTier`) is assigned in strict precedence:
  1. `paralog_ambiguous` (`mdl_margin_nats < min_margin`)
  2. `internal_stop_rejected` (`internal_stops > 0` in coding modes)
  3. `rescued_anchored` / `rescued_rejected_self_mismatch` (when `--self-anchor` overlaps `>= 60` non-`N` bases)
  4. `clade_absent_rejected` (caught by `--clade-presence-tsv` / `--clade-presence-min` on unanchored hits)
  5. `contam_rejected` (caught by `--contam-db` on guide-only hits)
  6. Post-pass gates on `rescued_guide_only`: `low_expression_rejected` (`--relative-ka-frac`) and `phylo_rejected` (`--phylo-place`)
  7. `rescued_guide_only` (when self/contam screens or coding mode are active) or `hit`

### JSON Lines (`-j hits.jsonl`)

Each line serializes `SearchHitRecord`, including nested objects:
- `orf`: `{start_nt, end_nt, len_nt, internal_stops, seq_nt}`
- `runner_up`: `{target_id, mdl_gain_nats}` (or `null`)
- `frameshifts`: array of `FrameshiftEvent`
- `self_anchor`: `{compared_nt, identity, n_bases_filled, est_t_primary}`
- `contam_check`: `{tested, contam_id, contam_mdl_nats, contam_est_t_primary}`
- `patch_action` (present when `--splice-targets` ran): `ADDED_ABSENT_CDS`, `REPLACED_FULL_ORF`, `SPLICED_NGAP_INPLACE`, `SKIPPED_NO_GAIN`, or `SKIPPED_REJECTED`

---

## Real-Data Empirical Benchmarks

Reproducible harness: [`benchmarks/run_squint_search_benchmark.py`](benchmarks/run_squint_search_benchmark.py) ([`benchmarks/squint_search_benchmark_summary.json`](benchmarks/squint_search_benchmark_summary.json)).

| Benchmark | Dataset & Cohort | Measured Results (`v0.2.1`) |
| :--- | :--- | :--- |
| **Proteome Streaming** | `19,946` `HLvicPac4` guides × `SRR10338508` (`45.52 MB` `.contigs.fa.zst`, `--min-ka 5.0 --min-len 120 -T 4`) | **`28.39 s` wall**, **`878.36 MB` peak RSS**, **`0 B` raw contig disk**, **`35,062` hits** (`2.29 s` index build, `201.73 MB` `.sqi`) |
| **Pilot-10 Showcase & Skipped Partials** | `9` showcase loci + `5` `SKIPPED_PARTIAL_NO_ANCHOR` regressions against full `19,946`-gene background | **`9/9` showcase** recovered & patched at `ortho_q == 60` (`0` internal stops, including `ADDED_ABSENT_CDS` on `MXRA5`/`EIF2S3`); **`4/5` skipped partials** spliced preserving full target length (`len % 3 == 0`, `+81` to `+390` non-`N` bp, `0` stops) |
| **`hg38` 600-Gene Holdout (`pilot10_5runs`)** | `18,317` `HLpanTro7`/`panTro6` guides × `5` Human BodyMap Logan runs (`200` masked exons, `200` `+1/+2` FS, `200` intact controls, default two-sided bridging) | **`111.52 s` wall** (`6.3x` faster vs `v0.2.0`), **`26`** masked exons bridged (`99.98%` mean identity, **`100.0%`** precision `>= 99%`), **`100.0%` (`116/116`)** covered FS recall, **`0.0%` (`0/79`)** intact FPR |
| **`hg38` 600-Gene Holdout (`toga2_tier1_5runs`)** | `18,317` `HLpanTro7`/`panTro6` guides × `5` TOGA2 Tier-1 human Logan runs (default two-sided bridging) | **`183.99 s` wall** (`4.5x` faster vs `v0.2.0`), **`126`** masked exons bridged (vs. `121` baseline, **`99.41%`** mean identity, **`97.62%`** precision `>= 99%`), **`100.0%` (`159/159`)** covered FS recall, **`0.0%` (`0/143`)** intact FPR |
