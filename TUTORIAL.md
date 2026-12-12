# SQUINT User Tutorial

> **Zero-Install Option:** Want to explore every dataset in this tutorial interactively in your browser without installing anything? Open the **[SQUINT WebAssembly Workbench](https://veg.github.io/squint/)** or follow the matching **[Interactive Web Tutorial](https://veg.github.io/squint/tutorial.html)**.

SQUINT (*Scale-Quotiented Unaligned-Interval Network Transducer*) aligns **DNA**, **protein**, **codon**, and **hybrid exon–intron** sequences from first principles using Minimum Description Length (MDL) coding — with **no empirical substitution matrices** (`BLOSUM`, `LG08`, `PAM`) and **no forced alignment across non-homologous regions**.

If you already use `MAFFT`, `MUSCLE`, `Clustal Omega`, or `PRANK`, you can drop SQUINT directly into existing pipelines to generate standard flat **FASTA** alignments **or** preserve SQUINT's richer provenance in `.hnex` / `.hdb` archives for clade-specific selection scans and non-positional analyses of divergent regions.

---

## Table of Contents

1. [The 2-Minute Mental Model](#1-the-2-minute-mental-model)
2. [Setup & Choosing Your Output Format](#2-setup--choosing-your-output-format)
3. [Replicating Common MSA Tools (Flat Rectangular FASTA)](#3-replicating-common-msa-tools-flat-rectangular-fasta)
4. [Mode-by-Mode Walkthroughs on Real Data](#4-mode-by-mode-walkthroughs-on-real-data)
   - [4.1 Codon Data & Frameshift Surgery](#41-codon-data--frameshift-surgery)
   - [4.2 Protein Data & Condensate Phase Transitions](#42-protein-data--condensate-phase-transitions)
   - [4.3 DNA & Whole-Genome Data](#43-dna--whole-genome-data)
5. [What to Do With Clade-Restricted Regions (`CladeLocalFine`)](#5-what-to-do-with-clade-restricted-regions-cladelocalfine)
6. [What to Do With Anchored Horizon Bubbles (`HorizonBubbleReport`)](#6-what-to-do-with-anchored-horizon-bubbles-horizonbubblereport)
7. [Proteome-Scale Streaming Search & CDS Rescue (`squint index` / `squint search`)](#7-proteome-scale-streaming-search--cds-rescue-squint-index--squint-search)
8. [Using the Browser WebAssembly Workbench](#8-using-the-browser-webassembly-workbench)
9. [Command Cheat Sheet](#9-command-cheat-sheet)

---

## 1. The 2-Minute Mental Model

Standard aligners assume every sequence in your FASTA belongs to one family and every position has 1-to-1 positional homology across all taxa. Real biological datasets regularly violate both assumptions.

Instead of forcing unalignable positions into arbitrary gap patterns, SQUINT labels every region with an explicit evolutionary provenance:

| SQUINT Label | Meaning | Biological Examples | What Downstream Tools Should Do |
| :--- | :--- | :--- | :--- |
| **Component ($K > 1$)** | Independent homologous family that could not compress together ($\Delta L_{\text{KT}} \le 0$ nats) | Unrelated genes, decoy ORFs, reversed ORFs | Analyze each component separately (`subset --component <id>`); never build one tree over disconnected components. |
| **`GlobalFine`** | 1-to-1 residue/codon homology spanning the full component | Enzymatic cores, transmembrane helices, RRM/ZnF domains | Safe universal backbone for phylogeny (`IQ-TREE`, `FastTree`, `BUSHWHACKER`) and gene-wide selection scans (`HyPhy`). |
| **`CladeLocalFine`** | Clean 1-to-1 homology restricted to one specific clade (`owner_node_id`), reaching an epistemic horizon outside it | Placental `TGFB2` pro-domain; HIV-1 `vpu` vs. HIV-2 `vpx` | Extract with `squint subset --clade <node>` so selection tests run **strictly on the owning clade** without outgroup gap artifacts. |
| **`LineagePrivate`** | Single-lineage unaligned overhang or unique insertion | 5'/3' overhangs, unique lineage extensions | Omit from cross-species positional matrices; retain for gene-structure annotation. |
| **`HorizonBubble`** | Divergent interval pinned between flanking anchors where positional 1-to-1 alignment fails, but biophysical grammar is tracked | Disordered `QGSY`/`RGG` condensates in `FUS`; `GJD2` C-terminal loop transition; viral loops | Extract intact unaligned sequences via `.hdb`/`.json` for non-positional analyses (disorder, charge, aromaticity, glycan sequons, language models). |

---

## 2. Setup & Choosing Your Output Format

Build the native CLI from the repository root (takes a few seconds; requires Rust 1.75+ and system `libsqlite3`):

```bash
git clone https://github.com/veg/squint.git
cd squint
cargo build --release
```

All commands below use `./target/release/squint` and the compact datasets already bundled under [`docs/examples/`](docs/examples/). Create a scratch folder if you want to keep your checkout tidy:

```bash
mkdir -p tutorial_runs
```

### Choosing Your Output Format(s)

You can emit multiple outputs from a single SQUINT run (`-o`, `--hdb`, `--hnex`, `-j`):

| Format | Flag / Extension | Best For | Key Behavior |
| :--- | :--- | :--- | :--- |
| **Flat FASTA** | `-o aligned.fa` | Drop-in compatibility with `IQ-TREE`, `RAxML`, `FastTree`, `HyPhy`, `AliView` | Rectangular matrix per component using `-` gaps. If $K > 1$, headers get `component=<id>`. |
| **Hierarchical SQLite** | `--hdb archive.hdb` | Large genomes, fast Python querying, surgical slicing | Indexed SQLite database (tables: `meta`, `sequences`, `components`, `tree_nodes`, `blocks`, `block_segments`, `horizon_bubbles`, `frameshifts`). |
| **Hierarchical NEXUS** | `--hnex archive.hnex` | Archival reproducibility, Web Workbench sharing | Standard NEXUS (`BEGIN DATA;` using `.` for cross-clade structural absence vs `-` for indels, `BEGIN TREES;`, plus `BEGIN HOMOLOGY;`). |
| **JSON Ledger** | `-j ledger.json` | Scripting without SQLite, inspecting exact MDL scores | Complete serialized `CohortHomologyLedger` with column posteriors, frameshifts, and horizon bubbles. |

> **Tip:** Generate `-o out.fa --hdb out.hdb` by default. You get an immediate FASTA for downstream tools **plus** an indexed `.hdb` archive for sub-second `subset`, `inspect`, and bubble/clade queries without re-running alignment.

---

## 3. Replicating Common MSA Tools (Flat Rectangular FASTA)

If your goal is simply a high-accuracy flat FASTA alignment, SQUINT works like any CLI aligner — just pick the sequence alphabet with `--mode` (or let `--mode auto` detect it):

```bash
# Equivalent to MAFFT/MUSCLE on proteins -> flat aligned FASTA
./target/release/squint docs/examples/serine_protease_BB12043.faa \
  --mode protein \
  -o tutorial_runs/protease.fa

# Equivalent on nucleotide / viral sequences -> flat aligned FASTA
./target/release/squint docs/examples/lentivirus_vpx_vpu.fa \
  --mode dna \
  -o tutorial_runs/lenti.fa

# Equivalent on coding sequences (replaces TranslatorX / MACSE) -> in-frame codon FASTA
./target/release/squint docs/examples/cd2_homolog.fa \
  --mode codon \
  -o tutorial_runs/cd2.fa \
  --hdb tutorial_runs/cd2.hdb
```

*(For unsplit eukaryotic genes containing both exons and introns, `--mode hybrid` jointly optimizes exon reading frames and non-coding intronic blocks.)*

### Exporting a Universal Gap-Clean Core (Replacing `trimAl` / `Gblocks`)

Many phylogenetic pipelines trim poorly aligned tails and clade-specific regions before tree building or selection testing. Instead of heuristic gap-threshold trimmers, extract only the columns proven globally homologous across all taxa (`GlobalFine`):

```bash
./target/release/squint subset tutorial_runs/cd2.hdb \
  --scale global-core \
  -o tutorial_runs/cd2_core.fa
```

Verified output:

```text
[squint subset] tutorial_runs/cd2.hdb -> tutorial_runs/cd2_core.fa (seqs=10, components=1, cols=179)
```

- `tutorial_runs/cd2.fa` has **232 codon columns** (`696 nt`).
- `tutorial_runs/cd2_core.fa` keeps strictly the **179 `GlobalFine` core codons** (`537 nt`), dropping all 20 clade-restricted and 33 lineage-private columns cleanly.

### Handling Multi-Component Outputs (`K > 1` Decoy Abstention)

Conventional aligners force unrelated sequences into one broken FASTA. SQUINT splits non-homologous families into separate components. Try `mixed_negative_control.fa` (15 coding sequences spanning 5 gene families plus reversed ORFs):

```bash
./target/release/squint docs/examples/mixed_negative_control.fa \
  --mode codon \
  -o tutorial_runs/mixed.fa \
  --hdb tutorial_runs/mixed.hdb
```

Observed summary:

```text
[squint] N=15 | mode=Codon | time=728.9 ms | L0=17812.0 nats -> L_prov=11063.9 nats (saved +6748.1 nats, 37.9%) | components=7
  Component #0 (3 seqs): cols=293 [GlobalFine=293, CladeLocal=0, Private=0] | mean_P_core=1.0000 | horizons=0 | frameshifts=0
  Component #1 (3 seqs): cols=144 [GlobalFine=144, CladeLocal=0, Private=0] | mean_P_core=0.9999 | horizons=0 | frameshifts=0
  ...
  Component #5 (1 seqs): cols=395 [GlobalFine=0, CladeLocal=0, Private=395] | mean_P_core=1.0000 | horizons=0 | frameshifts=0
  Component #6 (1 seqs): cols=510 [GlobalFine=0, CladeLocal=0, Private=510] | mean_P_core=1.0000 | horizons=0 | frameshifts=0
```

In `mixed.fa`, sequence headers are tagged with `component=<id>` (e.g., `>KPC_CAV1016 component=0`). Because downstream tools (`IQ-TREE`, `HyPhy`) expect sequences of equal length per file, **do not pass a multi-component FASTA directly** — extract the component you want cleanly with `squint subset --component`:

```bash
./target/release/squint subset tutorial_runs/mixed.hdb --component 0 -o tutorial_runs/family0.fa
```

Now `family0.fa` is a clean 3-sequence, 293-codon flat FASTA (`>KPC_CAV1016`, `>KPC_CAV1042`, `>KPC_CAV1193`) with the `component=` tag stripped automatically!

### Lossless Format Conversion & Quick Inspection

```bash
# Inspect any .hdb or .hnex without writing files
./target/release/squint inspect tutorial_runs/cd2.hdb

# Convert losslessly between .hdb <-> .hnex -> .fa
./target/release/squint convert tutorial_runs/cd2.hdb -o tutorial_runs/cd2.hnex
./target/release/squint convert tutorial_runs/cd2.hnex -o tutorial_runs/cd2_from_hnex.fa
```

---

## 4. Mode-by-Mode Walkthroughs on Real Data

### 4.1 Codon Data & Frameshift Surgery

**When to use `--mode codon`:** Orthologous protein-coding nucleotide sequences (CDS) destined for $dN/dS$ tests (`HyPhy FEL`/`MEME`/`BUSTED`/`PRIME`), reading-frame-aware phylogenetics, or cohorts with sequencing indels causing frameshifts.

1. **Standard homologous CDS (`cd2_homolog.fa`):**

   ```bash
   ./target/release/squint docs/examples/cd2_homolog.fa \
     --mode codon \
     -o tutorial_runs/cd2.fa \
     --hdb tutorial_runs/cd2.hdb \
     --hnex tutorial_runs/cd2.hnex \
     -j tutorial_runs/cd2.json
   ```

   Output summary:

   ```text
   [squint] N=10 | mode=Codon | time=133.2 ms | L0=7488.5 nats -> L_prov=4145.0 nats (saved +3343.5 nats, 44.6%) | components=1
     Component #0 (10 seqs): cols=232 [GlobalFine=179, CladeLocal=20, Private=33] | mean_P_core=0.9311 | horizons=3 | frameshifts=0
   ```

2. **Frameshift-containing CDS (`kringle_frameshift.fa`):**

   In uncurated transcripts or pseudogene-adjacent assemblies, a single 1-bp or 2-bp indel ruins downstream translation. SQUINT detects and repairs frameshifts **only when doing so compresses the cohort MDL**:

   ```bash
   ./target/release/squint docs/examples/kringle_frameshift.fa \
     --mode codon \
     -o tutorial_runs/kringle.fa \
     --hdb tutorial_runs/kringle.hdb
   ```

   Output log:

   ```text
   [squint] N=5 | mode=Codon | time=21.9 ms | L0=1689.2 nats -> L_prov=1473.2 nats (saved +216.0 nats, 12.8%) | components=1
     Component #0 (5 seqs): cols=107 [GlobalFine=85, CladeLocal=0, Private=22] | mean_P_core=0.9317 | horizons=2 | frameshifts=1
       -> Coarse Horizon Bubble (step #1): 1x1 clades, 17 vs 14 local cols | class=Hydrophobic(AVILM) | Macro-PRIME=+1.71 nats | dHydro=-0.98 | dCharge=+0.24
       -> Coarse Horizon Bubble (step #3): 1x2 clades, 14 vs 23 local cols | class=Hydrophobic(AVILM) | Macro-PRIME=+0.14 nats | dHydro=-0.15 | dCharge=+0.21
       -> Repaired Frameshift in 'fa12_human': nt=105 (~codon 35), phase=+2, gain=+102.0 nats
   ```

   Notice that `tutorial_runs/kringle.fa` is exported **already frame-restored** (321 nt = 107 in-frame codons), so it drops straight into HyPhy without terminal stop-codon errors.

### 4.2 Protein Data & Condensate Phase Transitions

**When to use `--mode protein`:** Deeply diverged orthologs, viral structural proteins, or multidomain proteins combining folded cores with intrinsically disordered regions (IDRs). SQUINT scores amino acids strictly from intrinsic physicochemical geometry (volume, hydropathy, polarity, charge, aromaticity) + genetic-code accessibility.

1. **Vertebrate FUS condensate protein (`fus_vertebrates_18.faa`, ~450 Myr):**

   ```bash
   ./target/release/squint docs/examples/fus_vertebrates_18.faa \
     --mode protein \
     -o tutorial_runs/fus.fa \
     --hdb tutorial_runs/fus.hdb \
     -j tutorial_runs/fus.json
   ```

   Output summary:

   ```text
   [squint] N=18 | mode=Protein | time=642.2 ms | L0=24264.6 nats -> L_prov=10418.7 nats (saved +13845.9 nats, 57.1%) | components=1
     Component #0 (18 seqs): cols=1994 [GlobalFine=537, CladeLocal=245, Private=1212] | mean_P_core=0.8460 | horizons=77 | frameshifts=0
   ```

   SQUINT anchors the folded RNA-recognition motif (RRM) and zinc-finger (ZnF) domains as `GlobalFine` (`537` columns), while segregating the rapidly churning low-complexity `QGSY`-rich and `RGG`-rich liquid–liquid phase-separation regions into **77 biophysical Horizon Bubbles** tagged `Polar(STNQ)` and `Special(GPC)`.

2. **Detecting a biophysical phase transition (`tetrapod_gjd2_phase_transition.faa`):**

   ```bash
   ./target/release/squint docs/examples/tetrapod_gjd2_phase_transition.faa \
     --mode protein \
     --hdb tutorial_runs/gjd2.hdb
   ```

   Output log:

   ```text
   [squint] N=18 | mode=Protein | time=130.7 ms | L0=17034.7 nats -> L_prov=1792.7 nats (saved +15242.0 nats, 89.5%) | components=1
     Component #0 (18 seqs): cols=335 [GlobalFine=291, CladeLocal=44, Private=0] | mean_P_core=0.9973 | horizons=2 | frameshifts=0
       -> Coarse Horizon Bubble (step #17): 10x8 clades, 4 vs 19 local cols | class=Special(GPC) | Macro-PRIME=-24.39 nats | dHydro=+0.76 | dCharge=+0.20
       -> Coarse Horizon Bubble (step #17): 10x8 clades, 9 vs 12 local cols | class=Hydrophobic(AVILM) | Macro-PRIME=+7.53 nats | dHydro=+0.04 | dCharge=-0.01
   ```

   Notice the negative Macro-PRIME score (**`-24.39 nats`**) at the root merge (`10x8 clades`): SQUINT automatically detected that the 4-residue sauropsid/amphibian `QDSM` motif underwent a major compositional phase shift into a 19-residue Gly/Pro-rich (`Special(GPC)`) therian mammal loop.

### 4.3 DNA & Whole-Genome Data

**When to use `--mode dna`:** Non-coding loci (promoters, UTRs, introns), multi-ORF viral genomes with overlapping reading frames, or whole mitochondrial/viral genomes.

1. **Primate lentivirus `vif–vpu/vpx–env` locus (`lentivirus_vpx_vpu.fa`):**

   ```bash
   ./target/release/squint docs/examples/lentivirus_vpx_vpu.fa \
     --mode dna \
     -o tutorial_runs/lenti.fa \
     --hdb tutorial_runs/lenti.hdb
   ```

   Output summary:

   ```text
   [squint] N=6 | mode=Dna | time=560.3 ms | L0=13728.4 nats -> L_prov=9611.8 nats (saved +4116.6 nats, 30.0%) | components=1
     Component #0 (6 seqs): cols=3053 [GlobalFine=857, CladeLocal=1734, Private=462] | mean_P_core=0.8949 | horizons=18 | frameshifts=0
   ```

   Instead of smashing non-homologous HIV-1 `vpu` and HIV-2/SIV `vpx` into the same columns, SQUINT anchors the conserved `vif`/`env` flanks (`GlobalFine=857`) and keeps `vpu` and `vpx` in separate **`CladeLocalFine`** blocks (`1,734` columns).

2. **Fast coordinate slicing on indexed `.hdb` archives (`--region`):**

   Using 1-based inclusive sequence coordinates (`<seq_name>:<start>-<end>`), SQUINT uses the SQLite spatial index (`idx_segments_spatial`) to extract homologous slices in milliseconds — and automatically expands windows if your coordinates hit a Horizon Bubble boundary so anchors stay intact:

   ```bash
   ./target/release/squint subset tutorial_runs/lenti.hdb \
     --region AB253421.1_vpu_Human_immunodefici:1-300 \
     -o tutorial_runs/lenti_vpu_1_300.fa
   ```

   Output:

   ```text
   [squint subset] tutorial_runs/lenti.hdb -> tutorial_runs/lenti_vpu_1_300.fa (seqs=6, components=1, cols=453)
   ```

---

## 5. What to Do With Clade-Restricted Regions (`CladeLocalFine`)

### Why Clade-Restricted Regions Exist & Why Outgroups Hurt

Suppose placental mammals evolved a new 25-amino-acid pro-domain exon (as in `tetrapod_tgfb2_prodomain.faa`), or HIV-1 carries `vpu` while HIV-2 carries `vpx` (`lentivirus_vpx_vpu.fa`). Outside that clade, **there is no homologous residue**.

If you feed a flat global alignment containing all outgroups into a site-wise selection model or rate estimator, the outgroups contribute long spans of missing/gap characters across the clade-restricted locus, whereas **what you biologically want is to analyze that locus strictly on the clade (and subtree) that owns it**.

### Step 1: Discover Which Clades Own `CladeLocalFine` Blocks

First, run `squint` with `--hdb` and inspect the tree nodes:

```bash
./target/release/squint docs/examples/tetrapod_tgfb2_prodomain.faa \
  --mode protein \
  --hdb tutorial_runs/tgfb2.hdb

./target/release/squint inspect tutorial_runs/tgfb2.hdb
```

Now run this short Python 3 script (uses **only Python's built-in `sqlite3`** — zero pip installs) to list every `CladeLocalFine` block alongside its owning clade label (`N...`), taxon count, descendant leaf names, and mean column posterior:

```bash
python3 - <<'PY'
import sqlite3

conn = sqlite3.connect("tutorial_runs/tgfb2.hdb")
nodes = {r[0]: r for r in conn.execute(
    "SELECT node_id, is_leaf, label, left_node_id, right_node_id FROM tree_nodes WHERE comp_id=0"
)}

def leaves(nid):
    _, is_leaf, label, l, r = nodes[nid]
    if is_leaf:
        return [label]
    return (leaves(l) if l is not None else []) + (leaves(r) if r is not None else [])

for bid, cs, cl, owner, pcsv in conn.execute(
    "SELECT block_id, col_start, col_len, owner_node_id, fine_posteriors_csv "
    "FROM blocks WHERE comp_id=0 AND scale='CladeLocalFine' AND col_len >= 5 ORDER BY col_start"
):
    lbl = nodes[owner][2]
    taxa = leaves(owner)
    pvals = [float(x) for x in pcsv.split(",") if x]
    print(f"block={bid} cols={cs}..{cs+cl-1} (len={cl}) clade={lbl} ntax={len(taxa)} mean_P={sum(pvals)/len(pvals):.3f}")
    print("  taxa:", ", ".join(taxa))
PY
```

Verified output on `tgfb2.hdb`:

```text
block=17 cols=178..202 (len=25) clade=N12 ntax=8 mean_P=0.986
  taxa: Mus_musculus__Rodentia, Bos_taurus__Ungulata, Pteropus_vampyrus__Chiroptera, Canis_lupus__Carnivora, Loxodonta_africana__Afrotheria, Equus_caballus__Perissodactyla, Tursiops_truncatus__Cetacea, Homo_sapiens__Primates
```

`N12` is the **8-taxon placental mammal clade** owning the 25-aa pro-domain innovation (`mean_P = 0.986`)! Likewise, running the same query on `lenti.hdb` reveals two non-overlapping clades:
- **`N3`** (4 HIV-1 taxa) owning `vpu` (`CladeLocalFine` blocks `1, 7, 16, 31, 62`, `mean_P = 0.931–0.992`).
- **`N0`** (2 HIV-2/SIV taxa) owning `vpx` (`CladeLocalFine` blocks `2, 8, 20, 32, 55, 63`, `mean_P = 0.963–0.989`).

### Step 2: Extract Clade-Scoped Sub-Alignments With `squint subset --clade`

Once you know the owning clade label (`N12` for placentals, `N3` for HIV-1 `vpu`, `N0` for HIV-2/SIV `vpx`), extract a clean alignment containing **only that clade** — with all empty outgroup-only columns automatically dropped:

```bash
# Placental-only alignment (keeps GlobalFine core + placental-specific CladeLocalFine exon)
./target/release/squint subset tutorial_runs/tgfb2.hdb --clade N12 -o tutorial_runs/tgfb2_placental.fa

# Strictly universal columns across those 8 placentals (for background tree inference)
./target/release/squint subset tutorial_runs/tgfb2.hdb --clade N12 --scale global-core -o tutorial_runs/tgfb2_placental_core.fa

# HIV-1 vpu-clade DNA alignment (4 taxa x 2,037 nt) vs HIV-2/SIV vpx-clade (2 taxa x 1,873 nt)
./target/release/squint subset tutorial_runs/lenti.hdb --clade N3 -o tutorial_runs/lenti_vpu_clade.fa
./target/release/squint subset tutorial_runs/lenti.hdb --clade N0 -o tutorial_runs/lenti_vpx_clade.fa
```

Verified outputs:

```text
[squint subset] tutorial_runs/tgfb2.hdb -> tutorial_runs/tgfb2_placental.fa (seqs=8, components=1, cols=442)
[squint subset] tutorial_runs/tgfb2.hdb -> tutorial_runs/tgfb2_placental_core.fa (seqs=8, components=1, cols=411)
[squint subset] tutorial_runs/lenti.hdb -> tutorial_runs/lenti_vpu_clade.fa (seqs=4, components=1, cols=2037)
[squint subset] tutorial_runs/lenti.hdb -> tutorial_runs/lenti_vpx_clade.fa (seqs=2, components=1, cols=1873)
```

You can also target any arbitrary subset of taxa with `--taxa taxonA,taxonB,...` or export as `.hnex` (`-o sub.hnex`) to preserve the pruned clade guide tree inside `BEGIN TREES;`!

---

## 6. What to Do With Anchored Horizon Bubbles (`HorizonBubbleReport`)

### Why Bubbles Are Not "Junk"

When sequences cross the homology horizon locally (hypervariable viral loops, mucin/IDR condensates, mitochondrial D-loops), column-by-column alignment is statistically undefinable ($P_{\text{fine}} \le 0.50$). Rather than inventing fake site homologies, SQUINT:

1. **Pins the exact start and end coordinates** of each bubble across every sequence in the left and right clades at the tree merge where positional alignment dissolved.
2. **Scores the bubble macroscopically** (`Macro-PRIME` in nats, dominant biophysical class, $\Delta$ hydropathy, $\Delta$ net charge).
3. **Stores the intact, gap-free native subsequence intervals** (`local_seq_idx:start:len`) inside `.hdb` (`horizon_bubbles`), `.hnex` (`BUBBLE`), and `-j ledger.json`.

### Step-by-Step: Extract Intact Bubble Sequences & Compute Traits From `.hdb`

Each interval in `horizon_bubbles.left_intervals_str` and `right_intervals_str` has the format `local_seq_idx:start:len` in **token units** (`1 token = 1 aa` in protein mode, `1 nt` in DNA mode, or `3 nt = 1 codon` in codon mode — so always multiply `start` and `len` by `step = 3 if mode == "codon" else 1` when slicing `sequences.raw_seq`).

Run this verified Python 3 script to extract the intact sequences for Bubble #0 in `gjd2.hdb` (the tetrapod `QDSM` $\to$ 19-aa Gly-rich loop transition) into both FASTA (`gjd2_bubble0.fa`) and summary CSV (`gjd2_bubbles.csv`):

```bash
python3 - <<'PY'
import csv, sqlite3

conn = sqlite3.connect("tutorial_runs/gjd2.hdb")
meta = dict(conn.execute("SELECT key, val FROM meta").fetchall())
step = 3 if meta["mode"] == "codon" else 1

seqs = {
    (comp_id, loc_idx): (name, raw_seq)
    for comp_id, loc_idx, name, raw_seq in conn.execute(
        "SELECT comp_id, local_seq_idx, name, raw_seq FROM sequences"
    )
}

rows = []
with open("tutorial_runs/gjd2_bubble0.fa", "w") as fa:
    for cid, bidx, bcls, gain, liv_s, riv_s in conn.execute(
        "SELECT comp_id, bubble_idx, dominant_biophys_class, macro_biophys_gain_nats, "
        "left_intervals_str, right_intervals_str "
        "FROM horizon_bubbles WHERE comp_id=0 AND bubble_idx=0"
    ):
        for side, ivs_s in [("left", liv_s), ("right", riv_s)]:
            if not ivs_s:
                continue
            for tok in ivs_s.split(","):
                loc_idx, st, ln = (int(x) for x in tok.split(":"))
                name, raw = seqs[(cid, loc_idx)]
                sub = raw[st * step : (st + ln) * step]
                if not sub:
                    continue
                fa.write(f">{name}|comp={cid}|bubble={bidx}|side={side}|pos={st+1}..{st+ln}|class={bcls}\n{sub}\n")
                gpc_frac = sum(c in "GPC" for c in sub) / max(1, len(sub))
                net_chg = sum(1 for c in sub if c in "KR") - sum(1 for c in sub if c in "DE")
                rows.append((cid, bidx, side, name, len(sub) // step, round(gpc_frac, 3), net_chg, bcls, round(gain, 2)))

with open("tutorial_runs/gjd2_bubbles.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["comp_id", "bubble_idx", "side", "taxon", "token_len", "gpc_frac", "net_charge", "dom_class", "macro_prime_nats"])
    w.writerows(rows)

for r in rows[:3] + rows[10:13]:
    print(r)
PY
```

Verified output:

```text
(0, 0, 'left', 'Gallus_gallus__Aves', 4, 0.0, -1, 'Special(GPC)', -24.39)
(0, 0, 'left', 'Struthio_camelus__Aves', 4, 0.0, -1, 'Special(GPC)', -24.39)
(0, 0, 'left', 'Taeniopygia_guttata__Aves', 4, 0.0, -1, 'Special(GPC)', -24.39)
(0, 0, 'right', 'Homo_sapiens__Primates', 19, 0.737, -1, 'Special(GPC)', -24.39)
(0, 0, 'right', 'Mus_musculus__Rodentia', 19, 0.632, -1, 'Special(GPC)', -24.39)
(0, 0, 'right', 'Bos_taurus__Ungulata', 19, 0.737, -1, 'Special(GPC)', -24.39)
```

And inside `tutorial_runs/gjd2_bubble0.fa`:

```text
>Gallus_gallus__Aves|comp=0|bubble=0|side=left|pos=120..123|class=Special(GPC)
QDSM
...
>Homo_sapiens__Primates|comp=0|bubble=0|side=right|pos=120..138|class=Special(GPC)
PPESIGGPGGTGGGGSGGG
```

Once extracted with zero alignment distortion, you can feed bubble sequences into:
- **Length / indel dynamics & biophysical trait evolution** (net charge, Kyte–Doolittle hydropathy, aromatic sticker spacing, N-linked `N-X-[ST]` glycan sequon counts) along the component tree (`tree_nodes` / `newick_tree`);
- **Alignment-free grammar & phase-separation models** (ESM/ProtT5 embeddings, PLAAC/catGRANULE disorder scores, $k$-mer / sticker-spacer statistics);
- **Phylogenetic comparative tests** (Phylogenetic ANOVA / Brownian vs. OU shift tests across `left` vs `right` daughter clades at `split_node_id`).

*(Prefer JSON over SQLite? Every `-j ledger.json` exposes `ledger["components"][c]["horizon_bubbles"]` directly as JSON objects with `left_intervals`, `right_intervals`, `dominant_biophys_class`, `macro_biophys_gain_nats`, `delta_hydropathy`, and `delta_charge`, alongside `unaligned_seqs`.)*

### Scale-Aware Ancestral Sequences & Profiles (`squint ancestors`)

Because SQUINT separates universal cores, clade-restricted modules (`CladeLocalFine`), and unaligned Horizon Bubbles inside every hierarchical archive, **ancestral state reconstruction (ASR) respects the exact same horizon boundaries**:

- Inside **positional cores**, SQUINT runs marginal **Inside–Outside** empirical Bayes ASR (`4`-rate discretized $\Gamma$ under JTT/K2P or the telescoping 61-state codon generator with ML branch lengths & global $\omega$, plus optional external topology via `--tree fixed.nwk`).
- Outside a **`CladeLocalFine`** module's owning clade (`owner_node_id`), ancestors cleanly abstain (`-`) rather than inventing ancestral residues in lineages where the module was gained later.
- Inside **Horizon Bubbles**, where positional homology is unidentifiable, SQUINT outputs **non-positional ancestral compositional profiles** (mean length, Kyte–Doolittle hydropathy, net charge, dominant biophysical class, and $\Delta$-nats gain across each split).

```bash
# 1. Reconstruct ancestors inline during alignment
./target/release/squint docs/examples/cd2_homolog.fa --mode codon \
  --ancestors \
  --anc-fasta tutorial_runs/cd2.anc.fa \
  --anc-profiles tutorial_runs/cd2.anc.tsv \
  -j tutorial_runs/cd2.anc.json

# 2. Or reconstruct from any saved .hdb / .hnex archive (optionally pinned to a fixed Newick tree)
./target/release/squint ancestors tutorial_runs/cd2.hdb \
  -o tutorial_runs/cd2.anc.fa \
  --profiles tutorial_runs/cd2.anc.tsv \
  --tree my_species_tree.nwk
```

Validated against published experimental evolution benchmarks (`benchmarks/run_experimental_asr_benchmark.py`, `benchmarks/experimental_asr_summary.json`), this yields **97.3–97.6%** protein/codon accuracy on Randall et al. (2016) ancestral `dsRed` libraries (with **98.4–99.1%** 95% credible-set coverage), **99.93%** on Sanson et al. (2002) yeast alcohol dehydrogenase DNA (15/15 nodes), and **98.9–99.45%** on Hillis et al. (1994) T7 experimental bacteriophage evolution.

---

## 7. Proteome-Scale Streaming Search & CDS Rescue (`squint index` / `squint search`)

For genome annotation backfill and transcriptome rescue across `~20,000` guides without writing raw assembled contigs to disk, build a binary `.sqi` dual-alphabet (`nt` + 3-frame biophysical `aa6`) index once with `squint index` and stream compressed FASTA into `squint search`:

```bash
# 1. Index intact sister guides once (~2s)
./target/release/squint index sister_guides.fa -o guides.sqi -T 8

# 2. Stream Logan contigs directly from curl | zstd -dc, rescue defective N-gaps, and emit hits
curl -sS --retry 3 https://s3.amazonaws.com/logan-pub/c/SRR10338508/SRR10338508.contigs.fa.zst \
  | zstd -dc \
  | ./target/release/squint search guides.sqi - \
      --min-ka 5.0 --min-len 120 -T 4 \
      --splice-targets defective_targets.fa \
      --out-patched rescued_targets.fa \
      -o hits.tsv -j hits.jsonl
```

Key capabilities built into `squint search`:
- **`OrthoQ` Paralog Competition (`--min-margin`, `--top-k`):** Competes runner-up genes in Phase A and flags ambiguous gene-conversion tracts as `paralog_ambiguous`.
- **Self-Anchor & Contamination Screening (`--self-anchor`, `--contam-db`):** Distinguishes bona fide target rescues (`rescued_anchored`) from mis-mapped paralogs (`rescued_rejected_self_mismatch`) and foreign contaminants (`contam_rejected`).
- **Coordinate-Preserving CDS Splicing (`--splice-targets`, `--out-patched`, `--merge-all-contigs`):** Patches internal `N`-runs (two-sided bridging and tip-trimmed one-sided partial fills) or absent CDSs while enforcing `len % 3 == 0`, strict non-`N` gain, and zero new internal stops.
- **Locus Adjudication:** Classify suspected genomic frameshifts (`--adjudicate-frameshifts`) and horizon bubbles (`--adjudicate-bubbles`) in one pass.

See [`SEARCH.md`](SEARCH.md) for all flags, JSONL schemas, output tier definitions, and benchmark validation.

---

## 8. Using the Browser WebAssembly Workbench

Everything in this tutorial runs natively inside your browser with zero installation at **[https://veg.github.io/squint/](https://veg.github.io/squint/)**:

1. **Launch & Load Data (`⌂ Start`):** Click **⚡ Full Auto Pipeline →** on any curated cohort (CD2 Codon, Kringle Frameshift, Cross-Kingdom Decoy, Vertebrate FUS, GJD2 Phase Transition, TGFB2 Pro-Domain, Lentivirus `vpu`/`vpx`, or whole-genome `.hnex` atlases), upload a local FASTA/NEXUS/PHYLIP/`.hnex` file, paste raw text, or stream via NCBI/ENA/GitHub URL.
2. **Stage 0 (`QA`):** Inspect sequence lengths, reading-frame stops, reverse-strand detection, and the $M_0$ Fixed-Share complexity baseline.
3. **Stage 1 (`Components`):** See disconnected components ($K \ge 1$), pairwise MDL compression gains, frameshift surgery events, and the interactive guide tree. Click any internal node to inspect descendant taxa and bubbles merged at that step.
4. **Stage 2 (`Alignment`):** Pan across the multi-scale alignment canvas color-coded by provenance (`GlobalFine`, `CladeLocalFine`, `LineagePrivate`), toggle column filters (`all` vs `global-core`), inspect per-column posteriors $P_{\text{core}}$, and browse the **Horizon Bubbles** inspector.
5. **Stage 3 (`Dossier`):** Run the **Surgical Subsetter** directly in WASM (filter by component, clade node, taxon list, coordinate window, or `--scale global-core`) and **Scale-Aware Ancestral Sequences & Profiles** (click **▶ Reconstruct Ancestors (WASM)** to inspect internal-node MAP sequences, uncertain site posteriors, and Horizon Bubble ancestral profiles, and download `.anc.fa`, `.state.tsv`, or `.anc.json`), plus standalone HTML dossiers.

---

## 9. Command Cheat Sheet

| Task | Command |
| :--- | :--- |
| **Flat FASTA alignment** | `squint input.fa --mode codon\|protein\|dna\|auto -o out.fa` |
| **Align + save indexed archive + JSON** | `squint input.fa --mode codon -o out.fa --hdb out.hdb --hnex out.hnex -j out.json` |
| **Build proteome search index** | `squint index targets.fa -o db.sqi [-T threads]` |
| **Stream contigs & patch defective CDS** | `zstd -dc reads.fa.zst \| squint search db.sqi - --min-ka 5.0 --min-len 120 --splice-targets def.fa --out-patched patched.fa -o hits.tsv` |
| **Inspect components, clades & bubbles** | `squint inspect out.hdb` |
| **Extract gap-clean universal core** | `squint subset out.hdb --scale global-core -o core.fa` |
| **Isolate one homology component ($K>1$)** | `squint subset out.hdb --component 0 -o comp0.fa` |
| **Extract clade-restricted locus (`CladeLocalFine`)** | `squint subset out.hdb --clade N12 -o clade_N12.fa` |
| **Slice 1-based genomic coordinates** | `squint subset out.hdb --region SeqID:1-300 -o locus.fa` |
| **Filter by explicit taxa list** | `squint subset out.hdb --taxa TaxonA,TaxonB,TaxonC -o sub.fa` |
| **Convert losslessly between formats** | `squint convert out.hnex -o out.hdb` (or `-o out.fa`) |
| **Reconstruct ancestors & bubble profiles** | `squint ancestors out.hdb -o out.anc.fa --profiles out.anc.tsv [--tree fixed.nwk]` |
