use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::{Arc, RwLock};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
#[cfg(target_arch = "wasm32")]
use crate::wasm_rayon_shim::*;
use serde::{Deserialize, Serialize};

use crate::alphabet::{
    byte_to_aa_mask, byte_to_nt_mask, count_internal_stops_nt,
    is_unambiguous_stop_triplet_bytes, reverse_complement_nt, translate_frame_aa, EncodedSeq,
    GeneticCode, RawSeq, SeqMode, AA_TO_BIOPHYS,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::alphabet::{detect_seq_mode, parse_sequences_str};
use crate::ancestors::{reconstruct_ancestors, AncestorsOptions};
use crate::hybrid::{
    evaluate_hybrid_pair_homology_for_search, evaluate_hybrid_pair_homology_with_cache,
    populate_hybrid_pair_posteriors_for_search, HybridTargetCache,
};
use crate::storage::HierarchicalArchive;
#[cfg(not(target_arch = "wasm32"))]
use crate::storage::read_archive_auto;
use crate::transducer::{
    attempt_frameshift_repair, build_anchor_corridor, build_corridor_from_seed_hints_prepared,
    build_ngap_aware_corridor, evaluate_pair_homology_for_search,
    evaluate_pair_homology_prepared_with_corridor, get_global_regime_tables,
    populate_pair_posteriors_for_search, CorridorBounds, FrameshiftEvent, PairForwardState,
    PairHomologyResult, PreparedSeq,
};

pub const SQI_MAGIC: &[u8; 8] = b"SQI1\x00\x00\x00\x01";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeedMode {
    Auto,
    Nt,
    Aa6,
    Both,
}

impl SeedMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "nt" | "dna" => Ok(Self::Nt),
            "aa6" | "aa" | "protein" | "biophys" => Ok(Self::Aa6),
            "both" | "dual" => Ok(Self::Both),
            other => Err(format!("Unknown --seed-mode '{other}': expected auto|nt|aa6|both")),
        }
    }

    fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Nt => 1,
            Self::Aa6 => 2,
            Self::Both => 3,
        }
    }

    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Auto),
            1 => Ok(Self::Nt),
            2 => Ok(Self::Aa6),
            3 => Ok(Self::Both),
            _ => Err(format!("Invalid SeedMode byte {v} in .sqi header")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrandMode {
    Both,
    Plus,
    Minus,
}

impl StrandMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "both" => Ok(Self::Both),
            "plus" | "+" | "fwd" | "forward" => Ok(Self::Plus),
            "minus" | "-" | "rev" | "rc" => Ok(Self::Minus),
            other => Err(format!("Unknown --strand '{other}': expected both|plus|minus")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HdbTargetPolicy {
    Auto,
    Ancestral,
    Representative,
}

impl HdbTargetPolicy {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ancestral" | "anc" => Ok(Self::Ancestral),
            "representative" | "rep" => Ok(Self::Representative),
            other => Err(format!(
                "Unknown --hdb-target '{other}': expected auto|ancestral|representative"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RescueTier {
    RescuedAnchored,
    RescuedGuideOnly,
    RescuedRejectedSelfMismatch,
    ParalogAmbiguous,
    ContamRejected,
    InternalStopRejected,
    Hit,
}

impl RescueTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RescuedAnchored => "rescued_anchored",
            Self::RescuedGuideOnly => "rescued_guide_only",
            Self::RescuedRejectedSelfMismatch => "rescued_rejected_self_mismatch",
            Self::ParalogAmbiguous => "paralog_ambiguous",
            Self::ContamRejected => "contam_rejected",
            Self::InternalStopRejected => "internal_stop_rejected",
            Self::Hit => "hit",
        }
    }

    pub fn is_clean_rescue(self) -> bool {
        matches!(self, Self::RescuedAnchored | Self::RescuedGuideOnly | Self::Hit)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum PatchAction {
    AddedAbsentCds,
    ReplacedFullOrf,
    SplicedNgapInplace,
    SkippedNoGain,
    SkippedRejected,
}

impl PatchAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AddedAbsentCds => "ADDED_ABSENT_CDS",
            Self::ReplacedFullOrf => "REPLACED_FULL_ORF",
            Self::SplicedNgapInplace => "SPLICED_NGAP_INPLACE",
            Self::SkippedNoGain => "SKIPPED_NO_GAIN",
            Self::SkippedRejected => "SKIPPED_REJECTED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FrameshiftVerdict {
    AssemblyOrTogaArtifact,
    ConfirmedExpressedFrameshift,
    IntactNoFrameshift,
    Uncovered,
}

impl FrameshiftVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AssemblyOrTogaArtifact => "ASSEMBLY_OR_TOGA_ARTIFACT",
            Self::ConfirmedExpressedFrameshift => "CONFIRMED_EXPRESSED_FRAMESHIFT",
            Self::IntactNoFrameshift => "INTACT_NO_FRAMESHIFT",
            Self::Uncovered => "UNCOVERED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BubbleVerdict {
    ValidatedCladeExon,
    ProjectionArtifact,
    SpliceSkipOrIsoform,
    Indeterminate,
}

impl BubbleVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ValidatedCladeExon => "VALIDATED_CLADE_EXON",
            Self::ProjectionArtifact => "PROJECTION_ARTIFACT",
            Self::SpliceSkipOrIsoform => "SPLICE_SKIP_OR_ISOFORM",
            Self::Indeterminate => "INDETERMINATE",
        }
    }
}

#[derive(Debug, Clone)]
pub struct IndexOptions {
    pub mode: SeqMode,
    pub seed_mode: SeedMode,
    pub k: usize,
    pub w: usize,
    pub aa_k: usize,
    pub aa_w: usize,
    pub max_occ: usize,
    pub hdb_target: HdbTargetPolicy,
    pub mito_tga_trp: bool,
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self {
            mode: SeqMode::Hybrid,
            seed_mode: SeedMode::Both,
            k: 15,
            w: 10,
            aa_k: 10,
            aa_w: 5,
            max_occ: 0,
            hdb_target: HdbTargetPolicy::Auto,
            mito_tga_trp: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub mode: Option<SeqMode>,
    pub seed_mode: SeedMode,
    pub strand: StrandMode,
    pub min_ka: f64,
    pub min_len: usize,
    pub min_mdl: f64,
    pub min_margin: f64,
    pub max_candidates: usize,
    pub top_k: usize,
    pub flank_bp: usize,
    pub mito_tga_trp: bool,
    pub batch_size: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            mode: None,
            seed_mode: SeedMode::Auto,
            strand: StrandMode::Both,
            min_ka: 0.0,
            min_len: 0,
            min_mdl: 10.0,
            min_margin: 10.0,
            max_candidates: 4,
            top_k: 1,
            flank_bp: 180,
            mito_tga_trp: false,
            batch_size: 2048,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerUpInfo {
    pub target_id: String,
    pub mdl_gain_nats: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrfExtractionInfo {
    pub start_nt: usize,
    pub end_nt: usize,
    pub len_nt: usize,
    pub internal_stops: usize,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub seq_nt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfAnchorInfo {
    pub compared_nt: usize,
    pub identity: Option<f64>,
    pub n_bases_filled: usize,
    pub est_t_primary: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frameshift_verdict: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContamCheckInfo {
    pub tested: bool,
    pub contam_id: Option<String>,
    pub contam_mdl_nats: Option<f64>,
    pub contam_est_t_primary: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHitRecord {
    pub query_id: String,
    pub query_len_nt: usize,
    pub ka: Option<f64>,
    pub strand: char,
    pub target_id: String,
    pub target_len_nt: usize,
    pub q_window: [usize; 2],
    pub t_span: [usize; 2],
    pub mdl_gain_nats: f64,
    pub homology_posterior: f64,
    pub runner_up: Option<RunnerUpInfo>,
    pub mdl_margin_nats: f64,
    pub ortho_q: u8,
    pub est_t_primary: f64,
    pub est_t_syn: Option<f64>,
    pub orf: OrfExtractionInfo,
    pub frameshifts: Vec<FrameshiftEvent>,
    pub self_anchor: SelfAnchorInfo,
    pub contam_check: ContamCheckInfo,
    pub tier: RescueTier,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch_action: Option<String>,
}

impl SearchHitRecord {
    pub fn tsv_header() -> &'static str {
        "query_id\tquery_len_nt\tka\tstrand\ttarget_id\ttarget_len_nt\tq_start\tq_end\tt_start\tt_end\tmdl_gain_nats\trunner_up_id\tmdl_margin_nats\tortho_q\test_t_primary\test_t_syn\torf_len_nt\tinternal_stops\tframeshifts\tself_non_n_compared\tself_non_n_identity\ttier"
    }

    pub fn to_tsv_line(&self) -> String {
        let ka_s = match self.ka {
            Some(v) => format!("{v:.2}"),
            None => "NA".to_string(),
        };
        let ru_s = self
            .runner_up
            .as_ref()
            .map(|r| r.target_id.as_str())
            .unwrap_or("NA");
        let tsyn_s = match self.est_t_syn {
            Some(v) => format!("{v:.4}"),
            None => "NA".to_string(),
        };
        let fs_s = if self.frameshifts.is_empty() {
            "none".to_string()
        } else {
            self.frameshifts
                .iter()
                .map(|ev| format!("{}:{}:{:.2}", ev.nt_pos, ev.phase_shift, ev.mdl_gain_nats))
                .collect::<Vec<_>>()
                .join(",")
        };
        let sid_s = match self.self_anchor.identity {
            Some(v) => format!("{v:.4}"),
            None => "NA".to_string(),
        };
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{}\t{:.2}\t{}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.query_id,
            self.query_len_nt,
            ka_s,
            self.strand,
            self.target_id,
            self.target_len_nt,
            self.q_window[0],
            self.q_window[1],
            self.t_span[0],
            self.t_span[1],
            self.mdl_gain_nats,
            ru_s,
            self.mdl_margin_nats,
            self.ortho_q,
            self.est_t_primary,
            tsyn_s,
            self.orf.len_nt,
            self.orf.internal_stops,
            fs_s,
            self.self_anchor.compared_nt,
            sid_s,
            self.tier.as_str(),
        )
    }

    pub fn to_orf_fasta_record(&self) -> Option<String> {
        if self.orf.seq_nt.is_empty() {
            return None;
        }
        let ka_s = match self.ka {
            Some(v) => format!("{v:.2}"),
            None => "NA".to_string(),
        };
        let sid_s = match self.self_anchor.identity {
            Some(v) => format!("{v:.4}"),
            None => "NA".to_string(),
        };
        Some(format!(
            ">{} query={} strand={} ka={} mdl={:.2} margin={:.2} ortho_q={} tier={} self_id={} orf_nt={}\n{}\n",
            self.target_id,
            self.query_id,
            self.strand,
            ka_s,
            self.mdl_gain_nats,
            self.mdl_margin_nats,
            self.ortho_q,
            self.tier.as_str(),
            sid_s,
            self.orf.len_nt,
            self.orf.seq_nt,
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonBubbleSpec {
    pub gene_id: String,
    pub bubble_idx: usize,
    pub self_bubble_seq: String,
    pub other_bubble_seq: String,
    #[serde(default)]
    pub left_flank_seq: Option<String>,
    #[serde(default)]
    pub right_flank_seq: Option<String>,
    #[serde(default)]
    pub target_bubble_start_nt: Option<usize>,
    #[serde(default)]
    pub target_bubble_end_nt: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonBubbleAdjudication {
    pub gene_id: String,
    pub bubble_idx: usize,
    pub query_id: String,
    pub mdl_self_nats: f64,
    pub mdl_other_nats: f64,
    pub delta_self_minus_other_nats: f64,
    pub left_flank_posterior: f64,
    pub right_flank_posterior: f64,
    pub query_bubble_len_nt: usize,
    pub verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameshiftLocusSpec {
    pub gene_id: String,
    pub nt_pos: usize,
    #[serde(default)]
    pub phase_shift: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameshiftAdjudicationRecord {
    pub gene_id: String,
    pub query_id: String,
    pub locus_nt_pos: usize,
    pub orf_internal_stops: usize,
    pub orf_vs_guide_frameshifts: usize,
    pub orf_vs_self_compensating_shift: Option<u8>,
    pub orf_vs_self_fs_mdl_nats: f64,
    pub verdict: FrameshiftVerdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchedSequenceResult {
    pub target_id: String,
    pub action: PatchAction,
    pub orig_len_nt: usize,
    pub patched_len_nt: usize,
    pub orig_non_n: usize,
    pub patched_non_n: usize,
    pub internal_stops: usize,
    pub patched_seq: String,
    pub source_query_id: Option<String>,
}

// -----------------------------------------------------------------------------
// Bijective 64-bit SplitMix Hash & Fast 2-bit / Biophysical Minimizer Extraction
// -----------------------------------------------------------------------------

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn nt_2bit_unambig(b: u8) -> Option<u8> {
    match b.to_ascii_uppercase() {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' | b'U' => Some(3),
        _ => None,
    }
}

/// Extract canonical `(hash_key, start_pos, parity)` nucleotide minimizers over `(k, w)`.
/// `hash_key = splitmix64(canon_kmer)` is strictly bijective on `u64` (zero hash collisions)
/// and uniformly distributed across top-16-bit buckets.
pub fn extract_nt_minimizers(seq: &[u8], k: usize, w: usize, out: &mut Vec<(u64, u32, u8)>) {
    out.clear();
    let k = k.clamp(5, 31);
    let w = w.max(1);
    if seq.len() < k {
        return;
    }
    let mask: u64 = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let rc_shift = 2 * (k - 1);

    // Collect valid k-mers `(hash, start_pos, parity)`
    let mut kmers: Vec<(u64, u32, u8)> = Vec::with_capacity(seq.len().saturating_sub(k) + 1);
    let mut fwd: u64 = 0;
    let mut rc: u64 = 0;
    let mut run = 0usize;
    for (idx, &b) in seq.iter().enumerate() {
        if let Some(v) = nt_2bit_unambig(b) {
            let v64 = v as u64;
            let comp64 = (3 - v) as u64;
            fwd = ((fwd << 2) | v64) & mask;
            rc = (rc >> 2) | (comp64 << rc_shift);
            run += 1;
            if run >= k {
                let start = (idx + 1 - k) as u32;
                let (canon, parity) = if fwd <= rc { (fwd, 0u8) } else { (rc, 1u8) };
                kmers.push((splitmix64(canon), start, parity));
            }
        } else {
            fwd = 0;
            rc = 0;
            run = 0;
        }
    }
    if kmers.is_empty() {
        return;
    }
    if kmers.len() <= w {
        if let Some(&best) = kmers.iter().min_by_key(|x| x.0) {
            out.push(best);
        }
        return;
    }
    let mut last_pos = u32::MAX;
    let mut last_hash = u64::MAX;
    for win in kmers.windows(w) {
        let mut best = win[0];
        for &cand in &win[1..] {
            if cand.0 <= best.0 {
                best = cand;
            }
        }
        if best.1 != last_pos || best.0 != last_hash {
            out.push(best);
            last_pos = best.1;
            last_hash = best.0;
        }
    }
}

/// Balanced 8-class physicochemical Dayhoff grouping (`3` bits/residue, `8^10 = 1.07B` keyspace):
/// `0: Small Hydrophobic (A, V)`, `1: Bulky Aliphatic (I, L, M)`, `2: Aromatic (F, Y, W)`,
/// `3: Hydroxyl Polar (S, T)`, `4: Amide Polar (N, Q)`, `5: Basic (K, R, H)`,
/// `6: Acidic (D, E)`, `7: Structural/Special (G, P, C)`.
/// Derived by subdividing SQUINT's 6 biophysical classes (`AA_TO_BIOPHYS`) so no single class
/// exceeds ~17% background frequency while preserving 100% of conservative amino-acid swaps!
const AA_TO_SEED8: [u8; 20] = [
    0, // A -> Small Hydrophobic
    7, // C -> Special
    6, // D -> Acidic
    6, // E -> Acidic
    2, // F -> Aromatic
    7, // G -> Special
    5, // H -> Basic
    1, // I -> Bulky Aliphatic
    5, // K -> Basic
    1, // L -> Bulky Aliphatic
    1, // M -> Bulky Aliphatic
    4, // N -> Amide Polar
    7, // P -> Special
    4, // Q -> Amide Polar
    5, // R -> Basic
    3, // S -> Hydroxyl Polar
    3, // T -> Hydroxyl Polar
    0, // V -> Small Hydrophobic
    2, // W -> Aromatic
    2, // Y -> Aromatic
];

/// Reject low-complexity homopolymer/simple-repeat 3-bit k-mers where one class occupies >= 70% of residues.
#[inline]
fn is_informative_3bit_kmer(mut key: u64, aa_k: usize) -> bool {
    let _ = AA_TO_BIOPHYS;
    let mut counts = [0u8; 8];
    let max_allowed = ((aa_k * 7 + 9) / 10).max(3) as u8;
    for _ in 0..aa_k {
        let c = (key & 7) as usize;
        counts[c] += 1;
        if counts[c] >= max_allowed {
            return false;
        }
        key >>= 3;
    }
    true
}

/// Extract physicochemical 8-class (`3` bits/residue) minimizers `(hash_key, aa_pos)`
/// from an amino-acid index slice (`0..20` valid AA, `>= 20` stop/ambiguous breaks k-mer).
pub fn extract_biophys_minimizers_from_aa(
    aa_seq: &[u8],
    aa_k: usize,
    aa_w: usize,
    out: &mut Vec<(u64, u32)>,
) {
    out.clear();
    let aa_k = aa_k.clamp(4, 20);
    let aa_w = aa_w.max(1);
    if aa_seq.len() < aa_k {
        return;
    }
    let mask: u64 = (1u64 << (3 * aa_k)) - 1;
    let mut kmers: Vec<(u64, u32)> = Vec::with_capacity(aa_seq.len().saturating_sub(aa_k) + 1);
    let mut key: u64 = 0;
    let mut run = 0usize;
    for (idx, &aa) in aa_seq.iter().enumerate() {
        if (aa as usize) < 20 {
            let cls = AA_TO_SEED8[aa as usize] as u64;
            key = ((key << 3) | cls) & mask;
            run += 1;
            if run >= aa_k && is_informative_3bit_kmer(key, aa_k) {
                let start = (idx + 1 - aa_k) as u32;
                kmers.push((splitmix64(key ^ 0x55aa_55aa_55aa_55aa), start));
            }
        } else {
            key = 0;
            run = 0;
        }
    }
    if kmers.is_empty() {
        return;
    }
    if kmers.len() <= aa_w {
        if let Some(&best) = kmers.iter().min_by_key(|x| x.0) {
            out.push(best);
        }
        return;
    }
    let mut last_pos = u32::MAX;
    let mut last_hash = u64::MAX;
    for win in kmers.windows(aa_w) {
        let mut best = win[0];
        for &cand in &win[1..] {
            if cand.0 <= best.0 {
                best = cand;
            }
        }
        if best.1 != last_pos || best.0 != last_hash {
            out.push(best);
            last_pos = best.1;
            last_hash = best.0;
        }
    }
}

/// Build a 64-entry direct lookup table mapping 6-bit sense triplets (`0..64`) to 8-class code
/// `0..8` (or `255` for stop codons).
fn build_triplet64_to_biophys(gc: &GeneticCode) -> [u8; 64] {
    let mut lut = [255u8; 64];
    for t in 0..64usize {
        if let Some(s) = gc.triplet_to_sense[t] {
            let aa = gc.sense_to_aa[s as usize] as usize;
            lut[t] = AA_TO_SEED8[aa];
        }
    }
    lut
}

/// Zero-intermediate-string 3-frame biophysical minimizer extraction on an oriented nucleotide slice.
/// Appends `(hash_key, oriented_nt_pos)` across frames `0, 1, 2`.
fn extract_3frame_biophys_minimizers_nt(
    oriented_nt: &[u8],
    lut64: &[u8; 64],
    aa_k: usize,
    aa_w: usize,
    out: &mut Vec<(u64, u32)>,
) {
    let aa_k = aa_k.clamp(4, 20);
    let aa_w = aa_w.max(1);
    if oriented_nt.len() < 3 * aa_k {
        return;
    }
    let mask: u64 = (1u64 << (3 * aa_k)) - 1;
    let mut f_key = [0u64; 3];
    let mut f_run = [0usize; 3];
    let mut trip: usize = 0;
    let mut nt_run = 0usize;

    if aa_w <= 16 {
        let mut ring = [[(0u64, 0u32); 16]; 3];
        let mut rpos = [0usize; 3];
        let mut rcnt = [0usize; 3];
        let mut last_out = [(u64::MAX, u32::MAX); 3];

        for (idx, &b) in oriented_nt.iter().enumerate() {
            if let Some(v) = nt_2bit_unambig(b) {
                trip = ((trip << 2) | (v as usize)) & 63;
                nt_run += 1;
                if nt_run >= 3 {
                    let cod_start = idx - 2;
                    let f = cod_start % 3;
                    let cls = lut64[trip];
                    if cls < 8 {
                        f_key[f] = ((f_key[f] << 3) | (cls as u64)) & mask;
                        f_run[f] += 1;
                        if f_run[f] >= aa_k && is_informative_3bit_kmer(f_key[f], aa_k) {
                            let kmer_nt_start = (cod_start + 3 - 3 * aa_k) as u32;
                            let h = splitmix64(f_key[f] ^ 0x55aa_55aa_55aa_55aa);
                            ring[f][rpos[f]] = (h, kmer_nt_start);
                            rpos[f] = (rpos[f] + 1) % aa_w;
                            rcnt[f] += 1;
                            if rcnt[f] >= aa_w {
                                let base = rpos[f];
                                let mut best = ring[f][base];
                                for off in 1..aa_w {
                                    let cand = ring[f][(base + off) % aa_w];
                                    if cand.0 <= best.0 {
                                        best = cand;
                                    }
                                }
                                if best.1 != last_out[f].1 || best.0 != last_out[f].0 {
                                    out.push(best);
                                    last_out[f] = best;
                                }
                            }
                        }
                    } else {
                        f_key[f] = 0;
                        f_run[f] = 0;
                    }
                }
            } else {
                trip = 0;
                nt_run = 0;
                f_key = [0; 3];
                f_run = [0; 3];
            }
        }
        for f in 0..3 {
            if rcnt[f] > 0 && rcnt[f] < aa_w {
                let mut best = ring[f][0];
                for &cand in &ring[f][1..rcnt[f]] {
                    if cand.0 < best.0 {
                        best = cand;
                    }
                }
                out.push(best);
            }
        }
        return;
    }

    let est_cap = (oriented_nt.len() / 3).saturating_add(1);
    let mut frame_kmers: [Vec<(u64, u32)>; 3] = [
        Vec::with_capacity(est_cap),
        Vec::with_capacity(est_cap),
        Vec::with_capacity(est_cap),
    ];

    for (idx, &b) in oriented_nt.iter().enumerate() {
        if let Some(v) = nt_2bit_unambig(b) {
            trip = ((trip << 2) | (v as usize)) & 63;
            nt_run += 1;
            if nt_run >= 3 {
                let cod_start = idx - 2;
                let f = cod_start % 3;
                let cls = lut64[trip];
                if cls < 8 {
                    f_key[f] = ((f_key[f] << 3) | (cls as u64)) & mask;
                    f_run[f] += 1;
                    if f_run[f] >= aa_k && is_informative_3bit_kmer(f_key[f], aa_k) {
                        let kmer_nt_start = (cod_start + 3 - 3 * aa_k) as u32;
                        let h = splitmix64(f_key[f] ^ 0x55aa_55aa_55aa_55aa);
                        frame_kmers[f].push((h, kmer_nt_start));
                    }
                } else {
                    f_key[f] = 0;
                    f_run[f] = 0;
                }
            }
        } else {
            trip = 0;
            nt_run = 0;
            f_key = [0; 3];
            f_run = [0; 3];
        }
    }

    for kmers in &frame_kmers {
        if kmers.is_empty() {
            continue;
        }
        if kmers.len() <= aa_w {
            if let Some(&best) = kmers.iter().min_by_key(|x| x.0) {
                out.push(best);
            }
            continue;
        }
        let mut last_pos = u32::MAX;
        let mut last_hash = u64::MAX;
        for win in kmers.windows(aa_w) {
            let mut best = win[0];
            for &cand in &win[1..] {
                if cand.0 <= best.0 {
                    best = cand;
                }
            }
            if best.1 != last_pos || best.0 != last_hash {
                out.push(best);
                last_pos = best.1;
                last_hash = best.0;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Compact CSR Posting Table with 20-bit Prefix Bucket Lookup (`bucket_lut`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct CsrSeedTable {
    pub keys: Vec<u64>,
    pub offsets: Vec<u32>,
    /// Packed `((target_idx as u64) << 32) | ((pos as u64) << 1) | (parity as u64)`
    pub postings: Vec<u64>,
    /// 1,048,577-entry index over `key >> 44` turning binary search into an L2-cached bucket scan
    bucket_lut: Vec<u32>,
}

impl CsrSeedTable {
    pub fn from_raw_postings(mut raw: Vec<(u64, u64)>, max_occ: usize) -> Self {
        if raw.is_empty() {
            let mut empty = Self {
                keys: Vec::new(),
                offsets: vec![0],
                postings: Vec::new(),
                bucket_lut: Vec::new(),
            };
            empty.rebuild_bucket_lut();
            return empty;
        }
        raw.sort_unstable_by_key(|&(k, p)| (k, p));
        raw.dedup();

        let mut keys = Vec::new();
        let mut offsets = Vec::new();
        let mut postings = Vec::new();

        let mut i = 0usize;
        while i < raw.len() {
            let k = raw[i].0;
            let mut j = i + 1;
            while j < raw.len() && raw[j].0 == k {
                j += 1;
            }
            let occ = j - i;
            if max_occ == 0 || occ <= max_occ {
                offsets.push(postings.len() as u32);
                keys.push(k);
                for &(_, p) in &raw[i..j] {
                    postings.push(p);
                }
            }
            i = j;
        }
        offsets.push(postings.len() as u32);
        let mut tbl = Self {
            keys,
            offsets,
            postings,
            bucket_lut: Vec::new(),
        };
        tbl.rebuild_bucket_lut();
        tbl
    }

    pub fn rebuild_bucket_lut(&mut self) {
        if self.keys.is_empty() {
            self.bucket_lut.clear();
            return;
        }
        let mut lut = vec![0u32; 1_048_577];
        let n = self.keys.len();
        let mut cur_b = 0usize;
        for (idx, &k) in self.keys.iter().enumerate() {
            let b = (k >> 44) as usize;
            while cur_b <= b {
                lut[cur_b] = idx as u32;
                cur_b += 1;
            }
        }
        while cur_b <= 1_048_576 {
            lut[cur_b] = n as u32;
            cur_b += 1;
        }
        self.bucket_lut = lut;
    }

    #[inline]
    pub fn lookup(&self, key: u64) -> &[u64] {
        if self.keys.is_empty() {
            return &[];
        }
        let b = (key >> 44) as usize;
        let lo = self.bucket_lut[b] as usize;
        let hi = self.bucket_lut[b + 1] as usize;
        if lo >= hi {
            return &[];
        }
        let idx_opt = if hi - lo <= 8 {
            let mut found = None;
            for idx in lo..hi {
                let k = self.keys[idx];
                if k == key {
                    found = Some(idx);
                    break;
                }
                if k > key {
                    break;
                }
            }
            found
        } else {
            self.keys[lo..hi].binary_search(&key).ok().map(|rel| lo + rel)
        };
        if let Some(idx) = idx_opt {
            let s = self.offsets[idx] as usize;
            let e = self.offsets[idx + 1] as usize;
            &self.postings[s..e]
        } else {
            &[]
        }
    }
}

#[derive(Debug, Clone)]
pub struct IndexedTarget {
    pub target_idx: u32,
    pub target_id: String,
    pub logical_gene_id: String,
    pub seq_bytes: Vec<u8>,
    pub has_terminal_stop: bool,
}

#[derive(Debug, Clone)]
pub struct SquintIndex {
    pub opts: IndexOptions,
    pub targets: Vec<IndexedTarget>,
    pub nt_table: CsrSeedTable,
    pub aa_table: CsrSeedTable,
    biophys_lut64: [u8; 64],
}

#[inline]
pub fn split_logical_gene_id(raw_id: &str) -> String {
    if let Some((gene, _rep)) = raw_id.split_once("::") {
        if !gene.is_empty() {
            return gene.to_string();
        }
    }
    raw_id.to_string()
}

fn sanitize_target_bytes(raw: &[u8], is_protein: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for &b in raw {
        if b.is_ascii_whitespace() || b == b'-' || b == b'.' || b == b'?' {
            continue;
        }
        let u = b.to_ascii_uppercase();
        if is_protein {
            if byte_to_aa_mask(u).is_some() || u == b'*' {
                out.push(u);
            }
        } else {
            let nu = if u == b'U' { b'T' } else { u };
            if byte_to_nt_mask(nu).is_some() {
                out.push(nu);
            }
        }
    }
    out
}

/// Extract representative/ancestral target `RawSeq` entries from a `HierarchicalArchive`.
pub fn extract_targets_from_archive(
    gene_id: &str,
    arch: &HierarchicalArchive,
    policy: HdbTargetPolicy,
    preferred_taxon: Option<&str>,
) -> Vec<RawSeq> {
    if arch.seqs.is_empty() {
        return Vec::new();
    }
    let count_non_ambig = |s: &str| -> usize {
        s.bytes()
            .filter(|&b| {
                let u = b.to_ascii_uppercase();
                u != b'N' && u != b'X' && u != b'-' && !u.is_ascii_whitespace()
            })
            .count()
    };

    // 1. Explicit preferred taxon if requested and intact
    if let Some(pref) = preferred_taxon.filter(|p| !p.is_empty()) {
        if let Some(found) = arch.seqs.iter().find(|s| s.name == pref) {
            return vec![RawSeq {
                id: gene_id.to_string(),
                raw_bytes: found.raw_seq.as_bytes().to_vec(),
            }];
        }
    }

    if policy == HdbTargetPolicy::Ancestral {
        if let Ok(reps) = reconstruct_ancestors(arch, &AncestorsOptions::with_defaults()) {
            if let Some(comp) = reps.first() {
                if let Some(root_node) = comp.nodes.last() {
                    let clean: Vec<u8> = root_node
                        .map_sequence
                        .bytes()
                        .filter(|&b| b != b'-' && b != b'.')
                        .collect();
                    if !clean.is_empty() {
                        return vec![RawSeq {
                            id: gene_id.to_string(),
                            raw_bytes: clean,
                        }];
                    }
                }
            }
        }
    }

    // Rank extant sequences by intactness (0 ambiguous bases preferred, near-median coding length)
    let mut lengths: Vec<usize> = arch
        .seqs
        .iter()
        .map(|s| count_non_ambig(&s.raw_seq))
        .filter(|&l| l > 0)
        .collect();
    lengths.sort_unstable();
    let median_len = lengths.get(lengths.len() / 2).copied().unwrap_or(0);

    let mut ranked: Vec<(usize, usize, &crate::storage::ArchSeq)> = arch
        .seqs
        .iter()
        .map(|s| {
            let non_amb = count_non_ambig(&s.raw_seq);
            let amb = s.raw_seq.len().saturating_sub(non_amb);
            let dist_med = non_amb.abs_diff(median_len);
            (amb, dist_med, s)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.name.cmp(&b.2.name)));

    match policy {
        HdbTargetPolicy::Representative | HdbTargetPolicy::Ancestral => {
            let best = ranked[0].2;
            vec![RawSeq {
                id: gene_id.to_string(),
                raw_bytes: best.raw_seq.as_bytes().to_vec(),
            }]
        }
        HdbTargetPolicy::Auto => {
            // Up to 2 distinct intact representatives (e.g. primary medoid + divergent clade medoid)
            // grouped under `<gene_id>::<taxon>` so OrthoQ collapses them to `gene_id`!
            let best = ranked[0].2;
            let mut out = vec![RawSeq {
                id: format!("{}::{}", gene_id, best.name),
                raw_bytes: best.raw_seq.as_bytes().to_vec(),
            }];
            for &(_, _, cand) in ranked.iter().skip(1).take(16) {
                if cand.raw_seq.len() >= median_len.saturating_mul(3) / 4 {
                    // Pick a second representative that differs meaningfully (< 92% byte prefix match)
                    let a = best.raw_seq.as_bytes();
                    let b = cand.raw_seq.as_bytes();
                    let cmp_len = a.len().min(b.len()).min(300);
                    if cmp_len >= 60 {
                        let same = a[..cmp_len]
                            .iter()
                            .zip(&b[..cmp_len])
                            .filter(|(x, y)| x == y)
                            .count();
                        if (same as f64) / (cmp_len as f64) < 0.92 {
                            out.push(RawSeq {
                                id: format!("{}::{}", gene_id, cand.name),
                                raw_bytes: cand.raw_seq.as_bytes().to_vec(),
                            });
                            break;
                        }
                    }
                }
            }
            if out.len() == 1 {
                out[0].id = gene_id.to_string();
            }
            out
        }
    }
}

impl SquintIndex {
    pub fn build(raw_targets: &[RawSeq], mut opts: IndexOptions) -> Self {
        let gc = if opts.mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let is_protein = opts.mode == SeqMode::Protein;
        if is_protein {
            opts.seed_mode = SeedMode::Aa6;
        }
        let eff_max_occ = if opts.max_occ > 0 {
            opts.max_occ
        } else {
            ((raw_targets.len() as f64 * 0.005).ceil() as usize).max(50)
        };
        opts.max_occ = eff_max_occ;

        let mut targets = Vec::with_capacity(raw_targets.len());
        for (idx, r) in raw_targets.iter().enumerate() {
            let seq_bytes = sanitize_target_bytes(&r.raw_bytes, is_protein);
            if seq_bytes.is_empty() {
                continue;
            }
            let has_terminal_stop = if !is_protein && seq_bytes.len() >= 3 && seq_bytes.len().is_multiple_of(3) {
                let n = seq_bytes.len();
                is_unambiguous_stop_triplet_bytes(seq_bytes[n - 3], seq_bytes[n - 2], seq_bytes[n - 1], &gc)
            } else {
                false
            };
            let t_idx = targets.len() as u32;
            let _ = idx;
            targets.push(IndexedTarget {
                target_idx: t_idx,
                target_id: r.id.clone(),
                logical_gene_id: split_logical_gene_id(&r.id),
                seq_bytes,
                has_terminal_stop,
            });
        }

        let build_nt = matches!(opts.seed_mode, SeedMode::Auto | SeedMode::Nt | SeedMode::Both)
            && !is_protein;
        let build_aa = matches!(opts.seed_mode, SeedMode::Auto | SeedMode::Aa6 | SeedMode::Both)
            && opts.mode != SeqMode::Dna;

        let per_target_seeds: Vec<(Vec<(u64, u64)>, Vec<(u64, u64)>)> = targets
            .par_iter()
            .map(|t| {
                let mut nt_post = Vec::new();
                let mut aa_post = Vec::new();
                if build_nt {
                    let mut mins = Vec::new();
                    extract_nt_minimizers(&t.seq_bytes, opts.k, opts.w, &mut mins);
                    nt_post.reserve(mins.len());
                    for (h, pos, parity) in mins {
                        let packed =
                            ((t.target_idx as u64) << 32) | ((pos as u64) << 1) | (parity as u64);
                        nt_post.push((h, packed));
                    }
                }
                if build_aa {
                    let aa_vec: Vec<u8> = if is_protein {
                        t.seq_bytes
                            .iter()
                            .map(|&b| {
                                byte_to_aa_mask(b)
                                    .filter(|m| m.count_ones() == 1)
                                    .map(|m| m.trailing_zeros() as u8)
                                    .unwrap_or(255)
                            })
                            .collect()
                    } else {
                        translate_frame_aa(&t.seq_bytes, 0, &gc)
                    };
                    let mut mins = Vec::new();
                    extract_biophys_minimizers_from_aa(&aa_vec, opts.aa_k, opts.aa_w, &mut mins);
                    aa_post.reserve(mins.len());
                    for (h, aa_pos) in mins {
                        let nt_or_aa_pos = if is_protein { aa_pos } else { 3 * aa_pos };
                        let packed = ((t.target_idx as u64) << 32) | ((nt_or_aa_pos as u64) << 1);
                        aa_post.push((h, packed));
                    }
                }
                (nt_post, aa_post)
            })
            .collect();

        let total_nt: usize = per_target_seeds.iter().map(|x| x.0.len()).sum();
        let total_aa: usize = per_target_seeds.iter().map(|x| x.1.len()).sum();
        let mut all_nt = Vec::with_capacity(total_nt);
        let mut all_aa = Vec::with_capacity(total_aa);
        for (np, ap) in per_target_seeds {
            all_nt.extend(np);
            all_aa.extend(ap);
        }

        let nt_table = CsrSeedTable::from_raw_postings(all_nt, eff_max_occ);
        let aa_table = CsrSeedTable::from_raw_postings(all_aa, eff_max_occ);
        let biophys_lut64 = build_triplet64_to_biophys(&gc);

        Self {
            opts,
            targets,
            nt_table,
            aa_table,
            biophys_lut64,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(SQI_MAGIC);
        let mode_byte: u8 = match self.opts.mode {
            SeqMode::Codon => 0,
            SeqMode::Protein => 1,
            SeqMode::Dna => 2,
            SeqMode::Hybrid => 3,
        };
        buf.push(mode_byte);
        buf.push(self.opts.seed_mode.to_u8());
        buf.push(u8::from(self.opts.mito_tga_trp));
        let hdb_pol: u8 = match self.opts.hdb_target {
            HdbTargetPolicy::Auto => 0,
            HdbTargetPolicy::Ancestral => 1,
            HdbTargetPolicy::Representative => 2,
        };
        buf.push(hdb_pol);
        buf.extend_from_slice(&(self.opts.k as u32).to_le_bytes());
        buf.extend_from_slice(&(self.opts.w as u32).to_le_bytes());
        buf.extend_from_slice(&(self.opts.aa_k as u32).to_le_bytes());
        buf.extend_from_slice(&(self.opts.aa_w as u32).to_le_bytes());
        buf.extend_from_slice(&(self.opts.max_occ as u32).to_le_bytes());
        buf.extend_from_slice(&(self.targets.len() as u32).to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u32).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        for t in &self.targets {
            write_str(&mut buf, &t.target_id);
            write_str(&mut buf, &t.logical_gene_id);
            buf.push(u8::from(t.has_terminal_stop));
            buf.extend_from_slice(&(t.seq_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(&t.seq_bytes);
        }

        let write_csr = |b: &mut Vec<u8>, tbl: &CsrSeedTable| {
            b.extend_from_slice(&(tbl.keys.len() as u64).to_le_bytes());
            for &k in &tbl.keys {
                b.extend_from_slice(&k.to_le_bytes());
            }
            b.extend_from_slice(&(tbl.offsets.len() as u64).to_le_bytes());
            for &o in &tbl.offsets {
                b.extend_from_slice(&o.to_le_bytes());
            }
            b.extend_from_slice(&(tbl.postings.len() as u64).to_le_bytes());
            for &p in &tbl.postings {
                b.extend_from_slice(&p.to_le_bytes());
            }
        };
        write_csr(&mut buf, &self.nt_table);
        write_csr(&mut buf, &self.aa_table);
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 36 || &bytes[..8] != SQI_MAGIC {
            return Err("Invalid .sqi magic header".to_string());
        }
        let mut pos = 8usize;
        let read_u8 = |p: &mut usize| -> Result<u8, String> {
            if *p >= bytes.len() {
                return Err("Truncated .sqi stream".to_string());
            }
            let v = bytes[*p];
            *p += 1;
            Ok(v)
        };
        let read_u32 = |p: &mut usize| -> Result<u32, String> {
            if *p + 4 > bytes.len() {
                return Err("Truncated .sqi u32".to_string());
            }
            let mut arr = [0u8; 4];
            arr.copy_from_slice(&bytes[*p..*p + 4]);
            *p += 4;
            Ok(u32::from_le_bytes(arr))
        };
        let read_u64 = |p: &mut usize| -> Result<u64, String> {
            if *p + 8 > bytes.len() {
                return Err("Truncated .sqi u64".to_string());
            }
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[*p..*p + 8]);
            *p += 8;
            Ok(u64::from_le_bytes(arr))
        };
        let read_str = |p: &mut usize| -> Result<String, String> {
            let len = read_u32(p)? as usize;
            if *p + len > bytes.len() {
                return Err("Truncated .sqi string".to_string());
            }
            let s = std::str::from_utf8(&bytes[*p..*p + len])
                .map_err(|e| format!("Invalid UTF-8 in .sqi: {e}"))?
                .to_string();
            *p += len;
            Ok(s)
        };

        let mode = match read_u8(&mut pos)? {
            0 => SeqMode::Codon,
            1 => SeqMode::Protein,
            2 => SeqMode::Dna,
            3 => SeqMode::Hybrid,
            other => return Err(format!("Unknown SeqMode byte {other} in .sqi")),
        };
        let seed_mode = SeedMode::from_u8(read_u8(&mut pos)?)?;
        let mito_tga_trp = read_u8(&mut pos)? != 0;
        let hdb_target = match read_u8(&mut pos)? {
            0 => HdbTargetPolicy::Auto,
            1 => HdbTargetPolicy::Ancestral,
            2 => HdbTargetPolicy::Representative,
            other => return Err(format!("Unknown HdbTargetPolicy byte {other} in .sqi")),
        };
        let k = read_u32(&mut pos)? as usize;
        let w = read_u32(&mut pos)? as usize;
        let aa_k = read_u32(&mut pos)? as usize;
        let aa_w = read_u32(&mut pos)? as usize;
        let max_occ = read_u32(&mut pos)? as usize;
        let num_targets = read_u32(&mut pos)? as usize;

        let mut targets = Vec::with_capacity(num_targets);
        for idx in 0..num_targets {
            let target_id = read_str(&mut pos)?;
            let logical_gene_id = read_str(&mut pos)?;
            let has_terminal_stop = read_u8(&mut pos)? != 0;
            let slen = read_u32(&mut pos)? as usize;
            if pos + slen > bytes.len() {
                return Err("Truncated target sequence in .sqi".to_string());
            }
            let seq_bytes = bytes[pos..pos + slen].to_vec();
            pos += slen;
            targets.push(IndexedTarget {
                target_idx: idx as u32,
                target_id,
                logical_gene_id,
                seq_bytes,
                has_terminal_stop,
            });
        }

        let read_csr = |p: &mut usize| -> Result<CsrSeedTable, String> {
            let nk = read_u64(p)? as usize;
            if *p + nk * 8 > bytes.len() {
                return Err("Truncated .sqi CSR keys".to_string());
            }
            let mut keys = Vec::with_capacity(nk);
            for _ in 0..nk {
                keys.push(read_u64(p)?);
            }
            let no = read_u64(p)? as usize;
            if *p + no * 4 > bytes.len() {
                return Err("Truncated .sqi CSR offsets".to_string());
            }
            let mut offsets = Vec::with_capacity(no);
            for _ in 0..no {
                offsets.push(read_u32(p)?);
            }
            let np = read_u64(p)? as usize;
            if *p + np * 8 > bytes.len() {
                return Err("Truncated .sqi CSR postings".to_string());
            }
            let mut postings = Vec::with_capacity(np);
            for _ in 0..np {
                postings.push(read_u64(p)?);
            }
            let mut tbl = CsrSeedTable {
                keys,
                offsets,
                postings,
                bucket_lut: Vec::new(),
            };
            tbl.rebuild_bucket_lut();
            Ok(tbl)
        };

        let nt_table = read_csr(&mut pos)?;
        let aa_table = read_csr(&mut pos)?;
        let gc = if mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let biophys_lut64 = build_triplet64_to_biophys(&gc);

        Ok(Self {
            opts: IndexOptions {
                mode,
                seed_mode,
                k,
                w,
                aa_k,
                aa_w,
                max_occ,
                hdb_target,
                mito_tga_trp,
            },
            targets,
            nt_table,
            aa_table,
            biophys_lut64,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_to_file(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_bytes();
        let f = File::create(path).map_err(|e| format!("Failed creating '{}': {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        w.write_all(&bytes)
            .map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
        w.flush()
            .map_err(|e| format!("Failed flushing '{}': {e}", path.display()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_from_file(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("Failed opening '{}': {e}", path.display()))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn is_sqi_file(path: &Path) -> bool {
    if let Ok(mut f) = File::open(path) {
        let mut hdr = [0u8; 8];
        if f.read_exact(&mut hdr).is_ok() {
            return &hdr == SQI_MAGIC;
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_targets_from_path(
    path: &Path,
    hdb_policy: HdbTargetPolicy,
) -> Result<Vec<RawSeq>, String> {
    if crate::storage::is_hdb_file(path)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "hdb" | "hnex" | "snex"))
    {
        let arch = read_archive_auto(path)?;
        let gene_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("archive_gene");
        return Ok(extract_targets_from_archive(gene_id, &arch, hdb_policy, None));
    }

    let content =
        fs::read_to_string(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let trimmed = content.trim_start();
    if trimmed.starts_with('>') || trimmed.starts_with("#NEXUS") || trimmed.starts_with("#nexus") {
        let (seqs, _) = parse_sequences_str(&content);
        if seqs.is_empty() {
            return Err(format!("No sequences found in '{}'", path.display()));
        }
        return Ok(seqs);
    }

    // Otherwise parse as an HDB/HNEX manifest (one path per line or `<gene_id>\t<path>[\t<preferred_taxon>]`)
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::new();
    for (ln_no, raw_ln) in content.lines().enumerate() {
        let ln = raw_ln.trim();
        if ln.is_empty() || ln.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = ln.split('\t').collect();
        let (gene_opt, rel_p, pref_tax) = match cols.as_slice() {
            [only_p] => (None, *only_p, None),
            [gid, p] => (Some(*gid), *p, None),
            [gid, p, tax, ..] => (Some(*gid), *p, Some(*tax)),
            _ => continue,
        };
        let p = {
            let cand = Path::new(rel_p);
            if cand.is_absolute() {
                cand.to_path_buf()
            } else {
                base_dir.join(cand)
            }
        };
        let arch = read_archive_auto(&p)
            .map_err(|e| format!("Manifest line {} ('{}'): {e}", ln_no + 1, p.display()))?;
        let gid = gene_opt.unwrap_or_else(|| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gene")
        });
        out.extend(extract_targets_from_archive(gid, &arch, hdb_policy, pref_tax));
    }
    if out.is_empty() {
        return Err(format!("No targets loaded from manifest '{}'", path.display()));
    }
    Ok(out)
}

// -----------------------------------------------------------------------------
// Logan FASTA Header Parsing & Bounded Streaming Reader
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct QueryRecord {
    pub id: String,
    pub ka: Option<f64>,
    pub raw_bytes: Vec<u8>,
}

/// Parse query ID and optional Logan k-mer abundance (`ka:f:65.56` or `|ka=65.56` or `ka=65.56`)
/// from a FASTA header line (without leading `>`).
pub fn parse_logan_header(header_no_gt: &str) -> (String, Option<f64>) {
    let trimmed = header_no_gt.trim();
    let first_tok = trimmed.split_whitespace().next().unwrap_or("");
    let mut id = first_tok;
    let mut ka: Option<f64> = None;

    if let Some((base_id, rest)) = first_tok.split_once("|ka=") {
        id = base_id;
        let num_s = rest.split('|').next().unwrap_or(rest);
        ka = num_s.parse::<f64>().ok();
    }
    if ka.is_none() {
        for tok in trimmed.split_whitespace() {
            if let Some(rest) = tok.strip_prefix("ka:f:") {
                if let Ok(v) = rest.parse::<f64>() {
                    ka = Some(v);
                    break;
                }
            } else if let Some(rest) = tok.strip_prefix("ka=") {
                if let Ok(v) = rest.parse::<f64>() {
                    ka = Some(v);
                    break;
                }
            }
        }
    }
    (id.to_string(), ka)
}

pub fn parse_queries_from_fasta_str(
    fasta: &str,
    min_ka: f64,
    min_len: usize,
    is_protein: bool,
) -> Vec<QueryRecord> {
    let mut out = Vec::new();
    let mut cur_id = String::new();
    let mut cur_ka: Option<f64> = None;
    let mut cur_keep = false;
    let mut cur_seq: Vec<u8> = Vec::new();

    let flush = |id: &mut String,
                 ka: &mut Option<f64>,
                 keep: bool,
                 seq: &mut Vec<u8>,
                 dest: &mut Vec<QueryRecord>| {
        if keep && !id.is_empty() && seq.len() >= min_len.max(1) {
            dest.push(QueryRecord {
                id: std::mem::take(id),
                ka: *ka,
                raw_bytes: std::mem::take(seq),
            });
        } else {
            id.clear();
            seq.clear();
        }
        *ka = None;
    };

    for raw_ln in fasta.lines() {
        let ln = raw_ln.trim();
        if ln.is_empty() {
            continue;
        }
        if let Some(hdr) = ln.strip_prefix('>') {
            flush(&mut cur_id, &mut cur_ka, cur_keep, &mut cur_seq, &mut out);
            let (id, ka) = parse_logan_header(hdr);
            cur_keep = if min_ka > 0.0 {
                ka.is_some_and(|v| v >= min_ka)
            } else {
                true
            };
            if cur_keep {
                cur_id = id;
                cur_ka = ka;
            }
        } else if cur_keep {
            for &b in ln.as_bytes() {
                if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
                    continue;
                }
                let u = b.to_ascii_uppercase();
                if is_protein {
                    if byte_to_aa_mask(u).is_some() {
                        cur_seq.push(u);
                    }
                } else {
                    let nu = if u == b'U' { b'T' } else { u };
                    if byte_to_nt_mask(nu).is_some() {
                        cur_seq.push(nu);
                    }
                }
            }
        }
    }
    flush(&mut cur_id, &mut cur_ka, cur_keep, &mut cur_seq, &mut out);
    out
}

#[cfg(not(target_arch = "wasm32"))]
pub struct StreamingFastaBatchReader<R: BufRead> {
    reader: R,
    line_buf: String,
    pending_header: Option<String>,
    eof: bool,
    min_ka: f64,
    min_len: usize,
    is_protein: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl<R: BufRead> StreamingFastaBatchReader<R> {
    pub fn new(reader: R, min_ka: f64, min_len: usize, is_protein: bool) -> Self {
        Self {
            reader,
            line_buf: String::with_capacity(4096),
            pending_header: None,
            eof: false,
            min_ka,
            min_len,
            is_protein,
        }
    }

    pub fn next_batch(&mut self, batch_size: usize) -> Result<Vec<QueryRecord>, String> {
        if self.eof && self.pending_header.is_none() {
            return Ok(Vec::new());
        }
        let cap = batch_size.max(1);
        let mut batch = Vec::with_capacity(cap.min(2048));
        let mut cur_id = String::new();
        let mut cur_ka: Option<f64> = None;
        let mut cur_keep = false;
        let mut cur_seq: Vec<u8> = Vec::new();
        let mut in_record = false;

        if let Some(hdr) = self.pending_header.take() {
            let (id, ka) = parse_logan_header(&hdr);
            cur_keep = if self.min_ka > 0.0 {
                ka.is_some_and(|v| v >= self.min_ka)
            } else {
                true
            };
            if cur_keep {
                cur_id = id;
                cur_ka = ka;
            }
            in_record = true;
        }

        loop {
            self.line_buf.clear();
            let n = self
                .reader
                .read_line(&mut self.line_buf)
                .map_err(|e| format!("FASTA stream read error: {e}"))?;
            if n == 0 {
                self.eof = true;
                if in_record && cur_keep && !cur_id.is_empty() && cur_seq.len() >= self.min_len.max(1)
                {
                    batch.push(QueryRecord {
                        id: cur_id,
                        ka: cur_ka,
                        raw_bytes: cur_seq,
                    });
                }
                break;
            }
            let ln = self.line_buf.trim();
            if ln.is_empty() {
                continue;
            }
            if let Some(hdr) = ln.strip_prefix('>') {
                if in_record {
                    if cur_keep && !cur_id.is_empty() && cur_seq.len() >= self.min_len.max(1) {
                        batch.push(QueryRecord {
                            id: std::mem::take(&mut cur_id),
                            ka: cur_ka,
                            raw_bytes: std::mem::take(&mut cur_seq),
                        });
                    } else {
                        cur_id.clear();
                        cur_seq.clear();
                    }
                    if batch.len() >= cap {
                        self.pending_header = Some(hdr.to_string());
                        break;
                    }
                }
                let (id, ka) = parse_logan_header(hdr);
                cur_keep = if self.min_ka > 0.0 {
                    ka.is_some_and(|v| v >= self.min_ka)
                } else {
                    true
                };
                if cur_keep {
                    cur_id = id;
                    cur_ka = ka;
                } else {
                    cur_ka = None;
                }
                in_record = true;
            } else if in_record && cur_keep {
                for &b in ln.as_bytes() {
                    if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
                        continue;
                    }
                    let u = b.to_ascii_uppercase();
                    if self.is_protein {
                        if byte_to_aa_mask(u).is_some() {
                            cur_seq.push(u);
                        }
                    } else {
                        let nu = if u == b'U' { b'T' } else { u };
                        if byte_to_nt_mask(nu).is_some() {
                            cur_seq.push(nu);
                        }
                    }
                }
            }
        }
        Ok(batch)
    }
}

// -----------------------------------------------------------------------------
// Stage 1: Sparse Colinear Diagonal Chaining
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CandidateChain {
    target_idx: u32,
    strand: char,
    score: f64,
    q_start: usize,
    q_end: usize,
    t_start: usize,
    t_end: usize,
    used_aa6: bool,
    /// Colinear `(t_pos, oriented_q_pos)` seed anchors
    anchors: Vec<(usize, usize)>,
}

fn chain_target_hits(
    target_idx: u32,
    strand: char,
    raw_hits: &mut Vec<(u32, u32, u16)>, // `(t_pos, oriented_q_pos, span)`
    max_gap: usize,
    max_drift: usize,
    min_score: f64,
    is_coding: bool,
    used_aa6: bool,
) -> Option<CandidateChain> {
    if raw_hits.is_empty() {
        return None;
    }
    raw_hits.sort_unstable_by_key(|&(tp, qp, _)| (tp, qp));
    raw_hits.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

    let m = raw_hits.len();
    let mut dp = vec![0.0f64; m];
    let mut prev = vec![usize::MAX; m];
    let mut cnt = vec![1usize; m];
    let mut best_end = 0usize;
    let mut best_score = 0.0f64;

    for b in 0..m {
        let (tb, qb, sp_b) = (raw_hits[b].0 as usize, raw_hits[b].1 as usize, raw_hits[b].2 as usize);
        let mut bv = sp_b as f64;
        let mut bp = usize::MAX;
        let mut bc = 1usize;
        let start = b.saturating_sub(96);
        for a in start..b {
            let (ta, qa, sp_a) =
                (raw_hits[a].0 as usize, raw_hits[a].1 as usize, raw_hits[a].2 as usize);
            if ta < tb && qa < qb {
                let dt = tb - ta;
                let dq = qb - qa;
                if dt <= max_gap && dq <= max_gap {
                    let drift = dt.abs_diff(dq);
                    if drift <= max_drift {
                        let non_overlap = dt.min(dq).min(sp_b) as f64;
                        let gain = if dt == dq && dt <= sp_a {
                            non_overlap
                        } else {
                            let frame_adj = if !is_coding {
                                0.0
                            } else if drift % 3 == 0 {
                                1.0
                            } else {
                                -7.5
                            };
                            non_overlap + frame_adj
                                - 0.045 * (drift as f64)
                                - 0.0015 * ((dt + dq) as f64)
                        };
                        let cand = dp[a] + gain;
                        if cand > bv {
                            bv = cand;
                            bp = a;
                            bc = cnt[a] + 1;
                        }
                    }
                }
            }
        }
        dp[b] = bv;
        prev[b] = bp;
        cnt[b] = bc;
        if bv > best_score {
            best_score = bv;
            best_end = b;
        }
    }

    if best_score < min_score {
        return None;
    }

    let mut anchors = Vec::with_capacity(cnt[best_end]);
    let mut cur = best_end;
    let last_span = raw_hits[best_end].2 as usize;
    while cur != usize::MAX {
        anchors.push((raw_hits[cur].0 as usize, raw_hits[cur].1 as usize));
        cur = prev[cur];
    }
    anchors.reverse();
    let &(t0, q0) = anchors.first().unwrap();
    let &(tl, ql) = anchors.last().unwrap();

    Some(CandidateChain {
        target_idx,
        strand,
        score: best_score,
        q_start: q0,
        q_end: ql + last_span,
        t_start: t0,
        t_end: tl + last_span,
        used_aa6,
        anchors,
    })
}

fn find_stage1_candidates(
    index: &SquintIndex,
    query_bytes: &[u8],
    rc_opt: &mut Option<Vec<u8>>,
    eff_mode: SeqMode,
    seed_mode: SeedMode,
    strand_mode: StrandMode,
    need_distinct_genes: usize,
) -> Vec<CandidateChain> {
    let q_len = query_bytes.len();
    let is_protein = eff_mode == SeqMode::Protein;
    let is_coding = matches!(eff_mode, SeqMode::Hybrid | SeqMode::Codon);
    let allow_plus = matches!(strand_mode, StrandMode::Both | StrandMode::Plus);
    let allow_minus = !is_protein && matches!(strand_mode, StrandMode::Both | StrandMode::Minus);

    let use_nt = !is_protein
        && !index.nt_table.keys.is_empty()
        && matches!(seed_mode, SeedMode::Auto | SeedMode::Nt | SeedMode::Both);
    let use_aa = !index.aa_table.keys.is_empty()
        && eff_mode != SeqMode::Dna
        && matches!(seed_mode, SeedMode::Auto | SeedMode::Aa6 | SeedMode::Both);

    let mut chains_by_ts: HashMap<(u32, char), CandidateChain> = HashMap::new();

    if use_nt {
        let mut q_mins = Vec::new();
        extract_nt_minimizers(query_bytes, index.opts.k, index.opts.w, &mut q_mins);
        let k = index.opts.k;
        let span = k as u16;
        // Zero-HashMap flat hit buffer `(ts_key, t_pos, q_oriented_pos)`
        let mut flat_hits: Vec<(u64, u32, u32)> = Vec::with_capacity(q_mins.len() * 2);
        for (h, q_fwd_pos, q_par) in q_mins {
            for &packed in index.nt_table.lookup(h) {
                let t_idx = (packed >> 32) as u32;
                let t_pos = ((packed >> 1) & 0x7fff_ffff) as u32;
                let t_par = (packed & 1) as u8;
                if t_par == q_par {
                    if allow_plus {
                        flat_hits.push((((t_idx as u64) << 1), t_pos, q_fwd_pos));
                    }
                } else if allow_minus {
                    let q_end_fwd = (q_fwd_pos as usize) + k;
                    if q_end_fwd <= q_len {
                        let q_rc_pos = (q_len - q_end_fwd) as u32;
                        flat_hits.push((((t_idx as u64) << 1) | 1, t_pos, q_rc_pos));
                    }
                }
            }
        }
        flat_hits.sort_unstable_by_key(|&(ts, tp, qp)| (ts, tp, qp));
        let mut hlist: Vec<(u32, u32, u16)> = Vec::new();
        let mut i = 0usize;
        while i < flat_hits.len() {
            let ts = flat_hits[i].0;
            let mut j = i + 1;
            while j < flat_hits.len() && flat_hits[j].0 == ts {
                j += 1;
            }
            let t_idx = (ts >> 1) as u32;
            let strand = if (ts & 1) == 0 { '+' } else { '-' };
            let t_len = index.targets[t_idx as usize].seq_bytes.len();
            let short_pair = q_len < 120 || t_len < 120;
            let min_nt_score = if short_pair {
                (k as f64) * 1.0
            } else {
                (k as f64) * 1.75
            };
            if (j - i) >= 2 || t_len < 90 {
                hlist.clear();
                hlist.extend(flat_hits[i..j].iter().map(|&(_, tp, qp)| (tp, qp, span)));
                if let Some(ch) = chain_target_hits(
                    t_idx,
                    strand,
                    &mut hlist,
                    1500,
                    900,
                    min_nt_score,
                    is_coding,
                    false,
                ) {
                    let drift_ok = if !short_pair && ch.anchors.len() == 2 {
                        let dt = ch.anchors[1].0.abs_diff(ch.anchors[0].0);
                        let dq = ch.anchors[1].1.abs_diff(ch.anchors[0].1);
                        dt.abs_diff(dq) <= 90 && dt.max(dq) <= 900
                    } else {
                        true
                    };
                    if drift_ok {
                        chains_by_ts.insert((t_idx, strand), ch);
                    }
                }
            }
            i = j;
        }
    }

    let (distinct_nt_genes, best_nt_score): (usize, f64) = {
        let mut gset: HashSet<&str> = HashSet::new();
        let mut bscore = 0.0f64;
        for ch in chains_by_ts.values() {
            gset.insert(index.targets[ch.target_idx as usize].logical_gene_id.as_str());
            if ch.score > bscore {
                bscore = ch.score;
            }
        }
        (gset.len(), bscore)
    };

    // Cascade `aa6` under `Auto` when `nt` found 0 candidates or only a marginal < 45-bp chain;
    // under explicit `Both`, run `aa6` unless `nt` already found a >= 90-bp chain with >= 2 competing genes.
    let run_aa_now = use_aa
        && match seed_mode {
            SeedMode::Aa6 => true,
            SeedMode::Both => {
                distinct_nt_genes == 0
                    || best_nt_score < 90.0
                    || distinct_nt_genes < need_distinct_genes.min(2)
            }
            SeedMode::Auto => distinct_nt_genes == 0 || best_nt_score < 45.0,
            SeedMode::Nt => false,
        };

    if run_aa_now {
        let mut flat_hits: Vec<(u64, u32, u32)> = Vec::new();
        let span: u16;
        if is_protein {
            let aa_vec: Vec<u8> = query_bytes
                .iter()
                .map(|&b| {
                    byte_to_aa_mask(b)
                        .filter(|m| m.count_ones() == 1)
                        .map(|m| m.trailing_zeros() as u8)
                        .unwrap_or(255)
                })
                .collect();
            let mut q_mins = Vec::new();
            extract_biophys_minimizers_from_aa(&aa_vec, index.opts.aa_k, index.opts.aa_w, &mut q_mins);
            span = index.opts.aa_k as u16;
            for (h, q_pos) in q_mins {
                for &packed in index.aa_table.lookup(h) {
                    let t_idx = (packed >> 32) as u32;
                    let t_pos = ((packed >> 1) & 0x7fff_ffff) as u32;
                    flat_hits.push((((t_idx as u64) << 3), t_pos, q_pos));
                }
            }
        } else {
            span = (3 * index.opts.aa_k) as u16;
            if allow_plus {
                let mut q_mins = Vec::new();
                extract_3frame_biophys_minimizers_nt(
                    query_bytes,
                    &index.biophys_lut64,
                    index.opts.aa_k,
                    index.opts.aa_w,
                    &mut q_mins,
                );
                for (h, q_nt_pos) in q_mins {
                    let qf = (q_nt_pos % 3) as u64;
                    for &packed in index.aa_table.lookup(h) {
                        let t_idx = (packed >> 32) as u32;
                        let t_nt_pos = ((packed >> 1) & 0x7fff_ffff) as u32;
                        flat_hits.push((((t_idx as u64) << 3) | qf, t_nt_pos, q_nt_pos));
                    }
                }
            }
            if allow_minus {
                let rc = rc_opt.get_or_insert_with(|| reverse_complement_nt(query_bytes));
                let mut q_mins = Vec::new();
                extract_3frame_biophys_minimizers_nt(
                    rc,
                    &index.biophys_lut64,
                    index.opts.aa_k,
                    index.opts.aa_w,
                    &mut q_mins,
                );
                for (h, q_nt_pos) in q_mins {
                    let qf = (q_nt_pos % 3) as u64;
                    for &packed in index.aa_table.lookup(h) {
                        let t_idx = (packed >> 32) as u32;
                        let t_nt_pos = ((packed >> 1) & 0x7fff_ffff) as u32;
                        flat_hits.push((((t_idx as u64) << 3) | 4 | qf, t_nt_pos, q_nt_pos));
                    }
                }
            }
        }

        flat_hits.sort_unstable_by_key(|&(ts, tp, qp)| (ts, tp, qp));
        let (max_gap, max_drift) = if is_protein {
            (500, 300)
        } else {
            (1500, 540)
        };
        let mut hlist: Vec<(u32, u32, u16)> = Vec::new();
        let mut i = 0usize;
        while i < flat_hits.len() {
            let ts = flat_hits[i].0;
            let mut j = i + 1;
            while j < flat_hits.len() && flat_hits[j].0 == ts {
                j += 1;
            }
            let t_idx = (ts >> 3) as u32;
            let strand = if (ts & 4) == 0 { '+' } else { '-' };
            let t_len = index.targets[t_idx as usize].seq_bytes.len();
            let min_hits = if !is_protein && t_len >= 150 && q_len >= 150 {
                3
            } else if t_len >= 120 {
                2
            } else {
                1
            };
            let min_aa_score = if is_protein {
                (index.opts.aa_k as f64) * 1.6
            } else if t_len >= 150 && q_len >= 150 {
                (3 * index.opts.aa_k) as f64 * 2.15
            } else {
                (3 * index.opts.aa_k) as f64 * 1.65
            };
            if (j - i) >= min_hits {
                hlist.clear();
                hlist.extend(flat_hits[i..j].iter().map(|&(_, tp, qp)| (tp, qp, span)));
                if let Some(ch) = chain_target_hits(
                    t_idx,
                    strand,
                    &mut hlist,
                    max_gap,
                    max_drift,
                    min_aa_score,
                    is_coding,
                    true,
                ) {
                    if ch.anchors.len() >= min_hits {
                        chains_by_ts
                            .entry((t_idx, strand))
                            .and_modify(|existing| {
                                if ch.score > existing.score {
                                    *existing = ch.clone();
                                }
                            })
                            .or_insert(ch);
                    }
                }
            }
            i = j;
        }
    }

    let mut all_chains: Vec<CandidateChain> = chains_by_ts.into_values().collect();
    all_chains.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.target_idx.cmp(&b.target_idx))
            .then_with(|| a.strand.cmp(&b.strand))
    });

    // Retain top chains covering up to `need_distinct_genes` distinct logical genes
    // (allowing up to 2 representatives per logical gene when multi-medoid HDB indexing is active).
    let mut kept = Vec::new();
    let mut gene_counts: HashMap<&str, usize> = HashMap::new();
    let mut distinct_genes = 0usize;
    for ch in all_chains {
        let gid = index.targets[ch.target_idx as usize].logical_gene_id.as_str();
        let cnt = gene_counts.get(gid).copied().unwrap_or(0);
        if cnt == 0 {
            if distinct_genes >= need_distinct_genes {
                continue;
            }
            distinct_genes += 1;
        } else if cnt >= 2 {
            continue;
        }
        *gene_counts.entry(gid).or_insert(0) += 1;
        kept.push(ch);
    }
    kept
}

// -----------------------------------------------------------------------------
// Bounded 64-Shard Target `PreparedSeq` & `HybridTargetCache` Materializer
// -----------------------------------------------------------------------------

struct CachedTargetEntry {
    prep: Arc<PreparedSeq>,
    hybrid_cache: Option<Arc<HybridTargetCache>>,
}

struct ShardedTargetCache {
    mode: SeqMode,
    gc: GeneticCode,
    max_per_shard: usize,
    shards: Vec<RwLock<HashMap<u32, Arc<CachedTargetEntry>>>>,
    codon_shards: Vec<RwLock<HashMap<u32, Arc<PreparedSeq>>>>,
}

impl ShardedTargetCache {
    fn new(mode: SeqMode, gc: GeneticCode, max_total_entries: usize) -> Self {
        let n_shards = 64usize;
        let max_per_shard = (max_total_entries / n_shards).max(4);
        let mut shards = Vec::with_capacity(n_shards);
        let mut codon_shards = Vec::with_capacity(n_shards);
        for _ in 0..n_shards {
            shards.push(RwLock::new(HashMap::new()));
            codon_shards.push(RwLock::new(HashMap::new()));
        }
        Self {
            mode,
            gc,
            max_per_shard,
            shards,
            codon_shards,
        }
    }

    fn get_or_build_codon_fast(&self, target: &IndexedTarget) -> Arc<PreparedSeq> {
        let shard_idx = (target.target_idx as usize) & 63;
        if let Ok(guard) = self.codon_shards[shard_idx].read() {
            if let Some(found) = guard.get(&target.target_idx) {
                return Arc::clone(found);
            }
        }
        let raw = RawSeq {
            id: target.target_id.clone(),
            raw_bytes: target.seq_bytes.clone(),
        };
        let enc = EncodedSeq::from_raw(&raw, SeqMode::Codon, &self.gc);
        let prep = Arc::new(PreparedSeq::new_without_seeds(enc, &self.gc));
        if let Ok(mut wguard) = self.codon_shards[shard_idx].write() {
            if wguard.len() >= self.max_per_shard * 4 && !wguard.contains_key(&target.target_idx) {
                wguard.clear();
            }
            wguard.insert(target.target_idx, Arc::clone(&prep));
        }
        prep
    }

    fn get_or_build(&self, target: &IndexedTarget) -> Arc<CachedTargetEntry> {
        let shard_idx = (target.target_idx as usize) & 63;
        if let Ok(guard) = self.shards[shard_idx].read() {
            if let Some(found) = guard.get(&target.target_idx) {
                return Arc::clone(found);
            }
        }
        let raw = RawSeq {
            id: target.target_id.clone(),
            raw_bytes: target.seq_bytes.clone(),
        };
        let enc = EncodedSeq::from_raw(&raw, self.mode, &self.gc);
        let prep = Arc::new(PreparedSeq::new(enc, &self.gc));
        let hybrid_cache = if self.mode == SeqMode::Hybrid {
            Some(Arc::new(HybridTargetCache::build(&prep, &self.gc)))
        } else {
            None
        };
        let entry = Arc::new(CachedTargetEntry { prep, hybrid_cache });
        if let Ok(mut wguard) = self.shards[shard_idx].write() {
            if wguard.len() >= self.max_per_shard && !wguard.contains_key(&target.target_idx) {
                wguard.clear();
            }
            wguard.insert(target.target_idx, Arc::clone(&entry));
        }
        entry
    }
}

// -----------------------------------------------------------------------------
// Stage 2 & Stage 3: Windowed Scoring, ORF Extraction, Anchoring, & Splicing
// -----------------------------------------------------------------------------

struct EvaluatedCandidate {
    target_idx: u32,
    strand: char,
    eval_mode: SeqMode,
    win_start: usize,
    win_end: usize,
    t_win_start: usize,
    t_win_end: usize,
    frame_in_win: usize,
    px: Arc<PreparedSeq>,
    hybrid_cache: Option<Arc<HybridTargetCache>>,
    py: PreparedSeq,
    res: PairHomologyResult,
    fwd_state: Option<PairForwardState>,
}

fn dominant_frame_offset_in_win(anchors: &[(usize, usize)], win_start: usize) -> usize {
    let mut votes = [0usize; 3];
    for &(t_pos, q_pos) in anchors {
        if q_pos >= win_start {
            let local_q = q_pos - win_start;
            let f = (local_q + 3 - (t_pos % 3)) % 3;
            votes[f] += 1;
        }
    }
    (0..3).max_by_key(|&f| votes[f]).unwrap_or(0)
}

/// Extract the coding ORF span `(local_q_start, local_q_end, t_start_nt, t_end_nt)` and any
/// transducer-repaired `FrameshiftEvent`s from a populated `PairHomologyResult`.
fn extract_coding_orf_from_winner(
    target: &IndexedTarget,
    win_bytes: &[u8],
    win_start_oriented: usize,
    full_q_len: usize,
    strand: char,
    frame_in_win: usize,
    eff_mode: SeqMode,
    res: &PairHomologyResult,
    gc: &GeneticCode,
) -> (OrfExtractionInfo, [usize; 2], [usize; 2], Vec<FrameshiftEvent>) {
    let map_oriented_span_to_fwd = |o_start: usize, o_end: usize| -> [usize; 2] {
        let gs = (win_start_oriented + o_start).min(full_q_len);
        let ge = (win_start_oriented + o_end).min(full_q_len);
        if strand == '+' {
            [gs, ge]
        } else {
            [full_q_len.saturating_sub(ge), full_q_len.saturating_sub(gs)]
        }
    };

    if eff_mode == SeqMode::Protein || eff_mode == SeqMode::Dna {
        let mut min_x = usize::MAX;
        let mut max_x = 0usize;
        let mut min_y = usize::MAX;
        let mut max_y = 0usize;
        for e in &res.fine_edges {
            if e.posterior >= 0.50 {
                min_x = min_x.min(e.idx_x);
                max_x = max_x.max(e.idx_x + 1);
                min_y = min_y.min(e.idx_y);
                max_y = max_y.max(e.idx_y + 1);
            }
        }
        if min_y >= max_y || max_y > win_bytes.len() {
            return (
                OrfExtractionInfo {
                    start_nt: 0,
                    end_nt: 0,
                    len_nt: 0,
                    internal_stops: 0,
                    seq_nt: String::new(),
                },
                [0, 0],
                [0, 0],
                Vec::new(),
            );
        }
        let q_fwd = map_oriented_span_to_fwd(min_y, max_y);
        let sub = String::from_utf8_lossy(&win_bytes[min_y..max_y]).into_owned();
        return (
            OrfExtractionInfo {
                start_nt: q_fwd[0],
                end_nt: q_fwd[1],
                len_nt: max_y - min_y,
                internal_stops: 0,
                seq_nt: sub,
            },
            q_fwd,
            [min_x, max_x],
            Vec::new(),
        );
    }

    if eff_mode == SeqMode::Codon {
        let mut min_cx = usize::MAX;
        let mut max_cx = 0usize;
        let mut min_cy = usize::MAX;
        let mut max_cy = 0usize;
        for e in &res.fine_edges {
            if e.posterior >= 0.50 {
                let q_nt = frame_in_win + 3 * e.idx_y;
                if q_nt + 3 <= win_bytes.len()
                    && is_unambiguous_stop_triplet_bytes(
                        win_bytes[q_nt],
                        win_bytes[q_nt + 1],
                        win_bytes[q_nt + 2],
                        gc,
                    )
                {
                    continue;
                }
                min_cx = min_cx.min(e.idx_x);
                max_cx = max_cx.max(e.idx_x + 1);
                min_cy = min_cy.min(e.idx_y);
                max_cy = max_cy.max(e.idx_y + 1);
            }
        }
        if min_cy >= max_cy {
            return (
                OrfExtractionInfo {
                    start_nt: 0,
                    end_nt: 0,
                    len_nt: 0,
                    internal_stops: 0,
                    seq_nt: String::new(),
                },
                [0, 0],
                [0, 0],
                res.frameshifts.clone(),
            );
        }
        let mut loc_qs = (frame_in_win + 3 * min_cy).min(win_bytes.len());
        let mut loc_qe = (frame_in_win + 3 * max_cy).min(win_bytes.len());
        let mut ts = 3 * min_cx;
        let mut te = (3 * max_cx).min(target.seq_bytes.len());

        let n_target_sense = target.seq_bytes.len() / 3 - usize::from(target.has_terminal_stop);
        if target.has_terminal_stop
            && max_cx >= n_target_sense
            && loc_qe + 3 <= win_bytes.len()
            && is_unambiguous_stop_triplet_bytes(
                win_bytes[loc_qe],
                win_bytes[loc_qe + 1],
                win_bytes[loc_qe + 2],
                gc,
            )
        {
            loc_qe += 3;
            te = target.seq_bytes.len();
        }
        if loc_qe < loc_qs {
            std::mem::swap(&mut loc_qs, &mut loc_qe);
        }
        let trim_rem = (loc_qe - loc_qs) % 3;
        loc_qe -= trim_rem;
        ts = ts.min(te);
        let orf_slice = &win_bytes[loc_qs..loc_qe];
        let (internal_stops, _) = count_internal_stops_nt(orf_slice, gc, true);
        let q_fwd = map_oriented_span_to_fwd(loc_qs, loc_qe);
        let mut mapped_fs = res.frameshifts.clone();
        for ev in &mut mapped_fs {
            let o_pos = win_start_oriented + frame_in_win + ev.nt_pos;
            ev.nt_pos = if strand == '+' {
                o_pos.min(full_q_len)
            } else {
                full_q_len.saturating_sub(o_pos)
            };
        }
        return (
            OrfExtractionInfo {
                start_nt: q_fwd[0],
                end_nt: q_fwd[1],
                len_nt: orf_slice.len(),
                internal_stops,
                seq_nt: String::from_utf8_lossy(orf_slice).into_owned(),
            },
            q_fwd,
            [ts, te],
            mapped_fs,
        );
    }

    // Hybrid mode: project `cod_posterior` onto target codons `c = 0 .. n_t_cod` in O(|fine_edges|)
    let t_len = target.seq_bytes.len();
    let n_t_cod = t_len / 3;
    let mut edges_by_x: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); t_len];
    for e in &res.fine_edges {
        if e.idx_x < t_len {
            edges_by_x[e.idx_x].push((e.idx_y, e.cod_posterior, e.posterior));
        }
    }
    let lookup_xy = |by_x: &[Vec<(usize, f64, f64)>], x: usize, y: usize| -> (f64, f64) {
        if x < by_x.len() {
            for &(ey, cp, fp) in &by_x[x] {
                if ey == y {
                    return (cp, fp);
                }
            }
        }
        (0.0, 0.0)
    };

    let mut matched_codons: Vec<(usize, usize, f64)> = Vec::new(); // `(t_cod, local_q_nt, post)`
    for c in 0..n_t_cod {
        let tx = 3 * c;
        let mut best_q = usize::MAX;
        let mut best_fine = 0.0f64;
        let mut best_rank = 0.0f64;
        for &(qy, c0, f0) in &edges_by_x[tx] {
            if qy + 3 <= win_bytes.len() {
                let (c1, f1) = lookup_xy(&edges_by_x, tx + 1, qy + 1);
                let (c2, f2) = lookup_xy(&edges_by_x, tx + 2, qy + 2);
                let mean_fine = (f0 + f1 + f2) / 3.0;
                let mean_cod = (c0 + c1 + c2) / 3.0;
                let rank_score = mean_fine + 0.15 * mean_cod;
                if mean_fine >= 0.45 && rank_score > best_rank {
                    best_fine = mean_fine;
                    best_rank = rank_score;
                    best_q = qy;
                }
            }
        }
        if best_fine >= 0.45 && best_q != usize::MAX {
            if matched_codons.last().is_none_or(|&(_, pq, _)| best_q >= pq + 2) {
                matched_codons.push((c, best_q, best_fine));
            }
        }
    }

    if matched_codons.is_empty() {
        return (
            OrfExtractionInfo {
                start_nt: 0,
                end_nt: 0,
                len_nt: 0,
                internal_stops: 0,
                seq_nt: String::new(),
            },
            [0, 0],
            [0, 0],
            Vec::new(),
        );
    }

    let (c_first, loc_qs, _) = matched_codons[0];
    let (c_last, q_last_cod, _) = *matched_codons.last().unwrap();
    let mut loc_qe = (q_last_cod + 3).min(win_bytes.len());
    let ts = 3 * c_first;
    let mut te = (3 * (c_last + 1)).min(t_len);

    // Terminal stop +3 bp lookahead (Guardrail #4)
    let n_sense_codons = n_t_cod.saturating_sub(usize::from(target.has_terminal_stop));
    if target.has_terminal_stop
        && c_last + 1 == n_sense_codons
        && loc_qe + 3 <= win_bytes.len()
        && is_unambiguous_stop_triplet_bytes(
            win_bytes[loc_qe],
            win_bytes[loc_qe + 1],
            win_bytes[loc_qe + 2],
            gc,
        )
    {
        loc_qe += 3;
        te = t_len;
    }

    // Collect local +-90 bp frameshift windows around non-mod-3 phase jumps (<= 45 bp drift;
    // jumps > 45 bp represent retained non-mod-3 introns rather than 1-2 bp frameshifts!).
    let mut local_fs_windows: Vec<(usize, usize, usize, usize)> = Vec::new();
    for w in matched_codons.windows(2) {
        let dt = 3 * (w[1].0 - w[0].0);
        let dq = w[1].1 - w[0].1;
        let diff = dt.abs_diff(dq);
        if !diff.is_multiple_of(3) && diff <= 45 {
            let sub_ts = 3 * ((3 * w[0].0).saturating_sub(90).max(ts) / 3);
            let sub_te = 3 * ((3 * (w[1].0 + 1) + 90).min(te) / 3);
            let sub_qs = w[0].1.saturating_sub(90).max(loc_qs);
            let sub_qe = (w[1].1 + 3 + 90).min(loc_qe);
            if sub_te > sub_ts && sub_qe > sub_qs {
                if let Some(last) = local_fs_windows.last_mut() {
                    if sub_ts <= last.1 || sub_qs <= last.3 {
                        last.1 = last.1.max(sub_te);
                        last.3 = last.3.max(sub_qe);
                        continue;
                    }
                }
                local_fs_windows.push((sub_ts, sub_te, sub_qs, sub_qe));
            }
        }
    }
    let has_phase_jump = !local_fs_windows.is_empty() || !(loc_qe - loc_qs).is_multiple_of(3);

    let raw_orf_span = &win_bytes[loc_qs..loc_qe];
    let mut detected_fs: Vec<FrameshiftEvent> = Vec::new();
    let final_orf_vec: Vec<u8>;

    if has_phase_jump {
        // Couple localized jump windows to `attempt_frameshift_repair` in `SeqMode::Codon` (Guardrail #1)
        for &(sub_ts, sub_te, sub_qs, sub_qe) in &local_fs_windows {
            if sub_te >= sub_ts + 30 && sub_qe >= sub_qs + 30 {
                let t_sub = RawSeq {
                    id: target.target_id.clone(),
                    raw_bytes: target.seq_bytes[sub_ts..sub_te].to_vec(),
                };
                let q_sub = RawSeq {
                    id: "query_orf".to_string(),
                    raw_bytes: win_bytes[sub_qs..sub_qe].to_vec(),
                };
                let enc_t = EncodedSeq::from_raw(&t_sub, SeqMode::Codon, gc);
                let enc_q = EncodedSeq::from_raw(&q_sub, SeqMode::Codon, gc);
                if let Some((_rep_q, mut evs, _pen)) = attempt_frameshift_repair(&enc_t, &enc_q, gc)
                {
                    for ev in &mut evs {
                        let o_pos = win_start_oriented + sub_qs + ev.nt_pos;
                        ev.nt_pos = if strand == '+' {
                            o_pos.min(full_q_len)
                        } else {
                            full_q_len.saturating_sub(o_pos)
                        };
                    }
                    detected_fs.extend(evs);
                }
            }
        }
        // Keep raw nucleotides of the query truncated to mod-3 from 5' frame so we never
        // fabricate bases silently; premature stops induced by an expressed frameshift remain visible!
        let mod3_len = 3 * (raw_orf_span.len() / 3);
        final_orf_vec = raw_orf_span[..mod3_len].to_vec();
        loc_qe = loc_qs + mod3_len;
    } else {
        final_orf_vec = raw_orf_span.to_vec();
    }

    let (mut internal_stops, _) = count_internal_stops_nt(&final_orf_vec, gc, true);
    if has_phase_jump && !detected_fs.is_empty() && internal_stops == 0 {
        // An un-repaired phase jump in the expressed transcript disrupts downstream translation frame
        internal_stops = 1;
    }
    let q_fwd = map_oriented_span_to_fwd(loc_qs, loc_qe);

    (
        OrfExtractionInfo {
            start_nt: q_fwd[0],
            end_nt: q_fwd[1],
            len_nt: final_orf_vec.len(),
            internal_stops,
            seq_nt: String::from_utf8_lossy(&final_orf_vec).into_owned(),
        },
        q_fwd,
        [ts, te],
        detected_fs,
    )
}

#[inline]
fn nt_to_2bit(b: u8) -> Option<u32> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

fn localize_self_window<'a>(self_bytes: &'a [u8], orf_bytes: &[u8]) -> (usize, &'a [u8]) {
    if self_bytes.len() <= 2_400
        || self_bytes.len() <= orf_bytes.len() + 600
        || orf_bytes.len() < 15
    {
        return (0, self_bytes);
    }
    let mut kmer_pos: HashMap<u32, usize> = HashMap::with_capacity(orf_bytes.len() / 3);
    for o_pos in (0..=orf_bytes.len() - 15).step_by(3) {
        let mut k = 0u32;
        let mut ok = true;
        for &b in &orf_bytes[o_pos..o_pos + 15] {
            if let Some(v) = nt_to_2bit(b) {
                k = (k << 2) | v;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            kmer_pos.entry(k).or_insert(o_pos);
        }
    }
    if kmer_pos.is_empty() {
        return (0, self_bytes);
    }

    let mask = (1u32 << 30) - 1;
    let mut k = 0u32;
    let mut run = 0usize;
    let mut diags: Vec<isize> = Vec::with_capacity(64);
    for (idx, &b) in self_bytes.iter().enumerate() {
        if let Some(v) = nt_to_2bit(b) {
            k = ((k << 2) | v) & mask;
            run += 1;
            if run >= 15 {
                if let Some(&o_pos) = kmer_pos.get(&k) {
                    let s_pos = idx + 1 - 15;
                    diags.push(s_pos as isize - o_pos as isize);
                    if diags.len() >= 512 {
                        break;
                    }
                }
            }
        } else {
            run = 0;
            k = 0;
        }
    }
    if diags.is_empty() {
        return (0, self_bytes);
    }

    let mid = diags.len() / 2;
    let d_med = *diags.select_nth_unstable(mid).1;
    let mut lo = (d_med - 450).max(0) as usize;
    let mut hi = (d_med + orf_bytes.len() as isize + 450).clamp(0, self_bytes.len() as isize) as usize;

    if lo > 0 && lo < self_bytes.len() && self_bytes[lo - 1] == b'N' {
        while lo > 0 && self_bytes[lo - 1] == b'N' {
            lo -= 1;
        }
        lo = lo.saturating_sub(180);
    }
    if hi < self_bytes.len() && self_bytes[hi] == b'N' {
        while hi < self_bytes.len() && self_bytes[hi] == b'N' {
            hi += 1;
        }
        hi = (hi + 180).min(self_bytes.len());
    }

    if lo < hi {
        (lo, &self_bytes[lo..hi])
    } else {
        (0, self_bytes)
    }
}

fn align_pair_for_posteriors(
    px: &PreparedSeq,
    py: &PreparedSeq,
    gc: &GeneticCode,
    mode: SeqMode,
) -> PairHomologyResult {
    let corridor = build_ngap_aware_corridor(px, py, gc);
    let tables = get_global_regime_tables(mode, gc);
    let (mut res, fwd_state) = evaluate_pair_homology_for_search(
        px,
        py,
        gc,
        &tables,
        Some(corridor),
        true,
        true,
        Vec::new(),
        0.0,
    );
    if let Some(ref fwd) = fwd_state {
        populate_pair_posteriors_for_search(&mut res, fwd, px, py, &tables);
    }
    res
}

/// Evaluate self-anchor consistency against the target species' own genomic projection (`self_seq`).
pub fn verify_self_anchor(
    orf_bytes: &[u8],
    self_bytes: &[u8],
    gc: &GeneticCode,
) -> (SelfAnchorInfo, bool) {
    let self_non_n = self_bytes
        .iter()
        .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
        .count();
    if self_non_n < 60 || orf_bytes.len() < 45 {
        return (
            SelfAnchorInfo {
                compared_nt: 0,
                identity: None,
                n_bases_filled: if self_non_n < 60 { orf_bytes.len() } else { 0 },
                est_t_primary: None,
                frameshift_verdict: None,
            },
            false,
        );
    }

    // Align `self_seq` (x) vs `orf_seq` (y) in `SeqMode::Dna` with `build_ngap_aware_corridor`
    // so arbitrary N-runs (including 100-N scaffold gaps or 1-bp assembly frameshifts) align cleanly!
    let (_win_off, self_slice) = localize_self_window(self_bytes, orf_bytes);
    let raw_self = RawSeq {
        id: "self".to_string(),
        raw_bytes: self_slice.to_vec(),
    };
    let raw_orf = RawSeq {
        id: "orf".to_string(),
        raw_bytes: orf_bytes.to_vec(),
    };
    let enc_self = EncodedSeq::from_raw(&raw_self, SeqMode::Dna, gc);
    let enc_orf = EncodedSeq::from_raw(&raw_orf, SeqMode::Dna, gc);
    let px = PreparedSeq::new(enc_self, gc);
    let py = PreparedSeq::new(enc_orf, gc);
    let res = align_pair_for_posteriors(&px, &py, gc, SeqMode::Dna);

    // Pick best 1-to-1 edge per `idx_x` with posterior >= 0.50
    let mut best_for_x: Vec<Option<(usize, f64)>> = vec![None; self_slice.len()];
    for e in &res.fine_edges {
        if e.posterior >= 0.50 && e.idx_x < self_slice.len() && e.idx_y < orf_bytes.len() {
            if best_for_x[e.idx_x].is_none_or(|(_, p)| e.posterior > p) {
                best_for_x[e.idx_x] = Some((e.idx_y, e.posterior));
            }
        }
    }

    let mut compared = 0usize;
    let mut matches = 0usize;
    let mut first_self = usize::MAX;
    let mut last_self = 0usize;
    let mut first_orf = usize::MAX;
    let mut last_orf = 0usize;
    for (ix, slot) in best_for_x.iter().enumerate() {
        if let Some((iy, _)) = *slot {
            let sb = self_slice[ix];
            let ob = orf_bytes[iy];
            if matches!(sb, b'A' | b'C' | b'G' | b'T') && matches!(ob, b'A' | b'C' | b'G' | b'T')
            {
                compared += 1;
                if sb == ob {
                    matches += 1;
                }
                first_self = first_self.min(ix);
                last_self = last_self.max(ix + 1);
                first_orf = first_orf.min(iy);
                last_orf = last_orf.max(iy + 1);
            }
        }
    }

    let n_filled = if first_self < last_self && first_orf < last_orf {
        self_slice[first_self..last_self]
            .iter()
            .filter(|&&b| b == b'N')
            .count()
            .min(last_orf - first_orf)
    } else {
        0
    };
    let identity = if compared > 0 {
        Some(matches as f64 / compared as f64)
    } else {
        None
    };

    (
        SelfAnchorInfo {
            compared_nt: compared,
            identity,
            n_bases_filled: n_filled,
            est_t_primary: Some(res.est_t_primary),
            frameshift_verdict: None,
        },
        true,
    )
}

/// Adjudicate whether a suspected genomic frameshift at `locus_nt_pos` in `self_seq` is an
/// `ASSEMBLY_OR_TOGA_ARTIFACT` vs `CONFIRMED_EXPRESSED_FRAMESHIFT` vs `INTACT_NO_FRAMESHIFT`.
pub fn adjudicate_frameshift_locus(
    gene_id: &str,
    query_id: &str,
    locus_nt_pos: usize,
    guide_cds_bytes: &[u8],
    self_cds_bytes: &[u8],
    query_orf_bytes: &[u8],
    query_vs_guide_frameshifts: &[FrameshiftEvent],
    gc: &GeneticCode,
) -> FrameshiftAdjudicationRecord {
    let (orf_stops, _) = count_internal_stops_nt(query_orf_bytes, gc, true);

    // 1. If the query mRNA has 0 internal stops and 0 frameshifts vs the intact guide, test whether
    //    aligning `query_orf` (intact ref) against `self_cds` (defective target) detects a
    //    compensating +1/+2 `FrameshiftEvent` near `locus_nt_pos`!
    if orf_stops == 0 && query_vs_guide_frameshifts.is_empty() && query_orf_bytes.len() >= 90 {
        let raw_orf = RawSeq {
            id: "orf".to_string(),
            raw_bytes: query_orf_bytes.to_vec(),
        };
        let raw_self = RawSeq {
            id: "self".to_string(),
            raw_bytes: self_cds_bytes.to_vec(),
        };
        let enc_orf = EncodedSeq::from_raw(&raw_orf, SeqMode::Codon, gc);
        let enc_self = EncodedSeq::from_raw(&raw_self, SeqMode::Codon, gc);

        let self_needs_audit =
            !self_cds_bytes.len().is_multiple_of(3) || enc_self.has_unambiguous_internal_stop;
        if self_needs_audit {
            if let Some((_rep, evs, _pen)) = attempt_frameshift_repair(&enc_orf, &enc_self, gc) {
                if let Some(ev) = evs
                    .iter()
                    .find(|ev| ev.nt_pos.abs_diff(locus_nt_pos) <= 60 && ev.mdl_gain_nats > 0.0)
                {
                    return FrameshiftAdjudicationRecord {
                        gene_id: gene_id.to_string(),
                        query_id: query_id.to_string(),
                        locus_nt_pos,
                        orf_internal_stops: 0,
                        orf_vs_guide_frameshifts: 0,
                        orf_vs_self_compensating_shift: Some(ev.phase_shift),
                        orf_vs_self_fs_mdl_nats: ev.mdl_gain_nats,
                        verdict: FrameshiftVerdict::AssemblyOrTogaArtifact,
                    };
                }
            }
        }

        // Check coverage across `locus_nt_pos ± 24 bp` in DNA alignment to distinguish INTACT vs UNCOVERED
        let win_lo = if self_cds_bytes.len() > 2_400 {
            locus_nt_pos.saturating_sub(query_orf_bytes.len() + 300)
        } else {
            0
        };
        let win_hi = if self_cds_bytes.len() > 2_400 {
            (locus_nt_pos + query_orf_bytes.len() + 300).min(self_cds_bytes.len())
        } else {
            self_cds_bytes.len()
        };
        let raw_self_win = RawSeq {
            id: "self".to_string(),
            raw_bytes: self_cds_bytes[win_lo..win_hi].to_vec(),
        };
        let enc_self_dna = EncodedSeq::from_raw(&raw_self_win, SeqMode::Dna, gc);
        let enc_orf_dna = EncodedSeq::from_raw(&raw_orf, SeqMode::Dna, gc);
        let px = PreparedSeq::new(enc_self_dna, gc);
        let py = PreparedSeq::new(enc_orf_dna, gc);
        let dna_res = align_pair_for_posteriors(&px, &py, gc, SeqMode::Dna);
        let lo = locus_nt_pos.saturating_sub(24);
        let hi = (locus_nt_pos + 24).min(self_cds_bytes.len());
        let left_cov = dna_res.fine_edges.iter().any(|e| {
            let gx = e.idx_x + win_lo;
            e.posterior >= 0.60 && gx >= lo && gx <= locus_nt_pos
        });
        let right_cov = dna_res.fine_edges.iter().any(|e| {
            let gx = e.idx_x + win_lo;
            e.posterior >= 0.60 && gx >= locus_nt_pos && gx < hi
        });
        if left_cov && right_cov {
            return FrameshiftAdjudicationRecord {
                gene_id: gene_id.to_string(),
                query_id: query_id.to_string(),
                locus_nt_pos,
                orf_internal_stops: 0,
                orf_vs_guide_frameshifts: 0,
                orf_vs_self_compensating_shift: None,
                orf_vs_self_fs_mdl_nats: 0.0,
                verdict: FrameshiftVerdict::IntactNoFrameshift,
            };
        }
        return FrameshiftAdjudicationRecord {
            gene_id: gene_id.to_string(),
            query_id: query_id.to_string(),
            locus_nt_pos,
            orf_internal_stops: 0,
            orf_vs_guide_frameshifts: 0,
            orf_vs_self_compensating_shift: None,
            orf_vs_self_fs_mdl_nats: 0.0,
            verdict: FrameshiftVerdict::Uncovered,
        };
    }

    // 2. Query itself carries a frameshift / internal stop relative to guide: verify concordant
    //    0-phase-shift colinearity against `self_cds` across `locus_nt_pos ± 24 bp`!
    let _ = guide_cds_bytes;
    let win_lo = if self_cds_bytes.len() > 2_400 {
        locus_nt_pos.saturating_sub(query_orf_bytes.len() + 300)
    } else {
        0
    };
    let win_hi = if self_cds_bytes.len() > 2_400 {
        (locus_nt_pos + query_orf_bytes.len() + 300).min(self_cds_bytes.len())
    } else {
        self_cds_bytes.len()
    };
    let raw_self = RawSeq {
        id: "self".to_string(),
        raw_bytes: self_cds_bytes[win_lo..win_hi].to_vec(),
    };
    let raw_q = RawSeq {
        id: "q".to_string(),
        raw_bytes: query_orf_bytes.to_vec(),
    };
    let px = PreparedSeq::new(EncodedSeq::from_raw(&raw_self, SeqMode::Dna, gc), gc);
    let py = PreparedSeq::new(EncodedSeq::from_raw(&raw_q, SeqMode::Dna, gc), gc);
    let dna_res = align_pair_for_posteriors(&px, &py, gc, SeqMode::Dna);
    let lo = locus_nt_pos.saturating_sub(24);
    let hi = (locus_nt_pos + 24).min(self_cds_bytes.len());
    let mut left_diag: Option<isize> = None;
    let mut right_diag: Option<isize> = None;
    for e in &dna_res.fine_edges {
        if e.posterior >= 0.70 {
            let gx = e.idx_x + win_lo;
            if gx >= lo && gx + 4 <= locus_nt_pos {
                left_diag = Some(e.idx_y as isize - gx as isize);
            }
            if gx >= locus_nt_pos + 4 && gx < hi {
                right_diag = Some(e.idx_y as isize - gx as isize);
            }
        }
    }
    if let (Some(dl), Some(dr)) = (left_diag, right_diag) {
        if dl == dr && (orf_stops > 0 || !query_vs_guide_frameshifts.is_empty()) {
            return FrameshiftAdjudicationRecord {
                gene_id: gene_id.to_string(),
                query_id: query_id.to_string(),
                locus_nt_pos,
                orf_internal_stops: orf_stops,
                orf_vs_guide_frameshifts: query_vs_guide_frameshifts.len(),
                orf_vs_self_compensating_shift: Some(0),
                orf_vs_self_fs_mdl_nats: 0.0,
                verdict: FrameshiftVerdict::ConfirmedExpressedFrameshift,
            };
        }
    }

    FrameshiftAdjudicationRecord {
        gene_id: gene_id.to_string(),
        query_id: query_id.to_string(),
        locus_nt_pos,
        orf_internal_stops: orf_stops,
        orf_vs_guide_frameshifts: query_vs_guide_frameshifts.len(),
        orf_vs_self_compensating_shift: None,
        orf_vs_self_fs_mdl_nats: 0.0,
        verdict: FrameshiftVerdict::Uncovered,
    }
}

/// Posterior-guided `N`-gap splicing & full-ORF replacement with strict monotonic invariants:
/// - `patched.len() % 3 == 0`
/// - `patched_non_n > orig_non_n`
/// - `internal_stops(patched) == 0` (and `<= internal_stops(orig)`)
pub fn splice_orf_into_defective_cds(
    target_id: &str,
    orig_raw: &[u8],
    orf_raw: &[u8],
    source_query_id: Option<&str>,
    gc: &GeneticCode,
) -> PatchedSequenceResult {
    splice_orf_into_defective_cds_opts(target_id, orig_raw, orf_raw, source_query_id, gc, true)
}

fn splice_orf_into_defective_cds_opts(
    target_id: &str,
    orig_raw: &[u8],
    orf_raw: &[u8],
    source_query_id: Option<&str>,
    gc: &GeneticCode,
    allow_one_sided_internal: bool,
) -> PatchedSequenceResult {
    let orig = sanitize_target_bytes(orig_raw, false);
    let orf = sanitize_target_bytes(orf_raw, false);
    let count_non_n = |s: &[u8]| s.iter().filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T')).count();

    let orig_non_n = count_non_n(&orig);
    let orf_non_n = count_non_n(&orf);
    let (orig_stops, _) = count_internal_stops_nt(&orig, gc, true);
    let (orf_stops, _) = count_internal_stops_nt(&orf, gc, true);

    if orf.is_empty() || !orf.len().is_multiple_of(3) || orf_stops > 0 || orf.contains(&b'N') {
        return PatchedSequenceResult {
            target_id: target_id.to_string(),
            action: PatchAction::SkippedRejected,
            orig_len_nt: orig.len(),
            patched_len_nt: orig.len(),
            orig_non_n,
            patched_non_n: orig_non_n,
            internal_stops: orig_stops,
            patched_seq: String::from_utf8_lossy(&orig).into_owned(),
            source_query_id: source_query_id.map(str::to_string),
        };
    }

    if orig_non_n == 0 {
        return PatchedSequenceResult {
            target_id: target_id.to_string(),
            action: PatchAction::AddedAbsentCds,
            orig_len_nt: orig.len(),
            patched_len_nt: orf.len(),
            orig_non_n: 0,
            patched_non_n: orf_non_n,
            internal_stops: 0,
            patched_seq: String::from_utf8_lossy(&orf).into_owned(),
            source_query_id: source_query_id.map(str::to_string),
        };
    }

    if orf_non_n <= orig_non_n && !orig.contains(&b'N') {
        return PatchedSequenceResult {
            target_id: target_id.to_string(),
            action: PatchAction::SkippedNoGain,
            orig_len_nt: orig.len(),
            patched_len_nt: orig.len(),
            orig_non_n,
            patched_non_n: orig_non_n,
            internal_stops: orig_stops,
            patched_seq: String::from_utf8_lossy(&orig).into_owned(),
            source_query_id: source_query_id.map(str::to_string),
        };
    }

    // Align `orig` (x) vs `orf` (y) using `build_ngap_aware_corridor`.
    // Prefer `SeqMode::Codon` when `orig.len() % 3 == 0` so every anchor edge is exact codon-phase!
    let use_codon = orig.len().is_multiple_of(3);
    let align_mode = if use_codon { SeqMode::Codon } else { SeqMode::Dna };
    let enc_orig = EncodedSeq::from_raw(
        &RawSeq {
            id: "orig".to_string(),
            raw_bytes: orig.clone(),
        },
        align_mode,
        gc,
    );
    let enc_orf = EncodedSeq::from_raw(
        &RawSeq {
            id: "orf".to_string(),
            raw_bytes: orf.clone(),
        },
        align_mode,
        gc,
    );
    let px = PreparedSeq::new(enc_orig, gc);
    let py = PreparedSeq::new(enc_orf, gc);
    let res = align_pair_for_posteriors(&px, &py, gc, align_mode);

    // Collect high-confidence colinear nucleotide anchor pairs `(nt_orig, nt_orf)`
    let step = if use_codon { 3 } else { 1 };
    let mut best_for_x: Vec<Option<(usize, f64)>> = vec![None; px.seq.len()];
    for e in &res.fine_edges {
        if e.posterior >= 0.80 && e.idx_x < px.seq.len() && e.idx_y < py.seq.len() {
            // Only anchor on non-N tokens in `orig`
            let tok_has_n = orig[step * e.idx_x..step * (e.idx_x + 1)].contains(&b'N');
            if !tok_has_n && best_for_x[e.idx_x].is_none_or(|(_, p)| e.posterior > p) {
                best_for_x[e.idx_x] = Some((e.idx_y, e.posterior));
            }
        }
    }
    let mut anchors_nt: Vec<(usize, usize)> = Vec::new();
    for (ix, slot) in best_for_x.into_iter().enumerate() {
        if let Some((iy, _)) = slot {
            let ax = step * ix;
            let ay = step * iy;
            if anchors_nt.last().is_none_or(|&(_, py_a)| ay > py_a) {
                anchors_nt.push((ax, ay));
            }
        }
    }

    let first_non_n = orig.iter().position(|&b| b != b'N').unwrap_or(0);
    let last_non_n = orig
        .iter()
        .rposition(|&b| b != b'N')
        .map(|p| p + 1)
        .unwrap_or(orig.len());

    // Strict full-ORF replacement check (Guardrail #6): never truncate terminal non-N genomic exons!
    if orf_non_n > orig_non_n
        && (orf.len() >= orig.len() || orig_non_n.saturating_mul(2) < orig.len())
        && !anchors_nt.is_empty()
    {
        let first_anchored_x = anchors_nt.first().unwrap().0;
        let last_anchored_x = anchors_nt.last().unwrap().0 + step;
        let covers_5p = first_anchored_x <= first_non_n + 6;
        let covers_3p = last_anchored_x + 6 >= last_non_n
            || (use_codon && last_anchored_x + 9 >= last_non_n);
        if covers_5p && covers_3p {
            return PatchedSequenceResult {
                target_id: target_id.to_string(),
                action: PatchAction::ReplacedFullOrf,
                orig_len_nt: orig.len(),
                patched_len_nt: orf.len(),
                orig_non_n,
                patched_non_n: orf_non_n,
                internal_stops: 0,
                patched_seq: String::from_utf8_lossy(&orf).into_owned(),
                source_query_id: source_query_id.map(str::to_string),
            };
        }
    }

    // Find all internal N-runs `>= 9` bp (plus terminal N-runs if covered by flanking anchor + ORF overhang)
    let mut n_runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < orig.len() {
        if orig[i] == b'N' {
            let s = i;
            while i < orig.len() && orig[i] == b'N' {
                i += 1;
            }
            if i - s >= 9 {
                n_runs.push((s, i));
            }
        } else {
            i += 1;
        }
    }

    if n_runs.is_empty() || anchors_nt.is_empty() {
        return PatchedSequenceResult {
            target_id: target_id.to_string(),
            action: PatchAction::SkippedNoGain,
            orig_len_nt: orig.len(),
            patched_len_nt: orig.len(),
            orig_non_n,
            patched_non_n: orig_non_n,
            internal_stops: orig_stops,
            patched_seq: String::from_utf8_lossy(&orig).into_owned(),
            source_query_id: source_query_id.map(str::to_string),
        };
    }

    // Splice N-runs in-place from right to left so earlier coordinates remain valid
    let mut patched = orig.clone();
    let mut any_spliced = false;
    for &(ns, ne) in n_runs.iter().rev() {
        let left_cands: Vec<(usize, usize)> = anchors_nt
            .iter()
            .copied()
            .filter(|&(ax, _)| ax + step <= ns && ns - ax <= 180)
            .collect();
        let right_cands: Vec<(usize, usize)> = anchors_nt
            .iter()
            .copied()
            .filter(|&(ax, _)| ax >= ne && ax - ne <= 180)
            .collect();

        let diag_support = |cand: (usize, usize), pool: &[(usize, usize)]| -> usize {
            let d = cand.1 as isize - cand.0 as isize;
            pool.iter()
                .filter(|&&(ax, ay)| (ay as isize - ax as isize) == d && ax.abs_diff(cand.0) <= 36)
                .count()
        };

        let mut exact_pair: Option<((usize, usize), (usize, usize))> = None;
        'outer: for &lc in left_cands.iter().rev() {
            let dl = lc.1 as isize - lc.0 as isize;
            for &rc in &right_cands {
                if rc.1 > lc.1 && (rc.1 as isize - rc.0 as isize) == dl {
                    exact_pair = Some((lc, rc));
                    break 'outer;
                }
            }
        }

        let (left_opt, right_opt) = if let Some((lc, rc)) = exact_pair {
            (Some(lc), Some(rc))
        } else {
            let l_best = left_cands
                .iter()
                .rev()
                .find(|&&c| diag_support(c, &left_cands) >= 2)
                .or_else(|| left_cands.last())
                .copied();
            let r_best = right_cands
                .iter()
                .find(|&&c| diag_support(c, &right_cands) >= 2)
                .or_else(|| right_cands.first())
                .copied();
            (l_best, r_best)
        };

        match (left_opt, right_opt) {
            (Some((ax_l, ay_l)), Some((ax_r, ay_r))) if ay_r > ay_l && ax_r > ax_l => {
                let self_span = ax_r - ax_l;
                let orf_span = ay_r - ay_l;
                if !orf_span.abs_diff(self_span).is_multiple_of(3) {
                    continue;
                }
                let rep = &orf[ay_l..ay_r];
                if rep.contains(&b'N') {
                    continue;
                }
                if orf_span == self_span {
                    // Exact-length bridge: fill ONLY `'N'` bases inside `[ax_l..ax_r]`, preserving extant non-N flanking SNPs!
                    let mut filled = 0usize;
                    for off in 0..self_span {
                        if patched[ax_l + off] == b'N' {
                            patched[ax_l + off] = rep[off];
                            filled += 1;
                        }
                    }
                    if filled >= 9 {
                        any_spliced = true;
                    }
                } else {
                    // Variable-length exon across a placeholder N-run: splice codon-aligned `[ax_l..ax_r)`
                    let mut cand = Vec::with_capacity(patched.len() - self_span + orf_span);
                    cand.extend_from_slice(&patched[..ax_l]);
                    cand.extend_from_slice(rep);
                    cand.extend_from_slice(&patched[ax_r..]);
                    if cand.len().is_multiple_of(3) {
                        let (st, _) = count_internal_stops_nt(&cand, gc, true);
                        if st <= orig_stops {
                            patched = cand;
                            any_spliced = true;
                        }
                    }
                }
            }
            // Terminal 5' N-run `[0..ne)` with right anchor `(ax_r, ay_r)`
            (None, Some((ax_r, ay_r))) if ns == 0 && ay_r >= 9 => {
                let take = (ay_r / 3) * 3;
                if take > 0 && (take + patched.len() - ax_r).is_multiple_of(3) {
                    let rep = &orf[ay_r - take..ay_r];
                    if !rep.contains(&b'N') {
                        let mut cand = Vec::with_capacity(take + patched.len() - ax_r);
                        cand.extend_from_slice(rep);
                        cand.extend_from_slice(&patched[ax_r..]);
                        let (st, _) = count_internal_stops_nt(&cand, gc, true);
                        if st <= orig_stops && count_non_n(&cand) > count_non_n(&patched) {
                            patched = cand;
                            any_spliced = true;
                        }
                    }
                }
            }
            // Internal N-run `[ns..ne)` with right anchor only: coordinate- & length-preserving partial fill
            (None, Some((ax_r, ay_r))) if allow_one_sided_internal && ns > 0 => {
                let flank_r = ax_r - ne;
                if ay_r > flank_r {
                    let orf_ne = ay_r - flank_r;
                    let (mut cmp, mut eq) = (0usize, 0usize);
                    for (&pb, &ob) in patched[ne..ax_r].iter().zip(&orf[orf_ne..ay_r]) {
                        if pb != b'N' {
                            cmp += 1;
                            if pb == ob {
                                eq += 1;
                            }
                        }
                    }
                    let flank_ok = cmp == 0 || eq * 20 >= cmp * 19;
                    let avail = orf_ne.saturating_sub(9).min(ne - ns);
                    let fill = (avail / 3) * 3;
                    if flank_ok && fill >= 9 {
                        let rep = &orf[orf_ne - fill..orf_ne];
                        if !rep.contains(&b'N') {
                            let mut cand = patched.clone();
                            let dst_start = ne - fill;
                            let mut filled = 0usize;
                            for off in 0..fill {
                                if cand[dst_start + off] == b'N' {
                                    cand[dst_start + off] = rep[off];
                                    filled += 1;
                                }
                            }
                            if filled >= 9 && count_internal_stops_nt(&cand, gc, true).0 <= orig_stops
                            {
                                patched = cand;
                                any_spliced = true;
                            }
                        }
                    }
                }
            }
            // Terminal 3' N-run `[ns..orig.len())` with left anchor `(ax_l, ay_l)`
            (Some((ax_l, ay_l)), None) if ne == orig.len() && orf.len() > ay_l + 9 => {
                let avail = ((orf.len() - ay_l) / 3) * 3;
                if avail > 0 && (ax_l + avail).is_multiple_of(3) {
                    let rep = &orf[ay_l..ay_l + avail];
                    if !rep.contains(&b'N') {
                        let mut cand = Vec::with_capacity(ax_l + avail);
                        cand.extend_from_slice(&patched[..ax_l]);
                        cand.extend_from_slice(rep);
                        let (st, _) = count_internal_stops_nt(&cand, gc, true);
                        if st <= orig_stops && count_non_n(&cand) > count_non_n(&patched) {
                            patched = cand;
                            any_spliced = true;
                        }
                    }
                }
            }
            // Internal N-run `[ns..ne)` with left anchor only: coordinate- & length-preserving partial fill
            (Some((ax_l, ay_l)), None) if allow_one_sided_internal && ne < orig.len() => {
                let flank_l = ns - ax_l;
                if orf.len() > ay_l + flank_l {
                    let orf_ns = ay_l + flank_l;
                    let (mut cmp, mut eq) = (0usize, 0usize);
                    for (&pb, &ob) in patched[ax_l..ns].iter().zip(&orf[ay_l..orf_ns]) {
                        if pb != b'N' {
                            cmp += 1;
                            if pb == ob {
                                eq += 1;
                            }
                        }
                    }
                    let flank_ok = cmp == 0 || eq * 20 >= cmp * 19;
                    let avail = orf.len().saturating_sub(orf_ns + 9).min(ne - ns);
                    let fill = (avail / 3) * 3;
                    if flank_ok && fill >= 9 {
                        let rep = &orf[orf_ns..orf_ns + fill];
                        if !rep.contains(&b'N') {
                            let mut cand = patched.clone();
                            let mut filled = 0usize;
                            for off in 0..fill {
                                if cand[ns + off] == b'N' {
                                    cand[ns + off] = rep[off];
                                    filled += 1;
                                }
                            }
                            if filled >= 9 && count_internal_stops_nt(&cand, gc, true).0 <= orig_stops
                            {
                                patched = cand;
                                any_spliced = true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let patched_non_n = count_non_n(&patched);
    let (patched_stops, _) = count_internal_stops_nt(&patched, gc, true);
    if !any_spliced
        || !patched.len().is_multiple_of(3)
        || patched_non_n <= orig_non_n
        || patched_stops > orig_stops
    {
        return PatchedSequenceResult {
            target_id: target_id.to_string(),
            action: PatchAction::SkippedNoGain,
            orig_len_nt: orig.len(),
            patched_len_nt: orig.len(),
            orig_non_n,
            patched_non_n: orig_non_n,
            internal_stops: orig_stops,
            patched_seq: String::from_utf8_lossy(&orig).into_owned(),
            source_query_id: source_query_id.map(str::to_string),
        };
    }

    PatchedSequenceResult {
        target_id: target_id.to_string(),
        action: PatchAction::SplicedNgapInplace,
        orig_len_nt: orig.len(),
        patched_len_nt: patched.len(),
        orig_non_n,
        patched_non_n,
        internal_stops: patched_stops,
        patched_seq: String::from_utf8_lossy(&patched).into_owned(),
        source_query_id: source_query_id.map(str::to_string),
    }
}

/// Horizon bubble adjudication (`VALIDATED_CLADE_EXON` | `PROJECTION_ARTIFACT` | `SPLICE_SKIP_OR_ISOFORM` | `INDETERMINATE`).
pub fn adjudicate_horizon_bubble(
    spec: &HorizonBubbleSpec,
    query_id: &str,
    query_orf_str: &str,
    gc: &GeneticCode,
) -> HorizonBubbleAdjudication {
    let q_bytes = sanitize_target_bytes(query_orf_str.as_bytes(), false);
    let self_bub = sanitize_target_bytes(spec.self_bubble_seq.as_bytes(), false);
    let other_bub = sanitize_target_bytes(spec.other_bubble_seq.as_bytes(), false);
    let left_flank = spec
        .left_flank_seq
        .as_deref()
        .map(|s| sanitize_target_bytes(s.as_bytes(), false))
        .unwrap_or_default();
    let right_flank = spec
        .right_flank_seq
        .as_deref()
        .map(|s| sanitize_target_bytes(s.as_bytes(), false))
        .unwrap_or_default();

    let tables_dna = get_global_regime_tables(SeqMode::Dna, gc);
    let mut q_bub_start = 0usize;
    let mut q_bub_end = q_bytes.len();
    let mut left_post = 0.0f64;
    let mut right_post = 0.0f64;
    let mut has_both_flanks = false;

    if !left_flank.is_empty() && !right_flank.is_empty() && !q_bytes.is_empty() {
        has_both_flanks = true;
        // Concatenate `left_flank + right_flank` as a splice-junction probe AND align each flank
        let py = PreparedSeq::new(
            EncodedSeq::from_raw(
                &RawSeq {
                    id: "q".to_string(),
                    raw_bytes: q_bytes.clone(),
                },
                SeqMode::Dna,
                gc,
            ),
            gc,
        );
        let px_l = PreparedSeq::new(
            EncodedSeq::from_raw(
                &RawSeq {
                    id: "lf".to_string(),
                    raw_bytes: left_flank.clone(),
                },
                SeqMode::Dna,
                gc,
            ),
            gc,
        );
        let px_r = PreparedSeq::new(
            EncodedSeq::from_raw(
                &RawSeq {
                    id: "rf".to_string(),
                    raw_bytes: right_flank.clone(),
                },
                SeqMode::Dna,
                gc,
            ),
            gc,
        );
        let (res_l, _) = evaluate_pair_homology_prepared_with_corridor(
            &px_l, &py, gc, &tables_dna, None, true, Vec::new(), 0.0,
        );
        let (res_r, _) = evaluate_pair_homology_prepared_with_corridor(
            &px_r, &py, gc, &tables_dna, None, true, Vec::new(), 0.0,
        );

        // Locate right edge of left flank in query and left edge of right flank in query
        let mut l_end_q: Option<usize> = None;
        for e in &res_l.fine_edges {
            if e.idx_x + 12 >= left_flank.len() && e.posterior > left_post {
                left_post = e.posterior;
            }
            if e.posterior >= 0.65 && e.idx_x + 6 >= left_flank.len() {
                let cand_end = e.idx_y + (left_flank.len() - e.idx_x);
                l_end_q = Some(l_end_q.map_or(cand_end, |prev| prev.max(cand_end)));
            }
        }
        let mut r_start_q: Option<usize> = None;
        for e in &res_r.fine_edges {
            if e.idx_x < 12 && e.posterior > right_post {
                right_post = e.posterior;
            }
            if e.posterior >= 0.65 && e.idx_x < 6 {
                let cand_start = e.idx_y.saturating_sub(e.idx_x);
                r_start_q = Some(r_start_q.map_or(cand_start, |prev| prev.min(cand_start)));
            }
        }
        if let (Some(ls), Some(rs)) = (l_end_q, r_start_q) {
            q_bub_start = ls.min(q_bytes.len());
            q_bub_end = rs.min(q_bytes.len()).max(q_bub_start);
        }
    } else if let (Some(bs), Some(be)) = (spec.target_bubble_start_nt, spec.target_bubble_end_nt) {
        q_bub_start = bs.min(q_bytes.len());
        q_bub_end = be.min(q_bytes.len()).max(q_bub_start);
    }

    let q_bub_slice = &q_bytes[q_bub_start..q_bub_end];
    if has_both_flanks && left_post >= 0.80 && right_post >= 0.80 && q_bub_slice.len() < 9 {
        return HorizonBubbleAdjudication {
            gene_id: spec.gene_id.clone(),
            bubble_idx: spec.bubble_idx,
            query_id: query_id.to_string(),
            mdl_self_nats: 0.0,
            mdl_other_nats: 0.0,
            delta_self_minus_other_nats: 0.0,
            left_flank_posterior: left_post,
            right_flank_posterior: right_post,
            query_bubble_len_nt: q_bub_slice.len(),
            verdict: BubbleVerdict::SpliceSkipOrIsoform.as_str().to_string(),
        };
    }

    let score_seg = |bub: &[u8]| -> f64 {
        if bub.is_empty() || q_bub_slice.is_empty() {
            return -2.0;
        }
        let mode = if bub.len().is_multiple_of(3) && q_bub_slice.len().is_multiple_of(3) {
            SeqMode::Codon
        } else {
            SeqMode::Dna
        };
        let tbl = get_global_regime_tables(mode, gc);
        let px = PreparedSeq::new(
            EncodedSeq::from_raw(
                &RawSeq {
                    id: "b".to_string(),
                    raw_bytes: bub.to_vec(),
                },
                mode,
                gc,
            ),
            gc,
        );
        let py = PreparedSeq::new(
            EncodedSeq::from_raw(
                &RawSeq {
                    id: "qb".to_string(),
                    raw_bytes: q_bub_slice.to_vec(),
                },
                mode,
                gc,
            ),
            gc,
        );
        let (r, _) = evaluate_pair_homology_prepared_with_corridor(
            &px,
            &py,
            gc,
            &tbl,
            Some(CorridorBounds::full(px.seq.len(), py.seq.len())),
            false,
            Vec::new(),
            0.0,
        );
        r.mdl_gain_nats
    };

    let mdl_self = score_seg(&self_bub);
    let mdl_other = score_seg(&other_bub);
    let delta = mdl_self - mdl_other;
    let verdict = if delta >= 10.0 && mdl_self > 0.0 {
        BubbleVerdict::ValidatedCladeExon
    } else if -delta >= 10.0 && mdl_other > 0.0 {
        BubbleVerdict::ProjectionArtifact
    } else {
        BubbleVerdict::Indeterminate
    };

    HorizonBubbleAdjudication {
        gene_id: spec.gene_id.clone(),
        bubble_idx: spec.bubble_idx,
        query_id: query_id.to_string(),
        mdl_self_nats: mdl_self,
        mdl_other_nats: mdl_other,
        delta_self_minus_other_nats: delta,
        left_flank_posterior: left_post,
        right_flank_posterior: right_post,
        query_bubble_len_nt: q_bub_slice.len(),
        verdict: verdict.as_str().to_string(),
    }
}

// -----------------------------------------------------------------------------
// Main Search Engine (`SearchEngine` & Batch Execution)
// -----------------------------------------------------------------------------

pub struct SearchAuxDbs {
    /// `logical_gene_id -> sanitized self genomic CDS bytes`
    pub self_anchors: HashMap<String, Vec<u8>>,
    /// `logical_gene_id -> Vec<(contam_label, sanitized contam CDS bytes)>`
    pub contam_db: HashMap<String, Vec<(String, Vec<u8>)>>,
}

impl SearchAuxDbs {
    pub fn empty() -> Self {
        Self {
            self_anchors: HashMap::new(),
            contam_db: HashMap::new(),
        }
    }

    pub fn from_raw_fastas(self_seqs: &[RawSeq], contam_seqs: &[RawSeq], is_protein: bool) -> Self {
        let mut self_anchors = HashMap::with_capacity(self_seqs.len());
        for s in self_seqs {
            let clean = sanitize_target_bytes(&s.raw_bytes, is_protein);
            self_anchors.insert(split_logical_gene_id(&s.id), clean);
        }
        let mut contam_db: HashMap<String, Vec<(String, Vec<u8>)>> = HashMap::new();
        for s in contam_seqs {
            let clean = sanitize_target_bytes(&s.raw_bytes, is_protein);
            if clean.is_empty() {
                continue;
            }
            // Support `>ENST...#GENE::hg38`, `>hg38|ENST...#GENE`, or exact `>ENST...#GENE`
            let (gid, label) = if let Some((g, l)) = s.id.split_once("::") {
                (g.to_string(), l.to_string())
            } else if let Some((l, g)) = s.id.split_once('|') {
                (g.to_string(), l.to_string())
            } else {
                (s.id.clone(), s.id.clone())
            };
            contam_db.entry(gid).or_default().push((label, clean));
        }
        Self {
            self_anchors,
            contam_db,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct SearchPerfStats {
    enabled: bool,
    stage1_us: std::sync::atomic::AtomicU64,
    phase_a_us: std::sync::atomic::AtomicU64,
    phase_b_us: std::sync::atomic::AtomicU64,
    orf_us: std::sync::atomic::AtomicU64,
    queries_with_chains: std::sync::atomic::AtomicU64,
    codon_fast_q: std::sync::atomic::AtomicU64,
    hybrid_fall_q: std::sync::atomic::AtomicU64,
    phase_a_evals: std::sync::atomic::AtomicU64,
    phase_b_evals: std::sync::atomic::AtomicU64,
}

pub struct SearchContext<'a> {
    pub index: &'a SquintIndex,
    pub opts: SearchOptions,
    pub aux: &'a SearchAuxDbs,
    eff_mode: SeqMode,
    gc: GeneticCode,
    target_cache: ShardedTargetCache,
    #[cfg(not(target_arch = "wasm32"))]
    perf: SearchPerfStats,
}

impl<'a> SearchContext<'a> {
    pub fn new(index: &'a SquintIndex, mut opts: SearchOptions, aux: &'a SearchAuxDbs) -> Self {
        opts.min_mdl = opts.min_mdl.max(1e-6);
        if opts.min_margin > 0.0 && opts.max_candidates < 2 {
            opts.max_candidates = 2;
        }
        opts.max_candidates = opts.max_candidates.max(1);
        opts.top_k = opts.top_k.max(1);
        let mito = opts.mito_tga_trp || index.opts.mito_tga_trp;
        opts.mito_tga_trp = mito;
        let gc = if mito {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let eff_mode = opts.mode.unwrap_or(index.opts.mode);
        let target_cache = ShardedTargetCache::new(eff_mode, gc.clone(), 256);
        Self {
            index,
            opts,
            aux,
            eff_mode,
            gc,
            target_cache,
            #[cfg(not(target_arch = "wasm32"))]
            perf: SearchPerfStats {
                enabled: std::env::var("SQUINT_PROFILE_SEARCH").is_ok_and(|v| v == "1"),
                ..Default::default()
            },
        }
    }

    pub fn search_batch(&self, queries: &[QueryRecord]) -> Vec<SearchHitRecord> {
        let per_query: Vec<Vec<SearchHitRecord>> = queries
            .par_iter()
            .map(|q| self.search_one_query(q))
            .collect();
        let total: usize = per_query.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for mut hits in per_query {
            flat.append(&mut hits);
        }
        flat
    }

    pub fn search_one_query(&self, q: &QueryRecord) -> Vec<SearchHitRecord> {
        if q.raw_bytes.is_empty() || q.raw_bytes.len() < self.opts.min_len {
            return Vec::new();
        }
        if self.opts.min_ka > 0.0 && !q.ka.is_some_and(|v| v >= self.opts.min_ka) {
            return Vec::new();
        }

        let mut rc_opt: Option<Vec<u8>> = None;
        #[cfg(not(target_arch = "wasm32"))]
        let ts1 = self.perf.enabled.then(std::time::Instant::now);
        let mut chains = find_stage1_candidates(
            self.index,
            &q.raw_bytes,
            &mut rc_opt,
            self.eff_mode,
            self.opts.seed_mode,
            self.opts.strand,
            self.opts.max_candidates,
        );
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = ts1 {
            self.perf.stage1_us.fetch_add(
                t.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if chains.is_empty() {
            return Vec::new();
        }
        // Prune weak background noise chains upfront when `top_k == 1` and a strong primary chain (`>= 120`) exists
        if self.opts.top_k == 1 && chains.len() > 1 && chains[0].score >= 120.0 {
            let best_sc = chains[0].score;
            let best_gid = self.index.targets[chains[0].target_idx as usize]
                .logical_gene_id
                .clone();
            chains.retain(|ch| {
                let gid = self.index.targets[ch.target_idx as usize]
                    .logical_gene_id
                    .as_str();
                gid == best_gid || ch.score >= 0.15 * best_sc || ch.anchors.len() >= 3
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.perf.enabled {
            self.perf
                .queries_with_chains
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let tpa = self.perf.enabled.then(std::time::Instant::now);

        let q_len = q.raw_bytes.len();
        // Only treat as a partial-tract gene-conversion tie when >= 2 distinct genes tie closely in Stage 1
        // and the query is shorter than 75% of the top competing targets.
        let is_partial_conversion_tie = if chains.len() >= 2 {
            let g0 = self.index.targets[chains[0].target_idx as usize]
                .logical_gene_id
                .as_str();
            let top_rival = chains.iter().skip(1).find(|ch| {
                self.index.targets[ch.target_idx as usize]
                    .logical_gene_id
                    .as_str()
                    != g0
            });
            if let Some(riv) = top_rival {
                let max_t2 = self.index.targets[chains[0].target_idx as usize]
                    .seq_bytes
                    .len()
                    .max(self.index.targets[riv.target_idx as usize].seq_bytes.len());
                let span0 = chains[0].q_end.saturating_sub(chains[0].q_start);
                riv.score >= 0.95 * chains[0].score
                    && span0.saturating_mul(4) < max_t2.saturating_mul(3)
            } else {
                false
            }
        } else {
            false
        };

        let use_codon_fastpath = self.eff_mode == SeqMode::Hybrid
            && !is_partial_conversion_tie
            && {
                let ch = &chains[0];
                if ch.anchors.len() < 2 {
                    false
                } else {
                    let f0 = (ch.anchors[0].1 + 3 - (ch.anchors[0].0 % 3)) % 3;
                    let mut all_mod3 = true;
                    for &(tp, qp) in &ch.anchors[1..] {
                        if (qp + 3 - (tp % 3)) % 3 != f0 {
                            all_mod3 = false;
                            break;
                        }
                    }
                    if all_mod3 {
                        for w in ch.anchors.windows(2) {
                            let dt = w[1].0 - w[0].0;
                            let dq = w[1].1 - w[0].1;
                            let drift = dt.abs_diff(dq);
                            if !drift.is_multiple_of(3) || drift > 900 || dt > 3000 || dq > 3000 {
                                all_mod3 = false;
                                break;
                            }
                        }
                    }
                    if !all_mod3 {
                        false
                    } else {
                        ch.anchors.iter().any(|&(tp, qp)| qp >= (tp % 3))
                            && ch.q_end.saturating_sub(ch.q_start) >= 24
                    }
                }
            };
        #[cfg(not(target_arch = "wasm32"))]
        if self.perf.enabled {
            if use_codon_fastpath {
                self.perf
                    .codon_fast_q
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.perf
                    .hybrid_fall_q
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        let query_eval_mode = if use_codon_fastpath {
            SeqMode::Codon
        } else {
            self.eff_mode
        };
        let tables_opt = if query_eval_mode != SeqMode::Hybrid {
            Some(get_global_regime_tables(query_eval_mode, &self.gc))
        } else {
            None
        };

        let mut evals: Vec<EvaluatedCandidate> = Vec::with_capacity(chains.len());
        let mut best_gene_dl1 = f64::NEG_INFINITY;
        let mut best_gene_id: &str = "";
        let mut second_gene_dl2 = 0.0f64;

        for ch in &chains {
            let target = &self.index.targets[ch.target_idx as usize];
            let cand_gid = target.logical_gene_id.as_str();
            // When `top_k == 1` and a strong primary ortholog (`>= 120` nats) is already established,
            // skip weak background noise chains or saturated (`ortho_q == 60`) ultra-weak paralogs.
            if self.opts.top_k == 1 && best_gene_dl1 >= 120.0 && cand_gid != best_gene_id {
                let top_sc = chains[0].score;
                let weak_noise = !ch.used_aa6 && ch.anchors.len() <= 3 && ch.score < 0.25 * top_sc;
                let orthoq_sat = second_gene_dl2 > 0.0
                    && best_gene_dl1 - second_gene_dl2 >= 30.0
                    && ch.score < 0.30 * top_sc;
                if weak_noise || orthoq_sat {
                    continue;
                }
            }

            let oriented_q: &[u8] = if ch.strand == '+' {
                &q.raw_bytes
            } else {
                rc_opt.get_or_insert_with(|| reverse_complement_nt(&q.raw_bytes))
            };
            let t_len = target.seq_bytes.len();
            // Bound unseeded flank extension around the Stage-1 anchor span so long non-coding UTRs or
            // partial exon fragments never drag thousands of unrelated bases into Stage-2 DP!
            let max_unseeded = if ch.used_aa6 {
                self.opts.flank_bp + 240
            } else {
                self.opts.flank_bp + 60
            };
            let q_avail_5p = ch.q_start;
            let q_avail_3p = oriented_q.len().saturating_sub(ch.q_end);
            let ext_5p = ch.t_start.min(q_avail_5p + 45).min(max_unseeded) + 45;
            let ext_3p = t_len
                .saturating_sub(ch.t_end)
                .min(q_avail_3p + 45)
                .min(max_unseeded)
                + 45;
            let mut win_start = ch.q_start.saturating_sub(ext_5p);
            let mut win_end = (ch.q_end + ext_3p).min(oriented_q.len());
            if win_end <= win_start {
                continue;
            }
            // Snap query window length `(win_end - win_start)` to a multiple of 48 bp (16 codons) whenever
            // contig room permits, collapsing `Z_path(ly, lx)` length-partition cache keys by 48x!
            let cur_wlen = win_end - win_start;
            let rem48 = cur_wlen % 48;
            if rem48 != 0 {
                let need = 48 - rem48;
                let add_r = need.min(oriented_q.len() - win_end);
                win_end += add_r;
                let rem_need = need - add_r;
                if rem_need > 0 && win_start >= rem_need {
                    win_start -= rem_need;
                }
            }
            let win_slice = &oriented_q[win_start..win_end];

            // Target-side window localization whenever target exceeds the plausible homologous span by > 180 bp:
            let is_nt_coding = matches!(query_eval_mode, SeqMode::Hybrid | SeqMode::Codon);
            let q_left_span = ch.q_start.saturating_sub(win_start) + 60;
            let q_right_span = win_end.saturating_sub(ch.q_end) + 60;
            let raw_ts = ch.t_start.saturating_sub(q_left_span);
            let raw_te = (ch.t_end + q_right_span).min(t_len);
            let (t_win_start, t_win_end) = if t_len > (raw_te - raw_ts) + 180 {
                if is_nt_coding {
                    let mut ts3 = 3 * (raw_ts / 3);
                    let mut te3 = (3 * ((raw_te + 2) / 3)).min(t_len);
                    let t_rem48 = (te3.saturating_sub(ts3)) % 48;
                    if t_rem48 != 0 {
                        let need = 48 - t_rem48;
                        let add_r = (3 * (need / 3)).min(t_len - te3);
                        te3 += add_r;
                        let rem_n = need.saturating_sub(add_r);
                        if rem_n > 0 && ts3 >= rem_n {
                            ts3 -= 3 * (rem_n / 3);
                        }
                    }
                    (ts3, te3.max((ts3 + 3).min(t_len)))
                } else {
                    (raw_ts, raw_te.max((raw_ts + 1).min(t_len)))
                }
            } else {
                (0, t_len)
            };
            let use_full_target = t_win_start == 0 && t_win_end == t_len;
            let t_slice = &target.seq_bytes[t_win_start..t_win_end];

            match query_eval_mode {
                SeqMode::Hybrid => {
                    let local_hints: Vec<(usize, usize)> = ch
                        .anchors
                        .iter()
                        .filter_map(|&(tp, qp)| {
                            (tp >= t_win_start
                                && tp < t_win_end
                                && qp >= win_start
                                && qp < win_end)
                                .then_some((tp - t_win_start, qp - win_start))
                        })
                        .collect();
                    let has_hint = !local_hints.is_empty();
                    let (px_arc, hc_opt): (Arc<PreparedSeq>, Option<Arc<HybridTargetCache>>) =
                        if use_full_target && t_len <= 4_500 {
                            let cached_t = self.target_cache.get_or_build(target);
                            (Arc::clone(&cached_t.prep), cached_t.hybrid_cache.clone())
                        } else {
                            let raw_t = RawSeq {
                                id: target.target_id.clone(),
                                raw_bytes: t_slice.to_vec(),
                            };
                            let enc_t = EncodedSeq::from_raw(&raw_t, SeqMode::Hybrid, &self.gc);
                            let p = Arc::new(if has_hint {
                                PreparedSeq::new_without_seeds(enc_t, &self.gc)
                            } else {
                                PreparedSeq::new(enc_t, &self.gc)
                            });
                            (p, None)
                        };
                    let q_raw = RawSeq {
                        id: q.id.clone(),
                        raw_bytes: win_slice.to_vec(),
                    };
                    let enc_q = EncodedSeq::from_raw(&q_raw, SeqMode::Hybrid, &self.gc);
                    let py = if has_hint {
                        PreparedSeq::new_without_seeds(enc_q, &self.gc)
                    } else {
                        PreparedSeq::new(enc_q, &self.gc)
                    };

                    if self.opts.top_k == 1 && second_gene_dl2 > 0.0 && cand_gid != best_gene_id {
                        let kraft_max_dl = 0.5 * (px_arc.l0_nats + py.l0_nats);
                        if kraft_max_dl <= second_gene_dl2 {
                            continue;
                        }
                    }

                    let corridor = if has_hint {
                        build_corridor_from_seed_hints_prepared(&px_arc, &py, &local_hints)
                    } else {
                        build_anchor_corridor(&px_arc, &py, &self.gc)
                    };
                    let fuse_sole_hybrid = has_hint && chains.len() == 1;
                    let (res, fwd_state) = evaluate_hybrid_pair_homology_for_search(
                        &px_arc,
                        hc_opt.as_deref(),
                        &py,
                        &self.gc,
                        Some(corridor),
                        fuse_sole_hybrid,
                        Vec::new(),
                        0.0,
                    );
                    let dl = res.mdl_gain_nats;
                    if cand_gid == best_gene_id || best_gene_id.is_empty() {
                        if dl > best_gene_dl1 {
                            best_gene_dl1 = dl;
                            best_gene_id = cand_gid;
                        }
                    } else if dl > best_gene_dl1 {
                        second_gene_dl2 = second_gene_dl2.max(best_gene_dl1);
                        best_gene_dl1 = dl;
                        best_gene_id = cand_gid;
                    } else if dl > second_gene_dl2 {
                        second_gene_dl2 = dl;
                    }
                    evals.push(EvaluatedCandidate {
                        target_idx: ch.target_idx,
                        strand: ch.strand,
                        eval_mode: SeqMode::Hybrid,
                        win_start,
                        win_end,
                        t_win_start,
                        t_win_end,
                        frame_in_win: 0,
                        px: px_arc,
                        hybrid_cache: hc_opt,
                        py,
                        res,
                        fwd_state,
                    });
                }
                SeqMode::Codon => {
                    let frame_in_win = dominant_frame_offset_in_win(&ch.anchors, win_start);
                    if win_slice.len() < frame_in_win + 9 {
                        continue;
                    }
                    let local_hints: Vec<(usize, usize)> = ch
                        .anchors
                        .iter()
                        .filter_map(|&(tp, qp)| {
                            let local_q = qp.checked_sub(win_start)?;
                            let f = (local_q + 3 - (tp % 3)) % 3;
                            (f == frame_in_win
                                && tp >= t_win_start
                                && tp < t_win_end
                                && qp >= win_start + frame_in_win
                                && qp < win_end)
                                .then_some((
                                    (tp - t_win_start) / 3,
                                    (qp - win_start - frame_in_win) / 3,
                                ))
                        })
                        .collect();
                    let has_hint = !local_hints.is_empty();
                    let px_arc: Arc<PreparedSeq> = if use_full_target {
                        if self.eff_mode == SeqMode::Codon && !has_hint {
                            Arc::clone(&self.target_cache.get_or_build(target).prep)
                        } else {
                            self.target_cache.get_or_build_codon_fast(target)
                        }
                    } else {
                        let raw_t = RawSeq {
                            id: target.target_id.clone(),
                            raw_bytes: t_slice.to_vec(),
                        };
                        let enc_t = EncodedSeq::from_raw(&raw_t, SeqMode::Codon, &self.gc);
                        Arc::new(if has_hint {
                            PreparedSeq::new_without_seeds(enc_t, &self.gc)
                        } else {
                            PreparedSeq::new(enc_t, &self.gc)
                        })
                    };
                    let cod_len = 3 * ((win_slice.len() - frame_in_win) / 3);
                    let cod_slice = &win_slice[frame_in_win..frame_in_win + cod_len];
                    let mut cod_bytes = cod_slice.to_vec();
                    if use_codon_fastpath {
                        // Replace UTR/terminal stop triplets outside the sense ORF with neutral `NNN`
                        // so 5'/3' UTR stops never trigger spurious frameshift repair or Gln/Trp fallback!
                        let n_cod = cod_bytes.len() / 3;
                        for c in 0..n_cod {
                            if is_unambiguous_stop_triplet_bytes(
                                cod_bytes[3 * c],
                                cod_bytes[3 * c + 1],
                                cod_bytes[3 * c + 2],
                                &self.gc,
                            ) {
                                cod_bytes[3 * c] = b'N';
                                cod_bytes[3 * c + 1] = b'N';
                                cod_bytes[3 * c + 2] = b'N';
                            }
                        }
                    }
                    let q_raw = RawSeq {
                        id: q.id.clone(),
                        raw_bytes: cod_bytes,
                    };
                    let mut enc_q = EncodedSeq::from_raw(&q_raw, SeqMode::Codon, &self.gc);
                    let mut fs_events = Vec::new();
                    let mut fs_pen = 0.0;
                    if !use_codon_fastpath && (enc_q.has_unambiguous_internal_stop || ch.used_aa6) {
                        if let Some((rep_q, evs, pen)) =
                            attempt_frameshift_repair(&px_arc.seq, &enc_q, &self.gc)
                        {
                            enc_q = rep_q;
                            fs_events = evs;
                            fs_pen = pen;
                        }
                    }
                    let py = if has_hint {
                        PreparedSeq::new_without_seeds(enc_q, &self.gc)
                    } else {
                        PreparedSeq::new(enc_q, &self.gc)
                    };

                    if self.opts.top_k == 1 && second_gene_dl2 > 0.0 && cand_gid != best_gene_id {
                        let kraft_max_dl = 0.5 * (px_arc.l0_nats + py.l0_nats);
                        if kraft_max_dl <= second_gene_dl2 {
                            continue;
                        }
                    }

                    let corridor = if has_hint {
                        build_corridor_from_seed_hints_prepared(&px_arc, &py, &local_hints)
                    } else {
                        build_anchor_corridor(&px_arc, &py, &self.gc)
                    };
                    let fuse_sole = use_codon_fastpath && has_hint && chains.len() == 1;
                    let (res, fwd_state) = evaluate_pair_homology_for_search(
                        &px_arc,
                        &py,
                        &self.gc,
                        tables_opt.as_ref().unwrap(),
                        Some(corridor),
                        has_hint,
                        fuse_sole,
                        fs_events,
                        fs_pen,
                    );
                    let dl = res.mdl_gain_nats;
                    if cand_gid == best_gene_id || best_gene_id.is_empty() {
                        if dl > best_gene_dl1 {
                            best_gene_dl1 = dl;
                            best_gene_id = cand_gid;
                        }
                    } else if dl > best_gene_dl1 {
                        second_gene_dl2 = second_gene_dl2.max(best_gene_dl1);
                        best_gene_dl1 = dl;
                        best_gene_id = cand_gid;
                    } else if dl > second_gene_dl2 {
                        second_gene_dl2 = dl;
                    }
                    evals.push(EvaluatedCandidate {
                        target_idx: ch.target_idx,
                        strand: ch.strand,
                        eval_mode: SeqMode::Codon,
                        win_start,
                        win_end,
                        t_win_start,
                        t_win_end,
                        frame_in_win,
                        px: px_arc,
                        hybrid_cache: None,
                        py,
                        res,
                        fwd_state,
                    });
                }
                SeqMode::Protein | SeqMode::Dna => {
                    let px_arc: Arc<PreparedSeq> = if use_full_target {
                        Arc::clone(&self.target_cache.get_or_build(target).prep)
                    } else {
                        let raw_t = RawSeq {
                            id: target.target_id.clone(),
                            raw_bytes: t_slice.to_vec(),
                        };
                        Arc::new(PreparedSeq::new(
                            EncodedSeq::from_raw(&raw_t, query_eval_mode, &self.gc),
                            &self.gc,
                        ))
                    };
                    let q_raw = RawSeq {
                        id: q.id.clone(),
                        raw_bytes: win_slice.to_vec(),
                    };
                    let py = PreparedSeq::new(
                        EncodedSeq::from_raw(&q_raw, query_eval_mode, &self.gc),
                        &self.gc,
                    );
                    let (res, fwd_state) = evaluate_pair_homology_prepared_with_corridor(
                        &px_arc,
                        &py,
                        &self.gc,
                        tables_opt.as_ref().unwrap(),
                        None,
                        false,
                        Vec::new(),
                        0.0,
                    );
                    evals.push(EvaluatedCandidate {
                        target_idx: ch.target_idx,
                        strand: ch.strand,
                        eval_mode: query_eval_mode,
                        win_start,
                        win_end,
                        t_win_start,
                        t_win_end,
                        frame_in_win: 0,
                        px: px_arc,
                        hybrid_cache: None,
                        py,
                        res,
                        fwd_state,
                    });
                }
            }
        }

        if evals.is_empty() {
            return Vec::new();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(t) = tpa {
            self.perf.phase_a_us.fetch_add(
                t.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.perf.phase_a_evals.fetch_add(
                evals.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }

        // Collapse multiple clade representatives of the same `logical_gene_id` to their best score
        let mut best_idx_by_gene: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, ev) in evals.iter().enumerate() {
            let gid = self.index.targets[ev.target_idx as usize]
                .logical_gene_id
                .as_str();
            match best_idx_by_gene.get(gid) {
                Some(&prev_i) => {
                    if ev.res.mdl_gain_nats > evals[prev_i].res.mdl_gain_nats {
                        best_idx_by_gene.insert(gid, i);
                    }
                }
                None => {
                    best_idx_by_gene.insert(gid, i);
                }
            }
        }

        let mut gene_winners: Vec<usize> = best_idx_by_gene.into_values().collect();
        gene_winners.sort_by(|&a, &b| {
            evals[b]
                .res
                .mdl_gain_nats
                .total_cmp(&evals[a].res.mdl_gain_nats)
                .then_with(|| evals[a].target_idx.cmp(&evals[b].target_idx))
        });

        // Epistemic abstention
        if evals[gene_winners[0]].res.mdl_gain_nats < self.opts.min_mdl {
            return Vec::new();
        }

        let mut records = Vec::new();
        let emit_n = gene_winners.len().min(self.opts.top_k);

        for rank in 0..emit_n {
            let win_idx = gene_winners[rank];
            let dl1 = evals[win_idx].res.mdl_gain_nats;
            if dl1 < self.opts.min_mdl {
                break;
            }
            let alt_opt = gene_winners
                .iter()
                .copied()
                .find(|&idx| idx != win_idx)
                .map(|idx| {
                    let alt_t = &self.index.targets[evals[idx].target_idx as usize];
                    RunnerUpInfo {
                        target_id: alt_t.logical_gene_id.clone(),
                        mdl_gain_nats: evals[idx].res.mdl_gain_nats,
                    }
                });
            let dl2 = alt_opt
                .as_ref()
                .map(|r| r.mdl_gain_nats.max(0.0))
                .unwrap_or(0.0);
            let runner_up = alt_opt.filter(|r| r.mdl_gain_nats > 0.0);
            let margin = dl1 - dl2;
            let ortho_q = ((10.0 * margin.max(0.0)) / std::f64::consts::LN_10)
                .floor()
                .clamp(0.0, 60.0) as u8;

            // Single-winner posterior evaluation (Phase B)
            #[cfg(not(target_arch = "wasm32"))]
            let tpb = self.perf.enabled.then(std::time::Instant::now);
            let ev = &mut evals[win_idx];
            if let Some(ref mut fwd) = ev.fwd_state {
                if fwd.active_regimes.len() > 1 {
                    fwd.active_regimes
                        .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    if fwd.active_regimes[0].1 >= 0.80 {
                        fwd.active_regimes.retain(|&(_, w)| w >= 0.15);
                        let wsum: f64 = fwd.active_regimes.iter().map(|x| x.1).sum();
                        if wsum > 0.0 {
                            for x in &mut fwd.active_regimes {
                                x.1 /= wsum;
                            }
                        }
                    }
                }
                if ev.eval_mode == SeqMode::Hybrid {
                    populate_hybrid_pair_posteriors_for_search(
                        &mut ev.res,
                        fwd,
                        &ev.px,
                        ev.hybrid_cache.as_deref(),
                        &ev.py,
                        &self.gc,
                    );
                } else {
                    populate_pair_posteriors_for_search(
                        &mut ev.res,
                        fwd,
                        &ev.px,
                        &ev.py,
                        tables_opt.as_ref().unwrap(),
                    );
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(t) = tpb {
                self.perf.phase_b_us.fetch_add(
                    t.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                self.perf
                    .phase_b_evals
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(not(target_arch = "wasm32"))]
            let torf = self.perf.enabled.then(std::time::Instant::now);

            let target = &self.index.targets[ev.target_idx as usize];
            let target_view = if ev.t_win_start == 0 && ev.t_win_end == target.seq_bytes.len() {
                Cow::Borrowed(target)
            } else {
                Cow::Owned(IndexedTarget {
                    target_idx: target.target_idx,
                    target_id: target.target_id.clone(),
                    logical_gene_id: target.logical_gene_id.clone(),
                    seq_bytes: target.seq_bytes[ev.t_win_start..ev.t_win_end].to_vec(),
                    has_terminal_stop: target.has_terminal_stop
                        && ev.t_win_end == target.seq_bytes.len(),
                })
            };
            let oriented_q: Cow<'_, [u8]> = if ev.strand == '+' {
                Cow::Borrowed(&q.raw_bytes)
            } else {
                Cow::Borrowed(rc_opt.as_deref().unwrap())
            };
            let win_bytes = &oriented_q[ev.win_start..ev.win_end];
            let (orf_info, q_span_fwd, local_t_span_nt, frameshifts) =
                extract_coding_orf_from_winner(
                    &target_view,
                    win_bytes,
                    ev.win_start,
                    q_len,
                    ev.strand,
                    ev.frame_in_win,
                    ev.eval_mode,
                    &ev.res,
                    &self.gc,
                );
            let t_span_nt = [
                ev.t_win_start + local_t_span_nt[0],
                ev.t_win_start + local_t_span_nt[1],
            ];
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(t) = torf {
                self.perf.orf_us.fetch_add(
                    t.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }

            // Self-anchor check (if `--self-anchor` was provided)
            let has_self_db = !self.aux.self_anchors.is_empty();
            let (self_anchor, self_had_60_non_n) =
                if let Some(self_seq) = self.aux.self_anchors.get(&target.logical_gene_id) {
                    verify_self_anchor(orf_info.seq_nt.as_bytes(), self_seq, &self.gc)
                } else {
                    (
                        SelfAnchorInfo {
                            compared_nt: 0,
                            identity: None,
                            n_bases_filled: if has_self_db { orf_info.len_nt } else { 0 },
                            est_t_primary: None,
                            frameshift_verdict: None,
                        },
                        false,
                    )
                };

            // Contamination screen (`--contam-db`) on unanchored guide-only rescues
            let mut contam_check = ContamCheckInfo {
                tested: false,
                contam_id: None,
                contam_mdl_nats: None,
                contam_est_t_primary: None,
            };
            let mut is_contam = false;
            if !self_had_60_non_n && !orf_info.seq_nt.is_empty() {
                if let Some(contams) = self.aux.contam_db.get(&target.logical_gene_id) {
                let score_mode = if matches!(self.eff_mode, SeqMode::Hybrid | SeqMode::Codon)
                    && orf_info.len_nt >= 30
                    && orf_info.len_nt.is_multiple_of(3)
                {
                    SeqMode::Codon
                } else {
                    self.eff_mode
                };
                // Re-score extracted ORF against guide in the exact same `score_mode` so
                // `\Delta L_contam - \Delta L_guide` is strictly matched on identical sequence length!
                let tbl_c = if score_mode != SeqMode::Hybrid {
                    Some(get_global_regime_tables(score_mode, &self.gc))
                } else {
                    None
                };
                let py_orf = PreparedSeq::new(
                    EncodedSeq::from_raw(
                        &RawSeq {
                            id: "orf".to_string(),
                            raw_bytes: orf_info.seq_nt.as_bytes().to_vec(),
                        },
                        score_mode,
                        &self.gc,
                    ),
                    &self.gc,
                );
                let px_guide = PreparedSeq::new(
                    EncodedSeq::from_raw(
                        &RawSeq {
                            id: "guide".to_string(),
                            raw_bytes: target.seq_bytes.clone(),
                        },
                        score_mode,
                        &self.gc,
                    ),
                    &self.gc,
                );
                let (guide_res, _) = if score_mode == SeqMode::Hybrid {
                    evaluate_hybrid_pair_homology_with_cache(
                        &px_guide,
                        None,
                        &py_orf,
                        &self.gc,
                        None,
                        false,
                        Vec::new(),
                        0.0,
                    )
                } else {
                    evaluate_pair_homology_prepared_with_corridor(
                        &px_guide,
                        &py_orf,
                        &self.gc,
                        tbl_c.as_ref().unwrap(),
                        None,
                        false,
                        Vec::new(),
                        0.0,
                    )
                };

                for (c_label, c_bytes) in contams {
                    let px_c = PreparedSeq::new(
                        EncodedSeq::from_raw(
                            &RawSeq {
                                id: c_label.clone(),
                                raw_bytes: c_bytes.clone(),
                            },
                            score_mode,
                            &self.gc,
                        ),
                        &self.gc,
                    );
                    let (c_res, _) = if score_mode == SeqMode::Hybrid {
                        evaluate_hybrid_pair_homology_with_cache(
                            &px_c,
                            None,
                            &py_orf,
                            &self.gc,
                            None,
                            false,
                            Vec::new(),
                            0.0,
                        )
                    } else {
                        evaluate_pair_homology_prepared_with_corridor(
                            &px_c,
                            &py_orf,
                            &self.gc,
                            tbl_c.as_ref().unwrap(),
                            None,
                            false,
                            Vec::new(),
                            0.0,
                        )
                    };
                    if contam_check
                        .contam_mdl_nats
                        .is_none_or(|prev| c_res.mdl_gain_nats > prev)
                    {
                        contam_check.tested = true;
                        contam_check.contam_id = Some(c_label.clone());
                        contam_check.contam_mdl_nats = Some(c_res.mdl_gain_nats);
                        contam_check.contam_est_t_primary = Some(c_res.est_t_primary);
                    }
                    // 3-clause contamination rejection rule (Section 3.2):
                    // 1. \Delta L_contam > \Delta L_guide + 15.0 nats
                    // 2. \hat{t}_primary(contam) < 0.015
                    // 3. \hat{t}_primary(guide) > 0.025 (protects ultra-conserved histones/ubiquitin!)
                    if c_res.mdl_gain_nats > guide_res.mdl_gain_nats + 15.0
                        && c_res.est_t_primary < 0.015
                        && guide_res.est_t_primary > 0.025
                    {
                        is_contam = true;
                    }
                }
                }
            }

            // Tier assignment in strict precedence order
            let is_coding_mode = matches!(self.eff_mode, SeqMode::Hybrid | SeqMode::Codon);
            let tier = if margin < self.opts.min_margin {
                RescueTier::ParalogAmbiguous
            } else if is_coding_mode && orf_info.internal_stops > 0 {
                RescueTier::InternalStopRejected
            } else if self_had_60_non_n {
                if (self_anchor.compared_nt >= 45
                    && self_anchor.identity.is_some_and(|id| id >= 0.97))
                    || (self_anchor.compared_nt >= 24
                        && self_anchor.n_bases_filled >= 60
                        && self_anchor.identity.is_some_and(|id| id >= 0.99))
                {
                    RescueTier::RescuedAnchored
                } else {
                    RescueTier::RescuedRejectedSelfMismatch
                }
            } else if is_contam {
                RescueTier::ContamRejected
            } else if has_self_db || !self.aux.contam_db.is_empty() || is_coding_mode {
                RescueTier::RescuedGuideOnly
            } else {
                RescueTier::Hit
            };

            records.push(SearchHitRecord {
                query_id: q.id.clone(),
                query_len_nt: q_len,
                ka: q.ka,
                strand: ev.strand,
                target_id: target.logical_gene_id.clone(),
                target_len_nt: target.seq_bytes.len(),
                q_window: q_span_fwd,
                t_span: t_span_nt,
                mdl_gain_nats: dl1,
                homology_posterior: ev.res.homology_posterior,
                runner_up,
                mdl_margin_nats: margin,
                ortho_q,
                est_t_primary: ev.res.est_t_primary,
                est_t_syn: ev.res.est_t_syn,
                orf: orf_info,
                frameshifts,
                self_anchor,
                contam_check,
                tier,
                patch_action: None,
            });
        }

        // Deterministic tie-break sort by target_id within query
        if records.len() > 1 {
            records.sort_by(|a, b| {
                b.mdl_gain_nats
                    .total_cmp(&a.mdl_gain_nats)
                    .then_with(|| a.target_id.cmp(&b.target_id))
            });
        }
        records
    }
}

/// Apply best clean rescued ORFs across a defective target FASTA set (`--splice-targets` / `--out-patched`),
/// preserving exact input sequence order and enforcing strict monotonic base-gain invariants.
pub fn apply_patches_to_targets(
    defective_targets: &[RawSeq],
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
) -> Vec<PatchedSequenceResult> {
    apply_patches_to_targets_opts(defective_targets, hits, min_margin, gc, false)
}

pub fn apply_patches_to_targets_opts(
    defective_targets: &[RawSeq],
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
    merge_all_contigs: bool,
) -> Vec<PatchedSequenceResult> {
    // Group clean qualifying hits by `target_id`, ranked by `(orf_len_nt, mdl_gain_nats)`
    let mut best_hits_by_gene: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, h) in hits.iter().enumerate() {
        let margin_ok = h.mdl_margin_nats >= min_margin;
        let tier_ok = matches!(
            h.tier,
            RescueTier::RescuedAnchored | RescueTier::RescuedGuideOnly
        );
        if margin_ok && tier_ok && h.orf.internal_stops == 0 && h.orf.len_nt >= 45 {
            best_hits_by_gene
                .entry(h.target_id.clone())
                .or_default()
                .push(idx);
        }
    }
    for list in best_hits_by_gene.values_mut() {
        list.sort_by(|&a, &b| {
            hits[b]
                .orf
                .len_nt
                .cmp(&hits[a].orf.len_nt)
                .then_with(|| hits[b].mdl_gain_nats.total_cmp(&hits[a].mdl_gain_nats))
                .then_with(|| hits[a].query_id.cmp(&hits[b].query_id))
        });
    }

    let mut results = Vec::with_capacity(defective_targets.len());
    for def_seq in defective_targets {
        let gid = split_logical_gene_id(&def_seq.id);
        let mut cur_bytes = sanitize_target_bytes(&def_seq.raw_bytes, false);
        let orig_len = cur_bytes.len();
        let orig_non_n = cur_bytes
            .iter()
            .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
            .count();
        let (orig_stops, _) = count_internal_stops_nt(&cur_bytes, gc, true);

        let mut applied_action = PatchAction::SkippedNoGain;
        let mut winning_qid: Option<String> = None;

        if let Some(h_indices) = best_hits_by_gene.get(gid.as_str()) {
            // Pass 1: prefer two-sided bridging / full-ORF splices; Pass 2: one-sided partial N-fills
            for allow_one_sided_internal in [false, true] {
                if !cur_bytes.contains(&b'N')
                    || (!merge_all_contigs && applied_action != PatchAction::SkippedNoGain)
                {
                    break;
                }
                for &h_idx in h_indices {
                    if allow_one_sided_internal
                        && hits[h_idx].patch_action.as_deref()
                            != Some(PatchAction::SkippedNoGain.as_str())
                    {
                        continue;
                    }
                    let patch = splice_orf_into_defective_cds_opts(
                        &def_seq.id,
                        &cur_bytes,
                        hits[h_idx].orf.seq_nt.as_bytes(),
                        Some(&hits[h_idx].query_id),
                        gc,
                        allow_one_sided_internal,
                    );
                    hits[h_idx].patch_action = Some(patch.action.as_str().to_string());
                    if matches!(
                        patch.action,
                        PatchAction::AddedAbsentCds
                            | PatchAction::ReplacedFullOrf
                            | PatchAction::SplicedNgapInplace
                    ) {
                        cur_bytes = patch.patched_seq.into_bytes();
                        applied_action = patch.action;
                        if winning_qid.is_none() {
                            winning_qid = Some(hits[h_idx].query_id.clone());
                        }
                        if !merge_all_contigs || !cur_bytes.contains(&b'N') {
                            break;
                        }
                    }
                }
            }
        }

        let patched_non_n = cur_bytes
            .iter()
            .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
            .count();
        let (patched_stops, _) = count_internal_stops_nt(&cur_bytes, gc, true);
        if matches!(
            applied_action,
            PatchAction::AddedAbsentCds
                | PatchAction::ReplacedFullOrf
                | PatchAction::SplicedNgapInplace
        ) {
            assert_eq!(
                cur_bytes.len() % 3,
                0,
                "Patched sequence '{}' violated mod-3 frame invariant",
                def_seq.id
            );
            assert!(
                patched_non_n > orig_non_n,
                "Patched sequence '{}' violated strict monotonic non-N base gain",
                def_seq.id
            );
            assert!(
                patched_stops <= orig_stops,
                "Patched sequence '{}' introduced internal stop codons",
                def_seq.id
            );
        }

        results.push(PatchedSequenceResult {
            target_id: def_seq.id.clone(),
            action: applied_action,
            orig_len_nt: orig_len,
            patched_len_nt: cur_bytes.len(),
            orig_non_n,
            patched_non_n,
            internal_stops: patched_stops,
            patched_seq: String::from_utf8_lossy(&cur_bytes).into_owned(),
            source_query_id: winning_qid,
        });
    }
    results
}

// -----------------------------------------------------------------------------
// Native CLI Entry Points (`squint index` and `squint search`)
// -----------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
pub fn run_cli_index(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut opts = IndexOptions::default();
    let mut mode_explicit = false;
    let mut threads: Option<usize> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag {
            "-h" | "--help" => {
                eprintln!(
                    "Usage: squint index <targets.fa|hdb_manifest.txt> -o <db.sqi> [--mode codon|protein|dna|hybrid] [--seed-mode nt|aa6|both] [--k 15] [--w 10] [--aa-k 10] [--aa-w 5] [--max-occ 0] [--hdb-target auto|ancestral|representative] [--mito-tga-trp] [-T threads]"
                );
                return Ok(());
            }
            "-o" | "--output" => out_path = Some(next_val(&mut i)?.to_string()),
            "--mode" => {
                let m = next_val(&mut i)?;
                opts.mode = match m.to_ascii_lowercase().as_str() {
                    "codon" => SeqMode::Codon,
                    "protein" | "aa" => SeqMode::Protein,
                    "dna" | "nt" => SeqMode::Dna,
                    "hybrid" | "auto" => SeqMode::Hybrid,
                    other => return Err(format!("Unknown --mode '{other}'")),
                };
                mode_explicit = m.to_ascii_lowercase() != "auto";
            }
            "--seed-mode" => opts.seed_mode = SeedMode::parse_str(next_val(&mut i)?)?,
            "--k" => {
                opts.k = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --k: {e}"))?
            }
            "--w" => {
                opts.w = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --w: {e}"))?
            }
            "--aa-k" => {
                opts.aa_k = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --aa-k: {e}"))?
            }
            "--aa-w" => {
                opts.aa_w = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --aa-w: {e}"))?
            }
            "--max-occ" => {
                opts.max_occ = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --max-occ: {e}"))?
            }
            "--hdb-target" => opts.hdb_target = HdbTargetPolicy::parse_str(next_val(&mut i)?)?,
            "--mito-tga-trp" => opts.mito_tga_trp = true,
            "-T" | "--threads" => {
                threads = Some(
                    next_val(&mut i)?
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid -T: {e}"))?
                        .max(1),
                );
            }
            arg if !arg.starts_with('-') && in_path.is_none() => {
                in_path = Some(arg.to_string());
            }
            other => return Err(format!("Unrecognized squint index argument: '{other}'")),
        }
        i += 1;
    }

    let (Some(ip), Some(op)) = (in_path, out_path) else {
        return Err("Usage: squint index <targets.fa|hdb_manifest.txt> -o <db.sqi>".to_string());
    };
    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }

    let t0 = std::time::Instant::now();
    let raw_targets = load_targets_from_path(Path::new(&ip), opts.hdb_target)?;
    if !mode_explicit {
        let gc = if opts.mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        if detect_seq_mode(&raw_targets, &gc) == SeqMode::Protein {
            opts.mode = SeqMode::Protein;
        }
    }
    let idx = SquintIndex::build(&raw_targets, opts);
    idx.write_to_file(Path::new(&op))?;
    eprintln!(
        "[squint index] targets={} | mode={:?} | nt_keys={} (postings={}) | aa_keys={} (postings={}) | max_occ={} | wrote '{}' in {:.2}s",
        idx.targets.len(),
        idx.opts.mode,
        idx.nt_table.keys.len(),
        idx.nt_table.postings.len(),
        idx.aa_table.keys.len(),
        idx.aa_table.postings.len(),
        idx.opts.max_occ,
        op,
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_cli_search(args: &[String]) -> Result<(), String> {
    let mut target_path: Option<String> = None;
    let mut query_path: Option<String> = None;
    let mut out_tsv: Option<String> = None;
    let mut out_jsonl: Option<String> = None;
    let mut out_orfs: Option<String> = None;
    let mut self_anchor_path: Option<String> = None;
    let mut contam_db_path: Option<String> = None;
    let mut splice_targets_path: Option<String> = None;
    let mut out_patched_path: Option<String> = None;
    let mut merge_all_contigs = false;
    let mut adjudicate_bubbles_path: Option<String> = None;
    let mut out_bubbles_path: Option<String> = None;
    let mut adjudicate_fs_path: Option<String> = None;
    let mut out_fs_path: Option<String> = None;
    let mut opts = SearchOptions::default();
    let mut threads: Option<usize> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag {
            "-h" | "--help" => {
                eprintln!(
                    "Usage: squint search <targets.fa|db.sqi|hdb_manifest.txt> <queries.fa|-> [-o hits.tsv] [-j hits.jsonl] [--extract-orf orfs.fa] [--mode auto|codon|protein|dna|hybrid] [--seed-mode auto|nt|aa6|both] [--strand both|plus|minus] [--min-ka 0.0] [--min-len 0] [--min-mdl 10.0] [--min-margin 10.0] [--max-candidates 4] [--top-k 1] [--flank-bp 180] [--self-anchor self.fa] [--contam-db contam.fa] [--splice-targets defective.fa --out-patched patched.fa [--merge-all-contigs]] [--adjudicate-bubbles bubbles.jsonl --out-bubbles bub_out.jsonl] [--adjudicate-frameshifts fs.jsonl --out-frameshifts fs_out.jsonl] [--mito-tga-trp] [-T threads] [--batch-size 2048]"
                );
                return Ok(());
            }
            "-o" | "--output" => out_tsv = Some(next_val(&mut i)?.to_string()),
            "-j" | "--jsonl" | "--json" => out_jsonl = Some(next_val(&mut i)?.to_string()),
            "--extract-orf" => out_orfs = Some(next_val(&mut i)?.to_string()),
            "--mode" => {
                let m = next_val(&mut i)?;
                opts.mode = match m.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "codon" => Some(SeqMode::Codon),
                    "protein" | "aa" => Some(SeqMode::Protein),
                    "dna" | "nt" => Some(SeqMode::Dna),
                    "hybrid" => Some(SeqMode::Hybrid),
                    other => return Err(format!("Unknown --mode '{other}'")),
                };
            }
            "--seed-mode" => opts.seed_mode = SeedMode::parse_str(next_val(&mut i)?)?,
            "--strand" => opts.strand = StrandMode::parse_str(next_val(&mut i)?)?,
            "--min-ka" => {
                opts.min_ka = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-ka: {e}"))?
            }
            "--min-len" => {
                opts.min_len = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-len: {e}"))?
            }
            "--min-mdl" => {
                opts.min_mdl = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-mdl: {e}"))?
            }
            "--min-margin" => {
                opts.min_margin = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-margin: {e}"))?
            }
            "--max-candidates" => {
                opts.max_candidates = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --max-candidates: {e}"))?
            }
            "--top-k" => {
                opts.top_k = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --top-k: {e}"))?
            }
            "--flank-bp" => {
                opts.flank_bp = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --flank-bp: {e}"))?
            }
            "--self-anchor" => self_anchor_path = Some(next_val(&mut i)?.to_string()),
            "--contam-db" => contam_db_path = Some(next_val(&mut i)?.to_string()),
            "--splice-targets" => splice_targets_path = Some(next_val(&mut i)?.to_string()),
            "--out-patched" => out_patched_path = Some(next_val(&mut i)?.to_string()),
            "--merge-all-contigs" => merge_all_contigs = true,
            "--adjudicate-bubbles" => adjudicate_bubbles_path = Some(next_val(&mut i)?.to_string()),
            "--out-bubbles" => out_bubbles_path = Some(next_val(&mut i)?.to_string()),
            "--adjudicate-frameshifts" => adjudicate_fs_path = Some(next_val(&mut i)?.to_string()),
            "--out-frameshifts" => out_fs_path = Some(next_val(&mut i)?.to_string()),
            "--mito-tga-trp" => opts.mito_tga_trp = true,
            "--batch-size" => {
                opts.batch_size = next_val(&mut i)?
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid --batch-size: {e}"))?
                    .max(1)
            }
            "-T" | "--threads" => {
                threads = Some(
                    next_val(&mut i)?
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid -T: {e}"))?
                        .max(1),
                );
            }
            arg if (arg == "-" || !arg.starts_with('-')) => {
                if target_path.is_none() {
                    target_path = Some(arg.to_string());
                } else if query_path.is_none() {
                    query_path = Some(arg.to_string());
                } else {
                    return Err(format!("Unexpected positional argument: '{arg}'"));
                }
            }
            other => return Err(format!("Unrecognized squint search argument: '{other}'")),
        }
        i += 1;
    }

    let (Some(tp), Some(qp)) = (target_path, query_path) else {
        return Err(
            "Usage: squint search <targets.fa|db.sqi|hdb_manifest.txt> <queries.fa|-> [options]"
                .to_string(),
        );
    };
    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }

    let t0 = std::time::Instant::now();
    let t_path = Path::new(&tp);
    let index = if is_sqi_file(t_path) {
        SquintIndex::read_from_file(t_path)?
    } else {
        let raw_targets = load_targets_from_path(t_path, HdbTargetPolicy::Auto)?;
        let gc_tmp = if opts.mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let detected = detect_seq_mode(&raw_targets, &gc_tmp);
        let idx_mode = opts.mode.unwrap_or(if detected == SeqMode::Protein {
            SeqMode::Protein
        } else {
            SeqMode::Hybrid
        });
        let idx_opts = IndexOptions {
            mode: idx_mode,
            seed_mode: if opts.seed_mode == SeedMode::Auto {
                SeedMode::Both
            } else {
                opts.seed_mode
            },
            mito_tga_trp: opts.mito_tga_trp,
            ..IndexOptions::default()
        };
        SquintIndex::build(&raw_targets, idx_opts)
    };

    let eff_is_protein = opts.mode.unwrap_or(index.opts.mode) == SeqMode::Protein;

    // Load optional `--self-anchor`, `--splice-targets`, and `--contam-db`
    let defective_seqs: Vec<RawSeq> = if let Some(ref sp) = splice_targets_path {
        let s = fs::read_to_string(sp).map_err(|e| format!("Failed reading '{sp}': {e}"))?;
        parse_sequences_str(&s).0
    } else {
        Vec::new()
    };
    let self_seqs: Vec<RawSeq> = if let Some(ref sap) = self_anchor_path {
        let s = fs::read_to_string(sap).map_err(|e| format!("Failed reading '{sap}': {e}"))?;
        parse_sequences_str(&s).0
    } else if !defective_seqs.is_empty() {
        // Default `--self-anchor` to `--splice-targets` when not given separately!
        defective_seqs.clone()
    } else {
        Vec::new()
    };
    let contam_seqs: Vec<RawSeq> = if let Some(ref cp) = contam_db_path {
        let s = fs::read_to_string(cp).map_err(|e| format!("Failed reading '{cp}': {e}"))?;
        parse_sequences_str(&s).0
    } else {
        Vec::new()
    };
    let aux = SearchAuxDbs::from_raw_fastas(&self_seqs, &contam_seqs, eff_is_protein);

    let bubble_specs: Vec<HorizonBubbleSpec> = if let Some(ref bp) = adjudicate_bubbles_path {
        let s = fs::read_to_string(bp).map_err(|e| format!("Failed reading '{bp}': {e}"))?;
        let mut specs = Vec::new();
        for (ln_no, ln) in s.lines().enumerate() {
            let t = ln.trim();
            if t.is_empty() {
                continue;
            }
            let sp: HorizonBubbleSpec = serde_json::from_str(t)
                .map_err(|e| format!("Invalid bubble JSONL line {}: {e}", ln_no + 1))?;
            specs.push(sp);
        }
        specs
    } else {
        Vec::new()
    };

    let fs_specs: Vec<FrameshiftLocusSpec> = if let Some(ref fsp) = adjudicate_fs_path {
        let s = fs::read_to_string(fsp).map_err(|e| format!("Failed reading '{fsp}': {e}"))?;
        let mut specs = Vec::new();
        for (ln_no, ln) in s.lines().enumerate() {
            let t = ln.trim();
            if t.is_empty() {
                continue;
            }
            let sp: FrameshiftLocusSpec = serde_json::from_str(t)
                .map_err(|e| format!("Invalid frameshift JSONL line {}: {e}", ln_no + 1))?;
            specs.push(sp);
        }
        specs
    } else {
        Vec::new()
    };

    let batch_size = opts.batch_size;
    let min_ka = opts.min_ka;
    let min_len = opts.min_len;
    let min_margin = opts.min_margin;
    let ctx = SearchContext::new(&index, opts, &aux);

    let need_post_pass =
        splice_targets_path.is_some() || !bubble_specs.is_empty() || !fs_specs.is_empty();

    let mut tsv_writer: Option<BufWriter<Box<dyn Write>>> = if !need_post_pass {
        match out_tsv.as_deref() {
            Some(p) => {
                let f = File::create(p).map_err(|e| format!("Failed creating '{p}': {e}"))?;
                let mut w: BufWriter<Box<dyn Write>> = BufWriter::with_capacity(262_144, Box::new(f));
                writeln!(w, "{}", SearchHitRecord::tsv_header())
                    .map_err(|e| format!("Write TSV error: {e}"))?;
                Some(w)
            }
            None if out_jsonl.is_none() && out_orfs.is_none() && out_patched_path.is_none() => {
                let mut w: BufWriter<Box<dyn Write>> =
                    BufWriter::with_capacity(65_536, Box::new(io::stdout()));
                writeln!(w, "{}", SearchHitRecord::tsv_header())
                    .map_err(|e| format!("Write stdout error: {e}"))?;
                Some(w)
            }
            None => None,
        }
    } else {
        None
    };

    let mut jsonl_writer: Option<BufWriter<File>> = if !need_post_pass {
        if let Some(ref p) = out_jsonl {
            let f = File::create(p).map_err(|e| format!("Failed creating '{p}': {e}"))?;
            Some(BufWriter::with_capacity(262_144, f))
        } else {
            None
        }
    } else {
        None
    };

    let mut orf_writer: Option<BufWriter<File>> = if let Some(ref p) = out_orfs {
        let f = File::create(p).map_err(|e| format!("Failed creating '{p}': {e}"))?;
        Some(BufWriter::with_capacity(262_144, f))
    } else {
        None
    };

    let stdin_handle;
    let file_handle;
    let buf_read: Box<dyn BufRead> = if qp == "-" {
        stdin_handle = io::stdin();
        Box::new(BufReader::with_capacity(1 << 20, stdin_handle.lock()))
    } else {
        file_handle =
            File::open(&qp).map_err(|e| format!("Failed opening query FASTA '{qp}': {e}"))?;
        Box::new(BufReader::with_capacity(1 << 20, file_handle))
    };

    let mut stream = StreamingFastaBatchReader::new(buf_read, min_ka, min_len, eff_is_protein);
    let mut total_queries = 0usize;
    let mut total_hits = 0usize;
    let mut retained_hits: Vec<SearchHitRecord> = Vec::new();

    loop {
        let batch = stream.next_batch(batch_size)?;
        if batch.is_empty() {
            break;
        }
        total_queries += batch.len();
        let hits = ctx.search_batch(&batch);
        total_hits += hits.len();

        if let Some(ref mut ow) = orf_writer {
            for h in &hits {
                if h.tier.is_clean_rescue() && h.orf.internal_stops == 0 {
                    if let Some(rec) = h.to_orf_fasta_record() {
                        ow.write_all(rec.as_bytes())
                            .map_err(|e| format!("Failed writing ORF FASTA: {e}"))?;
                    }
                }
            }
        }
        if need_post_pass {
            retained_hits.extend(hits);
        } else {
            if let Some(ref mut tw) = tsv_writer {
                for h in &hits {
                    writeln!(tw, "{}", h.to_tsv_line())
                        .map_err(|e| format!("Failed writing TSV: {e}"))?;
                }
            }
            if let Some(ref mut jw) = jsonl_writer {
                for h in &hits {
                    let s = serde_json::to_string(h)
                        .map_err(|e| format!("JSON serialize error: {e}"))?;
                    writeln!(jw, "{s}").map_err(|e| format!("Failed writing JSONL: {e}"))?;
                }
            }
        }
    }

    if need_post_pass {
        if !defective_seqs.is_empty() {
            let patched = apply_patches_to_targets_opts(
                &defective_seqs,
                &mut retained_hits,
                min_margin,
                &ctx.gc,
                merge_all_contigs,
            );
            if let Some(ref pp) = out_patched_path {
                let f = File::create(pp).map_err(|e| format!("Failed creating '{pp}': {e}"))?;
                let mut pw = BufWriter::with_capacity(262_144, f);
                for pr in &patched {
                    writeln!(pw, ">{}\n{}", pr.target_id, pr.patched_seq)
                        .map_err(|e| format!("Failed writing patched FASTA: {e}"))?;
                }
                pw.flush().map_err(|e| format!("Flush error: {e}"))?;
            }
        }

        if !bubble_specs.is_empty() {
            let mut bub_by_gene: HashMap<&str, Vec<&HorizonBubbleSpec>> = HashMap::new();
            for sp in &bubble_specs {
                bub_by_gene.entry(sp.gene_id.as_str()).or_default().push(sp);
            }
            let mut bub_out = Vec::new();
            for h in &retained_hits {
                if !h.orf.seq_nt.is_empty() {
                    if let Some(specs) = bub_by_gene.get(h.target_id.as_str()) {
                        for sp in specs {
                            bub_out.push(adjudicate_horizon_bubble(
                                sp,
                                &h.query_id,
                                &h.orf.seq_nt,
                                &ctx.gc,
                            ));
                        }
                    }
                }
            }
            if let Some(ref obp) = out_bubbles_path {
                let f = File::create(obp).map_err(|e| format!("Failed creating '{obp}': {e}"))?;
                let mut bw = BufWriter::with_capacity(65_536, f);
                for rec in &bub_out {
                    let s = serde_json::to_string(rec)
                        .map_err(|e| format!("Bubble JSON error: {e}"))?;
                    writeln!(bw, "{s}").map_err(|e| format!("Bubble write error: {e}"))?;
                }
                bw.flush().map_err(|e| format!("Bubble flush error: {e}"))?;
            }
        }

        if !fs_specs.is_empty() {
            let mut fs_by_gene: HashMap<&str, Vec<&FrameshiftLocusSpec>> = HashMap::new();
            for sp in &fs_specs {
                fs_by_gene.entry(sp.gene_id.as_str()).or_default().push(sp);
            }
            let mut guide_by_gene: HashMap<&str, &[u8]> = HashMap::new();
            for t in &index.targets {
                guide_by_gene
                    .entry(t.logical_gene_id.as_str())
                    .or_insert(t.seq_bytes.as_slice());
            }
            let mut fs_tasks: Vec<(&FrameshiftLocusSpec, &SearchHitRecord, &[u8], &[u8])> =
                Vec::new();
            for h in &retained_hits {
                if !h.orf.seq_nt.is_empty() && h.mdl_margin_nats >= min_margin {
                    if let (Some(specs), Some(self_seq)) = (
                        fs_by_gene.get(h.target_id.as_str()),
                        aux.self_anchors.get(&h.target_id),
                    ) {
                        let guide_seq = guide_by_gene
                            .get(h.target_id.as_str())
                            .copied()
                            .unwrap_or(&[]);
                        for &sp in specs {
                            fs_tasks.push((sp, h, guide_seq, self_seq.as_slice()));
                        }
                    }
                }
            }
            let fs_out: Vec<FrameshiftAdjudicationRecord> = fs_tasks
                .par_iter()
                .map(|&(sp, h, guide_seq, self_seq)| {
                    adjudicate_frameshift_locus(
                        &sp.gene_id,
                        &h.query_id,
                        sp.nt_pos,
                        guide_seq,
                        self_seq,
                        h.orf.seq_nt.as_bytes(),
                        &h.frameshifts,
                        &ctx.gc,
                    )
                })
                .collect();
            if let Some(ref ofp) = out_fs_path {
                let f = File::create(ofp).map_err(|e| format!("Failed creating '{ofp}': {e}"))?;
                let mut fw = BufWriter::with_capacity(65_536, f);
                for rec in &fs_out {
                    let s = serde_json::to_string(rec)
                        .map_err(|e| format!("Frameshift JSON error: {e}"))?;
                    writeln!(fw, "{s}").map_err(|e| format!("Frameshift write error: {e}"))?;
                }
                fw.flush().map_err(|e| format!("Frameshift flush error: {e}"))?;
            }
        }

        if let Some(ref p) = out_tsv {
            let f = File::create(p).map_err(|e| format!("Failed creating '{p}': {e}"))?;
            let mut tw = BufWriter::with_capacity(262_144, f);
            writeln!(tw, "{}", SearchHitRecord::tsv_header())
                .map_err(|e| format!("Write TSV error: {e}"))?;
            for h in &retained_hits {
                writeln!(tw, "{}", h.to_tsv_line()).map_err(|e| format!("Write TSV error: {e}"))?;
            }
            tw.flush().map_err(|e| format!("Flush TSV error: {e}"))?;
        } else if out_jsonl.is_none()
            && out_orfs.is_none()
            && out_patched_path.is_none()
            && out_bubbles_path.is_none()
        {
            let mut tw = BufWriter::with_capacity(65_536, io::stdout());
            writeln!(tw, "{}", SearchHitRecord::tsv_header())
                .map_err(|e| format!("Write stdout error: {e}"))?;
            for h in &retained_hits {
                writeln!(tw, "{}", h.to_tsv_line())
                    .map_err(|e| format!("Write stdout error: {e}"))?;
            }
            tw.flush().map_err(|e| format!("Flush stdout error: {e}"))?;
        }
        if let Some(ref p) = out_jsonl {
            let f = File::create(p).map_err(|e| format!("Failed creating '{p}': {e}"))?;
            let mut jw = BufWriter::with_capacity(262_144, f);
            for h in &retained_hits {
                let s = serde_json::to_string(h).map_err(|e| format!("JSON error: {e}"))?;
                writeln!(jw, "{s}").map_err(|e| format!("Write JSONL error: {e}"))?;
            }
            jw.flush().map_err(|e| format!("Flush JSONL error: {e}"))?;
        }
    }

    if let Some(ref mut tw) = tsv_writer {
        tw.flush().map_err(|e| format!("Flush TSV error: {e}"))?;
    }
    if let Some(ref mut jw) = jsonl_writer {
        jw.flush().map_err(|e| format!("Flush JSONL error: {e}"))?;
    }
    if let Some(ref mut ow) = orf_writer {
        ow.flush().map_err(|e| format!("Flush ORF error: {e}"))?;
    }

    if ctx.perf.enabled {
        use std::sync::atomic::Ordering::Relaxed;
        eprintln!(
            "[squint perf] q_with_chains={} (codon_fast={} hybrid_fall={}) | phase_a_evals={} | phase_b_evals={} | stage1={:.2}s | phase_a={:.2}s | phase_b={:.2}s | orf_extract={:.2}s (sum CPU across threads)",
            ctx.perf.queries_with_chains.load(Relaxed),
            ctx.perf.codon_fast_q.load(Relaxed),
            ctx.perf.hybrid_fall_q.load(Relaxed),
            ctx.perf.phase_a_evals.load(Relaxed),
            ctx.perf.phase_b_evals.load(Relaxed),
            ctx.perf.stage1_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.phase_a_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.phase_b_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.orf_us.load(Relaxed) as f64 / 1e6,
        );
    }
    eprintln!(
        "[squint search] targets={} | qualifying_queries={} | hits={} | time={:.2}s",
        index.targets.len(),
        total_queries,
        total_hits,
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::translate_6frame;
    use std::io::Cursor;

    struct SplitMixRng(u64);
    impl SplitMixRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn gen_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }
    }

    /// Generate a realistic, non-repetitive mammalian-like sense CDS of `n_codons` codons
    /// (`n_codons - 1` sense codons starting with `ATG` + terminal `TAA` stop if `include_stop`).
    fn make_synthetic_cds(seed: u64, n_codons: usize, include_stop: bool) -> Vec<u8> {
        const SENSE_POOL: &[&[u8; 3]] = &[
            b"GCT", b"GCC", b"TGC", b"GAC", b"GAT", b"GAG", b"GAA", b"TTC", b"TTT", b"GGC", b"GGA",
            b"CAC", b"ATC", b"ATT", b"AAG", b"AAA", b"CTG", b"CTC", b"TTG", b"ATG", b"AAC", b"AAT",
            b"CCC", b"CCA", b"CAG", b"CAA", b"CGC", b"AGA", b"AGC", b"TCC", b"ACC", b"ACA", b"GTG",
            b"GTC", b"TGG", b"TAC", b"TAT",
        ];
        let mut rng = SplitMixRng::new(seed);
        let mut out = Vec::with_capacity(3 * n_codons);
        out.extend_from_slice(b"ATG");
        let sense_end = if include_stop {
            n_codons.saturating_sub(1)
        } else {
            n_codons
        };
        for _ in 1..sense_end {
            let c = SENSE_POOL[rng.gen_usize(SENSE_POOL.len())];
            out.extend_from_slice(c);
        }
        if include_stop && n_codons >= 2 {
            out.extend_from_slice(b"TAA");
        }
        out
    }

    fn make_random_nt(seed: u64, len: usize, probs_acgt_pct: [usize; 4]) -> Vec<u8> {
        let mut rng = SplitMixRng::new(seed);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let r = rng.gen_usize(100);
            let b = if r < probs_acgt_pct[0] {
                b'A'
            } else if r < probs_acgt_pct[0] + probs_acgt_pct[1] {
                b'C'
            } else if r < probs_acgt_pct[0] + probs_acgt_pct[1] + probs_acgt_pct[2] {
                b'G'
            } else {
                b'T'
            };
            out.push(b);
        }
        out
    }

    fn flip_synonymous_codon(cod: &[u8], gc: &GeneticCode) -> [u8; 3] {
        let m0 = byte_to_nt_mask(cod[0]).unwrap();
        let m1 = byte_to_nt_mask(cod[1]).unwrap();
        let m2 = byte_to_nt_mask(cod[2]).unwrap();
        let sm = gc.resolve_masks_to_sense_mask(m0, m1, m2);
        if sm == 0 {
            return [cod[0], cod[1], cod[2]];
        }
        let s_orig = sm.trailing_zeros() as usize;
        let aa = gc.sense_to_aa[s_orig] as usize;
        let mut best: Option<([u8; 3], usize)> = None;
        for &alt_s in &gc.aa_to_senses[aa] {
            if alt_s as usize == s_orig {
                continue;
            }
            let t = gc.sense_to_triplet[alt_s as usize];
            let nt_chars = [b'A', b'C', b'G', b'T'];
            let arr = [
                nt_chars[(t >> 4) as usize],
                nt_chars[((t >> 2) & 3) as usize],
                nt_chars[(t & 3) as usize],
            ];
            let diffs = (0..3).filter(|&i| arr[i] != cod[i]).count();
            if best.is_none_or(|(_, bd)| diffs > bd) {
                best = Some((arr, diffs));
            }
        }
        best.map(|x| x.0).unwrap_or([cod[0], cod[1], cod[2]])
    }

    // -------------------------------------------------------------------------
    // Test 1: Exact + Reverse-Complement RNA-seq Contig with 5'/3' UTRs + poly-A
    // -------------------------------------------------------------------------
    #[test]
    fn test_exact_and_rc_utr_contig() {
        let gc = GeneticCode::standard();
        let target_cds = make_synthetic_cds(101, 150, true); // 450 bp (149 sense + TAA)
        assert_eq!(target_cds.len(), 450);

        let mut decoys = vec![RawSeq {
            id: "GENE_TARGET".to_string(),
            raw_bytes: target_cds.clone(),
        }];
        for d in 0..4 {
            decoys.push(RawSeq {
                id: format!("DECOY_{d}"),
                raw_bytes: make_synthetic_cds(500 + d, 160, true),
            });
        }
        let idx = SquintIndex::build(&decoys, IndexOptions::default());

        // Construct query CDS with 3 synonymous 3rd-position SNPs
        let mut query_cds = target_cds.clone();
        let mut flipped = 0usize;
        for c in (15..140).step_by(17) {
            if flipped >= 3 {
                break;
            }
            let alt = flip_synonymous_codon(&query_cds[3 * c..3 * c + 3], &gc);
            if &alt != &query_cds[3 * c..3 * c + 3] {
                query_cds[3 * c..3 * c + 3].copy_from_slice(&alt);
                flipped += 1;
            }
        }
        assert_eq!(flipped, 3);

        let utr5 = make_random_nt(202, 400, [24, 28, 28, 20]);
        let mut utr3 = make_random_nt(303, 560, [30, 20, 20, 30]);
        utr3.extend_from_slice(&vec![b'A'; 40]); // 40-nt poly-A tail => 600 bp 3' UTR
        assert_eq!(utr3.len(), 600);

        let mut contig_fwd = Vec::with_capacity(1450);
        contig_fwd.extend_from_slice(&utr5);
        contig_fwd.extend_from_slice(&query_cds);
        contig_fwd.extend_from_slice(&utr3);
        assert_eq!(contig_fwd.len(), 1450);

        let contig_rc = reverse_complement_nt(&contig_fwd);
        let frames = translate_6frame(&contig_fwd, &gc);
        assert_eq!(frames[0].len(), 1450 / 3);

        let aux = SearchAuxDbs::empty();
        let ctx = SearchContext::new(&idx, SearchOptions::default(), &aux);

        let hits_plus = ctx.search_one_query(&QueryRecord {
            id: "q_plus".to_string(),
            ka: Some(42.0),
            raw_bytes: contig_fwd,
        });
        assert_eq!(hits_plus.len(), 1);
        let hp = &hits_plus[0];
        assert_eq!(hp.target_id, "GENE_TARGET");
        assert_eq!(hp.strand, '+');
        assert_eq!(hp.orf.len_nt, 450);
        assert_eq!(hp.orf.internal_stops, 0);
        assert!(hp.mdl_gain_nats > 200.0, "mdl={}", hp.mdl_gain_nats);
        assert_eq!(hp.ortho_q, 60);
        assert_eq!(hp.q_window, [400, 850]);
        assert_eq!(hp.orf.seq_nt.as_bytes(), query_cds.as_slice());

        let hits_minus = ctx.search_one_query(&QueryRecord {
            id: "q_minus".to_string(),
            ka: Some(42.0),
            raw_bytes: contig_rc,
        });
        assert_eq!(hits_minus.len(), 1);
        let hm = &hits_minus[0];
        assert_eq!(hm.target_id, "GENE_TARGET");
        assert_eq!(hm.strand, '-');
        assert_eq!(hm.orf.len_nt, 450);
        assert_eq!(hm.orf.internal_stops, 0);
        assert!(hm.mdl_gain_nats > 200.0, "mdl={}", hm.mdl_gain_nats);
        assert_eq!(hm.ortho_q, 60);
        // On reverse-complemented 1450-bp contig (`600 bp rc(utr3) + 450 bp rc(cds) + 400 bp rc(utr5)`),
        // forward coordinates on `contig_rc` are `[600, 1050)`!
        assert_eq!(hm.q_window, [600, 1050]);
        assert_eq!(hm.orf.seq_nt.as_bytes(), query_cds.as_slice());
    }

    // -------------------------------------------------------------------------
    // Test 2: Epistemic Abstention Across 200 Synthetic Decoys + Negative Control
    // -------------------------------------------------------------------------
    #[test]
    fn test_decoy_epistemic_abstention() {
        let mut targets = Vec::new();
        for i in 0..12 {
            targets.push(RawSeq {
                id: format!("TARGET_GENE_{i}"),
                raw_bytes: make_synthetic_cds(1000 + i, 180, true),
            });
        }
        let idx = SquintIndex::build(&targets, IndexOptions::default());
        let aux = SearchAuxDbs::empty();
        let ctx = SearchContext::new(&idx, SearchOptions::default(), &aux);

        let mut decoys: Vec<QueryRecord> = Vec::with_capacity(220);
        // 50 uniform random
        for i in 0..50 {
            decoys.push(QueryRecord {
                id: format!("unif_{i}"),
                ka: Some(20.0),
                raw_bytes: make_random_nt(2000 + i, 600, [25, 25, 25, 25]),
            });
        }
        // 50 GC-biased (80% GC) random
        for i in 0..50 {
            decoys.push(QueryRecord {
                id: format!("gc80_{i}"),
                ka: Some(20.0),
                raw_bytes: make_random_nt(3000 + i, 600, [10, 40, 40, 10]),
            });
        }
        // 50 tandem-repeat / low-complexity
        let motifs: &[&[u8]] = &[b"CAG", b"GGC", b"ATAT", b"AAGGCC", b"CCG", b"GAGAGAGA", b"TCTCTC"];
        for i in 0..50usize {
            let m = motifs[i % motifs.len()];
            let mut s = Vec::with_capacity(540);
            while s.len() < 540 {
                s.extend_from_slice(m);
            }
            s.truncate(540);
            decoys.push(QueryRecord {
                id: format!("repeat_{i}"),
                ka: Some(20.0),
                raw_bytes: s,
            });
        }
        // 50 shuffled ORFs (codon-permuted from independent random seeds)
        for i in 0..50 {
            let mut s = make_synthetic_cds(90_000 + i * 37, 180, false);
            let mut rng = SplitMixRng::new(77_000 + i);
            for k in (1..s.len()).rev() {
                let j = rng.gen_usize(k + 1);
                s.swap(k, j);
            }
            decoys.push(QueryRecord {
                id: format!("shuf_{i}"),
                ka: Some(20.0),
                raw_bytes: s,
            });
        }

        let hits = ctx.search_batch(&decoys);
        assert_eq!(hits.len(), 0, "Expected 0 false positives on 200 decoys, got {}", hits.len());

        // Also cross-search `benchmarks/mixed_negative_control.fa` (protein negative control) against
        // distinct synthetic protein targets
        let neg_ctrl_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks")
            .join("mixed_negative_control.fa");
        if neg_ctrl_path.exists() {
            let content = fs::read_to_string(&neg_ctrl_path).unwrap();
            let (neg_seqs, _) = parse_sequences_str(&content);
            assert!(!neg_seqs.is_empty());
            // Split first half as targets, second unrelated half (or reversed/shuffled) as queries
            let mut prot_targets = Vec::new();
            const AA_ALPHA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
            for t in 0..6u64 {
                let mut rng = SplitMixRng::new(500_000 + t);
                let raw_bytes: Vec<u8> = (0..220)
                    .map(|_| AA_ALPHA[rng.gen_usize(AA_ALPHA.len())])
                    .collect();
                prot_targets.push(RawSeq {
                    id: format!("SYN_PROT_{t}"),
                    raw_bytes,
                });
            }
            let p_idx = SquintIndex::build(
                &prot_targets,
                IndexOptions {
                    mode: SeqMode::Protein,
                    seed_mode: SeedMode::Aa6,
                    ..IndexOptions::default()
                },
            );
            let p_ctx = SearchContext::new(
                &p_idx,
                SearchOptions {
                    mode: Some(SeqMode::Protein),
                    ..SearchOptions::default()
                },
                &aux,
            );
            let p_queries: Vec<QueryRecord> = neg_seqs
                .into_iter()
                .map(|r| QueryRecord {
                    id: r.id,
                    ka: None,
                    raw_bytes: r.raw_bytes,
                })
                .collect();
            let p_hits = p_ctx.search_batch(&p_queries);
            assert_eq!(p_hits.len(), 0, "Expected 0 hits on mixed_negative_control.fa");

            // Direct pairwise check: unrelated decoys score mdl_gain_nats <= 0.0
            let gc = GeneticCode::standard();
            let tbl = get_global_regime_tables(SeqMode::Protein, &gc);
            let px = PreparedSeq::new(
                EncodedSeq::from_raw(&prot_targets[0], SeqMode::Protein, &gc),
                &gc,
            );
            for q in p_queries.iter().take(5) {
                let py = PreparedSeq::new(
                    EncodedSeq::from_raw(
                        &RawSeq {
                            id: q.id.clone(),
                            raw_bytes: q.raw_bytes.clone(),
                        },
                        SeqMode::Protein,
                        &gc,
                    ),
                    &gc,
                );
                let (r, _) = evaluate_pair_homology_prepared_with_corridor(
                    &px, &py, &gc, &tbl, None, false, Vec::new(), 0.0,
                );
                assert!(
                    r.mdl_gain_nats <= 0.0,
                    "Expected negative/zero MDL gain on unrelated pair, got {}",
                    r.mdl_gain_nats
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: Competitive Paralog Adjudication & OrthoQ (3a, 3b, 3c)
    // -------------------------------------------------------------------------
    #[test]
    fn test_paralog_competition_and_orthoq() {
        // (3a) Gene A vs Paralog B at ~98% nt identity with diagnostic nonsynonymous SNPs
        let gene_a = make_synthetic_cds(4001, 200, true); // 600 bp
        let mut gene_b_98 = gene_a.clone();
        // Mutate 6 sense codons (~1% codons / ~99%->98% nt identity) to distinct sense codons
        for &c in &[20usize, 50, 80, 110, 140, 170] {
            let new_cod = if &gene_b_98[3 * c..3 * c + 3] != b"TGG" {
                b"TGG"
            } else {
                b"TTC"
            };
            gene_b_98[3 * c..3 * c + 3].copy_from_slice(new_cod);
        }
        let idx_3a = SquintIndex::build(
            &[
                RawSeq {
                    id: "GENE_A".to_string(),
                    raw_bytes: gene_a.clone(),
                },
                RawSeq {
                    id: "PARALOG_B".to_string(),
                    raw_bytes: gene_b_98,
                },
            ],
            IndexOptions::default(),
        );
        let aux = SearchAuxDbs::empty();
        let ctx_3a = SearchContext::new(&idx_3a, SearchOptions::default(), &aux);
        let hits_3a = ctx_3a.search_one_query(&QueryRecord {
            id: "q_3a".to_string(),
            ka: Some(30.0),
            raw_bytes: gene_a.clone(),
        });
        assert_eq!(hits_3a.len(), 1);
        assert_eq!(hits_3a[0].target_id, "GENE_A");
        assert!(
            hits_3a[0].mdl_margin_nats > 10.0,
            "margin={}",
            hits_3a[0].mdl_margin_nats
        );
        assert!(hits_3a[0].ortho_q >= 43);
        assert_ne!(hits_3a[0].tier, RescueTier::ParalogAmbiguous);

        // (3b) 100% identical 300-bp gene-conversion tract shared between A and B; query spans only that 300-bp tract
        let mut gene_b_conv = make_synthetic_cds(4002, 200, true);
        gene_b_conv[150..450].copy_from_slice(&gene_a[150..450]); // identical 300-bp tract!
        let idx_3b = SquintIndex::build(
            &[
                RawSeq {
                    id: "GENE_A".to_string(),
                    raw_bytes: gene_a.clone(),
                },
                RawSeq {
                    id: "PARALOG_B".to_string(),
                    raw_bytes: gene_b_conv,
                },
            ],
            IndexOptions::default(),
        );
        // Make sure both A and B have identical length & flanking complexity or evaluate the 300-bp tract:
        // Wait: in `Hybrid`/`Codon`, `l0_x` + `len_nats_x` enters `l_hom_yx`, so two 600-bp genes with
        // slightly different flanks outside `150..450` have practically identical gain, or if A and B
        // are exact-length gene-converted duplicates (`gene_b_ident` sharing the exact 300-bp exon in equal-length scaffolds):
        let scaf_a = make_synthetic_cds(4010, 200, true);
        let mut scaf_b = scaf_a.clone();
        // Swap codons 10..30 with codons 160..180 so `l0` and length are identical while `150..450` is 100% shared!
        for k in 0..20 {
            let ca = 3 * (10 + k);
            let cb = 3 * (160 + k);
            for r in 0..3 {
                scaf_b.swap(ca + r, cb + r);
            }
        }
        let idx_3b_eq = SquintIndex::build(
            &[
                RawSeq {
                    id: "CDKN2B".to_string(),
                    raw_bytes: scaf_a.clone(),
                },
                RawSeq {
                    id: "LOC100218902".to_string(),
                    raw_bytes: scaf_b,
                },
            ],
            IndexOptions::default(),
        );
        let _ = idx_3b;
        let ctx_3b = SearchContext::new(&idx_3b_eq, SearchOptions::default(), &aux);
        let hits_3b = ctx_3b.search_one_query(&QueryRecord {
            id: "q_3b_tract".to_string(),
            ka: Some(30.0),
            raw_bytes: scaf_a[150..450].to_vec(),
        });
        assert_eq!(hits_3b.len(), 1);
        assert!(
            hits_3b[0].mdl_margin_nats.abs() < 1.0,
            "Expected ~0 margin on shared conversion tract, got {}",
            hits_3b[0].mdl_margin_nats
        );
        assert!(hits_3b[0].ortho_q < 5);
        assert_eq!(hits_3b[0].tier, RescueTier::ParalogAmbiguous);

        // (3c) A vs B at ~85% nt identity; query matches A
        let gc = GeneticCode::standard();
        let mut gene_b_85 = gene_a.clone();
        for c in (2..198).step_by(2) {
            let alt = flip_synonymous_codon(&gene_b_85[3 * c..3 * c + 3], &gc);
            gene_b_85[3 * c..3 * c + 3].copy_from_slice(&alt);
        }
        let idx_3c = SquintIndex::build(
            &[
                RawSeq {
                    id: "GENE_A".to_string(),
                    raw_bytes: gene_a.clone(),
                },
                RawSeq {
                    id: "PARALOG_B85".to_string(),
                    raw_bytes: gene_b_85,
                },
            ],
            IndexOptions::default(),
        );
        let ctx_3c = SearchContext::new(&idx_3c, SearchOptions::default(), &aux);
        let hits_3c = ctx_3c.search_one_query(&QueryRecord {
            id: "q_3c".to_string(),
            ka: Some(30.0),
            raw_bytes: gene_a,
        });
        assert_eq!(hits_3c.len(), 1);
        assert_eq!(hits_3c[0].target_id, "GENE_A");
        assert_eq!(hits_3c[0].ortho_q, 60);
    }

    // -------------------------------------------------------------------------
    // Test 4: Deep Divergence (~65% nt / ~88% AA) — `aa6` Recovers Where `nt` Fails
    // -------------------------------------------------------------------------
    #[test]
    fn test_deep_divergence_aa6_beats_nt() {
        let gc = GeneticCode::standard();
        // Construct a 200-codon (600 bp) CDS using 4-fold/6-fold degenerate amino acids (`L, R, S, V, A, G, P, T`)
        // so mutating every codon synonymously + 12% conservative AA swaps drops nt identity to ~64%
        // and breaks EVERY exact 15-mer nucleotide seed while preserving ~88% AA / ~96% biophysical identity!
        const PAIRS_SYN: &[(&[u8; 3], &[u8; 3])] = &[
            (b"CTG", b"TTA"), // Leu (2 diffs!)
            (b"CGC", b"AGA"), // Arg (2 diffs!)
            (b"AGC", b"TCA"), // Ser (3 diffs!)
            (b"GTG", b"GTA"), // Val (1 diff)
            (b"GCC", b"GCA"), // Ala (1 diff)
            (b"GGC", b"GGA"), // Gly (1 diff)
            (b"CCC", b"CCA"), // Pro (1 diff)
            (b"ACC", b"ACA"), // Thr (1 diff)
            (b"ATC", b"ATA"), // Ile (1 diff)
            (b"TTC", b"TTT"), // Phe (1 diff)
            (b"GAG", b"GAA"), // Glu (1 diff)
            (b"AAG", b"AAA"), // Lys (1 diff)
        ];
        const CONSERVATIVE_SWAP: &[(&[u8; 3], &[u8; 3])] = &[
            (b"CTG", b"GTG"), // Leu -> Val (same Hydrophobic class!)
            (b"AAG", b"AGA"), // Lys -> Arg (same Basic class!)
            (b"GAG", b"GAT"), // Glu -> Asp (same Acidic class!)
            (b"TTC", b"TAC"), // Phe -> Tyr (same Aromatic class!)
        ];

        let mut rng = SplitMixRng::new(6588);
        let mut target_cds = Vec::with_capacity(600);
        let mut query_cds = Vec::with_capacity(600);
        target_cds.extend_from_slice(b"ATG");
        query_cds.extend_from_slice(b"ATG");

        for c in 1..199usize {
            if c % 8 == 0 {
                let (ct, cq) = CONSERVATIVE_SWAP[(c / 8) % CONSERVATIVE_SWAP.len()];
                target_cds.extend_from_slice(ct);
                query_cds.extend_from_slice(cq);
            } else {
                let (ct, cq) = PAIRS_SYN[rng.gen_usize(PAIRS_SYN.len())];
                target_cds.extend_from_slice(ct);
                query_cds.extend_from_slice(cq);
            }
        }
        target_cds.extend_from_slice(b"TAA");
        query_cds.extend_from_slice(b"TAG");
        assert_eq!(target_cds.len(), 600);
        assert_eq!(query_cds.len(), 600);

        let nt_same = target_cds
            .iter()
            .zip(&query_cds)
            .filter(|(a, b)| a == b)
            .count();
        let nt_id = nt_same as f64 / 600.0;
        let aa_t = translate_frame_aa(&target_cds, 0, &gc);
        let aa_q = translate_frame_aa(&query_cds, 0, &gc);
        let aa_same = aa_t[..199]
            .iter()
            .zip(&aa_q[..199])
            .filter(|(a, b)| a == b)
            .count();
        let aa_id = aa_same as f64 / 199.0;
        assert!((0.55..=0.72).contains(&nt_id), "nt_id={nt_id:.3}");
        assert!((0.84..=0.92).contains(&aa_id), "aa_id={aa_id:.3}");

        // Embed query CDS inside 150-bp 5' and 3' UTRs on the minus strand!
        let mut query_contig = make_random_nt(7711, 150, [25, 25, 25, 25]);
        query_contig.extend_from_slice(&query_cds);
        query_contig.extend_from_slice(&make_random_nt(7712, 150, [25, 25, 25, 25]));
        let query_rc = reverse_complement_nt(&query_contig);

        let targets = vec![
            RawSeq {
                id: "DEEP_ORTHOLOG".to_string(),
                raw_bytes: target_cds,
            },
            RawSeq {
                id: "UNRELATED_BG".to_string(),
                raw_bytes: make_synthetic_cds(8899, 200, true),
            },
        ];
        let idx = SquintIndex::build(&targets, IndexOptions::default());
        let aux = SearchAuxDbs::empty();

        // 1. `--seed-mode nt` misses completely due to broken 15-mer nucleotide seeds
        let ctx_nt = SearchContext::new(
            &idx,
            SearchOptions {
                seed_mode: SeedMode::Nt,
                ..SearchOptions::default()
            },
            &aux,
        );
        let hits_nt = ctx_nt.search_one_query(&QueryRecord {
            id: "q_deep".to_string(),
            ka: Some(25.0),
            raw_bytes: query_rc.clone(),
        });
        assert_eq!(hits_nt.len(), 0, "Expected nt-only seeding to miss at 64% nt identity");

        // 2. `--seed-mode both` recovers the exact 600-bp ORF with high MDL gain and 0 stops!
        let ctx_both = SearchContext::new(
            &idx,
            SearchOptions {
                seed_mode: SeedMode::Both,
                ..SearchOptions::default()
            },
            &aux,
        );
        let hits_both = ctx_both.search_one_query(&QueryRecord {
            id: "q_deep".to_string(),
            ka: Some(25.0),
            raw_bytes: query_rc,
        });
        assert_eq!(hits_both.len(), 1);
        let h = &hits_both[0];
        assert_eq!(h.target_id, "DEEP_ORTHOLOG");
        assert_eq!(h.strand, '-');
        assert_eq!(h.orf.len_nt, 600);
        assert_eq!(h.orf.internal_stops, 0);
        assert!(h.mdl_gain_nats > 50.0, "mdl={}", h.mdl_gain_nats);
        assert_eq!(h.orf.seq_nt.as_bytes(), query_cds.as_slice());
    }

    // -------------------------------------------------------------------------
    // Test 5: In-Place N-Gap Splicing Tolerating Boundary SNPs Within 15 bp of Gap
    // -------------------------------------------------------------------------
    #[test]
    fn test_ngap_splice_with_flanking_snps() {
        let gc = GeneticCode::standard();
        let true_cds = make_synthetic_cds(5500, 300, true); // 900 bp
        assert_eq!(true_cds.len(), 900);

        // Defective genomic CDS: 180-bp N-run at 300..480 PLUS 2 SNPs at 291 and 489 (within 15 bp of gap!)
        let mut defective = true_cds.clone();
        for p in 300..480 {
            defective[p] = b'N';
        }
        // Introduce synonymous SNPs in the draft reference at positions 291..294 (codon 97) and 489..492 (codon 163)
        let alt_left = flip_synonymous_codon(&true_cds[291..294], &gc);
        let alt_right = flip_synonymous_codon(&true_cds[489..492], &gc);
        defective[291..294].copy_from_slice(&alt_left);
        defective[489..492].copy_from_slice(&alt_right);
        assert_ne!(&defective[291..294], &true_cds[291..294]);
        assert_ne!(&defective[489..492], &true_cds[489..492]);

        // Partial mRNA contig spanning 180..600 (420 bp, shorter than orig_non_n = 720 bp!)
        let partial_mrna = true_cds[180..600].to_vec();
        assert_eq!(partial_mrna.len(), 420);

        let patch = splice_orf_into_defective_cds(
            "FKBP4_LIKE",
            &defective,
            &partial_mrna,
            Some("SRR_PARTIAL_1"),
            &gc,
        );
        assert_eq!(patch.action, PatchAction::SplicedNgapInplace);
        assert_eq!(patch.patched_len_nt, 900);
        assert!(!patch.patched_seq.contains('N'));
        assert_eq!(patch.internal_stops, 0);
        assert_eq!(&patch.patched_seq.as_bytes()[300..480], &true_cds[300..480]);
    }

    // -------------------------------------------------------------------------
    // Test 6: Frameshift Artifact vs Confirmed Expressed Frameshift vs Intact Control
    // -------------------------------------------------------------------------
    #[test]
    fn test_synthetic_frameshift_artifact_vs_confirmed() {
        let gc = GeneticCode::standard();
        let guide_cds = make_synthetic_cds(6600, 200, true); // 600 bp intact
        let idx = SquintIndex::build(
            &[RawSeq {
                id: "FS_GENE".to_string(),
                raw_bytes: guide_cds.clone(),
            }],
            IndexOptions::default(),
        );
        let aux = SearchAuxDbs::empty();
        let ctx = SearchContext::new(&idx, SearchOptions::default(), &aux);

        // (6a-del) Genomic self_seq has 1-bp deletion at pos 210; query mRNA is intact
        let mut self_del = guide_cds.clone();
        self_del.remove(210);
        assert_eq!(self_del.len(), 599);

        let hit_intact = &ctx.search_one_query(&QueryRecord {
            id: "mrna_intact".to_string(),
            ka: Some(50.0),
            raw_bytes: guide_cds.clone(),
        })[0];
        assert_eq!(hit_intact.orf.internal_stops, 0);
        assert!(hit_intact.frameshifts.is_empty());

        let verd_6a_del = adjudicate_frameshift_locus(
            "FS_GENE",
            &hit_intact.query_id,
            210,
            &guide_cds,
            &self_del,
            hit_intact.orf.seq_nt.as_bytes(),
            &hit_intact.frameshifts,
            &gc,
        );
        assert_eq!(verd_6a_del.verdict, FrameshiftVerdict::AssemblyOrTogaArtifact);

        // (6a-ins) Genomic self_seq has 1-bp insertion at pos 210; query mRNA is intact
        let mut self_ins = guide_cds.clone();
        let ins_base = if self_ins[210] == b'A' { b'C' } else { b'A' };
        self_ins.insert(210, ins_base);
        assert_eq!(self_ins.len(), 601);
        let verd_6a_ins = adjudicate_frameshift_locus(
            "FS_GENE",
            &hit_intact.query_id,
            210,
            &guide_cds,
            &self_ins,
            hit_intact.orf.seq_nt.as_bytes(),
            &hit_intact.frameshifts,
            &gc,
        );
        assert_eq!(verd_6a_ins.verdict, FrameshiftVerdict::AssemblyOrTogaArtifact);

        // (6b) Genomic self_seq AND query mRNA BOTH carry the identical 1-bp deletion at pos 210
        let hit_fs = &ctx.search_one_query(&QueryRecord {
            id: "mrna_expressed_fs".to_string(),
            ka: Some(50.0),
            raw_bytes: self_del.clone(),
        })[0];
        let verd_6b = adjudicate_frameshift_locus(
            "FS_GENE",
            &hit_fs.query_id,
            210,
            &guide_cds,
            &self_del,
            hit_fs.orf.seq_nt.as_bytes(),
            &hit_fs.frameshifts,
            &gc,
        );
        assert_eq!(verd_6b.verdict, FrameshiftVerdict::ConfirmedExpressedFrameshift);

        // (6c) Genomic self_seq and query mRNA are BOTH intact (decoy frameshift coordinate at 210)
        let verd_6c = adjudicate_frameshift_locus(
            "FS_GENE",
            &hit_intact.query_id,
            210,
            &guide_cds,
            &guide_cds,
            hit_intact.orf.seq_nt.as_bytes(),
            &hit_intact.frameshifts,
            &gc,
        );
        assert_eq!(verd_6c.verdict, FrameshiftVerdict::IntactNoFrameshift);
    }

    // -------------------------------------------------------------------------
    // Test 7: Expressed Processed Pseudogene Rejection (`internal_stops > 0`)
    // -------------------------------------------------------------------------
    #[test]
    fn test_internal_stop_pseudogene_rejection() {
        let gc = GeneticCode::standard();
        let target_cds = make_synthetic_cds(7700, 200, true); // 600 bp
        let idx = SquintIndex::build(
            &[RawSeq {
                id: "REAL_GENE".to_string(),
                raw_bytes: target_cds.clone(),
            }],
            IndexOptions::default(),
        );
        let aux = SearchAuxDbs::empty();
        let ctx = SearchContext::new(&idx, SearchOptions::default(), &aux);

        for stop_cod in [b"TAA", b"TGA"] {
            let mut pseudo = target_cds.clone();
            // 99% identity + premature stop at codon 75
            pseudo[3 * 75..3 * 75 + 3].copy_from_slice(stop_cod);
            let mut hits = ctx.search_one_query(&QueryRecord {
                id: "pseudogene_contig".to_string(),
                ka: Some(15.0),
                raw_bytes: pseudo,
            });
            assert_eq!(hits.len(), 1);
            assert!(hits[0].mdl_gain_nats > 200.0);
            assert_eq!(hits[0].orf.internal_stops, 1);
            assert_eq!(hits[0].tier, RescueTier::InternalStopRejected);

            // Confirm `--out-patched` rejects it
            let mut def = target_cds.clone();
            for p in 150..300 {
                def[p] = b'N';
            }
            let patched = apply_patches_to_targets(
                &[RawSeq {
                    id: "REAL_GENE".to_string(),
                    raw_bytes: def,
                }],
                &mut hits,
                10.0,
                &gc,
            );
            assert_eq!(patched[0].action, PatchAction::SkippedNoGain);
        }
    }

    // -------------------------------------------------------------------------
    // Test 8: Contamination Screen — Rejects Human Lab Contaminant, Keeps Ultra-Conserved
    // -------------------------------------------------------------------------
    #[test]
    fn test_contamination_screen_human_vs_ultraconserved() {
        let gc = GeneticCode::standard();

        // (8a) Divergent gene: hg38 vs non-primate guide differ at ~10% nt (both synonymous & nonsynonymous)
        let hg38_div = make_synthetic_cds(8801, 200, true);
        let mut guide_div = hg38_div.clone();
        for c in (4..196).step_by(3) {
            // Mutate amino acid every 6th codon and synonymously every other 3rd codon (~10% nt divergence)
            if c % 6 == 0 {
                let new_c = if &guide_div[3 * c..3 * c + 3] != b"GTG" {
                    b"GTG"
                } else {
                    b"GCC"
                };
                guide_div[3 * c..3 * c + 3].copy_from_slice(new_c);
            } else {
                let alt = flip_synonymous_codon(&guide_div[3 * c..3 * c + 3], &gc);
                guide_div[3 * c..3 * c + 3].copy_from_slice(&alt);
            }
        }

        // (8b) Ultra-conserved ubiquitin/histone-like gene: guide and hg38 are 99.3% identical (only 4 synonymous SNPs)
        let hg38_ultra = make_synthetic_cds(8802, 200, true);
        let mut guide_ultra = hg38_ultra.clone();
        for &c in &[30usize, 80, 130, 175] {
            let alt = flip_synonymous_codon(&guide_ultra[3 * c..3 * c + 3], &gc);
            guide_ultra[3 * c..3 * c + 3].copy_from_slice(&alt);
        }

        let idx = SquintIndex::build(
            &[
                RawSeq {
                    id: "DIV_GENE".to_string(),
                    raw_bytes: guide_div,
                },
                RawSeq {
                    id: "UBIQUITIN_LIKE".to_string(),
                    raw_bytes: guide_ultra.clone(),
                },
            ],
            IndexOptions::default(),
        );
        let aux = SearchAuxDbs::from_raw_fastas(
            &[], // absent in self assembly -> guide_only candidate
            &[
                RawSeq {
                    id: "DIV_GENE::hg38".to_string(),
                    raw_bytes: hg38_div.clone(),
                },
                RawSeq {
                    id: "UBIQUITIN_LIKE::hg38".to_string(),
                    raw_bytes: hg38_ultra,
                },
            ],
            false,
        );
        let ctx = SearchContext::new(&idx, SearchOptions::default(), &aux);

        // Query 8a: Human lab-contaminant mRNA (99.8% identical to hg38_div: 1 SNP in 600 bp)
        let mut q_contam = hg38_div;
        let alt1 = flip_synonymous_codon(&q_contam[90..93], &gc);
        q_contam[90..93].copy_from_slice(&alt1);
        let h_8a = &ctx.search_one_query(&QueryRecord {
            id: "human_contaminant_read".to_string(),
            ka: Some(40.0),
            raw_bytes: q_contam,
        })[0];
        assert_eq!(h_8a.target_id, "DIV_GENE");
        assert!(h_8a.contam_check.tested);
        assert_eq!(h_8a.tier, RescueTier::ContamRejected);

        // Query 8b: Legitimate ultra-conserved transcript
        let h_8b = &ctx.search_one_query(&QueryRecord {
            id: "ultraconserved_read".to_string(),
            ka: Some(40.0),
            raw_bytes: guide_ultra,
        })[0];
        assert_eq!(h_8b.target_id, "UBIQUITIN_LIKE");
        assert!(h_8b.contam_check.tested);
        assert_eq!(h_8b.tier, RescueTier::RescuedGuideOnly);
    }

    // -------------------------------------------------------------------------
    // Test 9: Horizon Bubble Adjudication (9a Validated, 9b Artifact, 9c Splice Skip)
    // -------------------------------------------------------------------------
    #[test]
    fn test_horizon_bubble_adjudication() {
        let gc = GeneticCode::standard();
        let left_core = make_synthetic_cds(9901, 50, false); // 150 bp
        let right_core = make_synthetic_cds(9902, 50, true); // 150 bp
        let self_bub = make_synthetic_cds(9903, 20, false)[3..].to_vec(); // 57 bp -> pad +3 = 60 bp
        let mut self_bub_60 = b"GGC".to_vec();
        self_bub_60.extend_from_slice(&self_bub);
        assert_eq!(self_bub_60.len(), 60);

        let mut other_bub_60 = b"CCA".to_vec();
        other_bub_60.extend_from_slice(&make_synthetic_cds(9904, 20, false)[3..]);
        assert_eq!(other_bub_60.len(), 60);

        let spec = HorizonBubbleSpec {
            gene_id: "BUB_GENE".to_string(),
            bubble_idx: 0,
            self_bubble_seq: String::from_utf8(self_bub_60.clone()).unwrap(),
            other_bubble_seq: String::from_utf8(other_bub_60.clone()).unwrap(),
            left_flank_seq: Some(String::from_utf8(left_core.clone()).unwrap()),
            right_flank_seq: Some(String::from_utf8(right_core.clone()).unwrap()),
            target_bubble_start_nt: Some(150),
            target_bubble_end_nt: Some(210),
        };

        // (9a) Query matches self_bubble_seq
        let mut q_9a = left_core.clone();
        q_9a.extend_from_slice(&self_bub_60);
        q_9a.extend_from_slice(&right_core);
        let r_9a = adjudicate_horizon_bubble(&spec, "q_9a", std::str::from_utf8(&q_9a).unwrap(), &gc);
        assert_eq!(r_9a.verdict, "VALIDATED_CLADE_EXON");

        // (9b) Query matches other_bubble_seq
        let mut q_9b = left_core.clone();
        q_9b.extend_from_slice(&other_bub_60);
        q_9b.extend_from_slice(&right_core);
        let r_9b = adjudicate_horizon_bubble(&spec, "q_9b", std::str::from_utf8(&q_9b).unwrap(), &gc);
        assert_eq!(r_9b.verdict, "PROJECTION_ARTIFACT");

        // (9c) Query splices directly from left_core to right_core omitting the 60-bp bubble
        let mut q_9c = left_core;
        q_9c.extend_from_slice(&right_core);
        let r_9c = adjudicate_horizon_bubble(&spec, "q_9c", std::str::from_utf8(&q_9c).unwrap(), &gc);
        assert_eq!(r_9c.verdict, "SPLICE_SKIP_OR_ISOFORM");
    }

    // -------------------------------------------------------------------------
    // Test 10: Streaming `stdin` `ka:f:` Filter, `.sqi` Roundtrip, & `-T 1` vs `-T 4` Byte Parity
    // -------------------------------------------------------------------------
    #[test]
    fn test_streaming_stdin_ka_filter_and_index_roundtrip() {
        let mut targets = Vec::new();
        for g in 0..10 {
            targets.push(RawSeq {
                id: format!("STREAM_GENE_{g}"),
                raw_bytes: make_synthetic_cds(10_100 + g, 120, true), // 360 bp
            });
        }
        let idx_orig = SquintIndex::build(&targets, IndexOptions::default());
        let sqi_bytes = idx_orig.to_bytes();
        let idx_reloaded = SquintIndex::from_bytes(&sqi_bytes).expect(".sqi roundtrip failed");
        assert_eq!(idx_reloaded.targets.len(), 10);
        assert_eq!(idx_reloaded.nt_table.keys, idx_orig.nt_table.keys);
        assert_eq!(idx_reloaded.aa_table.keys, idx_orig.aa_table.keys);

        // Build a 100-record multi-FASTA stream:
        // - 40 records with `ka:f:2.1` (< 5.0 -> filtered)
        // - 30 records with `ka:f:18.4` and `len = 96` (< 120 -> filtered)
        // - 30 valid records (`ka:f:42.0`, `len == 360`) matching targets 0..10
        let mut stream_fa = String::new();
        for i in 0..40 {
            let s = String::from_utf8(targets[i % 10].raw_bytes.clone()).unwrap();
            stream_fa.push_str(&format!(">lowka_{i} ka:f:2.1\n{s}\n"));
        }
        for i in 0..30 {
            let s = String::from_utf8(targets[i % 10].raw_bytes[..96].to_vec()).unwrap();
            stream_fa.push_str(&format!(">short_{i} ka:f:18.4\n{s}\n"));
        }
        for i in 0..30 {
            let mut b = targets[i % 10].raw_bytes.clone();
            if i % 2 == 1 {
                b = reverse_complement_nt(&b);
            }
            let s = String::from_utf8(b).unwrap();
            stream_fa.push_str(&format!(">valid_{i} ka:f:42.0\n{s}\n"));
        }

        let mut reader =
            StreamingFastaBatchReader::new(Cursor::new(stream_fa.as_bytes()), 5.0, 120, false);
        let mut streamed_queries = Vec::new();
        loop {
            let b = reader.next_batch(7).unwrap();
            if b.is_empty() {
                break;
            }
            streamed_queries.extend(b);
        }
        assert_eq!(streamed_queries.len(), 30);
        assert!(streamed_queries.iter().all(|q| q.id.starts_with("valid_")));

        let aux = SearchAuxDbs::empty();
        let search_opts = SearchOptions {
            min_ka: 5.0,
            min_len: 120,
            ..SearchOptions::default()
        };
        let hits_raw = SearchContext::new(&idx_orig, search_opts.clone(), &aux)
            .search_batch(&streamed_queries);
        let hits_sqi = SearchContext::new(&idx_reloaded, search_opts.clone(), &aux)
            .search_batch(&streamed_queries);
        assert_eq!(hits_raw.len(), 30);
        let tsv_raw: Vec<String> = hits_raw.iter().map(SearchHitRecord::to_tsv_line).collect();
        let tsv_sqi: Vec<String> = hits_sqi.iter().map(SearchHitRecord::to_tsv_line).collect();
        assert_eq!(tsv_raw, tsv_sqi);

        // Compare dedicated 1-thread vs 4-thread rayon pools for byte-for-byte TSV & JSONL parity!
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let render = |hits: &[SearchHitRecord]| -> (String, String) {
            let mut tsv = String::from(SearchHitRecord::tsv_header());
            tsv.push('\n');
            let mut jsl = String::new();
            for h in hits {
                tsv.push_str(&h.to_tsv_line());
                tsv.push('\n');
                jsl.push_str(&serde_json::to_string(h).unwrap());
                jsl.push('\n');
            }
            (tsv, jsl)
        };
        let (tsv1, jsl1) = pool1.install(|| {
            let ctx1 = SearchContext::new(&idx_reloaded, search_opts.clone(), &aux);
            render(&ctx1.search_batch(&streamed_queries))
        });
        let (tsv4, jsl4) = pool4.install(|| {
            let ctx4 = SearchContext::new(&idx_reloaded, search_opts.clone(), &aux);
            render(&ctx4.search_batch(&streamed_queries))
        });
        assert_eq!(tsv1, tsv4);
        assert_eq!(jsl1, jsl4);
    }

    // -------------------------------------------------------------------------
    // Test 11: Vertebrate Mitochondrial Genetic Code (`--mito-tga-trp`)
    // -------------------------------------------------------------------------
    #[test]
    fn test_mitochondrial_tga_trp_mode() {
        let mut mito_cds = make_synthetic_cds(11_111, 120, true); // 360 bp ending in TAA
        assert_eq!(mito_cds.len(), 360);
        // Place 4 internal `TGA` codons (= Trp in vertebrate mitochondria, Stop in universal code)
        for &c in &[18usize, 42, 73, 98] {
            mito_cds[3 * c..3 * c + 3].copy_from_slice(b"TGA");
        }

        let targets = vec![RawSeq {
            id: "MT_COX1_LIKE".to_string(),
            raw_bytes: mito_cds.clone(),
        }];
        let aux = SearchAuxDbs::empty();

        // 1. With `--mito-tga-trp`: 0 internal stops, clean rescue!
        let idx_mito = SquintIndex::build(
            &targets,
            IndexOptions {
                mito_tga_trp: true,
                ..IndexOptions::default()
            },
        );
        let ctx_mito = SearchContext::new(
            &idx_mito,
            SearchOptions {
                mito_tga_trp: true,
                ..SearchOptions::default()
            },
            &aux,
        );
        let h_mito = &ctx_mito.search_one_query(&QueryRecord {
            id: "mt_transcript".to_string(),
            ka: Some(120.0),
            raw_bytes: mito_cds.clone(),
        })[0];
        assert_eq!(h_mito.orf.len_nt, 360);
        assert_eq!(h_mito.orf.internal_stops, 0);
        assert_ne!(h_mito.tier, RescueTier::InternalStopRejected);

        // 2. Without `--mito-tga-trp` (standard code): 4 internal stops -> rejected!
        let idx_std = SquintIndex::build(&targets, IndexOptions::default());
        let ctx_std = SearchContext::new(&idx_std, SearchOptions::default(), &aux);
        let h_std = &ctx_std.search_one_query(&QueryRecord {
            id: "mt_transcript".to_string(),
            ka: Some(120.0),
            raw_bytes: mito_cds,
        })[0];
        assert_eq!(h_std.orf.internal_stops, 4);
        assert_eq!(h_std.tier, RescueTier::InternalStopRejected);
    }
}
