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
        match v & 0x7f {
            0 => Ok(Self::Auto),
            1 => Ok(Self::Nt),
            2 => Ok(Self::Aa6),
            3 => Ok(Self::Both),
            _ => Err(format!("Invalid SeedMode byte {v} in .sqi header")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AaAlphabet {
    Biophys8,
    Murphy10,
}

impl AaAlphabet {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "biophys8" | "biophys" | "dayhoff8" | "8" => Ok(Self::Biophys8),
            "murphy10" | "murphy" | "10" => Ok(Self::Murphy10),
            other => Err(format!(
                "Unknown --aa-alphabet '{other}': expected biophys8|murphy10"
            )),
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
    CladeAbsentRejected,
    ContamRejected,
    PhyloRejected,
    LowExpressionRejected,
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
            Self::CladeAbsentRejected => "clade_absent_rejected",
            Self::ContamRejected => "contam_rejected",
            Self::PhyloRejected => "phylo_rejected",
            Self::LowExpressionRejected => "low_expression_rejected",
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
    pub unbounded_max_occ: bool,
    pub aa_alphabet: AaAlphabet,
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
            unbounded_max_occ: false,
            aa_alphabet: AaAlphabet::Biophys8,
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
    pub min_ka_unanchored: f64,
    pub allow_missing_ka: bool,
    pub min_len: usize,
    pub min_mdl: f64,
    pub min_margin: f64,
    pub max_candidates: usize,
    pub top_k: usize,
    pub flank_bp: usize,
    pub mito_tga_trp: bool,
    pub batch_size: usize,
    pub clade_presence_min: usize,
    pub relative_ka_frac: f64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            mode: None,
            seed_mode: SeedMode::Auto,
            strand: StrandMode::Both,
            min_ka: 0.0,
            min_ka_unanchored: 0.0,
            allow_missing_ka: false,
            min_len: 0,
            min_mdl: 10.0,
            min_margin: 10.0,
            max_candidates: 4,
            top_k: 1,
            flank_bp: 180,
            mito_tga_trp: false,
            batch_size: 2048,
            clade_presence_min: 0,
            relative_ka_frac: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsensusOptions {
    pub enabled: bool,
    pub group_by_run: bool,
    pub min_ka_unanchored: f64,
    pub min_ka_high_tier: f64,
}

impl Default for ConsensusOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            group_by_run: true,
            min_ka_unanchored: 0.0,
            min_ka_high_tier: 10.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsensusSupportRecord {
    pub target_id: String,
    pub n_corroborating_contigs: usize,
    pub n_corroborating_runs: usize,
    pub multi_group_covered_nt: usize,
    pub multi_run_frac: f64,
    pub n_polished_nt: usize,
    pub mean_rescued_ka: f64,
    pub support_rle: String,
}

/// Normalize a query ID into a consensus voting group (`run` accession when `group_by_run = true`,
/// by stripping a trailing numeric `_<id>` or `.<id>` contig suffix, else full query token).
pub fn extract_consensus_run_group(query_id: &str, group_by_run: bool) -> String {
    let tok = query_id
        .split_whitespace()
        .next()
        .unwrap_or(query_id)
        .split('|')
        .next()
        .unwrap_or(query_id);
    if !group_by_run {
        return tok.to_string();
    }
    for delim in ['_', '.'] {
        if let Some((lhs, rhs)) = tok.rsplit_once(delim) {
            if !lhs.is_empty() && !rhs.is_empty() && rhs.bytes().all(|b| b.is_ascii_digit()) {
                return lhs.to_string();
            }
        }
    }
    tok.to_string()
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
pub struct PhyloPlaceInfo {
    pub compared_orders: usize,
    pub best_in_order_species: Option<String>,
    pub best_in_order_dist: Option<f64>,
    pub best_foreign_species: Option<String>,
    pub best_foreign_order: Option<String>,
    pub best_foreign_dist: Option<f64>,
    pub placed_foreign: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phylo_check: Option<PhyloPlaceInfo>,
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

#[inline]
fn is_informative_nt_kmer(fwd: u64, k: usize, mask: u64) -> bool {
    if k < 12 {
        return true;
    }
    let m55 = 0x5555_5555_5555_5555u64 & mask;
    let e = fwd & m55;
    let o = (fwd >> 1) & m55;
    let c_t = (e & o).count_ones() as usize;
    let c_g = ((m55 ^ e) & o).count_ones() as usize;
    let c_c = (e & (m55 ^ o)).count_ones() as usize;
    let c_a = k - c_t - c_g - c_c;
    let max_base = c_a.max(c_c).max(c_g).max(c_t);
    if max_base * 100 >= k * 85 {
        return false;
    }
    let mask_p2 = (1u64 << (2 * (k - 2))) - 1;
    let diff_p2 = (fwd ^ (fwd >> 4)) & mask_p2;
    let m55_p2 = 0x5555_5555_5555_5555u64 & mask_p2;
    let p2_mm = ((diff_p2 | (diff_p2 >> 1)) & m55_p2).count_ones() as usize;
    if p2_mm * 100 <= (k - 2) * 15 {
        return false;
    }
    // Reject exact short-period tandem repeats (`p = 3..=min(8, k/2)`, e.g. `(CAG)n`, `(CACACTG)n`)
    let max_p = 8usize.min(k / 2);
    for p in 3..=max_p {
        let ov = k - p;
        let mp = (1u64 << (2 * ov)) - 1;
        let dp = (fwd ^ (fwd >> (2 * p))) & mp;
        if dp == 0 {
            return false;
        }
    }
    true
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

    // Collect valid informative k-mers `(hash, start_pos, parity)`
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
            if run >= k && is_informative_nt_kmer(fwd, k, mask) {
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

/// Canonical Murphy-10 reduced amino-acid alphabet (`4` bits/residue, `10^8 = 100M` keyspace):
/// `0: LVIM`, `1: FYW`, `2: AST`, `3: ED`, `4: KR`, `5: NQ`, `6: C`, `7: G`, `8: H`, `9: P`.
const AA_TO_MURPHY10: [u8; 20] = [
    2, // A -> AST
    6, // C -> C
    3, // D -> ED
    3, // E -> ED
    1, // F -> FYW
    7, // G -> G
    8, // H -> H
    0, // I -> LVIM
    4, // K -> KR
    0, // L -> LVIM
    0, // M -> LVIM
    5, // N -> NQ
    9, // P -> P
    5, // Q -> NQ
    4, // R -> KR
    2, // S -> AST
    2, // T -> AST
    0, // V -> LVIM
    1, // W -> FYW
    1, // Y -> FYW
];

const N_LOG2_N: [f64; 21] = [
    0.0,
    0.0,
    2.0,
    4.754887502163468,
    8.0,
    11.60964047443681,
    15.509775004326936,
    19.65148445440323,
    24.0,
    28.52932501298081,
    33.21928094887362,
    38.05374780501027,
    43.01955000865387,
    48.1057163358342,
    53.30296890880646,
    58.60335893412778,
    64.0,
    69.48686830125577,
    75.05865002596162,
    80.71062275542812,
    86.43856189774725,
];

/// Reject low-complexity homopolymer/simple-repeat 3-bit k-mers where one class occupies >= 70%
/// of residues, fewer than 3 distinct classes appear (for `aa_k >= 6`), or Shannon entropy < 1.25 bits.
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
    let mut distinct = 0usize;
    let mut sum_nlogn = 0.0f64;
    for &cnt in &counts {
        if cnt > 0 {
            distinct += 1;
            sum_nlogn += N_LOG2_N[cnt as usize];
        }
    }
    if aa_k >= 6 && distinct < 3 {
        return false;
    }
    let h = (N_LOG2_N[aa_k] - sum_nlogn) / (aa_k as f64);
    h >= 1.25 - 1e-9
}

/// Reject low-complexity 4-bit Murphy-10 k-mers where one class occupies >= 70% of residues,
/// fewer than 3 distinct classes appear (for `aa_k >= 6`), or Shannon entropy < 1.45 bits.
#[inline]
fn is_informative_4bit_kmer(mut key: u64, aa_k: usize) -> bool {
    let mut counts = [0u8; 10];
    let max_allowed = ((aa_k * 7 + 9) / 10).max(3) as u8;
    for _ in 0..aa_k {
        let c = (key & 15) as usize;
        if c >= 10 {
            return false;
        }
        counts[c] += 1;
        if counts[c] >= max_allowed {
            return false;
        }
        key >>= 4;
    }
    let mut distinct = 0usize;
    let mut sum_nlogn = 0.0f64;
    for &cnt in &counts {
        if cnt > 0 {
            distinct += 1;
            sum_nlogn += N_LOG2_N[cnt as usize];
        }
    }
    if aa_k >= 6 && distinct < 3 {
        return false;
    }
    let h = (N_LOG2_N[aa_k] - sum_nlogn) / (aa_k as f64);
    h >= 1.45 - 1e-9
}

/// Extract physicochemical 8-class (`3` bits/residue) minimizers `(hash_key, aa_pos)`
/// from an amino-acid index slice (`0..20` valid AA, `>= 20` stop/ambiguous breaks k-mer).
pub fn extract_biophys_minimizers_from_aa(
    aa_seq: &[u8],
    aa_k: usize,
    aa_w: usize,
    out: &mut Vec<(u64, u32)>,
) {
    extract_aa_minimizers_from_aa(aa_seq, aa_k, aa_w, AaAlphabet::Biophys8, out);
}

/// Extract reduced-alphabet (`biophys8` 3-bit or `murphy10` 4-bit) minimizers `(hash_key, aa_pos)`
/// from an amino-acid index slice (`0..20` valid AA, `>= 20` stop/ambiguous breaks k-mer).
pub fn extract_aa_minimizers_from_aa(
    aa_seq: &[u8],
    aa_k: usize,
    aa_w: usize,
    alphabet: AaAlphabet,
    out: &mut Vec<(u64, u32)>,
) {
    out.clear();
    let (bits, max_k, table, salt): (usize, usize, &[u8; 20], u64) = match alphabet {
        AaAlphabet::Biophys8 => (3, 20, &AA_TO_SEED8, 0x55aa_55aa_55aa_55aa),
        AaAlphabet::Murphy10 => (4, 15, &AA_TO_MURPHY10, 0xa53c_9e17_55aa_1357),
    };
    let aa_k = aa_k.clamp(4, max_k);
    let aa_w = aa_w.max(1);
    if aa_seq.len() < aa_k {
        return;
    }
    let mask: u64 = (1u64 << (bits * aa_k)) - 1;
    let mut kmers: Vec<(u64, u32)> = Vec::with_capacity(aa_seq.len().saturating_sub(aa_k) + 1);
    let mut key: u64 = 0;
    let mut run = 0usize;
    for (idx, &aa) in aa_seq.iter().enumerate() {
        if (aa as usize) < 20 {
            let cls = table[aa as usize] as u64;
            key = ((key << bits) | cls) & mask;
            run += 1;
            let ok = if alphabet == AaAlphabet::Biophys8 {
                is_informative_3bit_kmer(key, aa_k)
            } else {
                is_informative_4bit_kmer(key, aa_k)
            };
            if run >= aa_k && ok {
                let start = (idx + 1 - aa_k) as u32;
                kmers.push((splitmix64(key ^ salt), start));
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

/// Build a 64-entry direct lookup table mapping 6-bit sense triplets (`0..64`) to reduced-alphabet
/// class code (`0..8` for `Biophys8`, `0..10` for `Murphy10`, or `255` for stop codons).
fn build_triplet64_to_aa_seed(gc: &GeneticCode, alphabet: AaAlphabet) -> [u8; 64] {
    let table = match alphabet {
        AaAlphabet::Biophys8 => &AA_TO_SEED8,
        AaAlphabet::Murphy10 => &AA_TO_MURPHY10,
    };
    let mut lut = [255u8; 64];
    for t in 0..64usize {
        if let Some(s) = gc.triplet_to_sense[t] {
            let aa = gc.sense_to_aa[s as usize] as usize;
            lut[t] = table[aa];
        }
    }
    lut
}

#[allow(dead_code)]
fn build_triplet64_to_biophys(gc: &GeneticCode) -> [u8; 64] {
    build_triplet64_to_aa_seed(gc, AaAlphabet::Biophys8)
}

/// Detect exact short-period nucleotide tandem repeats (`p = 1..=8`, e.g. `(CACACTG)n` or `(CA)n`)
/// in a 16-nt rolling 2-bit window (`win16`).
#[inline]
fn is_nt_tandem_repeat_16(win16: u32) -> bool {
    for p in 1..=8usize {
        let ov = 16 - p;
        let m = (1u32 << (2 * ov)) - 1;
        let diff = (win16 ^ (win16 >> (2 * p))) & m;
        if p <= 2 {
            let mm = ((diff | (diff >> 1)) & (0x5555_5555u32 & m)).count_ones();
            if mm <= 1 {
                return true;
            }
        } else if diff == 0 {
            return true;
        }
    }
    false
}

/// Zero-intermediate-string 3-frame reduced-alphabet minimizer extraction on an oriented nucleotide slice.
/// Appends `(hash_key, oriented_nt_pos)` across frames `0, 1, 2`.
fn extract_3frame_aa_minimizers_nt(
    oriented_nt: &[u8],
    lut64: &[u8; 64],
    aa_k: usize,
    aa_w: usize,
    alphabet: AaAlphabet,
    out: &mut Vec<(u64, u32)>,
) {
    let (bits, max_k, n_cls, salt): (usize, usize, u8, u64) = match alphabet {
        AaAlphabet::Biophys8 => (3, 20, 8, 0x55aa_55aa_55aa_55aa),
        AaAlphabet::Murphy10 => (4, 15, 10, 0xa53c_9e17_55aa_1357),
    };
    let aa_k = aa_k.clamp(4, max_k);
    let aa_w = aa_w.max(1);
    if oriented_nt.len() < 3 * aa_k {
        return;
    }
    let mask: u64 = (1u64 << (bits * aa_k)) - 1;
    let mut f_key = [0u64; 3];
    let mut f_run = [0usize; 3];
    let mut trip: usize = 0;
    let mut win16: u32 = 0;
    let mut nt_run = 0usize;
    let mut f = 0usize;

    if aa_w <= 16 {
        let mut ring = [[(0u64, 0u32); 16]; 3];
        let mut rpos = [0usize; 3];
        let mut rcnt = [0usize; 3];
        let mut last_out = [(u64::MAX, u32::MAX); 3];

        for (idx, &b) in oriented_nt.iter().enumerate() {
            if let Some(v) = nt_2bit_unambig(b) {
                trip = ((trip << 2) | (v as usize)) & 63;
                win16 = (win16 << 2) | (v as u32);
                nt_run += 1;
                if nt_run >= 16 && is_nt_tandem_repeat_16(win16) {
                    f_key = [0; 3];
                    f_run = [0; 3];
                    continue;
                }
                if nt_run >= 3 {
                    let cod_start = idx - 2;
                    if nt_run == 3 {
                        f = cod_start % 3;
                    } else {
                        f += 1;
                        if f == 3 {
                            f = 0;
                        }
                    }
                    let cls = lut64[trip];
                    if cls < n_cls {
                        f_key[f] = ((f_key[f] << bits) | (cls as u64)) & mask;
                        f_run[f] += 1;
                        let ok = if alphabet == AaAlphabet::Biophys8 {
                            is_informative_3bit_kmer(f_key[f], aa_k)
                        } else {
                            is_informative_4bit_kmer(f_key[f], aa_k)
                        };
                        if f_run[f] >= aa_k && ok {
                            let kmer_nt_start = (cod_start + 3 - 3 * aa_k) as u32;
                            let h = splitmix64(f_key[f] ^ salt);
                            ring[f][rpos[f]] = (h, kmer_nt_start);
                            let next_rp = rpos[f] + 1;
                            rpos[f] = if next_rp == aa_w { 0 } else { next_rp };
                            rcnt[f] += 1;
                            if rcnt[f] >= aa_w {
                                let base = rpos[f];
                                let mut best = ring[f][base];
                                let mut idx_r = base;
                                for _ in 1..aa_w {
                                    idx_r += 1;
                                    if idx_r == aa_w {
                                        idx_r = 0;
                                    }
                                    let cand = ring[f][idx_r];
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
                win16 = 0;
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
            win16 = (win16 << 2) | (v as u32);
            nt_run += 1;
            if nt_run >= 16 && is_nt_tandem_repeat_16(win16) {
                f_key = [0; 3];
                f_run = [0; 3];
                continue;
            }
            if nt_run >= 3 {
                let cod_start = idx - 2;
                if nt_run == 3 {
                    f = cod_start % 3;
                } else {
                    f += 1;
                    if f == 3 {
                        f = 0;
                    }
                }
                let cls = lut64[trip];
                if cls < n_cls {
                    f_key[f] = ((f_key[f] << bits) | (cls as u64)) & mask;
                    f_run[f] += 1;
                    let ok = if alphabet == AaAlphabet::Biophys8 {
                        is_informative_3bit_kmer(f_key[f], aa_k)
                    } else {
                        is_informative_4bit_kmer(f_key[f], aa_k)
                    };
                    if f_run[f] >= aa_k && ok {
                        let kmer_nt_start = (cod_start + 3 - 3 * aa_k) as u32;
                        let h = splitmix64(f_key[f] ^ salt);
                        frame_kmers[f].push((h, kmer_nt_start));
                    }
                } else {
                    f_key[f] = 0;
                    f_run[f] = 0;
                }
            }
        } else {
            trip = 0;
            win16 = 0;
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

#[allow(dead_code)]
fn extract_3frame_biophys_minimizers_nt(
    oriented_nt: &[u8],
    lut64: &[u8; 64],
    aa_k: usize,
    aa_w: usize,
    out: &mut Vec<(u64, u32)>,
) {
    extract_3frame_aa_minimizers_nt(oriented_nt, lut64, aa_k, aa_w, AaAlphabet::Biophys8, out);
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
    has_rev_aa_seeds: bool,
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
    #[inline]
    pub fn has_rev_aa_seeds(&self) -> bool {
        self.has_rev_aa_seeds
    }

    pub fn build(raw_targets: &[RawSeq], opts: IndexOptions) -> Self {
        let is_protein = opts.mode == SeqMode::Protein;
        let gc = if opts.mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let mut targets = Vec::with_capacity(raw_targets.len());
        for r in raw_targets {
            let seq_bytes = sanitize_target_bytes(&r.raw_bytes, is_protein);
            if seq_bytes.is_empty() {
                continue;
            }
            let has_terminal_stop =
                if !is_protein && seq_bytes.len() >= 3 && seq_bytes.len().is_multiple_of(3) {
                    let n = seq_bytes.len();
                    is_unambiguous_stop_triplet_bytes(
                        seq_bytes[n - 3],
                        seq_bytes[n - 2],
                        seq_bytes[n - 1],
                        &gc,
                    )
                } else {
                    false
                };
            let t_idx = targets.len() as u32;
            targets.push(IndexedTarget {
                target_idx: t_idx,
                target_id: r.id.clone(),
                logical_gene_id: split_logical_gene_id(&r.id),
                seq_bytes,
                has_terminal_stop,
            });
        }
        Self::build_from_targets(targets, opts, &gc)
    }

    /// Build an index while consuming `raw_targets` in place so raw FASTA buffers are freed
    /// incrementally instead of duplicating target sequence memory.
    pub fn build_owned(raw_targets: Vec<RawSeq>, opts: IndexOptions) -> Self {
        let is_protein = opts.mode == SeqMode::Protein;
        let gc = if opts.mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let mut targets = Vec::with_capacity(raw_targets.len());
        for r in raw_targets {
            let seq_bytes = sanitize_target_bytes(&r.raw_bytes, is_protein);
            drop(r.raw_bytes);
            if seq_bytes.is_empty() {
                continue;
            }
            let has_terminal_stop =
                if !is_protein && seq_bytes.len() >= 3 && seq_bytes.len().is_multiple_of(3) {
                    let n = seq_bytes.len();
                    is_unambiguous_stop_triplet_bytes(
                        seq_bytes[n - 3],
                        seq_bytes[n - 2],
                        seq_bytes[n - 1],
                        &gc,
                    )
                } else {
                    false
                };
            let t_idx = targets.len() as u32;
            let logical_gene_id = split_logical_gene_id(&r.id);
            targets.push(IndexedTarget {
                target_idx: t_idx,
                target_id: r.id,
                logical_gene_id,
                seq_bytes,
                has_terminal_stop,
            });
        }
        Self::build_from_targets(targets, opts, &gc)
    }

    fn build_from_targets(
        targets: Vec<IndexedTarget>,
        mut opts: IndexOptions,
        gc: &GeneticCode,
    ) -> Self {
        let is_protein = opts.mode == SeqMode::Protein;
        if is_protein {
            opts.seed_mode = SeedMode::Aa6;
        }
        let eff_max_occ = if opts.unbounded_max_occ {
            0
        } else if opts.max_occ > 0 {
            opts.max_occ
        } else {
            ((targets.len() as f64 * 0.005).ceil() as usize).max(50)
        };
        opts.max_occ = eff_max_occ;
        if opts.unbounded_max_occ && opts.aa_k <= 6 && targets.len() >= 500 {
            eprintln!(
                "[squint index warning] --max-occ unlimited / --no-max-occ paired with --aa-k {} on {} targets disables high-frequency seed pruning and may cause O(N*M) seed/DP blowup.",
                opts.aa_k,
                targets.len()
            );
        }

        let build_nt = matches!(opts.seed_mode, SeedMode::Auto | SeedMode::Nt | SeedMode::Both)
            && !is_protein;
        let build_aa = matches!(opts.seed_mode, SeedMode::Auto | SeedMode::Aa6 | SeedMode::Both)
            && opts.mode != SeqMode::Dna;

        const CHUNK_TARGETS: usize = 262_144;

        let nt_table = if build_nt {
            let mut all_nt = Vec::new();
            for chunk in targets.chunks(CHUNK_TARGETS) {
                let per_chunk: Vec<Vec<(u64, u64)>> = chunk
                    .par_iter()
                    .map(|t| {
                        let mut nt_post = Vec::new();
                        let mut mins = Vec::new();
                        extract_nt_minimizers(&t.seq_bytes, opts.k, opts.w, &mut mins);
                        nt_post.reserve(mins.len());
                        for (h, pos, parity) in mins {
                            let packed = ((t.target_idx as u64) << 32)
                                | ((pos as u64) << 1)
                                | (parity as u64);
                            nt_post.push((h, packed));
                        }
                        nt_post
                    })
                    .collect();
                let extra: usize = per_chunk.iter().map(Vec::len).sum();
                all_nt.reserve(extra);
                for v in per_chunk {
                    all_nt.extend(v);
                }
            }
            CsrSeedTable::from_raw_postings(all_nt, eff_max_occ)
        } else {
            CsrSeedTable::from_raw_postings(Vec::new(), eff_max_occ)
        };

        let biophys_lut64 = build_triplet64_to_aa_seed(gc, opts.aa_alphabet);
        let mut has_rev_aa_seeds = false;

        let aa_table = if build_aa {
            let mut all_aa = Vec::new();
            for chunk in targets.chunks(CHUNK_TARGETS) {
                let per_chunk: Vec<(Vec<(u64, u64)>, bool)> = chunk
                    .par_iter()
                    .map(|t| {
                        let mut aa_post = Vec::new();
                        let mut local_rev = false;
                        if is_protein {
                            let aa_vec: Vec<u8> = t
                                .seq_bytes
                                .iter()
                                .map(|&b| {
                                    byte_to_aa_mask(b)
                                        .filter(|m| m.count_ones() == 1)
                                        .map(|m| m.trailing_zeros() as u8)
                                        .unwrap_or(255)
                                })
                                .collect();
                            let mut mins = Vec::new();
                            extract_aa_minimizers_from_aa(
                                &aa_vec,
                                opts.aa_k,
                                opts.aa_w,
                                opts.aa_alphabet,
                                &mut mins,
                            );
                            aa_post.reserve(mins.len());
                            for (h, aa_pos) in mins {
                                let packed = ((t.target_idx as u64) << 32) | ((aa_pos as u64) << 1);
                                aa_post.push((h, packed));
                            }
                        } else {
                            let is_genomic_target = !t.seq_bytes.len().is_multiple_of(3)
                                || (t.seq_bytes.len() >= 300
                                    && count_internal_stops_nt(&t.seq_bytes, gc, true).0 > 0);
                            if is_genomic_target {
                                let mut mins_plus = Vec::new();
                                extract_3frame_aa_minimizers_nt(
                                    &t.seq_bytes,
                                    &biophys_lut64,
                                    opts.aa_k,
                                    opts.aa_w,
                                    opts.aa_alphabet,
                                    &mut mins_plus,
                                );
                                let rc_t = reverse_complement_nt(&t.seq_bytes);
                                let mut mins_minus = Vec::new();
                                extract_3frame_aa_minimizers_nt(
                                    &rc_t,
                                    &biophys_lut64,
                                    opts.aa_k,
                                    opts.aa_w,
                                    opts.aa_alphabet,
                                    &mut mins_minus,
                                );
                                aa_post.reserve(mins_plus.len() + mins_minus.len());
                                for (h, nt_pos) in mins_plus {
                                    let packed =
                                        ((t.target_idx as u64) << 32) | ((nt_pos as u64) << 1);
                                    aa_post.push((h, packed));
                                }
                                if !mins_minus.is_empty() {
                                    local_rev = true;
                                }
                                for (h, rc_nt_pos) in mins_minus {
                                    let packed = ((t.target_idx as u64) << 32)
                                        | ((rc_nt_pos as u64) << 1)
                                        | 1u64;
                                    aa_post.push((h, packed));
                                }
                            } else {
                                let aa_vec = translate_frame_aa(&t.seq_bytes, 0, gc);
                                let mut mins = Vec::new();
                                extract_aa_minimizers_from_aa(
                                    &aa_vec,
                                    opts.aa_k,
                                    opts.aa_w,
                                    opts.aa_alphabet,
                                    &mut mins,
                                );
                                aa_post.reserve(mins.len());
                                for (h, aa_pos) in mins {
                                    let nt_pos = 3 * aa_pos;
                                    let packed =
                                        ((t.target_idx as u64) << 32) | ((nt_pos as u64) << 1);
                                    aa_post.push((h, packed));
                                }
                            }
                        }
                        (aa_post, local_rev)
                    })
                    .collect();
                let extra: usize = per_chunk.iter().map(|x| x.0.len()).sum();
                all_aa.reserve(extra);
                for (v, lr) in per_chunk {
                    if lr {
                        has_rev_aa_seeds = true;
                    }
                    all_aa.extend(v);
                }
            }
            CsrSeedTable::from_raw_postings(all_aa, eff_max_occ)
        } else {
            CsrSeedTable::from_raw_postings(Vec::new(), eff_max_occ)
        };

        Self {
            opts,
            targets,
            nt_table,
            aa_table,
            biophys_lut64,
            has_rev_aa_seeds,
        }
    }

    fn write_sqi_to_writer<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        w.write_all(SQI_MAGIC)?;
        let mode_byte: u8 = match self.opts.mode {
            SeqMode::Codon => 0,
            SeqMode::Protein => 1,
            SeqMode::Dna => 2,
            SeqMode::Hybrid => 3,
        };
        w.write_all(&[mode_byte])?;
        let sm_byte = self.opts.seed_mode.to_u8()
            | if self.opts.aa_alphabet == AaAlphabet::Murphy10 {
                0x80
            } else {
                0
            };
        w.write_all(&[sm_byte])?;
        w.write_all(&[u8::from(self.opts.mito_tga_trp)])?;
        let hdb_pol: u8 = match self.opts.hdb_target {
            HdbTargetPolicy::Auto => 0,
            HdbTargetPolicy::Ancestral => 1,
            HdbTargetPolicy::Representative => 2,
        };
        w.write_all(&[hdb_pol])?;
        w.write_all(&(self.opts.k as u32).to_le_bytes())?;
        w.write_all(&(self.opts.w as u32).to_le_bytes())?;
        w.write_all(&(self.opts.aa_k as u32).to_le_bytes())?;
        w.write_all(&(self.opts.aa_w as u32).to_le_bytes())?;
        w.write_all(&(self.opts.max_occ as u32).to_le_bytes())?;
        w.write_all(&(self.targets.len() as u32).to_le_bytes())?;

        let write_str = |out: &mut W, s: &str| -> std::io::Result<()> {
            out.write_all(&(s.len() as u32).to_le_bytes())?;
            out.write_all(s.as_bytes())
        };
        for t in &self.targets {
            write_str(w, &t.target_id)?;
            write_str(w, &t.logical_gene_id)?;
            w.write_all(&[u8::from(t.has_terminal_stop)])?;
            w.write_all(&(t.seq_bytes.len() as u32).to_le_bytes())?;
            w.write_all(&t.seq_bytes)?;
        }

        let write_csr = |out: &mut W, tbl: &CsrSeedTable| -> std::io::Result<()> {
            out.write_all(&(tbl.keys.len() as u64).to_le_bytes())?;
            for &k in &tbl.keys {
                out.write_all(&k.to_le_bytes())?;
            }
            out.write_all(&(tbl.offsets.len() as u64).to_le_bytes())?;
            for &o in &tbl.offsets {
                out.write_all(&o.to_le_bytes())?;
            }
            out.write_all(&(tbl.postings.len() as u64).to_le_bytes())?;
            for &p in &tbl.postings {
                out.write_all(&p.to_le_bytes())?;
            }
            Ok(())
        };
        write_csr(w, &self.nt_table)?;
        write_csr(w, &self.aa_table)?;
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        let _ = self.write_sqi_to_writer(&mut buf);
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
        let raw_sm = read_u8(&mut pos)?;
        let aa_alphabet = if (raw_sm & 0x80) != 0 {
            AaAlphabet::Murphy10
        } else {
            AaAlphabet::Biophys8
        };
        let seed_mode = SeedMode::from_u8(raw_sm)?;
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
        let has_rev_aa_seeds = aa_table.postings.iter().any(|&p| (p & 1) != 0);
        let gc = if mito_tga_trp {
            GeneticCode::mitochondrial_tga_trp()
        } else {
            GeneticCode::standard()
        };
        let biophys_lut64 = build_triplet64_to_aa_seed(&gc, aa_alphabet);

        Ok(Self {
            opts: IndexOptions {
                mode,
                seed_mode,
                k,
                w,
                aa_k,
                aa_w,
                max_occ,
                unbounded_max_occ: max_occ == 0,
                aa_alphabet,
                hdb_target,
                mito_tga_trp,
            },
            targets,
            nt_table,
            aa_table,
            biophys_lut64,
            has_rev_aa_seeds,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_to_file(&self, path: &Path) -> Result<(), String> {
        let f = File::create(path).map_err(|e| format!("Failed creating '{}': {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        self.write_sqi_to_writer(&mut w)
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamCompression {
    Plain,
    Gzip,
    Zstd,
}

#[cfg(not(target_arch = "wasm32"))]
fn detect_file_compression(path: &Path) -> StreamCompression {
    if let Ok(mut f) = File::open(path) {
        let mut hdr = [0u8; 4];
        if let Ok(n) = f.read(&mut hdr) {
            if n >= 2 && hdr[0] == 0x1f && hdr[1] == 0x8b {
                return StreamCompression::Gzip;
            }
            if n >= 4 && hdr[..4] == [0x28, 0xb5, 0x2f, 0xfd] {
                return StreamCompression::Zstd;
            }
        }
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "gz" | "bgz" => StreamCompression::Gzip,
        "zst" | "zstd" => StreamCompression::Zstd,
        _ => StreamCompression::Plain,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn open_path_buf_reader(path: &Path) -> Result<(Box<dyn BufRead>, Option<std::process::Child>), String> {
    let comp = detect_file_compression(path);
    match comp {
        StreamCompression::Gzip => {
            let mut child = std::process::Command::new("gzip")
                .arg("-dfc")
                .arg(path)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .map_err(|e| format!("Failed spawning 'gzip -dfc {}': {e}", path.display()))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| format!("Failed capturing stdout of gzip for '{}'", path.display()))?;
            Ok((Box::new(BufReader::with_capacity(1 << 20, stdout)), Some(child)))
        }
        StreamCompression::Zstd => {
            let mut child = std::process::Command::new("zstd")
                .args(["-dfc", "-q"])
                .arg(path)
                .stdout(std::process::Stdio::piped())
                .spawn()
                .map_err(|e| format!("Failed spawning 'zstd -dfc -q {}': {e}", path.display()))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| format!("Failed capturing stdout of zstd for '{}'", path.display()))?;
            Ok((Box::new(BufReader::with_capacity(1 << 20, stdout)), Some(child)))
        }
        StreamCompression::Plain => {
            let f = File::open(path).map_err(|e| format!("Failed opening '{}': {e}", path.display()))?;
            Ok((Box::new(BufReader::with_capacity(1 << 20, f)), None))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_fasta_text_auto(path: &Path) -> Result<String, String> {
    match detect_file_compression(path) {
        StreamCompression::Plain => {
            fs::read_to_string(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))
        }
        StreamCompression::Gzip => {
            let out = std::process::Command::new("gzip")
                .arg("-dfc")
                .arg(path)
                .output()
                .map_err(|e| format!("Failed running 'gzip -dfc {}': {e}", path.display()))?;
            if !out.status.success() {
                let err_msg = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "gzip decompression failed for '{}': {}",
                    path.display(),
                    err_msg.trim()
                ));
            }
            String::from_utf8(out.stdout)
                .map_err(|e| format!("Invalid UTF-8 after gzip decompression of '{}': {e}", path.display()))
        }
        StreamCompression::Zstd => {
            let out = std::process::Command::new("zstd")
                .args(["-dfc", "-q"])
                .arg(path)
                .output()
                .map_err(|e| format!("Failed running 'zstd -dfc -q {}': {e}", path.display()))?;
            if !out.status.success() {
                let err_msg = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "zstd decompression failed for '{}': {}",
                    path.display(),
                    err_msg.trim()
                ));
            }
            String::from_utf8(out.stdout)
                .map_err(|e| format!("Invalid UTF-8 after zstd decompression of '{}': {e}", path.display()))
        }
    }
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

    let (mut reader, mut child_opt) = open_path_buf_reader(path)?;
    let mut line_buf = String::with_capacity(4096);
    let mut first_nonempty: Option<String> = None;
    loop {
        line_buf.clear();
        let n = reader
            .read_line(&mut line_buf)
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        let trimmed = line_buf.trim();
        if !trimmed.is_empty() && !trimmed.starts_with(';') {
            first_nonempty = Some(line_buf.clone());
            break;
        }
    }
    let Some(first_ln) = first_nonempty else {
        if let Some(ref mut c) = child_opt {
            let _ = c.wait();
        }
        return Err(format!("No sequences found in '{}'", path.display()));
    };

    let first_trimmed = first_ln.trim_start();
    if first_trimmed.starts_with('>') {
        // Stream FASTA records directly without duplicating a full-file `String` or `aligned_seqs`.
        let mut seqs = Vec::new();
        let mut cur_id = first_trimmed[1..]
            .split_whitespace()
            .next()
            .unwrap_or("seq")
            .to_string();
        let mut cur_bytes: Vec<u8> = Vec::new();
        loop {
            line_buf.clear();
            let n = reader
                .read_line(&mut line_buf)
                .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
            if n == 0 {
                break;
            }
            let ln = line_buf.trim();
            if ln.is_empty() || ln.starts_with(';') {
                continue;
            }
            if let Some(rest) = ln.strip_prefix('>') {
                seqs.push(RawSeq {
                    id: std::mem::replace(
                        &mut cur_id,
                        rest.split_whitespace().next().unwrap_or("seq").to_string(),
                    ),
                    raw_bytes: std::mem::take(&mut cur_bytes),
                });
            } else {
                for &b in ln.as_bytes() {
                    if !b.is_ascii_whitespace() && b != b'-' && b != b'.' {
                        cur_bytes.push(b);
                    }
                }
            }
        }
        seqs.push(RawSeq {
            id: cur_id,
            raw_bytes: cur_bytes,
        });
        if let Some(ref mut c) = child_opt {
            let _ = c.wait();
        }
        if seqs.is_empty() {
            return Err(format!("No sequences found in '{}'", path.display()));
        }
        return Ok(seqs);
    }

    let mut rest_text = first_ln;
    reader
        .read_to_string(&mut rest_text)
        .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    if let Some(ref mut c) = child_opt {
        let _ = c.wait();
    }

    let trimmed = rest_text.trim_start();
    if trimmed.starts_with("#NEXUS") || trimmed.starts_with("#nexus") {
        let (seqs, _) = parse_sequences_str(&rest_text);
        if seqs.is_empty() {
            return Err(format!("No sequences found in '{}'", path.display()));
        }
        return Ok(seqs);
    }

    // Check PHYLIP header (`NTAX NCHAR`)
    {
        let (seqs, _) = parse_sequences_str(&rest_text);
        if !seqs.is_empty()
            && !trimmed.starts_with('#')
            && trimmed
                .lines()
                .next()
                .is_some_and(|l| l.split_whitespace().count() == 2 && l.split_whitespace().all(|t| t.parse::<usize>().is_ok()))
        {
            return Ok(seqs);
        }
    }

    // Otherwise parse as an HDB/HNEX manifest (one path per line or `<gene_id>\t<path>[\t<preferred_taxon>]`)
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::new();
    for (ln_no, raw_ln) in rest_text.lines().enumerate() {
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

#[inline]
pub fn is_nucleotide_query_bytes(raw: &[u8]) -> bool {
    let mut total = 0usize;
    let mut acgtun = 0usize;
    for &b in raw {
        if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
            continue;
        }
        total += 1;
        let u = b.to_ascii_uppercase();
        if matches!(u, b'A' | b'C' | b'G' | b'T' | b'U' | b'N') {
            acgtun += 1;
        }
    }
    total >= 45 && acgtun * 100 >= total * 88
}

#[inline]
pub fn is_protein_query_bytes(raw: &[u8]) -> bool {
    let mut alpha_total = 0usize;
    let mut prot_only = 0usize;
    for &b in raw {
        let u = b.to_ascii_uppercase();
        if u.is_ascii_alphabetic() {
            alpha_total += 1;
            if matches!(u, b'E' | b'F' | b'I' | b'L' | b'P' | b'Q') {
                prot_only += 1;
            }
        }
    }
    alpha_total >= 15 && prot_only * 100 > alpha_total * 15
}

pub fn parse_queries_from_fasta_str(
    fasta: &str,
    min_ka: f64,
    min_len: usize,
    is_protein: bool,
) -> Vec<QueryRecord> {
    parse_queries_from_fasta_str_opts(fasta, min_ka, min_len, is_protein, false)
}

pub fn parse_queries_from_fasta_str_opts(
    fasta: &str,
    min_ka: f64,
    min_len: usize,
    is_protein: bool,
    allow_missing_ka: bool,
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
                match ka {
                    Some(v) => v >= min_ka,
                    None => allow_missing_ka,
                }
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
                    if byte_to_aa_mask(u).is_some() || u == b'*' {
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
    allow_missing_ka: bool,
    check_prot_mismatch: bool,
    seen_headers: usize,
    seen_with_ka: usize,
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
            allow_missing_ka: false,
            check_prot_mismatch: false,
            seen_headers: 0,
            seen_with_ka: 0,
        }
    }

    pub fn with_allow_missing_ka(mut self, allow: bool) -> Self {
        self.allow_missing_ka = allow;
        self
    }

    pub fn with_prot_mismatch_guard(mut self, guard: bool) -> Self {
        self.check_prot_mismatch = guard;
        self
    }

    pub fn seen_headers(&self) -> usize {
        self.seen_headers
    }

    pub fn seen_with_ka(&self) -> usize {
        self.seen_with_ka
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
        let mut cur_alpha_total = 0usize;
        let mut cur_prot_only = 0usize;
        let mut in_record = false;

        let check_mismatch = |id: &str, alpha_tot: usize, prot_only: usize| -> Result<(), String> {
            if alpha_tot >= 15 && prot_only * 100 > alpha_tot * 15 {
                let pct = 100.0 * (prot_only as f64) / (alpha_tot as f64);
                return Err(format!(
                    "Alphabet mismatch: query '{id}' contains {pct:.1}% protein-only residues (E/F/I/L/P/Q) against a nucleotide target index; re-index targets with '--mode protein' or provide nucleotide queries."
                ));
            }
            Ok(())
        };

        if let Some(hdr) = self.pending_header.take() {
            let (id, ka) = parse_logan_header(&hdr);
            cur_keep = if self.min_ka > 0.0 {
                match ka {
                    Some(v) => v >= self.min_ka,
                    None => self.allow_missing_ka,
                }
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
                if in_record {
                    if self.check_prot_mismatch && !self.is_protein {
                        check_mismatch(&cur_id, cur_alpha_total, cur_prot_only)?;
                    }
                    if cur_keep && !cur_id.is_empty() && cur_seq.len() >= self.min_len.max(1) {
                        batch.push(QueryRecord {
                            id: cur_id,
                            ka: cur_ka,
                            raw_bytes: cur_seq,
                        });
                    }
                }
                break;
            }
            let ln = self.line_buf.trim();
            if ln.is_empty() {
                continue;
            }
            if let Some(hdr) = ln.strip_prefix('>') {
                if in_record {
                    if self.check_prot_mismatch && !self.is_protein {
                        check_mismatch(&cur_id, cur_alpha_total, cur_prot_only)?;
                    }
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
                        self.seen_headers += 1;
                        let (_, next_ka) = parse_logan_header(hdr);
                        if next_ka.is_some() {
                            self.seen_with_ka += 1;
                        }
                        self.pending_header = Some(hdr.to_string());
                        break;
                    }
                }
                self.seen_headers += 1;
                let (id, ka) = parse_logan_header(hdr);
                if ka.is_some() {
                    self.seen_with_ka += 1;
                }
                cur_alpha_total = 0;
                cur_prot_only = 0;
                cur_keep = if self.min_ka > 0.0 {
                    match ka {
                        Some(v) => v >= self.min_ka,
                        None => self.allow_missing_ka,
                    }
                } else {
                    true
                };
                if cur_keep {
                    cur_id = id;
                    cur_ka = ka;
                } else {
                    cur_id = id;
                    cur_ka = None;
                }
                in_record = true;
            } else if in_record {
                if self.check_prot_mismatch && !self.is_protein {
                    for &b in ln.as_bytes() {
                        let u = b.to_ascii_uppercase();
                        if u.is_ascii_alphabetic() {
                            cur_alpha_total += 1;
                            if matches!(u, b'E' | b'F' | b'I' | b'L' | b'P' | b'Q') {
                                cur_prot_only += 1;
                            }
                        }
                    }
                }
                if cur_keep {
                    for &b in ln.as_bytes() {
                        if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
                            continue;
                        }
                        let u = b.to_ascii_uppercase();
                        if self.is_protein {
                            if byte_to_aa_mask(u).is_some() || u == b'*' {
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

struct Stage1Scratch {
    q_mins_nt: Vec<(u64, u32, u8)>,
    q_mins_aa: Vec<(u64, u32)>,
    flat_hits: Vec<(u64, u32, u32)>,
    hlist: Vec<(u32, u32, u16)>,
}

impl Stage1Scratch {
    fn new() -> Self {
        Self {
            q_mins_nt: Vec::with_capacity(512),
            q_mins_aa: Vec::with_capacity(512),
            flat_hits: Vec::with_capacity(1024),
            hlist: Vec::with_capacity(128),
        }
    }

    fn reset(&mut self) {
        if self.q_mins_nt.capacity() > 65_536 {
            self.q_mins_nt.clear();
            self.q_mins_nt.shrink_to(8192);
        } else {
            self.q_mins_nt.clear();
        }
        if self.q_mins_aa.capacity() > 65_536 {
            self.q_mins_aa.clear();
            self.q_mins_aa.shrink_to(8192);
        } else {
            self.q_mins_aa.clear();
        }
        if self.flat_hits.capacity() > 65_536 {
            self.flat_hits.clear();
            self.flat_hits.shrink_to(8192);
        } else {
            self.flat_hits.clear();
        }
        if self.hlist.capacity() > 65_536 {
            self.hlist.clear();
            self.hlist.shrink_to(8192);
        } else {
            self.hlist.clear();
        }
    }
}

thread_local! {
    static STAGE1_SCRATCH: std::cell::RefCell<Stage1Scratch> =
        std::cell::RefCell::new(Stage1Scratch::new());
}

fn find_stage1_candidates(
    index: &SquintIndex,
    query_bytes: &[u8],
    rc_opt: &mut Option<Vec<u8>>,
    eff_mode: SeqMode,
    query_is_nt_on_prot: bool,
    seed_mode: SeedMode,
    strand_mode: StrandMode,
    need_distinct_genes: usize,
) -> Vec<CandidateChain> {
    let q_len = query_bytes.len();
    let is_protein_targets = index.opts.mode == SeqMode::Protein;
    let is_prot_x_prot = is_protein_targets && !query_is_nt_on_prot;
    let is_coding = query_is_nt_on_prot || matches!(eff_mode, SeqMode::Hybrid | SeqMode::Codon);
    let allow_plus = matches!(strand_mode, StrandMode::Both | StrandMode::Plus);
    let allow_minus = !is_prot_x_prot && matches!(strand_mode, StrandMode::Both | StrandMode::Minus);

    let use_nt = !is_protein_targets
        && !index.nt_table.keys.is_empty()
        && matches!(seed_mode, SeedMode::Auto | SeedMode::Nt | SeedMode::Both);
    let use_aa = !index.aa_table.keys.is_empty()
        && (is_protein_targets || eff_mode != SeqMode::Dna)
        && matches!(seed_mode, SeedMode::Auto | SeedMode::Aa6 | SeedMode::Both);

    let mut chains_by_ts: HashMap<(u32, char), CandidateChain> = HashMap::new();

    STAGE1_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.reset();
        let Stage1Scratch {
            ref mut q_mins_nt,
            ref mut q_mins_aa,
            ref mut flat_hits,
            ref mut hlist,
        } = *sc;

        if use_nt {
            extract_nt_minimizers(query_bytes, index.opts.k, index.opts.w, q_mins_nt);
            let k = index.opts.k;
            let span = k as u16;
            for &(h, q_fwd_pos, q_par) in q_mins_nt.iter() {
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
                        hlist,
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

        let (distinct_nt_genes, best_nt_score, best_nt_target_len): (usize, f64, usize) = {
            let mut gset: HashSet<&str> = HashSet::new();
            let mut bscore = 0.0f64;
            let mut btlen = 0usize;
            for ch in chains_by_ts.values() {
                let tgt = &index.targets[ch.target_idx as usize];
                gset.insert(tgt.logical_gene_id.as_str());
                if ch.score > bscore {
                    bscore = ch.score;
                    btlen = tgt.seq_bytes.len();
                }
            }
            (gset.len(), bscore, btlen)
        };

        // Cascade `aa6` under `Auto` when `nt` found 0 candidates or only a marginal < 45-bp chain;
        // under explicit `Both`, skip `aa6` if `nt` already found >= 2 competing genes with >= 90-bp chain
        // OR >= 1 strong near-full-coverage `nt` chain (`>= 180` and `>= 0.45 * min(q_len, target_len)`).
        let run_aa_now = use_aa
            && match seed_mode {
                SeedMode::Aa6 => true,
                SeedMode::Both => {
                    let strong_single_nt = distinct_nt_genes >= 1
                        && best_nt_score >= 180.0
                        && best_nt_score >= 0.45 * (q_len.min(best_nt_target_len) as f64);
                    let multi_nt =
                        distinct_nt_genes >= need_distinct_genes.min(2) && best_nt_score >= 90.0;
                    !(strong_single_nt || multi_nt)
                }
                SeedMode::Auto => distinct_nt_genes == 0 || best_nt_score < 45.0,
                SeedMode::Nt => false,
            };

        if run_aa_now {
            flat_hits.clear();
            let span: u16;
            let aa_alpha = index.opts.aa_alphabet;
            if is_prot_x_prot {
                let aa_vec: Vec<u8> = query_bytes
                    .iter()
                    .map(|&b| {
                        byte_to_aa_mask(b)
                            .filter(|m| m.count_ones() == 1)
                            .map(|m| m.trailing_zeros() as u8)
                            .unwrap_or(255)
                    })
                    .collect();
                q_mins_aa.clear();
                extract_aa_minimizers_from_aa(
                    &aa_vec,
                    index.opts.aa_k,
                    index.opts.aa_w,
                    aa_alpha,
                    q_mins_aa,
                );
                span = index.opts.aa_k as u16;
                for &(h, q_pos) in q_mins_aa.iter() {
                    for &packed in index.aa_table.lookup(h) {
                        let t_idx = (packed >> 32) as u32;
                        let t_pos = ((packed >> 1) & 0x7fff_ffff) as u32;
                        flat_hits.push((((t_idx as u64) << 3), t_pos, q_pos));
                    }
                }
            } else {
                let span_nt = 3 * index.opts.aa_k;
                span = span_nt as u16;
                let has_rev = index.has_rev_aa_seeds;
                let run_plus_scan = allow_plus || (allow_minus && has_rev);
                let run_minus_scan = allow_minus || (allow_plus && has_rev);

                if run_plus_scan {
                    q_mins_aa.clear();
                    extract_3frame_aa_minimizers_nt(
                        query_bytes,
                        &index.biophys_lut64,
                        index.opts.aa_k,
                        index.opts.aa_w,
                        aa_alpha,
                        q_mins_aa,
                    );
                    for &(h, q_nt_pos) in q_mins_aa.iter() {
                        for &packed in index.aa_table.lookup(h) {
                            let t_idx = (packed >> 32) as u32;
                            let t_raw_pos = ((packed >> 1) & 0x7fff_ffff) as usize;
                            let t_par = (packed & 1) as u8;
                            let t_nt_base = if is_protein_targets {
                                t_raw_pos.saturating_mul(3)
                            } else {
                                t_raw_pos
                            };
                            if t_par == 0 {
                                if allow_plus {
                                    let qf = (q_nt_pos % 3) as u64;
                                    flat_hits.push((
                                        ((t_idx as u64) << 3) | qf,
                                        t_nt_base as u32,
                                        q_nt_pos,
                                    ));
                                }
                            } else if allow_minus {
                                let t_len = index.targets[t_idx as usize].seq_bytes.len();
                                let q_pos_u = q_nt_pos as usize;
                                if t_nt_base + span_nt <= t_len && q_pos_u + span_nt <= q_len {
                                    let t_fwd = (t_len - t_nt_base - span_nt) as u32;
                                    let q_rc = (q_len - q_pos_u - span_nt) as u32;
                                    let qf = (q_rc % 3) as u64;
                                    flat_hits.push((
                                        ((t_idx as u64) << 3) | 4 | qf,
                                        t_fwd,
                                        q_rc,
                                    ));
                                }
                            }
                        }
                    }
                }
                if run_minus_scan {
                    let rc = rc_opt.get_or_insert_with(|| reverse_complement_nt(query_bytes));
                    q_mins_aa.clear();
                    extract_3frame_aa_minimizers_nt(
                        rc,
                        &index.biophys_lut64,
                        index.opts.aa_k,
                        index.opts.aa_w,
                        aa_alpha,
                        q_mins_aa,
                    );
                    for &(h, q_rc_pos) in q_mins_aa.iter() {
                        for &packed in index.aa_table.lookup(h) {
                            let t_idx = (packed >> 32) as u32;
                            let t_raw_pos = ((packed >> 1) & 0x7fff_ffff) as usize;
                            let t_par = (packed & 1) as u8;
                            let t_nt_base = if is_protein_targets {
                                t_raw_pos.saturating_mul(3)
                            } else {
                                t_raw_pos
                            };
                            if t_par == 0 {
                                if allow_minus {
                                    let qf = (q_rc_pos % 3) as u64;
                                    flat_hits.push((
                                        ((t_idx as u64) << 3) | 4 | qf,
                                        t_nt_base as u32,
                                        q_rc_pos,
                                    ));
                                }
                            } else if allow_plus {
                                let t_len = index.targets[t_idx as usize].seq_bytes.len();
                                let q_rc_u = q_rc_pos as usize;
                                if t_nt_base + span_nt <= t_len && q_rc_u + span_nt <= q_len {
                                    let t_fwd = (t_len - t_nt_base - span_nt) as u32;
                                    let q_fwd = (q_len - q_rc_u - span_nt) as u32;
                                    let qf = (q_fwd % 3) as u64;
                                    flat_hits.push((
                                        ((t_idx as u64) << 3) | qf,
                                        t_fwd,
                                        q_fwd,
                                    ));
                                }
                            }
                        }
                    }
                }
            }

            flat_hits.sort_unstable_by_key(|&(ts, tp, qp)| (ts, tp, qp));
            let (max_gap, max_drift) = if is_prot_x_prot {
                (500, 300)
            } else {
                (1500, 540)
            };
            let mut i = 0usize;
            while i < flat_hits.len() {
                let ts = flat_hits[i].0;
                let mut j = i + 1;
                while j < flat_hits.len() && flat_hits[j].0 == ts {
                    j += 1;
                }
                let t_idx = (ts >> 3) as u32;
                let strand = if (ts & 4) == 0 { '+' } else { '-' };
                let raw_t_len = index.targets[t_idx as usize].seq_bytes.len();
                let t_len = if query_is_nt_on_prot {
                    raw_t_len.saturating_mul(3)
                } else {
                    raw_t_len
                };
                let min_hits = if !is_prot_x_prot && t_len >= 150 && q_len >= 150 {
                    3
                } else if t_len >= 120 {
                    2
                } else {
                    1
                };
                let min_aa_score = if is_prot_x_prot {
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
                        hlist,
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
    });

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
    t_frame_off: usize,
    genomic_target_vs_sense_cds: bool,
    query_is_nt_on_prot: bool,
    oriented_t_slice: Option<Vec<u8>>,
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

fn extract_protein_nt_orf_from_winner(
    win_bytes: &[u8],
    win_start_oriented: usize,
    full_q_len: usize,
    strand: char,
    frame_in_win: usize,
    t_win_start_aa: usize,
    res: &PairHomologyResult,
    gc: &GeneticCode,
) -> (OrfExtractionInfo, [usize; 2], [usize; 2], Vec<FrameshiftEvent>) {
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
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
            min_x = min_x.min(e.idx_x);
            max_x = max_x.max(e.idx_x + 1);
            min_y = min_y.min(e.idx_y);
            max_y = max_y.max(e.idx_y + 1);
        }
    }
    if min_y >= max_y || min_x >= max_x {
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
    let mut loc_qs = (frame_in_win + 3 * min_y).min(win_bytes.len());
    let mut loc_qe = (frame_in_win + 3 * max_y).min(win_bytes.len());
    if loc_qe < loc_qs {
        std::mem::swap(&mut loc_qs, &mut loc_qe);
    }
    loc_qe -= (loc_qe - loc_qs) % 3;
    let orf_nt: Vec<u8> = win_bytes[loc_qs..loc_qe]
        .iter()
        .map(|&b| {
            let u = b.to_ascii_uppercase();
            if u == b'U' { b'T' } else { u }
        })
        .collect();
    let (internal_stops, _) = count_internal_stops_nt(&orf_nt, gc, true);
    let gs = (win_start_oriented + loc_qs).min(full_q_len);
    let ge = (win_start_oriented + loc_qe).min(full_q_len);
    let q_fwd = if strand == '+' {
        [gs, ge]
    } else {
        [full_q_len.saturating_sub(ge), full_q_len.saturating_sub(gs)]
    };
    let t_span_aa = [t_win_start_aa + min_x, t_win_start_aa + max_x];
    (
        OrfExtractionInfo {
            start_nt: q_fwd[0],
            end_nt: q_fwd[1],
            len_nt: orf_nt.len(),
            internal_stops,
            seq_nt: String::from_utf8_lossy(&orf_nt).into_owned(),
        },
        q_fwd,
        t_span_aa,
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_genomic_target_orf_from_winner(
    win_slice_q: &[u8],
    q_win_start: usize,
    oriented_t: &[u8],
    t_win_start: usize,
    t_win_end: usize,
    strand: char,
    t_frame_off: usize,
    eval_mode: SeqMode,
    res: &PairHomologyResult,
    gc: &GeneticCode,
) -> (OrfExtractionInfo, [usize; 2], [usize; 2], Vec<FrameshiftEvent>) {
    let map_t_span = |ot_s: usize, ot_e: usize| -> [usize; 2] {
        if strand == '+' {
            [t_win_start + ot_s, (t_win_start + ot_e).min(t_win_end)]
        } else {
            [
                t_win_end.saturating_sub(ot_e),
                t_win_end.saturating_sub(ot_s),
            ]
        }
    };

    if eval_mode == SeqMode::Codon {
        let mut min_cx = usize::MAX;
        let mut max_cx = 0usize;
        let mut min_cy = usize::MAX;
        let mut max_cy = 0usize;
        for e in &res.fine_edges {
            if e.posterior >= 0.50 {
                let ot_nt = t_frame_off + 3 * e.idx_y;
                if ot_nt + 3 <= oriented_t.len()
                    && is_unambiguous_stop_triplet_bytes(
                        oriented_t[ot_nt],
                        oriented_t[ot_nt + 1],
                        oriented_t[ot_nt + 2],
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
        if min_cx >= max_cx || min_cy >= max_cy {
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
        let loc_qs = (3 * min_cx).min(win_slice_q.len());
        let mut loc_qe = (3 * max_cx).min(win_slice_q.len());
        let mut ot_s = (t_frame_off + 3 * min_cy).min(oriented_t.len());
        let mut ot_e = (t_frame_off + 3 * max_cy).min(oriented_t.len());
        if loc_qe + 3 <= win_slice_q.len()
            && ot_e + 3 <= oriented_t.len()
            && is_unambiguous_stop_triplet_bytes(
                win_slice_q[loc_qe],
                win_slice_q[loc_qe + 1],
                win_slice_q[loc_qe + 2],
                gc,
            )
            && is_unambiguous_stop_triplet_bytes(
                oriented_t[ot_e],
                oriented_t[ot_e + 1],
                oriented_t[ot_e + 2],
                gc,
            )
        {
            loc_qe += 3;
            ot_e += 3;
        }
        if ot_e < ot_s {
            std::mem::swap(&mut ot_s, &mut ot_e);
        }
        ot_e -= (ot_e - ot_s) % 3;
        let orf_slice = &oriented_t[ot_s..ot_e];
        let (internal_stops, _) = count_internal_stops_nt(orf_slice, gc, true);
        let q_fwd = [q_win_start + loc_qs, q_win_start + loc_qe];
        let t_fwd = map_t_span(ot_s, ot_e);
        return (
            OrfExtractionInfo {
                start_nt: q_fwd[0],
                end_nt: q_fwd[1],
                len_nt: orf_slice.len(),
                internal_stops,
                seq_nt: String::from_utf8_lossy(orf_slice).into_owned(),
            },
            q_fwd,
            t_fwd,
            res.frameshifts.clone(),
        );
    }

    // Hybrid mode: px = query_cds (win_slice_q), py = oriented_t (genomic, may contain GT..AG introns)
    let q_len = win_slice_q.len();
    let n_q_cod = q_len / 3;
    let mut edges_by_x: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); q_len];
    for e in &res.fine_edges {
        if e.idx_x < q_len {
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

    let mut matched_codons: Vec<(usize, usize, f64)> = Vec::new(); // (q_cod, local_ot_nt, post)
    for c in 0..n_q_cod {
        let qx = 3 * c;
        let mut best_ot = usize::MAX;
        let mut best_fine = 0.0f64;
        let mut best_rank = 0.0f64;
        for &(oty, c0, f0) in &edges_by_x[qx] {
            if oty + 3 <= oriented_t.len() {
                let (c1, f1) = lookup_xy(&edges_by_x, qx + 1, oty + 1);
                let (c2, f2) = lookup_xy(&edges_by_x, qx + 2, oty + 2);
                let mean_fine = (f0 + f1 + f2) / 3.0;
                let mean_cod = (c0 + c1 + c2) / 3.0;
                let rank_score = mean_fine + 0.15 * mean_cod;
                if mean_fine >= 0.45 && rank_score > best_rank {
                    best_fine = mean_fine;
                    best_rank = rank_score;
                    best_ot = oty;
                }
            }
        }
        if best_fine >= 0.45 && best_ot != usize::MAX {
            if matched_codons.last().is_none_or(|&(_, pot, _)| best_ot >= pot + 2) {
                matched_codons.push((c, best_ot, best_fine));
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

    let (c_first, ot_s, _) = matched_codons[0];
    let (c_last, ot_last_cod, _) = *matched_codons.last().unwrap();
    let loc_qs = 3 * c_first;
    let mut loc_qe = (3 * (c_last + 1)).min(q_len);
    let mut ot_e = (ot_last_cod + 3).min(oriented_t.len());

    let q_has_term_stop = q_len >= 3
        && q_len.is_multiple_of(3)
        && is_unambiguous_stop_triplet_bytes(
            win_slice_q[q_len - 3],
            win_slice_q[q_len - 2],
            win_slice_q[q_len - 1],
            gc,
        );
    let n_q_sense = n_q_cod.saturating_sub(usize::from(q_has_term_stop));
    if q_has_term_stop
        && c_last + 1 == n_q_sense
        && loc_qe + 3 <= q_len
        && ot_e + 3 <= oriented_t.len()
        && is_unambiguous_stop_triplet_bytes(
            oriented_t[ot_e],
            oriented_t[ot_e + 1],
            oriented_t[ot_e + 2],
            gc,
        )
    {
        loc_qe += 3;
        ot_e += 3;
    }

    let mut spliced_orf: Vec<u8> = Vec::with_capacity(loc_qe.saturating_sub(loc_qs));
    let mut seg_start = matched_codons[0].1;
    let mut seg_end = (seg_start + 3).min(oriented_t.len());
    for &(_, ot, _) in &matched_codons[1..] {
        if ot >= seg_end && ot - seg_end <= 18 {
            seg_end = (ot + 3).min(oriented_t.len());
        } else {
            spliced_orf.extend_from_slice(&oriented_t[seg_start..seg_end]);
            seg_start = ot;
            seg_end = (ot + 3).min(oriented_t.len());
        }
    }
    spliced_orf.extend_from_slice(&oriented_t[seg_start..seg_end.max(ot_e)]);
    let (internal_stops, _) = count_internal_stops_nt(&spliced_orf, gc, true);
    let q_fwd = [q_win_start + loc_qs, q_win_start + loc_qe];
    let t_fwd = map_t_span(ot_s, ot_e);

    (
        OrfExtractionInfo {
            start_nt: q_fwd[0],
            end_nt: q_fwd[1],
            len_nt: spliced_orf.len(),
            internal_stops,
            seq_nt: String::from_utf8_lossy(&spliced_orf).into_owned(),
        },
        q_fwd,
        t_fwd,
        Vec::new(),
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

struct GaplessDiagStats {
    compared: usize,
    matches: usize,
    n_filled: usize,
    ov_len: usize,
    first_k: usize,
    last_k: usize,
    max_win15_mm: u32,
}

fn gapless_diag_scan(
    query_bytes: &[u8],
    ref_bytes: &[u8],
    allow_zero_diag_fallback: bool,
) -> Option<GaplessDiagStats> {
    let mut q_kmers: HashMap<u32, u32> = HashMap::with_capacity((query_bytes.len() / 2).max(16));
    let stride = if query_bytes.len() <= 300 { 1usize } else { 3usize };
    let mask30: u32 = (1u32 << 30) - 1;
    let mut key = 0u32;
    let mut run = 0usize;
    for (idx, &b) in query_bytes.iter().enumerate() {
        if let Some(v) = nt_2bit_unambig(b) {
            key = ((key << 2) | (v as u32)) & mask30;
            run += 1;
            if run >= 15 {
                let start = idx + 1 - 15;
                if stride == 1 || start % stride == 0 {
                    q_kmers
                        .entry(key)
                        .and_modify(|e| *e = u32::MAX)
                        .or_insert(start as u32);
                }
            }
        } else {
            key = 0;
            run = 0;
        }
    }

    let mut diag_votes: HashMap<isize, u32> = HashMap::with_capacity(8);
    if !q_kmers.is_empty() {
        key = 0;
        run = 0;
        for (idx, &b) in ref_bytes.iter().enumerate() {
            if let Some(v) = nt_2bit_unambig(b) {
                key = ((key << 2) | (v as u32)) & mask30;
                run += 1;
                if run >= 15 {
                    if let Some(&q_pos) = q_kmers.get(&key) {
                        if q_pos != u32::MAX {
                            let r_pos = idx + 1 - 15;
                            let d = (r_pos as isize) - (q_pos as isize);
                            *diag_votes.entry(d).or_insert(0) += 1;
                        }
                    }
                }
            } else {
                key = 0;
                run = 0;
            }
        }
    }

    let mut best_d = 0isize;
    let mut best_votes = 0u32;
    for (&d, &v) in &diag_votes {
        if v > best_votes || (v == best_votes && d < best_d) {
            best_votes = v;
            best_d = d;
        }
    }
    if best_votes < 2 {
        if allow_zero_diag_fallback && query_bytes.len().abs_diff(ref_bytes.len()) <= 3 {
            best_d = 0;
        } else {
            return None;
        }
    }

    let q_lo = 0isize.max(-best_d) as usize;
    let r_lo = best_d.max(0) as usize;
    let ov_len = query_bytes
        .len()
        .saturating_sub(q_lo)
        .min(ref_bytes.len().saturating_sub(r_lo));
    if ov_len < 45 {
        return None;
    }

    let mut compared = 0usize;
    let mut matches = 0usize;
    let mut first_k = usize::MAX;
    let mut last_k = 0usize;
    let mut mm_win: u16 = 0;
    let mut max_win15_mm = 0u32;
    for k in 0..ov_len {
        let rb = ref_bytes[r_lo + k];
        let qb = query_bytes[q_lo + k];
        if matches!(rb, b'A' | b'C' | b'G' | b'T') && matches!(qb, b'A' | b'C' | b'G' | b'T') {
            compared += 1;
            if rb == qb {
                matches += 1;
            }
            mm_win = ((mm_win << 1) | u16::from(rb != qb)) & 0x7FFF;
            let mm_cnt = mm_win.count_ones();
            if mm_cnt > max_win15_mm {
                max_win15_mm = mm_cnt;
            }
            if k < first_k {
                first_k = k;
            }
            last_k = k + 1;
        }
    }
    if first_k >= last_k {
        return None;
    }

    let n_filled = ref_bytes[r_lo + first_k..r_lo + last_k]
        .iter()
        .filter(|&&b| b == b'N')
        .count();

    Some(GaplessDiagStats {
        compared,
        matches,
        n_filled,
        ov_len,
        first_k,
        last_k,
        max_win15_mm,
    })
}

/// Fast exact 15-mer diagonal pre-check for clean gapless (or exact N-gap bridged) self-anchors.
/// Falls back to `None` (full SQUINT DNA DP) whenever identity is below 98.5%, indels/frameshifts
/// appear, or flanking coverage is incomplete.
fn try_verify_self_anchor_gapless(orf_bytes: &[u8], self_bytes: &[u8]) -> Option<SelfAnchorInfo> {
    let st = gapless_diag_scan(orf_bytes, self_bytes, false)?;
    if (st.compared + st.n_filled) * 100 < st.ov_len * 95 {
        return None;
    }
    if st.first_k > 9 || st.ov_len.saturating_sub(st.last_k) > 9 {
        return None;
    }
    if st.max_win15_mm >= 4 {
        return None;
    }
    let clean_high_id = (st.compared >= 45 && st.matches * 1000 >= st.compared * 985)
        || (st.compared >= 24 && st.n_filled >= 60 && st.matches * 1000 >= st.compared * 990);
    if !clean_high_id {
        return None;
    }

    let identity = st.matches as f64 / st.compared as f64;
    let p_mm = ((st.compared - st.matches) as f64 / st.compared as f64).min(0.70);
    let est_t = if p_mm <= 0.0 {
        0.002
    } else {
        (-0.75 * (1.0 - (4.0 / 3.0) * p_mm).ln()).clamp(0.002, 0.25)
    };

    Some(SelfAnchorInfo {
        compared_nt: st.compared,
        identity: Some(identity),
        n_bases_filled: st.n_filled,
        est_t_primary: Some(est_t),
        frameshift_verdict: None,
    })
}

fn guide_near_identical_to_contam(guide_bytes: &[u8], contam_bytes: &[u8]) -> bool {
    if let Some(st) = gapless_diag_scan(guide_bytes, contam_bytes, false) {
        st.compared >= 60 && st.matches * 50 >= st.compared * 49
    } else {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn gap_excluded_jc_distance(orf_bytes: &[u8], ref_bytes: &[u8]) -> Option<(usize, f64)> {
    let st = gapless_diag_scan(orf_bytes, ref_bytes, true)?;
    if st.compared < 60 {
        return None;
    }
    let p_mm = ((st.compared - st.matches) as f64 / st.compared as f64).min(0.70);
    let d_jc = if p_mm <= 0.0 {
        0.0
    } else {
        (-0.75 * (1.0 - (4.0 / 3.0) * p_mm).ln()).max(0.0)
    };
    Some((st.compared, d_jc))
}

/// Evaluate self-anchor consistency against the target species' own genomic projection (`self_seq`).
/// Returns `(info, self_had_60_non_n, used_gapless_fastpath)`.
fn verify_self_anchor_inner(
    orf_bytes: &[u8],
    self_bytes: &[u8],
    gc: &GeneticCode,
) -> (SelfAnchorInfo, bool, bool) {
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
            false,
        );
    }

    if let Some(fast_info) = try_verify_self_anchor_gapless(orf_bytes, self_bytes) {
        return (fast_info, true, true);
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
        false,
    )
}

/// Evaluate self-anchor consistency against the target species' own genomic projection (`self_seq`).
pub fn verify_self_anchor(
    orf_bytes: &[u8],
    self_bytes: &[u8],
    gc: &GeneticCode,
) -> (SelfAnchorInfo, bool) {
    let (info, had_60, _) = verify_self_anchor_inner(orf_bytes, self_bytes, gc);
    (info, had_60)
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

fn is_low_complexity_or_tandem_repeat(seq: &[u8]) -> bool {
    let acgt: Vec<u8> = seq
        .iter()
        .copied()
        .filter(|&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
        .collect();
    if acgt.len() < 18 {
        return false;
    }
    if acgt.len() >= 36 {
        let mut pos = 0usize;
        while pos + 36 <= acgt.len() {
            let win = &acgt[pos..pos + 36];
            let mut seen = [0u64; 64];
            let mut uniq = 0usize;
            let mut key = 0u32;
            for (idx, &b) in win.iter().enumerate() {
                let v = match b {
                    b'A' => 0u32,
                    b'C' => 1,
                    b'G' => 2,
                    _ => 3,
                };
                key = ((key << 2) | v) & 0xFFF;
                if idx >= 5 {
                    let word = (key >> 6) as usize;
                    let bit = 1u64 << (key & 63);
                    if (seen[word] & bit) == 0 {
                        seen[word] |= bit;
                        uniq += 1;
                    }
                }
            }
            if uniq < 22 {
                return true;
            }
            pos += 3;
        }
    }
    for period in [9usize, 18] {
        if acgt.len() >= period * 3 {
            let cmp_n = acgt.len() - period;
            let eq_n = acgt[..cmp_n]
                .iter()
                .zip(&acgt[period..])
                .filter(|(a, b)| a == b)
                .count();
            if eq_n * 2 >= cmp_n {
                return true;
            }
        }
    }
    false
}

fn extract_orig_orf_anchors(
    orig: &[u8],
    orf: &[u8],
    gc: &GeneticCode,
    use_codon: bool,
) -> Vec<(usize, usize)> {
    let align_mode = if use_codon {
        SeqMode::Codon
    } else {
        SeqMode::Dna
    };
    let enc_orig = EncodedSeq::from_raw(
        &RawSeq {
            id: "orig".to_string(),
            raw_bytes: orig.to_vec(),
        },
        align_mode,
        gc,
    );
    let enc_orf = EncodedSeq::from_raw(
        &RawSeq {
            id: "orf".to_string(),
            raw_bytes: orf.to_vec(),
        },
        align_mode,
        gc,
    );
    let px = PreparedSeq::new(enc_orig, gc);
    let py = PreparedSeq::new(enc_orf, gc);
    let res = align_pair_for_posteriors(&px, &py, gc, align_mode);

    let step = if use_codon { 3 } else { 1 };
    let mut best_for_x: Vec<Option<(usize, f64)>> = vec![None; px.seq.len()];
    for e in &res.fine_edges {
        if e.posterior >= 0.80 && e.idx_x < px.seq.len() && e.idx_y < py.seq.len() {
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
    anchors_nt
}

fn collect_n_runs(seq: &[u8]) -> Vec<(usize, usize)> {
    let mut n_runs = Vec::new();
    let mut i = 0usize;
    while i < seq.len() {
        if seq[i] == b'N' {
            let s = i;
            while i < seq.len() && seq[i] == b'N' {
                i += 1;
            }
            if i - s >= 9 {
                n_runs.push((s, i));
            }
        } else {
            i += 1;
        }
    }
    n_runs
}

fn select_nrun_anchor_pair(
    ns: usize,
    ne: usize,
    anchors_nt: &[(usize, usize)],
    step: usize,
    right_bound: usize,
) -> (Option<(usize, usize)>, Option<(usize, usize)>) {
    let left_cands: Vec<(usize, usize)> = anchors_nt
        .iter()
        .copied()
        .filter(|&(ax, _)| ax + step <= ns && ns - ax <= 180 && ax <= right_bound)
        .collect();
    let right_cands: Vec<(usize, usize)> = anchors_nt
        .iter()
        .copied()
        .filter(|&(ax, _)| ax >= ne && ax - ne <= 180 && ax <= right_bound)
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

    if let Some((lc, rc)) = exact_pair {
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
    }
}

/// Project immutable native host positions from `native_ref` onto `patched_orf` using strictly
/// colinear, codon-phase-preserving, 1-to-1 atomic blocks (`>= 96%` gapless `{A,C,G,T}` identity).
///
/// - When `restore_bases == true` (`ReplacedFullOrf`), copies verified native host blocks back onto
///   `patched_orf` atomically with internal-stop rollback so host genomic DNA is never overwritten
///   and non-host/gap coordinates stay unlocked.
/// - When `restore_bases == false` (wave-entry mask initialization on a cumulative target), locks
///   only exact-match verified colinear native blocks without mutating `patched_orf`.
fn project_native_mask_to_full_orf(
    native_ref: &[u8],
    patched_orf: &mut [u8],
    anchors_nt: &[(usize, usize)],
    use_codon: bool,
    gc: &GeneticCode,
    orig_stops: usize,
    restore_bases: bool,
) -> Vec<bool> {
    let mut new_native = vec![false; patched_orf.len()];
    if anchors_nt.is_empty() || native_ref.is_empty() || patched_orf.is_empty() {
        return new_native;
    }

    let step = if use_codon { 3 } else { 1 };
    let orf_mod3 = patched_orf.len().is_multiple_of(3);
    let is_acgt = |b: u8| matches!(b, b'A' | b'C' | b'G' | b'T');

    // `(x0, x1, y0, y1, len, matches, abs_d)`
    let mut candidates: Vec<(usize, usize, usize, usize, usize, usize, usize)> = Vec::new();

    let mut x = 0usize;
    while x < native_ref.len() {
        if !is_acgt(native_ref[x]) {
            x += 1;
            continue;
        }
        let seg_s = x;
        while x < native_ref.len() && is_acgt(native_ref[x]) {
            x += 1;
        }
        let seg_e = x;

        let mut seg_anchors: Vec<(usize, usize)> = anchors_nt
            .iter()
            .copied()
            .filter(|&(ax, _)| ax >= seg_s && ax < seg_e)
            .collect();
        if seg_anchors.is_empty() {
            continue;
        }
        seg_anchors.sort_unstable_by_key(|&(ax, ay)| (ax, ay));
        seg_anchors.dedup_by_key(|a| a.0);

        // Partition anchors into maximal contiguous colinear runs (constant `d`, `d % 3 == 0` when
        // `patched_orf` is codon-framed, consecutive gap `<= 45 nt`). Never extrapolate outside `[x0..x1)`
        // and never split across `!diag_ok` transitions.
        let mut run_start = 0usize;
        while run_start < seg_anchors.len() {
            let (ax0, ay0) = seg_anchors[run_start];
            let d = ay0 as isize - ax0 as isize;
            let mut run_end = run_start + 1;
            while run_end < seg_anchors.len() {
                let (ax_prev, _) = seg_anchors[run_end - 1];
                let (ax_cur, ay_cur) = seg_anchors[run_end];
                let d_cur = ay_cur as isize - ax_cur as isize;
                if d_cur == d && ax_cur.saturating_sub(ax_prev) <= 45 {
                    run_end += 1;
                } else {
                    break;
                }
            }
            let run = &seg_anchors[run_start..run_end];
            run_start = run_end;

            if orf_mod3 && d.rem_euclid(3) != 0 {
                continue;
            }

            let mut x0 = run[0].0;
            let mut x1 = (run.last().unwrap().0 + step).min(seg_e);
            if x1 <= x0 {
                continue;
            }
            // `EncodedSeq::from_raw(..., SeqMode::Codon)` strips matching terminal stop codons prior to
            // Forward-Backward anchoring; include an aligned trailing stop codon on the same diagonal `d`.
            if use_codon && x1 + 3 == seg_e && seg_e == native_ref.len() {
                let y1_raw = x1 as isize + d;
                if y1_raw >= 0 && (y1_raw as usize) + 3 == patched_orf.len() {
                    let yr = y1_raw as usize;
                    if is_unambiguous_stop_triplet_bytes(
                        native_ref[x1],
                        native_ref[x1 + 1],
                        native_ref[x1 + 2],
                        gc,
                    ) && is_unambiguous_stop_triplet_bytes(
                        patched_orf[yr],
                        patched_orf[yr + 1],
                        patched_orf[yr + 2],
                        gc,
                    ) {
                        x1 += 3;
                    }
                }
            }
            let y0_i = x0 as isize + d;
            let y1_i = x1 as isize + d;
            if y0_i < 0 || y1_i < 0 || (y1_i as usize) > patched_orf.len() || y0_i >= y1_i {
                continue;
            }
            let mut y0 = y0_i as usize;
            let mut y1 = y1_i as usize;

            if orf_mod3 {
                let rem0 = y0 % 3;
                if rem0 != 0 {
                    let s = 3 - rem0;
                    x0 += s;
                    y0 += s;
                }
                let rem1 = y1 % 3;
                if rem1 != 0 {
                    x1 = x1.saturating_sub(rem1);
                    y1 = y1.saturating_sub(rem1);
                }
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
            }

            let len = x1 - x0;
            if len < 6 {
                continue;
            }
            if !native_ref[x0..x1].iter().all(|&b| is_acgt(b))
                || !patched_orf[y0..y1].iter().all(|&b| is_acgt(b))
            {
                continue;
            }

            let mismatches = native_ref[x0..x1]
                .iter()
                .zip(&patched_orf[y0..y1])
                .filter(|(a, b)| a != b)
                .count();
            let is_terminal_exact = d == 0
                && mismatches == 0
                && ((x0 == 0 && y0 == 0) || (x1 == native_ref.len() && y1 == patched_orf.len()));
            if len < 18 && !is_terminal_exact {
                continue;
            }
            let max_mm = if len < 18 { 0 } else { (len * 4 + 80) / 100 };
            if mismatches > max_mm {
                continue;
            }

            candidates.push((x0, x1, y0, y1, len, len - mismatches, d.unsigned_abs()));
        }
    }

    candidates.sort_by(|a, b| {
        b.4.cmp(&a.4)
            .then_with(|| b.5.cmp(&a.5))
            .then_with(|| a.6.cmp(&b.6))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut orig_used = vec![false; native_ref.len()];
    for (x0, x1, y0, y1, _, _, _) in candidates {
        if new_native[y0..y1].iter().any(|&u| u) || orig_used[x0..x1].iter().any(|&u| u) {
            continue;
        }
        if patched_orf[y0..y1] == native_ref[x0..x1] {
            new_native[y0..y1].fill(true);
            orig_used[x0..x1].fill(true);
        } else if restore_bases {
            let prev_block = patched_orf[y0..y1].to_vec();
            patched_orf[y0..y1].copy_from_slice(&native_ref[x0..x1]);
            if orf_mod3 && count_internal_stops_nt(patched_orf, gc, true).0 > orig_stops {
                patched_orf[y0..y1].copy_from_slice(&prev_block);
            } else {
                new_native[y0..y1].fill(true);
                orig_used[x0..x1].fill(true);
            }
        }
    }

    new_native
}

fn splice_orf_into_defective_cds_opts(
    target_id: &str,
    orig_raw: &[u8],
    orf_raw: &[u8],
    source_query_id: Option<&str>,
    gc: &GeneticCode,
    allow_one_sided_internal: bool,
) -> PatchedSequenceResult {
    splice_orf_into_defective_cds_internal(
        target_id,
        orig_raw,
        orf_raw,
        source_query_id,
        gc,
        allow_one_sided_internal,
        None,
        None,
        None,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn splice_orf_into_defective_cds_internal(
    target_id: &str,
    orig_raw: &[u8],
    orf_raw: &[u8],
    source_query_id: Option<&str>,
    gc: &GeneticCode,
    allow_one_sided_internal: bool,
    winning_delta_by_nrun: Option<&HashMap<(usize, usize), isize>>,
    orig_is_native_in: Option<&[bool]>,
    native_ref_opt: Option<&[u8]>,
) -> (PatchedSequenceResult, Vec<bool>) {
    let orig = sanitize_target_bytes(orig_raw, false);
    let orf = sanitize_target_bytes(orf_raw, false);
    let count_non_n = |s: &[u8]| s.iter().filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T')).count();

    let default_native = |seq: &[u8]| -> Vec<bool> {
        seq.iter()
            .map(|&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
            .collect()
    };
    let cur_native_init: Vec<bool> = match orig_is_native_in {
        Some(m) if m.len() == orig.len() => m.to_vec(),
        _ => default_native(&orig),
    };

    let orig_non_n = count_non_n(&orig);
    let orf_non_n = count_non_n(&orf);
    let (orig_stops, _) = count_internal_stops_nt(&orig, gc, true);
    let (orf_stops, _) = count_internal_stops_nt(&orf, gc, true);

    if orf.is_empty() || !orf.len().is_multiple_of(3) || orf_stops > 0 || orf.contains(&b'N') {
        return (
            PatchedSequenceResult {
                target_id: target_id.to_string(),
                action: PatchAction::SkippedRejected,
                orig_len_nt: orig.len(),
                patched_len_nt: orig.len(),
                orig_non_n,
                patched_non_n: orig_non_n,
                internal_stops: orig_stops,
                patched_seq: String::from_utf8_lossy(&orig).into_owned(),
                source_query_id: source_query_id.map(str::to_string),
            },
            cur_native_init,
        );
    }

    if orig_non_n == 0 {
        let added_native = vec![false; orf.len()];
        return (
            PatchedSequenceResult {
                target_id: target_id.to_string(),
                action: PatchAction::AddedAbsentCds,
                orig_len_nt: orig.len(),
                patched_len_nt: orf.len(),
                orig_non_n: 0,
                patched_non_n: orf_non_n,
                internal_stops: 0,
                patched_seq: String::from_utf8_lossy(&orf).into_owned(),
                source_query_id: source_query_id.map(str::to_string),
            },
            added_native,
        );
    }

    if orf_non_n <= orig_non_n && !orig.contains(&b'N') {
        return (
            PatchedSequenceResult {
                target_id: target_id.to_string(),
                action: PatchAction::SkippedNoGain,
                orig_len_nt: orig.len(),
                patched_len_nt: orig.len(),
                orig_non_n,
                patched_non_n: orig_non_n,
                internal_stops: orig_stops,
                patched_seq: String::from_utf8_lossy(&orig).into_owned(),
                source_query_id: source_query_id.map(str::to_string),
            },
            cur_native_init,
        );
    }

    // Align `orig` (x) vs `orf` (y) using `build_ngap_aware_corridor`.
    // Prefer `SeqMode::Codon` when `orig.len() % 3 == 0` so every anchor edge is exact codon-phase!
    let use_codon = orig.len().is_multiple_of(3);
    let step = if use_codon { 3 } else { 1 };
    let anchors_nt = extract_orig_orf_anchors(&orig, &orf, gc, use_codon);
    let n_runs = collect_n_runs(&orig);

    let first_non_n = orig.iter().position(|&b| b != b'N').unwrap_or(0);
    let last_non_n = orig
        .iter()
        .rposition(|&b| b != b'N')
        .map(|p| p + 1)
        .unwrap_or(orig.len());

    let replace_respects_votes = match winning_delta_by_nrun {
        None => true,
        Some(wd_map) if wd_map.is_empty() => true,
        Some(wd_map) => n_runs.iter().all(|&(ns, ne)| {
            let Some(&want_delta) = wd_map.get(&(ns, ne)) else {
                return true;
            };
            let (l_opt, r_opt) =
                select_nrun_anchor_pair(ns, ne, &anchors_nt, step, orig.len());
            match (l_opt, r_opt) {
                (Some((ax_l, ay_l)), Some((ax_r, ay_r))) if ay_r > ay_l && ax_r > ax_l => {
                    let delta = (ay_r - ay_l) as isize - (ax_r - ax_l) as isize;
                    delta == want_delta
                }
                _ => false,
            }
        }),
    };

    // Strict full-ORF replacement check (Guardrail #6): never truncate terminal non-N genomic exons,
    // and when replacing a <50%-complete defective CDS with a shorter ORF, require a full CDS (ATG..STOP).
    let orf_is_complete_cds = orf.len() >= 6
        && orf.starts_with(b"ATG")
        && is_unambiguous_stop_triplet_bytes(
            orf[orf.len() - 3],
            orf[orf.len() - 2],
            orf[orf.len() - 1],
            gc,
        );
    if replace_respects_votes
        && orf_non_n > orig_non_n
        && (orf.len() >= orig.len()
            || (orig_non_n.saturating_mul(2) < orig.len() && orf_is_complete_cds))
        && !anchors_nt.is_empty()
    {
        let first_anchored_x = anchors_nt.first().unwrap().0;
        let last_anchored_x = anchors_nt.last().unwrap().0 + step;
        let covers_5p = first_anchored_x <= first_non_n + 6;
        let covers_3p = last_anchored_x + 6 >= last_non_n
            || (use_codon && last_anchored_x + 9 >= last_non_n);
        if covers_5p && covers_3p {
            let mut final_orf = orf.clone();
            let final_native = if orig_is_native_in.is_some() {
                let nat_seq: &[u8] = native_ref_opt.unwrap_or(&orig);
                if !nat_seq.iter().any(|&b| matches!(b, b'A' | b'C' | b'G' | b'T')) {
                    vec![false; final_orf.len()]
                } else if nat_seq == orig.as_slice() {
                    project_native_mask_to_full_orf(
                        nat_seq,
                        &mut final_orf,
                        &anchors_nt,
                        use_codon,
                        gc,
                        orig_stops,
                        true,
                    )
                } else {
                    let nat_use_codon = nat_seq.len().is_multiple_of(3);
                    let nat_anchors =
                        extract_orig_orf_anchors(nat_seq, &orf, gc, nat_use_codon);
                    let (nat_stops, _) = count_internal_stops_nt(nat_seq, gc, true);
                    project_native_mask_to_full_orf(
                        nat_seq,
                        &mut final_orf,
                        &nat_anchors,
                        nat_use_codon,
                        gc,
                        nat_stops,
                        true,
                    )
                }
            } else {
                vec![false; final_orf.len()]
            };
            let final_non_n = count_non_n(&final_orf);
            let (final_stops, _) = count_internal_stops_nt(&final_orf, gc, true);
            if final_non_n > orig_non_n && final_stops <= orig_stops {
                return (
                    PatchedSequenceResult {
                        target_id: target_id.to_string(),
                        action: PatchAction::ReplacedFullOrf,
                        orig_len_nt: orig.len(),
                        patched_len_nt: final_orf.len(),
                        orig_non_n,
                        patched_non_n: final_non_n,
                        internal_stops: final_stops,
                        patched_seq: String::from_utf8_lossy(&final_orf).into_owned(),
                        source_query_id: source_query_id.map(str::to_string),
                    },
                    final_native,
                );
            }
        }
    }

    if n_runs.is_empty() || anchors_nt.is_empty() {
        return (
            PatchedSequenceResult {
                target_id: target_id.to_string(),
                action: PatchAction::SkippedNoGain,
                orig_len_nt: orig.len(),
                patched_len_nt: orig.len(),
                orig_non_n,
                patched_non_n: orig_non_n,
                internal_stops: orig_stops,
                patched_seq: String::from_utf8_lossy(&orig).into_owned(),
                source_query_id: source_query_id.map(str::to_string),
            },
            cur_native_init,
        );
    }

    // Splice N-runs in-place from right to left so earlier coordinates remain valid
    let mut patched = orig.clone();
    let mut patched_native = cur_native_init.clone();
    let mut right_bound = orig.len();
    let mut any_spliced = false;
    for &(ns, ne) in n_runs.iter().rev() {
        if ne > right_bound || ne > patched.len() {
            continue;
        }
        let (left_opt, right_opt) =
            select_nrun_anchor_pair(ns, ne, &anchors_nt, step, right_bound);
        let want_delta_opt = winning_delta_by_nrun.and_then(|m| m.get(&(ns, ne)).copied());

        match (left_opt, right_opt) {
            (Some((ax_l, ay_l)), Some((ax_r, ay_r))) if ay_r > ay_l && ax_r > ax_l => {
                let self_span = ax_r - ax_l;
                let orf_span = ay_r - ay_l;
                if !orf_span.abs_diff(self_span).is_multiple_of(3) {
                    continue;
                }
                let delta_len = orf_span as isize - self_span as isize;
                if want_delta_opt.is_some_and(|want| want != delta_len) {
                    continue;
                }
                let rep = &orf[ay_l..ay_r];
                if rep.contains(&b'N') {
                    continue;
                }
                if ax_r > right_bound || ax_r > patched.len() || ax_l > ax_r {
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
                        right_bound = right_bound.min(ax_l);
                    }
                } else {
                    // Variable-length exon across a placeholder N-run: splice codon-aligned `[ax_l..ax_r)`
                    // while keeping flanking native host bases immutable.
                    let left_flank_n = ns.saturating_sub(ax_l);
                    let right_flank_n = ax_r.saturating_sub(ne);
                    let mut cand =
                        Vec::with_capacity(patched.len().saturating_sub(self_span) + orf_span);
                    cand.extend_from_slice(&patched[..ax_l]);
                    cand.extend_from_slice(rep);
                    cand.extend_from_slice(&patched[ax_r..]);

                    let mut cand_native = Vec::with_capacity(cand.len());
                    cand_native.extend_from_slice(&patched_native[..ax_l]);
                    cand_native.resize(cand_native.len() + rep.len(), false);
                    cand_native.extend_from_slice(&patched_native[ax_r..]);

                    if orig_is_native_in.is_some()
                        && left_flank_n + right_flank_n <= rep.len()
                    {
                        for off in 0..left_flank_n {
                            if patched_native[ax_l + off] {
                                cand[ax_l + off] = patched[ax_l + off];
                                cand_native[ax_l + off] = true;
                            }
                        }
                        for off in 0..right_flank_n {
                            if patched_native[ne + off] {
                                let dst = ax_l + rep.len() - right_flank_n + off;
                                cand[dst] = patched[ne + off];
                                cand_native[dst] = true;
                            }
                        }
                    }

                    if cand.len().is_multiple_of(3) {
                        let (st, _) = count_internal_stops_nt(&cand, gc, true);
                        if st <= orig_stops {
                            patched = cand;
                            patched_native = cand_native;
                            any_spliced = true;
                            right_bound = right_bound.min(ax_l);
                        }
                    }
                }
            }
            // Terminal 5' N-run `[0..ne)` with right anchor `(ax_r, ay_r)` — coordinate- & length-preserving!
            (None, Some((ax_r, ay_r))) if ns == 0 && ay_r >= 9 => {
                if ax_r > right_bound || ax_r > patched.len() {
                    continue;
                }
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
                    let avail_raw = (orf_ne / 3) * 3;
                    if flank_ok && avail_raw >= 9 {
                        if avail_raw <= ne {
                            // Case A: partial 5' fill — preserve remaining leading Ns in `[0..ne - avail_raw)`
                            let rep = &orf[orf_ne - avail_raw..orf_ne];
                            if !rep.contains(&b'N') {
                                let mut cand = patched.clone();
                                let dst_start = ne - avail_raw;
                                let mut filled = 0usize;
                                for off in 0..avail_raw {
                                    if cand[dst_start + off] == b'N' {
                                        cand[dst_start + off] = rep[off];
                                        filled += 1;
                                    }
                                }
                                if filled >= 9
                                    && cand.len().is_multiple_of(3)
                                    && count_internal_stops_nt(&cand, gc, true).0 <= orig_stops
                                    && count_non_n(&cand) > count_non_n(&patched)
                                {
                                    patched = cand;
                                    any_spliced = true;
                                    right_bound = 0;
                                }
                            }
                        } else {
                            // Case B: authentic 5' extension beyond TOGA boundary preserving mod-3 frame
                            let extra = ((avail_raw - ne) / 3) * 3;
                            let eff_avail = ne + extra;
                            if !orf[orf_ne - eff_avail..orf_ne].contains(&b'N') {
                                let mut cand = Vec::with_capacity(extra + patched.len());
                                if extra > 0 {
                                    cand.extend_from_slice(&orf[orf_ne - eff_avail..orf_ne - ne]);
                                }
                                cand.extend_from_slice(&patched);
                                let src_fill = &orf[orf_ne - ne..orf_ne];
                                let mut filled = 0usize;
                                for off in 0..ne {
                                    if cand[extra + off] == b'N' {
                                        cand[extra + off] = src_fill[off];
                                        filled += 1;
                                    }
                                }
                                if (extra > 0 || filled >= 9)
                                    && cand.len() >= patched.len()
                                    && cand.len().is_multiple_of(3)
                                    && count_internal_stops_nt(&cand, gc, true).0 <= orig_stops
                                    && count_non_n(&cand) > count_non_n(&patched)
                                {
                                    let mut cand_native = Vec::with_capacity(cand.len());
                                    cand_native.resize(extra, false);
                                    cand_native.extend_from_slice(&patched_native);
                                    patched = cand;
                                    patched_native = cand_native;
                                    any_spliced = true;
                                    right_bound = 0;
                                }
                            }
                        }
                    }
                }
            }
            // Internal N-run `[ns..ne)` with right anchor only: hardened coordinate- & repeat-guarded partial fill
            (None, Some((ax_r, ay_r))) if allow_one_sided_internal && ns > 0 => {
                if ax_r > right_bound || ax_r > patched.len() {
                    continue;
                }
                let diag = ay_r as isize - ax_r as isize;
                let has_competing_diag = anchors_nt.iter().any(|&(ox, oy)| {
                    ox <= right_bound
                        && ox.abs_diff(ax_r) <= 300
                        && (oy as isize - ox as isize) != diag
                });
                let flank_r = ax_r - ne;
                if !has_competing_diag && ay_r > flank_r {
                    let orf_ne = ay_r - flank_r;
                    let (mut cmp, mut eq) = (0usize, 0usize);
                    let max_flank = (right_bound.min(patched.len()).saturating_sub(ne))
                        .min(orf.len().saturating_sub(orf_ne));
                    let mut flank_end = ne;
                    for off in 0..max_flank {
                        let pb = patched[ne + off];
                        if pb == b'N' {
                            if cmp >= 36 {
                                break;
                            }
                            continue;
                        }
                        cmp += 1;
                        if pb == orf[orf_ne + off] {
                            eq += 1;
                        }
                        flank_end = ne + off + 1;
                        if off + 1 >= (ax_r - ne) && cmp >= 36 {
                            break;
                        }
                    }
                    let flank_ok = cmp >= 36 && eq * 50 >= cmp * 49;
                    let avail = orf_ne.saturating_sub(9).min(ne - ns);
                    let fill = (avail / 3) * 3;
                    if flank_ok && fill >= 9 {
                        let rep = &orf[orf_ne - fill..orf_ne];
                        if !rep.contains(&b'N')
                            && !is_low_complexity_or_tandem_repeat(&patched[ne..flank_end])
                            && !is_low_complexity_or_tandem_repeat(rep)
                        {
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
                                right_bound = right_bound.min(dst_start);
                            }
                        }
                    }
                }
            }
            // Terminal 3' N-run `[ns..orig.len())` with left anchor `(ax_l, ay_l)` — coordinate- & length-preserving!
            (Some((ax_l, ay_l)), None)
                if ne == orig.len()
                    && right_bound == orig.len()
                    && ns <= patched.len()
                    && orf.len() > ay_l + 9 =>
            {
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
                    let tail_n_len = patched.len().saturating_sub(ns);
                    let avail_raw = ((orf.len() - orf_ns) / 3) * 3;
                    if flank_ok && avail_raw >= 9 {
                        if avail_raw <= tail_n_len {
                            // Case A: partial 3' fill — preserve remaining trailing Ns in `[ns + avail_raw..)`
                            let rep = &orf[orf_ns..orf_ns + avail_raw];
                            if !rep.contains(&b'N') {
                                let mut cand = patched.clone();
                                let mut filled = 0usize;
                                for off in 0..avail_raw {
                                    if cand[ns + off] == b'N' {
                                        cand[ns + off] = rep[off];
                                        filled += 1;
                                    }
                                }
                                if filled >= 9
                                    && cand.len().is_multiple_of(3)
                                    && count_internal_stops_nt(&cand, gc, true).0 <= orig_stops
                                    && count_non_n(&cand) > count_non_n(&patched)
                                {
                                    patched = cand;
                                    any_spliced = true;
                                    right_bound = right_bound.min(ns);
                                }
                            }
                        } else {
                            // Case B: authentic 3' extension beyond TOGA boundary preserving mod-3 frame
                            let extra = ((avail_raw - tail_n_len) / 3) * 3;
                            let eff_avail = tail_n_len + extra;
                            if !orf[orf_ns..orf_ns + eff_avail].contains(&b'N') {
                                let mut cand = patched.clone();
                                let src_fill = &orf[orf_ns..orf_ns + tail_n_len];
                                let mut filled = 0usize;
                                for off in 0..tail_n_len {
                                    if cand[ns + off] == b'N' {
                                        cand[ns + off] = src_fill[off];
                                        filled += 1;
                                    }
                                }
                                if extra > 0 {
                                    cand.extend_from_slice(
                                        &orf[orf_ns + tail_n_len..orf_ns + eff_avail],
                                    );
                                }
                                if (extra > 0 || filled >= 9)
                                    && cand.len() >= patched.len()
                                    && cand.len().is_multiple_of(3)
                                    && count_internal_stops_nt(&cand, gc, true).0 <= orig_stops
                                    && count_non_n(&cand) > count_non_n(&patched)
                                {
                                    if extra > 0 {
                                        patched_native.resize(cand.len(), false);
                                    }
                                    patched = cand;
                                    any_spliced = true;
                                    right_bound = right_bound.min(ns);
                                }
                            }
                        }
                    }
                }
            }
            // Internal N-run `[ns..ne)` with left anchor only: hardened coordinate- & repeat-guarded partial fill
            (Some((ax_l, ay_l)), None) if allow_one_sided_internal && ne < orig.len() => {
                if ne > right_bound || ne > patched.len() {
                    continue;
                }
                let diag = ay_l as isize - ax_l as isize;
                let has_competing_diag = anchors_nt.iter().any(|&(ox, oy)| {
                    ox <= right_bound
                        && ox.abs_diff(ax_l) <= 300
                        && (oy as isize - ox as isize) != diag
                });
                let flank_l = ns - ax_l;
                if !has_competing_diag && orf.len() > ay_l + flank_l {
                    let orf_ns = ay_l + flank_l;
                    let (mut cmp, mut eq) = (0usize, 0usize);
                    let max_back = ns.min(orf_ns);
                    let mut flank_start = ns;
                    for back in 1..=max_back {
                        let pb = patched[ns - back];
                        if pb == b'N' {
                            if cmp >= 36 {
                                break;
                            }
                            continue;
                        }
                        cmp += 1;
                        if pb == orf[orf_ns - back] {
                            eq += 1;
                        }
                        flank_start = ns - back;
                        if back >= (ns - ax_l) && cmp >= 36 {
                            break;
                        }
                    }
                    let flank_ok = cmp >= 36 && eq * 50 >= cmp * 49;
                    let avail = orf.len().saturating_sub(orf_ns + 9).min(ne - ns);
                    let fill = (avail / 3) * 3;
                    if flank_ok && fill >= 9 {
                        let rep = &orf[orf_ns..orf_ns + fill];
                        if !rep.contains(&b'N')
                            && !is_low_complexity_or_tandem_repeat(&patched[flank_start..ns])
                            && !is_low_complexity_or_tandem_repeat(rep)
                        {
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
                                right_bound = right_bound.min(ns);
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
        return (
            PatchedSequenceResult {
                target_id: target_id.to_string(),
                action: PatchAction::SkippedNoGain,
                orig_len_nt: orig.len(),
                patched_len_nt: orig.len(),
                orig_non_n,
                patched_non_n: orig_non_n,
                internal_stops: orig_stops,
                patched_seq: String::from_utf8_lossy(&orig).into_owned(),
                source_query_id: source_query_id.map(str::to_string),
            },
            cur_native_init,
        );
    }

    (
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
        },
        patched_native,
    )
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
    /// `logical_gene_id -> (intact_in_order, intact_in_clade)`
    pub clade_presence: HashMap<String, (usize, usize)>,
    /// Contaminant species/labels explicitly permitted as in-clade (e.g. `hg38` for hominids)
    pub allow_contam_species: HashSet<String>,
}

impl SearchAuxDbs {
    pub fn empty() -> Self {
        Self {
            self_anchors: HashMap::new(),
            contam_db: HashMap::new(),
            clade_presence: HashMap::new(),
            allow_contam_species: HashSet::new(),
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
            clade_presence: HashMap::new(),
            allow_contam_species: HashSet::new(),
        }
    }
}

pub fn parse_clade_presence_tsv_str(tsv: &str) -> Result<HashMap<String, (usize, usize)>, String> {
    let mut map = HashMap::new();
    for (ln_no, raw_ln) in tsv.lines().enumerate() {
        let ln = raw_ln.trim();
        if ln.is_empty() || ln.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = ln.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        if ln_no == 0
            && (cols[0].eq_ignore_ascii_case("logical_gene_id")
                || cols[0].eq_ignore_ascii_case("gene_id"))
        {
            continue;
        }
        let in_ord = cols[1].trim().parse::<usize>().map_err(|e| {
            format!(
                "Invalid intact_in_order at clade-presence line {}: {e}",
                ln_no + 1
            )
        })?;
        let in_clade = cols
            .get(2)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(in_ord);
        map.insert(split_logical_gene_id(cols[0].trim()), (in_ord, in_clade));
    }
    Ok(map)
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct SearchPerfStats {
    enabled: bool,
    stage1_us: std::sync::atomic::AtomicU64,
    phase_a_us: std::sync::atomic::AtomicU64,
    phase_b_us: std::sync::atomic::AtomicU64,
    orf_us: std::sync::atomic::AtomicU64,
    self_anchor_us: std::sync::atomic::AtomicU64,
    self_anchor_fast: std::sync::atomic::AtomicU64,
    self_anchor_dp: std::sync::atomic::AtomicU64,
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
        let eff_mode = if index.opts.mode == SeqMode::Protein {
            SeqMode::Protein
        } else {
            opts.mode.unwrap_or(index.opts.mode)
        };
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
        if self.opts.min_ka > 0.0 {
            let ka_ok = match q.ka {
                Some(v) => v >= self.opts.min_ka,
                None => self.opts.allow_missing_ka,
            };
            if !ka_ok {
                return Vec::new();
            }
        }
        if self.index.opts.mode != SeqMode::Protein && is_protein_query_bytes(&q.raw_bytes) {
            eprintln!(
                "[squint search warning] Query '{}' appears to be amino-acid (>15% E/F/I/L/P/Q) while targets are nucleotide ({:?}); skipping.",
                q.id, self.index.opts.mode
            );
            return Vec::new();
        }

        let query_is_nt_on_prot = self.index.opts.mode == SeqMode::Protein
            && matches!(
                self.opts.mode,
                None | Some(SeqMode::Protein) | Some(SeqMode::Hybrid)
            )
            && is_nucleotide_query_bytes(&q.raw_bytes);

        let mut rc_opt: Option<Vec<u8>> = None;
        #[cfg(not(target_arch = "wasm32"))]
        let ts1 = self.perf.enabled.then(std::time::Instant::now);
        let mut chains = find_stage1_candidates(
            self.index,
            &q.raw_bytes,
            &mut rc_opt,
            self.eff_mode,
            query_is_nt_on_prot,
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
        let q_is_clean_sense_cds = self.index.opts.mode != SeqMode::Protein
            && q_len >= 45
            && q_len.is_multiple_of(3)
            && count_internal_stops_nt(&q.raw_bytes, &self.gc, true).0 == 0;
        let top_target = &self.index.targets[chains[0].target_idx as usize];
        let top_target_is_genomic = self.index.opts.mode != SeqMode::Protein
            && (!top_target.seq_bytes.len().is_multiple_of(3)
                || count_internal_stops_nt(&top_target.seq_bytes, &self.gc, true).0 > 0);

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
            && !(q_is_clean_sense_cds && top_target_is_genomic)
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

            let target_is_genomic = self.index.opts.mode != SeqMode::Protein
                && (!target.seq_bytes.len().is_multiple_of(3)
                    || count_internal_stops_nt(&target.seq_bytes, &self.gc, true).0 > 0);
            let genomic_target_vs_sense_cds = matches!(
                query_eval_mode,
                SeqMode::Codon | SeqMode::Hybrid
            ) && target_is_genomic
                && q_is_clean_sense_cds;

            if genomic_target_vs_sense_cds {
                // Keep `query` in 5'->3' sense (`+`) and orient `t_slice` into 5'->3' coding sense!
                let (q_fwd_s, q_fwd_e) = if ch.strand == '+' {
                    (ch.q_start, ch.q_end)
                } else {
                    (
                        q_len.saturating_sub(ch.q_end),
                        q_len.saturating_sub(ch.q_start),
                    )
                };
                let t_len = target.seq_bytes.len();
                let max_unseeded = if ch.used_aa6 {
                    self.opts.flank_bp + 240
                } else {
                    self.opts.flank_bp + 60
                };
                let ext_5p = q_fwd_s.min(max_unseeded) + 45;
                let ext_3p = q_len.saturating_sub(q_fwd_e).min(max_unseeded) + 45;
                let mut win_start = 3 * (q_fwd_s.saturating_sub(ext_5p) / 3);
                let mut win_end = (3 * (((q_fwd_e + ext_3p).min(q_len) + 2) / 3)).min(q_len);
                if win_end < win_start + 9 {
                    win_start = 0;
                    win_end = q_len;
                }
                let win_slice_q = &q.raw_bytes[win_start..win_end];

                let q_left_span = q_fwd_s.saturating_sub(win_start) + 60;
                let q_right_span = win_end.saturating_sub(q_fwd_e) + 60;
                let raw_ts = ch.t_start.saturating_sub(q_left_span);
                let raw_te = (ch.t_end + q_right_span).min(t_len);
                let (t_win_start, t_win_end) = if t_len > (raw_te - raw_ts) + 180 {
                    (raw_ts, raw_te.max((raw_ts + 3).min(t_len)))
                } else {
                    (0, t_len)
                };
                let t_slice = &target.seq_bytes[t_win_start..t_win_end];
                let oriented_t: Vec<u8> = if ch.strand == '-' {
                    reverse_complement_nt(t_slice)
                } else {
                    t_slice.to_vec()
                };
                let span_nt = if ch.used_aa6 {
                    3 * self.index.opts.aa_k
                } else {
                    self.index.opts.k
                };
                let mut oriented_anchors: Vec<(usize, usize)> = if ch.strand == '+' {
                    ch.anchors
                        .iter()
                        .filter_map(|&(tp, qp)| {
                            (tp >= t_win_start
                                && tp < t_win_end
                                && qp >= win_start
                                && qp < win_end)
                                .then_some((qp - win_start, tp - t_win_start))
                        })
                        .collect()
                } else {
                    let mut v: Vec<(usize, usize)> = ch
                        .anchors
                        .iter()
                        .filter_map(|&(tp, qp)| {
                            if tp >= t_win_start
                                && tp + span_nt <= t_win_end
                                && qp + span_nt <= q_len
                            {
                                let ot = t_win_end - (tp + span_nt);
                                let fq = q_len - (qp + span_nt);
                                (fq >= win_start && fq < win_end)
                                    .then_some((fq - win_start, ot))
                            } else {
                                None
                            }
                        })
                        .collect();
                    v.reverse();
                    v
                };
                oriented_anchors.dedup_by(|a, b| a.0 == b.0 || a.1 == b.1);

                match query_eval_mode {
                    SeqMode::Hybrid => {
                        let has_hint = !oriented_anchors.is_empty();
                        let q_raw = RawSeq {
                            id: q.id.clone(),
                            raw_bytes: win_slice_q.to_vec(),
                        };
                        let enc_q = EncodedSeq::from_raw(&q_raw, SeqMode::Hybrid, &self.gc);
                        let px_arc = Arc::new(if has_hint {
                            PreparedSeq::new_without_seeds(enc_q, &self.gc)
                        } else {
                            PreparedSeq::new(enc_q, &self.gc)
                        });
                        let t_raw = RawSeq {
                            id: target.target_id.clone(),
                            raw_bytes: oriented_t.clone(),
                        };
                        let enc_t = EncodedSeq::from_raw(&t_raw, SeqMode::Hybrid, &self.gc);
                        let py = if has_hint {
                            PreparedSeq::new_without_seeds(enc_t, &self.gc)
                        } else {
                            PreparedSeq::new(enc_t, &self.gc)
                        };

                        if self.opts.top_k == 1
                            && second_gene_dl2 > 0.0
                            && cand_gid != best_gene_id
                        {
                            let kraft_max_dl = 0.5 * (px_arc.l0_nats + py.l0_nats);
                            if kraft_max_dl <= second_gene_dl2 {
                                continue;
                            }
                        }

                        let corridor = if has_hint {
                            build_corridor_from_seed_hints_prepared(
                                &px_arc,
                                &py,
                                &oriented_anchors,
                            )
                        } else {
                            build_anchor_corridor(&px_arc, &py, &self.gc)
                        };
                        let fuse_sole_hybrid = has_hint && chains.len() == 1;
                        let (res, fwd_state) = evaluate_hybrid_pair_homology_for_search(
                            &px_arc,
                            None,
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
                            t_frame_off: 0,
                            genomic_target_vs_sense_cds: true,
                            query_is_nt_on_prot: false,
                            oriented_t_slice: Some(oriented_t),
                            px: px_arc,
                            hybrid_cache: None,
                            py,
                            res,
                            fwd_state,
                        });
                    }
                    SeqMode::Codon => {
                        let mut votes = [0usize; 3];
                        for &(fq_l, ot_l) in &oriented_anchors {
                            let f = (ot_l + 3 - (fq_l % 3)) % 3;
                            votes[f] += 1;
                        }
                        let t_frame = (0..3).max_by_key(|&f| votes[f]).unwrap_or(0);
                        if oriented_t.len() < t_frame + 9 || win_slice_q.len() < 9 {
                            continue;
                        }
                        let ot_cod_len = 3 * ((oriented_t.len() - t_frame) / 3);
                        let ot_cod_slice = &oriented_t[t_frame..t_frame + ot_cod_len];
                        let local_hints: Vec<(usize, usize)> = oriented_anchors
                            .iter()
                            .filter_map(|&(fq_l, ot_l)| {
                                let lo_ot = ot_l.checked_sub(t_frame)?;
                                ((ot_l + 3 - (fq_l % 3)) % 3 == t_frame)
                                    .then_some((fq_l / 3, lo_ot / 3))
                            })
                            .collect();
                        let has_hint = !local_hints.is_empty();
                        let q_raw = RawSeq {
                            id: q.id.clone(),
                            raw_bytes: win_slice_q.to_vec(),
                        };
                        let enc_q = EncodedSeq::from_raw(&q_raw, SeqMode::Codon, &self.gc);
                        let px_arc = Arc::new(if has_hint {
                            PreparedSeq::new_without_seeds(enc_q, &self.gc)
                        } else {
                            PreparedSeq::new(enc_q, &self.gc)
                        });
                        let t_raw = RawSeq {
                            id: target.target_id.clone(),
                            raw_bytes: ot_cod_slice.to_vec(),
                        };
                        let mut enc_t = EncodedSeq::from_raw(&t_raw, SeqMode::Codon, &self.gc);
                        let mut fs_events = Vec::new();
                        let mut fs_pen = 0.0;
                        if enc_t.has_unambiguous_internal_stop || ch.used_aa6 {
                            if let Some((rep_t, evs, pen)) =
                                attempt_frameshift_repair(&px_arc.seq, &enc_t, &self.gc)
                            {
                                enc_t = rep_t;
                                fs_events = evs;
                                fs_pen = pen;
                            }
                        }
                        let py = if has_hint {
                            PreparedSeq::new_without_seeds(enc_t, &self.gc)
                        } else {
                            PreparedSeq::new(enc_t, &self.gc)
                        };

                        if self.opts.top_k == 1
                            && second_gene_dl2 > 0.0
                            && cand_gid != best_gene_id
                        {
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
                        let (res, fwd_state) = evaluate_pair_homology_for_search(
                            &px_arc,
                            &py,
                            &self.gc,
                            tables_opt.as_ref().unwrap(),
                            Some(corridor),
                            has_hint,
                            false,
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
                            frame_in_win: 0,
                            t_frame_off: t_frame,
                            genomic_target_vs_sense_cds: true,
                            query_is_nt_on_prot: false,
                            oriented_t_slice: Some(oriented_t),
                            px: px_arc,
                            hybrid_cache: None,
                            py,
                            res,
                            fwd_state,
                        });
                    }
                    SeqMode::Protein | SeqMode::Dna => {}
                }
                continue;
            }

            let oriented_q: &[u8] = if ch.strand == '+' {
                &q.raw_bytes
            } else {
                rc_opt.get_or_insert_with(|| reverse_complement_nt(&q.raw_bytes))
            };
            let t_len = if query_is_nt_on_prot {
                target.seq_bytes.len().saturating_mul(3)
            } else {
                target.seq_bytes.len()
            };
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

            if query_is_nt_on_prot {
                let t_len_aa = target.seq_bytes.len();
                let q_left_span = ch.q_start.saturating_sub(win_start) + 60;
                let q_right_span = win_end.saturating_sub(ch.q_end) + 60;
                let raw_ts = ch.t_start.saturating_sub(q_left_span);
                let raw_te = (ch.t_end + q_right_span).min(t_len);
                let (t_win_start_aa, t_win_end_aa) = if t_len > (raw_te - raw_ts) + 180 {
                    let ts_aa = raw_ts / 3;
                    let te_aa = ((raw_te + 2) / 3).min(t_len_aa);
                    (ts_aa, te_aa.max((ts_aa + 1).min(t_len_aa)))
                } else {
                    (0, t_len_aa)
                };
                let use_full_target = t_win_start_aa == 0 && t_win_end_aa == t_len_aa;
                let frame_in_win = dominant_frame_offset_in_win(&ch.anchors, win_start);
                if win_slice.len() < frame_in_win + 9 {
                    continue;
                }
                let aa_idx = translate_frame_aa(win_slice, frame_in_win, &self.gc);
                if aa_idx.len() < 3 {
                    continue;
                }
                let aa_bytes: Vec<u8> = aa_idx
                    .iter()
                    .map(|&a| {
                        if (a as usize) < 20 {
                            crate::alphabet::AA_CHARS[a as usize]
                        } else {
                            b'X'
                        }
                    })
                    .collect();
                let px_arc: Arc<PreparedSeq> = if use_full_target {
                    Arc::clone(&self.target_cache.get_or_build(target).prep)
                } else {
                    let raw_t = RawSeq {
                        id: target.target_id.clone(),
                        raw_bytes: target.seq_bytes[t_win_start_aa..t_win_end_aa].to_vec(),
                    };
                    Arc::new(PreparedSeq::new(
                        EncodedSeq::from_raw(&raw_t, SeqMode::Protein, &self.gc),
                        &self.gc,
                    ))
                };
                let q_raw = RawSeq {
                    id: q.id.clone(),
                    raw_bytes: aa_bytes,
                };
                let py = PreparedSeq::new(
                    EncodedSeq::from_raw(&q_raw, SeqMode::Protein, &self.gc),
                    &self.gc,
                );
                let t_win_start_nt = 3 * t_win_start_aa;
                let t_win_end_nt = 3 * t_win_end_aa;
                let local_aa_hints: Vec<(usize, usize)> = ch
                    .anchors
                    .iter()
                    .filter_map(|&(tp, qp)| {
                        let local_q = qp.checked_sub(win_start)?;
                        let f = (local_q + 3 - (tp % 3)) % 3;
                        (f == frame_in_win
                            && tp >= t_win_start_nt
                            && tp < t_win_end_nt
                            && qp >= win_start + frame_in_win
                            && qp < win_end)
                            .then_some((
                                (tp - t_win_start_nt) / 3,
                                (qp - win_start - frame_in_win) / 3,
                            ))
                    })
                    .collect();
                let max_drift_aa = local_aa_hints
                    .windows(2)
                    .map(|w| (w[1].0.abs_diff(w[0].0)).abs_diff(w[1].1.abs_diff(w[0].1)))
                    .max()
                    .unwrap_or(0);
                let corridor = if local_aa_hints.len() >= 2 && max_drift_aa <= 64 {
                    Some(build_corridor_from_seed_hints_prepared(
                        &px_arc,
                        &py,
                        &local_aa_hints,
                    ))
                } else {
                    None
                };
                let (res, fwd_state) = evaluate_pair_homology_prepared_with_corridor(
                    &px_arc,
                    &py,
                    &self.gc,
                    tables_opt.as_ref().unwrap(),
                    corridor,
                    false,
                    Vec::new(),
                    0.0,
                );
                evals.push(EvaluatedCandidate {
                    target_idx: ch.target_idx,
                    strand: ch.strand,
                    eval_mode: SeqMode::Protein,
                    win_start,
                    win_end,
                    t_win_start: t_win_start_aa,
                    t_win_end: t_win_end_aa,
                    frame_in_win,
                    t_frame_off: 0,
                    genomic_target_vs_sense_cds: false,
                    query_is_nt_on_prot: true,
                    oriented_t_slice: None,
                    px: px_arc,
                    hybrid_cache: None,
                    py,
                    res,
                    fwd_state,
                });
                continue;
            }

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
                        t_frame_off: 0,
                        genomic_target_vs_sense_cds: false,
                        query_is_nt_on_prot: false,
                        oriented_t_slice: None,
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
                        t_frame_off: 0,
                        genomic_target_vs_sense_cds: false,
                        query_is_nt_on_prot: false,
                        oriented_t_slice: None,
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
                        t_frame_off: 0,
                        genomic_target_vs_sense_cds: false,
                        query_is_nt_on_prot: false,
                        oriented_t_slice: None,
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
            let (orf_info, q_span_fwd, t_span_nt, frameshifts) =
                if ev.genomic_target_vs_sense_cds {
                    let win_slice_q = &q.raw_bytes[ev.win_start..ev.win_end];
                    let oriented_t = ev.oriented_t_slice.as_deref().unwrap();
                    extract_genomic_target_orf_from_winner(
                        win_slice_q,
                        ev.win_start,
                        oriented_t,
                        ev.t_win_start,
                        ev.t_win_end,
                        ev.strand,
                        ev.t_frame_off,
                        ev.eval_mode,
                        &ev.res,
                        &self.gc,
                    )
                } else if ev.query_is_nt_on_prot {
                    let oriented_q: Cow<'_, [u8]> = if ev.strand == '+' {
                        Cow::Borrowed(&q.raw_bytes)
                    } else {
                        Cow::Borrowed(rc_opt.as_deref().unwrap())
                    };
                    let win_bytes = &oriented_q[ev.win_start..ev.win_end];
                    extract_protein_nt_orf_from_winner(
                        win_bytes,
                        ev.win_start,
                        q_len,
                        ev.strand,
                        ev.frame_in_win,
                        ev.t_win_start,
                        &ev.res,
                        &self.gc,
                    )
                } else {
                    let target_view = if ev.t_win_start == 0 && ev.t_win_end == target.seq_bytes.len()
                    {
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
                    let (oi, qf, local_ts, fs) = extract_coding_orf_from_winner(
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
                    (
                        oi,
                        qf,
                        [ev.t_win_start + local_ts[0], ev.t_win_start + local_ts[1]],
                        fs,
                    )
                };
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(t) = torf {
                self.perf.orf_us.fetch_add(
                    t.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }

            // Self-anchor check & contamination screen (skip when higher-precedence tier already rejected!)
            let is_coding_mode = matches!(self.eff_mode, SeqMode::Hybrid | SeqMode::Codon);
            let tier_pre_rejected =
                margin < self.opts.min_margin || (is_coding_mode && orf_info.internal_stops > 0);
            let has_self_db = !self.aux.self_anchors.is_empty();
            let (self_anchor, self_had_60_non_n) = if tier_pre_rejected {
                (
                    SelfAnchorInfo {
                        compared_nt: 0,
                        identity: None,
                        n_bases_filled: 0,
                        est_t_primary: None,
                        frameshift_verdict: None,
                    },
                    false,
                )
            } else if let Some(self_seq) = self.aux.self_anchors.get(&target.logical_gene_id) {
                #[cfg(not(target_arch = "wasm32"))]
                let tsa = self.perf.enabled.then(std::time::Instant::now);
                let (info, had_60, _used_fast) =
                    verify_self_anchor_inner(orf_info.seq_nt.as_bytes(), self_seq, &self.gc);
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(t) = tsa {
                    use std::sync::atomic::Ordering::Relaxed;
                    self.perf
                        .self_anchor_us
                        .fetch_add(t.elapsed().as_micros() as u64, Relaxed);
                    if had_60 {
                        if _used_fast {
                            self.perf.self_anchor_fast.fetch_add(1, Relaxed);
                        } else {
                            self.perf.self_anchor_dp.fetch_add(1, Relaxed);
                        }
                    }
                }
                (info, had_60)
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
            if !tier_pre_rejected && !self_had_60_non_n && !orf_info.seq_nt.is_empty() {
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
                    if self.aux.allow_contam_species.contains(c_label.as_str()) {
                        continue;
                    }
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
                    // 3-clause contamination rejection rule (Section 3.2) PLUS outgroup-guide-equals-contaminant guard:
                    // 1. Classic: \Delta L_contam > \Delta L_guide + 15.0 nats && t_contam < 0.015 && t_guide > 0.025
                    // 2. Outgroup guide: guide itself is near-identical (>=98% nt) to the contaminant AND
                    //    contaminant scores at least as well as guide (`\Delta L_contam + 2.0 >= \Delta L_guide`) with t_contam < 0.015
                    let classic_contam = c_res.mdl_gain_nats > guide_res.mdl_gain_nats + 15.0
                        && c_res.est_t_primary < 0.015
                        && guide_res.est_t_primary > 0.025;
                    let outgroup_guide_contam = c_res.est_t_primary < 0.015
                        && c_res.mdl_gain_nats + 2.0 >= guide_res.mdl_gain_nats
                        && self.eff_mode != SeqMode::Protein
                        && guide_near_identical_to_contam(&target.seq_bytes, c_bytes);
                    if classic_contam || outgroup_guide_contam {
                        is_contam = true;
                    }
                }
                }
            }

            let clade_absent = !tier_pre_rejected
                && !self_had_60_non_n
                && self.opts.clade_presence_min > 0
                && self
                    .aux
                    .clade_presence
                    .get(&target.logical_gene_id)
                    .is_some_and(|&(in_ord, _)| in_ord < self.opts.clade_presence_min);

            // Tier assignment in strict precedence order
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
            } else if clade_absent {
                RescueTier::CladeAbsentRejected
            } else if is_contam {
                RescueTier::ContamRejected
            } else if has_self_db || !self.aux.contam_db.is_empty() || is_coding_mode {
                RescueTier::RescuedGuideOnly
            } else {
                RescueTier::Hit
            };
            let tier = if self.opts.min_ka_unanchored > 0.0
                && tier == RescueTier::RescuedGuideOnly
                && q.ka.unwrap_or(0.0) < self.opts.min_ka_unanchored
            {
                RescueTier::LowExpressionRejected
            } else {
                tier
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
                phylo_check: None,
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
    apply_patches_to_targets_full(defective_targets, hits, min_margin, gc, false, false)
}

pub fn apply_patches_to_targets_opts(
    defective_targets: &[RawSeq],
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
    merge_all_contigs: bool,
) -> Vec<PatchedSequenceResult> {
    apply_patches_to_targets_full(
        defective_targets,
        hits,
        min_margin,
        gc,
        merge_all_contigs,
        false,
    )
}

fn encode_nt15(s: &[u8]) -> Option<u32> {
    if s.len() < 15 {
        return None;
    }
    let mut key = 0u32;
    for &b in &s[..15] {
        let v = match b {
            b'A' | b'a' => 0u32,
            b'C' | b'c' => 1,
            b'G' | b'g' => 2,
            b'T' | b't' | b'U' | b'u' => 3,
            _ => return None,
        };
        key = (key << 2) | v;
    }
    Some(key)
}

fn span_non_n_identity(q_sl: &[u8], t_sl: &[u8]) -> (usize, f64) {
    let mut cmp = 0usize;
    let mut eq = 0usize;
    for (&qb, &tb) in q_sl.iter().zip(t_sl.iter()) {
        if matches!(qb, b'A' | b'C' | b'G' | b'T') && matches!(tb, b'A' | b'C' | b'G' | b'T') {
            cmp += 1;
            if qb == tb {
                eq += 1;
            }
        }
    }
    let id = if cmp > 0 { eq as f64 / cmp as f64 } else { 0.0 };
    (cmp, id)
}

fn vote_internal_nrun_deltas(
    orig: &[u8],
    hits: &[SearchHitRecord],
    h_indices: &[usize],
    gc: &GeneticCode,
    orig_stops: usize,
    consensus_opts: &ConsensusOptions,
) -> HashMap<(usize, usize), isize> {
    let mut out = HashMap::new();
    if !consensus_opts.enabled || h_indices.len() < 2 || orig.len() < 18 {
        return out;
    }
    let internal_nruns: Vec<(usize, usize)> = collect_n_runs(orig)
        .into_iter()
        .filter(|&(ns, ne)| ns > 0 && ne < orig.len())
        .collect();
    if internal_nruns.is_empty() {
        return out;
    }
    let use_codon = orig.len().is_multiple_of(3);
    let step = if use_codon { 3 } else { 1 };

    // Per (ns, ne) -> delta_len -> group_id -> max_ka
    let mut votes: HashMap<(usize, usize), BTreeMap<isize, HashMap<String, f64>>> = HashMap::new();
    for &h_idx in h_indices.iter().take(24) {
        let orf = sanitize_target_bytes(hits[h_idx].orf.seq_nt.as_bytes(), false);
        if orf.len() < 45 || !orf.len().is_multiple_of(3) || orf.contains(&b'N') {
            continue;
        }
        let anchors_nt = extract_orig_orf_anchors(orig, &orf, gc, use_codon);
        if anchors_nt.is_empty() {
            continue;
        }
        let grp = extract_consensus_run_group(&hits[h_idx].query_id, consensus_opts.group_by_run);
        let eff_ka = hits[h_idx].ka.unwrap_or(1.0).max(1.0);
        for &(ns, ne) in &internal_nruns {
            let (l_opt, r_opt) =
                select_nrun_anchor_pair(ns, ne, &anchors_nt, step, orig.len());
            if let (Some((ax_l, ay_l)), Some((ax_r, ay_r))) = (l_opt, r_opt) {
                if ay_r > ay_l && ax_r > ax_l {
                    let self_span = ax_r - ax_l;
                    let orf_span = ay_r - ay_l;
                    let delta = orf_span as isize - self_span as isize;
                    if delta.rem_euclid(3) != 0 || orf[ay_l..ay_r].contains(&b'N') {
                        continue;
                    }
                    let new_len = orig.len().saturating_sub(self_span) + orf_span;
                    if !new_len.is_multiple_of(3) {
                        continue;
                    }
                    let mut cand = Vec::with_capacity(new_len);
                    cand.extend_from_slice(&orig[..ax_l]);
                    cand.extend_from_slice(&orf[ay_l..ay_r]);
                    cand.extend_from_slice(&orig[ax_r..]);
                    if count_internal_stops_nt(&cand, gc, true).0 <= orig_stops {
                        let entry = votes
                            .entry((ns, ne))
                            .or_default()
                            .entry(delta)
                            .or_default()
                            .entry(grp.clone())
                            .or_insert(0.0);
                        if eff_ka > *entry {
                            *entry = eff_ka;
                        }
                    }
                }
            }
        }
    }

    for ((ns, ne), by_delta) in votes {
        if by_delta.len() < 2 {
            continue;
        }
        let mut best: Option<(isize, f64, usize)> = None;
        for (delta, grp_kas) in by_delta {
            let w: f64 = grp_kas.values().map(|&ka| (1.0 + ka).ln()).sum();
            let ng = grp_kas.len();
            let replace = match best {
                None => true,
                Some((bd, bw, bng)) => {
                    if (w - bw).abs() > 1e-9 {
                        w > bw
                    } else if ng != bng {
                        ng > bng
                    } else if delta.unsigned_abs() != bd.unsigned_abs() {
                        delta.unsigned_abs() < bd.unsigned_abs()
                    } else {
                        delta < bd
                    }
                }
            };
            if replace {
                best = Some((delta, w, ng));
            }
        }
        if let Some((best_delta, _, _)) = best {
            out.insert((ns, ne), best_delta);
        }
    }
    out
}

struct MappedPileupHit<'a> {
    hit: &'a SearchHitRecord,
    orf_bytes: Vec<u8>,
    q0: usize,
    t0: usize,
    span_nt: usize,
    group_id: String,
    run_acc: String,
    raw_ka: f64,
    eff_ka: f64,
}

fn push_support_rle(codes: &[char]) -> String {
    let mut rle = String::new();
    let mut idx = 0usize;
    while idx < codes.len() {
        let ch = codes[idx];
        let mut end = idx + 1;
        while end < codes.len() && codes[end] == ch {
            end += 1;
        }
        use std::fmt::Write;
        let _ = write!(&mut rle, "{ch}{}", end - idx);
        idx = end;
    }
    rle
}

fn polish_and_summarize_patched_target(
    target_id: &str,
    cur_bytes: &mut Vec<u8>,
    cur_is_native: &[bool],
    hits: &[SearchHitRecord],
    h_indices: &[usize],
    winning_qid: Option<&str>,
    gc: &GeneticCode,
    consensus_opts: &ConsensusOptions,
) -> ConsensusSupportRecord {
    let pre_polish = cur_bytes.clone();
    let n_codons = cur_bytes.len() / 3;

    // 1. Build codon-strided (`step = 3`) 15-mer index on `cur_bytes`
    let mut kmer_idx: HashMap<u32, Vec<u32>> = HashMap::with_capacity(cur_bytes.len() / 3 + 1);
    for tpos in (0..cur_bytes.len()).step_by(3) {
        if tpos + 15 > cur_bytes.len() {
            break;
        }
        if let Some(key) = encode_nt15(&cur_bytes[tpos..tpos + 15]) {
            let entry = kmer_idx.entry(key).or_default();
            if entry.len() <= 16 {
                entry.push(tpos as u32);
            }
        }
    }

    // 2. Map ALL qualifying hits for `gid` onto `cur_bytes` along exact `d % 3 == 0` diagonals
    let mut mapped_hits: Vec<MappedPileupHit<'_>> = Vec::new();
    for &h_idx in h_indices {
        let h = &hits[h_idx];
        let orf_bytes = sanitize_target_bytes(h.orf.seq_nt.as_bytes(), false);
        if orf_bytes.len() < 45 || !orf_bytes.len().is_multiple_of(3) {
            continue;
        }
        // diag -> (cnt, last_qpos, min_qpos, max_qpos)
        let mut diag_stats: HashMap<isize, (usize, usize, usize, usize)> = HashMap::new();
        for qpos in (0..orf_bytes.len()).step_by(3) {
            if qpos + 15 > orf_bytes.len() {
                break;
            }
            let Some(key) = encode_nt15(&orf_bytes[qpos..qpos + 15]) else {
                continue;
            };
            let Some(t_locs) = kmer_idx.get(&key) else {
                continue;
            };
            if t_locs.len() > 16 {
                continue;
            }
            for &tpos_u32 in t_locs {
                let d = tpos_u32 as isize - qpos as isize;
                if d.rem_euclid(3) != 0 {
                    continue;
                }
                diag_stats
                    .entry(d)
                    .and_modify(|st| {
                        if st.1 != qpos {
                            st.0 += 1;
                            st.1 = qpos;
                            st.3 = st.3.max(qpos);
                        }
                    })
                    .or_insert((1, qpos, qpos, qpos));
            }
        }

        let Some((best_d, (n_hits, _, min_q, max_q))) = diag_stats.into_iter().max_by(|a, b| {
            a.1 .0
                .cmp(&b.1 .0)
                .then_with(|| b.0.unsigned_abs().cmp(&a.0.unsigned_abs()))
                .then_with(|| b.0.cmp(&a.0))
        }) else {
            continue;
        };

        let min_hits = if orf_bytes.len() <= 60 { 2 } else { 3 };
        if n_hits < min_hits {
            continue;
        }
        let min_id = if n_hits == 2 { 0.98 } else { 0.97 };

        let q0_full = (-best_d).max(0) as usize;
        let t0_full = best_d.max(0) as usize;
        let ov_full = ((orf_bytes.len().saturating_sub(q0_full))
            .min(cur_bytes.len().saturating_sub(t0_full))
            / 3)
            * 3;

        let span_opt = if ov_full >= 45 {
            let (cmp, id) = span_non_n_identity(
                &orf_bytes[q0_full..q0_full + ov_full],
                &cur_bytes[t0_full..t0_full + ov_full],
            );
            if cmp >= 45 && id >= min_id {
                Some((q0_full, t0_full, ov_full))
            } else {
                None
            }
        } else {
            None
        }
        .or_else(|| {
            let qs = (min_q / 3) * 3;
            let qe = (max_q + 15).min(orf_bytes.len());
            let ts_i = qs as isize + best_d;
            if ts_i < 0 || qe <= qs {
                return None;
            }
            let ts = ts_i as usize;
            let ov = ((qe - qs).min(cur_bytes.len().saturating_sub(ts)) / 3) * 3;
            if ov < 45 {
                return None;
            }
            let (cmp, id) = span_non_n_identity(&orf_bytes[qs..qs + ov], &cur_bytes[ts..ts + ov]);
            if cmp >= 45 && id >= min_id {
                Some((qs, ts, ov))
            } else {
                None
            }
        });

        if let Some((q0, t0, span_nt)) = span_opt {
            let raw_ka = h.ka.unwrap_or(0.0);
            let eff_ka = h.ka.unwrap_or(1.0).max(1.0);
            mapped_hits.push(MappedPileupHit {
                hit: h,
                orf_bytes,
                q0,
                t0,
                span_nt,
                group_id: extract_consensus_run_group(&h.query_id, consensus_opts.group_by_run),
                run_acc: extract_consensus_run_group(&h.query_id, true),
                raw_ka,
                eff_ka,
            });
        }
    }

    // 3. Complete codon-triplet ln(1 + ka) consensus voting when polishing is enabled
    if consensus_opts.enabled && !mapped_hits.is_empty() {
        for k in 0..n_codons {
            let pos = 3 * k;
            if cur_is_native[pos] && cur_is_native[pos + 1] && cur_is_native[pos + 2] {
                continue;
            }
            let cur_c = [cur_bytes[pos], cur_bytes[pos + 1], cur_bytes[pos + 2]];
            if cur_c.contains(&b'N') {
                continue;
            }

            // group_id -> (raw_ka, same_as_cur, mdl, rev_qid_cmp, eff_ka, cand)
            let mut group_votes: BTreeMap<&str, (f64, bool, f64, &str, f64, [u8; 3])> =
                BTreeMap::new();
            let mut intra_best_raw_ka: BTreeMap<[u8; 3], f64> = BTreeMap::new();

            for mh in &mapped_hits {
                if pos < mh.t0 || pos + 3 > mh.t0 + mh.span_nt {
                    continue;
                }
                let q_pos = mh.q0 + (pos - mh.t0);
                let cand = [
                    mh.orf_bytes[q_pos],
                    mh.orf_bytes[q_pos + 1],
                    mh.orf_bytes[q_pos + 2],
                ];
                if !cand.iter().all(|&b| matches!(b, b'A' | b'C' | b'G' | b'T')) {
                    continue;
                }
                if (0..3).any(|b| cur_is_native[pos + b] && cand[b] != cur_c[b]) {
                    continue;
                }
                if k + 1 < n_codons
                    && is_unambiguous_stop_triplet_bytes(cand[0], cand[1], cand[2], gc)
                {
                    continue;
                }

                intra_best_raw_ka
                    .entry(cand)
                    .and_modify(|v| {
                        if mh.raw_ka > *v {
                            *v = mh.raw_ka;
                        }
                    })
                    .or_insert(mh.raw_ka);

                let cand_same = cand == cur_c;
                let entry_tup = (
                    mh.raw_ka,
                    cand_same,
                    mh.hit.mdl_gain_nats,
                    mh.hit.query_id.as_str(),
                    mh.eff_ka,
                    cand,
                );
                group_votes
                    .entry(mh.group_id.as_str())
                    .and_modify(|cur| {
                        let better = if mh.raw_ka != cur.0 {
                            mh.raw_ka > cur.0
                        } else if cand_same != cur.1 {
                            cand_same
                        } else if mh.hit.mdl_gain_nats != cur.2 {
                            mh.hit.mdl_gain_nats > cur.2
                        } else {
                            mh.hit.query_id.as_str() < cur.3
                        };
                        if better {
                            *cur = entry_tup;
                        }
                    })
                    .or_insert(entry_tup);
            }

            let n_groups = group_votes.len();
            if n_groups >= 2 {
                let mut weights: BTreeMap<[u8; 3], f64> = BTreeMap::new();
                for &(_, _, _, _, eff_ka, cand) in group_votes.values() {
                    *weights.entry(cand).or_insert(0.0) += (1.0 + eff_ka.max(1.0)).ln();
                }
                let w_cur = weights.get(&cur_c).copied().unwrap_or(0.0);
                if let Some((&best_c, &best_w)) = weights
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
                {
                    if best_c != cur_c && best_w > w_cur + 1e-9 {
                        cur_bytes[pos..pos + 3].copy_from_slice(&best_c);
                    }
                }
            } else if n_groups == 1 {
                if let Some(&ka_scaffold) = intra_best_raw_ka.get(&cur_c) {
                    if ka_scaffold < 15.0 {
                        if let Some((&alt_c, &ka_alt)) = intra_best_raw_ka
                            .iter()
                            .filter(|(&c, _)| c != cur_c)
                            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
                        {
                            if ka_alt >= 3.0 * ka_scaffold && ka_alt >= 25.0 {
                                cur_bytes[pos..pos + 3].copy_from_slice(&alt_c);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Compute per-codon `support_rle` & `ConsensusSupportRecord` summary metrics
    let n_polished_nt = cur_bytes
        .iter()
        .zip(pre_polish.iter())
        .filter(|(a, b)| a != b)
        .count();

    let mut codes = Vec::with_capacity(n_codons);
    let mut rescued_nt = 0usize;
    let mut multi_group_covered_nt = 0usize;
    let mut rescued_ka_sum = 0.0f64;
    let mut rescued_codons = 0usize;
    let fallback_win_ka = winning_qid
        .and_then(|qid| {
            h_indices
                .iter()
                .map(|&idx| &hits[idx])
                .find(|h| h.query_id == qid)
                .and_then(|h| h.ka)
        })
        .unwrap_or(0.0);

    for k in 0..n_codons {
        let pos = 3 * k;
        if cur_is_native[pos] && cur_is_native[pos + 1] && cur_is_native[pos + 2] {
            codes.push('N');
            continue;
        }
        let fin_c = [cur_bytes[pos], cur_bytes[pos + 1], cur_bytes[pos + 2]];
        if fin_c.contains(&b'N') {
            codes.push('U');
            continue;
        }
        let non_nat_in_codon = (0..3).filter(|&b| !cur_is_native[pos + b]).count();
        rescued_nt += non_nat_in_codon;

        let mut agreeing_groups: HashSet<&str> = HashSet::new();
        let mut max_ka_agree = 0.0f64;
        for mh in &mapped_hits {
            if pos < mh.t0 || pos + 3 > mh.t0 + mh.span_nt {
                continue;
            }
            let q_pos = mh.q0 + (pos - mh.t0);
            let cand = [
                mh.orf_bytes[q_pos],
                mh.orf_bytes[q_pos + 1],
                mh.orf_bytes[q_pos + 2],
            ];
            if cand == fin_c {
                agreeing_groups.insert(mh.group_id.as_str());
                if mh.raw_ka > max_ka_agree {
                    max_ka_agree = mh.raw_ka;
                }
            }
        }
        let eff_max_ka = if agreeing_groups.is_empty() {
            fallback_win_ka
        } else {
            max_ka_agree
        };
        let code = if agreeing_groups.len() >= 2 {
            multi_group_covered_nt += non_nat_in_codon;
            'M'
        } else if eff_max_ka >= consensus_opts.min_ka_high_tier {
            'S'
        } else {
            'L'
        };
        codes.push(code);
        rescued_ka_sum += eff_max_ka;
        rescued_codons += 1;
    }

    let mut corrob_contigs = 0usize;
    let mut corrob_runs: HashSet<String> = HashSet::new();
    for mh in &mapped_hits {
        let end = (mh.t0 + mh.span_nt).min(cur_is_native.len());
        if mh.t0 < end && cur_is_native[mh.t0..end].iter().any(|&nat| !nat) {
            corrob_contigs += 1;
            corrob_runs.insert(mh.run_acc.clone());
        }
    }
    if corrob_contigs == 0 && rescued_codons > 0 {
        if let Some(qid) = winning_qid {
            corrob_contigs = 1;
            corrob_runs.insert(extract_consensus_run_group(qid, true));
        }
    }

    ConsensusSupportRecord {
        target_id: target_id.to_string(),
        n_corroborating_contigs: corrob_contigs,
        n_corroborating_runs: corrob_runs.len(),
        multi_group_covered_nt,
        multi_run_frac: if rescued_nt > 0 {
            multi_group_covered_nt as f64 / rescued_nt as f64
        } else {
            0.0
        },
        n_polished_nt,
        mean_rescued_ka: if rescued_codons > 0 {
            rescued_ka_sum / rescued_codons as f64
        } else {
            0.0
        },
        support_rle: push_support_rle(&codes),
    }
}

pub fn apply_patches_to_targets_full(
    defective_targets: &[RawSeq],
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
    merge_all_contigs: bool,
    allow_one_sided_internal: bool,
) -> Vec<PatchedSequenceResult> {
    apply_patches_to_targets_driver(
        defective_targets,
        None,
        hits,
        min_margin,
        gc,
        merge_all_contigs,
        allow_one_sided_internal,
        &ConsensusOptions::default(),
        false,
    )
    .0
}

pub fn apply_patches_to_targets_consensus(
    defective_targets: &[RawSeq],
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
    merge_all_contigs: bool,
    allow_one_sided_internal: bool,
    consensus_opts: &ConsensusOptions,
) -> (Vec<PatchedSequenceResult>, Vec<ConsensusSupportRecord>) {
    apply_patches_to_targets_consensus_with_native(
        defective_targets,
        None,
        hits,
        min_margin,
        gc,
        merge_all_contigs,
        allow_one_sided_internal,
        consensus_opts,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn apply_patches_to_targets_consensus_with_native(
    defective_targets: &[RawSeq],
    native_targets: Option<&[RawSeq]>,
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
    merge_all_contigs: bool,
    allow_one_sided_internal: bool,
    consensus_opts: &ConsensusOptions,
) -> (Vec<PatchedSequenceResult>, Vec<ConsensusSupportRecord>) {
    apply_patches_to_targets_driver(
        defective_targets,
        native_targets,
        hits,
        min_margin,
        gc,
        merge_all_contigs,
        allow_one_sided_internal,
        consensus_opts,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_patches_to_targets_driver(
    defective_targets: &[RawSeq],
    native_targets: Option<&[RawSeq]>,
    hits: &mut [SearchHitRecord],
    min_margin: f64,
    gc: &GeneticCode,
    merge_all_contigs: bool,
    allow_one_sided_internal: bool,
    consensus_opts: &ConsensusOptions,
    emit_support: bool,
) -> (Vec<PatchedSequenceResult>, Vec<ConsensusSupportRecord>) {
    if consensus_opts.min_ka_unanchored > 0.0 {
        for h in hits.iter_mut() {
            if h.tier == RescueTier::RescuedGuideOnly
                && h.ka.unwrap_or(0.0) < consensus_opts.min_ka_unanchored
            {
                h.tier = RescueTier::LowExpressionRejected;
            }
        }
    }

    let native_by_gid: Option<HashMap<String, Vec<u8>>> = native_targets.map(|nat| {
        let mut map = HashMap::with_capacity(nat.len());
        for s in nat {
            let gid = split_logical_gene_id(&s.id);
            map.entry(gid)
                .or_insert_with(|| sanitize_target_bytes(&s.raw_bytes, false));
        }
        map
    });

    // Group clean qualifying hits by `target_id`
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
        if consensus_opts.enabled {
            list.sort_by(|&a, &b| {
                let bucket_b = (hits[b].mdl_gain_nats * 0.5).round() as i64;
                let bucket_a = (hits[a].mdl_gain_nats * 0.5).round() as i64;
                hits[b]
                    .orf
                    .len_nt
                    .cmp(&hits[a].orf.len_nt)
                    .then_with(|| bucket_b.cmp(&bucket_a))
                    .then_with(|| {
                        hits[b]
                            .ka
                            .unwrap_or(0.0)
                            .total_cmp(&hits[a].ka.unwrap_or(0.0))
                    })
                    .then_with(|| hits[b].mdl_gain_nats.total_cmp(&hits[a].mdl_gain_nats))
                    .then_with(|| hits[a].query_id.cmp(&hits[b].query_id))
            });
        } else {
            list.sort_by(|&a, &b| {
                hits[b]
                    .orf
                    .len_nt
                    .cmp(&hits[a].orf.len_nt)
                    .then_with(|| hits[b].mdl_gain_nats.total_cmp(&hits[a].mdl_gain_nats))
                    .then_with(|| hits[a].query_id.cmp(&hits[b].query_id))
            });
        }
    }

    let passes: &[bool] = if allow_one_sided_internal {
        &[false, true]
    } else {
        &[false]
    };

    let per_target: Vec<(
        PatchedSequenceResult,
        Option<ConsensusSupportRecord>,
        Vec<(usize, String)>,
    )> = defective_targets
        .par_iter()
        .map(|def_seq| {
            let gid = split_logical_gene_id(&def_seq.id);
            let mut cur_bytes = sanitize_target_bytes(&def_seq.raw_bytes, false);
            let orig_bytes = cur_bytes.clone();
            let orig_len = cur_bytes.len();
            let orig_non_n = cur_bytes
                .iter()
                .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                .count();
            let (orig_stops, _) = count_internal_stops_nt(&cur_bytes, gc, true);
            let track_native = consensus_opts.enabled || emit_support;
            let native_ref_opt: Option<&[u8]> = native_by_gid
                .as_ref()
                .map(|m| m.get(gid.as_str()).map(Vec::as_slice).unwrap_or(&[]));
            let mut cur_is_native: Vec<bool> = if !track_native {
                cur_bytes
                    .iter()
                    .map(|&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                    .collect()
            } else {
                match native_ref_opt {
                    None => cur_bytes
                        .iter()
                        .map(|&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                        .collect(),
                    Some(nr)
                        if nr.is_empty()
                            || !nr.iter().any(|&b| matches!(b, b'A' | b'C' | b'G' | b'T')) =>
                    {
                        vec![false; cur_bytes.len()]
                    }
                    Some(nr) if nr == cur_bytes.as_slice() => cur_bytes
                        .iter()
                        .map(|&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                        .collect(),
                    Some(nr) => {
                        if best_hits_by_gene.contains_key(gid.as_str()) {
                            let use_codon_init =
                                nr.len().is_multiple_of(3) && cur_bytes.len().is_multiple_of(3);
                            let init_anchors =
                                extract_orig_orf_anchors(nr, &cur_bytes, gc, use_codon_init);
                            let (nat_stops, _) = count_internal_stops_nt(nr, gc, true);
                            project_native_mask_to_full_orf(
                                nr,
                                &mut cur_bytes,
                                &init_anchors,
                                use_codon_init,
                                gc,
                                nat_stops,
                                false,
                            )
                        } else {
                            vec![false; cur_bytes.len()]
                        }
                    }
                }
            };

            let mut applied_action = PatchAction::SkippedNoGain;
            let mut winning_qid: Option<String> = None;
            let mut local_actions: Vec<(usize, String)> = Vec::new();
            let mut winning_deltas: HashMap<(usize, usize), isize> = HashMap::new();

            let has_gap_or_empty = cur_bytes.is_empty() || cur_bytes.contains(&b'N');
            if has_gap_or_empty {
                if let Some(h_indices) = best_hits_by_gene.get(gid.as_str()) {
                    if consensus_opts.enabled {
                        winning_deltas = vote_internal_nrun_deltas(
                            &orig_bytes,
                            hits,
                            h_indices,
                            gc,
                            orig_stops,
                            consensus_opts,
                        );
                    }
                    let delta_map_opt = if consensus_opts.enabled && !winning_deltas.is_empty() {
                        Some(&winning_deltas)
                    } else {
                        None
                    };
                    let splice_native_ref_opt = if track_native {
                        Some(native_ref_opt.unwrap_or(orig_bytes.as_slice()))
                    } else {
                        None
                    };

                    let mut hit_act: Vec<Option<PatchAction>> = vec![None; h_indices.len()];
                    for &allow_one in passes {
                        if !cur_bytes.is_empty() && !cur_bytes.contains(&b'N')
                            || (!merge_all_contigs && applied_action != PatchAction::SkippedNoGain)
                        {
                            break;
                        }
                        for (pos_i, &h_idx) in h_indices.iter().enumerate() {
                            if allow_one && hit_act[pos_i] != Some(PatchAction::SkippedNoGain) {
                                continue;
                            }
                            let (patch, next_native) = splice_orf_into_defective_cds_internal(
                                &def_seq.id,
                                &cur_bytes,
                                hits[h_idx].orf.seq_nt.as_bytes(),
                                Some(&hits[h_idx].query_id),
                                gc,
                                allow_one,
                                if applied_action == PatchAction::SkippedNoGain {
                                    delta_map_opt
                                } else {
                                    None
                                },
                                if track_native {
                                    Some(&cur_is_native)
                                } else {
                                    None
                                },
                                splice_native_ref_opt,
                            );
                            hit_act[pos_i] = Some(patch.action);
                            if matches!(
                                patch.action,
                                PatchAction::AddedAbsentCds
                                    | PatchAction::ReplacedFullOrf
                                    | PatchAction::SplicedNgapInplace
                            ) {
                                cur_bytes = patch.patched_seq.into_bytes();
                                cur_is_native = next_native;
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
                    for (pos_i, &h_idx) in h_indices.iter().enumerate() {
                        if let Some(act) = hit_act[pos_i] {
                            local_actions.push((h_idx, act.as_str().to_string()));
                        }
                    }
                }
            }

            let patched_ok = matches!(
                applied_action,
                PatchAction::AddedAbsentCds
                    | PatchAction::ReplacedFullOrf
                    | PatchAction::SplicedNgapInplace
            );
            let support_rec = if (consensus_opts.enabled || emit_support) && patched_ok {
                let pre_polish_native = cur_bytes.clone();
                let h_indices_slice = best_hits_by_gene
                    .get(gid.as_str())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let rec = polish_and_summarize_patched_target(
                    &def_seq.id,
                    &mut cur_bytes,
                    &cur_is_native,
                    hits,
                    h_indices_slice,
                    winning_qid.as_deref(),
                    gc,
                    consensus_opts,
                );
                for (pos, &is_nat) in cur_is_native.iter().enumerate() {
                    if is_nat {
                        assert_eq!(
                            cur_bytes[pos], pre_polish_native[pos],
                            "Immutable native host base mutated at pos {pos} of '{}'",
                            def_seq.id
                        );
                    }
                }
                Some(rec)
            } else {
                None
            };

            let patched_non_n = cur_bytes
                .iter()
                .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                .count();
            let (patched_stops, _) = count_internal_stops_nt(&cur_bytes, gc, true);
            if patched_ok {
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

            (
                PatchedSequenceResult {
                    target_id: def_seq.id.clone(),
                    action: applied_action,
                    orig_len_nt: orig_len,
                    patched_len_nt: cur_bytes.len(),
                    orig_non_n,
                    patched_non_n,
                    internal_stops: patched_stops,
                    patched_seq: String::from_utf8_lossy(&cur_bytes).into_owned(),
                    source_query_id: winning_qid,
                },
                support_rec,
                local_actions,
            )
        })
        .collect();

    let mut results = Vec::with_capacity(per_target.len());
    let mut supports = Vec::new();
    for (res, sup_opt, local_actions) in per_target {
        results.push(res);
        if let Some(sup) = sup_opt {
            supports.push(sup);
        }
        for (h_idx, act) in local_actions {
            hits[h_idx].patch_action = Some(act);
        }
    }
    (results, supports)
}

// -----------------------------------------------------------------------------
// Native CLI Entry Points (`squint index` and `squint search`)
// -----------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
fn parse_max_occ_arg(val: &str) -> Result<(usize, bool), String> {
    let low = val.trim().to_ascii_lowercase();
    match low.as_str() {
        "auto" | "0" => Ok((0, false)),
        "unlimited" | "unbounded" | "none" | "inf" => Ok((0, true)),
        _ => {
            let n = val
                .parse::<usize>()
                .map_err(|e| format!("Invalid --max-occ '{val}': {e}"))?;
            Ok((n, false))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_cli_index(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut opts = IndexOptions::default();
    let mut mode_explicit = false;
    let mut aa_k_explicit = false;
    let mut aa_w_explicit = false;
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
                    "Usage: squint index <targets.fa|targets.fa.gz|targets.fa.zst|hdb_manifest.txt> -o <db.sqi> [--mode codon|protein|dna|hybrid] [--seed-mode nt|aa6|both] [--aa-alphabet biophys8|murphy10] [--murphy10] [--k 15] [--w 10] [--aa-k 10] [--aa-w 5] [--max-occ <N|auto|unlimited>] [--no-max-occ] [--hdb-target auto|ancestral|representative] [--mito-tga-trp] [-T threads]"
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
            "--aa-alphabet" => opts.aa_alphabet = AaAlphabet::parse_str(next_val(&mut i)?)?,
            "--murphy10" => opts.aa_alphabet = AaAlphabet::Murphy10,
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
                    .map_err(|e| format!("Invalid --aa-k: {e}"))?;
                aa_k_explicit = true;
            }
            "--aa-w" => {
                opts.aa_w = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --aa-w: {e}"))?;
                aa_w_explicit = true;
            }
            "--max-occ" => {
                let (mo, unb) = parse_max_occ_arg(next_val(&mut i)?)?;
                opts.max_occ = mo;
                opts.unbounded_max_occ = unb;
            }
            "--no-max-occ" => {
                opts.max_occ = 0;
                opts.unbounded_max_occ = true;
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

    if opts.aa_alphabet == AaAlphabet::Murphy10 {
        if !aa_k_explicit {
            opts.aa_k = 8;
        }
        if !aa_w_explicit {
            opts.aa_w = 4;
        }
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
    let idx = SquintIndex::build_owned(raw_targets, opts);
    idx.write_to_file(Path::new(&op))?;
    eprintln!(
        "[squint index] targets={} | mode={:?} | aa_alpha={:?} | nt_keys={} (postings={}) | aa_keys={} (postings={}) | max_occ={} | wrote '{}' in {:.2}s",
        idx.targets.len(),
        idx.opts.mode,
        idx.opts.aa_alphabet,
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
pub fn parse_taxonomy_tsv_str(tsv: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    for (ln_no, raw_ln) in tsv.lines().enumerate() {
        let ln = raw_ln.trim();
        if ln.is_empty() || ln.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = ln.split('\t').collect();
        if cols.len() < 2 {
            let ws: Vec<&str> = ln.split_whitespace().collect();
            if ws.len() < 2 {
                continue;
            }
            if ln_no == 0
                && (ws[0].eq_ignore_ascii_case("assembly")
                    || ws[0].eq_ignore_ascii_case("asm")
                    || ws[0].eq_ignore_ascii_case("species"))
            {
                continue;
            }
            map.insert(ws[0].to_string(), ws[1].to_string());
            continue;
        }
        if ln_no == 0
            && (cols[0].trim().eq_ignore_ascii_case("assembly")
                || cols[0].trim().eq_ignore_ascii_case("asm")
                || cols[0].trim().eq_ignore_ascii_case("species"))
        {
            continue;
        }
        map.insert(cols[0].trim().to_string(), cols[1].trim().to_string());
    }
    Ok(map)
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_sentinel_species(raw_target_id: &str, tax_map: &HashMap<String, String>) -> String {
    if let Some((_, rhs)) = raw_target_id.rsplit_once("::") {
        if !rhs.is_empty() && (tax_map.contains_key(rhs) || !raw_target_id.contains("__")) {
            return rhs.to_string();
        }
    }
    if let Some((_, rhs)) = raw_target_id.rsplit_once("__") {
        if !rhs.is_empty() {
            return rhs.to_string();
        }
    }
    if let Some((lhs, rhs)) = raw_target_id.split_once('|') {
        if tax_map.contains_key(lhs) {
            return lhs.to_string();
        }
        if tax_map.contains_key(rhs) {
            return rhs.to_string();
        }
        if !lhs.is_empty() {
            return lhs.to_string();
        }
    }
    raw_target_id.to_string()
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_pan_species_cds_fa(
    raw_seqs: &[RawSeq],
    tax_map: &HashMap<String, String>,
    is_protein: bool,
) -> HashMap<String, Vec<(String, Vec<u8>)>> {
    let mut by_gene: HashMap<String, Vec<(String, Vec<u8>)>> = HashMap::new();
    for s in raw_seqs {
        let clean = sanitize_target_bytes(&s.raw_bytes, is_protein);
        if clean.is_empty() {
            continue;
        }
        let sp = extract_sentinel_species(&s.id, tax_map);
        let gid = if let Some((g, _)) = s.id.split_once("::") {
            g.to_string()
        } else if let Some((_, g)) = s.id.split_once('|') {
            g.to_string()
        } else if let Some((g, rhs)) = s.id.rsplit_once("__") {
            if rhs == sp {
                g.to_string()
            } else {
                s.id.clone()
            }
        } else {
            s.id.clone()
        };
        by_gene.entry(gid).or_default().push((sp, clean));
    }
    by_gene
}

#[cfg(not(target_arch = "wasm32"))]
pub fn apply_phylo_place_filter(
    hits: &mut [SearchHitRecord],
    phylo_by_gene: &HashMap<String, Vec<(String, Vec<u8>)>>,
    tax_map: &HashMap<String, String>,
    expected_order: &str,
) {
    let placements: Vec<(usize, Option<PhyloPlaceInfo>, bool)> = hits
        .par_iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            if h.tier != RescueTier::RescuedGuideOnly || h.orf.seq_nt.is_empty() {
                return None;
            }
            let refs = phylo_by_gene.get(h.target_id.as_str())?;
            let orf_bytes = h.orf.seq_nt.as_bytes();
            let mut best_in: Option<(String, f64)> = None;
            let mut best_out: Option<(String, String, f64)> = None;
            let mut seen_orders: HashSet<&str> = HashSet::new();

            for (sp, ref_seq) in refs {
                let ord = tax_map
                    .get(sp.as_str())
                    .map(String::as_str)
                    .unwrap_or("Unknown");
                if let Some((_cmp, d)) = gap_excluded_jc_distance(orf_bytes, ref_seq) {
                    seen_orders.insert(ord);
                    if ord == expected_order {
                        if best_in.as_ref().is_none_or(|(_, prev_d)| d < *prev_d) {
                            best_in = Some((sp.clone(), d));
                        }
                    } else if best_out.as_ref().is_none_or(|(_, _, prev_d)| d < *prev_d) {
                        best_out = Some((sp.clone(), ord.to_string(), d));
                    }
                }
            }

            if best_in.is_none() && best_out.is_none() {
                return None;
            }
            let placed_foreign = match (&best_in, &best_out) {
                (Some((_, d_in)), Some((_, _, d_out))) => *d_out < 0.03 && *d_out + 0.01 < *d_in,
                (None, Some((_, _, d_out))) => *d_out < 0.015,
                _ => false,
            };
            let info = PhyloPlaceInfo {
                compared_orders: seen_orders.len(),
                best_in_order_species: best_in.as_ref().map(|x| x.0.clone()),
                best_in_order_dist: best_in.map(|x| x.1),
                best_foreign_species: best_out.as_ref().map(|x| x.0.clone()),
                best_foreign_order: best_out.as_ref().map(|x| x.1.clone()),
                best_foreign_dist: best_out.map(|x| x.2),
                placed_foreign,
            };
            Some((idx, Some(info), placed_foreign))
        })
        .collect();

    for (idx, info, reject) in placements {
        hits[idx].phylo_check = info;
        if reject {
            hits[idx].tier = RescueTier::PhyloRejected;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn apply_relative_ka_filter(hits: &mut [SearchHitRecord], seen_kas: &[f32], frac: f64) {
    if frac <= 0.0 || seen_kas.is_empty() {
        return;
    }
    let mut tmp = seen_kas.to_vec();
    let mid = tmp.len() / 2;
    let med_ka = *tmp
        .select_nth_unstable_by(mid, |a, b| a.total_cmp(b))
        .1 as f64;
    let ka_floor = frac * med_ka;
    for h in hits {
        if h.tier == RescueTier::RescuedGuideOnly && h.ka.is_some_and(|v| v < ka_floor) {
            h.tier = RescueTier::LowExpressionRejected;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn open_fasta_stream_reader(qp: &str) -> Result<(Box<dyn BufRead>, Option<std::process::Child>), String> {
    if qp == "-" {
        let stdin = Box::leak(Box::new(io::stdin()));
        Ok((Box::new(BufReader::with_capacity(1 << 20, stdin.lock())), None))
    } else {
        open_path_buf_reader(Path::new(qp))
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FingerprintReport {
    pub expected_species: String,
    pub expected_order: String,
    pub queries_processed: usize,
    pub total_tight_hits: usize,
    pub target_tight_hits: usize,
    pub expected_order_tight_hits: usize,
    pub foreign_order_tight_hits: usize,
    pub top_foreign_species: Option<String>,
    pub top_foreign_species_hits: usize,
    pub top_foreign_order: Option<String>,
    pub top_foreign_order_hits: usize,
    pub contamination_ratio: f64,
    pub verdict: String,
    pub wall_s: f64,
    pub species_tight_counts: BTreeMap<String, usize>,
    pub order_tight_counts: BTreeMap<String, usize>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn evaluate_fingerprint_queries(
    main_ctx: &SearchContext<'_>,
    target_ctx: Option<&SearchContext<'_>>,
    queries: &[QueryRecord],
    expected_species: &str,
    expected_order: &str,
    tax_map: &HashMap<String, String>,
    min_mdl: f64,
    min_margin: f64,
    min_ortho_q: u8,
    max_t: f64,
    min_sentinel_hits: usize,
    contam_min_hits: usize,
    contam_max_frac: f64,
    elapsed_s: f64,
) -> FingerprintReport {
    let mut sp_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ord_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_tight = 0usize;

    let per_q: Vec<Option<(String, String)>> = queries
        .par_iter()
        .map(|q| {
            if q.raw_bytes.is_empty() || q.raw_bytes.len() < main_ctx.opts.min_len {
                return None;
            }
            if main_ctx.opts.min_ka > 0.0 && !q.ka.is_some_and(|v| v >= main_ctx.opts.min_ka) {
                return None;
            }
            let mut cands: Vec<(String, String, f64, f64)> = Vec::new();
            for h in main_ctx.search_one_query(q) {
                let sp = extract_sentinel_species(&h.target_id, tax_map);
                cands.push((sp, h.target_id, h.mdl_gain_nats, h.est_t_primary));
            }
            if let Some(tctx) = target_ctx {
                for h in tctx.search_one_query(q) {
                    cands.push((
                        expected_species.to_string(),
                        h.target_id,
                        h.mdl_gain_nats,
                        h.est_t_primary,
                    ));
                }
            }
            if cands.is_empty() {
                return None;
            }
            cands.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let (ref top_sp, ref top_tid, dl1, t_prim) = cands[0];
            if dl1 < min_mdl || t_prim > max_t {
                return None;
            }
            let dl2 = cands
                .iter()
                .skip(1)
                .find(|(sp, tid, _, _)| sp != top_sp || tid != top_tid)
                .map(|x| x.2.max(0.0))
                .unwrap_or(0.0);
            let margin = dl1 - dl2;
            let ortho_q = ((10.0 * margin.max(0.0)) / std::f64::consts::LN_10)
                .floor()
                .clamp(0.0, 60.0) as u8;
            if margin < min_margin || ortho_q < min_ortho_q {
                return None;
            }
            let ord = if top_sp == expected_species {
                tax_map
                    .get(top_sp)
                    .cloned()
                    .unwrap_or_else(|| expected_order.to_string())
            } else {
                tax_map
                    .get(top_sp)
                    .cloned()
                    .unwrap_or_else(|| "Unknown".to_string())
            };
            Some((top_sp.clone(), ord))
        })
        .collect();

    for hit_opt in per_q.into_iter().flatten() {
        let (sp, ord) = hit_opt;
        total_tight += 1;
        *sp_counts.entry(sp).or_insert(0) += 1;
        *ord_counts.entry(ord).or_insert(0) += 1;
    }

    finalize_fingerprint_report(
        expected_species,
        expected_order,
        tax_map,
        queries.len(),
        total_tight,
        sp_counts,
        ord_counts,
        min_sentinel_hits,
        contam_min_hits,
        contam_max_frac,
        elapsed_s,
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn finalize_fingerprint_report(
    expected_species: &str,
    expected_order: &str,
    tax_map: &HashMap<String, String>,
    queries_processed: usize,
    total_tight_hits: usize,
    species_tight_counts: BTreeMap<String, usize>,
    order_tight_counts: BTreeMap<String, usize>,
    min_sentinel_hits: usize,
    contam_min_hits: usize,
    contam_max_frac: f64,
    wall_s: f64,
) -> FingerprintReport {
    let target_tight_hits = species_tight_counts.get(expected_species).copied().unwrap_or(0);
    let expected_order_tight_hits = order_tight_counts.get(expected_order).copied().unwrap_or(0);
    let foreign_order_tight_hits: usize = order_tight_counts
        .iter()
        .filter(|(ord, _)| ord.as_str() != expected_order)
        .map(|(_, &c)| c)
        .sum();

    let (top_foreign_order, top_foreign_order_hits) = order_tight_counts
        .iter()
        .filter(|(ord, _)| ord.as_str() != expected_order)
        .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
        .map(|(o, &c)| (Some(o.clone()), c))
        .unwrap_or((None, 0));

    let (top_foreign_species, top_foreign_species_hits) = species_tight_counts
        .iter()
        .filter(|(sp, _)| {
            sp.as_str() != expected_species
                && tax_map.get(sp.as_str()).map(String::as_str) != Some(expected_order)
        })
        .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
        .map(|(s, &c)| (Some(s.clone()), c))
        .unwrap_or((None, 0));

    let denom = (expected_order_tight_hits + foreign_order_tight_hits) as f64;
    let contamination_ratio = if denom > 0.0 {
        foreign_order_tight_hits as f64 / denom
    } else {
        0.0
    };

    let verdict = if total_tight_hits < min_sentinel_hits {
        "LOW_YIELD"
    } else if expected_order_tight_hits < top_foreign_order_hits {
        "QUARANTINE_MISLABELED"
    } else if top_foreign_species_hits >= contam_min_hits
        && contamination_ratio >= contam_max_frac
    {
        "QUARANTINE_CONTAMINATED"
    } else {
        "PASS"
    }
    .to_string();

    FingerprintReport {
        expected_species: expected_species.to_string(),
        expected_order: expected_order.to_string(),
        queries_processed,
        total_tight_hits,
        target_tight_hits,
        expected_order_tight_hits,
        foreign_order_tight_hits,
        top_foreign_species,
        top_foreign_species_hits,
        top_foreign_order,
        top_foreign_order_hits,
        contamination_ratio,
        verdict,
        wall_s,
        species_tight_counts,
        order_tight_counts,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run_cli_fingerprint(args: &[String]) -> Result<(), String> {
    let mut db_path: Option<String> = None;
    let mut target_sentinels_path: Option<String> = None;
    let mut query_path: Option<String> = None;
    let mut expected_species: Option<String> = None;
    let mut expected_order: Option<String> = None;
    let mut taxonomy_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut min_ka = 5.0f64;
    let mut min_len = 120usize;
    let mut min_mdl = 50.0f64;
    let mut min_margin = 10.0f64;
    let mut seed_mode = SeedMode::Nt;
    let mut max_t = 0.025f64;
    let mut min_ortho_q = 20u8;
    let mut min_sentinel_hits = 50usize;
    let mut contam_min_hits = 20usize;
    let mut contam_max_frac = 0.03f64;
    let mut batch_size = 2048usize;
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
                    "Usage: squint fingerprint --db <sentinels.sqi|fa> [--target-sentinels <target.fa>] --query <reads.fa|reads.fa.zst|-> --expected-species <ASM> --expected-order <ORDER> [--taxonomy <asm_to_order.tsv>] [-o run_qc.json] [--min-ka 5.0] [--min-len 120] [--min-mdl 50.0] [--min-margin 10.0] [--seed-mode nt|auto] [--max-t 0.025] [--min-ortho-q 20] [--min-sentinel-hits 50] [--contam-min-hits 20] [--contam-max-frac 0.03] [-T threads] [--batch-size 2048]"
                );
                return Ok(());
            }
            "--db" => db_path = Some(next_val(&mut i)?.to_string()),
            "--target-sentinels" => target_sentinels_path = Some(next_val(&mut i)?.to_string()),
            "--query" | "-q" => query_path = Some(next_val(&mut i)?.to_string()),
            "--expected-species" => expected_species = Some(next_val(&mut i)?.to_string()),
            "--expected-order" => expected_order = Some(next_val(&mut i)?.to_string()),
            "--taxonomy" => taxonomy_path = Some(next_val(&mut i)?.to_string()),
            "-o" | "--out" | "--output" => out_path = Some(next_val(&mut i)?.to_string()),
            "--min-ka" => {
                min_ka = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-ka: {e}"))?
            }
            "--min-len" => {
                min_len = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-len: {e}"))?
            }
            "--min-mdl" => {
                min_mdl = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-mdl: {e}"))?
            }
            "--min-margin" => {
                min_margin = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-margin: {e}"))?
            }
            "--seed-mode" => seed_mode = SeedMode::parse_str(next_val(&mut i)?)?,
            "--max-t" => {
                max_t = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --max-t: {e}"))?
            }
            "--min-ortho-q" => {
                min_ortho_q = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-ortho-q: {e}"))?
            }
            "--min-sentinel-hits" => {
                min_sentinel_hits = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-sentinel-hits: {e}"))?
            }
            "--contam-min-hits" => {
                contam_min_hits = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --contam-min-hits: {e}"))?
            }
            "--contam-max-frac" => {
                contam_max_frac = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --contam-max-frac: {e}"))?
            }
            "--batch-size" => {
                batch_size = next_val(&mut i)?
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
                if db_path.is_none() {
                    db_path = Some(arg.to_string());
                } else if query_path.is_none() {
                    query_path = Some(arg.to_string());
                } else {
                    return Err(format!("Unexpected positional argument: '{arg}'"));
                }
            }
            other => return Err(format!("Unrecognized squint fingerprint argument: '{other}'")),
        }
        i += 1;
    }

    let (Some(dbp), Some(qp), Some(exp_sp), Some(exp_ord)) =
        (db_path, query_path, expected_species, expected_order)
    else {
        return Err(
            "Usage: squint fingerprint --db <sentinels.sqi|fa> --query <reads.fa|zst|-> --expected-species <ASM> --expected-order <ORDER> [options]"
                .to_string(),
        );
    };
    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }

    let t0 = std::time::Instant::now();
    let mut tax_map: HashMap<String, String> = if let Some(ref tp) = taxonomy_path {
        let s = fs::read_to_string(tp).map_err(|e| format!("Failed reading '{tp}': {e}"))?;
        parse_taxonomy_tsv_str(&s)?
    } else {
        HashMap::new()
    };
    tax_map.entry(exp_sp.clone()).or_insert_with(|| exp_ord.clone());

    let db_p = Path::new(&dbp);
    let mut main_idx = if is_sqi_file(db_p) {
        SquintIndex::read_from_file(db_p)?
    } else {
        let raw_targets = load_targets_from_path(db_p, HdbTargetPolicy::Auto)?;
        let idx_opts = IndexOptions {
            mode: SeqMode::Hybrid,
            seed_mode: if seed_mode == SeedMode::Auto {
                SeedMode::Both
            } else {
                seed_mode
            },
            ..IndexOptions::default()
        };
        SquintIndex::build(&raw_targets, idx_opts)
    };
    // Ensure every `(gene, species)` sentinel in `main_idx` stays distinct for cross-species competition
    for t in &mut main_idx.targets {
        t.logical_gene_id = t.target_id.clone();
    }

    let target_idx_opt: Option<SquintIndex> = if let Some(ref tsp) = target_sentinels_path {
        let mut raw_t = load_targets_from_path(Path::new(tsp), HdbTargetPolicy::Auto)?;
        for r in &mut raw_t {
            let gid = split_logical_gene_id(&r.id);
            r.id = format!("{gid}::{exp_sp}");
        }
        let mut t_idx = SquintIndex::build(&raw_t, main_idx.opts.clone());
        for t in &mut t_idx.targets {
            t.logical_gene_id = t.target_id.clone();
        }
        Some(t_idx)
    } else {
        None
    };

    let s_opts = SearchOptions {
        mode: Some(main_idx.opts.mode),
        seed_mode,
        strand: StrandMode::Both,
        min_ka,
        min_len,
        min_mdl: (min_mdl * 0.5).max(10.0),
        min_margin: 0.0,
        max_candidates: 6,
        top_k: 4,
        ..SearchOptions::default()
    };
    let aux = SearchAuxDbs::empty();
    let main_ctx = SearchContext::new(&main_idx, s_opts.clone(), &aux);
    let target_ctx_opt = target_idx_opt
        .as_ref()
        .map(|ti| SearchContext::new(ti, s_opts, &aux));

    let eff_is_protein = main_idx.opts.mode == SeqMode::Protein;
    let qp_ref = &qp;
    let mut queries_processed = 0usize;
    let mut total_tight_hits = 0usize;
    let mut sp_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ord_counts: BTreeMap<String, usize> = BTreeMap::new();

    std::thread::scope(|scope| -> Result<(), String> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<QueryRecord>, String>>(2);
        let reader_handle = scope.spawn(move || {
            let (buf_read, mut child_opt) = match open_fasta_stream_reader(qp_ref) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let mut stream =
                StreamingFastaBatchReader::new(buf_read, min_ka, min_len, eff_is_protein);
            loop {
                match stream.next_batch(batch_size) {
                    Ok(batch) if batch.is_empty() => break,
                    Ok(batch) => {
                        if tx.send(Ok(batch)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
            if let Some(ref mut child) = child_opt {
                let _ = child.wait();
            }
        });

        for msg in rx {
            let batch = msg?;
            queries_processed += batch.len();
            let rep = evaluate_fingerprint_queries(
                &main_ctx,
                target_ctx_opt.as_ref(),
                &batch,
                &exp_sp,
                &exp_ord,
                &tax_map,
                min_mdl,
                min_margin,
                min_ortho_q,
                max_t,
                min_sentinel_hits,
                contam_min_hits,
                contam_max_frac,
                0.0,
            );
            total_tight_hits += rep.total_tight_hits;
            for (sp, cnt) in rep.species_tight_counts {
                *sp_counts.entry(sp).or_insert(0) += cnt;
            }
            for (ord, cnt) in rep.order_tight_counts {
                *ord_counts.entry(ord).or_insert(0) += cnt;
            }
        }
        if reader_handle.join().is_err() {
            return Err("Reader thread panicked during fingerprint streaming".to_string());
        }
        Ok(())
    })?;

    let report = finalize_fingerprint_report(
        &exp_sp,
        &exp_ord,
        &tax_map,
        queries_processed,
        total_tight_hits,
        sp_counts,
        ord_counts,
        min_sentinel_hits,
        contam_min_hits,
        contam_max_frac,
        t0.elapsed().as_secs_f64(),
    );
    let json_s = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed serializing fingerprint report: {e}"))?;
    if let Some(ref op) = out_path {
        fs::write(op, format!("{json_s}\n"))
            .map_err(|e| format!("Failed writing '{op}': {e}"))?;
    } else {
        println!("{json_s}");
    }
    eprintln!(
        "[squint fingerprint] verdict={} | queries={} | tight_hits={} (target={} expected_order={} foreign_order={} contam_ratio={:.4}) | time={:.2}s",
        report.verdict,
        report.queries_processed,
        report.total_tight_hits,
        report.target_tight_hits,
        report.expected_order_tight_hits,
        report.foreign_order_tight_hits,
        report.contamination_ratio,
        report.wall_s,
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
    let mut clade_presence_path: Option<String> = None;
    let mut clade_min_explicit: Option<usize> = None;
    let mut allow_contam_species: HashSet<String> = HashSet::new();
    let mut phylo_place_path: Option<String> = None;
    let mut expected_order: Option<String> = None;
    let mut expected_species: Option<String> = None;
    let mut taxonomy_path: Option<String> = None;
    let mut splice_targets_path: Option<String> = None;
    let mut native_targets_path: Option<String> = None;
    let mut out_patched_path: Option<String> = None;
    let mut merge_all_contigs = false;
    let mut allow_one_sided_internal = false;
    let mut consensus_opts = ConsensusOptions::default();
    let mut out_support_jsonl_path: Option<String> = None;
    let mut adjudicate_bubbles_path: Option<String> = None;
    let mut out_bubbles_path: Option<String> = None;
    let mut adjudicate_fs_path: Option<String> = None;
    let mut out_fs_path: Option<String> = None;
    let mut opts = SearchOptions::default();
    let mut idx_k_opt: Option<usize> = None;
    let mut idx_w_opt: Option<usize> = None;
    let mut idx_aa_k_opt: Option<usize> = None;
    let mut idx_aa_w_opt: Option<usize> = None;
    let mut idx_max_occ: usize = 0;
    let mut idx_unbounded_max_occ = false;
    let mut idx_aa_alphabet = AaAlphabet::Biophys8;
    let mut mode_explicit = false;
    let mut seed_mode_explicit = false;
    let mut noncoding = false;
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
                    "Usage: squint search <targets.fa|db.sqi|hdb_manifest.txt> <queries.fa|queries.fa.gz|queries.fa.zst|-> [-o hits.tsv] [-j hits.jsonl] [--extract-orf orfs.fa] [--mode auto|codon|protein|dna|hybrid] [--seed-mode auto|nt|aa6|both] [--aa-alphabet biophys8|murphy10] [--murphy10] [--k 15] [--w 10] [--aa-k 10] [--aa-w 5] [--max-occ <N|auto|unlimited>] [--no-max-occ] [--strand both|plus|minus] [--noncoding] [--allow-missing-ka] [--min-ka 0.0] [--min-ka-unanchored 0.0] [--min-len 0] [--relative-ka-frac 0.0] [--min-mdl 10.0] [--min-margin 10.0] [--max-candidates 4] [--top-k 1] [--flank-bp 180] [--self-anchor self.fa] [--contam-db contam.fa] [--allow-contam-species csv] [--clade-presence-tsv tsv] [--clade-presence-min N] [--phylo-place pan.fa --expected-order ORD --taxonomy asm_order.tsv] [--splice-targets defective.fa --out-patched patched.fa [--native-targets native.fa] [--merge-all-contigs] [--allow-one-sided-internal] [--polish-consensus] [--consensus-group-by-run|--consensus-per-contig] [--out-support-jsonl support.jsonl]] [--adjudicate-bubbles bubbles.jsonl --out-bubbles bub_out.jsonl] [--adjudicate-frameshifts fs.jsonl --out-frameshifts fs_out.jsonl] [--mito-tga-trp] [-T threads] [--batch-size 2048]"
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
                mode_explicit = m.to_ascii_lowercase() != "auto";
            }
            "--seed-mode" => {
                opts.seed_mode = SeedMode::parse_str(next_val(&mut i)?)?;
                seed_mode_explicit = opts.seed_mode != SeedMode::Auto;
            }
            "--aa-alphabet" => idx_aa_alphabet = AaAlphabet::parse_str(next_val(&mut i)?)?,
            "--murphy10" => idx_aa_alphabet = AaAlphabet::Murphy10,
            "--k" => {
                idx_k_opt = Some(
                    next_val(&mut i)?
                        .parse()
                        .map_err(|e| format!("Invalid --k: {e}"))?,
                )
            }
            "--w" => {
                idx_w_opt = Some(
                    next_val(&mut i)?
                        .parse()
                        .map_err(|e| format!("Invalid --w: {e}"))?,
                )
            }
            "--aa-k" => {
                idx_aa_k_opt = Some(
                    next_val(&mut i)?
                        .parse()
                        .map_err(|e| format!("Invalid --aa-k: {e}"))?,
                )
            }
            "--aa-w" => {
                idx_aa_w_opt = Some(
                    next_val(&mut i)?
                        .parse()
                        .map_err(|e| format!("Invalid --aa-w: {e}"))?,
                )
            }
            "--max-occ" => {
                let (mo, unb) = parse_max_occ_arg(next_val(&mut i)?)?;
                idx_max_occ = mo;
                idx_unbounded_max_occ = unb;
            }
            "--no-max-occ" => {
                idx_max_occ = 0;
                idx_unbounded_max_occ = true;
            }
            "--noncoding" => noncoding = true,
            "--allow-missing-ka" => opts.allow_missing_ka = true,
            "--strand" => opts.strand = StrandMode::parse_str(next_val(&mut i)?)?,
            "--min-ka" => {
                opts.min_ka = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-ka: {e}"))?
            }
            "--min-ka-unanchored" => {
                let v: f64 = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-ka-unanchored: {e}"))?;
                opts.min_ka_unanchored = v;
                consensus_opts.min_ka_unanchored = v;
            }
            "--min-len" => {
                opts.min_len = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --min-len: {e}"))?
            }
            "--relative-ka-frac" => {
                opts.relative_ka_frac = next_val(&mut i)?
                    .parse()
                    .map_err(|e| format!("Invalid --relative-ka-frac: {e}"))?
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
            "--allow-contam-species" => {
                for tok in next_val(&mut i)?.split(',') {
                    let t = tok.trim();
                    if !t.is_empty() {
                        allow_contam_species.insert(t.to_string());
                    }
                }
            }
            "--clade-presence-tsv" => clade_presence_path = Some(next_val(&mut i)?.to_string()),
            "--clade-presence-min" => {
                clade_min_explicit = Some(
                    next_val(&mut i)?
                        .parse()
                        .map_err(|e| format!("Invalid --clade-presence-min: {e}"))?,
                );
            }
            "--phylo-place" => phylo_place_path = Some(next_val(&mut i)?.to_string()),
            "--expected-order" => expected_order = Some(next_val(&mut i)?.to_string()),
            "--expected-species" => expected_species = Some(next_val(&mut i)?.to_string()),
            "--taxonomy" => taxonomy_path = Some(next_val(&mut i)?.to_string()),
            "--phylo-tree" => {
                let _ = next_val(&mut i)?;
            }
            "--splice-targets" => splice_targets_path = Some(next_val(&mut i)?.to_string()),
            "--native-targets" => native_targets_path = Some(next_val(&mut i)?.to_string()),
            "--out-patched" => out_patched_path = Some(next_val(&mut i)?.to_string()),
            "--merge-all-contigs" => merge_all_contigs = true,
            "--allow-one-sided-internal" => allow_one_sided_internal = true,
            "--polish-consensus" => consensus_opts.enabled = true,
            "--consensus-group-by-run" => consensus_opts.group_by_run = true,
            "--consensus-per-contig" => consensus_opts.group_by_run = false,
            "--out-support-jsonl" => out_support_jsonl_path = Some(next_val(&mut i)?.to_string()),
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

    if noncoding {
        if !mode_explicit {
            opts.mode = Some(SeqMode::Dna);
        }
        if !seed_mode_explicit {
            opts.seed_mode = SeedMode::Nt;
        }
        opts.allow_missing_ka = true;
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
        let mut idx_opts = IndexOptions {
            mode: idx_mode,
            seed_mode: if opts.seed_mode == SeedMode::Auto {
                SeedMode::Both
            } else {
                opts.seed_mode
            },
            max_occ: idx_max_occ,
            unbounded_max_occ: idx_unbounded_max_occ,
            aa_alphabet: idx_aa_alphabet,
            mito_tga_trp: opts.mito_tga_trp,
            ..IndexOptions::default()
        };
        if idx_aa_alphabet == AaAlphabet::Murphy10 {
            idx_opts.aa_k = idx_aa_k_opt.unwrap_or(8);
            idx_opts.aa_w = idx_aa_w_opt.unwrap_or(4);
        } else {
            if let Some(v) = idx_aa_k_opt {
                idx_opts.aa_k = v;
            }
            if let Some(v) = idx_aa_w_opt {
                idx_opts.aa_w = v;
            }
        }
        if let Some(v) = idx_k_opt {
            idx_opts.k = v;
        }
        if let Some(v) = idx_w_opt {
            idx_opts.w = v;
        }
        SquintIndex::build_owned(raw_targets, idx_opts)
    };

    let eff_is_protein = index.opts.mode == SeqMode::Protein;

    // Load optional `--self-anchor`, `--splice-targets`, and `--contam-db`
    let defective_seqs: Vec<RawSeq> = if let Some(ref sp) = splice_targets_path {
        let s = read_fasta_text_auto(Path::new(sp))?;
        parse_sequences_str(&s).0
    } else {
        Vec::new()
    };
    let explicit_native_seqs: Option<Vec<RawSeq>> = if let Some(ref np) = native_targets_path {
        let s = read_fasta_text_auto(Path::new(np))?;
        Some(parse_sequences_str(&s).0)
    } else {
        None
    };
    let self_seqs: Vec<RawSeq> = if let Some(ref sap) = self_anchor_path {
        let s = read_fasta_text_auto(Path::new(sap))?;
        parse_sequences_str(&s).0
    } else if !defective_seqs.is_empty() {
        // Default `--self-anchor` to `--splice-targets` when not given separately!
        defective_seqs.clone()
    } else {
        Vec::new()
    };
    let contam_seqs: Vec<RawSeq> = if let Some(ref cp) = contam_db_path {
        let s = read_fasta_text_auto(Path::new(cp))?;
        parse_sequences_str(&s).0
    } else {
        Vec::new()
    };
    let mut aux = SearchAuxDbs::from_raw_fastas(&self_seqs, &contam_seqs, eff_is_protein);
    aux.allow_contam_species = allow_contam_species;
    if let Some(ref cp_tsv) = clade_presence_path {
        let s = fs::read_to_string(cp_tsv).map_err(|e| format!("Failed reading '{cp_tsv}': {e}"))?;
        aux.clade_presence = parse_clade_presence_tsv_str(&s)?;
        opts.clade_presence_min = clade_min_explicit.unwrap_or(1);
    } else if let Some(cm) = clade_min_explicit {
        opts.clade_presence_min = cm;
    }

    let phylo_tax_map: HashMap<String, String> = if let Some(ref tp) = taxonomy_path {
        let s = fs::read_to_string(tp).map_err(|e| format!("Failed reading '{tp}': {e}"))?;
        parse_taxonomy_tsv_str(&s)?
    } else {
        HashMap::new()
    };
    let phylo_eff_order: Option<String> = expected_order.or_else(|| {
        expected_species
            .as_deref()
            .and_then(|sp| phylo_tax_map.get(sp).cloned())
    });
    let phylo_by_gene: HashMap<String, Vec<(String, Vec<u8>)>> = if let Some(ref pp) =
        phylo_place_path
    {
        if phylo_eff_order.is_none() || phylo_tax_map.is_empty() {
            return Err(
                "--phylo-place requires --expected-order (or --expected-species) and --taxonomy"
                    .to_string(),
            );
        }
        let s = read_fasta_text_auto(Path::new(pp))?;
        let raw_p = parse_sequences_str(&s).0;
        parse_pan_species_cds_fa(&raw_p, &phylo_tax_map, eff_is_protein)
    } else {
        HashMap::new()
    };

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
    let allow_missing_ka = opts.allow_missing_ka;
    let min_len = opts.min_len;
    let min_margin = opts.min_margin;
    let relative_ka_frac = opts.relative_ka_frac;
    let ctx = SearchContext::new(&index, opts, &aux);

    let filter_post_pass = phylo_place_path.is_some() || relative_ka_frac > 0.0;
    let need_post_pass = splice_targets_path.is_some()
        || !bubble_specs.is_empty()
        || !fs_specs.is_empty()
        || out_support_jsonl_path.is_some()
        || filter_post_pass;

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

    let qp_ref = &qp;
    let mut total_queries = 0usize;
    let mut total_hits = 0usize;
    let mut retained_hits: Vec<SearchHitRecord> = Vec::new();

    let mut seen_kas: Vec<f32> = Vec::new();

    let (seen_headers, seen_with_ka) = std::thread::scope(|scope| -> Result<(usize, usize), String> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<QueryRecord>, String>>(2);
        let reader_handle = scope.spawn(move || -> (usize, usize) {
            let (buf_read, mut child_opt) = match open_fasta_stream_reader(qp_ref) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return (0, 0);
                }
            };
            let mut stream =
                StreamingFastaBatchReader::new(buf_read, min_ka, min_len, eff_is_protein)
                    .with_allow_missing_ka(allow_missing_ka)
                    .with_prot_mismatch_guard(!eff_is_protein);
            loop {
                match stream.next_batch(batch_size) {
                    Ok(batch) if batch.is_empty() => break,
                    Ok(batch) => {
                        if tx.send(Ok(batch)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
            if let Some(ref mut child) = child_opt {
                let _ = child.wait();
            }
            (stream.seen_headers(), stream.seen_with_ka())
        });

        for msg in rx {
            let batch = msg?;
            total_queries += batch.len();
            if relative_ka_frac > 0.0 {
                for q in &batch {
                    if let Some(ka) = q.ka {
                        seen_kas.push(ka as f32);
                    }
                }
            }
            let hits = ctx.search_batch(&batch);
            total_hits += hits.len();

            if !filter_post_pass {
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
        match reader_handle.join() {
            Ok(counts) => Ok(counts),
            Err(_) => Err("Reader thread panicked during FASTA streaming".to_string()),
        }
    })?;

    if min_ka > 0.0 && !allow_missing_ka && total_queries == 0 && seen_headers > 0 && seen_with_ka == 0
    {
        eprintln!(
            "[squint search warning] --min-ka {:.2} dropped all {} input query records because 0 headers carried a `ka=` / `ka:f:` abundance tag; pass --allow-missing-ka or --noncoding to retain queries without `ka` tags.",
            min_ka, seen_headers
        );
    }

    let mut post_patch_s = 0.0f64;
    if need_post_pass {
        // Gate 5: Run-relative expression filter on Tier 1B `RescuedGuideOnly` hits
        apply_relative_ka_filter(&mut retained_hits, &seen_kas, relative_ka_frac);

        // Gate 4: Gap-excluded multi-order phylogenetic placement on surviving Tier 1B `RescuedGuideOnly` hits
        if !phylo_by_gene.is_empty() {
            if let Some(ref exp_ord) = phylo_eff_order {
                apply_phylo_place_filter(&mut retained_hits, &phylo_by_gene, &phylo_tax_map, exp_ord);
            }
        }

        if filter_post_pass {
            if let Some(ref mut ow) = orf_writer {
                for h in &retained_hits {
                    if h.tier.is_clean_rescue() && h.orf.internal_stops == 0 {
                        if let Some(rec) = h.to_orf_fasta_record() {
                            ow.write_all(rec.as_bytes())
                                .map_err(|e| format!("Failed writing ORF FASTA: {e}"))?;
                        }
                    }
                }
            }
        }

        if !defective_seqs.is_empty() {
            let t_patch = std::time::Instant::now();
            let (patched, support_records) =
                if consensus_opts.enabled || out_support_jsonl_path.is_some() {
                    let native_ref_seqs: Option<&[RawSeq]> =
                        if let Some(ref ns) = explicit_native_seqs {
                            Some(ns.as_slice())
                        } else if self_anchor_path.is_some() {
                            Some(self_seqs.as_slice())
                        } else {
                            None
                        };
                    apply_patches_to_targets_consensus_with_native(
                        &defective_seqs,
                        native_ref_seqs,
                        &mut retained_hits,
                        min_margin,
                        &ctx.gc,
                        merge_all_contigs,
                        allow_one_sided_internal,
                        &consensus_opts,
                    )
                } else {
                    (
                        apply_patches_to_targets_full(
                            &defective_seqs,
                            &mut retained_hits,
                            min_margin,
                            &ctx.gc,
                            merge_all_contigs,
                            allow_one_sided_internal,
                        ),
                        Vec::new(),
                    )
                };
            post_patch_s = t_patch.elapsed().as_secs_f64();
            if let Some(ref pp) = out_patched_path {
                let f = File::create(pp).map_err(|e| format!("Failed creating '{pp}': {e}"))?;
                let mut pw = BufWriter::with_capacity(262_144, f);
                for pr in &patched {
                    writeln!(pw, ">{}\n{}", pr.target_id, pr.patched_seq)
                        .map_err(|e| format!("Failed writing patched FASTA: {e}"))?;
                }
                pw.flush().map_err(|e| format!("Flush error: {e}"))?;
            }
            if let Some(ref sp) = out_support_jsonl_path {
                let f = File::create(sp).map_err(|e| format!("Failed creating '{sp}': {e}"))?;
                let mut sw = BufWriter::with_capacity(262_144, f);
                for rec in &support_records {
                    let s = serde_json::to_string(rec)
                        .map_err(|e| format!("Support JSON error: {e}"))?;
                    writeln!(sw, "{s}").map_err(|e| format!("Write support JSONL error: {e}"))?;
                }
                sw.flush().map_err(|e| format!("Flush support JSONL error: {e}"))?;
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
            && out_support_jsonl_path.is_none()
            && out_bubbles_path.is_none()
            && out_fs_path.is_none()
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
            "[squint perf] q_with_chains={} (codon_fast={} hybrid_fall={}) | phase_a_evals={} | phase_b_evals={} | self_anchor=(fast:{} dp:{}) | stage1={:.2}s | phase_a={:.2}s | phase_b={:.2}s | orf_extract={:.2}s | self_anchor={:.2}s | post_patch={:.2}s (sum CPU across threads)",
            ctx.perf.queries_with_chains.load(Relaxed),
            ctx.perf.codon_fast_q.load(Relaxed),
            ctx.perf.hybrid_fall_q.load(Relaxed),
            ctx.perf.phase_a_evals.load(Relaxed),
            ctx.perf.phase_b_evals.load(Relaxed),
            ctx.perf.self_anchor_fast.load(Relaxed),
            ctx.perf.self_anchor_dp.load(Relaxed),
            ctx.perf.stage1_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.phase_a_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.phase_b_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.orf_us.load(Relaxed) as f64 / 1e6,
            ctx.perf.self_anchor_us.load(Relaxed) as f64 / 1e6,
            post_patch_s,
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

    // -------------------------------------------------------------------------
    // Test 12: `verify_self_anchor` Gapless Fast Path vs Indel/Paralog DP Fallback
    // -------------------------------------------------------------------------
    #[test]
    fn test_verify_self_anchor_gapless_fastpath_vs_indel_fallback() {
        let gc = GeneticCode::standard();
        let cds = make_synthetic_cds(12_221, 180, true); // 540 bp

        // (a) 100% identical + 1%-SNP clean hit -> takes gapless fast path
        let (info_exact, had60_exact, used_fast_exact) =
            verify_self_anchor_inner(&cds, &cds, &gc);
        assert!(had60_exact);
        assert!(used_fast_exact);
        assert_eq!(info_exact.compared_nt, 540);
        assert_eq!(info_exact.n_bases_filled, 0);
        assert!((info_exact.identity.unwrap() - 1.0).abs() < 1e-12);

        let mut cds_snp = cds.clone();
        cds_snp[120] = if cds_snp[120] == b'A' { b'G' } else { b'A' };
        cds_snp[360] = if cds_snp[360] == b'C' { b'T' } else { b'C' };
        let (info_snp, had60_snp, used_fast_snp) =
            verify_self_anchor_inner(&cds_snp, &cds, &gc);
        assert!(had60_snp);
        assert!(used_fast_snp);
        assert_eq!(info_snp.compared_nt, 540);
        assert!(info_snp.identity.unwrap() > 0.99);

        // (b) Length-preserving N-gap bridging -> takes gapless fast path with exact `n_bases_filled`
        let mut self_ngap_eq = cds.clone();
        for p in 180..270 {
            self_ngap_eq[p] = b'N';
        }
        let (info_ngap, had60_ngap, used_fast_ngap) =
            verify_self_anchor_inner(&cds, &self_ngap_eq, &gc);
        assert!(had60_ngap);
        assert!(used_fast_ngap);
        assert_eq!(info_ngap.compared_nt, 450);
        assert_eq!(info_ngap.n_bases_filled, 90);
        assert!((info_ngap.identity.unwrap() - 1.0).abs() < 1e-12);

        // (c) 1-bp deletion frameshift OR wrong-size 30-bp N-gap -> falls back to full DNA DP!
        let mut self_fs = cds[..250].to_vec();
        self_fs.extend_from_slice(&cds[251..]);
        let (info_fs, had60_fs, used_fast_fs) = verify_self_anchor_inner(&cds, &self_fs, &gc);
        assert!(had60_fs);
        assert!(!used_fast_fs);
        assert!(info_fs.compared_nt >= 500, "compared={}", info_fs.compared_nt);
        assert!(info_fs.identity.unwrap() > 0.99);

        let mut self_ngap_short = cds[..180].to_vec();
        self_ngap_short.extend_from_slice(&vec![b'N'; 60]); // 60 N replacing 90 bp!
        self_ngap_short.extend_from_slice(&cds[270..]);
        let (info_short_n, had60_sn, used_fast_sn) =
            verify_self_anchor_inner(&cds, &self_ngap_short, &gc);
        assert!(had60_sn);
        assert!(!used_fast_sn);
        assert!(info_short_n.compared_nt >= 420);
        assert!(info_short_n.identity.unwrap() > 0.98);
        assert!(info_short_n.n_bases_filled >= 55);

        // (d) Diverged paralog (~92% identity) -> falls back to DNA DP and yields < 0.97 identity
        let mut paralog = cds.clone();
        for c in (3..177).step_by(4) {
            let alt = flip_synonymous_codon(&paralog[3 * c..3 * c + 3], &gc);
            paralog[3 * c..3 * c + 3].copy_from_slice(&alt);
        }
        let (info_para, had60_para, used_fast_para) =
            verify_self_anchor_inner(&paralog, &cds, &gc);
        assert!(had60_para);
        assert!(!used_fast_para);
        assert!(info_para.identity.unwrap() < 0.97);
    }

    // -------------------------------------------------------------------------
    // Test 13: Empty Absent-CDS (`""`) Target Emits `ADDED_ABSENT_CDS` Cleanly
    // -------------------------------------------------------------------------
    #[test]
    fn test_apply_patches_empty_absent_cds() {
        let gc = GeneticCode::standard();
        let orf = make_synthetic_cds(13_331, 140, true); // 420 bp
        let mut hits = vec![SearchHitRecord {
            query_id: "contig_mxra5".to_string(),
            query_len_nt: orf.len(),
            ka: Some(35.0),
            strand: '+',
            target_id: "MXRA5".to_string(),
            target_len_nt: orf.len(),
            q_window: [0, orf.len()],
            t_span: [0, orf.len()],
            mdl_gain_nats: 250.0,
            homology_posterior: 1.0,
            runner_up: None,
            mdl_margin_nats: 60.0,
            ortho_q: 60,
            est_t_primary: 0.04,
            est_t_syn: Some(0.05),
            orf: OrfExtractionInfo {
                start_nt: 0,
                end_nt: orf.len(),
                len_nt: orf.len(),
                internal_stops: 0,
                seq_nt: String::from_utf8(orf.clone()).unwrap(),
            },
            frameshifts: Vec::new(),
            self_anchor: SelfAnchorInfo {
                compared_nt: 0,
                identity: None,
                n_bases_filled: orf.len(),
                est_t_primary: None,
                frameshift_verdict: None,
            },
            contam_check: ContamCheckInfo {
                tested: false,
                contam_id: None,
                contam_mdl_nats: None,
                contam_est_t_primary: None,
            },
            phylo_check: None,
            tier: RescueTier::RescuedGuideOnly,
            patch_action: None,
        }];
        let patched = apply_patches_to_targets_opts(
            &[RawSeq {
                id: "MXRA5".to_string(),
                raw_bytes: Vec::new(),
            }],
            &mut hits,
            10.0,
            &gc,
            false,
        );
        assert_eq!(patched.len(), 1);
        assert_eq!(patched[0].action, PatchAction::AddedAbsentCds);
        assert_eq!(patched[0].orig_non_n, 0);
        assert_eq!(patched[0].patched_non_n, orf.len());
        assert_eq!(hits[0].patch_action.as_deref(), Some("ADDED_ABSENT_CDS"));
    }

    // -------------------------------------------------------------------------
    // Test 14: Terminal 5' N-Run Preserves Remaining Ns (`FKBP4__HLmarMat1`)
    // -------------------------------------------------------------------------
    #[test]
    fn test_terminal_5p_partial_preserves_remaining_ns() {
        let gc = GeneticCode::standard();
        let true_cds = make_synthetic_cds(14_001, 459, true); // 1377 bp
        assert_eq!(true_cds.len(), 1377);
        // 1014 leading Ns followed by 363 trailing non-N nucleotides
        let mut defective = vec![b'N'; 1014];
        defective.extend_from_slice(&true_cds[1014..]);
        assert_eq!(defective.len(), 1377);

        // Partial contig covers 57 nt upstream of 1014 plus the 363 trailing nt (420 bp total)
        let partial_5p = true_cds[1014 - 57..].to_vec();
        assert_eq!(partial_5p.len(), 420);

        let patch = splice_orf_into_defective_cds(
            "FKBP4__HLmarMat1",
            &defective,
            &partial_5p,
            Some("contig_5p_partial"),
            &gc,
        );
        assert_eq!(patch.action, PatchAction::SplicedNgapInplace);
        assert_eq!(patch.orig_len_nt, 1377);
        assert_eq!(patch.patched_len_nt, 1377);
        assert_eq!(patch.orig_non_n, 363);
        assert_eq!(patch.patched_non_n, 420);
        let p_bytes = patch.patched_seq.as_bytes();
        assert!(p_bytes[..957].iter().all(|&b| b == b'N'));
        assert_eq!(&p_bytes[957..], &true_cds[957..]);
    }

    // -------------------------------------------------------------------------
    // Test 15: Terminal 3' N-Run Preserves Remaining Ns (`FKBP4__HLneoLep1`)
    // -------------------------------------------------------------------------
    #[test]
    fn test_terminal_3p_partial_preserves_remaining_ns() {
        let gc = GeneticCode::standard();
        let true_cds = make_synthetic_cds(15_001, 458, true); // 1374 bp
        assert_eq!(true_cds.len(), 1374);
        // 669 leading non-N nucleotides + 705 trailing Ns
        let mut defective = true_cds[..669].to_vec();
        defective.extend_from_slice(&vec![b'N'; 705]);
        assert_eq!(defective.len(), 1374);

        // Partial contig extends +390 nt into the 3' N-run (overlapping 273 nt of left flank = 663 bp total)
        let partial_3p = true_cds[669 - 273..669 + 390].to_vec();
        assert_eq!(partial_3p.len(), 663);

        let patch = splice_orf_into_defective_cds(
            "FKBP4__HLneoLep1",
            &defective,
            &partial_3p,
            Some("contig_3p_partial"),
            &gc,
        );
        assert_eq!(patch.action, PatchAction::SplicedNgapInplace);
        assert_eq!(patch.orig_len_nt, 1374);
        assert_eq!(patch.patched_len_nt, 1374);
        assert_eq!(patch.orig_non_n, 669);
        assert_eq!(patch.patched_non_n, 669 + 390);
        let p_bytes = patch.patched_seq.as_bytes();
        assert_eq!(&p_bytes[..669 + 390], &true_cds[..669 + 390]);
        assert!(p_bytes[669 + 390..].iter().all(|&b| b == b'N'));
    }

    // -------------------------------------------------------------------------
    // Test 16: `--merge-all-contigs` Tiles Both 5' and 3' Partials Without Shrinkage
    // -------------------------------------------------------------------------
    #[test]
    fn test_merge_all_contigs_tiles_5p_and_3p_without_truncation() {
        let gc = GeneticCode::standard();
        let true_cds = make_synthetic_cds(16_001, 300, true); // 900 bp
        // 150 leading Ns + 300 middle ACGT + 150 trailing Ns (+ keep 300..750 ACGT = 900 bp)
        let mut defective = vec![b'N'; 150];
        defective.extend_from_slice(&true_cds[150..750]);
        defective.extend_from_slice(&vec![b'N'; 150]);
        assert_eq!(defective.len(), 900);

        let mk_hit = |qid: &str, seg: &[u8]| SearchHitRecord {
            query_id: qid.to_string(),
            query_len_nt: seg.len(),
            ka: Some(30.0),
            strand: '+',
            target_id: "TILE_GENE".to_string(),
            target_len_nt: true_cds.len(),
            q_window: [0, seg.len()],
            t_span: [0, seg.len()],
            mdl_gain_nats: 220.0,
            homology_posterior: 1.0,
            runner_up: None,
            mdl_margin_nats: 50.0,
            ortho_q: 60,
            est_t_primary: 0.01,
            est_t_syn: Some(0.01),
            orf: OrfExtractionInfo {
                start_nt: 0,
                end_nt: seg.len(),
                len_nt: seg.len(),
                internal_stops: 0,
                seq_nt: String::from_utf8(seg.to_vec()).unwrap(),
            },
            frameshifts: Vec::new(),
            self_anchor: SelfAnchorInfo {
                compared_nt: 150,
                identity: Some(1.0),
                n_bases_filled: 90,
                est_t_primary: Some(0.002),
                frameshift_verdict: None,
            },
            contam_check: ContamCheckInfo {
                tested: false,
                contam_id: None,
                contam_mdl_nats: None,
                contam_est_t_primary: None,
            },
            phylo_check: None,
            tier: RescueTier::RescuedAnchored,
            patch_action: None,
        };
        // Contig 1 fills 90 nt into 5' pad; Contig 2 fills 90 nt into 3' pad
        let mut hits = vec![
            mk_hit("c_5p", &true_cds[60..360]),
            mk_hit("c_3p", &true_cds[540..840]),
        ];
        let patched = apply_patches_to_targets_full(
            &[RawSeq {
                id: "TILE_GENE".to_string(),
                raw_bytes: defective,
            }],
            &mut hits,
            10.0,
            &gc,
            true,
            false,
        );
        assert_eq!(patched[0].orig_len_nt, 900);
        assert_eq!(patched[0].patched_len_nt, 900);
        assert_eq!(patched[0].orig_non_n, 600);
        assert_eq!(patched[0].patched_non_n, 780);
        let p_bytes = patched[0].patched_seq.as_bytes();
        assert!(p_bytes[..60].iter().all(|&b| b == b'N'));
        assert_eq!(&p_bytes[60..840], &true_cds[60..840]);
        assert!(p_bytes[840..].iter().all(|&b| b == b'N'));
    }

    // -------------------------------------------------------------------------
    // Test 17: One-Sided Internal Fill Rejects Tandem Collagen-Like Repeat Drift
    // -------------------------------------------------------------------------
    #[test]
    fn test_one_sided_internal_rejects_tandem_repeat() {
        let gc = GeneticCode::standard();
        let mut target = make_synthetic_cds(17_001, 100, false); // 300 bp non-repeat 5' prefix
        // 30 copies of (GGT CCT CCA) = 270 bp Gly-Pro-Pro collagen repeat + 150 bp unique 3' suffix
        for _ in 0..30 {
            target.extend_from_slice(b"GGTCCTCCA");
        }
        target.extend_from_slice(&make_synthetic_cds(17_002, 50, true));
        assert_eq!(target.len(), 720);

        // Mask internal 180-bp repeat block [330..510]
        let mut defective = target.clone();
        for p in 330..510 {
            defective[p] = b'N';
        }
        // Contig overlaps only left side [240..420] with a shifted/corrupted repeat tail
        let mut shifted_contig = target[240..330].to_vec();
        for _ in 0..10 {
            shifted_contig.extend_from_slice(b"GGTCCACCA"); // mismatched tandem repeat unit
        }

        // Rejected under default (`allow_one_sided_internal = false`)
        let patch_def = splice_orf_into_defective_cds_opts(
            "COL26A1_LIKE",
            &defective,
            &shifted_contig,
            Some("c_col"),
            &gc,
            false,
        );
        assert_eq!(patch_def.action, PatchAction::SkippedNoGain);

        // ALSO rejected when hardened `allow_one_sided_internal = true`!
        let patch_hard = splice_orf_into_defective_cds_opts(
            "COL26A1_LIKE",
            &defective,
            &shifted_contig,
            Some("c_col"),
            &gc,
            true,
        );
        assert_eq!(patch_hard.action, PatchAction::SkippedNoGain);
    }

    // -------------------------------------------------------------------------
    // Test 18: `--contam-db` Rejects Outgroup-Guide == Contaminant (`YY1AP1__HLeleMax2`)
    // -------------------------------------------------------------------------
    #[test]
    fn test_contam_db_rejects_when_guide_equals_contaminant() {
        let hg38_cds = make_synthetic_cds(18_001, 200, true); // 600 bp human-specific gene
        let idx = SquintIndex::build(
            &[RawSeq {
                id: "YY1AP1__HLeleMax2".to_string(),
                raw_bytes: hg38_cds.clone(),
            }],
            IndexOptions::default(),
        );
        let aux = SearchAuxDbs::from_raw_fastas(
            &[], // absent in HLeleMax2 self genomic projection
            &[RawSeq {
                id: "YY1AP1__HLeleMax2::hg38".to_string(),
                raw_bytes: hg38_cds.clone(),
            }],
            false,
        );
        let ctx = SearchContext::new(&idx, SearchOptions::default(), &aux);
        let hits = ctx.search_one_query(&QueryRecord {
            id: "human_leak_read".to_string(),
            ka: Some(40.0),
            raw_bytes: hg38_cds.clone(),
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tier, RescueTier::ContamRejected);

        // When explicitly allowed for hominid targets (`allow_contam_species = {"hg38"}`), it stays rescued!
        let mut aux_human = aux;
        aux_human.allow_contam_species.insert("hg38".to_string());
        let ctx_human = SearchContext::new(&idx, SearchOptions::default(), &aux_human);
        let hits_h = ctx_human.search_one_query(&QueryRecord {
            id: "genuine_human_read".to_string(),
            ka: Some(40.0),
            raw_bytes: hg38_cds,
        });
        assert_eq!(hits_h.len(), 1);
        assert_eq!(hits_h[0].tier, RescueTier::RescuedGuideOnly);
    }

    // -------------------------------------------------------------------------
    // Test 19: `--clade-presence-min` Rejects Unanchored Absent Gene, Keeps Anchored
    // -------------------------------------------------------------------------
    #[test]
    fn test_clade_presence_min_rejects_clade_absent_guide_only() {
        let gene_cds = make_synthetic_cds(19_001, 180, true); // 540 bp
        let idx = SquintIndex::build(
            &[RawSeq {
                id: "PRIMATE_ONLY".to_string(),
                raw_bytes: gene_cds.clone(),
            }],
            IndexOptions::default(),
        );

        let cp_map = parse_clade_presence_tsv_str(
            "logical_gene_id\tintact_in_order\tintact_in_clade\nPRIMATE_ONLY\t0\t0\n",
        )
        .unwrap();

        // Unanchored (`self_anchors` empty): rejected as `CladeAbsentRejected`
        let mut aux_unanchored = SearchAuxDbs::empty();
        aux_unanchored.clade_presence = cp_map.clone();
        let ctx_un = SearchContext::new(
            &idx,
            SearchOptions {
                clade_presence_min: 1,
                ..SearchOptions::default()
            },
            &aux_unanchored,
        );
        let hits_un = ctx_un.search_one_query(&QueryRecord {
            id: "q_unanchored".to_string(),
            ka: Some(25.0),
            raw_bytes: gene_cds.clone(),
        });
        assert_eq!(hits_un.len(), 1);
        assert_eq!(hits_un[0].tier, RescueTier::CladeAbsentRejected);

        // Anchored (`self_anchors` has 50% intact fragment): exempt and stays `RescuedAnchored`!
        let mut self_frag = gene_cds[..270].to_vec();
        self_frag.extend_from_slice(&vec![b'N'; 270]);
        let mut aux_anch = SearchAuxDbs::from_raw_fastas(
            &[RawSeq {
                id: "PRIMATE_ONLY".to_string(),
                raw_bytes: self_frag,
            }],
            &[],
            false,
        );
        aux_anch.clade_presence = cp_map;
        let ctx_an = SearchContext::new(
            &idx,
            SearchOptions {
                clade_presence_min: 1,
                ..SearchOptions::default()
            },
            &aux_anch,
        );
        let hits_an = ctx_an.search_one_query(&QueryRecord {
            id: "q_anchored".to_string(),
            ka: Some(25.0),
            raw_bytes: gene_cds,
        });
        assert_eq!(hits_an.len(), 1);
        assert_eq!(hits_an[0].tier, RescueTier::RescuedAnchored);
    }

    // -------------------------------------------------------------------------
    // Test 20: Gate 1 `squint fingerprint` Two-Index Winner & Target Sentinels
    // -------------------------------------------------------------------------
    #[test]
    fn test_fingerprint_two_index_verdicts_and_target_sentinels() {
        let gc = GeneticCode::standard();
        let camel_s1 = make_synthetic_cds(20_001, 150, true); // 450 bp native alpaca-like sentinel
        // Diverged Cetacean/Pig panel sentinels (~92% nt from camel_s1)
        let mut cetacean_s1 = camel_s1.clone();
        for c in (2..148).step_by(4) {
            let alt = flip_synonymous_codon(&cetacean_s1[3 * c..3 * c + 3], &gc);
            cetacean_s1[3 * c..3 * c + 3].copy_from_slice(&alt);
        }
        let pig_s2 = make_synthetic_cds(20_002, 150, true); // foreign Laurasiatheria contam

        let mut main_idx = SquintIndex::build(
            &[
                RawSeq {
                    id: "SENT1::HLturTru5".to_string(),
                    raw_bytes: cetacean_s1,
                },
                RawSeq {
                    id: "SENT2::susScr11".to_string(),
                    raw_bytes: pig_s2.clone(),
                },
            ],
            IndexOptions {
                mode: SeqMode::Hybrid,
                seed_mode: SeedMode::Nt,
                ..IndexOptions::default()
            },
        );
        for t in &mut main_idx.targets {
            t.logical_gene_id = t.target_id.clone();
        }
        let mut target_idx = SquintIndex::build(
            &[RawSeq {
                id: "SENT1::HLvicPac4".to_string(),
                raw_bytes: camel_s1.clone(),
            }],
            main_idx.opts.clone(),
        );
        for t in &mut target_idx.targets {
            t.logical_gene_id = t.target_id.clone();
        }

        let tax_map = parse_taxonomy_tsv_str(
            "asm\torder\nHLvicPac4\tArtiodactyla\nHLturTru5\tCetacea\nsusScr11\tSuiformes\n",
        )
        .unwrap();
        let s_opts = SearchOptions {
            mode: Some(SeqMode::Hybrid),
            seed_mode: SeedMode::Nt,
            min_ka: 5.0,
            min_len: 120,
            min_mdl: 25.0,
            min_margin: 0.0,
            top_k: 4,
            ..SearchOptions::default()
        };
        let aux = SearchAuxDbs::empty();
        let main_ctx = SearchContext::new(&main_idx, s_opts.clone(), &aux);
        let tgt_ctx = SearchContext::new(&target_idx, s_opts, &aux);

        // 1. Clean native read binds strictly to `--target-sentinels` HLvicPac4 -> PASS
        let q_clean = vec![QueryRecord {
            id: "alpaca_read_1".to_string(),
            ka: Some(30.0),
            raw_bytes: camel_s1.clone(),
        }];
        let rep_pass = evaluate_fingerprint_queries(
            &main_ctx,
            Some(&tgt_ctx),
            &q_clean,
            "HLvicPac4",
            "Artiodactyla",
            &tax_map,
            50.0,
            10.0,
            20,
            0.025,
            1,
            1,
            0.03,
            0.01,
        );
        assert_eq!(rep_pass.verdict, "PASS");
        assert_eq!(rep_pass.target_tight_hits, 1);
        assert_eq!(rep_pass.foreign_order_tight_hits, 0);

        // 2. Native + foreign read -> QUARANTINE_CONTAMINATED
        let q_mix = vec![
            QueryRecord {
                id: "alpaca_read_1".to_string(),
                ka: Some(30.0),
                raw_bytes: camel_s1,
            },
            QueryRecord {
                id: "pig_contam_read".to_string(),
                ka: Some(30.0),
                raw_bytes: pig_s2,
            },
        ];
        let rep_contam = evaluate_fingerprint_queries(
            &main_ctx,
            Some(&tgt_ctx),
            &q_mix,
            "HLvicPac4",
            "Artiodactyla",
            &tax_map,
            50.0,
            10.0,
            20,
            0.025,
            1,
            1,
            0.03,
            0.01,
        );
        assert_eq!(rep_contam.verdict, "QUARANTINE_CONTAMINATED");
        assert_eq!(rep_contam.top_foreign_species.as_deref(), Some("susScr11"));
    }

    // -------------------------------------------------------------------------
    // Test 21: Gate 4 `--phylo-place` Rejects Foreign Leak, Preserves Conserved Tie
    // -------------------------------------------------------------------------
    #[test]
    fn test_phylo_place_rejects_foreign_and_preserves_ultraconserved_tie() {
        let gc = GeneticCode::standard();
        let human_seq = make_synthetic_cds(21_001, 150, true); // 450 bp
        // In-order elephant homolog (~88% nt)
        let mut ele_seq = human_seq.clone();
        for c in (2..148).step_by(3) {
            let alt = flip_synonymous_codon(&ele_seq[3 * c..3 * c + 3], &gc);
            ele_seq[3 * c..3 * c + 3].copy_from_slice(&alt);
        }
        // Foreign leak hit: matches human_seq 100% while in-order elephant is 88%
        let ultra_conserved = make_synthetic_cds(21_002, 150, true); // 100% identical across orders

        let mut phylo_by_gene: HashMap<String, Vec<(String, Vec<u8>)>> = HashMap::new();
        phylo_by_gene.insert(
            "GENE_LEAK".to_string(),
            vec![
                ("hg38".to_string(), human_seq.clone()),
                ("HLloxAfr5A".to_string(), ele_seq),
            ],
        );
        phylo_by_gene.insert(
            "HISTONE_ULTRA".to_string(),
            vec![
                ("hg38".to_string(), ultra_conserved.clone()),
                ("HLloxAfr5A".to_string(), ultra_conserved.clone()),
            ],
        );
        let tax_map =
            parse_taxonomy_tsv_str("asm\torder\nhg38\tPrimates\nHLloxAfr5A\tProboscidea\n")
                .unwrap();

        let mk_rec = |gid: &str, orf: &[u8]| SearchHitRecord {
            query_id: format!("q_{gid}"),
            query_len_nt: orf.len(),
            ka: Some(30.0),
            strand: '+',
            target_id: gid.to_string(),
            target_len_nt: orf.len(),
            q_window: [0, orf.len()],
            t_span: [0, orf.len()],
            mdl_gain_nats: 250.0,
            homology_posterior: 1.0,
            runner_up: None,
            mdl_margin_nats: 60.0,
            ortho_q: 60,
            est_t_primary: 0.01,
            est_t_syn: Some(0.01),
            orf: OrfExtractionInfo {
                start_nt: 0,
                end_nt: orf.len(),
                len_nt: orf.len(),
                internal_stops: 0,
                seq_nt: String::from_utf8(orf.to_vec()).unwrap(),
            },
            frameshifts: Vec::new(),
            self_anchor: SelfAnchorInfo {
                compared_nt: 0,
                identity: None,
                n_bases_filled: orf.len(),
                est_t_primary: None,
                frameshift_verdict: None,
            },
            contam_check: ContamCheckInfo {
                tested: false,
                contam_id: None,
                contam_mdl_nats: None,
                contam_est_t_primary: None,
            },
            phylo_check: None,
            tier: RescueTier::RescuedGuideOnly,
            patch_action: None,
        };
        let mut hits = vec![
            mk_rec("GENE_LEAK", &human_seq),
            mk_rec("HISTONE_ULTRA", &ultra_conserved),
        ];
        apply_phylo_place_filter(&mut hits, &phylo_by_gene, &tax_map, "Proboscidea");
        assert_eq!(hits[0].tier, RescueTier::PhyloRejected);
        assert!(hits[0].phylo_check.as_ref().unwrap().placed_foreign);
        assert_eq!(hits[1].tier, RescueTier::RescuedGuideOnly);
        assert!(!hits[1].phylo_check.as_ref().unwrap().placed_foreign);
    }

    // -------------------------------------------------------------------------
    // Test 22: Gate 5 `--relative-ka-frac` Filters Low-Expression Guide-Only Leaks
    // -------------------------------------------------------------------------
    #[test]
    fn test_relative_ka_frac_downgrades_low_expression_guide_only() {
        let orf = make_synthetic_cds(22_001, 100, true);
        let mk = |gid: &str, ka: f64, tier: RescueTier| SearchHitRecord {
            query_id: gid.to_string(),
            query_len_nt: orf.len(),
            ka: Some(ka),
            strand: '+',
            target_id: gid.to_string(),
            target_len_nt: orf.len(),
            q_window: [0, orf.len()],
            t_span: [0, orf.len()],
            mdl_gain_nats: 200.0,
            homology_posterior: 1.0,
            runner_up: None,
            mdl_margin_nats: 40.0,
            ortho_q: 60,
            est_t_primary: 0.02,
            est_t_syn: Some(0.02),
            orf: OrfExtractionInfo {
                start_nt: 0,
                end_nt: orf.len(),
                len_nt: orf.len(),
                internal_stops: 0,
                seq_nt: String::from_utf8(orf.clone()).unwrap(),
            },
            frameshifts: Vec::new(),
            self_anchor: SelfAnchorInfo {
                compared_nt: 0,
                identity: None,
                n_bases_filled: 0,
                est_t_primary: None,
                frameshift_verdict: None,
            },
            contam_check: ContamCheckInfo {
                tested: false,
                contam_id: None,
                contam_mdl_nats: None,
                contam_est_t_primary: None,
            },
            phylo_check: None,
            tier,
            patch_action: None,
        };
        // Median ka = 100.0; floor with frac 0.02 = 2.0
        let seen_kas = vec![80.0f32, 100.0, 120.0];
        let mut hits = vec![
            mk("GUIDE_LOW", 1.2, RescueTier::RescuedGuideOnly),
            mk("GUIDE_OK", 15.0, RescueTier::RescuedGuideOnly),
            mk("ANCHORED_LOW", 1.2, RescueTier::RescuedAnchored),
        ];
        apply_relative_ka_filter(&mut hits, &seen_kas, 0.02);
        assert_eq!(hits[0].tier, RescueTier::LowExpressionRejected);
        assert_eq!(hits[1].tier, RescueTier::RescuedGuideOnly);
        assert_eq!(hits[2].tier, RescueTier::RescuedAnchored);
    }

    // -------------------------------------------------------------------------
    // Test 23: Adjacent N-Runs + Downstream Variable-Length Shrink (No Panic)
    // -------------------------------------------------------------------------
    #[test]
    fn test_adjacent_nruns_variable_length_shrink_no_panic() {
        let gc = GeneticCode::standard();
        let prefix = make_synthetic_cds(23_001, 133, false); // 399 bp
        let bridge = make_synthetic_cds(23_002, 5, false); // 15 bp -> weak/single anchor
        let mid_ins = make_synthetic_cds(23_003, 10, false); // 30 bp replacing 150-bp placeholder (-120 bp shrink!)
        let suffix = make_synthetic_cds(23_004, 22, true); // 66 bp

        // `orig`: 399 prefix + 90 N ([399..489)) + 15 bridge ([489..504)) + 150 N ([504..654)) + 66 suffix = 720 bp
        let mut defective = prefix.clone();
        defective.extend_from_slice(&vec![b'N'; 90]);
        defective.extend_from_slice(&bridge);
        defective.extend_from_slice(&vec![b'N'; 150]);
        defective.extend_from_slice(&suffix);
        assert_eq!(defective.len(), 720);

        // `orf`: replaces [504..654) (150 bp) with 30-bp `mid_ins` (-120 bp), shrinking `patched.len()` to 600 < 654!
        let mut orf = prefix.clone();
        orf.extend_from_slice(&make_synthetic_cds(23_005, 30, false));
        orf.extend_from_slice(&bridge);
        orf.extend_from_slice(&mid_ins);
        orf.extend_from_slice(&suffix);
        assert_eq!(orf.len(), 600);

        for allow_one in [false, true] {
            let patch = splice_orf_into_defective_cds_opts(
                "HLcavPor4_SHRINK",
                &defective,
                &orf,
                Some("c_shrink"),
                &gc,
                allow_one,
            );
            assert_eq!(patch.action, PatchAction::SplicedNgapInplace);
            assert_eq!(patch.patched_len_nt % 3, 0);
            assert_eq!(patch.internal_stops, 0);
            assert!(patch.patched_non_n > patch.orig_non_n);
            assert!(patch.patched_len_nt <= 600);
        }
    }

    // -------------------------------------------------------------------------
    // Test 24: Adjacent N-Runs + Downstream Variable-Length Growth (No Shift)
    // -------------------------------------------------------------------------
    #[test]
    fn test_adjacent_nruns_variable_length_grow_no_coord_shift() {
        let gc = GeneticCode::standard();
        let prefix = make_synthetic_cds(24_001, 133, false); // 399 bp
        let bridge = make_synthetic_cds(24_002, 5, false); // 15 bp ([489..504))
        let mid_grow = make_synthetic_cds(24_003, 60, false); // 180 bp replacing 150-bp placeholder (+30 bp growth!)
        let suffix = make_synthetic_cds(24_004, 22, true); // 66 bp

        // `orig`: 399 prefix + 90 N ([399..489)) + 15 bridge ([489..504)) + 150 N ([504..654)) + 66 suffix = 720 bp
        let mut defective = prefix.clone();
        defective.extend_from_slice(&vec![b'N'; 90]);
        defective.extend_from_slice(&bridge);
        defective.extend_from_slice(&vec![b'N'; 150]);
        defective.extend_from_slice(&suffix);
        assert_eq!(defective.len(), 720);

        let mut expected_downstream = bridge.clone();
        expected_downstream.extend_from_slice(&mid_grow);
        expected_downstream.extend_from_slice(&suffix);

        // `orf`: keep upstream `[399..489)` diverged/unresolvable or mismatched so ONLY `[504..654)` grows;
        // verify the upstream iteration NEVER crosses `right_bound` into `[504..)`!
        let mut orf = make_synthetic_cds(24_005, 163, false); // unrelated 5' prefix
        orf.extend_from_slice(&bridge);
        orf.extend_from_slice(&mid_grow);
        orf.extend_from_slice(&suffix);
        assert_eq!(orf.len(), 489 + 15 + 180 + 66);

        let patch = splice_orf_into_defective_cds_opts(
            "GROW_EXON_TEST",
            &defective,
            &orf,
            Some("c_grow"),
            &gc,
            false,
        );
        assert_eq!(patch.action, PatchAction::SplicedNgapInplace);
        assert_eq!(patch.patched_len_nt, 750);
        assert_eq!(patch.internal_stops, 0);
        let p_bytes = patch.patched_seq.as_bytes();
        // Upstream prefix and [399..489) remain intact without shifted slicing across `right_bound`
        assert_eq!(&p_bytes[..399], prefix.as_slice());
        assert!(p_bytes[399..489].iter().all(|&b| b == b'N'));
        // Downstream spliced exon + 3' suffix matches expected sequence byte-for-byte
        assert_eq!(&p_bytes[489..], expected_downstream.as_slice());
    }

    // -------------------------------------------------------------------------
    // Test 25 (v0.2.3): Minus-Strand Polarity Symmetry & Genomic-Target Splicing
    // -------------------------------------------------------------------------
    #[test]
    fn test_v023_minus_strand_and_genomic_target_splicing() {
        let gc = GeneticCode::standard();
        // Build a 120-codon (360 bp) clean 5'->3' sense CDS split into two 180-bp exons
        let full_cds = make_synthetic_cds(25_001, 120, true); // 360 bp
        let exon1 = &full_cds[..180];
        let exon2 = &full_cds[180..];
        // Construct a canonical GT..AG intron (180 bp) containing in-frame stop codons
        let mut intron = b"GTAAGT".to_vec();
        intron.extend_from_slice(b"TAATAGTGA"); // stops inside intron
        intron.extend_from_slice(&make_random_nt(25_002, 159, [26, 24, 24, 26]));
        intron.extend_from_slice(b"TTGCAG");
        assert_eq!(intron.len(), 180);

        let flank_l = make_random_nt(25_003, 97, [25, 25, 25, 25]); // non-mod-3!
        let flank_r = make_random_nt(25_004, 110, [25, 25, 25, 25]);
        let mut genomic_plus = Vec::new();
        genomic_plus.extend_from_slice(&flank_l);
        genomic_plus.extend_from_slice(exon1);
        genomic_plus.extend_from_slice(&intron);
        genomic_plus.extend_from_slice(exon2);
        genomic_plus.extend_from_slice(&flank_r);
        let genomic_minus = reverse_complement_nt(&genomic_plus);

        // Diverged synonymous CDS query (to force aa6 seeding as well as Hybrid splicing!)
        let mut query_cds = full_cds.clone();
        for c in (2..118).step_by(3) {
            let alt = flip_synonymous_codon(&query_cds[3 * c..3 * c + 3], &gc);
            query_cds[3 * c..3 * c + 3].copy_from_slice(&alt);
        }

        // Test BOTH `+` and `-` genomic targets under `--seed-mode aa6` (and `both`)
        for (label, t_seq, expected_strand) in [
            ("GENOMIC_PLUS", genomic_plus.clone(), '+'),
            ("GENOMIC_MINUS", genomic_minus.clone(), '-'),
        ] {
            let idx = SquintIndex::build(
                &[
                    RawSeq {
                        id: label.to_string(),
                        raw_bytes: t_seq.clone(),
                    },
                    RawSeq {
                        id: "DECOY_GENOMIC".to_string(),
                        raw_bytes: make_random_nt(25_099, 800, [25, 25, 25, 25]),
                    },
                ],
                IndexOptions {
                    mode: SeqMode::Hybrid,
                    seed_mode: SeedMode::Both,
                    ..IndexOptions::default()
                },
            );
            assert!(
                idx.has_rev_aa_seeds(),
                "Expected 6-frame minus-strand seeds on genomic target"
            );
            let aux = SearchAuxDbs::empty();
            for sm in [SeedMode::Aa6, SeedMode::Both] {
                let ctx = SearchContext::new(
                    &idx,
                    SearchOptions {
                        mode: Some(SeqMode::Hybrid),
                        seed_mode: sm,
                        ..SearchOptions::default()
                    },
                    &aux,
                );
                let hits = ctx.search_one_query(&QueryRecord {
                    id: "sense_cds_query".to_string(),
                    ka: Some(30.0),
                    raw_bytes: query_cds.clone(),
                });
                assert_eq!(hits.len(), 1, "Failed {label} with {sm:?}");
                let h = &hits[0];
                assert_eq!(h.target_id, label);
                assert_eq!(h.strand, expected_strand);
                assert_eq!(h.orf.internal_stops, 0, "Expected 0 stops after splicing {label}");
                assert_ne!(h.tier, RescueTier::InternalStopRejected);
                assert!(h.mdl_gain_nats > 80.0, "mdl={}", h.mdl_gain_nats);
                assert!(h.orf.len_nt >= 300, "orf_len={}", h.orf.len_nt);
                assert!(h.t_span[0] < h.t_span[1] && h.t_span[1] <= t_seq.len());
                assert!(h.q_window[0] < h.q_window[1] && h.q_window[1] <= query_cds.len());
            }
        }

        // Also verify intronless minus-strand genomic target in `SeqMode::Codon` succeeds with 0 stops
        let mut intronless_genomic = make_random_nt(25_101, 61, [25, 25, 25, 25]);
        intronless_genomic.extend_from_slice(&full_cds);
        intronless_genomic.extend_from_slice(&make_random_nt(25_102, 73, [25, 25, 25, 25]));
        let intronless_rc = reverse_complement_nt(&intronless_genomic);
        let idx_cod = SquintIndex::build(
            &[RawSeq {
                id: "MINUS_INTRONLESS_GENOMIC".to_string(),
                raw_bytes: intronless_rc,
            }],
            IndexOptions {
                mode: SeqMode::Codon,
                seed_mode: SeedMode::Both,
                ..IndexOptions::default()
            },
        );
        let aux = SearchAuxDbs::empty();
        let ctx_cod = SearchContext::new(
            &idx_cod,
            SearchOptions {
                mode: Some(SeqMode::Codon),
                seed_mode: SeedMode::Aa6,
                ..SearchOptions::default()
            },
            &aux,
        );
        let hits_cod = ctx_cod.search_one_query(&QueryRecord {
            id: "sense_cds_q".to_string(),
            ka: None,
            raw_bytes: full_cds.clone(),
        });
        assert_eq!(hits_cod.len(), 1);
        assert_eq!(hits_cod[0].strand, '-');
        assert_eq!(hits_cod[0].orf.internal_stops, 0);
        assert_eq!(hits_cod[0].orf.seq_nt.as_bytes(), full_cds.as_slice());
    }

    // -------------------------------------------------------------------------
    // Test 26 (v0.2.3): 6-Frame Protein x Nucleotide Search & Alphabet Mismatch Guard
    // -------------------------------------------------------------------------
    #[test]
    fn test_v023_protein_target_x_nucleotide_query_6frame_and_mismatch_guard() {
        let gc = GeneticCode::standard();
        let cds = make_synthetic_cds(26_001, 140, false); // 420 bp = 140 aa
        let aa_idx = translate_frame_aa(&cds, 0, &gc);
        let prot_seq: Vec<u8> = aa_idx
            .iter()
            .map(|&a| crate::alphabet::AA_CHARS[a as usize])
            .collect();
        let mut decoy_prot = Vec::with_capacity(140);
        let decoy_aa = translate_frame_aa(&make_synthetic_cds(26_002, 140, false), 0, &gc);
        for &a in &decoy_aa {
            decoy_prot.push(crate::alphabet::AA_CHARS[a as usize]);
        }

        let p_idx = SquintIndex::build(
            &[
                RawSeq {
                    id: "TARGET_PROT".to_string(),
                    raw_bytes: prot_seq,
                },
                RawSeq {
                    id: "DECOY_PROT".to_string(),
                    raw_bytes: decoy_prot,
                },
            ],
            IndexOptions {
                mode: SeqMode::Protein,
                seed_mode: SeedMode::Aa6,
                ..IndexOptions::default()
            },
        );
        let aux = SearchAuxDbs::empty();

        // Embed CDS in 5'/3' UTRs (100 bp each), test BOTH `+` and `-` strand and `U` RNA normalization
        let mut nt_contig = make_random_nt(26_003, 100, [25, 25, 25, 25]);
        nt_contig.extend_from_slice(&cds);
        nt_contig.extend_from_slice(&make_random_nt(26_004, 100, [25, 25, 25, 25]));
        let nt_rc = reverse_complement_nt(&nt_contig);
        let rna_contig: Vec<u8> = nt_contig
            .iter()
            .map(|&b| if b == b'T' { b'U' } else { b })
            .collect();

        // Test StreamingFastaBatchReader retains U and * when is_protein=true
        let fasta_in = format!(
            ">rna_q\n{}\n>rc_q\n{}\n",
            String::from_utf8_lossy(&rna_contig),
            String::from_utf8_lossy(&nt_rc)
        );
        let mut sr = StreamingFastaBatchReader::new(Cursor::new(fasta_in.as_bytes()), 0.0, 0, true);
        let parsed_qs = sr.next_batch(10).unwrap();
        assert_eq!(parsed_qs.len(), 2);
        assert!(parsed_qs[0].raw_bytes.contains(&b'U'));
        assert!(is_nucleotide_query_bytes(&parsed_qs[0].raw_bytes));
        assert!(is_nucleotide_query_bytes(&parsed_qs[1].raw_bytes));
        // Short peptide < 45 aa containing only A/C/G/T must NOT be classified as nucleotide!
        assert!(!is_nucleotide_query_bytes(b"ACGTACGTACGTACGT"));

        for q_mode in [None, Some(SeqMode::Protein), Some(SeqMode::Hybrid)] {
            let ctx = SearchContext::new(
                &p_idx,
                SearchOptions {
                    mode: q_mode,
                    ..SearchOptions::default()
                },
                &aux,
            );
            let h_plus = ctx.search_one_query(&parsed_qs[0]);
            assert_eq!(h_plus.len(), 1, "Expected 1 hit on + RNA contig ({q_mode:?})");
            assert_eq!(h_plus[0].target_id, "TARGET_PROT");
            assert_eq!(h_plus[0].strand, '+');
            assert_eq!(h_plus[0].q_window, [100, 520]);
            assert_eq!(h_plus[0].t_span, [0, 140]);
            assert_eq!(h_plus[0].orf.internal_stops, 0);
            assert_eq!(h_plus[0].orf.seq_nt.as_bytes(), cds.as_slice());

            let h_minus = ctx.search_one_query(&parsed_qs[1]);
            assert_eq!(h_minus.len(), 1, "Expected 1 hit on - DNA contig ({q_mode:?})");
            assert_eq!(h_minus[0].target_id, "TARGET_PROT");
            assert_eq!(h_minus[0].strand, '-');
            assert_eq!(h_minus[0].q_window, [100, 520]);
            assert_eq!(h_minus[0].t_span, [0, 140]);
            assert_eq!(h_minus[0].orf.internal_stops, 0);
            assert_eq!(h_minus[0].orf.seq_nt.as_bytes(), cds.as_slice());
        }

        // Internal stop inside aligned span is accurately counted while still aligning cleanly!
        let mut stop_cds = cds.clone();
        stop_cds[3 * 70..3 * 70 + 3].copy_from_slice(b"TAA");
        let ctx = SearchContext::new(&p_idx, SearchOptions::default(), &aux);
        let h_stop = ctx.search_one_query(&QueryRecord {
            id: "stop_nt".to_string(),
            ka: None,
            raw_bytes: stop_cds,
        });
        assert_eq!(h_stop.len(), 1);
        assert_eq!(h_stop[0].orf.internal_stops, 1);

        // Alphabet mismatch guard: protein queries against nucleotide index trigger explicit error in reader
        let prot_fasta = ">prot_q\nMDEFGHIKLMNPQRSTVWYMDEFGHIKLMNPQRSTVWY\n";
        let mut bad_reader =
            StreamingFastaBatchReader::new(Cursor::new(prot_fasta.as_bytes()), 0.0, 0, false)
                .with_prot_mismatch_guard(true);
        let err = bad_reader.next_batch(10).unwrap_err();
        assert!(err.contains("Alphabet mismatch"), "got: {err}");
    }

    // -------------------------------------------------------------------------
    // Test 27 (v0.2.3): `.fa.gz` & Symlinked `.fa.zst` Streaming + `read_fasta_text_auto`
    // -------------------------------------------------------------------------
    #[test]
    fn test_v023_gzip_and_symlinked_zstd_streaming() {
        let tmp_dir = std::env::temp_dir().join(format!("squint_v023_comp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let cds = make_synthetic_cds(27_001, 100, true);
        let fa_text = format!(">G1\n{}\n", String::from_utf8_lossy(&cds));
        let plain_fa = tmp_dir.join("seqs.fa");
        fs::write(&plain_fa, &fa_text).unwrap();

        // Write .fa.gz via gzip
        let gz_fa = tmp_dir.join("seqs.fa.gz");
        let gz_out = std::process::Command::new("gzip")
            .args(["-c", plain_fa.to_str().unwrap()])
            .output()
            .expect("gzip must be available");
        assert!(gz_out.status.success());
        fs::write(&gz_fa, &gz_out.stdout).unwrap();

        // Write .fa.zst via zstd and create a symlink!
        let zst_fa = tmp_dir.join("seqs.fa.zst");
        let zst_status = std::process::Command::new("zstd")
            .args(["-q", "-f", plain_fa.to_str().unwrap(), "-o", zst_fa.to_str().unwrap()])
            .status()
            .expect("zstd must be available");
        assert!(zst_status.success());
        let sym_zst = tmp_dir.join("symlink_seqs.fa.zst");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&zst_fa, &sym_zst).unwrap();
        #[cfg(not(unix))]
        fs::copy(&zst_fa, &sym_zst).unwrap();

        // Magic-byte detection even with non-standard extension
        let magic_gz = tmp_dir.join("seqs.dat");
        fs::copy(&gz_fa, &magic_gz).unwrap();

        for p in [&gz_fa, &sym_zst, &magic_gz] {
            let txt = read_fasta_text_auto(p).unwrap();
            assert_eq!(txt, fa_text);

            let loaded = load_targets_from_path(p, HdbTargetPolicy::Auto).unwrap();
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded[0].id, "G1");
            assert_eq!(loaded[0].raw_bytes, cds);

            let (reader, mut child_opt) = open_fasta_stream_reader(p.to_str().unwrap()).unwrap();
            let mut sr = StreamingFastaBatchReader::new(reader, 0.0, 0, false);
            let recs = sr.next_batch(10).unwrap();
            if let Some(ref mut c) = child_opt {
                let _ = c.wait();
            }
            assert_eq!(recs.len(), 1);
            assert_eq!(recs[0].raw_bytes, cds);
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    // -------------------------------------------------------------------------
    // Test 28 (v0.2.3): `--mito-tga-trp` Alignment Parity & `--noncoding` / `--max-occ`
    // -------------------------------------------------------------------------
    #[test]
    fn test_v023_mito_tga_trp_alignment_and_noncoding_max_occ() {
        use crate::multiseq::analyze_unaligned_cohort_with_code;

        // 1. Mitochondrial TGA=Trp explicit code override in alignment even with single rare TGA
        let mut s1 = make_synthetic_cds(28_001, 150, true);
        let mut s2 = s1.clone();
        // Single internal TGA (0.67% < 0.8% auto-detect threshold -> requires explicit override!)
        s1[3 * 30..3 * 30 + 3].copy_from_slice(b"TGA");
        s2[3 * 30..3 * 30 + 3].copy_from_slice(b"TGA");
        let raws = vec![
            RawSeq {
                id: "sp1".to_string(),
                raw_bytes: s1,
            },
            RawSeq {
                id: "sp2".to_string(),
                raw_bytes: s2,
            },
        ];
        let ledger = analyze_unaligned_cohort_with_code(
            &raws,
            Some(SeqMode::Codon),
            Some(GeneticCode::mitochondrial_tga_trp()),
        );
        assert!(ledger.mito_tga_trp);
        assert_eq!(ledger.components.len(), 1);
        assert!(ledger.components[0].frameshifts_repaired.is_empty());

        // 2. `--allow-missing-ka` retains queries without `ka=` even when `min_ka > 0.0`
        let cds = make_synthetic_cds(28_002, 100, true);
        let fa = format!(
            ">no_ka_q\n{0}\n>low_ka_q ka=2.0\n{0}\n>high_ka_q ka=20.0\n{0}\n",
            String::from_utf8_lossy(&cds)
        );
        let q_allow = parse_queries_from_fasta_str_opts(&fa, 5.0, 0, false, true);
        assert_eq!(q_allow.len(), 2);
        assert_eq!(q_allow[0].id, "no_ka_q");
        assert_eq!(q_allow[1].id, "high_ka_q");

        let mut sr = StreamingFastaBatchReader::new(Cursor::new(fa.as_bytes()), 5.0, 0, false)
            .with_allow_missing_ka(true);
        let b_allow = sr.next_batch(10).unwrap();
        assert_eq!(b_allow.len(), 2);

        // 3. `--max-occ unlimited` / `unbounded_max_occ = true` disables the 50-occurrence clamp
        let mut rep_targets = Vec::new();
        for i in 0..60 {
            rep_targets.push(RawSeq {
                id: format!("ZNF_{i}"),
                raw_bytes: cds.clone(),
            });
        }
        let idx_clamped = SquintIndex::build(&rep_targets, IndexOptions::default());
        assert_eq!(idx_clamped.opts.max_occ, 50);
        assert!(idx_clamped.nt_table.keys.is_empty()); // all 60-copy seeds pruned by max_occ=50

        let idx_unbounded = SquintIndex::build(
            &rep_targets,
            IndexOptions {
                unbounded_max_occ: true,
                ..IndexOptions::default()
            },
        );
        assert_eq!(idx_unbounded.opts.max_occ, 0);
        assert!(!idx_unbounded.nt_table.keys.is_empty());
        assert_eq!(idx_unbounded.nt_table.postings.len() % 60, 0);

        // 4. CLI `--noncoding` and `--max-occ unlimited` smoke test via temp files
        let tmp_dir = std::env::temp_dir().join(format!("squint_v023_cli_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let nc_seq = make_random_nt(28_003, 200, [25, 25, 25, 25]);
        let tgt_p = tmp_dir.join("nc_tgt.fa");
        let qry_p = tmp_dir.join("nc_qry.fa");
        let out_p = tmp_dir.join("hits.tsv");
        fs::write(&tgt_p, format!(">NC1\n{}\n", String::from_utf8_lossy(&nc_seq))).unwrap();
        fs::write(&qry_p, format!(">Q_NO_KA\n{}\n", String::from_utf8_lossy(&nc_seq))).unwrap();
        run_cli_search(&[
            tgt_p.to_str().unwrap().to_string(),
            qry_p.to_str().unwrap().to_string(),
            "--noncoding".to_string(),
            "--min-ka".to_string(),
            "5.0".to_string(),
            "--max-occ".to_string(),
            "unlimited".to_string(),
            "-o".to_string(),
            out_p.to_str().unwrap().to_string(),
        ])
        .unwrap();
        let tsv_out = fs::read_to_string(&out_p).unwrap();
        assert!(tsv_out.contains("Q_NO_KA\t200\tNA\t+\tNC1"));
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    // -------------------------------------------------------------------------
    // Test 29 (v0.2.3): SEG Multi-Class Entropy Masking, NT Repeat Guard & Murphy-10 `.sqi` Compat
    // -------------------------------------------------------------------------
    #[test]
    fn test_v023_seg_entropy_nt_repeat_guard_and_murphy10_sqi() {
        // 1. 2-class Ala/Gly repeat must be rejected by SEG multi-class entropy filter
        // A -> SEED8 0, G -> SEED8 7 (alternating 2-class repeat of length 30)
        let mut ag_aa = Vec::new();
        for i in 0..30 {
            ag_aa.push(if i % 2 == 0 { 0u8 } else { 5u8 }); // A=0, G=5
        }
        let mut mins_ag = Vec::new();
        extract_biophys_minimizers_from_aa(&ag_aa, 10, 5, &mut mins_ag);
        assert!(
            mins_ag.is_empty(),
            "Expected 2-class Ala/Gly repeat to be rejected, got {}",
            mins_ag.len()
        );
        let mut mins_ag_m10 = Vec::new();
        extract_aa_minimizers_from_aa(&ag_aa, 8, 4, AaAlphabet::Murphy10, &mut mins_ag_m10);
        assert!(
            mins_ag_m10.is_empty(),
            "Expected 2-class Ala/Gly repeat to be rejected under Murphy10"
        );

        // 2. (CACACTG)n tandem repeat in 6-frame nucleotide -> rejected by 3-bit / 4-bit SEG
        let mut rep7 = Vec::new();
        for _ in 0..24 {
            rep7.extend_from_slice(b"CACACTG");
        }
        let lut8 = build_triplet64_to_aa_seed(&GeneticCode::standard(), AaAlphabet::Biophys8);
        let mut mins_rep7 = Vec::new();
        extract_3frame_aa_minimizers_nt(&rep7, &lut8, 8, 4, AaAlphabet::Biophys8, &mut mins_rep7);
        assert!(
            mins_rep7.is_empty(),
            "Expected (CACACTG)n tandem repeat to yield 0 AA seeds, got {}",
            mins_rep7.len()
        );

        // 3. NT homopolymer & ABAB dinucleotide repeat guard for k >= 12
        let mut homo = vec![b'A'; 60];
        homo[10] = b'C';
        let mut mins_homo = Vec::new();
        extract_nt_minimizers(&homo, 15, 5, &mut mins_homo);
        assert!(mins_homo.is_empty(), "Expected >=85% homopolymer to yield 0 seeds");

        let abab: Vec<u8> = (0..60).map(|i| if i % 2 == 0 { b'C' } else { b'A' }).collect();
        let mut mins_abab = Vec::new();
        extract_nt_minimizers(&abab, 15, 5, &mut mins_abab);
        assert!(mins_abab.is_empty(), "Expected ABAB dinucleotide repeat to yield 0 seeds");

        // 4. Murphy-10 `.sqi` serialization roundtrip + v0.2.2 `.sqi` backward compatibility
        let gc = GeneticCode::standard();
        let cds = make_synthetic_cds(29_001, 120, true);
        let prot: Vec<u8> = translate_frame_aa(&cds, 0, &gc)
            .into_iter()
            .filter(|&a| a < 20)
            .map(|a| crate::alphabet::AA_CHARS[a as usize])
            .collect();
        let idx_m10 = SquintIndex::build(
            &[RawSeq {
                id: "M10_PROT".to_string(),
                raw_bytes: prot.clone(),
            }],
            IndexOptions {
                mode: SeqMode::Protein,
                seed_mode: SeedMode::Aa6,
                aa_k: 8,
                aa_w: 4,
                aa_alphabet: AaAlphabet::Murphy10,
                ..IndexOptions::default()
            },
        );
        let sqi_bytes = idx_m10.to_bytes();
        // Verify bit 7 (0x80) is set on seed_mode byte (offset 9 after 8-byte magic + 1-byte mode)
        assert_ne!(sqi_bytes[9] & 0x80, 0);
        let reloaded_m10 = SquintIndex::from_bytes(&sqi_bytes).unwrap();
        assert_eq!(reloaded_m10.opts.aa_alphabet, AaAlphabet::Murphy10);
        assert_eq!(reloaded_m10.opts.aa_k, 8);
        assert_eq!(reloaded_m10.opts.aa_w, 4);

        let aux = SearchAuxDbs::empty();
        let ctx_m10 = SearchContext::new(&reloaded_m10, SearchOptions::default(), &aux);
        let hits_m10 = ctx_m10.search_one_query(&QueryRecord {
            id: "q_m10".to_string(),
            ka: None,
            raw_bytes: prot,
        });
        assert_eq!(hits_m10.len(), 1);
        assert_eq!(hits_m10[0].target_id, "M10_PROT");

        // Backward-compatibility check with v0.2.2 `.sqi` (seed_mode byte has bit 7 = 0, t_par = 0)
        let idx_v022 = SquintIndex::build(
            &[RawSeq {
                id: "V022_CDS".to_string(),
                raw_bytes: cds.clone(),
            }],
            IndexOptions::default(),
        );
        let mut v022_bytes = idx_v022.to_bytes();
        assert_eq!(v022_bytes[9] & 0x80, 0);
        v022_bytes[9] &= 0x7f;
        let reloaded_v022 = SquintIndex::from_bytes(&v022_bytes).unwrap();
        assert_eq!(reloaded_v022.opts.aa_alphabet, AaAlphabet::Biophys8);
        assert!(!reloaded_v022.has_rev_aa_seeds());
        let ctx_v022 = SearchContext::new(&reloaded_v022, SearchOptions::default(), &aux);
        let h_v022 = ctx_v022.search_one_query(&QueryRecord {
            id: "q_v022".to_string(),
            ka: Some(15.0),
            raw_bytes: reverse_complement_nt(&cds),
        });
        assert_eq!(h_v022.len(), 1);
        assert_eq!(h_v022[0].strand, '-');
        assert_eq!(h_v022[0].orf.seq_nt.as_bytes(), cds.as_slice());
    }

    fn make_consensus_hit(
        query_id: &str,
        target_id: &str,
        ka: f64,
        seq_nt: &[u8],
        tier: RescueTier,
        mdl_gain_nats: f64,
    ) -> SearchHitRecord {
        SearchHitRecord {
            query_id: query_id.to_string(),
            query_len_nt: seq_nt.len(),
            ka: Some(ka),
            strand: '+',
            target_id: target_id.to_string(),
            target_len_nt: seq_nt.len(),
            q_window: [0, seq_nt.len()],
            t_span: [0, seq_nt.len()],
            mdl_gain_nats,
            homology_posterior: 1.0,
            runner_up: None,
            mdl_margin_nats: mdl_gain_nats,
            ortho_q: 60,
            est_t_primary: 0.01,
            est_t_syn: Some(0.02),
            orf: OrfExtractionInfo {
                start_nt: 0,
                end_nt: seq_nt.len(),
                len_nt: seq_nt.len(),
                internal_stops: 0,
                seq_nt: String::from_utf8_lossy(seq_nt).into_owned(),
            },
            frameshifts: Vec::new(),
            self_anchor: SelfAnchorInfo {
                compared_nt: 60,
                identity: Some(1.0),
                n_bases_filled: 0,
                est_t_primary: Some(0.0),
                frameshift_verdict: None,
            },
            contam_check: ContamCheckInfo {
                tested: false,
                contam_id: None,
                contam_mdl_nats: None,
                contam_est_t_primary: None,
            },
            phylo_check: None,
            tier,
            patch_action: None,
        }
    }

    // -------------------------------------------------------------------------
    // Tests 30–35 (v0.2.4): Multi-Contig Codon Consensus, Run Grouping & Gates
    // -------------------------------------------------------------------------
    #[test]
    fn consensus_intra_run_high_ka_partial_polishes_low_ka_bridge() {
        let gc = GeneticCode::standard();
        let truth = make_synthetic_cds(41_001, 80, true);
        let mut defective = truth.clone();
        defective[90..150].fill(b'N');

        // Low-depth bridging contig differs at 1 nucleotide inside codon [117..120)
        let mut low_bridge = truth.clone();
        let orig_c = [truth[117], truth[118], truth[119]];
        let alt_b = match orig_c[0] {
            b'G' => b'C',
            b'C' => b'G',
            b'A' => b'C',
            _ => b'C',
        };
        low_bridge[117] = alt_b;
        assert!(
            !is_unambiguous_stop_triplet_bytes(low_bridge[117], low_bridge[118], low_bridge[119], &gc)
        );

        // Partial high-depth contig overlaps [75..150) (75 nt: does not span right anchor, so SKIPPED_NO_GAIN)
        // Give low_bridge `[30..240)` so it exercises `SplicedNgapInplace` (`!covers_5p`)
        let low_bridge_sub = &low_bridge[30..];
        let partial = &truth[75..150];
        let mut hits = vec![
            make_consensus_hit("SRR1_1", "G1", 6.0, low_bridge_sub, RescueTier::RescuedAnchored, 360.0),
            make_consensus_hit("SRR1_2", "G1", 60.0, partial, RescueTier::RescuedAnchored, 120.0),
        ];
        let targets = vec![RawSeq {
            id: "G1".to_string(),
            raw_bytes: defective,
        }];
        let opts = ConsensusOptions {
            enabled: true,
            ..ConsensusOptions::default()
        };
        let (patched, support) =
            apply_patches_to_targets_consensus(&targets, &mut hits, 10.0, &gc, true, false, &opts);
        assert_eq!(patched.len(), 1);
        assert_eq!(patched[0].action, PatchAction::SplicedNgapInplace);
        assert_eq!(patched[0].patched_seq.as_bytes(), truth.as_slice());
        assert!(matches!(
            hits[1].patch_action.as_deref(),
            None | Some("SKIPPED_NO_GAIN")
        ));
        assert_eq!(support.len(), 1);
        assert_eq!(support[0].n_polished_nt, 1);
        assert_eq!(support[0].n_corroborating_runs, 1);
        assert!(support[0].n_corroborating_contigs >= 2);
    }

    #[test]
    fn consensus_run_grouping_prevents_unitig_multiplicity_override() {
        let gc = GeneticCode::standard();
        let mut truth = make_synthetic_cds(41_002, 80, true);
        truth[117..120].copy_from_slice(b"CCA");
        let mut defective = truth.clone();
        defective[90..150].fill(b'N');

        let mut err_seq = truth.clone();
        err_seq[117..120].copy_from_slice(b"CCC");

        let make_pool = || {
            let mut v = Vec::new();
            for i in 0..5 {
                v.push(make_consensus_hit(
                    &format!("SRR_BAD_{i}"),
                    "G2",
                    5.5,
                    &err_seq,
                    RescueTier::RescuedAnchored,
                    400.0,
                ));
            }
            v.push(make_consensus_hit(
                "SRR_A_1",
                "G2",
                20.0,
                &truth,
                RescueTier::RescuedAnchored,
                400.0,
            ));
            v.push(make_consensus_hit(
                "SRR_B_1",
                "G2",
                20.0,
                &truth,
                RescueTier::RescuedAnchored,
                400.0,
            ));
            v
        };

        let targets = vec![RawSeq {
            id: "G2".to_string(),
            raw_bytes: defective,
        }];

        let mut hits_grouped = make_pool();
        let (p_grouped, s_grouped) = apply_patches_to_targets_consensus(
            &targets,
            &mut hits_grouped,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                group_by_run: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(&p_grouped[0].patched_seq.as_bytes()[117..120], b"CCA");
        assert!(s_grouped[0].support_rle.contains('M'));

        let mut hits_per_contig = make_pool();
        let (p_contig, _) = apply_patches_to_targets_consensus(
            &targets,
            &mut hits_per_contig,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                group_by_run: false,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(&p_contig[0].patched_seq.as_bytes()[117..120], b"CCC");
    }

    #[test]
    fn consensus_codon_triplet_blocks_synthetic_tag_stop() {
        let gc = GeneticCode::standard();
        let truth = make_synthetic_cds(41_003, 80, true);
        let mut defective = truth.clone();
        defective[90..150].fill(b'N');

        let mut seq_tac = truth.clone();
        seq_tac[117..120].copy_from_slice(b"TAC");
        let mut seq_aag = truth.clone();
        seq_aag[117..120].copy_from_slice(b"AAG");

        let mut hits = vec![
            make_consensus_hit("SRR1_1", "G3", 20.0, &seq_tac, RescueTier::RescuedAnchored, 400.0),
            make_consensus_hit("SRR2_1", "G3", 20.0, &seq_tac, RescueTier::RescuedAnchored, 400.0),
            make_consensus_hit("SRR3_1", "G3", 20.0, &seq_aag, RescueTier::RescuedAnchored, 400.0),
            make_consensus_hit("SRR4_1", "G3", 20.0, &seq_aag, RescueTier::RescuedAnchored, 400.0),
        ];
        let targets = vec![RawSeq {
            id: "G3".to_string(),
            raw_bytes: defective,
        }];
        let (patched, _) = apply_patches_to_targets_consensus(
            &targets,
            &mut hits,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        let fin_codon = &patched[0].patched_seq.as_bytes()[117..120];
        assert!(
            fin_codon == b"TAC" || fin_codon == b"AAG",
            "Expected sense codon TAC or AAG, got {:?}",
            String::from_utf8_lossy(fin_codon)
        );
        assert_eq!(patched[0].internal_stops, 0);
    }

    #[test]
    fn consensus_native_host_dna_immutable_against_rna_edit() {
        let gc = GeneticCode::standard();
        let mut native_truth = make_synthetic_cds(41_004, 80, true);
        // Set codon 10 [30..33) to AAA in native genomic DNA
        native_truth[30..33].copy_from_slice(b"AAA");

        let mut edited_rna = native_truth.clone();
        // Simulate A-to-I (A->G) editing at native position 30..32
        edited_rna[30..33].copy_from_slice(b"GGA");

        // Sub-case A: SplicedNgapInplace (internal N-gap [90..150))
        let mut def_splice = native_truth.clone();
        def_splice[90..150].fill(b'N');
        let mut hits_a: Vec<SearchHitRecord> = (1..=4)
            .map(|i| {
                make_consensus_hit(
                    &format!("SRR_ED_{i}_1"),
                    "G4",
                    80.0,
                    &edited_rna,
                    RescueTier::RescuedAnchored,
                    400.0,
                )
            })
            .collect();
        let (p_a, s_a) = apply_patches_to_targets_consensus(
            &[RawSeq {
                id: "G4".to_string(),
                raw_bytes: def_splice,
            }],
            &mut hits_a,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(&p_a[0].patched_seq.as_bytes()[30..33], b"AAA");
        assert_eq!(s_a[0].support_rle, "N30M20N30");

        // Sub-case B: `<50%` non-N triggers ReplacedFullOrf path -> native `AAA` must still stay immutable and `N`!
        let mut def_repl = native_truth.clone();
        def_repl[60..195].fill(b'N');
        let mut hits_b = hits_a;
        for h in &mut hits_b {
            h.patch_action = None;
        }
        let (p_b, s_b) = apply_patches_to_targets_consensus(
            &[RawSeq {
                id: "G4".to_string(),
                raw_bytes: def_repl,
            }],
            &mut hits_b,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(p_b[0].action, PatchAction::ReplacedFullOrf);
        assert_eq!(&p_b[0].patched_seq.as_bytes()[30..33], b"AAA");
        assert_eq!(s_b[0].support_rle, "N20M45N15");
    }

    #[test]
    fn consensus_variable_length_span_vote_slx1b() {
        let gc = GeneticCode::standard();
        let anchor_l = make_synthetic_cds(41_005, 30, false); // 90 nt
        let ins_186 = make_synthetic_cds(41_007, 62, false); // 186 nt
        let mut ins_180 = make_synthetic_cds(41_008, 60, false); // 180 nt
        ins_180[0..3].copy_from_slice(b"CCC"); // internal splice junction (no shared start codon at boundary)
        let anchor_r = make_synthetic_cds(41_006, 30, true); // 90 nt

        let mut defective = anchor_l.clone();
        defective.extend(std::iter::repeat_n(b'N', 180));
        defective.extend_from_slice(&anchor_r);

        let mut iso_186 = anchor_l.clone();
        iso_186.extend_from_slice(&ins_186);
        iso_186.extend_from_slice(&anchor_r);

        // Give iso_180 an extra 12-nt 5' overhang so raw `orf.len_nt` > iso_186.len(), proving span voting overrides raw length
        let extra_5p = b"GCCGACGCCGAC".to_vec();
        let mut iso_180 = extra_5p;
        iso_180.extend_from_slice(&anchor_l);
        iso_180.extend_from_slice(&ins_180);
        iso_180.extend_from_slice(&anchor_r);

        let mut hits = vec![
            make_consensus_hit("ERR_LOW_1", "SLX1B", 6.0, &iso_180, RescueTier::RescuedAnchored, 410.0),
            make_consensus_hit("ERR030885_1", "SLX1B", 15.0, &iso_186, RescueTier::RescuedAnchored, 410.0),
            make_consensus_hit("ERR030887_1", "SLX1B", 25.0, &iso_186, RescueTier::RescuedAnchored, 410.0),
            make_consensus_hit("ERR030893_1", "SLX1B", 35.0, &iso_186, RescueTier::RescuedAnchored, 410.0),
            make_consensus_hit("ERR030895_1", "SLX1B", 45.0, &iso_186, RescueTier::RescuedAnchored, 410.0),
        ];
        let (patched, support) = apply_patches_to_targets_consensus(
            &[RawSeq {
                id: "SLX1B".to_string(),
                raw_bytes: defective,
            }],
            &mut hits,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(patched[0].patched_len_nt, iso_186.len());
        assert_eq!(patched[0].patched_seq.as_bytes(), iso_186.as_slice());
        assert_eq!(support[0].n_corroborating_runs, 4);
    }

    #[test]
    fn min_ka_unanchored_downgrades_guide_only_only() {
        let g_a = make_synthetic_cds(41_009, 100, true);
        let g_b = make_synthetic_cds(41_010, 100, true);
        let idx = SquintIndex::build(
            &[
                RawSeq {
                    id: "GENE_A".to_string(),
                    raw_bytes: g_a.clone(),
                },
                RawSeq {
                    id: "GENE_B".to_string(),
                    raw_bytes: g_b.clone(),
                },
            ],
            IndexOptions::default(),
        );
        // Only GENE_A is present in self_anchors; GENE_B has no self sequence -> RescuedGuideOnly before tier gate
        let aux = SearchAuxDbs::from_raw_fastas(
            &[RawSeq {
                id: "GENE_A".to_string(),
                raw_bytes: g_a.clone(),
            }],
            &[],
            false,
        );
        let ctx = SearchContext::new(
            &idx,
            SearchOptions {
                min_ka: 5.0,
                min_ka_unanchored: 10.0,
                ..SearchOptions::default()
            },
            &aux,
        );
        let h_a = ctx.search_one_query(&QueryRecord {
            id: "q_a".to_string(),
            ka: Some(7.0),
            raw_bytes: g_a,
        });
        assert_eq!(h_a.len(), 1);
        assert_eq!(h_a[0].tier, RescueTier::RescuedAnchored);

        let h_b = ctx.search_one_query(&QueryRecord {
            id: "q_b".to_string(),
            ka: Some(7.0),
            raw_bytes: g_b,
        });
        assert_eq!(h_b.len(), 1);
        assert_eq!(h_b[0].tier, RescueTier::LowExpressionRejected);
    }

    #[test]
    fn cli_search_polish_consensus_support_jsonl_and_min_ka_unanchored() {
        let tmp_dir = std::env::temp_dir().join(format!("squint_v024_cli_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let gc = GeneticCode::standard();
        let truth_1 = make_synthetic_cds(41_011, 80, true);
        let mut def_1 = truth_1.clone();
        def_1[90..150].fill(b'N');
        let mut low_1 = truth_1.clone();
        low_1[117] = match truth_1[117] {
            b'G' => b'C',
            b'C' => b'G',
            b'A' => b'C',
            _ => b'C',
        };
        assert!(
            !is_unambiguous_stop_triplet_bytes(low_1[117], low_1[118], low_1[119], &gc)
        );
        let unanchored_g = make_synthetic_cds(41_012, 80, true);

        let targets_p = tmp_dir.join("targets.fa");
        let self_p = tmp_dir.join("self_def.fa");
        let queries_p = tmp_dir.join("queries.fa");
        let patched_p = tmp_dir.join("patched.fa");
        let support_p = tmp_dir.join("support.jsonl");
        let hits_p = tmp_dir.join("hits.jsonl");

        fs::write(
            &targets_p,
            format!(
                ">G1\n{}\n>G_UNANCHORED\n{}\n",
                String::from_utf8_lossy(&truth_1),
                String::from_utf8_lossy(&unanchored_g)
            ),
        )
        .unwrap();
        fs::write(&self_p, format!(">G1\n{}\n", String::from_utf8_lossy(&def_1))).unwrap();
        fs::write(
            &queries_p,
            format!(
                ">SRR1_1 ka=6.0\n{}\n>SRR2_1 ka=30.0\n{}\n>SRR3_1 ka=35.0\n{}\n>SRR_UN ka=7.0\n{}\n",
                String::from_utf8_lossy(&low_1),
                String::from_utf8_lossy(&truth_1[..135]),
                String::from_utf8_lossy(&truth_1[..135]),
                String::from_utf8_lossy(&unanchored_g),
            ),
        )
        .unwrap();

        run_cli_search(&[
            targets_p.to_str().unwrap().to_string(),
            queries_p.to_str().unwrap().to_string(),
            "--min-ka".to_string(),
            "5.0".to_string(),
            "--min-ka-unanchored".to_string(),
            "10.0".to_string(),
            "--self-anchor".to_string(),
            self_p.to_str().unwrap().to_string(),
            "--splice-targets".to_string(),
            self_p.to_str().unwrap().to_string(),
            "--out-patched".to_string(),
            patched_p.to_str().unwrap().to_string(),
            "--merge-all-contigs".to_string(),
            "--polish-consensus".to_string(),
            "--consensus-group-by-run".to_string(),
            "--out-support-jsonl".to_string(),
            support_p.to_str().unwrap().to_string(),
            "-j".to_string(),
            hits_p.to_str().unwrap().to_string(),
        ])
        .unwrap();

        let patched_fa = fs::read_to_string(&patched_p).unwrap();
        assert!(patched_fa.contains(&String::from_utf8_lossy(&truth_1).into_owned()));

        let support_txt = fs::read_to_string(&support_p).unwrap();
        let rec: ConsensusSupportRecord =
            serde_json::from_str(support_txt.lines().next().unwrap()).unwrap();
        assert_eq!(rec.target_id, "G1");
        assert_eq!(rec.n_corroborating_runs, 3);
        assert_eq!(rec.n_polished_nt, 1);
        assert_eq!(rec.support_rle, "N30M15L5N30");

        let hits_txt = fs::read_to_string(&hits_p).unwrap();
        let un_hit = hits_txt
            .lines()
            .filter_map(|l| serde_json::from_str::<SearchHitRecord>(l).ok())
            .find(|h| h.target_id == "G_UNANCHORED")
            .unwrap();
        assert_eq!(un_hit.tier, RescueTier::LowExpressionRejected);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn multiwave_replaced_full_orf_uses_native_targets_not_wave1_paralog() {
        let gc = GeneticCode::standard();
        let true_ortho = make_synthetic_cds(42_001, 80, true); // 240 nt

        // Native host genomic DNA has only [0..48) non-N (with 1 distinct synonymous host SNP at [15..18)),
        // while [48..240) is masked `'N'`.
        let mut native_ref = vec![b'N'; true_ortho.len()];
        native_ref[0..48].copy_from_slice(&true_ortho[0..48]);
        let orig_codon5 = &true_ortho[15..18];
        // Pick a safe non-stop host codon at [15..18) distinct from `true_ortho`
        let host_alt: &[u8; 3] = if orig_codon5 != b"GAC" { b"GAC" } else { b"GAT" };
        native_ref[15..18].copy_from_slice(host_alt);

        // Wave-1 intermediate (`--splice-targets`): [0..48) native + [48..216) filled with ~75%-id paralog,
        // leaving [216..240) as `'N'` (matching `HLeryPat3 KIF5C` partial Wave-1 fill before Wave-4 full ORF).
        let mut wave1_patched = native_ref.clone();
        for k in 16..72 {
            let p = 3 * k;
            let mut c = [true_ortho[p], true_ortho[p + 1], true_ortho[p + 2]];
            c[2] = match c[2] {
                b'A' => b'G',
                b'G' => b'C',
                b'C' => b'T',
                _ => b'A',
            };
            if k % 2 == 0 {
                c[0] = match c[0] {
                    b'A' => b'C',
                    b'C' => b'G',
                    b'G' => b'T',
                    _ => b'A',
                };
            }
            if is_unambiguous_stop_triplet_bytes(c[0], c[1], c[2], &gc) {
                c = *b"GCC";
            }
            wave1_patched[p..p + 3].copy_from_slice(&c);
        }

        let mut wave2_hits = vec![make_consensus_hit(
            "SRR12060270_2268",
            "KIF5C",
            120.0,
            &true_ortho,
            RescueTier::RescuedAnchored,
            600.0,
        )];

        let (patched, support) = apply_patches_to_targets_consensus_with_native(
            &[RawSeq {
                id: "KIF5C".to_string(),
                raw_bytes: wave1_patched,
            }],
            Some(&[RawSeq {
                id: "KIF5C".to_string(),
                raw_bytes: native_ref.clone(),
            }]),
            &mut wave2_hits,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );

        assert_eq!(patched[0].action, PatchAction::ReplacedFullOrf);
        let pbytes = patched[0].patched_seq.as_bytes();
        assert_eq!(pbytes.len(), 240);
        // True native host DNA [0..48) (including host SNP at [15..18)) is preserved verbatim
        assert_eq!(&pbytes[0..48], &native_ref[0..48]);
        // Zero Wave-1 paralog bases survive in [48..240) — 100% Wave-2 true ortholog
        assert_eq!(&pbytes[48..240], &true_ortho[48..240]);
        assert_eq!(support[0].support_rle, "N16S64");
    }

    #[test]
    fn replaced_full_orf_indel_never_tandem_duplicates_or_shifts_poly_repeat() {
        let gc = GeneticCode::standard();
        // Construct a 300-nt (100-codon) ORF with exact 5' `ATGGAG`, unique upstream exon,
        // a 36-bp poly-Ala repeat block in the middle, and unique downstream sequence (`DEAF1` pattern).
        let mut orf = make_synthetic_cds(42_002, 100, true);
        orf[0..6].copy_from_slice(b"ATGGAG");
        let poly_ala = b"GCCGCTGCTGCCGCGGCGGCTGCCGCCGCTGCCGCA"; // 36 nt = 12 codons
        orf[120..156].copy_from_slice(poly_ala);

        // Build `wave1_isoform` (`defective_targets`) that lacks the 36-bp repeat (`d_1 = 0`, `d_2 = +36`),
        // and leave the last 24 nt `'N'` so `ReplacedFullOrf` upgrades it to `orf`.
        let mut wave1_isoform = Vec::with_capacity(264);
        wave1_isoform.extend_from_slice(&orf[0..120]);
        wave1_isoform.extend_from_slice(&orf[156..276]);
        wave1_isoform.extend(std::iter::repeat_n(b'N', 24));

        // Native genomic DNA (`native_ref`) has only 5' `ATGGAG` (6 nt) + `'N'`s (exact `HLequAsi3 DEAF1`),
        // OR an internal exon flanking the repeat deletion. Test both sub-cases.
        let mut native_6bp = vec![b'N'; wave1_isoform.len()];
        native_6bp[0..6].copy_from_slice(b"ATGGAG");

        let mut hits_a = vec![make_consensus_hit(
            "SRR_DEAF1_1",
            "DEAF1",
            40.0,
            &orf,
            RescueTier::RescuedAnchored,
            650.0,
        )];
        let (p_a, s_a) = apply_patches_to_targets_consensus_with_native(
            &[RawSeq {
                id: "DEAF1".to_string(),
                raw_bytes: wave1_isoform,
            }],
            Some(&[RawSeq {
                id: "DEAF1".to_string(),
                raw_bytes: native_6bp,
            }]),
            &mut hits_a,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(p_a[0].action, PatchAction::ReplacedFullOrf);
        assert_eq!(p_a[0].patched_seq.as_bytes(), orf.as_slice());
        assert_eq!(p_a[0].internal_stops, 0);
        assert_eq!(s_a[0].support_rle, "N2S98");

        // Sub-case B: single-wave shorter native_ref with an internal 36-bp deletion across two distinct
        // colinear diagonals (`d_1 = 0` on [0..120), `d_2 = +36` on [120..240) -> [156..276)) + `'N'` tail.
        let mut native_indel = Vec::with_capacity(264);
        native_indel.extend_from_slice(&orf[0..120]);
        native_indel.extend_from_slice(&orf[156..216]);
        native_indel.extend(std::iter::repeat_n(b'N', 84));
        // Native SNP on downstream block must project strictly colinearly without duplicating `poly_ala`
        let mut hits_b = vec![make_consensus_hit(
            "SRR_DEAF2_1",
            "DEAF2",
            40.0,
            &orf,
            RescueTier::RescuedAnchored,
            650.0,
        )];
        let (p_b, _s_b) = apply_patches_to_targets_consensus_with_native(
            &[RawSeq {
                id: "DEAF2".to_string(),
                raw_bytes: native_indel.clone(),
            }],
            Some(&[RawSeq {
                id: "DEAF2".to_string(),
                raw_bytes: native_indel,
            }]),
            &mut hits_b,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(p_b[0].action, PatchAction::ReplacedFullOrf);
        assert_eq!(p_b[0].patched_seq.as_bytes(), orf.as_slice());
        assert_eq!(p_b[0].internal_stops, 0);
    }

    #[test]
    fn replaced_full_orf_frameshift_tail_never_extrapolates_past_last_anchor() {
        let gc = GeneticCode::standard();
        let orf = make_synthetic_cds(42_003, 100, true); // 300 nt (`ATG..TAA`)

        // Sub-case A: `native_ref` has `<50%` non-N, length NOT mod 3 (`Dna` anchors), matching [0..72)
        // with a host SNP at codon 4 `[12..15)`, followed by a `-2 bp` frameshift deletion (`orf[72..74)`
        // dropped -> out-of-frame `d = +2` host block [74..140)) + `NNNN` scar + trailing `'N'`s.
        let mut native_fs = orf[0..72].to_vec();
        let fs_host_snp: &[u8; 3] = if &orf[12..15] != b"GAC" { b"GAC" } else { b"GAT" };
        native_fs[12..15].copy_from_slice(fs_host_snp);
        native_fs.extend_from_slice(&orf[74..140]); // 66 nt shifted by +2 (d % 3 != 0)
        native_fs.extend_from_slice(b"NNNN");
        native_fs.resize(298, b'N'); // < 50% non-N (138 < 149) and `len % 3 != 0`

        let mut hits_a = vec![make_consensus_hit(
            "SRR_FS1_1",
            "NKX6_1",
            30.0,
            &orf,
            RescueTier::RescuedAnchored,
            620.0,
        )];
        let (p_a, s_a) = apply_patches_to_targets_consensus_with_native(
            &[RawSeq {
                id: "NKX6_1".to_string(),
                raw_bytes: native_fs.clone(),
            }],
            Some(&[RawSeq {
                id: "NKX6_1".to_string(),
                raw_bytes: native_fs,
            }]),
            &mut hits_a,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(p_a[0].action, PatchAction::ReplacedFullOrf);
        let p_a_bytes = p_a[0].patched_seq.as_bytes();
        // Pre-frameshift host DNA [0..72) including host SNP at [12..15) is preserved cleanly
        assert_eq!(&p_a_bytes[12..15], fs_host_snp);
        // Zero extrapolation / zero out-of-frame `d % 3 != 0` projection past codon 24 (`pos 72`)
        assert_eq!(&p_a_bytes[72..300], &orf[72..300]);
        assert_eq!(s_a[0].support_rle, "N24S76");

        // Sub-case B: `len % 3 == 0` (`Codon` anchor mode) where a `-2 bp` frameshift + `5 bp NNNNN` scar
        // sits inside `[0..118)` before an `'N'` gap and a 3' in-frame anchor exon `[264..300)` (`covers_3p`).
        let mut native_fs_mod3 = orf[0..72].to_vec();
        native_fs_mod3[12..15].copy_from_slice(fs_host_snp);
        native_fs_mod3.extend_from_slice(&orf[74..120]); // 46 nt shifted (`d % 3 != 0`)
        native_fs_mod3[72..75].copy_from_slice(if &orf[72..75] != b"TTT" { b"TTT" } else { b"CCC" });
        native_fs_mod3.extend_from_slice(b"NNNNN");
        native_fs_mod3.resize(264, b'N');
        native_fs_mod3.extend_from_slice(&orf[264..300]); // 3' in-frame exon

        let mut hits_b = vec![make_consensus_hit(
            "SRR_FS2_1",
            "KCNQ1",
            30.0,
            &orf,
            RescueTier::RescuedAnchored,
            620.0,
        )];
        let (p_b, s_b) = apply_patches_to_targets_consensus_with_native(
            &[RawSeq {
                id: "KCNQ1".to_string(),
                raw_bytes: native_fs_mod3.clone(),
            }],
            Some(&[RawSeq {
                id: "KCNQ1".to_string(),
                raw_bytes: native_fs_mod3,
            }]),
            &mut hits_b,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        assert_eq!(p_b[0].action, PatchAction::ReplacedFullOrf);
        assert_eq!(&p_b[0].patched_seq.as_bytes()[12..15], fs_host_snp);
        assert_eq!(&p_b[0].patched_seq.as_bytes()[72..300], &orf[72..300]);
        assert_eq!(s_b[0].support_rle, "N24S64N12");
    }

    #[test]
    fn support_rle_five_letter_nulsm_is_unambiguously_parseable() {
        let parse_rle = |rle: &str| -> Vec<(char, usize)> {
            let bytes = rle.as_bytes();
            let mut idx = 0usize;
            let mut out = Vec::new();
            while idx < bytes.len() {
                let code = bytes[idx] as char;
                assert!(
                    matches!(code, 'N' | 'U' | 'L' | 'S' | 'M'),
                    "Unexpected support_rle state '{code}' in '{rle}'"
                );
                idx += 1;
                let num_s = idx;
                while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                    idx += 1;
                }
                assert!(idx > num_s, "Missing run count after '{code}' in '{rle}'");
                let count = rle[num_s..idx].parse::<usize>().unwrap();
                out.push((code, count));
            }
            out
        };

        // Direct lossless RLE check across all 5 states with multi-digit lengths that used to collide with '1'/'2'
        let raw_codes = [
            vec!['N'; 30],
            vec!['M'; 15],
            vec!['L'; 15],
            vec!['S'; 12],
            vec!['U'; 4],
            vec!['N'; 30],
        ]
        .concat();
        let direct_rle = push_support_rle(&raw_codes);
        assert_eq!(direct_rle, "N30M15L15S12U4N30");
        let parsed = parse_rle(&direct_rle);
        assert_eq!(
            parsed,
            vec![('N', 30), ('M', 15), ('L', 15), ('S', 12), ('U', 4), ('N', 30)]
        );
        assert_eq!(parsed.iter().map(|&(_, c)| c).sum::<usize>(), raw_codes.len());

        // End-to-end verification exercising all 5 states (`N`, `U`, `L`, `S`, `M`) in one patched target
        // Layout across 80 codons (240 nt):
        //   [0..30) native (N10), [30..75) N-gap bridged by ka=6.0 (`L5`) with [45..75) corroborated by ka=25.0 (`M10`),
        //   [75..105) native (N10), [105..150) N-gap bridged by ka=25.0 (`S15`), [150..180) native (N10),
        //   [180..210) N-gap with no covering hit (`U10`), [210..240) native (N10).
        let gc = GeneticCode::standard();
        let truth = make_synthetic_cds(42_004, 80, true); // 240 nt (80 codons)
        let mut def3 = truth.clone();
        def3[30..75].fill(b'N');
        def3[105..150].fill(b'N');
        def3[180..210].fill(b'N');
        let mut hits = vec![
            make_consensus_hit(
                "SRR_L_1",
                "G5",
                6.0,
                &truth[0..105],
                RescueTier::RescuedAnchored,
                350.0,
            ),
            make_consensus_hit(
                "SRR_M_1",
                "G5",
                25.0,
                &truth[45..105],
                RescueTier::RescuedAnchored,
                250.0,
            ),
            make_consensus_hit(
                "SRR_S_1",
                "G5",
                25.0,
                &truth[75..180],
                RescueTier::RescuedAnchored,
                350.0,
            ),
        ];

        let (_p, s) = apply_patches_to_targets_consensus_with_native(
            &[RawSeq {
                id: "G5".to_string(),
                raw_bytes: def3.clone(),
            }],
            Some(&[RawSeq {
                id: "G5".to_string(),
                raw_bytes: def3,
            }]),
            &mut hits,
            10.0,
            &gc,
            true,
            false,
            &ConsensusOptions {
                enabled: true,
                ..ConsensusOptions::default()
            },
        );
        let rle = &s[0].support_rle;
        assert_eq!(rle, "N10L5M10N10S15N10U10N10");
        let runs = parse_rle(rle);
        let total_codons: usize = runs.iter().map(|&(_, c)| c).sum();
        assert_eq!(total_codons, 80);
        for st in ['N', 'U', 'L', 'S', 'M'] {
            assert!(runs.iter().any(|&(c, _)| c == st), "Missing '{st}' in '{rle}'");
        }
        let reencoded: String = runs.iter().map(|&(c, n)| format!("{c}{n}")).collect();
        assert_eq!(&reencoded, rle);
    }
}
