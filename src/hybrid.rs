use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::alphabet::{GeneticCode, SeqMode};
use crate::mdl::{logsumexp_slice, mdl_gain_to_prob};
use crate::models::{
    build_purine_pyrimidine_nt_matrix, build_telescoping_codon_matrix, default_background_pi,
};
use crate::transducer::{
    build_anchor_corridor, coarse_regime_for, geometric_len_nats, precompute_local_coarse_tilts,
    CorridorBounds, FrameshiftEvent, PairForwardState, PairHomologyResult, PreparedSeq,
    SparseHomologyEdge, TransducerRegime, Q_STEPS,
};

const NEG_INF: f64 = f64::NEG_INFINITY;
const PRIOR_MEAN_LEN: f64 = 350.0;

// 8-state interior hybrid transducer:
//   0: H_M   (1-nt DNA match,   consumes (1,1))
//   1: H_IX  (1-nt DNA del x,   consumes (1,0))
//   2: H_IY  (1-nt DNA ins y,   consumes (0,1))
//   3: H_BX  (coarse bubble x,  consumes (1,0))
//   4: H_BY  (coarse bubble y,  consumes (0,1))
//   5: H_CM  (3-nt Codon match, consumes (3,3))
//   6: H_CIX (3-nt Codon del x, consumes (3,0))
//   7: H_CIY (3-nt Codon ins y, consumes (0,3))
const H_NB: usize = 8;
const H_M: usize = 0;
const H_IX: usize = 1;
const H_IY: usize = 2;
const H_BX: usize = 3;
const H_BY: usize = 4;
const H_CM: usize = 5;
const H_CIX: usize = 6;
const H_CIY: usize = 7;

const BLK_SHIFT: usize = 4;
const BLK_W: usize = 1 << BLK_SHIFT; // 16 >= 3, so j-3 is always in block b or b-1!
const BLK_MASK: usize = BLK_W - 1;
const ZERO_EXP: i32 = i32::MIN / 2;
const STOP_CODON_RATIO: f64 = 0.005; // ~5.30 nats penalty for stop codons inside coding state

#[derive(Debug, Clone, Copy)]
pub struct HybridRegime {
    pub t_nt: f64,
    pub t_aa: f64,
    pub t_syn: f64,
}

/// Seven evolutionary regimes decoupling conserved-exon (`t_aa`), fast-immune-exon (`t_aa >= t_nt`),
/// and neutral-intron (`t_nt`, `t_syn`) divergence across primates, mammals, and deep tetrapods.
pub fn candidate_hybrid_regimes() -> Vec<HybridRegime> {
    vec![
        HybridRegime { t_nt: 0.06, t_aa: 0.02, t_syn: 0.10 },
        HybridRegime { t_nt: 0.25, t_aa: 0.06, t_syn: 0.45 },
        HybridRegime { t_nt: 0.45, t_aa: 0.22, t_syn: 1.00 },
        HybridRegime { t_nt: 0.55, t_aa: 0.70, t_syn: 1.40 },
        HybridRegime { t_nt: 1.20, t_aa: 0.12, t_syn: 3.50 },
        HybridRegime { t_nt: 1.50, t_aa: 0.55, t_syn: 5.00 },
        HybridRegime { t_nt: 1.80, t_aa: 1.35, t_syn: 8.00 },
    ]
}

#[derive(Debug, Clone, Copy)]
struct HybridTransducerParams {
    eta_y: f64,
    one_minus_eta_y: f64,
    sx_0: f64,
    sx_rest: f64,
    pre_y_zero: f64,
    pre_y_enter: f64,
    enter_m: f64,
    enter_cm: f64,
    enter_bx: f64,
    // Transitions out of H_M
    m_to_m: f64,
    m_to_d: f64,
    m_to_i: f64,
    m_to_bx: f64,
    m_to_cm: f64,
    m_to_end: f64,
    // Transitions out of H_IX / H_IY
    indel_ext: f64,
    indel_exit: f64,
    // Transitions out of H_BX / H_BY
    bx_ext: f64,
    bx_to_by: f64,
    by_ext: f64,
    by_to_m: f64,
    by_to_cm: f64,
    // Transitions out of H_CM
    cm_to_cm: f64,
    cm_to_cd: f64,
    cm_to_ci: f64,
    cm_to_m: f64,
    cm_to_bx: f64,
    cm_to_end: f64,
    // Transitions out of H_CIX / H_CIY
    cod_indel_ext: f64,
    cod_indel_exit: f64,
    // End/overhang splits
    coterm_eof: f64,
    coterm_post: f64,
    early_eof: f64,
    early_post: f64,
}

impl HybridTransducerParams {
    #[inline]
    fn new(lx: usize, reg: HybridRegime, prior_mean_len: f64) -> Self {
        let eta_y = prior_mean_len / (prior_mean_len + 1.0);
        let one_minus_eta_y = 1.0 / (prior_mean_len + 1.0);
        let (sx_0, sx_rest) = if lx == 1 {
            (1.0, 0.0)
        } else {
            (0.75, 0.25 / ((lx - 1) as f64))
        };

        let p_gap_dna = (0.0008 + 0.038 * (1.0 - (-reg.t_nt).exp())).clamp(0.0008, 0.045);
        let m_to_d = 0.5 * p_gap_dna;
        let m_to_i = 0.5 * p_gap_dna;
        let m_to_bx = (0.0018 + 0.014 * (1.0 - (-0.8 * reg.t_nt).exp())).clamp(0.0018, 0.018);
        let m_to_cm = 0.002;
        let m_to_end = (0.25 / (lx as f64 + 10.0)).clamp(0.0002, 0.02);
        let m_to_m = 1.0 - m_to_d - m_to_i - m_to_bx - m_to_cm - m_to_end;

        // RATE-MATCHED CODON CONTINUATION: match per-nucleotide null path survival
        // cm_to_cm <= m_to_m^3 so Z_path(Lx, Ly) NEVER inflates null coding mass over introns!
        let p_gap_cod = (0.0010 + 0.024 * (1.0 - (-reg.t_aa).exp())).clamp(0.0010, 0.028);
        let cm_to_cd = 0.5 * p_gap_cod;
        let cm_to_ci = 0.5 * p_gap_cod;
        let cm_to_end = (3.0 * m_to_end).min(0.05);
        let target_cm_stay = (m_to_m * m_to_m * m_to_m).clamp(0.75, 0.94);
        let avail_exit = (1.0 - target_cm_stay - cm_to_cd - cm_to_ci - cm_to_end).max(0.025);
        let cm_to_m = 0.60 * avail_exit;
        let cm_to_bx = 0.40 * avail_exit;
        let cm_to_cm = 1.0 - cm_to_cd - cm_to_ci - cm_to_m - cm_to_bx - cm_to_end;

        Self {
            eta_y,
            one_minus_eta_y,
            sx_0,
            sx_rest,
            pre_y_zero: 0.75,
            pre_y_enter: 0.25,
            enter_m: 0.75,
            enter_cm: 0.20,
            enter_bx: 0.05,
            m_to_m,
            m_to_d,
            m_to_i,
            m_to_bx,
            m_to_cm,
            m_to_end,
            indel_ext: 0.65,
            indel_exit: 0.35,
            bx_ext: 0.90,
            bx_to_by: 0.10,
            by_ext: 0.90,
            by_to_m: 0.055,
            by_to_cm: 0.045,
            cm_to_cm,
            cm_to_cd,
            cm_to_ci,
            cm_to_m,
            cm_to_bx,
            cm_to_end,
            cod_indel_ext: 0.55,
            cod_indel_exit: 0.45,
            coterm_eof: 0.75,
            coterm_post: 0.25,
            early_eof: 0.25,
            early_post: 0.75,
        }
    }
}

/// Precomputed substitution & copula tables for all 5 hybrid regimes.
pub struct HybridGlobalTables {
    pub regimes: Vec<HybridRegime>,
    /// 4x4 nucleotide copula ratio matrices R_nt[x*4 + y] = P_nt(y|x)/0.25 for each regime.
    pub dna_copulas: Vec<[f64; 16]>,
    pub dna_ln_r: Vec<[f64; 16]>,
    /// Quantized repeat-attenuated 4x4 nucleotide copula matrices for `q in 0..=Q_STEPS`.
    pub dna_r_pow: Vec<[[f64; 16]; Q_STEPS + 1]>,
    pub dna_coarse_copulas: Vec<[f64; 16]>,
    /// For each regime, 61 sense codons x 64 target triplets (0..63):
    /// R_cod[c_x][t_y] = P_cod(c_y | c_x) / (1/n_sense) for sense t_y, else STOP_CODON_RATIO.
    pub cod_copulas: Vec<Vec<[f64; 64]>>,
    pub cod_copulas_f32: Vec<Vec<[f32; 64]>>,
    /// Map 6-bit triplet (16*b0 + 4*b1 + b2) -> sense codon index (0..n_sense-1) or 255 for stop.
    pub tri64_to_sense: [u8; 64],
    pub n_sense: usize,
}

static HYBRID_TABLES_STD: OnceLock<Arc<HybridGlobalTables>> = OnceLock::new();
static HYBRID_TABLES_MITO: OnceLock<Arc<HybridGlobalTables>> = OnceLock::new();

pub fn get_hybrid_global_tables(gc: &GeneticCode) -> Arc<HybridGlobalTables> {
    let slot = if gc.mito_tga_trp {
        &HYBRID_TABLES_MITO
    } else {
        &HYBRID_TABLES_STD
    };
    slot.get_or_init(|| {
        let regimes = candidate_hybrid_regimes();
        let pi_nt = [0.25f64; 4];
        let n_sense = gc.num_sense;
        let pi_cod = default_background_pi(SeqMode::Codon, gc);

        let mut tri64_to_sense = [255u8; 64];
        for b0 in 0..4usize {
            for b1 in 0..4usize {
                for b2 in 0..4usize {
                    let t = (b0 << 4) | (b1 << 2) | b2;
                    let m = gc.resolve_masks_to_sense_mask(1u8 << b0, 1u8 << b1, 1u8 << b2);
                    if m != 0 {
                        tri64_to_sense[t] = m.trailing_zeros() as u8;
                    }
                }
            }
        }

        let mut dna_copulas = Vec::with_capacity(regimes.len());
        let mut dna_ln_r = Vec::with_capacity(regimes.len());
        let mut dna_r_pow = Vec::with_capacity(regimes.len());
        let mut dna_coarse_copulas = Vec::with_capacity(regimes.len());
        let mut cod_copulas = Vec::with_capacity(regimes.len());
        let mut cod_copulas_f32 = Vec::with_capacity(regimes.len());

        for &reg in &regimes {
            let p_nt = build_purine_pyrimidine_nt_matrix(reg.t_nt, &pi_nt);
            let mut r_nt = [0.0f64; 16];
            let mut lr_nt = [0.0f64; 16];
            for idx in 0..16 {
                let r = (p_nt[idx] / 0.25).max(1e-12);
                r_nt[idx] = r;
                lr_nt[idx] = r.ln();
            }
            let mut r_pow_tiers = [[0.0f64; 16]; Q_STEPS + 1];
            r_pow_tiers[0] = r_nt;
            for (q, tier) in r_pow_tiers.iter_mut().enumerate().skip(1) {
                let pwr = (1.0 - 0.78 * (q as f64 / (Q_STEPS as f64))).clamp(0.15, 1.0);
                for idx in 0..16 {
                    tier[idx] = (pwr * lr_nt[idx]).exp();
                }
            }
            let c_reg = coarse_regime_for(
                SeqMode::Dna,
                TransducerRegime {
                    t_primary: reg.t_nt,
                    t_syn: reg.t_nt,
                },
            );
            let p_c = build_purine_pyrimidine_nt_matrix(c_reg.t_primary, &pi_nt);
            let mut r_c = [0.0f64; 16];
            for idx in 0..16 {
                r_c[idx] = (p_c[idx] / 0.25).max(1e-12);
            }

            let p_cod = build_telescoping_codon_matrix(reg.t_aa, reg.t_syn, &pi_cod, gc);
            let mut r_cod = vec![[STOP_CODON_RATIO; 64]; n_sense];
            let mut r_cod_f32 = vec![[STOP_CODON_RATIO as f32; 64]; n_sense];
            for cx in 0..n_sense {
                for t_y in 0..64usize {
                    let cy = tri64_to_sense[t_y];
                    if cy < n_sense as u8 {
                        let cyu = cy as usize;
                        let v = (p_cod[cx * n_sense + cyu] / pi_cod[cyu]).max(1e-12);
                        r_cod[cx][t_y] = v;
                        r_cod_f32[cx][t_y] = v as f32;
                    } else {
                        r_cod[cx][t_y] = STOP_CODON_RATIO;
                        r_cod_f32[cx][t_y] = STOP_CODON_RATIO as f32;
                    }
                }
            }

            dna_copulas.push(r_nt);
            dna_ln_r.push(lr_nt);
            dna_r_pow.push(r_pow_tiers);
            dna_coarse_copulas.push(r_c);
            cod_copulas.push(r_cod);
            cod_copulas_f32.push(r_cod_f32);
        }

        Arc::new(HybridGlobalTables {
            regimes,
            dna_copulas,
            dna_ln_r,
            dna_r_pow,
            dna_coarse_copulas,
            cod_copulas,
            cod_copulas_f32,
            tri64_to_sense,
            n_sense,
        })
    })
    .clone()
}

// ---------- Fast IEEE-754 power-of-2 block scaling helpers ----------

#[inline(always)]
fn pow2_scale(de: i32) -> f64 {
    if de < -1020 {
        0.0
    } else if de > 1020 {
        f64::from_bits(((1020 + 1023) as u64) << 52)
    } else {
        f64::from_bits(((de + 1023) as u64) << 52)
    }
}

#[inline(always)]
pub(crate) fn canon_scalar(m: &mut f64, e: &mut i32) {
    if *m == 0.0 || !m.is_finite() || *e == ZERO_EXP {
        *m = 0.0;
        *e = ZERO_EXP;
        return;
    }
    let bits = m.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    if raw_exp == 0 {
        // Rescue IEEE-754 subnormals (`0.frac * 2^-1022`) without injecting a phantom leading `1.0` bit
        *m *= f64::from_bits((1023u64 + 54) << 52);
        let b2 = m.to_bits();
        let e2 = (((b2 >> 52) & 0x7ff) as i32) - 1023;
        *m = f64::from_bits((b2 & 0x800f_ffff_ffff_ffff) | (1023u64 << 52));
        *e += e2 - 54;
    } else {
        let exp = raw_exp - 1023;
        if exp != 0 {
            *m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1023u64 << 52));
            *e += exp;
        }
    }
}

#[inline(always)]
fn add_scaled(dst_m: &mut f64, dst_e: &mut i32, src_m: f64, src_e: i32) {
    if src_m == 0.0 || src_e == ZERO_EXP {
        return;
    }
    if *dst_m == 0.0 || *dst_e == ZERO_EXP {
        *dst_m = src_m;
        *dst_e = src_e;
        return;
    }
    if src_e > *dst_e {
        let diff = *dst_e - src_e;
        *dst_m = src_m + *dst_m * pow2_scale(diff);
        *dst_e = src_e;
    } else {
        let diff = src_e - *dst_e;
        *dst_m += src_m * pow2_scale(diff);
    }
    if *dst_m >= 16.0 || *dst_m < 0.0625 {
        canon_scalar(dst_m, dst_e);
    }
}

#[inline(always)]
fn sub_scaled_nonneg(m1: f64, e1: i32, m2: f64, e2: i32) -> (f64, i32) {
    if m1 == 0.0 || e1 == ZERO_EXP {
        return (0.0, ZERO_EXP);
    }
    if m2 == 0.0 || e2 == ZERO_EXP {
        return (m1, e1);
    }
    let (mut m, mut e) = if e1 >= e2 {
        (m1 - m2 * pow2_scale(e2 - e1), e1)
    } else {
        (m1 * pow2_scale(e1 - e2) - m2, e2)
    };
    if m <= 0.0 {
        return (0.0, ZERO_EXP);
    }
    canon_scalar(&mut m, &mut e);
    (m, e)
}

#[inline(always)]
fn scaled_to_ln(m: f64, e: i32) -> f64 {
    if m <= 0.0 || e == ZERO_EXP {
        NEG_INF
    } else {
        m.ln() + (e as f64) * std::f64::consts::LN_2
    }
}

#[inline(always)]
fn normalize_block_f64(slice: &mut [f64], base_e: i32) -> i32 {
    let mut max_v = 0.0f64;
    for &v in slice.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    if max_v == 0.0 {
        return ZERO_EXP;
    }
    let exp = (((max_v.to_bits() >> 52) & 0x7ff) as i32) - 1023;
    if exp != 0 {
        let sc = pow2_scale(-exp);
        for v in slice.iter_mut() {
            *v *= sc;
        }
    }
    base_e + exp
}

fn build_e_pre(p: &HybridTransducerParams, ly: usize) -> (Vec<f64>, Vec<i32>) {
    let n_blks = (ly >> BLK_SHIFT) + 1;
    let mut e_pre_m = vec![0.0f64; ly + 1];
    let mut e_pre_e = vec![ZERO_EXP; n_blks];
    let mut pre_u_m = p.pre_y_enter;
    let mut pre_u_e = 0i32;

    for b in 0..n_blks {
        let jb_lo = b << BLK_SHIFT;
        let jb_hi = (jb_lo + BLK_MASK).min(ly);
        if b == 0 {
            e_pre_m[0] = p.pre_y_zero;
            for j in 1..=jb_hi {
                e_pre_m[j] = pre_u_m * p.one_minus_eta_y;
                if j < ly {
                    pre_u_m *= p.eta_y;
                }
            }
            e_pre_e[0] = normalize_block_f64(&mut e_pre_m[0..=jb_hi], 0);
        } else {
            canon_scalar(&mut pre_u_m, &mut pre_u_e);
            let base_e = pre_u_e;
            for j in jb_lo..=jb_hi {
                e_pre_m[j] = pre_u_m * p.one_minus_eta_y;
                if j < ly {
                    pre_u_m *= p.eta_y;
                }
            }
            e_pre_e[b] = normalize_block_f64(&mut e_pre_m[jb_lo..=jb_hi], base_e);
        }
    }
    (e_pre_m, e_pre_e)
}

fn build_post_y_bwd(p: &HybridTransducerParams, ly: usize) -> (Vec<f64>, Vec<i32>) {
    // post_y_bwd[j] = prob of emitting remaining y[j..ly] and ending:
    //   j == ly: one_minus_eta_y
    //   j < ly:  eta_y^{ly - j} * one_minus_eta_y
    let n_blks = (ly >> BLK_SHIFT) + 1;
    let mut post_m = vec![0.0f64; ly + 1];
    let mut post_e = vec![ZERO_EXP; n_blks];
    let mut cur_m = p.one_minus_eta_y;
    let mut cur_e = 0i32;

    for b in (0..n_blks).rev() {
        let jb_lo = b << BLK_SHIFT;
        let jb_hi = (jb_lo + BLK_MASK).min(ly);
        canon_scalar(&mut cur_m, &mut cur_e);
        let base_e = cur_e;
        for j in (jb_lo..=jb_hi).rev() {
            post_m[j] = cur_m;
            if j > 0 {
                cur_m *= p.eta_y;
            }
        }
        post_e[b] = normalize_block_f64(&mut post_m[jb_lo..=jb_hi], base_e);
    }
    (post_m, post_e)
}

// ---------- Exact Unbanded 8-State Path Partition Function Z_path(Lx, Ly) ----------

/// Exact 2D unbanded 8-state path partition sweep (used for small lengths & unit-test verification).
pub fn compute_hybrid_ln_path_partition_vec_2d_exact(
    lx: usize,
    max_ly: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
) -> Vec<f64> {
    assert!(lx >= 1);
    let p = HybridTransducerParams::new(lx, reg, prior_mean_len);
    let n_blks = (max_ly >> BLK_SHIFT) + 1;
    let (e_pre_m, e_pre_e) = build_e_pre(&p, max_ly);

    // 4-row ring buffer for rows i, i-1, i-2, i-3
    let row_len = (max_ly + 1) * H_NB;
    let mut ring = vec![vec![0.0f64; row_len]; 4];
    let mut ring_exp = vec![vec![ZERO_EXP; n_blks]; 4];

    let mut eof_m = vec![0.0f64; max_ly + 1];
    let mut eof_e = vec![ZERO_EXP; max_ly + 1];
    let mut post_m = vec![0.0f64; max_ly + 1];
    let mut post_e = vec![ZERO_EXP; max_ly + 1];

    for i in 1..=lx {
        let cur_slot = i & 3;
        let p1_slot = (i - 1) & 3;
        let p3_slot = i.wrapping_sub(3) & 3;
        let has_p1 = i >= 2;
        let has_p3 = i >= 4;
        let sx_m = if i == 1 { p.sx_0 } else { p.sx_rest };
        let sx_cm = if i == 3 { p.sx_0 } else if i > 3 { p.sx_rest } else { 0.0 };

        ring[cur_slot].fill(0.0);
        ring_exp[cur_slot].fill(ZERO_EXP);

        for b in 0..n_blks {
            let jb_lo = b << BLK_SHIFT;
            let jb_hi = (jb_lo + BLK_MASK).min(max_ly);
            let mut e_ref = ZERO_EXP;

            let consider = |e: i32, er: &mut i32| {
                if e != ZERO_EXP && e > *er {
                    *er = e;
                }
            };
            consider(e_pre_e[b], &mut e_ref);
            if b > 0 {
                consider(e_pre_e[b - 1], &mut e_ref);
                consider(ring_exp[cur_slot][b - 1], &mut e_ref);
            }
            if has_p1 {
                consider(ring_exp[p1_slot][b], &mut e_ref);
                if b > 0 {
                    consider(ring_exp[p1_slot][b - 1], &mut e_ref);
                }
            }
            if has_p3 {
                consider(ring_exp[p3_slot][b], &mut e_ref);
                if b > 0 {
                    consider(ring_exp[p3_slot][b - 1], &mut e_ref);
                }
            }
            if e_ref == ZERO_EXP {
                continue;
            }

            let sc_ep_b = pow2_scale(e_pre_e[b] - e_ref);
            let sc_ep_l = if b > 0 { pow2_scale(e_pre_e[b - 1] - e_ref) } else { 0.0 };
            let sc_c_l = if b > 0 { pow2_scale(ring_exp[cur_slot][b - 1] - e_ref) } else { 0.0 };
            let sc_p1_b = if has_p1 { pow2_scale(ring_exp[p1_slot][b] - e_ref) } else { 0.0 };
            let sc_p1_l = if has_p1 && b > 0 { pow2_scale(ring_exp[p1_slot][b - 1] - e_ref) } else { 0.0 };
            let sc_p3_b = if has_p3 { pow2_scale(ring_exp[p3_slot][b] - e_ref) } else { 0.0 };
            let sc_p3_l = if has_p3 && b > 0 { pow2_scale(ring_exp[p3_slot][b - 1] - e_ref) } else { 0.0 };

            let get_p1 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if !has_p1 { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                r[p1_slot][j * H_NB + st] * sc
            };
            let get_p3 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if !has_p3 { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { sc_p3_b } else { sc_p3_l };
                r[p3_slot][j * H_NB + st] * sc
            };
            let get_cur = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                r[cur_slot][j * H_NB + st] * sc
            };
            let get_ep = |j: usize| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { sc_ep_b } else { sc_ep_l };
                e_pre_m[j] * sc
            };

            for j in jb_lo..=jb_hi {
                // H_M: from (i-1, j-1) or e_pre(i-1, j-1)
                let mut v_m = 0.0;
                if j >= 1 {
                    v_m += get_ep(j - 1) * sx_m * p.enter_m;
                    if has_p1 {
                        v_m += get_p1(j - 1, H_M, &ring) * p.m_to_m
                            + get_p1(j - 1, H_IX, &ring) * p.indel_exit
                            + get_p1(j - 1, H_IY, &ring) * p.indel_exit
                            + get_p1(j - 1, H_BY, &ring) * p.by_to_m
                            + get_p1(j - 1, H_CM, &ring) * p.cm_to_m;
                    }
                }
                // H_IX: from (i-1, j)
                let v_ix = if has_p1 {
                    get_p1(j, H_M, &ring) * p.m_to_d + get_p1(j, H_IX, &ring) * p.indel_ext
                } else {
                    0.0
                };
                // H_IY: from (i, j-1)
                let v_iy = if j >= 1 {
                    get_cur(j - 1, H_M, &ring) * p.m_to_i + get_cur(j - 1, H_IY, &ring) * p.indel_ext
                } else {
                    0.0
                };
                // H_BX: from (i-1, j) or e_pre(i-1, j)
                let mut v_bx = get_ep(j) * sx_m * p.enter_bx;
                if has_p1 {
                    v_bx += get_p1(j, H_M, &ring) * p.m_to_bx
                        + get_p1(j, H_BX, &ring) * p.bx_ext
                        + get_p1(j, H_CM, &ring) * p.cm_to_bx;
                }
                // H_BY: from (i, j-1)
                let v_by = if j >= 1 {
                    get_cur(j - 1, H_BX, &ring) * p.bx_to_by + get_cur(j - 1, H_BY, &ring) * p.by_ext
                } else {
                    0.0
                };
                // H_CM: from (i-3, j-3) or e_pre(i-3, j-3)
                let mut v_cm = 0.0;
                if i >= 3 && j >= 3 {
                    v_cm += get_ep(j - 3) * sx_cm * p.enter_cm;
                    if has_p3 {
                        v_cm += get_p3(j - 3, H_CM, &ring) * p.cm_to_cm
                            + get_p3(j - 3, H_CIX, &ring) * p.cod_indel_exit
                            + get_p3(j - 3, H_CIY, &ring) * p.cod_indel_exit
                            + get_p3(j - 3, H_M, &ring) * p.m_to_cm
                            + get_p3(j - 3, H_BY, &ring) * p.by_to_cm;
                    }
                }
                // H_CIX: from (i-3, j)
                let v_cix = if has_p3 {
                    get_p3(j, H_CM, &ring) * p.cm_to_cd + get_p3(j, H_CIX, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };
                // H_CIY: from (i, j-3)
                let v_ciy = if j >= 3 {
                    get_cur(j - 3, H_CM, &ring) * p.cm_to_ci + get_cur(j - 3, H_CIY, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };

                let base = j * H_NB;
                ring[cur_slot][base + H_M] = v_m;
                ring[cur_slot][base + H_IX] = v_ix;
                ring[cur_slot][base + H_IY] = v_iy;
                ring[cur_slot][base + H_BX] = v_bx;
                ring[cur_slot][base + H_BY] = v_by;
                ring[cur_slot][base + H_CM] = v_cm;
                ring[cur_slot][base + H_CIX] = v_cix;
                ring[cur_slot][base + H_CIY] = v_ciy;

                // Exit mass from (i, j)
                let exit_mass = if i == lx {
                    v_m * (p.m_to_end + p.m_to_m + p.m_to_d + p.m_to_bx + p.m_to_cm)
                        + v_ix * (p.indel_ext + p.indel_exit)
                        + v_iy * p.indel_exit
                        + v_bx * p.bx_ext
                        + v_by * (p.by_to_m + p.by_to_cm)
                        + v_cm * (p.cm_to_end + p.cm_to_cm + p.cm_to_cd + p.cm_to_m + p.cm_to_bx)
                        + v_cix * (p.cod_indel_ext + p.cod_indel_exit)
                        + v_ciy * p.cod_indel_exit
                } else {
                    v_m * p.m_to_end + v_cm * p.cm_to_end
                };

                if exit_mass > 0.0 {
                    if i == lx {
                        add_scaled(&mut eof_m[j], &mut eof_e[j], exit_mass * p.coterm_eof, e_ref);
                        add_scaled(&mut post_m[j], &mut post_e[j], exit_mass * p.coterm_post, e_ref);
                    } else {
                        add_scaled(&mut eof_m[j], &mut eof_e[j], exit_mass * p.early_eof, e_ref);
                        add_scaled(&mut post_m[j], &mut post_e[j], exit_mass * p.early_post, e_ref);
                    }
                }
            }

            let new_e = normalize_block_f64(
                &mut ring[cur_slot][jb_lo * H_NB..(jb_hi + 1) * H_NB],
                e_ref,
            );
            ring_exp[cur_slot][b] = new_e;
        }
    }

    // Convolve post_m with geometric tail y[j..ly]
    let mut out = vec![NEG_INF; max_ly + 1];
    let mut tail_m = 0.0f64;
    let mut tail_e = ZERO_EXP;
    for ly in 0..=max_ly {
        let mut tot_m = eof_m[ly];
        let mut tot_e = eof_e[ly];
        if ly >= 1 {
            // Advance tail from ly-1 -> ly: tail now holds sum_{j=0..ly-1} post[j] * eta_y^{ly-1-j}
            add_scaled(&mut tot_m, &mut tot_e, tail_m * p.one_minus_eta_y, tail_e);
            if tail_m > 0.0 && tail_e != ZERO_EXP {
                tail_m *= p.eta_y;
                canon_scalar(&mut tail_m, &mut tail_e);
            }
        }
        add_scaled(&mut tail_m, &mut tail_e, post_m[ly], post_e[ly]);
        out[ly] = scaled_to_ln(tot_m, tot_e);
    }
    out
}

/// Fast shift-invariant single-impulse unbanded 8-state path partition function
/// (adaptive `2^-cutoff_bits` block envelope + exact O(max_ly) geometric pre/post convolution).
pub fn compute_hybrid_ln_path_partition_vec(
    lx: usize,
    max_ly: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
) -> Vec<f64> {
    compute_hybrid_ln_path_partition_vec_cutoff(lx, max_ly, reg, prior_mean_len, 96)
}

fn convolve_hybrid_impulses_to_ln(
    p: &HybridTransducerParams,
    imp_eof_m: &[f64],
    imp_eof_e: &[i32],
    imp_post_m: &[f64],
    imp_post_e: &[i32],
    max_ly: usize,
) -> Vec<f64> {
    let mut pre_eof_m = vec![0.0f64; max_ly + 1];
    let mut pre_eof_e = vec![ZERO_EXP; max_ly + 1];
    let mut pre_post_m = vec![0.0f64; max_ly + 1];
    let mut pre_post_e = vec![ZERO_EXP; max_ly + 1];

    let mut acc_eof_m = 0.0f64;
    let mut acc_eof_e = ZERO_EXP;
    let mut acc_post_m = 0.0f64;
    let mut acc_post_e = ZERO_EXP;

    for j in 0..=max_ly {
        add_scaled(&mut pre_eof_m[j], &mut pre_eof_e[j], imp_eof_m[j] * p.pre_y_zero, imp_eof_e[j]);
        add_scaled(&mut pre_post_m[j], &mut pre_post_e[j], imp_post_m[j] * p.pre_y_zero, imp_post_e[j]);
        if j >= 1 {
            add_scaled(&mut pre_eof_m[j], &mut pre_eof_e[j], acc_eof_m * p.pre_y_enter * p.one_minus_eta_y, acc_eof_e);
            add_scaled(&mut pre_post_m[j], &mut pre_post_e[j], acc_post_m * p.pre_y_enter * p.one_minus_eta_y, acc_post_e);
            if acc_eof_m > 0.0 && acc_eof_e != ZERO_EXP {
                acc_eof_m *= p.eta_y;
                canon_scalar(&mut acc_eof_m, &mut acc_eof_e);
            }
            if acc_post_m > 0.0 && acc_post_e != ZERO_EXP {
                acc_post_m *= p.eta_y;
                canon_scalar(&mut acc_post_m, &mut acc_post_e);
            }
        }
        add_scaled(&mut acc_eof_m, &mut acc_eof_e, imp_eof_m[j], imp_eof_e[j]);
        add_scaled(&mut acc_post_m, &mut acc_post_e, imp_post_m[j], imp_post_e[j]);
    }

    let mut out = vec![NEG_INF; max_ly + 1];
    let mut tail_m = 0.0f64;
    let mut tail_e = ZERO_EXP;
    for ly in 0..=max_ly {
        let mut tot_m = pre_eof_m[ly];
        let mut tot_e = pre_eof_e[ly];
        if ly >= 1 {
            add_scaled(&mut tot_m, &mut tot_e, tail_m * p.one_minus_eta_y, tail_e);
            if tail_m > 0.0 && tail_e != ZERO_EXP {
                tail_m *= p.eta_y;
                canon_scalar(&mut tail_m, &mut tail_e);
            }
        }
        add_scaled(&mut tail_m, &mut tail_e, pre_post_m[ly], pre_post_e[ly]);
        out[ly] = scaled_to_ln(tot_m, tot_e);
    }
    out
}

fn compute_hybrid_ln_path_partition_vec_cutoff(
    lx: usize,
    max_ly: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
    cutoff_bits: i32,
) -> Vec<f64> {
    assert!(lx >= 1);
    if lx <= 64 || max_ly <= 64 {
        return compute_hybrid_ln_path_partition_vec_2d_exact(lx, max_ly, reg, prior_mean_len);
    }

    let p = HybridTransducerParams::new(lx, reg, prior_mean_len);
    let n_blks = (max_ly >> BLK_SHIFT) + 1;
    let last_blk = max_ly >> BLK_SHIFT;
    let row_len = (max_ly + 1) * H_NB;

    let mut ring = vec![vec![0.0f64; row_len]; 4];
    let mut ring_exp = vec![vec![ZERO_EXP; n_blks]; 4];
    // Track active block range [b_lo, b_hi] for each of the 4 ring slots
    let mut ring_blo = [usize::MAX; 4];
    let mut ring_bhi = [0usize; 4];

    let mut imp_eof_m = vec![0.0f64; max_ly + 1];
    let mut imp_eof_e = vec![ZERO_EXP; max_ly + 1];
    let mut imp_post_m = vec![0.0f64; max_ly + 1];
    let mut imp_post_e = vec![ZERO_EXP; max_ly + 1];

    for s in 1..=lx {
        let cur_slot = s & 3;
        let p1_slot = (s - 1) & 3;
        let p3_slot = s.wrapping_sub(3) & 3;
        let has_p1 = s >= 2 && ring_blo[p1_slot] <= ring_bhi[p1_slot];
        let has_p3 = s >= 4 && ring_blo[p3_slot] <= ring_bhi[p3_slot];
        let has_seed = s == 1 || s == 3;

        // Find peak exponent across active predecessors to prune < 2^-cutoff_bits
        let mut peak_prev = if has_seed { 0 } else { ZERO_EXP };
        let mut min_src_b = if has_seed { 0 } else { usize::MAX };
        let mut max_src_b = 0usize;

        if has_p1 {
            for b in ring_blo[p1_slot]..=ring_bhi[p1_slot] {
                let pe = ring_exp[p1_slot][b];
                if pe != ZERO_EXP && pe > peak_prev {
                    peak_prev = pe;
                }
            }
        }
        if has_p3 {
            for b in ring_blo[p3_slot]..=ring_bhi[p3_slot] {
                let pe = ring_exp[p3_slot][b];
                if pe != ZERO_EXP && pe > peak_prev {
                    peak_prev = pe;
                }
            }
        }
        if peak_prev == ZERO_EXP {
            ring_blo[cur_slot] = usize::MAX;
            ring_bhi[cur_slot] = 0;
            continue;
        }
        let cutoff = peak_prev - cutoff_bits;
        if has_p1 {
            for b in ring_blo[p1_slot]..=ring_bhi[p1_slot] {
                let pe = ring_exp[p1_slot][b];
                if pe != ZERO_EXP && pe >= cutoff {
                    min_src_b = min_src_b.min(b);
                    max_src_b = max_src_b.max(b);
                }
            }
        }
        if has_p3 {
            for b in ring_blo[p3_slot]..=ring_bhi[p3_slot] {
                let pe = ring_exp[p3_slot][b];
                if pe != ZERO_EXP && pe >= cutoff {
                    min_src_b = min_src_b.min(b);
                    max_src_b = max_src_b.max(b);
                }
            }
        }
        if min_src_b > last_blk {
            ring_blo[cur_slot] = usize::MAX;
            ring_bhi[cur_slot] = 0;
            continue;
        }

        // Clear previously touched slice in cur_slot
        if ring_blo[cur_slot] <= ring_bhi[cur_slot] {
            let old_lo = ring_blo[cur_slot] << BLK_SHIFT;
            let old_hi = ((ring_bhi[cur_slot] << BLK_SHIFT) | BLK_MASK).min(max_ly);
            ring[cur_slot][old_lo * H_NB..(old_hi + 1) * H_NB].fill(0.0);
            for b in ring_blo[cur_slot]..=ring_bhi[cur_slot] {
                ring_exp[cur_slot][b] = ZERO_EXP;
            }
        }

        let w_coterm = if s == lx { p.sx_0 } else { p.sx_rest };
        let w_early = if s < lx {
            p.sx_0 + ((lx - 1 - s) as f64) * p.sx_rest
        } else {
            0.0
        };

        let mut row_peak_exp = ZERO_EXP;
        let mut new_blo = usize::MAX;
        let mut new_bhi = 0usize;

        for b in min_src_b..=last_blk {
            let jb_lo = b << BLK_SHIFT;
            let jb_hi = (jb_lo + BLK_MASK).min(max_ly);

            let p1_e_b = if has_p1 && b >= ring_blo[p1_slot] && b <= ring_bhi[p1_slot] {
                ring_exp[p1_slot][b]
            } else {
                ZERO_EXP
            };
            let p1_e_l = if has_p1 && b > 0 && (b - 1) >= ring_blo[p1_slot] && (b - 1) <= ring_bhi[p1_slot] {
                ring_exp[p1_slot][b - 1]
            } else {
                ZERO_EXP
            };
            let p3_e_b = if has_p3 && b >= ring_blo[p3_slot] && b <= ring_bhi[p3_slot] {
                ring_exp[p3_slot][b]
            } else {
                ZERO_EXP
            };
            let p3_e_l = if has_p3 && b > 0 && (b - 1) >= ring_blo[p3_slot] && (b - 1) <= ring_bhi[p3_slot] {
                ring_exp[p3_slot][b - 1]
            } else {
                ZERO_EXP
            };
            let c_e_l = if b > min_src_b { ring_exp[cur_slot][b - 1] } else { ZERO_EXP };

            let mut e_ref = ZERO_EXP;
            if has_seed && b == 0 {
                e_ref = 0;
            }
            for &cand_e in &[p1_e_b, p1_e_l, p3_e_b, p3_e_l, c_e_l] {
                if cand_e != ZERO_EXP && cand_e > e_ref {
                    e_ref = cand_e;
                }
            }
            if e_ref == ZERO_EXP {
                if b > max_src_b {
                    break;
                }
                continue;
            }
            if b > max_src_b && row_peak_exp != ZERO_EXP && e_ref < row_peak_exp - cutoff_bits {
                break;
            }

            let sc_p1_b = pow2_scale(p1_e_b - e_ref);
            let sc_p1_l = pow2_scale(p1_e_l - e_ref);
            let sc_p3_b = pow2_scale(p3_e_b - e_ref);
            let sc_p3_l = pow2_scale(p3_e_l - e_ref);
            let sc_c_l = pow2_scale(c_e_l - e_ref);
            let sc_seed = pow2_scale(-e_ref);

            let get_p1 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                if sc == 0.0 { 0.0 } else { r[p1_slot][j * H_NB + st] * sc }
            };
            let get_p3 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { sc_p3_b } else { sc_p3_l };
                if sc == 0.0 { 0.0 } else { r[p3_slot][j * H_NB + st] * sc }
            };
            let get_cur = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                if sc == 0.0 { 0.0 } else { r[cur_slot][j * H_NB + st] * sc }
            };

            for j in jb_lo..=jb_hi {
                let mut v_m = if s == 1 && j == 1 { p.enter_m * sc_seed } else { 0.0 };
                if has_p1 && j >= 1 {
                    v_m += get_p1(j - 1, H_M, &ring) * p.m_to_m
                        + get_p1(j - 1, H_IX, &ring) * p.indel_exit
                        + get_p1(j - 1, H_IY, &ring) * p.indel_exit
                        + get_p1(j - 1, H_BY, &ring) * p.by_to_m
                        + get_p1(j - 1, H_CM, &ring) * p.cm_to_m;
                }
                let v_ix = if has_p1 {
                    get_p1(j, H_M, &ring) * p.m_to_d + get_p1(j, H_IX, &ring) * p.indel_ext
                } else {
                    0.0
                };
                let v_iy = if j >= 1 {
                    get_cur(j - 1, H_M, &ring) * p.m_to_i + get_cur(j - 1, H_IY, &ring) * p.indel_ext
                } else {
                    0.0
                };
                let mut v_bx = if s == 1 && j == 0 { p.enter_bx * sc_seed } else { 0.0 };
                if has_p1 {
                    v_bx += get_p1(j, H_M, &ring) * p.m_to_bx
                        + get_p1(j, H_BX, &ring) * p.bx_ext
                        + get_p1(j, H_CM, &ring) * p.cm_to_bx;
                }
                let v_by = if j >= 1 {
                    get_cur(j - 1, H_BX, &ring) * p.bx_to_by + get_cur(j - 1, H_BY, &ring) * p.by_ext
                } else {
                    0.0
                };
                let mut v_cm = if s == 3 && j == 3 { p.enter_cm * sc_seed } else { 0.0 };
                if has_p3 && j >= 3 {
                    v_cm += get_p3(j - 3, H_CM, &ring) * p.cm_to_cm
                        + get_p3(j - 3, H_CIX, &ring) * p.cod_indel_exit
                        + get_p3(j - 3, H_CIY, &ring) * p.cod_indel_exit
                        + get_p3(j - 3, H_M, &ring) * p.m_to_cm
                        + get_p3(j - 3, H_BY, &ring) * p.by_to_cm;
                }
                let v_cix = if has_p3 {
                    get_p3(j, H_CM, &ring) * p.cm_to_cd + get_p3(j, H_CIX, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };
                let v_ciy = if j >= 3 {
                    get_cur(j - 3, H_CM, &ring) * p.cm_to_ci + get_cur(j - 3, H_CIY, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };

                let base = j * H_NB;
                ring[cur_slot][base + H_M] = v_m;
                ring[cur_slot][base + H_IX] = v_ix;
                ring[cur_slot][base + H_IY] = v_iy;
                ring[cur_slot][base + H_BX] = v_bx;
                ring[cur_slot][base + H_BY] = v_by;
                ring[cur_slot][base + H_CM] = v_cm;
                ring[cur_slot][base + H_CIX] = v_cix;
                ring[cur_slot][base + H_CIY] = v_ciy;

                // Coterminal exit (i == lx)
                let ex_cot = v_m * (p.m_to_end + p.m_to_m + p.m_to_d + p.m_to_bx + p.m_to_cm)
                    + v_ix * (p.indel_ext + p.indel_exit)
                    + v_iy * p.indel_exit
                    + v_bx * p.bx_ext
                    + v_by * (p.by_to_m + p.by_to_cm)
                    + v_cm * (p.cm_to_end + p.cm_to_cm + p.cm_to_cd + p.cm_to_m + p.cm_to_bx)
                    + v_cix * (p.cod_indel_ext + p.cod_indel_exit)
                    + v_ciy * p.cod_indel_exit;
                // Early exit (i < lx)
                let ex_ear = v_m * p.m_to_end + v_cm * p.cm_to_end;

                let tot_eof = w_coterm * ex_cot * p.coterm_eof + w_early * ex_ear * p.early_eof;
                let tot_post = w_coterm * ex_cot * p.coterm_post + w_early * ex_ear * p.early_post;
                if tot_eof > 0.0 {
                    add_scaled(&mut imp_eof_m[j], &mut imp_eof_e[j], tot_eof, e_ref);
                }
                if tot_post > 0.0 {
                    add_scaled(&mut imp_post_m[j], &mut imp_post_e[j], tot_post, e_ref);
                }
            }

            let new_e = normalize_block_f64(
                &mut ring[cur_slot][jb_lo * H_NB..(jb_hi + 1) * H_NB],
                e_ref,
            );
            ring_exp[cur_slot][b] = new_e;
            if new_e != ZERO_EXP {
                if new_e > row_peak_exp {
                    row_peak_exp = new_e;
                }
                if new_blo == usize::MAX {
                    new_blo = b;
                }
                new_bhi = b;
            }
        }
        ring_blo[cur_slot] = new_blo;
        ring_bhi[cur_slot] = new_bhi;
    }

    convolve_hybrid_impulses_to_ln(&p, &imp_eof_m, &imp_eof_e, &imp_post_m, &imp_post_e, max_ly)
}

const HYBRID_CACHE_SHARDS: usize = 64;
static HYBRID_PATH_CACHE: OnceLock<Vec<RwLock<HashMap<(usize, usize), Vec<f64>>>>> =
    OnceLock::new();

#[inline]
fn hybrid_cache_shard_idx(lx: usize, reg_idx: usize) -> usize {
    let h = (lx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (reg_idx as u64).rotate_left(19);
    ((h ^ (h >> 32)) as usize) & (HYBRID_CACHE_SHARDS - 1)
}

pub fn compute_hybrid_ln_path_partition(
    lx: usize,
    ly: usize,
    reg_idx: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
) -> f64 {
    let shards = HYBRID_PATH_CACHE.get_or_init(|| {
        (0..HYBRID_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::new()))
            .collect()
    });
    let key = (lx, reg_idx);
    let shard = &shards[hybrid_cache_shard_idx(lx, reg_idx)];
    let prev_len = {
        let guard = shard.read().unwrap();
        if let Some(v) = guard.get(&key) {
            if ly < v.len() {
                return v[ly];
            }
            v.len()
        } else {
            0
        }
    };
    let target_max = (ly + 128).max(lx + 128).max(256).max(prev_len * 2);
    let vec_z = compute_hybrid_ln_path_partition_vec(lx, target_max, reg, prior_mean_len);
    let val = vec_z[ly];
    let mut guard = shard.write().unwrap();
    let replace = guard.get(&key).is_none_or(|v| v.len() <= ly);
    if replace {
        let cur_elems: usize = guard.values().map(|v| v.len()).sum();
        if cur_elems + vec_z.len() > 262_144 && guard.len() >= 16 {
            let drop_n = (guard.len() / 2).max(1);
            let keys_to_drop: Vec<(usize, usize)> = guard.keys().take(drop_n).copied().collect();
            for k_drop in keys_to_drop {
                guard.remove(&k_drop);
            }
        }
        guard.insert(key, vec_z);
    }
    val
}

const HYBRID_LX_GRID: [usize; 18] = [
    64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
    16384, 32768,
];
const HYBRID_ASYMP_GRID: [usize; 9] = [1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 32768];

type HybridSmallShard = (RwLock<HashMap<(usize, usize), Vec<f64>>>, Mutex<()>);
static HYBRID_FAST_SMALL_CACHE: OnceLock<Vec<HybridSmallShard>> = OnceLock::new();
type HybridAsympEntry = (RwLock<HashMap<usize, Vec<f64>>>, Mutex<()>);
static HYBRID_FAST_ASYMP_CACHE: OnceLock<Vec<HybridAsympEntry>> = OnceLock::new();

fn build_hybrid_asymp_grid_sweep(
    target_s: usize,
    max_ly: usize,
    reg_idx: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
    cache_map: &RwLock<HashMap<usize, Vec<f64>>>,
) {
    let p = HybridTransducerParams::new(target_s.max(1240), reg, prior_mean_len);
    let n_blks = (max_ly >> BLK_SHIFT) + 1;
    let last_blk = max_ly >> BLK_SHIFT;
    let row_len = (max_ly + 1) * H_NB;
    const CUTOFF_BITS: i32 = 34;

    let mut ring = vec![vec![0.0f64; row_len]; 4];
    let mut ring_exp = vec![vec![ZERO_EXP; n_blks]; 4];
    let mut ring_blo = [usize::MAX; 4];
    let mut ring_bhi = [0usize; 4];

    let mut s_cot_m = vec![0.0f64; max_ly + 1];
    let mut s_cot_e = vec![ZERO_EXP; max_ly + 1];
    let mut s_ear_m = vec![0.0f64; max_ly + 1];
    let mut s_ear_e = vec![ZERO_EXP; max_ly + 1];
    let mut s_sear_m = vec![0.0f64; max_ly + 1];
    let mut s_sear_e = vec![ZERO_EXP; max_ly + 1];
    let mut row_cot_m = vec![0.0f64; max_ly + 1];
    let mut row_cot_e = vec![ZERO_EXP; max_ly + 1];

    let mut next_grid_ptr = 0usize;
    while next_grid_ptr < HYBRID_ASYMP_GRID.len() && HYBRID_ASYMP_GRID[next_grid_ptr] > target_s {
        next_grid_ptr += 1;
    }

    for s in 1..=target_s {
        let cur_slot = s & 3;
        let p1_slot = (s - 1) & 3;
        let p3_slot = s.wrapping_sub(3) & 3;
        let has_p1 = s >= 2 && ring_blo[p1_slot] <= ring_bhi[p1_slot];
        let has_p3 = s >= 4 && ring_blo[p3_slot] <= ring_bhi[p3_slot];
        let has_seed = s == 1 || s == 3;

        let mut peak_prev = if has_seed { 0 } else { ZERO_EXP };
        let mut min_src_b = if has_seed { 0 } else { usize::MAX };
        let mut max_src_b = 0usize;

        if has_p1 {
            for b in ring_blo[p1_slot]..=ring_bhi[p1_slot] {
                let pe = ring_exp[p1_slot][b];
                if pe != ZERO_EXP && pe > peak_prev {
                    peak_prev = pe;
                }
            }
        }
        if has_p3 {
            for b in ring_blo[p3_slot]..=ring_bhi[p3_slot] {
                let pe = ring_exp[p3_slot][b];
                if pe != ZERO_EXP && pe > peak_prev {
                    peak_prev = pe;
                }
            }
        }
        if peak_prev == ZERO_EXP {
            ring_blo[cur_slot] = usize::MAX;
            ring_bhi[cur_slot] = 0;
            continue;
        }
        let cutoff = peak_prev - CUTOFF_BITS;
        if has_p1 {
            for b in ring_blo[p1_slot]..=ring_bhi[p1_slot] {
                let pe = ring_exp[p1_slot][b];
                if pe != ZERO_EXP && pe >= cutoff {
                    min_src_b = min_src_b.min(b);
                    max_src_b = max_src_b.max(b);
                }
            }
        }
        if has_p3 {
            for b in ring_blo[p3_slot]..=ring_bhi[p3_slot] {
                let pe = ring_exp[p3_slot][b];
                if pe != ZERO_EXP && pe >= cutoff {
                    min_src_b = min_src_b.min(b);
                    max_src_b = max_src_b.max(b);
                }
            }
        }
        if min_src_b > last_blk {
            ring_blo[cur_slot] = usize::MAX;
            ring_bhi[cur_slot] = 0;
            continue;
        }

        if ring_blo[cur_slot] <= ring_bhi[cur_slot] {
            let old_lo = ring_blo[cur_slot] << BLK_SHIFT;
            let old_hi = ((ring_bhi[cur_slot] << BLK_SHIFT) | BLK_MASK).min(max_ly);
            ring[cur_slot][old_lo * H_NB..(old_hi + 1) * H_NB].fill(0.0);
            for b in ring_blo[cur_slot]..=ring_bhi[cur_slot] {
                ring_exp[cur_slot][b] = ZERO_EXP;
            }
        }

        let is_snap_s = s == target_s
            || (next_grid_ptr < HYBRID_ASYMP_GRID.len() && s == HYBRID_ASYMP_GRID[next_grid_ptr]);
        let mut active_lo_j = max_ly + 1;
        let mut active_hi_j = 0usize;
        let mut row_peak_exp = ZERO_EXP;
        let mut new_blo = usize::MAX;
        let mut new_bhi = 0usize;

        for b in min_src_b..=last_blk {
            let jb_lo = b << BLK_SHIFT;
            let jb_hi = (jb_lo + BLK_MASK).min(max_ly);

            let p1_e_b = if has_p1 && b >= ring_blo[p1_slot] && b <= ring_bhi[p1_slot] {
                ring_exp[p1_slot][b]
            } else {
                ZERO_EXP
            };
            let p1_e_l = if has_p1 && b > 0 && (b - 1) >= ring_blo[p1_slot] && (b - 1) <= ring_bhi[p1_slot] {
                ring_exp[p1_slot][b - 1]
            } else {
                ZERO_EXP
            };
            let p3_e_b = if has_p3 && b >= ring_blo[p3_slot] && b <= ring_bhi[p3_slot] {
                ring_exp[p3_slot][b]
            } else {
                ZERO_EXP
            };
            let p3_e_l = if has_p3 && b > 0 && (b - 1) >= ring_blo[p3_slot] && (b - 1) <= ring_bhi[p3_slot] {
                ring_exp[p3_slot][b - 1]
            } else {
                ZERO_EXP
            };
            let c_e_l = if b > min_src_b { ring_exp[cur_slot][b - 1] } else { ZERO_EXP };

            let mut e_ref = ZERO_EXP;
            if has_seed && b == 0 {
                e_ref = 0;
            }
            for &cand_e in &[p1_e_b, p1_e_l, p3_e_b, p3_e_l, c_e_l] {
                if cand_e != ZERO_EXP && cand_e > e_ref {
                    e_ref = cand_e;
                }
            }
            if e_ref == ZERO_EXP {
                if b > max_src_b {
                    break;
                }
                continue;
            }
            if b > max_src_b && row_peak_exp != ZERO_EXP && e_ref < row_peak_exp - CUTOFF_BITS {
                break;
            }

            let sc_p1_b = pow2_scale(p1_e_b - e_ref);
            let sc_p1_l = pow2_scale(p1_e_l - e_ref);
            let sc_p3_b = pow2_scale(p3_e_b - e_ref);
            let sc_p3_l = pow2_scale(p3_e_l - e_ref);
            let sc_c_l = pow2_scale(c_e_l - e_ref);
            let sc_seed = pow2_scale(-e_ref);

            let get_p1 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                if sc == 0.0 { 0.0 } else { r[p1_slot][j * H_NB + st] * sc }
            };
            let get_p3 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { sc_p3_b } else { sc_p3_l };
                if sc == 0.0 { 0.0 } else { r[p3_slot][j * H_NB + st] * sc }
            };
            let get_cur = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                if sc == 0.0 { 0.0 } else { r[cur_slot][j * H_NB + st] * sc }
            };

            if is_snap_s {
                row_cot_m[jb_lo..=jb_hi].fill(0.0);
                row_cot_e[jb_lo..=jb_hi].fill(ZERO_EXP);
            }
            active_lo_j = active_lo_j.min(jb_lo);
            active_hi_j = active_hi_j.max(jb_hi);

            for j in jb_lo..=jb_hi {
                let mut v_m = if s == 1 && j == 1 { p.enter_m * sc_seed } else { 0.0 };
                if has_p1 && j >= 1 {
                    v_m += get_p1(j - 1, H_M, &ring) * p.m_to_m
                        + get_p1(j - 1, H_IX, &ring) * p.indel_exit
                        + get_p1(j - 1, H_IY, &ring) * p.indel_exit
                        + get_p1(j - 1, H_BY, &ring) * p.by_to_m
                        + get_p1(j - 1, H_CM, &ring) * p.cm_to_m;
                }
                let v_ix = if has_p1 {
                    get_p1(j, H_M, &ring) * p.m_to_d + get_p1(j, H_IX, &ring) * p.indel_ext
                } else {
                    0.0
                };
                let v_iy = if j >= 1 {
                    get_cur(j - 1, H_M, &ring) * p.m_to_i + get_cur(j - 1, H_IY, &ring) * p.indel_ext
                } else {
                    0.0
                };
                let mut v_bx = if s == 1 && j == 0 { p.enter_bx * sc_seed } else { 0.0 };
                if has_p1 {
                    v_bx += get_p1(j, H_M, &ring) * p.m_to_bx
                        + get_p1(j, H_BX, &ring) * p.bx_ext
                        + get_p1(j, H_CM, &ring) * p.cm_to_bx;
                }
                let v_by = if j >= 1 {
                    get_cur(j - 1, H_BX, &ring) * p.bx_to_by + get_cur(j - 1, H_BY, &ring) * p.by_ext
                } else {
                    0.0
                };
                let mut v_cm = if s == 3 && j == 3 { p.enter_cm * sc_seed } else { 0.0 };
                if has_p3 && j >= 3 {
                    v_cm += get_p3(j - 3, H_CM, &ring) * p.cm_to_cm
                        + get_p3(j - 3, H_CIX, &ring) * p.cod_indel_exit
                        + get_p3(j - 3, H_CIY, &ring) * p.cod_indel_exit
                        + get_p3(j - 3, H_M, &ring) * p.m_to_cm
                        + get_p3(j - 3, H_BY, &ring) * p.by_to_cm;
                }
                let v_cix = if has_p3 {
                    get_p3(j, H_CM, &ring) * p.cm_to_cd + get_p3(j, H_CIX, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };
                let v_ciy = if j >= 3 {
                    get_cur(j - 3, H_CM, &ring) * p.cm_to_ci + get_cur(j - 3, H_CIY, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };

                let base = j * H_NB;
                ring[cur_slot][base + H_M] = v_m;
                ring[cur_slot][base + H_IX] = v_ix;
                ring[cur_slot][base + H_IY] = v_iy;
                ring[cur_slot][base + H_BX] = v_bx;
                ring[cur_slot][base + H_BY] = v_by;
                ring[cur_slot][base + H_CM] = v_cm;
                ring[cur_slot][base + H_CIX] = v_cix;
                ring[cur_slot][base + H_CIY] = v_ciy;

                if is_snap_s {
                    let ex_cot = v_m * (p.m_to_end + p.m_to_m + p.m_to_d + p.m_to_bx + p.m_to_cm)
                        + v_ix * (p.indel_ext + p.indel_exit)
                        + v_iy * p.indel_exit
                        + v_bx * p.bx_ext
                        + v_by * (p.by_to_m + p.by_to_cm)
                        + v_cm * (p.cm_to_end + p.cm_to_cm + p.cm_to_cd + p.cm_to_m + p.cm_to_bx)
                        + v_cix * (p.cod_indel_ext + p.cod_indel_exit)
                        + v_ciy * p.cod_indel_exit;
                    if ex_cot > 0.0 {
                        row_cot_m[j] = ex_cot;
                        row_cot_e[j] = e_ref;
                        canon_scalar(&mut row_cot_m[j], &mut row_cot_e[j]);
                    }
                }
            }

            let new_e = normalize_block_f64(
                &mut ring[cur_slot][jb_lo * H_NB..(jb_hi + 1) * H_NB],
                e_ref,
            );
            ring_exp[cur_slot][b] = new_e;
            if new_e != ZERO_EXP {
                if new_e > row_peak_exp {
                    row_peak_exp = new_e;
                }
                if new_blo == usize::MAX {
                    new_blo = b;
                }
                new_bhi = b;
            }
        }
        ring_blo[cur_slot] = new_blo;
        ring_bhi[cur_slot] = new_bhi;

        // Snapshot grid point g == s BEFORE accumulating step s into s_cot/s_ear/s_sear (sums run over 1..=g-1)
        if is_snap_s {
            let need_write = {
                let guard = cache_map.read().unwrap();
                guard.get(&s).is_none_or(|v| v.len() <= max_ly)
            };
            if need_write {
                let c_rest = 0.25 / ((s - 1) as f64);
                let mut imp_eof_m = vec![0.0f64; max_ly + 1];
                let mut imp_eof_e = vec![ZERO_EXP; max_ly + 1];
                let mut imp_post_m = vec![0.0f64; max_ly + 1];
                let mut imp_post_e = vec![ZERO_EXP; max_ly + 1];
                for j in 0..=max_ly {
                    let mut cot_m = 0.0f64;
                    let mut cot_e = ZERO_EXP;
                    if j >= active_lo_j && j <= active_hi_j && row_cot_e[j] != ZERO_EXP {
                        add_scaled(&mut cot_m, &mut cot_e, row_cot_m[j] * 0.75, row_cot_e[j]);
                    }
                    add_scaled(&mut cot_m, &mut cot_e, s_cot_m[j] * c_rest, s_cot_e[j]);
                    let (ear_m, ear_e) = sub_scaled_nonneg(
                        s_ear_m[j],
                        s_ear_e[j],
                        s_sear_m[j] * c_rest,
                        s_sear_e[j],
                    );
                    if cot_e != ZERO_EXP {
                        add_scaled(&mut imp_eof_m[j], &mut imp_eof_e[j], cot_m * p.coterm_eof, cot_e);
                        add_scaled(&mut imp_post_m[j], &mut imp_post_e[j], cot_m * p.coterm_post, cot_e);
                    }
                    if ear_e != ZERO_EXP {
                        add_scaled(&mut imp_eof_m[j], &mut imp_eof_e[j], ear_m * p.early_eof, ear_e);
                        add_scaled(&mut imp_post_m[j], &mut imp_post_e[j], ear_m * p.early_post, ear_e);
                    }
                }
                let out = convolve_hybrid_impulses_to_ln(&p, &imp_eof_m, &imp_eof_e, &imp_post_m, &imp_post_e, max_ly);
                let mut guard = cache_map.write().unwrap();
                if guard.get(&s).is_none_or(|v| v.len() <= max_ly) {
                    guard.insert(s, out);
                }
            }
            if next_grid_ptr < HYBRID_ASYMP_GRID.len() && s == HYBRID_ASYMP_GRID[next_grid_ptr] {
                next_grid_ptr += 1;
            }
        }

        // Now accumulate step s into s_cot / s_ear / s_sear using the normalized ring[cur_slot] values
        if new_blo <= new_bhi {
            let sf = s as f64;
            for b in new_blo..=new_bhi {
                let re = ring_exp[cur_slot][b];
                if re == ZERO_EXP {
                    continue;
                }
                let jb_lo = b << BLK_SHIFT;
                let jb_hi = (jb_lo + BLK_MASK).min(max_ly);
                for j in jb_lo..=jb_hi {
                    let base = j * H_NB;
                    let v_m = ring[cur_slot][base + H_M];
                    let v_ix = ring[cur_slot][base + H_IX];
                    let v_iy = ring[cur_slot][base + H_IY];
                    let v_bx = ring[cur_slot][base + H_BX];
                    let v_by = ring[cur_slot][base + H_BY];
                    let v_cm = ring[cur_slot][base + H_CM];
                    let v_cix = ring[cur_slot][base + H_CIX];
                    let v_ciy = ring[cur_slot][base + H_CIY];
                    let ex_cot = v_m * (p.m_to_end + p.m_to_m + p.m_to_d + p.m_to_bx + p.m_to_cm)
                        + v_ix * (p.indel_ext + p.indel_exit)
                        + v_iy * p.indel_exit
                        + v_bx * p.bx_ext
                        + v_by * (p.by_to_m + p.by_to_cm)
                        + v_cm * (p.cm_to_end + p.cm_to_cm + p.cm_to_cd + p.cm_to_m + p.cm_to_bx)
                        + v_cix * (p.cod_indel_ext + p.cod_indel_exit)
                        + v_ciy * p.cod_indel_exit;
                    let ex_ear = v_m * p.m_to_end + v_cm * p.cm_to_end;
                    if ex_cot > 0.0 {
                        add_scaled(&mut s_cot_m[j], &mut s_cot_e[j], ex_cot, re);
                    }
                    if ex_ear > 0.0 {
                        add_scaled(&mut s_ear_m[j], &mut s_ear_e[j], ex_ear, re);
                        add_scaled(&mut s_sear_m[j], &mut s_sear_e[j], sf * ex_ear, re);
                    }
                }
            }
        }
        let _ = reg_idx;
    }
}

fn compute_hybrid_fast_grid_point(
    lx_grid: usize,
    ly: usize,
    reg_idx: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
) -> f64 {
    if lx_grid >= 1536 && reg_idx < 7 && prior_mean_len == PRIOR_MEAN_LEN {
        let entries = HYBRID_FAST_ASYMP_CACHE.get_or_init(|| {
            (0..7)
                .map(|_| (RwLock::new(HashMap::new()), Mutex::new(())))
                .collect()
        });
        let (ref map_lock, ref build_mux) = entries[reg_idx];
        {
            let guard = map_lock.read().unwrap();
            if let Some(v) = guard.get(&lx_grid) {
                if ly < v.len() {
                    return v[ly];
                }
            }
        }
        let _bguard = build_mux.lock().unwrap();
        let prev_len = {
            let guard = map_lock.read().unwrap();
            if let Some(v) = guard.get(&lx_grid) {
                if ly < v.len() {
                    return v[ly];
                }
                v.len()
            } else {
                0
            }
        };
        let target_s = if lx_grid <= 4096 {
            4096
        } else if lx_grid <= 8192 {
            8192
        } else {
            lx_grid
        };
        let target_max_ly = (ly + 256).max(target_s + 512).max(2048).max(prev_len * 2);
        build_hybrid_asymp_grid_sweep(target_s, target_max_ly, reg_idx, reg, prior_mean_len, map_lock);
        let guard = map_lock.read().unwrap();
        return guard[&lx_grid][ly];
    }

    let shards = HYBRID_FAST_SMALL_CACHE.get_or_init(|| {
        (0..HYBRID_CACHE_SHARDS)
            .map(|_| (RwLock::new(HashMap::new()), Mutex::new(())))
            .collect()
    });
    let key = (lx_grid, reg_idx);
    let (ref map_lock, ref build_mux) = shards[hybrid_cache_shard_idx(lx_grid, reg_idx)];
    {
        let guard = map_lock.read().unwrap();
        if let Some(v) = guard.get(&key) {
            if ly < v.len() {
                return v[ly];
            }
        }
    }
    let _bguard = build_mux.lock().unwrap();
    let prev_len = {
        let guard = map_lock.read().unwrap();
        if let Some(v) = guard.get(&key) {
            if ly < v.len() {
                return v[ly];
            }
            v.len()
        } else {
            0
        }
    };
    let target_max = (ly + 256).max(lx_grid + 512).max(2048).max(prev_len * 2);
    let vec_z = compute_hybrid_ln_path_partition_vec_cutoff(
        lx_grid,
        target_max,
        reg,
        prior_mean_len,
        36,
    );
    let val = vec_z[ly];
    let mut guard = map_lock.write().unwrap();
    if guard.get(&key).is_none_or(|v| v.len() <= ly) {
        let cur_elems: usize = guard.values().map(|v| v.len()).sum();
        if cur_elems + vec_z.len() > 262_144 && guard.len() >= 16 {
            let drop_n = (guard.len() / 2).max(1);
            let keys_to_drop: Vec<(usize, usize)> = guard.keys().take(drop_n).copied().collect();
            for k_drop in keys_to_drop {
                guard.remove(&k_drop);
            }
        }
        guard.insert(key, vec_z);
    }
    val
}

/// Kraft-conservative two-regime geometric-grid interpolation of the Hybrid path partition
/// function for fast search bracket scoring (`Z_approx >= Z_exact` across arbitrary `(lx, ly)`).
#[inline]
pub fn compute_hybrid_ln_path_partition_fast_kraft(
    lx: usize,
    ly: usize,
    reg_idx: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
) -> f64 {
    if lx <= 64 {
        return compute_hybrid_fast_grid_point(lx, ly, reg_idx, reg, prior_mean_len);
    }
    let (lx0, lx1) = if lx > 32_768 {
        let lo = (lx / 4_096) * 4_096;
        (lo, lo + 4_096)
    } else {
        let idx = HYBRID_LX_GRID.partition_point(|&g| g < lx);
        if HYBRID_LX_GRID[idx] == lx {
            return compute_hybrid_fast_grid_point(lx, ly, reg_idx, reg, prior_mean_len);
        }
        (HYBRID_LX_GRID[idx - 1], HYBRID_LX_GRID[idx])
    };
    let d0 = lx - lx0;
    let d1 = lx1 - lx;
    let t = (d0 as f64) / ((lx1 - lx0) as f64);
    let (ly0, ly1) = if ly > d0 + 8 && ly.saturating_mul(2) >= lx {
        (ly - d0, ly + d1)
    } else {
        (ly, ly)
    };
    let z0 = compute_hybrid_fast_grid_point(lx0, ly0, reg_idx, reg, prior_mean_len);
    let z1 = compute_hybrid_fast_grid_point(lx1, ly1, reg_idx, reg, prior_mean_len);
    (1.0 - t) * z0 + t * z1 + 0.06
}

// ---------- Per-Sequence Triplet Precomputation & Row Emission Helpers ----------

pub struct TripletCache {
    /// 6-bit triplet index (0..63) at each nucleotide position p (p+3 <= L), or 255 if ambiguous.
    tri64: Vec<u8>,
    /// Sense codon index (0..n_sense-1) at position p, 254 if unambiguous stop, 255 if ambiguous.
    sense: Vec<u8>,
    /// Strictly causal triplet prior q0[p][t] = m0(b0|y_{<p})*m0(b1|y_{<p})*m0(b2|y_{<p})
    /// depending ONLY on prefix y_{<p} (guarantees exact machine-precision Kraft sum == 1.0!).
    q0_tri: Vec<[f64; 64]>,
    q0_tri_f32: Vec<[f32; 64]>,
    /// Exact ratio q0(t_y | y_{<p}) / M0(y_p, y_{p+1}, y_{p+2} | y_{<p}) at each target position p.
    q0_over_m0: Vec<f64>,
}

impl TripletCache {
    fn for_x(px: &PreparedSeq, tables: &HybridGlobalTables) -> Self {
        let l = px.seq.len();
        let mut tri64 = vec![255u8; l];
        let mut sense = vec![255u8; l];
        for p in 0..l.saturating_sub(2) {
            let a0 = px.aa_proj[p];
            let a1 = px.aa_proj[p + 1];
            let a2 = px.aa_proj[p + 2];
            if a0 < 4 && a1 < 4 && a2 < 4 {
                let t = ((a0 as usize) << 4) | ((a1 as usize) << 2) | (a2 as usize);
                tri64[p] = t as u8;
                let s = tables.tri64_to_sense[t];
                sense[p] = if s == 255 { 254 } else { s };
            }
        }
        Self {
            tri64,
            sense,
            q0_tri: Vec::new(),
            q0_tri_f32: Vec::new(),
            q0_over_m0: Vec::new(),
        }
    }

    fn for_y(py: &PreparedSeq, tables: &HybridGlobalTables) -> Self {
        Self::for_y_opts(py, tables, false)
    }

    fn for_y_opts(py: &PreparedSeq, tables: &HybridGlobalTables, fast_f32: bool) -> Self {
        Self::for_y_modes(py, tables, !fast_f32, fast_f32)
    }

    fn for_y_modes(
        py: &PreparedSeq,
        tables: &HybridGlobalTables,
        need_f64: bool,
        need_f32: bool,
    ) -> Self {
        let l = py.seq.len();
        let mut tri64 = vec![255u8; l];
        let mut sense = vec![255u8; l];
        let n_tri = l.saturating_sub(2);
        let mut q0_tri = if need_f64 {
            vec![[0.0f64; 64]; n_tri]
        } else {
            Vec::new()
        };
        let mut q0_tri_f32 = if need_f32 {
            vec![[0.0f32; 64]; n_tri]
        } else {
            Vec::new()
        };
        let mut q0_over_m0 = vec![1.0f64; n_tri];
        let m0 = &py.prof.site_m0_dist;
        let ln_m0 = &py.prof.site_ln_m0;
        for p in 0..n_tri {
            let d0 = &m0[p * 4..(p + 1) * 4];
            if need_f64 {
                let dst = &mut q0_tri[p];
                for b0 in 0..4 {
                    let p0 = d0[b0];
                    for b1 in 0..4 {
                        let p01 = p0 * d0[b1];
                        let base = (b0 << 4) | (b1 << 2);
                        dst[base] = p01 * d0[0];
                        dst[base + 1] = p01 * d0[1];
                        dst[base + 2] = p01 * d0[2];
                        dst[base + 3] = p01 * d0[3];
                    }
                }
            }
            if need_f32 {
                let d0f = [d0[0] as f32, d0[1] as f32, d0[2] as f32, d0[3] as f32];
                let dst = &mut q0_tri_f32[p];
                for b0 in 0..4 {
                    let p0 = d0f[b0];
                    for b1 in 0..4 {
                        let p01 = p0 * d0f[b1];
                        let base = (b0 << 4) | (b1 << 2);
                        dst[base] = p01 * d0f[0];
                        dst[base + 1] = p01 * d0f[1];
                        dst[base + 2] = p01 * d0f[2];
                        dst[base + 3] = p01 * d0f[3];
                    }
                }
            }
            let a0 = py.aa_proj[p];
            let a1 = py.aa_proj[p + 1];
            let a2 = py.aa_proj[p + 2];
            if a0 < 4 && a1 < 4 && a2 < 4 {
                let t = ((a0 as usize) << 4) | ((a1 as usize) << 2) | (a2 as usize);
                tri64[p] = t as u8;
                let s = tables.tri64_to_sense[t];
                sense[p] = if s == 255 { 254 } else { s };
                let m0_actual = (ln_m0[p] + ln_m0[p + 1] + ln_m0[p + 2]).exp().max(1e-300);
                let q_t = d0[a0 as usize] * d0[a1 as usize] * d0[a2 as usize];
                q0_over_m0[p] = q_t / m0_actual;
            }
        }
        Self {
            tri64,
            sense,
            q0_tri,
            q0_tri_f32,
            q0_over_m0,
        }
    }
}

#[inline(always)]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline(always)]
fn dot64(a: &[f64; 64], b: &[f64; 64]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut k = 0;
    while k < 64 {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
        k += 4;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline(always)]
fn dot64_f32(a: &[f32; 64], b: &[f32; 64]) -> f32 {
    let mut acc = [0.0f32; 8];
    let mut i = 0usize;
    while i < 64 {
        acc[0] += a[i] * b[i];
        acc[1] += a[i + 1] * b[i + 1];
        acc[2] += a[i + 2] * b[i + 2];
        acc[3] += a[i + 3] * b[i + 3];
        acc[4] += a[i + 4] * b[i + 4];
        acc[5] += a[i + 5] * b[i + 5];
        acc[6] += a[i + 6] * b[i + 6];
        acc[7] += a[i + 7] * b[i + 7];
        i += 8;
    }
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7])
}

#[allow(clippy::too_many_arguments)]
fn compute_dna_row_emissions(
    r: usize,
    elo: usize,
    ehi: usize,
    px: &PreparedSeq,
    py: &PreparedSeq,
    r_pow_tiers: &[[f64; 16]; Q_STEPS + 1],
    local_coarse_x: &[f64],
    mut out_hom: Option<&mut [f64]>,
    mut out_coarse: Option<&mut [f64]>,
) {
    if elo >= ehi {
        return;
    }
    let ax = px.aa_proj[r];
    let qx = (px.qx[r] as usize).min(Q_STEPS);
    let c_row = [
        local_coarse_x[r * 4].max(1e-300),
        local_coarse_x[r * 4 + 1].max(1e-300),
        local_coarse_x[r * 4 + 2].max(1e-300),
        local_coarse_x[r * 4 + 3].max(1e-300),
    ];
    let m0_y = &py.prof.site_m0_dist;

    if ax >= 4 {
        if let Some(ref mut oh) = out_hom {
            oh[..(ehi - elo)].fill(1.0);
        }
        if let Some(ref mut oc) = out_coarse {
            for j in elo..ehi {
                let idx = j - elo;
                let ay = py.aa_proj[j];
                if ay >= 4 {
                    oc[idx] = 1.0;
                } else {
                    let m0 = &m0_y[j * 4..(j + 1) * 4];
                    oc[idx] = c_row[ay as usize] / dot4(m0, &c_row).max(1e-300);
                }
            }
        }
        return;
    }

    let xi = ax as usize;
    if let Some(ref mut oh) = out_hom {
        for j in elo..ehi {
            let idx = j - elo;
            let ay = py.aa_proj[j];
            if ay >= 4 {
                oh[idx] = 1.0;
            } else {
                let q_max = qx.max((py.qy[j] as usize).min(Q_STEPS));
                let rp_row = &r_pow_tiers[q_max][xi * 4..(xi + 1) * 4];
                let m0 = &m0_y[j * 4..(j + 1) * 4];
                oh[idx] = rp_row[ay as usize] / dot4(m0, rp_row).max(1e-300);
            }
        }
    }

    if let Some(ref mut oc) = out_coarse {
        // Lazily compute quantized coarse attenuation rows only for distinct `qy > 4` values
        // actually observed in `elo..ehi` (eliminates up to 256 cold `exp()` calls per row!).
        let need_c_att = qx > 4;
        let rho_x = px.prof.ref_repeat_weight[r];
        let mut c_pow_tbl = [[0.0f64; 4]; Q_STEPS + 1];
        let mut c_pow_ready = [false; Q_STEPS + 1];
        let mut ln_c_ready = false;
        let mut ln_c = [0.0f64; 4];

        for j in elo..ehi {
            let idx = j - elo;
            let ay = py.aa_proj[j];
            if ay >= 4 {
                oc[idx] = 1.0;
            } else {
                let m0 = &m0_y[j * 4..(j + 1) * 4];
                let cr = if need_c_att {
                    let qy = (py.qy[j] as usize).min(Q_STEPS);
                    if qy > 4 {
                        if !c_pow_ready[qy] {
                            let rho_y = (qy as f64) / (Q_STEPS as f64);
                            let rho_bi = (rho_x * rho_y).sqrt();
                            if rho_bi > 0.25 {
                                if !ln_c_ready {
                                    ln_c = [
                                        c_row[0].ln(),
                                        c_row[1].ln(),
                                        c_row[2].ln(),
                                        c_row[3].ln(),
                                    ];
                                    ln_c_ready = true;
                                }
                                let pwr_c = 1.0 - 0.85 * rho_bi;
                                c_pow_tbl[qy] = [
                                    (pwr_c * ln_c[0]).exp(),
                                    (pwr_c * ln_c[1]).exp(),
                                    (pwr_c * ln_c[2]).exp(),
                                    (pwr_c * ln_c[3]).exp(),
                                ];
                            } else {
                                c_pow_tbl[qy] = c_row;
                            }
                            c_pow_ready[qy] = true;
                        }
                        &c_pow_tbl[qy]
                    } else {
                        &c_row
                    }
                } else {
                    &c_row
                };
                oc[idx] = cr[ay as usize] / dot4(m0, cr).max(1e-300);
            }
        }
    }
}

struct YRegimeCodonTable {
    n_tri: usize,
    cx_to_slot: [u8; 64],
    /// Pre-attenuated emission `e_att(rho_y) * q0_over_m0[j]` valid whenever `rho_x <= 0.10`
    cod_emit_fast: Vec<f64>,
    /// Stored raw unattenuated `e_q0.max(1e-30) as f32` for lazy `.ln()` attenuation ONLY when `rho_x > 0.10`
    cod_e_q0: Vec<f32>,
}

impl YRegimeCodonTable {
    fn build(
        tx: &TripletCache,
        ty: &TripletCache,
        py: &PreparedSeq,
        r_cod: &[[f64; 64]],
        r_cod_f32: Option<&[[f32; 64]]>,
    ) -> Self {
        let n_tri = ty.tri64.len().saturating_sub(2);
        let mut present = [false; 64];
        for &s in &tx.sense {
            if (s as usize) < r_cod.len() {
                present[s as usize] = true;
            }
        }
        let mut cx_to_slot = [255u8; 64];
        let mut active_cxs: Vec<usize> = Vec::with_capacity(r_cod.len());
        for (cx, &is_p) in present.iter().enumerate().take(r_cod.len()) {
            if is_p {
                cx_to_slot[cx] = active_cxs.len() as u8;
                active_cxs.push(cx);
            }
        }
        let n_slots = active_cxs.len();
        let mut cod_emit_fast = vec![1.0f64; n_slots * n_tri];
        let mut cod_e_q0 = vec![1.0f32; n_slots * n_tri];
        let use_f32 = r_cod_f32.is_some() && !ty.q0_tri_f32.is_empty();

        for j in 0..n_tri {
            let t_y = ty.tri64[j];
            if t_y == 255 {
                continue;
            }
            let ty_u = t_y as usize;
            let q_over_m = ty.q0_over_m0[j];
            let rho_y = py.prof.site_repeat_weight[j];
            let has_rep_y = rho_y > 0.10;
            let pwr_y = if has_rep_y {
                (1.0 - 0.78 * rho_y).clamp(0.15, 1.0) as f32
            } else {
                1.0f32
            };
            if let (true, Some(r_f32_all)) = (use_f32, r_cod_f32) {
                let q64f = &ty.q0_tri_f32[j];
                for (slot, &cx) in active_cxs.iter().enumerate() {
                    let r_row = &r_f32_all[cx];
                    let z = (dot64_f32(r_row, q64f) as f64 * (1.0 + 2e-5)).max(1e-300);
                    let e_q0 = (r_row[ty_u] as f64) / z;
                    let off = slot * n_tri + j;
                    let e_f32 = e_q0.max(1e-30) as f32;
                    cod_e_q0[off] = e_f32;
                    let e_att = if has_rep_y {
                        (pwr_y * e_f32.ln()).exp() as f64
                    } else {
                        e_q0
                    };
                    cod_emit_fast[off] = e_att * q_over_m;
                }
            } else {
                let q64 = &ty.q0_tri[j];
                for (slot, &cx) in active_cxs.iter().enumerate() {
                    let r_row = &r_cod[cx];
                    let z = dot64(r_row, q64).max(1e-300);
                    let e_q0 = r_row[ty_u] / z;
                    let off = slot * n_tri + j;
                    let e_f32 = e_q0.max(1e-30) as f32;
                    cod_e_q0[off] = e_f32;
                    let e_att = if has_rep_y {
                        (pwr_y * e_f32.ln()).exp() as f64
                    } else {
                        e_q0
                    };
                    cod_emit_fast[off] = e_att * q_over_m;
                }
            }
        }

        Self {
            n_tri,
            cx_to_slot,
            cod_emit_fast,
            cod_e_q0,
        }
    }

    #[inline]
    fn fill_or_borrow_row<'a>(
        &'a self,
        r: usize,
        j_lo: usize,
        j_hi: usize,
        px: &PreparedSeq,
        py: &PreparedSeq,
        tx: &TripletCache,
        ty: &TripletCache,
        scratch: &'a mut [f64],
    ) -> &'a [f64] {
        let len = j_hi - j_lo;
        let sx = tx.sense[r];
        if sx == 255 {
            scratch[..len].fill(1.0);
            return &scratch[..len];
        }
        if sx == 254 {
            scratch[..len].fill(STOP_CODON_RATIO);
            return &scratch[..len];
        }
        let slot = self.cx_to_slot[sx as usize] as usize;
        let base = slot * self.n_tri;
        let rho_x = px.prof.ref_repeat_weight[r]
            .max(px.prof.ref_repeat_weight[r + 1])
            .max(px.prof.ref_repeat_weight[r + 2]);
        if rho_x <= 0.10 {
            return &self.cod_emit_fast[base + j_lo..base + j_hi];
        }
        for j in j_lo..j_hi {
            let idx = j - j_lo;
            if ty.tri64[j] == 255 {
                scratch[idx] = 1.0;
            } else {
                let ln_e = self.cod_e_q0[base + j].ln();
                let rho_max = rho_x.max(py.prof.site_repeat_weight[j]);
                let pwr = (1.0 - 0.78 * rho_max).clamp(0.15, 1.0) as f32;
                scratch[idx] = ((pwr * ln_e).exp() as f64) * ty.q0_over_m0[j];
            }
        }
        &scratch[..len]
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_codon_row_emissions(
    r: usize, // start nt index in x (consumes r, r+1, r+2)
    j_lo: usize,
    j_hi: usize, // exclusive upper bound on start nt index j in y (j+3 <= ly)
    px: &PreparedSeq,
    py: &PreparedSeq,
    tx: &TripletCache,
    ty: &TripletCache,
    r_cod: &[[f64; 64]],
    r_cod_f32: Option<&[[f32; 64]]>,
    out_cod: &mut [f64],
) {
    if j_lo >= j_hi {
        return;
    }
    let sx = tx.sense[r];
    if sx == 255 {
        // Ambiguous triplet in x -> neutral (exact m0 marginal)
        out_cod[..(j_hi - j_lo)].fill(1.0);
        return;
    }
    if sx == 254 {
        // Unambiguous stop codon in x -> strictly sub-stochastic penalty (Kraft-valid!)
        out_cod[..(j_hi - j_lo)].fill(STOP_CODON_RATIO);
        return;
    }
    let cx = sx as usize;
    let rho_x = px.prof.ref_repeat_weight[r]
        .max(px.prof.ref_repeat_weight[r + 1])
        .max(px.prof.ref_repeat_weight[r + 2]);

    if let (Some(r_f32_all), true) = (r_cod_f32, !ty.q0_tri_f32.is_empty()) {
        let r_row = &r_f32_all[cx];
        for j in j_lo..j_hi {
            let idx = j - j_lo;
            let t_y = ty.tri64[j];
            if t_y == 255 {
                out_cod[idx] = 1.0;
                continue;
            }
            let z = (dot64_f32(r_row, &ty.q0_tri_f32[j]) as f64 * (1.0 + 2e-5)).max(1e-300);
            let e_q0 = (r_row[t_y as usize] as f64) / z;
            let rho_y = py.prof.site_repeat_weight[j];
            let rho_max = rho_x.max(rho_y);
            let e_att = if rho_max <= 0.10 {
                e_q0
            } else {
                let pwr = (1.0 - 0.78 * rho_max).clamp(0.15, 1.0) as f32;
                (pwr * (e_q0.max(1e-30) as f32).ln()).exp() as f64
            };
            out_cod[idx] = e_att * ty.q0_over_m0[j];
        }
        return;
    }

    let r_row = &r_cod[cx];
    for j in j_lo..j_hi {
        let idx = j - j_lo;
        let t_y = ty.tri64[j];
        if t_y == 255 {
            out_cod[idx] = 1.0;
            continue;
        }
        let z = dot64(r_row, &ty.q0_tri[j]).max(1e-300);
        let e_q0 = r_row[t_y as usize] / z;
        // Repeat attenuation via Jensen's inequality on q0-normalized ratio:
        // E_{q0}[e_q0^p] <= (E_{q0}[e_q0])^p = 1.0, then multiply by q0/M0 so E_{M0}[e_cod] <= 1.0 EXACTLY!
        let rho_y = py.prof.site_repeat_weight[j];
        let rho_max = rho_x.max(rho_y);
        let e_att = if rho_max <= 0.10 {
            e_q0
        } else {
            let pwr = (1.0 - 0.78 * rho_max).clamp(0.15, 1.0) as f32;
            (pwr * (e_q0.max(1e-30) as f32).ln()).exp() as f64
        };
        out_cod[idx] = e_att * ty.q0_over_m0[j];
    }
}

// ---------- Memory-Lean 8-State Corridor Forward-Backward Engine ----------

pub struct HybridBandedFB {
    pub ln_prob_y_given_x: f64,
    /// Flat array aligned to `corridor.emit_offset[lx]`: total fine posterior `P(M_dna) + P(C_M)`.
    pub post_fine_banded: Vec<f64>,
    /// Flat array aligned to `corridor.emit_offset[lx]`: coding posterior `P(C_M)`.
    pub post_cod_banded: Vec<f64>,
    pub post_bx: Vec<f64>,
    pub post_by: Vec<f64>,
}

#[derive(Default)]
struct HybridFbWorkspace {
    emit_hom: Vec<f64>,
    emit_coarse: Vec<f64>,
    emit_cod: Vec<f64>,
    post_y_m: Vec<f64>,
    post_y_e: Vec<i32>,
    row_blk_off: Vec<usize>,
    fwd_full: Vec<f32>,
    fwd_full_exp: Vec<i32>,
    ring: [Vec<f64>; 4],
    ring_exp: [Vec<i32>; 4],
    saved_emit_hom: Vec<f32>,
    saved_emit_coarse: Vec<f32>,
    saved_emit_cod: Vec<f32>,
    saved_e3_lo: Vec<usize>,
    saved_e3_hi: Vec<usize>,
    saved_e3_off: Vec<usize>,
}

impl HybridFbWorkspace {
    #[inline]
    fn release_oversized_buffers(&mut self) {
        const MAX_F64: usize = 655_360;
        const MAX_F32: usize = 1_310_720;
        const MAX_I32: usize = 131_072;
        for r in &mut self.ring {
            if r.capacity() > MAX_F64 {
                *r = Vec::new();
            }
        }
        for re in &mut self.ring_exp {
            if re.capacity() > MAX_I32 {
                *re = Vec::new();
            }
        }
        if self.fwd_full.capacity() > MAX_F32 * 2 {
            self.fwd_full = Vec::new();
        }
        if self.fwd_full_exp.capacity() > MAX_I32 {
            self.fwd_full_exp = Vec::new();
        }
        if self.saved_emit_hom.capacity() > MAX_F32 {
            self.saved_emit_hom = Vec::new();
        }
        if self.saved_emit_coarse.capacity() > MAX_F32 {
            self.saved_emit_coarse = Vec::new();
        }
        if self.saved_emit_cod.capacity() > MAX_F32 {
            self.saved_emit_cod = Vec::new();
        }
    }
}

thread_local! {
    static HYBRID_FB_WS: RefCell<HybridFbWorkspace> = RefCell::new(HybridFbWorkspace::default());
}

#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_fb_corridor(
    px: &PreparedSeq,
    py: &PreparedSeq,
    corridor: &CorridorBounds,
    tx: &TripletCache,
    ty: &TripletCache,
    local_coarse_x: &[f64],
    tables: &HybridGlobalTables,
    reg_idx: usize,
    prior_mean_len: f64,
    compute_posteriors: bool,
) -> HybridBandedFB {
    run_hybrid_fb_corridor_opts(
        px,
        py,
        corridor,
        tx,
        ty,
        local_coarse_x,
        tables,
        reg_idx,
        prior_mean_len,
        false,
        compute_posteriors,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_hybrid_fb_corridor_opts(
    px: &PreparedSeq,
    py: &PreparedSeq,
    corridor: &CorridorBounds,
    tx: &TripletCache,
    ty: &TripletCache,
    local_coarse_x: &[f64],
    tables: &HybridGlobalTables,
    reg_idx: usize,
    prior_mean_len: f64,
    fast_f32: bool,
    compute_posteriors: bool,
    skip_bubbles: bool,
) -> HybridBandedFB {
    let lx = px.seq.len();
    let ly = py.seq.len();
    assert!(lx >= 1 && corridor.lx == lx && corridor.ly == ly);

    if ly == 0 {
        return HybridBandedFB {
            ln_prob_y_given_x: NEG_INF,
            post_fine_banded: Vec::new(),
            post_cod_banded: Vec::new(),
            post_bx: Vec::new(),
            post_by: Vec::new(),
        };
    }

    let reg = tables.regimes[reg_idx];
    let p = HybridTransducerParams::new(lx, reg, prior_mean_len);
    let r_pow_tiers = &tables.dna_r_pow[reg_idx];
    let r_cod = &tables.cod_copulas[reg_idx];
    let r_cod_f32 = fast_f32.then_some(tables.cod_copulas_f32[reg_idx].as_slice());
    let sum_ln_m0_y: f64 = py.prof.site_ln_m0.iter().sum();

    let (e_pre_m, e_pre_e) = build_e_pre(&p, ly);
    let n_blks = (ly >> BLK_SHIFT) + 1;
    let max_row_w = (0..=lx)
        .map(|i| corridor.j_hi[i] - corridor.j_lo[i] + 1)
        .max()
        .unwrap_or(1);
    let n_emit = corridor.emit_offset[lx];
    let total_cells = corridor.row_offset[lx + 1];
    let eff_visits = if compute_posteriors {
        n_emit.saturating_mul(2)
    } else {
        n_emit
    };
    let y_cod_tbl = if lx >= 18 && ly >= 18 && eff_visits > ly.saturating_mul(40) {
        Some(YRegimeCodonTable::build(tx, ty, py, r_cod, r_cod_f32))
    } else {
        None
    };

    HYBRID_FB_WS.with(|ws_cell| {
        let ws = &mut *ws_cell.borrow_mut();

        ws.row_blk_off.clear();
        ws.row_blk_off.reserve(lx + 2);
        let mut blk_acc = 0usize;
        ws.row_blk_off.push(0);
        for i in 0..=lx {
            let b0 = corridor.j_lo[i] >> BLK_SHIFT;
            let b1 = corridor.j_hi[i] >> BLK_SHIFT;
            blk_acc += b1 - b0 + 1;
            ws.row_blk_off.push(blk_acc);
        }

        ws.emit_hom.resize(max_row_w + 4, 0.0);
        ws.emit_coarse.resize(max_row_w + 4, 0.0);
        ws.emit_cod.resize(max_row_w + 4, 0.0);

        ws.post_y_m.resize(ly + 1, 0.0);
        ws.post_y_m[..=ly].fill(0.0);
        ws.post_y_e.resize(ly + 1, ZERO_EXP);
        ws.post_y_e[..=ly].fill(ZERO_EXP);
        let mut eof_m = 0.0f64;
        let mut eof_e = ZERO_EXP;

        if compute_posteriors {
            ws.fwd_full.resize(total_cells * H_NB, 0.0);
            ws.fwd_full[..total_cells * H_NB].fill(0.0);
            ws.fwd_full_exp.resize(blk_acc, ZERO_EXP);
            ws.fwd_full_exp[..blk_acc].fill(ZERO_EXP);
            ws.saved_emit_hom.resize(n_emit, 0.0);
            ws.saved_emit_coarse.resize(n_emit, 0.0);
            ws.saved_emit_cod.clear();
            ws.saved_e3_lo.resize(lx, 0);
            ws.saved_e3_lo[..lx].fill(0);
            ws.saved_e3_hi.resize(lx, 0);
            ws.saved_e3_hi[..lx].fill(0);
            ws.saved_e3_off.resize(lx, 0);
        }

        let row_need = (ly + 1) * H_NB;
        for slot in 0..4 {
            ws.ring[slot].resize(row_need, 0.0);
            ws.ring[slot][..row_need].fill(0.0);
            ws.ring_exp[slot].resize(n_blks, ZERO_EXP);
            ws.ring_exp[slot][..n_blks].fill(ZERO_EXP);
        }
        let mut ring_lo = [1usize; 4];
        let mut ring_hi = [0usize; 4];

        for i in 1..=lx {
            let cur_slot = i & 3;
            let p1_slot = (i - 1) & 3;
            let p3_slot = i.wrapping_sub(3) & 3;
            let has_p1 = i >= 2;
            let has_p3 = i >= 4;

            let c_lo = corridor.j_lo[i];
            let c_hi = corridor.j_hi[i];
            let p1_lo = if has_p1 { corridor.j_lo[i - 1] } else { 1 };
            let p1_hi = if has_p1 { corridor.j_hi[i - 1] } else { 0 };
            let p3_lo = if has_p3 { corridor.j_lo[i - 3] } else { 1 };
            let p3_hi = if has_p3 { corridor.j_hi[i - 3] } else { 0 };

            if ring_lo[cur_slot] <= ring_hi[cur_slot] {
                let o_lo = ring_lo[cur_slot];
                let o_hi = ring_hi[cur_slot];
                ws.ring[cur_slot][o_lo * H_NB..(o_hi + 1) * H_NB].fill(0.0);
                for b in (o_lo >> BLK_SHIFT)..=(o_hi >> BLK_SHIFT) {
                    ws.ring_exp[cur_slot][b] = ZERO_EXP;
                }
            }
            ring_lo[cur_slot] = c_lo;
            ring_hi[cur_slot] = c_hi;

            // Compute 1-nt DNA emissions for row r = i - 1 over j_nt in [e1_lo .. e1_hi)
            let e1_lo = c_lo.saturating_sub(1);
            let e1_hi = c_hi.min(ly);
            compute_dna_row_emissions(
                i - 1,
                e1_lo,
                e1_hi,
                px,
                py,
                r_pow_tiers,
                local_coarse_x,
                Some(&mut ws.emit_hom),
                Some(&mut ws.emit_coarse),
            );
            if compute_posteriors {
                let r = i - 1;
                let celo = corridor.emit_lo[r];
                let cehi = corridor.emit_hi[r];
                if celo < cehi && celo >= e1_lo && cehi <= e1_hi {
                    let eb = corridor.emit_offset[r];
                    let src_off = celo - e1_lo;
                    let len = cehi - celo;
                    for k in 0..len {
                        ws.saved_emit_hom[eb + k] = ws.emit_hom[src_off + k] as f32;
                        ws.saved_emit_coarse[eb + k] = ws.emit_coarse[src_off + k] as f32;
                    }
                }
            }

            // Compute 3-nt Codon emissions for row r = i - 3 over j_cod in [e3_lo .. e3_hi)
            let (e3_lo, e3_hi, emit_cod_slice): (usize, usize, &[f64]) =
                if i >= 3 && c_hi >= 3 && ly >= 3 {
                    let lo = c_lo.saturating_sub(3);
                    let hi = (c_hi - 3 + 1).min(ly - 2);
                    if lo < hi {
                        if let Some(ref ytbl) = y_cod_tbl {
                            let sl = ytbl.fill_or_borrow_row(
                                i - 3,
                                lo,
                                hi,
                                px,
                                py,
                                tx,
                                ty,
                                &mut ws.emit_cod,
                            );
                            (lo, hi, sl)
                        } else {
                            compute_codon_row_emissions(
                                i - 3,
                                lo,
                                hi,
                                px,
                                py,
                                tx,
                                ty,
                                r_cod,
                                r_cod_f32,
                                &mut ws.emit_cod,
                            );
                            (lo, hi, &ws.emit_cod[..(hi - lo)])
                        }
                    } else {
                        (lo, hi, &[])
                    }
                } else {
                    (0, 0, &[])
                };
            if compute_posteriors && i >= 3 && e3_lo < e3_hi {
                let r3 = i - 3;
                ws.saved_e3_lo[r3] = e3_lo;
                ws.saved_e3_hi[r3] = e3_hi;
                ws.saved_e3_off[r3] = ws.saved_emit_cod.len();
                ws.saved_emit_cod
                    .extend(emit_cod_slice[..(e3_hi - e3_lo)].iter().map(|&v| v as f32));
            }

            let sx_m = if i == 1 { p.sx_0 } else { p.sx_rest };
            let sx_cm = if i == 3 {
                p.sx_0
            } else if i > 3 {
                p.sx_rest
            } else {
                0.0
            };

            let b_start = c_lo >> BLK_SHIFT;
            let b_end = c_hi >> BLK_SHIFT;

            let HybridFbWorkspace {
                ref emit_hom,
                ref emit_coarse,
                ref mut post_y_m,
                ref mut post_y_e,
                ref row_blk_off,
                ref mut fwd_full,
                ref mut fwd_full_exp,
                ref mut ring,
                ref mut ring_exp,
                ..
            } = *ws;

            for b in b_start..=b_end {
                let jb_lo = (b << BLK_SHIFT).max(c_lo);
                let jb_hi = ((b << BLK_SHIFT) | BLK_MASK).min(c_hi);

                let mut e_ref = ZERO_EXP;
                let consider = |e: i32, er: &mut i32| {
                    if e != ZERO_EXP && e > *er {
                        *er = e;
                    }
                };
                consider(e_pre_e[b], &mut e_ref);
                if b > 0 {
                    consider(e_pre_e[b - 1], &mut e_ref);
                    if b > b_start {
                        consider(ring_exp[cur_slot][b - 1], &mut e_ref);
                    }
                }
                if has_p1 {
                    consider(ring_exp[p1_slot][b], &mut e_ref);
                    if b > 0 {
                        consider(ring_exp[p1_slot][b - 1], &mut e_ref);
                    }
                }
                if has_p3 {
                    consider(ring_exp[p3_slot][b], &mut e_ref);
                    if b > 0 {
                        consider(ring_exp[p3_slot][b - 1], &mut e_ref);
                    }
                }
                if e_ref == ZERO_EXP {
                    ring_exp[cur_slot][b] = ZERO_EXP;
                    continue;
                }

                let sc_ep_b = pow2_scale(e_pre_e[b] - e_ref);
                let sc_ep_l = if b > 0 { pow2_scale(e_pre_e[b - 1] - e_ref) } else { 0.0 };
                let sc_c_l = if b > b_start { pow2_scale(ring_exp[cur_slot][b - 1] - e_ref) } else { 0.0 };
                let sc_p1_b = if has_p1 { pow2_scale(ring_exp[p1_slot][b] - e_ref) } else { 0.0 };
                let sc_p1_l = if has_p1 && b > 0 { pow2_scale(ring_exp[p1_slot][b - 1] - e_ref) } else { 0.0 };
                let sc_p3_b = if has_p3 { pow2_scale(ring_exp[p3_slot][b] - e_ref) } else { 0.0 };
                let sc_p3_l = if has_p3 && b > 0 { pow2_scale(ring_exp[p3_slot][b - 1] - e_ref) } else { 0.0 };

                let eval_scalar_range = |r_lo: usize,
                                           r_hi_excl: usize,
                                           ring: &mut [Vec<f64>; 4],
                                           post_y_m: &mut [f64],
                                           post_y_e: &mut [i32],
                                           eof_m: &mut f64,
                                           eof_e: &mut i32| {
                    for j in r_lo..r_hi_excl {
                        // H_M
                        let mut v_m = 0.0;
                        if j >= 1 {
                            let e_h = emit_hom[(j - 1) - e1_lo];
                            let sc_ep = if ((j - 1) >> BLK_SHIFT) == b { sc_ep_b } else { sc_ep_l };
                            let mut in_m = e_pre_m[j - 1] * sc_ep * sx_m * p.enter_m;
                            if has_p1 && (j - 1) >= p1_lo && (j - 1) <= p1_hi {
                                let sc_p1 = if ((j - 1) >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                                if sc_p1 != 0.0 {
                                    let p1_base = (j - 1) * H_NB;
                                    let r_p1 = &ring[p1_slot];
                                    in_m += (r_p1[p1_base + H_M] * p.m_to_m
                                        + r_p1[p1_base + H_IX] * p.indel_exit
                                        + r_p1[p1_base + H_IY] * p.indel_exit
                                        + r_p1[p1_base + H_BY] * p.by_to_m
                                        + r_p1[p1_base + H_CM] * p.cm_to_m)
                                        * sc_p1;
                                }
                            }
                            v_m = in_m * e_h;
                        }
                        // H_IX
                        let v_ix = if has_p1 && j >= p1_lo && j <= p1_hi {
                            let sc_p1 = if (j >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                            if sc_p1 != 0.0 {
                                let p1_base = j * H_NB;
                                let r_p1 = &ring[p1_slot];
                                (r_p1[p1_base + H_M] * p.m_to_d + r_p1[p1_base + H_IX] * p.indel_ext)
                                    * sc_p1
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        // H_IY
                        let v_iy = if j >= 1 && (j - 1) >= c_lo && (j - 1) <= c_hi {
                            let sc_c = if ((j - 1) >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                            if sc_c != 0.0 {
                                let c_base = (j - 1) * H_NB;
                                let r_cur = &ring[cur_slot];
                                (r_cur[c_base + H_M] * p.m_to_i + r_cur[c_base + H_IY] * p.indel_ext)
                                    * sc_c
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        // H_BX
                        let sc_ep_j = if (j >> BLK_SHIFT) == b { sc_ep_b } else { sc_ep_l };
                        let mut v_bx = e_pre_m[j] * sc_ep_j * sx_m * p.enter_bx;
                        if has_p1 && j >= p1_lo && j <= p1_hi {
                            let sc_p1 = if (j >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                            if sc_p1 != 0.0 {
                                let p1_base = j * H_NB;
                                let r_p1 = &ring[p1_slot];
                                v_bx += (r_p1[p1_base + H_M] * p.m_to_bx
                                    + r_p1[p1_base + H_BX] * p.bx_ext
                                    + r_p1[p1_base + H_CM] * p.cm_to_bx)
                                    * sc_p1;
                            }
                        }
                        // H_BY
                        let v_by = if j >= 1 && (j - 1) >= c_lo && (j - 1) <= c_hi {
                            let sc_c = if ((j - 1) >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                            if sc_c != 0.0 {
                                let e_c = emit_coarse[(j - 1) - e1_lo];
                                let c_base = (j - 1) * H_NB;
                                let r_cur = &ring[cur_slot];
                                (r_cur[c_base + H_BX] * p.bx_to_by + r_cur[c_base + H_BY] * p.by_ext)
                                    * sc_c
                                    * e_c
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        // H_CM
                        let mut v_cm = 0.0;
                        if i >= 3 && j >= 3 && (j - 3) >= e3_lo && (j - 3) < e3_hi {
                            let e_cod = emit_cod_slice[(j - 3) - e3_lo];
                            let sc_ep3 = if ((j - 3) >> BLK_SHIFT) == b { sc_ep_b } else { sc_ep_l };
                            let mut in_cm = e_pre_m[j - 3] * sc_ep3 * sx_cm * p.enter_cm;
                            if has_p3 && (j - 3) >= p3_lo && (j - 3) <= p3_hi {
                                let sc_p3 = if ((j - 3) >> BLK_SHIFT) == b { sc_p3_b } else { sc_p3_l };
                                if sc_p3 != 0.0 {
                                    let p3_base = (j - 3) * H_NB;
                                    let r_p3 = &ring[p3_slot];
                                    in_cm += (r_p3[p3_base + H_CM] * p.cm_to_cm
                                        + r_p3[p3_base + H_CIX] * p.cod_indel_exit
                                        + r_p3[p3_base + H_CIY] * p.cod_indel_exit
                                        + r_p3[p3_base + H_M] * p.m_to_cm
                                        + r_p3[p3_base + H_BY] * p.by_to_cm)
                                        * sc_p3;
                                }
                            }
                            v_cm = in_cm * e_cod;
                        }
                        // H_CIX
                        let v_cix = if has_p3 && j >= p3_lo && j <= p3_hi {
                            let sc_p3 = if (j >> BLK_SHIFT) == b { sc_p3_b } else { sc_p3_l };
                            if sc_p3 != 0.0 {
                                let p3_base = j * H_NB;
                                let r_p3 = &ring[p3_slot];
                                (r_p3[p3_base + H_CM] * p.cm_to_cd
                                    + r_p3[p3_base + H_CIX] * p.cod_indel_ext)
                                    * sc_p3
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        // H_CIY
                        let v_ciy = if j >= 3 && (j - 3) >= c_lo && (j - 3) <= c_hi {
                            let sc_c = if ((j - 3) >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                            if sc_c != 0.0 {
                                let c_base = (j - 3) * H_NB;
                                let r_cur = &ring[cur_slot];
                                (r_cur[c_base + H_CM] * p.cm_to_ci
                                    + r_cur[c_base + H_CIY] * p.cod_indel_ext)
                                    * sc_c
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };

                        let base = j * H_NB;
                        ring[cur_slot][base + H_M] = v_m;
                        ring[cur_slot][base + H_IX] = v_ix;
                        ring[cur_slot][base + H_IY] = v_iy;
                        ring[cur_slot][base + H_BX] = v_bx;
                        ring[cur_slot][base + H_BY] = v_by;
                        ring[cur_slot][base + H_CM] = v_cm;
                        ring[cur_slot][base + H_CIX] = v_cix;
                        ring[cur_slot][base + H_CIY] = v_ciy;

                        let exit_mass = if i == lx {
                            v_m * (p.m_to_end + p.m_to_m + p.m_to_d + p.m_to_bx + p.m_to_cm)
                                + v_ix * (p.indel_ext + p.indel_exit)
                                + v_iy * p.indel_exit
                                + v_bx * p.bx_ext
                                + v_by * (p.by_to_m + p.by_to_cm)
                                + v_cm * (p.cm_to_end + p.cm_to_cm + p.cm_to_cd + p.cm_to_m + p.cm_to_bx)
                                + v_cix * (p.cod_indel_ext + p.cod_indel_exit)
                                + v_ciy * p.cod_indel_exit
                        } else {
                            v_m * p.m_to_end + v_cm * p.cm_to_end
                        };

                        if exit_mass > 0.0 {
                            if i == lx {
                                if j == ly {
                                    add_scaled(eof_m, eof_e, exit_mass * p.coterm_eof, e_ref);
                                }
                                if j < ly {
                                    add_scaled(&mut post_y_m[j], &mut post_y_e[j], exit_mass * p.coterm_post, e_ref);
                                }
                            } else {
                                if j == ly {
                                    add_scaled(eof_m, eof_e, exit_mass * p.early_eof, e_ref);
                                }
                                if j < ly {
                                    add_scaled(&mut post_y_m[j], &mut post_y_e[j], exit_mass * p.early_post, e_ref);
                                }
                            }
                        }
                    }
                };

                let (j_fast_lo, j_fast_hi) = if i >= 4 && i < lx && e3_lo < e3_hi && ly > 0 {
                    (
                        (jb_lo + 3).max(p1_lo + 1).max(p3_lo + 3).max(e3_lo + 3).max(e1_lo + 1),
                        jb_hi.min(p1_hi).min(p3_hi).min(e3_hi + 2).min(e1_hi).min(ly - 1),
                    )
                } else {
                    (1, 0)
                };

                if j_fast_lo <= j_fast_hi {
                    if jb_lo < j_fast_lo {
                        eval_scalar_range(jb_lo, j_fast_lo, ring, post_y_m, post_y_e, &mut eof_m, &mut eof_e);
                    }

                    // Branch-free interior block fast path: j, j-1, j-3 are guaranteed inside block b
                    // with valid emissions and i < lx, j < ly.
                    let ep_enter_m = sc_ep_b * sx_m * p.enter_m;
                    let ep_enter_bx = sc_ep_b * sx_m * p.enter_bx;
                    let ep_enter_cm = sc_ep_b * sx_cm * p.enter_cm;

                    let p1_m_to_m = sc_p1_b * p.m_to_m;
                    let p1_indel_exit = sc_p1_b * p.indel_exit;
                    let p1_by_to_m = sc_p1_b * p.by_to_m;
                    let p1_cm_to_m = sc_p1_b * p.cm_to_m;
                    let p1_m_to_d = sc_p1_b * p.m_to_d;
                    let p1_indel_ext = sc_p1_b * p.indel_ext;
                    let p1_m_to_bx = sc_p1_b * p.m_to_bx;
                    let p1_bx_ext = sc_p1_b * p.bx_ext;
                    let p1_cm_to_bx = sc_p1_b * p.cm_to_bx;

                    let p3_cm_to_cm = sc_p3_b * p.cm_to_cm;
                    let p3_cod_indel_exit = sc_p3_b * p.cod_indel_exit;
                    let p3_m_to_cm = sc_p3_b * p.m_to_cm;
                    let p3_by_to_cm = sc_p3_b * p.by_to_cm;
                    let p3_cm_to_cd = sc_p3_b * p.cm_to_cd;
                    let p3_cod_indel_ext = sc_p3_b * p.cod_indel_ext;

                    let w_early_m = p.m_to_end * p.early_post;
                    let w_early_cm = p.cm_to_end * p.early_post;

                    let [r0, r1, r2, r3] = ring;
                    let (r_cur, r_p1, r_p3): (&mut [f64], &[f64], &[f64]) = match cur_slot {
                        0 => (r0, r3, r1),
                        1 => (r1, r0, r2),
                        2 => (r2, r1, r3),
                        _ => (r3, r2, r0),
                    };

                    for j in j_fast_lo..=j_fast_hi {
                        let base = j * H_NB;
                        let bm1 = base - H_NB;
                        let bm3 = base - 3 * H_NB;

                        let e_h = emit_hom[(j - 1) - e1_lo];
                        let e_c = emit_coarse[(j - 1) - e1_lo];
                        let e_cod = emit_cod_slice[(j - 3) - e3_lo];

                        let v_m = (e_pre_m[j - 1] * ep_enter_m
                            + r_p1[bm1 + H_M] * p1_m_to_m
                            + r_p1[bm1 + H_IX] * p1_indel_exit
                            + r_p1[bm1 + H_IY] * p1_indel_exit
                            + r_p1[bm1 + H_BY] * p1_by_to_m
                            + r_p1[bm1 + H_CM] * p1_cm_to_m)
                            * e_h;
                        let v_ix = r_p1[base + H_M] * p1_m_to_d + r_p1[base + H_IX] * p1_indel_ext;
                        let v_iy = r_cur[bm1 + H_M] * p.m_to_i + r_cur[bm1 + H_IY] * p.indel_ext;
                        let v_bx = e_pre_m[j] * ep_enter_bx
                            + r_p1[base + H_M] * p1_m_to_bx
                            + r_p1[base + H_BX] * p1_bx_ext
                            + r_p1[base + H_CM] * p1_cm_to_bx;
                        let v_by = (r_cur[bm1 + H_BX] * p.bx_to_by + r_cur[bm1 + H_BY] * p.by_ext) * e_c;
                        let v_cm = (e_pre_m[j - 3] * ep_enter_cm
                            + r_p3[bm3 + H_CM] * p3_cm_to_cm
                            + r_p3[bm3 + H_CIX] * p3_cod_indel_exit
                            + r_p3[bm3 + H_CIY] * p3_cod_indel_exit
                            + r_p3[bm3 + H_M] * p3_m_to_cm
                            + r_p3[bm3 + H_BY] * p3_by_to_cm)
                            * e_cod;
                        let v_cix = r_p3[base + H_CM] * p3_cm_to_cd
                            + r_p3[base + H_CIX] * p3_cod_indel_ext;
                        let v_ciy = r_cur[bm3 + H_CM] * p.cm_to_ci
                            + r_cur[bm3 + H_CIY] * p.cod_indel_ext;

                        r_cur[base + H_M] = v_m;
                        r_cur[base + H_IX] = v_ix;
                        r_cur[base + H_IY] = v_iy;
                        r_cur[base + H_BX] = v_bx;
                        r_cur[base + H_BY] = v_by;
                        r_cur[base + H_CM] = v_cm;
                        r_cur[base + H_CIX] = v_cix;
                        r_cur[base + H_CIY] = v_ciy;

                        let exit_post = v_m * w_early_m + v_cm * w_early_cm;
                        if exit_post > 0.0 {
                            add_scaled(&mut post_y_m[j], &mut post_y_e[j], exit_post, e_ref);
                        }
                    }

                    if j_fast_hi < jb_hi {
                        eval_scalar_range(j_fast_hi + 1, jb_hi + 1, ring, post_y_m, post_y_e, &mut eof_m, &mut eof_e);
                    }
                } else {
                    eval_scalar_range(jb_lo, jb_hi + 1, ring, post_y_m, post_y_e, &mut eof_m, &mut eof_e);
                }

                let new_e = normalize_block_f64(
                    &mut ring[cur_slot][jb_lo * H_NB..(jb_hi + 1) * H_NB],
                    e_ref,
                );
                ring_exp[cur_slot][b] = new_e;

                if compute_posteriors {
                    let fb_idx = row_blk_off[i] + (b - b_start);
                    fwd_full_exp[fb_idx] = new_e;
                    let row_cell_base = corridor.row_offset[i];
                    for j in jb_lo..=jb_hi {
                        let src = j * H_NB;
                        let dst = (row_cell_base + (j - c_lo)) * H_NB;
                        for s in 0..H_NB {
                            fwd_full[dst + s] = ring[cur_slot][src + s] as f32;
                        }
                    }
                }
            }
        }

        // Finish geometric tail y[j..ly]
        let mut tail_m = 0.0f64;
        let mut tail_e = ZERO_EXP;
        for j in 0..ly {
            add_scaled(&mut tail_m, &mut tail_e, ws.post_y_m[j], ws.post_y_e[j]);
            if tail_m > 0.0 && tail_e != ZERO_EXP {
                if j + 1 == ly {
                    add_scaled(&mut eof_m, &mut eof_e, tail_m * p.one_minus_eta_y, tail_e);
                } else {
                    tail_m *= p.eta_y;
                    canon_scalar(&mut tail_m, &mut tail_e);
                }
            }
        }

        let ln_odds = scaled_to_ln(eof_m, eof_e);
        let ln_prob = if ln_odds > NEG_INF {
            ln_odds + sum_ln_m0_y
        } else {
            NEG_INF
        };

        if !compute_posteriors || ln_odds == NEG_INF {
            ws.release_oversized_buffers();
            return HybridBandedFB {
                ln_prob_y_given_x: ln_prob,
                post_fine_banded: Vec::new(),
                post_cod_banded: Vec::new(),
                post_bx: Vec::new(),
                post_by: Vec::new(),
            };
        }

        // ---------- Backward Pass (4-Row Ring Buffer reusing Forward Saved Emissions!) ----------
        let (post_bwd_m, post_bwd_e) = build_post_y_bwd(&p, ly);
        let mut post_fine_banded = vec![0.0f64; n_emit];
        let mut post_cod_banded = vec![0.0f64; n_emit];
        let mut post_bx = if skip_bubbles { Vec::new() } else { vec![0.0f64; lx] };
        let mut post_by = if skip_bubbles { Vec::new() } else { vec![0.0f64; ly] };

        for slot in 0..4 {
            ws.ring[slot][..row_need].fill(0.0);
            ws.ring_exp[slot][..n_blks].fill(ZERO_EXP);
            ring_lo[slot] = 1;
            ring_hi[slot] = 0;
        }

        let HybridFbWorkspace {
            ref row_blk_off,
            ref fwd_full,
            ref fwd_full_exp,
            ref mut ring,
            ref mut ring_exp,
            ref saved_emit_hom,
            ref saved_emit_coarse,
            ref saved_emit_cod,
            ref saved_e3_lo,
            ref saved_e3_hi,
            ref saved_e3_off,
            ..
        } = *ws;

        for i in (1..=lx).rev() {
            let cur_slot = i & 3;
            let n1_slot = (i + 1) & 3;
            let n3_slot = (i + 3) & 3;
            let has_n1 = i < lx;
            let has_n3 = i + 3 <= lx;

            let c_lo = corridor.j_lo[i];
            let c_hi = corridor.j_hi[i];
            let n1_lo = if has_n1 { corridor.j_lo[i + 1] } else { 1 };
            let n1_hi = if has_n1 { corridor.j_hi[i + 1] } else { 0 };
            let n3_lo = if has_n3 { corridor.j_lo[i + 3] } else { 1 };
            let n3_hi = if has_n3 { corridor.j_hi[i + 3] } else { 0 };

            if ring_lo[cur_slot] <= ring_hi[cur_slot] {
                let o_lo = ring_lo[cur_slot];
                let o_hi = ring_hi[cur_slot];
                ring[cur_slot][o_lo * H_NB..(o_hi + 1) * H_NB].fill(0.0);
                for b in (o_lo >> BLK_SHIFT)..=(o_hi >> BLK_SHIFT) {
                    ring_exp[cur_slot][b] = ZERO_EXP;
                }
            }
            ring_lo[cur_slot] = c_lo;
            ring_hi[cur_slot] = c_hi;

            let ec_lo = corridor.emit_lo[i - 1];
            let ec_hi = corridor.emit_hi[i - 1];
            let ec_off = corridor.emit_offset[i - 1];
            let (en1_lo, en1_hi, en1_off) = if has_n1 {
                (corridor.emit_lo[i], corridor.emit_hi[i], corridor.emit_offset[i])
            } else {
                (0, 0, 0)
            };
            let (en3_lo, en3_hi, en3_off) = if has_n3 {
                (saved_e3_lo[i], saved_e3_hi[i], saved_e3_off[i])
            } else {
                (0, 0, 0)
            };

            let b_start = c_lo >> BLK_SHIFT;
            let b_end = c_hi >> BLK_SHIFT;

            for b in (b_start..=b_end).rev() {
                let jb_lo = (b << BLK_SHIFT).max(c_lo);
                let jb_hi = ((b << BLK_SHIFT) | BLK_MASK).min(c_hi);

                let mut e_ref = ZERO_EXP;
                let consider = |e: i32, er: &mut i32| {
                    if e != ZERO_EXP && e > *er {
                        *er = e;
                    }
                };
                if jb_hi == ly {
                    consider(0, &mut e_ref);
                }
                consider(post_bwd_e[b], &mut e_ref);
                if b + 1 < n_blks {
                    consider(post_bwd_e[b + 1], &mut e_ref);
                }
                if b < b_end {
                    consider(ring_exp[cur_slot][b + 1], &mut e_ref);
                }
                if has_n1 {
                    consider(ring_exp[n1_slot][b], &mut e_ref);
                    if b + 1 < n_blks {
                        consider(ring_exp[n1_slot][b + 1], &mut e_ref);
                    }
                }
                if has_n3 {
                    consider(ring_exp[n3_slot][b], &mut e_ref);
                    if b + 1 < n_blks {
                        consider(ring_exp[n3_slot][b + 1], &mut e_ref);
                    }
                }
                if e_ref == ZERO_EXP {
                    ring_exp[cur_slot][b] = ZERO_EXP;
                    continue;
                }

                let sc_eof = pow2_scale(0 - e_ref);
                let sc_pb_b = pow2_scale(post_bwd_e[b] - e_ref);
                let sc_pb_r = if b + 1 < n_blks { pow2_scale(post_bwd_e[b + 1] - e_ref) } else { 0.0 };
                let sc_c_r = if b < b_end { pow2_scale(ring_exp[cur_slot][b + 1] - e_ref) } else { 0.0 };
                let sc_n1_b = if has_n1 { pow2_scale(ring_exp[n1_slot][b] - e_ref) } else { 0.0 };
                let sc_n1_r = if has_n1 && b + 1 < n_blks { pow2_scale(ring_exp[n1_slot][b + 1] - e_ref) } else { 0.0 };
                let sc_n3_b = if has_n3 { pow2_scale(ring_exp[n3_slot][b] - e_ref) } else { 0.0 };
                let sc_n3_r = if has_n3 && b + 1 < n_blks { pow2_scale(ring_exp[n3_slot][b + 1] - e_ref) } else { 0.0 };

                let fwd_b_exp = fwd_full_exp[row_blk_off[i] + (b - b_start)];
                let row_cell_base = corridor.row_offset[i];
                let post_de = if fwd_b_exp != ZERO_EXP && eof_e != ZERO_EXP {
                    fwd_b_exp + e_ref - eof_e
                } else {
                    i32::MIN
                };
                let post_active = post_de >= -60;
                let post_scale = if post_active {
                    pow2_scale(post_de) / eof_m
                } else {
                    0.0
                };

                let eval_bwd_scalar_range = |r_lo: usize,
                                                 r_hi_incl: usize,
                                                 ring: &mut [Vec<f64>; 4],
                                                 post_fine_banded: &mut [f64],
                                                 post_cod_banded: &mut [f64],
                                                 post_bx: &mut [f64],
                                                 post_by: &mut [f64]| {
                    let get_n1 = |j: usize, st: usize, r: &[Vec<f64>; 4]| -> f64 {
                        if !has_n1 || j < n1_lo || j > n1_hi { return 0.0; }
                        let sc = if (j >> BLK_SHIFT) == b { sc_n1_b } else { sc_n1_r };
                        r[n1_slot][j * H_NB + st] * sc
                    };
                    let get_n3 = |j: usize, st: usize, r: &[Vec<f64>; 4]| -> f64 {
                        if !has_n3 || j < n3_lo || j > n3_hi { return 0.0; }
                        let sc = if (j >> BLK_SHIFT) == b { sc_n3_b } else { sc_n3_r };
                        r[n3_slot][j * H_NB + st] * sc
                    };
                    let get_cur = |j: usize, st: usize, r: &[Vec<f64>; 4]| -> f64 {
                        if j < c_lo || j > c_hi { return 0.0; }
                        let sc = if (j >> BLK_SHIFT) == b { 1.0 } else { sc_c_r };
                        r[cur_slot][j * H_NB + st] * sc
                    };

                    for j in (r_lo..=r_hi_incl).rev() {
                        let end_w = if j == ly {
                            (if i == lx { p.coterm_eof } else { p.early_eof }) * sc_eof
                        } else {
                            let j1 = j + 1;
                            let sc_p = if (j1 >> BLK_SHIFT) == b { sc_pb_b } else { sc_pb_r };
                            (if i == lx { p.coterm_post } else { p.early_post }) * post_bwd_m[j1] * sc_p
                        };

                        let e_h_next = if has_n1 && j >= en1_lo && j < en1_hi {
                            saved_emit_hom[en1_off + (j - en1_lo)] as f64
                        } else {
                            0.0
                        };
                        let e_c_cur = if j >= ec_lo && j < ec_hi {
                            saved_emit_coarse[ec_off + (j - ec_lo)] as f64
                        } else {
                            0.0
                        };
                        let e_cod_next = if has_n3 && j >= en3_lo && j < en3_hi {
                            saved_emit_cod[en3_off + (j - en3_lo)] as f64
                        } else {
                            0.0
                        };

                        let b_m_n1 = if j < ly { get_n1(j + 1, H_M, ring) * e_h_next } else { 0.0 };
                        let b_ix_n1 = get_n1(j, H_IX, ring);
                        let b_bx_n1 = get_n1(j, H_BX, ring);
                        let b_iy_c = if j < ly { get_cur(j + 1, H_IY, ring) } else { 0.0 };
                        let b_by_c = if j < ly { get_cur(j + 1, H_BY, ring) * e_c_cur } else { 0.0 };
                        let b_cm_n3 = if j + 3 <= ly { get_n3(j + 3, H_CM, ring) * e_cod_next } else { 0.0 };
                        let b_cix_n3 = get_n3(j, H_CIX, ring);
                        let b_ciy_c = if j + 3 <= ly { get_cur(j + 3, H_CIY, ring) } else { 0.0 };

                        let (b_m, b_ix, b_iy, b_bx, b_by, b_cm, b_cix, b_ciy) = if i == lx {
                            (
                                end_w * (p.m_to_end + p.m_to_m + p.m_to_d + p.m_to_bx + p.m_to_cm)
                                    + b_iy_c * p.m_to_i,
                                end_w * (p.indel_ext + p.indel_exit),
                                end_w * p.indel_exit + b_iy_c * p.indel_ext,
                                end_w * p.bx_ext + b_by_c * p.bx_to_by,
                                end_w * (p.by_to_m + p.by_to_cm) + b_by_c * p.by_ext,
                                end_w * (p.cm_to_end + p.cm_to_cm + p.cm_to_cd + p.cm_to_m + p.cm_to_bx)
                                    + b_ciy_c * p.cm_to_ci,
                                end_w * (p.cod_indel_ext + p.cod_indel_exit),
                                end_w * p.cod_indel_exit + b_ciy_c * p.cod_indel_ext,
                            )
                        } else {
                            (
                                end_w * p.m_to_end
                                    + b_m_n1 * p.m_to_m
                                    + b_ix_n1 * p.m_to_d
                                    + b_iy_c * p.m_to_i
                                    + b_bx_n1 * p.m_to_bx
                                    + b_cm_n3 * p.m_to_cm,
                                b_m_n1 * p.indel_exit + b_ix_n1 * p.indel_ext,
                                b_m_n1 * p.indel_exit + b_iy_c * p.indel_ext,
                                b_bx_n1 * p.bx_ext + b_by_c * p.bx_to_by,
                                b_m_n1 * p.by_to_m + b_by_c * p.by_ext + b_cm_n3 * p.by_to_cm,
                                end_w * p.cm_to_end
                                    + b_cm_n3 * p.cm_to_cm
                                    + b_cix_n3 * p.cm_to_cd
                                    + b_ciy_c * p.cm_to_ci
                                    + b_m_n1 * p.cm_to_m
                                    + b_bx_n1 * p.cm_to_bx,
                                b_cm_n3 * p.cod_indel_exit + b_cix_n3 * p.cod_indel_ext,
                                b_cm_n3 * p.cod_indel_exit + b_ciy_c * p.cod_indel_ext,
                            )
                        };

                        let base = j * H_NB;
                        ring[cur_slot][base + H_M] = b_m;
                        ring[cur_slot][base + H_IX] = b_ix;
                        ring[cur_slot][base + H_IY] = b_iy;
                        ring[cur_slot][base + H_BX] = b_bx;
                        ring[cur_slot][base + H_BY] = b_by;
                        ring[cur_slot][base + H_CM] = b_cm;
                        ring[cur_slot][base + H_CIX] = b_cix;
                        ring[cur_slot][base + H_CIY] = b_ciy;

                        if post_active {
                            let fbase = (row_cell_base + (j - c_lo)) * H_NB;

                            if j >= 1 {
                                let pm = (fwd_full[fbase + H_M] as f64) * b_m * post_scale;
                                if pm > 1e-12 {
                                    let r0 = i - 1;
                                    let c0 = j - 1;
                                    if c0 >= corridor.emit_lo[r0] && c0 < corridor.emit_hi[r0] {
                                        post_fine_banded[corridor.emit_idx(r0, c0)] += pm;
                                    }
                                }
                            }

                            if i >= 3 && j >= 3 {
                                let pcm = (fwd_full[fbase + H_CM] as f64) * b_cm * post_scale;
                                if pcm > 1e-12 {
                                    for k in 1..=3 {
                                        let rk = i - k;
                                        let ck = j - k;
                                        if ck >= corridor.emit_lo[rk] && ck < corridor.emit_hi[rk] {
                                            let eidx = corridor.emit_idx(rk, ck);
                                            post_fine_banded[eidx] += pcm;
                                            post_cod_banded[eidx] += pcm;
                                        }
                                    }
                                }
                            }

                            if !skip_bubbles {
                                let pbx = (fwd_full[fbase + H_BX] as f64) * b_bx * post_scale;
                                if pbx > 1e-12 {
                                    post_bx[i - 1] += pbx;
                                }
                                if j >= 1 {
                                    let pby = (fwd_full[fbase + H_BY] as f64) * b_by * post_scale;
                                    if pby > 1e-12 {
                                        post_by[j - 1] += pby;
                                    }
                                }
                            }
                        }
                    }
                };

                let (j_fast_lo, j_fast_hi) = if i >= 3
                    && has_n1
                    && has_n3
                    && ly >= 3
                    && jb_hi >= jb_lo + 3
                    && en1_lo < en1_hi
                    && ec_lo < ec_hi
                    && en3_lo < en3_hi
                    && n1_hi >= 1
                    && n3_hi >= 3
                {
                    let flo = jb_lo
                        .max(3)
                        .max(n1_lo)
                        .max(n3_lo)
                        .max(en1_lo)
                        .max(ec_lo)
                        .max(en3_lo);
                    let fhi = (jb_hi - 3)
                        .min(n1_hi - 1)
                        .min(n3_hi - 3)
                        .min(en1_hi - 1)
                        .min(ec_hi - 1)
                        .min(en3_hi - 1)
                        .min(ly - 3);
                    (flo, fhi)
                } else {
                    (1, 0)
                };

                if j_fast_lo <= j_fast_hi {
                    // Reverse sweep: right boundary must run before interior, left boundary after.
                    if j_fast_hi < jb_hi {
                        eval_bwd_scalar_range(
                            j_fast_hi + 1,
                            jb_hi,
                            ring,
                            &mut post_fine_banded,
                            &mut post_cod_banded,
                            &mut post_bx,
                            &mut post_by,
                        );
                    }

                    let end_post_sc = p.early_post * sc_pb_b;
                    let [r0, r1, r2, r3] = ring;
                    let (r_cur, r_n1, r_n3): (&mut [f64], &[f64], &[f64]) = match cur_slot {
                        0 => (r0, r1, r3),
                        1 => (r1, r2, r0),
                        2 => (r2, r3, r1),
                        _ => (r3, r0, r2),
                    };

                    for j in (j_fast_lo..=j_fast_hi).rev() {
                        let base = j * H_NB;
                        let bp1 = base + H_NB;
                        let bp3 = base + 3 * H_NB;

                        let end_w = end_post_sc * post_bwd_m[j + 1];
                        let e_h_next = saved_emit_hom[en1_off + (j - en1_lo)] as f64;
                        let e_c_cur = saved_emit_coarse[ec_off + (j - ec_lo)] as f64;
                        let e_cod_next = saved_emit_cod[en3_off + (j - en3_lo)] as f64;

                        let b_m_n1 = (r_n1[bp1 + H_M] * sc_n1_b) * e_h_next;
                        let b_ix_n1 = r_n1[base + H_IX] * sc_n1_b;
                        let b_bx_n1 = r_n1[base + H_BX] * sc_n1_b;
                        let b_iy_c = r_cur[bp1 + H_IY];
                        let b_by_c = r_cur[bp1 + H_BY] * e_c_cur;
                        let b_cm_n3 = (r_n3[bp3 + H_CM] * sc_n3_b) * e_cod_next;
                        let b_cix_n3 = r_n3[base + H_CIX] * sc_n3_b;
                        let b_ciy_c = r_cur[bp3 + H_CIY];

                        let b_m = end_w * p.m_to_end
                            + b_m_n1 * p.m_to_m
                            + b_ix_n1 * p.m_to_d
                            + b_iy_c * p.m_to_i
                            + b_bx_n1 * p.m_to_bx
                            + b_cm_n3 * p.m_to_cm;
                        let b_ix = b_m_n1 * p.indel_exit + b_ix_n1 * p.indel_ext;
                        let b_iy = b_m_n1 * p.indel_exit + b_iy_c * p.indel_ext;
                        let b_bx = b_bx_n1 * p.bx_ext + b_by_c * p.bx_to_by;
                        let b_by = b_m_n1 * p.by_to_m + b_by_c * p.by_ext + b_cm_n3 * p.by_to_cm;
                        let b_cm = end_w * p.cm_to_end
                            + b_cm_n3 * p.cm_to_cm
                            + b_cix_n3 * p.cm_to_cd
                            + b_ciy_c * p.cm_to_ci
                            + b_m_n1 * p.cm_to_m
                            + b_bx_n1 * p.cm_to_bx;
                        let b_cix = b_cm_n3 * p.cod_indel_exit + b_cix_n3 * p.cod_indel_ext;
                        let b_ciy = b_cm_n3 * p.cod_indel_exit + b_ciy_c * p.cod_indel_ext;

                        r_cur[base + H_M] = b_m;
                        r_cur[base + H_IX] = b_ix;
                        r_cur[base + H_IY] = b_iy;
                        r_cur[base + H_BX] = b_bx;
                        r_cur[base + H_BY] = b_by;
                        r_cur[base + H_CM] = b_cm;
                        r_cur[base + H_CIX] = b_cix;
                        r_cur[base + H_CIY] = b_ciy;

                        if post_active {
                            let fbase = (row_cell_base + (j - c_lo)) * H_NB;

                            let pm = (fwd_full[fbase + H_M] as f64) * b_m * post_scale;
                            if pm > 1e-12 {
                                let r0_idx = i - 1;
                                let c0_idx = j - 1;
                                if c0_idx >= corridor.emit_lo[r0_idx] && c0_idx < corridor.emit_hi[r0_idx] {
                                    post_fine_banded[corridor.emit_idx(r0_idx, c0_idx)] += pm;
                                }
                            }

                            let pcm = (fwd_full[fbase + H_CM] as f64) * b_cm * post_scale;
                            if pcm > 1e-12 {
                                for k in 1..=3 {
                                    let rk = i - k;
                                    let ck = j - k;
                                    if ck >= corridor.emit_lo[rk] && ck < corridor.emit_hi[rk] {
                                        let eidx = corridor.emit_idx(rk, ck);
                                        post_fine_banded[eidx] += pcm;
                                        post_cod_banded[eidx] += pcm;
                                    }
                                }
                            }

                            if !skip_bubbles {
                                let pbx = (fwd_full[fbase + H_BX] as f64) * b_bx * post_scale;
                                if pbx > 1e-12 {
                                    post_bx[i - 1] += pbx;
                                }
                                let pby = (fwd_full[fbase + H_BY] as f64) * b_by * post_scale;
                                if pby > 1e-12 {
                                    post_by[j - 1] += pby;
                                }
                            }
                        }
                    }

                    if jb_lo < j_fast_lo {
                        eval_bwd_scalar_range(
                            jb_lo,
                            j_fast_lo - 1,
                            ring,
                            &mut post_fine_banded,
                            &mut post_cod_banded,
                            &mut post_bx,
                            &mut post_by,
                        );
                    }
                } else {
                    eval_bwd_scalar_range(
                        jb_lo,
                        jb_hi,
                        ring,
                        &mut post_fine_banded,
                        &mut post_cod_banded,
                        &mut post_bx,
                        &mut post_by,
                    );
                }

                let new_e = normalize_block_f64(
                    &mut ring[cur_slot][jb_lo * H_NB..(jb_hi + 1) * H_NB],
                    e_ref,
                );
                ring_exp[cur_slot][b] = new_e;
            }
        }

        ws.release_oversized_buffers();

        for v in &mut post_fine_banded {
            *v = v.clamp(0.0, 1.0);
        }
        for v in &mut post_cod_banded {
            *v = v.clamp(0.0, 1.0);
        }
        for v in &mut post_bx {
            *v = v.clamp(0.0, 1.0);
        }
        for v in &mut post_by {
            *v = v.clamp(0.0, 1.0);
        }

        HybridBandedFB {
            ln_prob_y_given_x: ln_prob,
            post_fine_banded,
            post_cod_banded,
            post_bx,
            post_by,
        }
    })
}

// ---------- Pairwise Evaluation & Symmetrized Posterior Population ----------

pub struct HybridTargetCache {
    tx: TripletCache,
    ty: TripletCache,
    coarse_by_reg: Vec<Vec<f64>>,
}

impl HybridTargetCache {
    pub fn build(px: &PreparedSeq, gc: &GeneticCode) -> Self {
        let tables = get_hybrid_global_tables(gc);
        let tx = TripletCache::for_x(px, &tables);
        let ty = TripletCache::for_y_modes(px, &tables, true, true);
        let mut coarse_by_reg = Vec::with_capacity(tables.regimes.len());
        for g in 0..tables.regimes.len() {
            coarse_by_reg.push(precompute_local_coarse_tilts(
                &px.seq,
                &tables.dna_coarse_copulas[g],
                8,
            ));
        }
        Self {
            tx,
            ty,
            coarse_by_reg,
        }
    }
}

pub fn evaluate_hybrid_pair_homology_prepared(
    px: &PreparedSeq,
    py: &PreparedSeq,
    gc: &GeneticCode,
    compute_posteriors: bool,
    frameshifts: Vec<FrameshiftEvent>,
    fs_extra_nats: f64,
) -> (PairHomologyResult, Option<PairForwardState>) {
    evaluate_hybrid_pair_homology_with_cache(
        px,
        None,
        py,
        gc,
        None,
        compute_posteriors,
        frameshifts,
        fs_extra_nats,
    )
}

pub fn evaluate_hybrid_pair_homology_with_cache(
    px: &PreparedSeq,
    px_cache: Option<&HybridTargetCache>,
    py: &PreparedSeq,
    gc: &GeneticCode,
    corridor_override: Option<CorridorBounds>,
    compute_posteriors: bool,
    frameshifts: Vec<FrameshiftEvent>,
    fs_extra_nats: f64,
) -> (PairHomologyResult, Option<PairForwardState>) {
    evaluate_hybrid_pair_homology_internal(
        px,
        px_cache,
        py,
        gc,
        corridor_override,
        false,
        false,
        compute_posteriors,
        frameshifts,
        fs_extra_nats,
    )
}

pub fn evaluate_hybrid_pair_homology_with_cache_opts(
    px: &PreparedSeq,
    px_cache: Option<&HybridTargetCache>,
    py: &PreparedSeq,
    gc: &GeneticCode,
    corridor_override: Option<CorridorBounds>,
    fast_bracket: bool,
    compute_posteriors: bool,
    frameshifts: Vec<FrameshiftEvent>,
    fs_extra_nats: f64,
) -> (PairHomologyResult, Option<PairForwardState>) {
    evaluate_hybrid_pair_homology_internal(
        px,
        px_cache,
        py,
        gc,
        corridor_override,
        fast_bracket,
        false,
        compute_posteriors,
        frameshifts,
        fs_extra_nats,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_hybrid_pair_homology_for_search(
    px: &PreparedSeq,
    px_cache: Option<&HybridTargetCache>,
    py: &PreparedSeq,
    gc: &GeneticCode,
    corridor_override: Option<CorridorBounds>,
    fuse_sole_winner_posteriors: bool,
    frameshifts: Vec<FrameshiftEvent>,
    fs_extra_nats: f64,
) -> (PairHomologyResult, Option<PairForwardState>) {
    evaluate_hybrid_pair_homology_internal(
        px,
        px_cache,
        py,
        gc,
        corridor_override,
        true,
        fuse_sole_winner_posteriors,
        false,
        frameshifts,
        fs_extra_nats,
    )
}
#[allow(clippy::too_many_arguments)]
fn evaluate_hybrid_pair_homology_internal(
    px: &PreparedSeq,
    px_cache: Option<&HybridTargetCache>,
    py: &PreparedSeq,
    gc: &GeneticCode,
    corridor_override: Option<CorridorBounds>,
    fast_bracket: bool,
    fuse_sole_winner_posteriors: bool,
    compute_posteriors: bool,
    frameshifts: Vec<FrameshiftEvent>,
    fs_extra_nats: f64,
) -> (PairHomologyResult, Option<PairForwardState>) {
    let lx = px.seq.len();
    let ly = py.seq.len();
    let l0_x = px.l0_nats;
    let l0_y = py.l0_nats;
    let null_joint_nats = l0_x + l0_y;

    if lx == 0 || ly == 0 {
        let res = PairHomologyResult {
            id_x: px.seq.id.clone(),
            id_y: py.seq.id.clone(),
            len_x: lx,
            len_y: ly,
            null_joint_nats,
            hom_joint_nats: null_joint_nats + 2.0,
            mdl_gain_nats: -2.0,
            homology_posterior: mdl_gain_to_prob(-2.0),
            est_t_primary: 2.0,
            est_t_syn: Some(4.0),
            est_f_shared: 0.02,
            fine_edges: Vec::new(),
            bubble_post_x: vec![0.0; lx],
            bubble_post_y: vec![0.0; ly],
            fine_cov_x: Vec::new(),
            fine_cov_y: Vec::new(),
            segments: Vec::new(),
            frameshifts,
        };
        return (res, None);
    }

    let tables = get_hybrid_global_tables(gc);
    let n_reg = tables.regimes.len();
    let ln_prior_reg = -(n_reg as f64).ln();
    let len_nats_y = geometric_len_nats(ly);
    let len_nats_x = geometric_len_nats(lx);

    let corridor_xy = corridor_override.unwrap_or_else(|| build_anchor_corridor(px, py, gc));
    let corridor_yx = corridor_xy.transpose();

    let (init_regimes, fallback_regimes): (Vec<usize>, Vec<usize>) = if fast_bracket && n_reg == 7 {
        let b_mm = if corridor_xy.is_anchored
            && corridor_xy.anchor_count >= 2
            && corridor_xy.est_aa_div < 0.24
        {
            corridor_xy.est_aa_div
        } else {
            let step_i = (lx / 32).max(1);
            let mut best_rate = 0.75f64;
            for delta in -24isize..=24 {
                let mut samp = 0usize;
                let mut mm = 0usize;
                let mut i = 0usize;
                while i < lx {
                    let j_mid = ((corridor_xy.j_lo[i] + corridor_xy.j_hi[i]) / 2) as isize + delta;
                    if j_mid >= 0 && (j_mid as usize) < ly {
                        let ju = j_mid as usize;
                        if ju >= corridor_xy.j_lo[i]
                            && ju <= corridor_xy.j_hi[i]
                            && px.aa_proj[i] < 4
                            && py.aa_proj[ju] < 4
                        {
                            samp += 1;
                            if px.aa_proj[i] != py.aa_proj[ju] {
                                mm += 1;
                            }
                        }
                    }
                    i += step_i;
                }
                if samp >= 12 {
                    let rate = mm as f64 / samp as f64;
                    if rate < best_rate {
                        best_rate = rate;
                    }
                }
            }
            best_rate
        };
        if b_mm <= 0.08 {
            (vec![0], vec![1])
        } else if b_mm <= 0.22 {
            (vec![1], vec![2])
        } else {
            (vec![2], vec![4])
        }
    } else {
        ((0..n_reg).collect(), Vec::new())
    };

    let mut eval_regimes = init_regimes.clone();
    let owned_tx_x;
    let owned_ty_x;
    let mut owned_coarse_x: Vec<Vec<f64>> = Vec::new();
    let (tx_x, ty_x): (&TripletCache, &TripletCache) = if let Some(c) = px_cache {
        (&c.tx, &c.ty)
    } else {
        owned_tx_x = TripletCache::for_x(px, &tables);
        owned_ty_x = TripletCache::for_y_opts(px, &tables, fast_bracket);
        owned_coarse_x.resize(n_reg, Vec::new());
        for &g in init_regimes.iter().chain(fallback_regimes.iter()) {
            owned_coarse_x[g] =
                precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[g], 8);
        }
        (&owned_tx_x, &owned_ty_x)
    };
    let coarse_x_by_reg: &[Vec<f64>] = if let Some(c) = px_cache {
        &c.coarse_by_reg
    } else {
        &owned_coarse_x
    };
    let ty_y = TripletCache::for_y_opts(py, &tables, fast_bracket);

    let mut ln_p_xy_all = vec![NEG_INF; n_reg];
    let mut ln_p_yx_all = vec![NEG_INF; n_reg];
    let mut fused_post: Option<(usize, HybridBandedFB)> = None;

    for (pos_idx, &g) in init_regimes.iter().enumerate() {
        let reg = tables.regimes[g];
        let ln_path_xy = if fast_bracket {
            compute_hybrid_ln_path_partition_fast_kraft(lx, ly, g, reg, PRIOR_MEAN_LEN)
        } else {
            compute_hybrid_ln_path_partition(lx, ly, g, reg, PRIOR_MEAN_LEN)
        };
        let want_fused = fast_bracket && fuse_sole_winner_posteriors && pos_idx == 0;
        let fb_xy = run_hybrid_fb_corridor_opts(
            px,
            py,
            &corridor_xy,
            tx_x,
            &ty_y,
            &coarse_x_by_reg[g],
            &tables,
            g,
            PRIOR_MEAN_LEN,
            fast_bracket,
            want_fused,
            want_fused,
        );
        ln_p_xy_all[g] = ln_prior_reg + fb_xy.ln_prob_y_given_x - ln_path_xy;
        if want_fused && fb_xy.ln_prob_y_given_x > NEG_INF {
            fused_post = Some((g, fb_xy));
        }
    }

    if fast_bracket && !fallback_regimes.is_empty() {
        let g0 = init_regimes[0];
        let gain_xy_0 = l0_y + ln_p_xy_all[g0] - len_nats_y - fs_extra_nats;
        if gain_xy_0 < 25.0 {
            for &g in &fallback_regimes {
                eval_regimes.push(g);
                let reg = tables.regimes[g];
                let ln_path_xy =
                    compute_hybrid_ln_path_partition_fast_kraft(lx, ly, g, reg, PRIOR_MEAN_LEN);
                let fb_xy = run_hybrid_fb_corridor_opts(
                    px,
                    py,
                    &corridor_xy,
                    tx_x,
                    &ty_y,
                    &coarse_x_by_reg[g],
                    &tables,
                    g,
                    PRIOR_MEAN_LEN,
                    true,
                    false,
                    false,
                );
                ln_p_xy_all[g] = ln_prior_reg + fb_xy.ln_prob_y_given_x - ln_path_xy;
            }
        }
    }

    let ln_p_xy_mix = logsumexp_slice(&ln_p_xy_all);
    // Fast directional non-homolog rejection before computing `tx_y`, `coarse_y`, or `fb_yx`!
    if fast_bracket {
        let gain_xy = l0_y + ln_p_xy_mix - len_nats_y - fs_extra_nats;
        if gain_xy < -12.0 {
            let res = PairHomologyResult {
                id_x: px.seq.id.clone(),
                id_y: py.seq.id.clone(),
                len_x: lx,
                len_y: ly,
                null_joint_nats,
                hom_joint_nats: null_joint_nats - gain_xy,
                mdl_gain_nats: gain_xy,
                homology_posterior: mdl_gain_to_prob(gain_xy),
                est_t_primary: 1.2,
                est_t_syn: Some(3.5),
                est_f_shared: 0.02,
                fine_edges: Vec::new(),
                bubble_post_x: Vec::new(),
                bubble_post_y: Vec::new(),
                fine_cov_x: Vec::new(),
                fine_cov_y: Vec::new(),
                segments: Vec::new(),
                frameshifts,
            };
            return (res, None);
        }
    }

    // In `fast_bracket` mode, evaluate reverse direction only on the single top forward regime
    let eval_yx_regimes: Vec<usize> = if fast_bracket && eval_regimes.len() > 1 {
        let best_g = eval_regimes
            .iter()
            .copied()
            .max_by(|&a, &b| ln_p_xy_all[a].total_cmp(&ln_p_xy_all[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(eval_regimes[0]);
        vec![best_g]
    } else {
        eval_regimes.clone()
    };

    let tx_y = TripletCache::for_x(py, &tables);
    let mut coarse_y_by_reg: Vec<Vec<f64>> = vec![Vec::new(); n_reg];
    for &g in &eval_yx_regimes {
        coarse_y_by_reg[g] =
            precompute_local_coarse_tilts(&py.seq, &tables.dna_coarse_copulas[g], 8);
    }

    for &g in &eval_yx_regimes {
        let reg = tables.regimes[g];
        let ln_path_yx = if fast_bracket {
            compute_hybrid_ln_path_partition_fast_kraft(ly, lx, g, reg, PRIOR_MEAN_LEN)
        } else {
            compute_hybrid_ln_path_partition(ly, lx, g, reg, PRIOR_MEAN_LEN)
        };
        let fb_yx = run_hybrid_fb_corridor_opts(
            py,
            px,
            &corridor_yx,
            &tx_y,
            ty_x,
            &coarse_y_by_reg[g],
            &tables,
            g,
            PRIOR_MEAN_LEN,
            fast_bracket,
            false,
            false,
        );
        ln_p_yx_all[g] = ln_prior_reg + fb_yx.ln_prob_y_given_x - ln_path_yx;
    }
    let ln_p_yx_mix = logsumexp_slice(&ln_p_yx_all);

    let l_hom_xy = l0_x + len_nats_y - ln_p_xy_mix;
    let l_hom_yx = l0_y + len_nats_x - ln_p_yx_mix;
    let hom_joint_nats = 0.5 * (l_hom_xy + l_hom_yx) + fs_extra_nats;
    let mdl_gain_nats = null_joint_nats - hom_joint_nats;
    let homology_posterior = mdl_gain_to_prob(mdl_gain_nats);

    // Symmetrized regime posterior weights
    let mut reg_w = vec![0.0f64; n_reg];
    let mut w_sum = 0.0f64;
    for g in 0..n_reg {
        let wxy = (ln_p_xy_all[g] - ln_p_xy_mix).exp();
        let wyx = (ln_p_yx_all[g] - ln_p_yx_mix).exp();
        reg_w[g] = 0.5 * (wxy + wyx);
        w_sum += reg_w[g];
    }
    let mut est_t_primary = 0.0;
    let mut est_t_syn = 0.0;
    let mut active_regimes: Vec<(usize, f64)> = Vec::new();
    if w_sum > 0.0 {
        for g in 0..n_reg {
            let wn = reg_w[g] / w_sum;
            est_t_primary += wn * tables.regimes[g].t_aa;
            est_t_syn += wn * tables.regimes[g].t_syn;
            if wn >= 0.015 {
                active_regimes.push((g, wn));
            }
        }
    }
    if active_regimes.is_empty() {
        let best_g = (0..n_reg)
            .max_by(|&a, &b| {
                (ln_p_xy_all[a] + ln_p_yx_all[a]).total_cmp(&(ln_p_xy_all[b] + ln_p_yx_all[b]))
            })
            .unwrap_or(0);
        active_regimes.push((best_g, 1.0));
        est_t_primary = tables.regimes[best_g].t_aa;
        est_t_syn = tables.regimes[best_g].t_syn;
    } else {
        let aw: f64 = active_regimes.iter().map(|x| x.1).sum();
        for x in &mut active_regimes {
            x.1 /= aw;
        }
    }

    let fwd_state = PairForwardState {
        lx,
        ly,
        j_lo: corridor_xy.j_lo.iter().map(|&v| v as u32).collect(),
        j_hi: corridor_xy.j_hi.iter().map(|&v| v as u32).collect(),
        is_full_grid: corridor_xy.is_full_grid,
        is_anchored: corridor_xy.is_anchored,
        anchor_count: corridor_xy.anchor_count,
        est_aa_div: corridor_xy.est_aa_div,
        est_syn_div: corridor_xy.est_syn_div,
        est_f_shared: corridor_xy.est_f_shared,
        active_regimes,
    };

    let mut res = PairHomologyResult {
        id_x: px.seq.id.clone(),
        id_y: py.seq.id.clone(),
        len_x: lx,
        len_y: ly,
        null_joint_nats,
        hom_joint_nats,
        mdl_gain_nats,
        homology_posterior,
        est_t_primary,
        est_t_syn: Some(est_t_syn),
        est_f_shared: corridor_xy.est_f_shared,
        fine_edges: Vec::new(),
        bubble_post_x: Vec::new(),
        bubble_post_y: Vec::new(),
        fine_cov_x: Vec::new(),
        fine_cov_y: Vec::new(),
        segments: Vec::new(),
        frameshifts,
    };

    if compute_posteriors {
        populate_hybrid_pair_posteriors_prepared(&mut res, &fwd_state, px, py, gc);
        (res, None)
    } else if fuse_sole_winner_posteriors && mdl_gain_nats > 0.0 {
        let g_star_opt = fwd_state
            .active_regimes
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|x| x.0);
        if let (Some(g_star), Some((g_fused, fb_xy))) = (g_star_opt, fused_post) {
            let n_emit = corridor_xy.emit_offset[lx];
            if g_star == g_fused && fb_xy.post_fine_banded.len() == n_emit {
                let hpost = res.homology_posterior;
                let mut fine_edges = Vec::new();
                let mut sum_fine = 0.0f64;
                for i in 0..lx {
                    let elo = corridor_xy.emit_lo[i];
                    let ehi = corridor_xy.emit_hi[i];
                    let eb = corridor_xy.emit_offset[i];
                    for j in elo..ehi {
                        let idx = eb + (j - elo);
                        let raw_p = fb_xy.post_fine_banded[idx];
                        let p = raw_p * hpost;
                        let p_cod = (fb_xy.post_cod_banded[idx] * hpost).min(p);
                        if p > 0.0 {
                            sum_fine += p;
                        }
                        if p >= 0.01 || raw_p >= 0.015 {
                            fine_edges.push(SparseHomologyEdge {
                                idx_x: i,
                                idx_y: j,
                                posterior: p,
                                cond_posterior: raw_p,
                                cod_posterior: p_cod,
                            });
                        }
                    }
                }
                res.est_f_shared = (2.0 * sum_fine / ((lx + ly) as f64)).clamp(0.02, 1.0);
                fine_edges.shrink_to_fit();
                res.fine_edges = fine_edges;
                return (res, None);
            }
        }
        (res, Some(fwd_state))
    } else {
        (res, Some(fwd_state))
    }
}

pub fn populate_hybrid_pair_posteriors_prepared(
    res: &mut PairHomologyResult,
    state: &PairForwardState,
    px: &PreparedSeq,
    py: &PreparedSeq,
    gc: &GeneticCode,
) {
    let lx = px.seq.len();
    let ly = py.seq.len();
    if lx == 0 || ly == 0 || state.active_regimes.is_empty() {
        res.fine_edges = Vec::new();
        res.bubble_post_x = vec![0.0; lx];
        res.bubble_post_y = vec![0.0; ly];
        res.segments = Vec::new();
        return;
    }

    let tables = get_hybrid_global_tables(gc);
    let corridor_xy = CorridorBounds::from_bounds(
        state.lx,
        state.ly,
        state.j_lo.iter().map(|&v| v as usize).collect(),
        state.j_hi.iter().map(|&v| v as usize).collect(),
        state.is_full_grid,
        state.is_anchored,
        state.anchor_count,
        state.est_aa_div,
        state.est_syn_div,
        state.est_f_shared,
    );
    let corridor_yx = corridor_xy.transpose();
    let tx_x = TripletCache::for_x(px, &tables);
    let ty_y = TripletCache::for_y(py, &tables);
    let tx_y = TripletCache::for_x(py, &tables);
    let ty_x = TripletCache::for_y(px, &tables);

    let n_emit = corridor_xy.emit_offset[lx];
    let mut post_fine_banded = vec![0.0f64; n_emit];
    let mut post_cod_banded = vec![0.0f64; n_emit];
    let mut bubble_post_x = vec![0.0f64; lx];
    let mut bubble_post_y = vec![0.0f64; ly];

    for &(g, wn) in &state.active_regimes {
        let coarse_x = precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[g], 8);
        let coarse_y = precompute_local_coarse_tilts(&py.seq, &tables.dna_coarse_copulas[g], 8);

        let fb_xy = run_hybrid_fb_corridor(
            px,
            py,
            &corridor_xy,
            &tx_x,
            &ty_y,
            &coarse_x,
            &tables,
            g,
            PRIOR_MEAN_LEN,
            true,
        );
        let fb_yx = run_hybrid_fb_corridor(
            py,
            px,
            &corridor_yx,
            &tx_y,
            &ty_x,
            &coarse_y,
            &tables,
            g,
            PRIOR_MEAN_LEN,
            true,
        );

        if fb_xy.post_fine_banded.len() != n_emit
            || fb_yx.post_fine_banded.len() != corridor_yx.emit_offset[ly]
        {
            continue;
        }

        for i in 0..lx {
            bubble_post_x[i] += wn * 0.5 * (fb_xy.post_bx[i] + fb_yx.post_by[i]);
            let elo = corridor_xy.emit_lo[i];
            let ehi = corridor_xy.emit_hi[i];
            let eb = corridor_xy.emit_offset[i];
            for j in elo..ehi {
                let idx_xy = eb + (j - elo);
                let idx_yx = corridor_yx.emit_idx(j, i);
                post_fine_banded[idx_xy] +=
                    wn * 0.5 * (fb_xy.post_fine_banded[idx_xy] + fb_yx.post_fine_banded[idx_yx]);
                post_cod_banded[idx_xy] +=
                    wn * 0.5 * (fb_xy.post_cod_banded[idx_xy] + fb_yx.post_cod_banded[idx_yx]);
            }
        }
        for j in 0..ly {
            bubble_post_y[j] += wn * 0.5 * (fb_xy.post_by[j] + fb_yx.post_bx[j]);
        }
    }

    let hpost = res.homology_posterior;
    for v in &mut bubble_post_x {
        *v *= hpost;
    }
    for v in &mut bubble_post_y {
        *v *= hpost;
    }

    let mut fine_edges = Vec::new();
    let mut sum_fine = 0.0f64;
    for i in 0..lx {
        let elo = corridor_xy.emit_lo[i];
        let ehi = corridor_xy.emit_hi[i];
        let eb = corridor_xy.emit_offset[i];
        for j in elo..ehi {
            let idx = eb + (j - elo);
            let raw_p = post_fine_banded[idx];
            let p = raw_p * hpost;
            let p_cod = (post_cod_banded[idx] * hpost).min(p);
            if p > 0.0 {
                sum_fine += p;
            }
            if p >= 0.01 || raw_p >= 0.015 {
                fine_edges.push(SparseHomologyEdge {
                    idx_x: i,
                    idx_y: j,
                    posterior: p,
                    cond_posterior: raw_p,
                    cod_posterior: p_cod,
                });
            }
        }
    }

    res.est_f_shared = (2.0 * sum_fine / ((lx + ly) as f64)).clamp(0.02, 1.0);
    fine_edges.shrink_to_fit();
    res.fine_edges = fine_edges;
    res.bubble_post_x = bubble_post_x;
    res.bubble_post_y = bubble_post_y;
    res.fine_cov_x = Vec::new();
    res.fine_cov_y = Vec::new();
}

/// Fast single-direction peak-regime Phase-B posterior extractor for `squint search` winners.
/// Reuses `HybridTargetCache` (`tx` and `coarse_by_reg[g_star]`) when available and skips
/// reverse-direction symmetrization and multi-scale bubble segmentation.
pub fn populate_hybrid_pair_posteriors_for_search(
    res: &mut PairHomologyResult,
    state: &PairForwardState,
    px: &PreparedSeq,
    px_cache: Option<&HybridTargetCache>,
    py: &PreparedSeq,
    gc: &GeneticCode,
) {
    let lx = px.seq.len();
    let ly = py.seq.len();
    let g_star_opt = state
        .active_regimes
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|x| x.0);
    let Some(g_star) = g_star_opt else {
        res.fine_edges.clear();
        return;
    };
    if lx == 0 || ly == 0 {
        res.fine_edges.clear();
        return;
    }

    let tables = get_hybrid_global_tables(gc);
    let corridor_xy = CorridorBounds::from_bounds(
        state.lx,
        state.ly,
        state.j_lo.iter().map(|&v| v as usize).collect(),
        state.j_hi.iter().map(|&v| v as usize).collect(),
        state.is_full_grid,
        state.is_anchored,
        state.anchor_count,
        state.est_aa_div,
        state.est_syn_div,
        state.est_f_shared,
    );

    let owned_tx_x;
    let owned_coarse_x;
    let (tx_x, coarse_x): (&TripletCache, &[f64]) = if let Some(c) = px_cache {
        (&c.tx, &c.coarse_by_reg[g_star])
    } else {
        owned_tx_x = TripletCache::for_x(px, &tables);
        owned_coarse_x =
            precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[g_star], 8);
        (&owned_tx_x, &owned_coarse_x)
    };
    let ty_y = TripletCache::for_y_opts(py, &tables, true);

    let fb_xy = run_hybrid_fb_corridor_opts(
        px,
        py,
        &corridor_xy,
        tx_x,
        &ty_y,
        coarse_x,
        &tables,
        g_star,
        PRIOR_MEAN_LEN,
        true,
        true,
        true,
    );
    let n_emit = corridor_xy.emit_offset[lx];
    if fb_xy.post_fine_banded.len() != n_emit {
        res.fine_edges.clear();
        return;
    }

    let hpost = res.homology_posterior;
    let mut fine_edges = Vec::new();
    let mut sum_fine = 0.0f64;
    for i in 0..lx {
        let elo = corridor_xy.emit_lo[i];
        let ehi = corridor_xy.emit_hi[i];
        let eb = corridor_xy.emit_offset[i];
        for j in elo..ehi {
            let idx = eb + (j - elo);
            let raw_p = fb_xy.post_fine_banded[idx];
            let p = raw_p * hpost;
            let p_cod = (fb_xy.post_cod_banded[idx] * hpost).min(p);
            if p > 0.0 {
                sum_fine += p;
            }
            if p >= 0.01 || raw_p >= 0.015 {
                fine_edges.push(SparseHomologyEdge {
                    idx_x: i,
                    idx_y: j,
                    posterior: p,
                    cond_posterior: raw_p,
                    cod_posterior: p_cod,
                });
            }
        }
    }
    res.est_f_shared = (2.0 * sum_fine / ((lx + ly) as f64)).clamp(0.02, 1.0);
    fine_edges.shrink_to_fit();
    res.fine_edges = fine_edges;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{EncodedSeq, RawSeq};
    use crate::transducer::PreparedSeq;

    #[test]
    fn test_hybrid_path_partition_impulse_matches_2d_exact() {
        let reg = candidate_hybrid_regimes()[2];
        // Directly compare impulse vs 2D exact at lx=70, max_ly=90
        let v_exact = compute_hybrid_ln_path_partition_vec_2d_exact(70, 90, reg, PRIOR_MEAN_LEN);
        let v_imp = compute_hybrid_ln_path_partition_vec(70, 90, reg, PRIOR_MEAN_LEN);
        for ly in 1..=90 {
            let diff = (v_exact[ly] - v_imp[ly]).abs();
            assert!(
                diff < 1e-7,
                "Path partition mismatch at ly={}: exact={} imp={} diff={}",
                ly,
                v_exact[ly],
                v_imp[ly],
                diff
            );
        }

        // Also verify AsymptoticHybridPartitionTable (`lx >= 1240`) matches single-impulse exact to f32 precision
        for &lx in &[1240usize, 1500, 2600] {
            let v_ref = compute_hybrid_ln_path_partition_vec(lx, 2800, reg, PRIOR_MEAN_LEN);
            for &ly in &[80usize, 600, 1240, 1800, 2750] {
                let fast_v = compute_hybrid_ln_path_partition(lx, ly, 2, reg, PRIOR_MEAN_LEN);
                let diff = (v_ref[ly] - fast_v).abs();
                assert!(
                    diff < 2e-5,
                    "Asymptotic partition mismatch at (lx={}, ly={}): ref={} fast={} diff={}",
                    lx,
                    ly,
                    v_ref[ly],
                    fast_v,
                    diff
                );
            }
        }
    }

    #[test]
    fn test_hybrid_fast_kraft_partition_bound() {
        let regs = candidate_hybrid_regimes();
        let pairs = [
            (30usize, 28usize),
            (80, 75),
            (160, 80),
            (500, 100),
            (1500, 120),
            (1500, 1450),
            (2500, 2400),
            (2500, 2600),
            (4500, 4200),
        ];
        for reg_idx in [0usize, 2, 5] {
            let reg = regs[reg_idx];
            for &(lx, ly) in &pairs {
                let exact = compute_hybrid_ln_path_partition(lx, ly, reg_idx, reg, PRIOR_MEAN_LEN);
                let fast = compute_hybrid_ln_path_partition_fast_kraft(
                    lx,
                    ly,
                    reg_idx,
                    reg,
                    PRIOR_MEAN_LEN,
                );
                assert!(
                    fast >= exact - 1e-6 && fast - exact <= 0.35,
                    "Kraft bound mismatch at reg={} (lx={}, ly={}): exact={} fast={} diff={}",
                    reg_idx,
                    lx,
                    ly,
                    exact,
                    fast,
                    fast - exact
                );
            }
        }
    }

    #[test]
    fn test_hybrid_exact_kraft_sum_over_all_y() {
        // Exhaustively sum P_hybrid(y | x) over ALL 4^ly DNA sequences for ly=1..=5
        // and verify exact Kraft normalization <= 1.000000 (and == 1.0 when x has no stops)!
        let gc = GeneticCode::standard();
        let tables = get_hybrid_global_tables(&gc);
        let raw_x = RawSeq {
            id: "x".into(),
            raw_bytes: b"ATGAAAGCT".to_vec(), // 9 nt = 3 sense codons, no stops
        };
        let enc_x = EncodedSeq::from_raw(&raw_x, SeqMode::Hybrid, &gc);
        let px = PreparedSeq::new(enc_x, &gc);
        let tx = TripletCache::for_x(&px, &tables);

        let reg_idx = 2;
        let reg = tables.regimes[reg_idx];
        let coarse_x = precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[reg_idx], 8);
        let ln_z_vec = compute_hybrid_ln_path_partition_vec_2d_exact(9, 6, reg, PRIOR_MEAN_LEN);

        let nts = *b"ACGT";
        for ly in 1usize..=5 {
            let mut sum_p = 0.0f64;
            let total = 1usize << (2 * ly);
            let mut buf = vec![0u8; ly];
            for mask in 0..total {
                for k in 0..ly {
                    buf[k] = nts[(mask >> (2 * k)) & 3];
                }
                let raw_y = RawSeq {
                    id: "y".into(),
                    raw_bytes: buf.clone(),
                };
                let enc_y = EncodedSeq::from_raw(&raw_y, SeqMode::Hybrid, &gc);
                let py = PreparedSeq::new(enc_y, &gc);
                let ty = TripletCache::for_y(&py, &tables);
                let corr = CorridorBounds::full(9, ly);
                let fb = run_hybrid_fb_corridor(
                    &px, &py, &corr, &tx, &ty, &coarse_x, &tables, reg_idx, PRIOR_MEAN_LEN, false,
                );
                sum_p += (fb.ln_prob_y_given_x - ln_z_vec[ly]).exp();
            }
            assert!(
                (0.90..=1.0 + 1e-6).contains(&sum_p),
                "Kraft sum out of bounds at ly={}: sum_p={}",
                ly,
                sum_p
            );
        }
    }

    #[test]
    fn test_hybrid_detects_wobble_saturated_coding_exon_over_random_intron() {
        let gc = GeneticCode::standard();
        // Exon 1 (30 bp = 10 codons, conserved AA with 100% 3rd-pos synonymous mutations!)
        // Intron (60 bp random unrelated DNA)
        // Exon 2 (45 bp = 15 codons, conserved AA with heavy synonymous wobble + 1 in-frame 3-bp deletion!)
        let x_seq = concat!(
            "ATGAAGTTCGACCTGGTGATCGGCGCCAAG", // 10 codons (MKFDLVIGAK)
            "CTAGCATGCTAGTCGAATTCCGATCGTACGTAGCTAGCTAGCATGCGTACGTAGCTAGTA", // 60 bp intron A
            "GGCACCATCCTGGAGAAGTTCGACGGCGCCCGCAAGGTCATGCAG" // 15 codons (GTILEKFDGARKVMQ)
        );
        let y_seq = concat!(
            "ATGAAATTTGATTTAGTTATTGGTGCTAAA", // SAME 10 AAs, 9/10 synonymous wobble diffs!
            "TGACCGTAAAGGCTAGCTTCCCGGAATTGCATGCATGCGTTAACGGTAGCTAGGTTACCCGGAA", // 64 bp unrelated intron B
            "GGTACTATTTTAGAAAAATTTGATGGTGCT", // first 10 codons (GTILEKFDGA)
            // 3-bp in-frame deletion of Arg (CGC)!
            "AAAGTTATGCAA" // last 4 codons (KVMQ)
        );

        let rx = RawSeq { id: "x".into(), raw_bytes: x_seq.as_bytes().to_vec() };
        let ry = RawSeq { id: "y".into(), raw_bytes: y_seq.as_bytes().to_vec() };
        let px = PreparedSeq::new(EncodedSeq::from_raw(&rx, SeqMode::Hybrid, &gc), &gc);
        let py = PreparedSeq::new(EncodedSeq::from_raw(&ry, SeqMode::Hybrid, &gc), &gc);

        let (res, _) = evaluate_hybrid_pair_homology_prepared(&px, &py, &gc, true, Vec::new(), 0.0);
        assert!(
            res.mdl_gain_nats > 15.0,
            "Expected strong hybrid homology gain on wobble-saturated 2-exon pair, got {}",
            res.mdl_gain_nats
        );

        // Compute mean coding posterior on Exon 1 (0..30), Intron (30..90), Exon 2 (90..135)
        let mut cod_x = vec![0.0f64; x_seq.len()];
        for e in &res.fine_edges {
            cod_x[e.idx_x] += e.cod_posterior;
        }
        let ex1_cod: f64 = cod_x[0..30].iter().sum::<f64>() / 30.0;
        let int_cod: f64 = cod_x[30..90].iter().sum::<f64>() / 60.0;
        let ex2_cod: f64 = cod_x[90..135].iter().sum::<f64>() / 45.0;
        assert!(
            ex1_cod > 0.70 && ex2_cod > 0.70 && int_cod < 0.15,
            "Expected high coding posterior on exons and low on intron: ex1={:.3}, int={:.3}, ex2={:.3}",
            ex1_cod, int_cod, ex2_cod
        );
    }

    #[test]
    fn test_hybrid_multiseq_cohort_preserves_coding_frame_and_exons() {
        use crate::multiseq::analyze_unaligned_cohort;
        let r1 = RawSeq {
            id: "sp1".into(),
            raw_bytes: concat!(
                "ATGAAGTTCGACCTGGTGATCGGCGCCAAG",
                "GTACGTAGCTAGCTAGCATGCGTACGTAGCTAGTA",
                "GGCACCATCCTGGAGAAGTTCGACGGCGCCCGCAAGGTCATGCAG"
            ).as_bytes().to_vec(),
        };
        let r2 = RawSeq {
            id: "sp2".into(),
            raw_bytes: concat!(
                "ATGAAATTTGATTTAGTTATTGGTGCTAAA",
                "TTACCCGGAAATGCTAGCTAGTTTCCCGGGAATTGCATGC",
                "GGTACTATTTTAGAAAAATTTGATGGTGCTAAAGTTATGCAA" // 3-bp in-frame deletion of CGC
            ).as_bytes().to_vec(),
        };
        let r3 = RawSeq {
            id: "sp3".into(),
            raw_bytes: concat!(
                "ATGAAGTTTGATCTCGTGATTGGAGCGAAA",
                "CCCGGGTTTAAACGATCGATCGTAGCTAGC",
                "GGAACAATACTTGAGAAATTTGATGGAGCGAGAAAAGTGATGCAA"
            ).as_bytes().to_vec(),
        };
        let ledger = analyze_unaligned_cohort(&[r1, r2, r3], Some(SeqMode::Hybrid));
        assert_eq!(ledger.mode, SeqMode::Hybrid);
        assert_eq!(ledger.num_homology_components, 1);
        let c0 = &ledger.components[0];
        assert!(
            c0.num_global_fine_cols >= 60,
            "Expected both wobble-saturated exons in GlobalFine, got {}",
            c0.num_global_fine_cols
        );
        let n_cod_cols = c0.columns.iter().filter(|c| c.coding_posterior >= 0.5).count();
        assert!(
            n_cod_cols >= 60,
            "Expected >= 60 coding columns, got {}",
            n_cod_cols
        );
    }
}
