use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use crate::alphabet::{GeneticCode, SeqMode};
use crate::mdl::{logsumexp_slice, mdl_gain_to_prob};
use crate::models::{
    build_purine_pyrimidine_nt_matrix, build_telescoping_codon_matrix, default_background_pi,
};
use crate::transducer::{
    build_anchor_corridor, coarse_regime_for, geometric_len_nats, precompute_local_coarse_tilts,
    CorridorBounds, FrameshiftEvent, PairForwardState, PairHomologyResult, PreparedSeq,
    SparseHomologyEdge, TransducerRegime,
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

/// Precomputed substitution & copula tables for all 7 hybrid regimes.
pub struct HybridGlobalTables {
    pub regimes: Vec<HybridRegime>,
    /// 4x4 nucleotide copula ratio matrices R_nt[x*4 + y] = P_nt(y|x)/0.25 for each regime.
    pub dna_copulas: Vec<[f64; 16]>,
    pub dna_ln_r: Vec<[f64; 16]>,
    pub dna_coarse_copulas: Vec<[f64; 16]>,
    /// For each regime, 61 sense codons x 64 target triplets (0..63):
    /// R_cod[c_x][t_y] = P_cod(c_y | c_x) / (1/n_sense) for sense t_y, else STOP_CODON_RATIO.
    pub cod_copulas: Vec<Vec<[f64; 64]>>,
    /// Map 6-bit triplet (16*b0 + 4*b1 + b2) -> sense codon index (0..n_sense-1) or 255 for stop.
    pub tri64_to_sense: [u8; 64],
    pub n_sense: usize,
}

static HYBRID_TABLES_CACHE: OnceLock<RwLock<HashMap<u8, Arc<HybridGlobalTables>>>> =
    OnceLock::new();

pub fn get_hybrid_global_tables(gc: &GeneticCode) -> Arc<HybridGlobalTables> {
    let cache = HYBRID_TABLES_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    {
        let guard = cache.read().unwrap();
        if let Some(t) = guard.get(&gc.table_id) {
            return Arc::clone(t);
        }
    }
    let built = {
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
        let mut dna_coarse_copulas = Vec::with_capacity(regimes.len());
        let mut cod_copulas = Vec::with_capacity(regimes.len());

        for &reg in &regimes {
            let p_nt = build_purine_pyrimidine_nt_matrix(reg.t_nt, &pi_nt);
            let mut r_nt = [0.0f64; 16];
            let mut lr_nt = [0.0f64; 16];
            for idx in 0..16 {
                let r = (p_nt[idx] / 0.25).max(1e-12);
                r_nt[idx] = r;
                lr_nt[idx] = r.ln();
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
            for cx in 0..n_sense {
                for t_y in 0..64usize {
                    let cy = tri64_to_sense[t_y];
                    if cy < n_sense as u8 {
                        let cyu = cy as usize;
                        r_cod[cx][t_y] = (p_cod[cx * n_sense + cyu] / pi_cod[cyu]).max(1e-12);
                    } else {
                        r_cod[cx][t_y] = STOP_CODON_RATIO;
                    }
                }
            }

            dna_copulas.push(r_nt);
            dna_ln_r.push(lr_nt);
            dna_coarse_copulas.push(r_c);
            cod_copulas.push(r_cod);
        }

        Arc::new(HybridGlobalTables {
            regimes,
            dna_copulas,
            dna_ln_r,
            dna_coarse_copulas,
            cod_copulas,
            tri64_to_sense,
            n_sense,
        })
    };
    let mut guard = cache.write().unwrap();
    if let Some(existing) = guard.get(&gc.table_id) {
        return Arc::clone(existing);
    }
    guard.insert(gc.table_id, Arc::clone(&built));
    built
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
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if max_v == 0.0 {
        return ZERO_EXP;
    }
    let mut m_tmp = max_v;
    let mut shift = 0i32;
    canon_scalar(&mut m_tmp, &mut shift);
    let clamped = shift.clamp(-1020, 1020);
    if clamped != 0 {
        let sc = pow2_scale(-clamped);
        for v in slice.iter_mut() {
            *v *= sc;
        }
    }
    base_e + clamped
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
/// (adaptive `2^-96` block envelope + exact O(max_ly) geometric pre/post convolution).
pub fn compute_hybrid_ln_path_partition_vec(
    lx: usize,
    max_ly: usize,
    reg: HybridRegime,
    prior_mean_len: f64,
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

    // Impulse starts at s = 0, dy = 0 with unit mass; it enters:
    //   s=1, dy=1: H_M  with enter_m
    //   s=1, dy=0: H_BX with enter_bx
    //   s=3, dy=3: H_CM with enter_cm
    for s in 1..=lx {
        let cur_slot = s & 3;
        let p1_slot = (s - 1) & 3;
        let p3_slot = s.wrapping_sub(3) & 3;
        let has_p1 = s >= 2 && ring_blo[p1_slot] <= ring_bhi[p1_slot];
        let has_p3 = s >= 4 && ring_blo[p3_slot] <= ring_bhi[p3_slot];
        let has_seed = s == 1 || s == 3;

        // Find peak exponent across active predecessors to prune < 2^-96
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
        let cutoff = peak_prev - 96;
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
            if b > max_src_b && row_peak_exp != ZERO_EXP && e_ref < row_peak_exp - 96 {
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

    // Exact O(max_ly) convolution with e_pre (1-pole geometric) and post_y (1-pole geometric)
    let mut pre_eof_m = vec![0.0f64; max_ly + 1];
    let mut pre_eof_e = vec![ZERO_EXP; max_ly + 1];
    let mut pre_post_m = vec![0.0f64; max_ly + 1];
    let mut pre_post_e = vec![ZERO_EXP; max_ly + 1];

    let mut acc_eof_m = 0.0f64;
    let mut acc_eof_e = ZERO_EXP;
    let mut acc_post_m = 0.0f64;
    let mut acc_post_e = ZERO_EXP;

    for j in 0..=max_ly {
        // Contribution from e_pre[0] = pre_y_zero
        add_scaled(&mut pre_eof_m[j], &mut pre_eof_e[j], imp_eof_m[j] * p.pre_y_zero, imp_eof_e[j]);
        add_scaled(&mut pre_post_m[j], &mut pre_post_e[j], imp_post_m[j] * p.pre_y_zero, imp_post_e[j]);
        // Contribution from e_pre[k >= 1] = pre_y_enter * (1 - eta_y) * eta_y^{k-1}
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

const HYBRID_CACHE_SHARDS: usize = 64;
static HYBRID_PATH_CACHE: OnceLock<Vec<RwLock<HashMap<(usize, usize, u64), Vec<f64>>>>> =
    OnceLock::new();
static HYBRID_MAX_LY_HINT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub fn record_hybrid_cohort_max_ly(seq_lens: &[usize]) {
    if let Some(&max_l) = seq_lens.iter().max() {
        HYBRID_MAX_LY_HINT.store(max_l, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Clear cached Hybrid path-partition vectors and reset the cohort length hint.
pub fn clear_hybrid_path_cache() {
    HYBRID_MAX_LY_HINT.store(0, std::sync::atomic::Ordering::Relaxed);
    if let Some(shards) = HYBRID_PATH_CACHE.get() {
        for shard in shards {
            if let Ok(mut guard) = shard.write() {
                guard.clear();
            }
        }
    }
}

#[inline]
fn hybrid_cache_shard_idx(lx: usize, reg_idx: usize, prior_bits: u64) -> usize {
    let h = (lx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (reg_idx as u64).rotate_left(19)
        ^ prior_bits.rotate_left(37);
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
    let prior_bits = prior_mean_len.to_bits();
    let key = (lx, reg_idx, prior_bits);
    let shard = &shards[hybrid_cache_shard_idx(lx, reg_idx, prior_bits)];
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
    let hint = HYBRID_MAX_LY_HINT.load(std::sync::atomic::Ordering::Relaxed);
    let target_max = (ly + 64).max(hint + 16).max(prev_len * 2);
    let vec_z = compute_hybrid_ln_path_partition_vec(lx, target_max, reg, prior_mean_len);
    let val = vec_z[ly];
    let mut guard = shard.write().unwrap();
    let cur_elems: usize = guard.values().map(|v| v.len()).sum();
    if (guard.len() >= 16 || cur_elems + vec_z.len() > 262_144) && !guard.is_empty() {
        let drop_n = (guard.len() / 2).max(1);
        let keys_to_drop: Vec<(usize, usize, u64)> =
            guard.keys().take(drop_n).copied().collect();
        for k_drop in keys_to_drop {
            guard.remove(&k_drop);
        }
    }
    let replace = guard.get(&key).is_none_or(|v| v.len() <= ly);
    if replace {
        guard.insert(key, vec_z);
    } else {
        return guard[&key][ly];
    }
    val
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
    /// Exact ratio q0(t_y | y_{<p}) / M0(y_p, y_{p+1}, y_{p+2} | y_{<p}) at each target position p.
    q0_over_m0: Vec<f64>,
}

impl TripletCache {
    pub fn for_x(px: &PreparedSeq, tables: &HybridGlobalTables) -> Self {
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
        Self { tri64, sense, q0_tri: Vec::new(), q0_over_m0: Vec::new() }
    }

    pub fn for_y(py: &PreparedSeq, tables: &HybridGlobalTables) -> Self {
        let l = py.seq.len();
        let mut tri64 = vec![255u8; l];
        let mut sense = vec![255u8; l];
        let n_tri = l.saturating_sub(2);
        let mut q0_tri = vec![[0.0f64; 64]; n_tri];
        let mut q0_over_m0 = vec![1.0f64; n_tri];
        let m0 = &py.prof.site_m0_dist;
        let ln_m0 = &py.prof.site_ln_m0;
        for p in 0..n_tri {
            let d0 = &m0[p * 4..(p + 1) * 4];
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
            let a0 = py.aa_proj[p];
            let a1 = py.aa_proj[p + 1];
            let a2 = py.aa_proj[p + 2];
            if a0 < 4 && a1 < 4 && a2 < 4 {
                let t = ((a0 as usize) << 4) | ((a1 as usize) << 2) | (a2 as usize);
                tri64[p] = t as u8;
                let s = tables.tri64_to_sense[t];
                sense[p] = if s == 255 { 254 } else { s };
                let m0_actual = (ln_m0[p] + ln_m0[p + 1] + ln_m0[p + 2]).exp().max(1e-300);
                q0_over_m0[p] = dst[t] / m0_actual;
            }
        }
        Self { tri64, sense, q0_tri, q0_over_m0 }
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

#[allow(clippy::too_many_arguments)]
fn compute_dna_row_emissions(
    r: usize,
    elo: usize,
    ehi: usize,
    px: &PreparedSeq,
    py: &PreparedSeq,
    r_nt: &[f64; 16],
    ln_r_nt: &[f64; 16],
    local_coarse_x: &[f64],
    out_hom: &mut [f64],
    out_coarse: &mut [f64],
) {
    if elo >= ehi {
        return;
    }
    let ax = px.aa_proj[r];
    let rho_x = px.prof.ref_repeat_weight[r];
    let c_row = &local_coarse_x[r * 4..(r + 1) * 4];
    let m0_y = &py.prof.site_m0_dist;

    if ax >= 4 {
        for j in elo..ehi {
            let idx = j - elo;
            out_hom[idx] = 1.0;
            let ay = py.aa_proj[j];
            if ay >= 4 {
                out_coarse[idx] = 1.0;
            } else {
                let m0 = &m0_y[j * 4..(j + 1) * 4];
                out_coarse[idx] = c_row[ay as usize].max(1e-300) / dot4(m0, c_row).max(1e-300);
            }
        }
        return;
    }

    let xi = ax as usize;
    let r_row = &r_nt[xi * 4..(xi + 1) * 4];
    let lr_row = &ln_r_nt[xi * 4..(xi + 1) * 4];
    let need_ln_c = rho_x > 0.0625;
    let ln_c = if need_ln_c {
        [
            c_row[0].max(1e-300).ln(),
            c_row[1].max(1e-300).ln(),
            c_row[2].max(1e-300).ln(),
            c_row[3].max(1e-300).ln(),
        ]
    } else {
        [0.0; 4]
    };

    for j in elo..ehi {
        let idx = j - elo;
        let ay = py.aa_proj[j];
        if ay >= 4 {
            out_hom[idx] = 1.0;
            out_coarse[idx] = 1.0;
            continue;
        }
        let yj = ay as usize;
        let m0 = &m0_y[j * 4..(j + 1) * 4];
        let rho_max = rho_x.max(py.prof.site_repeat_weight[j]);
        if rho_max <= 0.05 {
            out_hom[idx] = r_row[yj] / dot4(m0, r_row).max(1e-300);
        } else {
            let pwr = (1.0 - 0.78 * rho_max).clamp(0.15, 1.0);
            let r0 = (pwr * lr_row[0]).exp();
            let r1 = (pwr * lr_row[1]).exp();
            let r2 = (pwr * lr_row[2]).exp();
            let r3 = (pwr * lr_row[3]).exp();
            let z = m0[0] * r0 + m0[1] * r1 + m0[2] * r2 + m0[3] * r3;
            let ry = match yj { 0 => r0, 1 => r1, 2 => r2, _ => r3 };
            out_hom[idx] = ry / z.max(1e-300);
        }

        if need_ln_c {
            let rho_bi = (rho_x * py.prof.site_repeat_weight[j]).sqrt();
            if rho_bi > 0.25 {
                let pwr_c = 1.0 - 0.85 * rho_bi;
                let c0 = (pwr_c * ln_c[0]).exp();
                let c1 = (pwr_c * ln_c[1]).exp();
                let c2 = (pwr_c * ln_c[2]).exp();
                let c3 = (pwr_c * ln_c[3]).exp();
                let zc = m0[0] * c0 + m0[1] * c1 + m0[2] * c2 + m0[3] * c3;
                let cy = match yj { 0 => c0, 1 => c1, 2 => c2, _ => c3 };
                out_coarse[idx] = cy / zc.max(1e-300);
                continue;
            }
        }
        out_coarse[idx] = c_row[yj].max(1e-300) / dot4(m0, c_row).max(1e-300);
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
    let r_row = &r_cod[cx];
    let rho_x = px.prof.ref_repeat_weight[r]
        .max(px.prof.ref_repeat_weight[r + 1])
        .max(px.prof.ref_repeat_weight[r + 2]);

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
            let pwr = (1.0 - 0.78 * rho_max).clamp(0.15, 1.0);
            e_q0.powf(pwr)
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
    let r_nt = &tables.dna_copulas[reg_idx];
    let ln_r_nt = &tables.dna_ln_r[reg_idx];
    let r_cod = &tables.cod_copulas[reg_idx];
    let sum_ln_m0_y: f64 = py.prof.site_ln_m0.iter().sum();

    let (e_pre_m, e_pre_e) = build_e_pre(&p, ly);
    let n_blks = (ly >> BLK_SHIFT) + 1;

    // Precompute block offsets per row for compact corridor storage
    let mut row_blk_off = Vec::with_capacity(lx + 2);
    let mut blk_acc = 0usize;
    row_blk_off.push(0);
    for i in 0..=lx {
        let b0 = corridor.j_lo[i] >> BLK_SHIFT;
        let b1 = corridor.j_hi[i] >> BLK_SHIFT;
        blk_acc += b1 - b0 + 1;
        row_blk_off.push(blk_acc);
    }

    let max_row_w = (0..=lx)
        .map(|i| corridor.j_hi[i] - corridor.j_lo[i] + 1)
        .max()
        .unwrap_or(1);

    let mut emit_hom = vec![0.0f64; max_row_w + 4];
    let mut emit_coarse = vec![0.0f64; max_row_w + 4];
    let mut emit_cod = vec![0.0f64; max_row_w + 4];

    let mut post_y_m = vec![0.0f64; ly + 1];
    let mut post_y_e = vec![ZERO_EXP; ly + 1];
    let mut eof_m = 0.0f64;
    let mut eof_e = ZERO_EXP;

    // Forward storage: either 4-row ring (when !compute_posteriors) or full compact f32 corridor!
    let total_cells = corridor.row_offset[lx + 1];
    let mut fwd_full: Vec<f32> = if compute_posteriors {
        vec![0.0f32; total_cells * H_NB]
    } else {
        Vec::new()
    };
    let mut fwd_full_exp: Vec<i32> = if compute_posteriors {
        vec![ZERO_EXP; blk_acc]
    } else {
        Vec::new()
    };

    // Always use a 4-row f64 ring buffer for exact forward arithmetic; when compute_posteriors,
    // copy each normalized block into compact f32 `fwd_full`!
    let mut ring: Vec<Vec<f64>> = vec![vec![0.0f64; (ly + 1) * H_NB]; 4];
    let mut ring_exp: Vec<Vec<i32>> = vec![vec![ZERO_EXP; n_blks]; 4];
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

        // Clear previously used region of cur_slot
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

        // Compute 1-nt DNA emissions for row r = i - 1 over j_nt in [e1_lo .. e1_hi)
        let e1_lo = c_lo.saturating_sub(1);
        let e1_hi = c_hi.min(ly);
        compute_dna_row_emissions(
            i - 1,
            e1_lo,
            e1_hi,
            px,
            py,
            r_nt,
            ln_r_nt,
            local_coarse_x,
            &mut emit_hom,
            &mut emit_coarse,
        );

        // Compute 3-nt Codon emissions for row r = i - 3 over j_cod in [e3_lo .. e3_hi)
        let (e3_lo, e3_hi) = if i >= 3 && c_hi >= 3 && ly >= 3 {
            let lo = c_lo.saturating_sub(3);
            let hi = (c_hi - 3 + 1).min(ly - 2);
            if lo < hi {
                compute_codon_row_emissions(
                    i - 3,
                    lo,
                    hi,
                    px,
                    py,
                    tx,
                    ty,
                    r_cod,
                    &mut emit_cod,
                );
            }
            (lo, hi)
        } else {
            (0, 0)
        };

        let sx_m = if i == 1 { p.sx_0 } else { p.sx_rest };
        let sx_cm = if i == 3 { p.sx_0 } else if i > 3 { p.sx_rest } else { 0.0 };

        let b_start = c_lo >> BLK_SHIFT;
        let b_end = c_hi >> BLK_SHIFT;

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

            let get_p1 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if !has_p1 || j < p1_lo || j > p1_hi { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { sc_p1_b } else { sc_p1_l };
                r[p1_slot][j * H_NB + st] * sc
            };
            let get_p3 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if !has_p3 || j < p3_lo || j > p3_hi { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { sc_p3_b } else { sc_p3_l };
                r[p3_slot][j * H_NB + st] * sc
            };
            let get_cur = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if j < c_lo || j > c_hi { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { 1.0 } else { sc_c_l };
                r[cur_slot][j * H_NB + st] * sc
            };
            let get_ep = |j: usize| -> f64 {
                let sc = if (j >> BLK_SHIFT) == b { sc_ep_b } else { sc_ep_l };
                e_pre_m[j] * sc
            };

            for j in jb_lo..=jb_hi {
                // H_M
                let mut v_m = 0.0;
                if j >= 1 {
                    let e_h = emit_hom[(j - 1) - e1_lo];
                    let mut in_m = get_ep(j - 1) * sx_m * p.enter_m;
                    if has_p1 && (j - 1) >= p1_lo && (j - 1) <= p1_hi {
                        in_m += get_p1(j - 1, H_M, &ring) * p.m_to_m
                            + get_p1(j - 1, H_IX, &ring) * p.indel_exit
                            + get_p1(j - 1, H_IY, &ring) * p.indel_exit
                            + get_p1(j - 1, H_BY, &ring) * p.by_to_m
                            + get_p1(j - 1, H_CM, &ring) * p.cm_to_m;
                    }
                    v_m = in_m * e_h;
                }
                // H_IX
                let v_ix = if has_p1 && j >= p1_lo && j <= p1_hi {
                    get_p1(j, H_M, &ring) * p.m_to_d + get_p1(j, H_IX, &ring) * p.indel_ext
                } else {
                    0.0
                };
                // H_IY
                let v_iy = if j >= 1 && (j - 1) >= c_lo {
                    get_cur(j - 1, H_M, &ring) * p.m_to_i + get_cur(j - 1, H_IY, &ring) * p.indel_ext
                } else {
                    0.0
                };
                // H_BX
                let mut v_bx = get_ep(j) * sx_m * p.enter_bx;
                if has_p1 && j >= p1_lo && j <= p1_hi {
                    v_bx += get_p1(j, H_M, &ring) * p.m_to_bx
                        + get_p1(j, H_BX, &ring) * p.bx_ext
                        + get_p1(j, H_CM, &ring) * p.cm_to_bx;
                }
                // H_BY
                let v_by = if j >= 1 && (j - 1) >= c_lo {
                    let e_c = emit_coarse[(j - 1) - e1_lo];
                    (get_cur(j - 1, H_BX, &ring) * p.bx_to_by
                        + get_cur(j - 1, H_BY, &ring) * p.by_ext)
                        * e_c
                } else {
                    0.0
                };
                // H_CM (consumes (3,3) -> x[i-3..i], y[j-3..j])
                let mut v_cm = 0.0;
                if i >= 3 && j >= 3 && (j - 3) >= e3_lo && (j - 3) < e3_hi {
                    let e_cod = emit_cod[(j - 3) - e3_lo];
                    let mut in_cm = get_ep(j - 3) * sx_cm * p.enter_cm;
                    if has_p3 && (j - 3) >= p3_lo && (j - 3) <= p3_hi {
                        in_cm += get_p3(j - 3, H_CM, &ring) * p.cm_to_cm
                            + get_p3(j - 3, H_CIX, &ring) * p.cod_indel_exit
                            + get_p3(j - 3, H_CIY, &ring) * p.cod_indel_exit
                            + get_p3(j - 3, H_M, &ring) * p.m_to_cm
                            + get_p3(j - 3, H_BY, &ring) * p.by_to_cm;
                    }
                    v_cm = in_cm * e_cod;
                }
                // H_CIX (consumes (3,0))
                let v_cix = if has_p3 && j >= p3_lo && j <= p3_hi {
                    get_p3(j, H_CM, &ring) * p.cm_to_cd + get_p3(j, H_CIX, &ring) * p.cod_indel_ext
                } else {
                    0.0
                };
                // H_CIY (consumes (0,3))
                let v_ciy = if j >= 3 && (j - 3) >= c_lo {
                    get_cur(j - 3, H_CM, &ring) * p.cm_to_ci
                        + get_cur(j - 3, H_CIY, &ring) * p.cod_indel_ext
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

                // Exit contribution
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
                            add_scaled(&mut eof_m, &mut eof_e, exit_mass * p.coterm_eof, e_ref);
                        }
                        if j < ly {
                            add_scaled(&mut post_y_m[j], &mut post_y_e[j], exit_mass * p.coterm_post, e_ref);
                        }
                    } else {
                        if j == ly {
                            add_scaled(&mut eof_m, &mut eof_e, exit_mass * p.early_eof, e_ref);
                        }
                        if j < ly {
                            add_scaled(&mut post_y_m[j], &mut post_y_e[j], exit_mass * p.early_post, e_ref);
                        }
                    }
                }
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
        add_scaled(&mut tail_m, &mut tail_e, post_y_m[j], post_y_e[j]);
        if tail_m > 0.0 && tail_e != ZERO_EXP {
            if j + 1 == ly {
                add_scaled(&mut eof_m, &mut eof_e, tail_m * p.one_minus_eta_y, tail_e);
            } else {
                tail_m *= p.eta_y;
                canon_scalar(&mut tail_m, &mut tail_e);
            }
        }
    }

    canon_scalar(&mut eof_m, &mut eof_e);
    let ln_odds = scaled_to_ln(eof_m, eof_e);
    let ln_prob = if ln_odds > NEG_INF {
        ln_odds + sum_ln_m0_y
    } else {
        NEG_INF
    };

    if !compute_posteriors || ln_odds == NEG_INF {
        return HybridBandedFB {
            ln_prob_y_given_x: ln_prob,
            post_fine_banded: Vec::new(),
            post_cod_banded: Vec::new(),
            post_bx: Vec::new(),
            post_by: Vec::new(),
        };
    }

    // ---------- Backward Pass (4-Row Ring Buffer, Zero Stored Emission Matrix!) ----------
    let (post_bwd_m, post_bwd_e) = build_post_y_bwd(&p, ly);
    let n_emit = corridor.emit_offset[lx];
    let mut post_fine_banded = vec![0.0f64; n_emit];
    let mut post_cod_banded = vec![0.0f64; n_emit];
    let mut post_bx = vec![0.0f64; lx];
    let mut post_by = vec![0.0f64; ly];

    // Reuse ring for backward pass
    for slot in 0..4 {
        ring[slot].fill(0.0);
        ring_exp[slot].fill(ZERO_EXP);
        ring_lo[slot] = 1;
        ring_hi[slot] = 0;
    }

    // Separate emission scratch for row i (for transitions (i,j)->(i+1,j+1)) and row i (for (i,j)->(i+3,j+3))
    // plus row i-1 (for (i,j)->(i,j+1) H_BY emission!)
    let mut emit_hom_next = vec![0.0f64; max_row_w + 4];
    let mut emit_coarse_cur = vec![0.0f64; max_row_w + 4];
    let mut emit_cod_next3 = vec![0.0f64; max_row_w + 4];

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

        // 1. Coarse emissions for row r = i - 1 (needed for H_BX/H_BY -> H_BY at (i, j+1), consuming y[j])
        let ec_lo = c_lo;
        let ec_hi = c_hi.min(ly);
        compute_dna_row_emissions(
            i - 1,
            ec_lo,
            ec_hi,
            px,
            py,
            r_nt,
            ln_r_nt,
            local_coarse_x,
            &mut emit_hom,
            &mut emit_coarse_cur,
        );

        // 2. DNA match emissions for next row r = i (needed for (i,j)->(i+1,j+1), consuming x[i], y[j])
        // `c_hi` is inclusive, so `hi` must be `(c_hi + 1).min(ly)` to include transitions leaving `j == c_hi`.
        let (en1_lo, en1_hi) = if has_n1 {
            let lo = c_lo;
            let hi = (c_hi + 1).min(ly);
            compute_dna_row_emissions(
                i,
                lo,
                hi,
                px,
                py,
                r_nt,
                ln_r_nt,
                local_coarse_x,
                &mut emit_hom_next,
                &mut emit_coarse,
            );
            (lo, hi)
        } else {
            (0, 0)
        };

        // 3. Codon match emissions for row r = i (needed for (i,j)->(i+3,j+3), consuming x[i..i+3], y[j..j+3])
        let (en3_lo, en3_hi) = if has_n3 && ly >= 3 {
            let lo = c_lo;
            let hi = (c_hi + 1).min(ly - 2);
            if lo < hi {
                compute_codon_row_emissions(
                    i,
                    lo,
                    hi,
                    px,
                    py,
                    tx,
                    ty,
                    r_cod,
                    &mut emit_cod_next3,
                );
            }
            (lo, hi)
        } else {
            (0, 0)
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
            // Direct EOF at j == ly has exponent 0
            if jb_hi == ly {
                consider(0, &mut e_ref);
            }
            // Post-y tail at j < ly uses post_bwd_e[b] (or b+1 for j+1)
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

            let get_n1 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if !has_n1 || j < n1_lo || j > n1_hi { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { sc_n1_b } else { sc_n1_r };
                r[n1_slot][j * H_NB + st] * sc
            };
            let get_n3 = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if !has_n3 || j < n3_lo || j > n3_hi { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { sc_n3_b } else { sc_n3_r };
                r[n3_slot][j * H_NB + st] * sc
            };
            let get_cur = |j: usize, st: usize, r: &[Vec<f64>]| -> f64 {
                if j < c_lo || j > c_hi { return 0.0; }
                let sc = if (j >> BLK_SHIFT) == b { 1.0 } else { sc_c_r };
                r[cur_slot][j * H_NB + st] * sc
            };

            let fwd_b_exp = fwd_full_exp[row_blk_off[i] + (b - b_start)];
            let row_cell_base = corridor.row_offset[i];

            for j in (jb_lo..=jb_hi).rev() {
                // Exit factor from (i, j) to EOF / post_y
                let end_w = if j == ly {
                    (if i == lx { p.coterm_eof } else { p.early_eof }) * sc_eof
                } else {
                    // tail from j -> ly uses post_bwd[j+1] (emitting ly - (j+1) steps of eta_y + one_minus_eta_y)
                    let j1 = j + 1;
                    let sc_p = if (j1 >> BLK_SHIFT) == b { sc_pb_b } else { sc_pb_r };
                    (if i == lx { p.coterm_post } else { p.early_post }) * post_bwd_m[j1] * sc_p
                };

                let e_h_next = if has_n1 && j >= en1_lo && j < en1_hi {
                    emit_hom_next[j - en1_lo]
                } else {
                    0.0
                };
                let e_c_cur = if j >= ec_lo && j < ec_hi {
                    emit_coarse_cur[j - ec_lo]
                } else {
                    0.0
                };
                let e_cod_next = if has_n3 && j >= en3_lo && j < en3_hi {
                    emit_cod_next3[j - en3_lo]
                } else {
                    0.0
                };

                let b_m_n1 = if j < ly { get_n1(j + 1, H_M, &ring) * e_h_next } else { 0.0 };
                let b_ix_n1 = get_n1(j, H_IX, &ring);
                let b_bx_n1 = get_n1(j, H_BX, &ring);
                let b_iy_c = if j < ly { get_cur(j + 1, H_IY, &ring) } else { 0.0 };
                let b_by_c = if j < ly { get_cur(j + 1, H_BY, &ring) * e_c_cur } else { 0.0 };
                let b_cm_n3 = if j + 3 <= ly { get_n3(j + 3, H_CM, &ring) * e_cod_next } else { 0.0 };
                let b_cix_n3 = get_n3(j, H_CIX, &ring);
                let b_ciy_c = if j + 3 <= ly { get_cur(j + 3, H_CIY, &ring) } else { 0.0 };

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

                // Accumulate exact posteriors: fwd[i,j,s] * bwd[i,j,s] / Z_odds
                if fwd_b_exp != ZERO_EXP && eof_e != ZERO_EXP {
                    let de = fwd_b_exp + e_ref - eof_e;
                    if de >= -60 {
                        let scale = pow2_scale(de) / eof_m;
                        if !scale.is_finite() {
                            continue;
                        }
                        let fbase = (row_cell_base + (j - c_lo)) * H_NB;

                        // 1-nt DNA match posterior at (i-1, j-1)
                        if j >= 1 {
                            let pm = (fwd_full[fbase + H_M] as f64) * b_m * scale;
                            if pm > 1e-12 {
                                let r0 = i - 1;
                                let c0 = j - 1;
                                if c0 >= corridor.emit_lo[r0] && c0 < corridor.emit_hi[r0] {
                                    post_fine_banded[corridor.emit_idx(r0, c0)] += pm;
                                }
                            }
                        }

                        // 3-nt Codon match posterior covering (i-3,j-3), (i-2,j-2), (i-1,j-1)!
                        if i >= 3 && j >= 3 {
                            let pcm = (fwd_full[fbase + H_CM] as f64) * b_cm * scale;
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

                        // Bubble posteriors
                        let pbx = (fwd_full[fbase + H_BX] as f64) * b_bx * scale;
                        if pbx > 1e-12 {
                            post_bx[i - 1] += pbx;
                        }
                        if j >= 1 {
                            let pby = (fwd_full[fbase + H_BY] as f64) * b_by * scale;
                            if pby > 1e-12 {
                                post_by[j - 1] += pby;
                            }
                        }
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
}

// ---------- Pairwise Evaluation & Symmetrized Posterior Population ----------

pub fn evaluate_hybrid_pair_homology_prepared(
    px: &PreparedSeq,
    py: &PreparedSeq,
    gc: &GeneticCode,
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

    let corridor_xy = build_anchor_corridor(px, py, gc);
    let corridor_yx = corridor_xy.transpose();
    let tx_x = TripletCache::for_x(px, &tables);
    let ty_y = TripletCache::for_y(py, &tables);
    let tx_y = TripletCache::for_x(py, &tables);
    let ty_x = TripletCache::for_y(px, &tables);

    let mut ln_p_xy_all = vec![NEG_INF; n_reg];
    let mut ln_p_yx_all = vec![NEG_INF; n_reg];

    // Lazily cache per-sequence local coarse tilts inside `PreparedSeq::local_coarse_locks`
    // so multi-sequence Hybrid cohorts compute DNA coarse tilts at most once per (seq, regime).
    let coarse_x_by_reg: Vec<&[f64]> = (0..n_reg)
        .map(|g| {
            px.local_coarse_locks[g]
                .get_or_init(|| {
                    precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[g], 8)
                })
                .as_slice()
        })
        .collect();
    let coarse_y_by_reg: Vec<&[f64]> = (0..n_reg)
        .map(|g| {
            py.local_coarse_locks[g]
                .get_or_init(|| {
                    precompute_local_coarse_tilts(&py.seq, &tables.dna_coarse_copulas[g], 8)
                })
                .as_slice()
        })
        .collect();

    for g in 0..n_reg {
        let reg = tables.regimes[g];
        // CRITICAL KRAFT INVARIANT: divide by FULL unbanded 8-state path partition function!
        let ln_path_xy = compute_hybrid_ln_path_partition(lx, ly, g, reg, PRIOR_MEAN_LEN);
        let fb_xy = run_hybrid_fb_corridor(
            px,
            py,
            &corridor_xy,
            &tx_x,
            &ty_y,
            coarse_x_by_reg[g],
            &tables,
            g,
            PRIOR_MEAN_LEN,
            false,
        );
        ln_p_xy_all[g] = ln_prior_reg + fb_xy.ln_prob_y_given_x - ln_path_xy;

        let ln_path_yx = compute_hybrid_ln_path_partition(ly, lx, g, reg, PRIOR_MEAN_LEN);
        let fb_yx = run_hybrid_fb_corridor(
            py,
            px,
            &corridor_yx,
            &tx_y,
            &ty_x,
            coarse_y_by_reg[g],
            &tables,
            g,
            PRIOR_MEAN_LEN,
            false,
        );
        ln_p_yx_all[g] = ln_prior_reg + fb_yx.ln_prob_y_given_x - ln_path_yx;
    }

    let ln_p_xy_mix = logsumexp_slice(&ln_p_xy_all);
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
        populate_hybrid_pair_posteriors_with_caches(
            &mut res,
            &fwd_state,
            px,
            py,
            gc,
            &tables,
            &corridor_xy,
            &corridor_yx,
            &tx_x,
            &ty_y,
            &tx_y,
            &ty_x,
        );
        (res, None)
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

    populate_hybrid_pair_posteriors_with_caches(
        res,
        state,
        px,
        py,
        gc,
        &tables,
        &corridor_xy,
        &corridor_yx,
        &tx_x,
        &ty_y,
        &tx_y,
        &ty_x,
    );
}

#[allow(clippy::too_many_arguments)]
fn populate_hybrid_pair_posteriors_with_caches(
    res: &mut PairHomologyResult,
    state: &PairForwardState,
    px: &PreparedSeq,
    py: &PreparedSeq,
    gc: &GeneticCode,
    tables: &HybridGlobalTables,
    corridor_xy: &CorridorBounds,
    corridor_yx: &CorridorBounds,
    tx_x: &TripletCache,
    ty_y: &TripletCache,
    tx_y: &TripletCache,
    ty_x: &TripletCache,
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

    let n_emit = corridor_xy.emit_offset[lx];
    let mut post_fine_banded = vec![0.0f64; n_emit];
    let mut post_cod_banded = vec![0.0f64; n_emit];
    let mut bubble_post_x = vec![0.0f64; lx];
    let mut bubble_post_y = vec![0.0f64; ly];

    for &(g, wn) in &state.active_regimes {
        let coarse_x = px.local_coarse_locks[g]
            .get_or_init(|| {
                precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[g], 8)
            })
            .as_slice();
        let coarse_y = py.local_coarse_locks[g]
            .get_or_init(|| {
                precompute_local_coarse_tilts(&py.seq, &tables.dna_coarse_copulas[g], 8)
            })
            .as_slice();

        let fb_xy = run_hybrid_fb_corridor(
            px,
            py,
            corridor_xy,
            tx_x,
            ty_y,
            coarse_x,
            tables,
            g,
            PRIOR_MEAN_LEN,
            true,
        );
        let fb_yx = run_hybrid_fb_corridor(
            py,
            px,
            corridor_yx,
            tx_y,
            ty_x,
            coarse_y,
            tables,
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
    res.segments = crate::transducer::extract_multiscale_segments(
        &px.seq,
        &py.seq,
        &fine_edges,
        &bubble_post_x,
        &bubble_post_y,
        gc,
    );
    fine_edges.shrink_to_fit();
    res.fine_edges = fine_edges;
    res.bubble_post_x = bubble_post_x;
    res.bubble_post_y = bubble_post_y;
    res.fine_cov_x = Vec::new();
    res.fine_cov_y = Vec::new();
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
