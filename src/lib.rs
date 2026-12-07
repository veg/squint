#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub mod alphabet;
pub mod ancestors;
pub mod hybrid;
pub mod mdl;
pub mod models;
pub mod multiseq;
pub mod storage;
pub mod transducer;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm_rayon_shim {
    pub trait ParSliceExt<T> {
        fn par_iter(&self) -> std::slice::Iter<'_, T>;
    }
    impl<T> ParSliceExt<T> for [T] {
        #[inline]
        fn par_iter(&self) -> std::slice::Iter<'_, T> {
            self.iter()
        }
    }

    pub trait ParSliceMutExt<T> {
        fn par_iter_mut(&mut self) -> std::slice::IterMut<'_, T>;
        fn par_chunks_mut(&mut self, chunk_size: usize) -> std::slice::ChunksMut<'_, T>;
    }
    impl<T> ParSliceMutExt<T> for [T] {
        #[inline]
        fn par_iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
            self.iter_mut()
        }
        #[inline]
        fn par_chunks_mut(&mut self, chunk_size: usize) -> std::slice::ChunksMut<'_, T> {
            self.chunks_mut(chunk_size)
        }
    }

    pub trait IntoParIterExt: IntoIterator + Sized {
        #[inline]
        fn into_par_iter(self) -> Self::IntoIter {
            self.into_iter()
        }
    }
    impl<T> IntoParIterExt for Vec<T> {}
    impl IntoParIterExt for std::ops::Range<usize> {}

    #[inline]
    pub fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA,
        B: FnOnce() -> RB,
    {
        (a(), b())
    }
}

pub fn evaluate_against_reference_msa(
    ref_aligned: &[(String, Vec<u8>)],
    inferred_fasta: &[(String, String)],
    mode: alphabet::SeqMode,
    frameshifts: &[transducer::FrameshiftEvent],
) -> Option<(f64, f64, f64, f64)> {
    let step = if mode == alphabet::SeqMode::Codon { 3 } else { 1 };
    if ref_aligned.len() < 2 || ref_aligned.len() != inferred_fasta.len() {
        return None;
    }
    let ref_len = ref_aligned[0].1.len();
    if ref_len == 0 || !ref_len.is_multiple_of(step) || !ref_aligned.iter().all(|x| x.1.len() == ref_len) {
        return None;
    }

    let inf_map: std::collections::HashMap<&str, &[u8]> = inferred_fasta
        .iter()
        .map(|(id, s)| (id.as_str(), s.as_bytes()))
        .collect();
    // Reject duplicate sequence names which would silently corrupt reference-to-inferred lookup
    if inf_map.len() != ref_aligned.len() {
        return None;
    }
    let mut ref_names: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(ref_aligned.len());
    for (id, _) in ref_aligned {
        if !ref_names.insert(id.as_str()) {
            return None;
        }
    }

    let n = ref_aligned.len();
    let mut unit_maps: Vec<Vec<usize>> = Vec::with_capacity(n);
    for s in 0..n {
        let (id_s, aln_s) = &ref_aligned[s];
        let inf_s = *inf_map.get(id_s.as_str())?;
        if inf_s.len() % step != 0 {
            return None;
        }
        let norm_nt = |b: u8| -> u8 {
            let u = b.to_ascii_uppercase();
            if u == b'U' {
                b'T'
            } else {
                u
            }
        };
        let orig_ug_bytes: Vec<u8> = aln_s
            .iter()
            .copied()
            .filter(|&b| b != b'-' && b != b'.' && b != b'?' && b != b'*')
            .map(norm_nt)
            .collect();
        let inf_ug_bytes: Vec<u8> = inf_s
            .chunks_exact(step)
            .filter(|sl| sl.iter().all(|&b| b != b'-' && b != b'.' && b != b'?' && b != b'*'))
            .flat_map(|sl| sl.iter().copied().map(norm_nt))
            .collect();
        let orig_ug_nt = orig_ug_bytes.len();
        let inf_ug_units = inf_ug_bytes.len() / step;
        let seq_fs: Vec<&transducer::FrameshiftEvent> = frameshifts
            .iter()
            .filter(|ev| ev.seq_id == *id_s)
            .collect();
        if mode == alphabet::SeqMode::Codon && (!seq_fs.is_empty() || orig_ug_nt != inf_ug_bytes.len()) {
            let mut keep = vec![true; orig_ug_nt];
            let mut ins_at: Vec<usize> = Vec::new();
            for ev in &seq_fs {
                if ev.edit_kind == "del_cod2" {
                    ins_at.push(ev.nt_pos.min(orig_ug_nt));
                } else {
                    let end = (ev.nt_pos + ev.phase_shift as usize).min(orig_ug_nt);
                    for k in ev.nt_pos.min(orig_ug_nt)..end {
                        keep[k] = false;
                    }
                }
            }
            ins_at.sort_unstable();
            // Build `(orig_nt_idx, expected_byte)` stream after applying both excisions and del_cod2 'N' insertions
            let mut rem: Vec<(usize, u8)> = Vec::with_capacity(orig_ug_nt + ins_at.len());
            let mut ins_i = 0usize;
            for idx in 0..orig_ug_nt {
                while ins_i < ins_at.len() && ins_at[ins_i] == idx {
                    rem.push((idx, b'N'));
                    ins_i += 1;
                }
                if keep[idx] {
                    rem.push((idx, orig_ug_bytes[idx]));
                }
            }
            while ins_i < ins_at.len() {
                rem.push((orig_ug_nt.saturating_sub(1), b'N'));
                ins_i += 1;
            }
            if rem.len() >= inf_ug_bytes.len() && rem.len() - inf_ug_bytes.len() <= 6 {
                let max_lead = rem.len() - inf_ug_bytes.len();
                let matched_lead = (0..=max_lead).find(|&lead| {
                    (0..inf_ug_bytes.len()).all(|j| rem[lead + j].1 == inf_ug_bytes[j])
                });
                let lead = matched_lead.unwrap_or(0);
                unit_maps.push((0..inf_ug_units).map(|k| rem[lead + 3 * k].0 / 3).collect());
                continue;
            }
        }
        unit_maps.push((0..inf_ug_units).collect());
    }

    let inf_first = *inf_map.get(ref_aligned[0].0.as_str())?;
    let inf_len = inf_first.len();
    if inf_len % step != 0 {
        return None;
    }
    let mut inf_slices: Vec<&[u8]> = Vec::with_capacity(n);
    for (id_s, _) in ref_aligned {
        let inf_s = *inf_map.get(id_s.as_str())?;
        if inf_s.len() != inf_len {
            return None;
        }
        inf_slices.push(inf_s);
    }

    let n_ref_cols = ref_len / step;
    let mut ref_col_set: std::collections::HashSet<Vec<Option<usize>>> =
        std::collections::HashSet::new();
    let mut ref_col_of_unit: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
    let mut cursors = vec![0usize; n];
    let mut total_ref = 0usize;
    for c in 0..n_ref_cols {
        let mut sig = Vec::with_capacity(n);
        let mut present = 0usize;
        for s in 0..n {
            let sl = &ref_aligned[s].1[c * step..(c + 1) * step];
            let has = sl
                .iter()
                .all(|&b| b != b'-' && b != b'.' && b != b'?' && b != b'*');
            if has {
                sig.push(Some(cursors[s]));
                ref_col_of_unit[s].push(c);
                cursors[s] += 1;
                present += 1;
            } else {
                sig.push(None);
            }
        }
        if present >= 2 {
            total_ref += present * (present - 1) / 2;
            ref_col_set.insert(sig);
        }
    }

    let n_inf_cols = inf_len / step;
    let mut inf_cursors = vec![0usize; n];
    let mut matched_cols = 0usize;
    let mut total_tp = 0usize;
    let mut total_inf = 0usize;

    // Fast O(L * n^2) integer-array path when unit_maps are strictly injective (no frameshift edits),
    // falling back to pair HashSet dedup only when frameshift coordinate remapping is active.
    let maps_injective = frameshifts.is_empty()
        && unit_maps
            .iter()
            .all(|m| m.windows(2).all(|w| w[0] < w[1]));

    let mut col_present_buf: Vec<(usize, usize)> = Vec::with_capacity(n);
    for c in 0..n_inf_cols {
        let mut sig = Vec::with_capacity(n);
        let mut present = 0usize;
        col_present_buf.clear();
        for s in 0..n {
            let sl = &inf_slices[s][c * step..(c + 1) * step];
            let has = sl
                .iter()
                .all(|&b| b != b'-' && b != b'.' && b != b'?' && b != b'*');
            if has {
                let mapped_u = unit_maps[s][inf_cursors[s]];
                sig.push(Some(mapped_u));
                if maps_injective {
                    col_present_buf.push((s, mapped_u));
                }
                inf_cursors[s] += 1;
                present += 1;
            } else {
                sig.push(None);
            }
        }
        if present >= 2 {
            if ref_col_set.contains(&sig) {
                matched_cols += 1;
            }
            if maps_injective {
                total_inf += present * (present - 1) / 2;
                for i in 0..col_present_buf.len() {
                    let (sa, ua) = col_present_buf[i];
                    let Some(&rc_a) = ref_col_of_unit[sa].get(ua) else {
                        continue;
                    };
                    for j in (i + 1)..col_present_buf.len() {
                        let (sb, ub) = col_present_buf[j];
                        if ref_col_of_unit[sb].get(ub) == Some(&rc_a) {
                            total_tp += 1;
                        }
                    }
                }
            }
        }
    }

    if !maps_injective {
        total_ref = 0;
        for a in 0..n {
            let aln_a = &ref_aligned[a].1;
            let inf_a = inf_slices[a];
            for b in (a + 1)..n {
                let aln_b = &ref_aligned[b].1;
                let inf_b = inf_slices[b];
                let ref_pairs: std::collections::HashSet<(usize, usize)> =
                    alphabet::extract_reference_homologous_pairs(aln_a, aln_b, step)
                        .into_iter()
                        .collect();
                let inf_pairs: std::collections::HashSet<(usize, usize)> =
                    alphabet::extract_reference_homologous_pairs(inf_a, inf_b, step)
                        .into_iter()
                        .map(|(ua, ub)| (unit_maps[a][ua], unit_maps[b][ub]))
                        .collect();
                total_tp += ref_pairs.intersection(&inf_pairs).count();
                total_ref += ref_pairs.len();
                total_inf += inf_pairs.len();
            }
        }
    }

    let prec = if total_inf > 0 {
        total_tp as f64 / total_inf as f64
    } else {
        1.0
    };
    let rec = if total_ref > 0 {
        total_tp as f64 / total_ref as f64
    } else {
        1.0
    };
    let f1 = if prec + rec > 0.0 {
        2.0 * prec * rec / (prec + rec)
    } else {
        0.0
    };
    let tc = if !ref_col_set.is_empty() {
        matched_cols as f64 / ref_col_set.len() as f64
    } else {
        1.0
    };

    Some((prec, rec, f1, tc))
}

fn parse_mode_str(mode_str: &str) -> Result<Option<alphabet::SeqMode>, String> {
    match mode_str.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(None),
        "codon" => Ok(Some(alphabet::SeqMode::Codon)),
        "protein" | "aa" => Ok(Some(alphabet::SeqMode::Protein)),
        "dna" | "nt" => Ok(Some(alphabet::SeqMode::Dna)),
        "hybrid" | "exon-intron" | "codon+dna" => Ok(Some(alphabet::SeqMode::Hybrid)),
        other => Err(format!(
            "Unknown sequence mode '{}'. Expected auto|codon|protein|dna|hybrid.",
            other
        )),
    }
}

pub fn parse_region_spec_str(s: &str) -> Result<(String, usize, usize), String> {
    let (seq_name, range_s) = s
        .rsplit_once(':')
        .ok_or_else(|| format!("Expected '<seq>:<start>-<end>', got '{s}'"))?;
    let (a_s, b_s) = range_s
        .split_once('-')
        .ok_or_else(|| format!("Expected '<start>-<end>' in region '{s}'"))?;
    let a: usize = a_s
        .parse()
        .map_err(|e| format!("Invalid start coordinate in '{s}': {e}"))?;
    let b: usize = b_s
        .parse()
        .map_err(|e| format!("Invalid end coordinate in '{s}': {e}"))?;
    if a == 0 || b < a {
        return Err(format!(
            "Region must be 1-based inclusive with start <= end, got '{s}'"
        ));
    }
    Ok((seq_name.to_string(), a, b))
}

#[derive(serde::Serialize)]
pub struct Stage0TaxonQa {
    pub index: usize,
    pub id: String,
    pub raw_nt_or_aa_len: usize,
    pub token_len: usize,
    pub non_ambig_len: usize,
    pub ambig_pct: f64,
    pub gc_or_hydro: f64,
    pub l0_nats: f64,
    pub bits_per_token: f64,
    pub mean_repeat_weight: f64,
    pub repeat_sparkline: Vec<f64>,
    pub len_mod_3: usize,
    pub has_internal_stop: bool,
    pub is_duplicate: bool,
    pub duplicate_of: Option<String>,
    pub admitted: bool,
    pub raw_preview: String,
}

#[derive(serde::Serialize)]
pub struct Stage0Report {
    pub mode: alphabet::SeqMode,
    pub mito_tga_trp: bool,
    pub genetic_code_id: u8,
    pub total_sequences: usize,
    pub admitted_sequences: usize,
    pub duplicate_count: usize,
    pub frameshift_candidate_count: usize,
    pub min_raw_len: usize,
    pub max_raw_len: usize,
    pub total_l0_nats: f64,
    pub mean_repeat_weight: f64,
    pub has_ref_msa: bool,
    pub ref_cols: usize,
    pub taxa: Vec<Stage0TaxonQa>,
}

fn extract_sequences_for_stage0(
    input_text: &str,
) -> Result<
    (
        Vec<alphabet::RawSeq>,
        Vec<(String, Vec<u8>)>,
        Option<alphabet::SeqMode>,
        Option<alphabet::GeneticCode>,
    ),
    String,
> {
    if input_text.to_ascii_uppercase().contains("BEGIN HOMOLOGY;") {
        let arch = storage::read_hnex_str(input_text)?;
        let raw_seqs: Vec<alphabet::RawSeq> = arch
            .seqs
            .iter()
            .map(|s| alphabet::RawSeq {
                id: s.name.clone(),
                raw_bytes: s
                    .orig_input_seq
                    .as_deref()
                    .unwrap_or(&s.raw_seq)
                    .as_bytes()
                    .to_vec(),
            })
            .collect();
        return Ok((raw_seqs, Vec::new(), Some(arch.mode), Some(arch.genetic_code())));
    }
    let (raw_seqs, ref_aligned) = alphabet::parse_sequences_str(input_text);
    if raw_seqs.is_empty() {
        return Err("No valid sequences found in input.".to_string());
    }
    Ok((raw_seqs, ref_aligned, None, None))
}

pub fn inspect_stage0_json(
    input_text: &str,
    mode_str: &str,
    deduplicate: bool,
) -> Result<String, String> {
    inspect_stage0_json_with_gcode(input_text, mode_str, deduplicate, "auto")
}

pub fn inspect_stage0_json_with_gcode(
    input_text: &str,
    mode_str: &str,
    deduplicate: bool,
    gcode_str: &str,
) -> Result<String, String> {
    let explicit_mode = parse_mode_str(mode_str)?;
    let explicit_gc = alphabet::GeneticCode::parse_spec(gcode_str)?;
    let (raw_seqs, ref_aligned, hnex_mode, hnex_gc) = extract_sequences_for_stage0(input_text)?;
    let gc = explicit_gc
        .or(hnex_gc)
        .unwrap_or_else(|| alphabet::GeneticCode::for_cohort(&raw_seqs));
    let mode = explicit_mode
        .or(hnex_mode)
        .unwrap_or_else(|| alphabet::detect_seq_mode(&raw_seqs, &gc));

    let has_ref_msa = ref_aligned.len() >= 2
        && !ref_aligned[0].1.is_empty()
        && ref_aligned.iter().all(|x| x.1.len() == ref_aligned[0].1.len())
        && ref_aligned
            .iter()
            .any(|x| x.1.iter().any(|&b| b == b'-' || b == b'.'));
    let ref_cols = if has_ref_msa {
        ref_aligned[0].1.len()
    } else {
        0
    };

    let mut seen_canon: std::collections::HashMap<Vec<u8>, String> =
        std::collections::HashMap::new();
    let mut taxa = Vec::with_capacity(raw_seqs.len());
    let mut duplicate_count = 0usize;
    let mut frameshift_candidate_count = 0usize;
    let mut admitted_sequences = 0usize;
    let mut min_raw_len = usize::MAX;
    let mut max_raw_len = 0usize;
    let mut total_l0_nats = 0.0f64;
    let mut sum_rep_weight = 0.0f64;
    let mut sum_rep_len = 0usize;

    for (idx, raw) in raw_seqs.iter().enumerate() {
        let canon: Vec<u8> = raw
            .raw_bytes
            .iter()
            .filter(|b| b.is_ascii_alphabetic())
            .map(|b| {
                let u = b.to_ascii_uppercase();
                if mode != alphabet::SeqMode::Protein && u == b'U' {
                    b'T'
                } else {
                    u
                }
            })
            .collect();
        let (is_duplicate, duplicate_of) = if let Some(first_id) = seen_canon.get(&canon) {
            duplicate_count += 1;
            (true, Some(first_id.clone()))
        } else {
            seen_canon.insert(canon, raw.id.clone());
            (false, None)
        };
        let admitted = !deduplicate || !is_duplicate;
        if admitted {
            admitted_sequences += 1;
        }

        let enc = alphabet::EncodedSeq::from_raw(raw, mode, &gc);
        let prep = transducer::PreparedSeq::new(enc, &gc);

        let raw_len = if mode == alphabet::SeqMode::Protein {
            raw.raw_bytes.len()
        } else {
            prep.seq.nt_tokens.len().max(raw.raw_bytes.len())
        };
        min_raw_len = min_raw_len.min(raw_len);
        max_raw_len = max_raw_len.max(raw_len);

        let token_len = prep.seq.len();
        let non_ambig_len = prep.seq.non_ambig_len;
        let ambig_pct = if token_len > 0 {
            100.0 * (token_len.saturating_sub(non_ambig_len) as f64) / (token_len as f64)
        } else {
            0.0
        };

        let gc_or_hydro = if mode == alphabet::SeqMode::Protein {
            let mut h_sum = 0.0f64;
            let mut h_n = 0usize;
            for (&tok, &mask) in prep.seq.tokens.iter().zip(prep.seq.ambig_masks.iter()) {
                if mask.count_ones() == 1 && (tok as usize) < 20 {
                    h_sum += alphabet::AA_PROPERTIES[tok as usize][0];
                    h_n += 1;
                }
            }
            if h_n > 0 {
                h_sum / (h_n as f64)
            } else {
                0.0
            }
        } else {
            let mut gc_cnt = 0usize;
            let mut nt_cnt = 0usize;
            for &nt in &prep.seq.nt_tokens {
                if nt < 4 {
                    nt_cnt += 1;
                    if nt == 1 || nt == 2 {
                        gc_cnt += 1;
                    }
                }
            }
            if nt_cnt > 0 {
                100.0 * (gc_cnt as f64) / (nt_cnt as f64)
            } else {
                0.0
            }
        };

        let rw = &prep.prof.site_repeat_weight;
        let mean_rw = if !rw.is_empty() {
            let s: f64 = rw.iter().sum();
            sum_rep_weight += s;
            sum_rep_len += rw.len();
            s / (rw.len() as f64)
        } else {
            0.0
        };

        let n_bins = token_len.clamp(1, 96);
        let mut repeat_sparkline = Vec::with_capacity(n_bins);
        if token_len > 0 {
            for b in 0..n_bins {
                let lo = (b * token_len) / n_bins;
                let hi = (((b + 1) * token_len) / n_bins).max(lo + 1).min(token_len);
                let mx = rw[lo..hi].iter().copied().fold(0.0f64, f64::max);
                repeat_sparkline.push((mx * 1000.0).round() / 1000.0);
            }
        }

        let len_mod_3 = if mode == alphabet::SeqMode::Codon {
            prep.seq.nt_tokens.len() % 3
        } else {
            0
        };
        let has_internal_stop = prep.seq.has_unambiguous_internal_stop;
        if mode == alphabet::SeqMode::Codon && (len_mod_3 != 0 || has_internal_stop) {
            frameshift_candidate_count += 1;
        }

        let bits_per_token = if token_len > 0 {
            (prep.l0_nats / std::f64::consts::LN_2) / (token_len as f64)
        } else {
            0.0
        };
        if admitted {
            total_l0_nats += prep.l0_nats;
        }

        let prev_len = raw.raw_bytes.len().min(300);
        let raw_preview = String::from_utf8_lossy(&raw.raw_bytes[..prev_len]).to_string();

        taxa.push(Stage0TaxonQa {
            index: idx,
            id: raw.id.clone(),
            raw_nt_or_aa_len: raw_len,
            token_len,
            non_ambig_len,
            ambig_pct,
            gc_or_hydro,
            l0_nats: prep.l0_nats,
            bits_per_token,
            mean_repeat_weight: mean_rw,
            repeat_sparkline,
            len_mod_3,
            has_internal_stop,
            is_duplicate,
            duplicate_of,
            admitted,
            raw_preview,
        });
    }

    if min_raw_len == usize::MAX {
        min_raw_len = 0;
    }
    let mean_repeat_weight = if sum_rep_len > 0 {
        sum_rep_weight / (sum_rep_len as f64)
    } else {
        0.0
    };

    let rep = Stage0Report {
        mode,
        mito_tga_trp: gc.mito_tga_trp,
        genetic_code_id: gc.table_id,
        total_sequences: raw_seqs.len(),
        admitted_sequences,
        duplicate_count,
        frameshift_candidate_count,
        min_raw_len,
        max_raw_len,
        total_l0_nats,
        mean_repeat_weight,
        has_ref_msa,
        ref_cols,
        taxa,
    };
    serde_json::to_string(&rep).map_err(|e| format!("Failed serializing Stage 0 report: {e}"))
}

#[derive(serde::Serialize)]
pub struct RefAuditMetrics {
    pub pair_prec: f64,
    pub pair_recall_q: f64,
    pub pair_f1: f64,
    pub exact_col_tc: f64,
}

#[derive(serde::Serialize)]
pub struct AlignPayload {
    pub ledger: multiseq::CohortHomologyLedger,
    pub ref_audit: Option<RefAuditMetrics>,
    pub rle_blocks_total: usize,
    pub horizon_fasta_by_comp: Vec<Vec<(String, String)>>,
}

#[derive(serde::Serialize)]
pub struct SubsetPayload {
    pub num_seqs: usize,
    pub num_components: usize,
    pub total_cols: usize,
    pub total_blocks: usize,
    pub inspect_summary: String,
    pub fasta_text: String,
    pub horizon_fasta_text: String,
    pub hnex_text: String,
    pub ledger: multiseq::CohortHomologyLedger,
}

fn estimated_archive_matrix_chars(arch: &storage::HierarchicalArchive) -> usize {
    let tok_w = if arch.mode == alphabet::SeqMode::Codon {
        3usize
    } else {
        1usize
    };
    arch.components
        .iter()
        .fold(0usize, |acc, c| {
            acc.saturating_add(
                c.seq_ids
                    .len()
                    .saturating_mul(c.num_columns)
                    .saturating_mul(tok_w),
            )
        })
}

fn compact_archive_for_large_ui(
    arch: &storage::HierarchicalArchive,
) -> Option<storage::HierarchicalArchive> {
    let tok_w = if arch.mode == alphabet::SeqMode::Codon {
        3usize
    } else {
        1usize
    };
    if estimated_archive_matrix_chars(arch) <= 25_000_000 {
        return None;
    }
    let mut ui_arch = arch.clone();
    for comp in &mut ui_arch.components {
        let comp_chars = comp
            .seq_ids
            .len()
            .saturating_mul(comp.num_columns)
            .saturating_mul(tok_w);
        let hom_cols = comp.num_global_fine_cols + comp.num_clade_local_cols;
        if comp.seq_ids.len() >= 2 && hom_cols > 0 && comp_chars > 15_000_000 {
            let mut sorted: Vec<_> = comp
                .blocks
                .drain(..)
                .filter(|b| b.scale != multiseq::ColumnScale::LineagePrivate)
                .collect();
            sorted.sort_by_key(|b| b.col_start);
            let mut cursor = 0usize;
            for blk in &mut sorted {
                blk.col_start = cursor;
                cursor += blk.col_len;
            }
            comp.blocks = sorted;
            comp.num_columns = cursor;
            comp.num_lineage_private_cols = 0;
        }
    }
    Some(ui_arch)
}

fn build_align_payload(
    ledger: multiseq::CohortHomologyLedger,
    arch: &storage::HierarchicalArchive,
    ref_audit: Option<RefAuditMetrics>,
) -> AlignPayload {
    let rle_blocks_total = arch.components.iter().map(|c| c.blocks.len()).sum();
    let horizon_fasta_by_comp = if estimated_archive_matrix_chars(arch) <= 15_000_000 {
        arch.components
            .iter()
            .map(|c| storage::render_component_matrix(c, &arch.seqs, arch.mode, true))
            .collect()
    } else {
        Vec::new()
    };
    AlignPayload {
        ledger,
        ref_audit,
        rle_blocks_total,
        horizon_fasta_by_comp,
    }
}

pub fn align_cohort_with_archive(
    input_text: &str,
    mode_str: &str,
    eval_ref: bool,
) -> Result<(String, storage::HierarchicalArchive), String> {
    align_cohort_with_archive_opts(input_text, mode_str, eval_ref, false)
}

pub fn align_cohort_with_archive_opts(
    input_text: &str,
    mode_str: &str,
    eval_ref: bool,
    deduplicate: bool,
) -> Result<(String, storage::HierarchicalArchive), String> {
    align_cohort_with_archive_opts_gcode(input_text, mode_str, eval_ref, deduplicate, "auto")
}

pub fn align_cohort_with_archive_opts_gcode(
    input_text: &str,
    mode_str: &str,
    eval_ref: bool,
    deduplicate: bool,
    gcode_str: &str,
) -> Result<(String, storage::HierarchicalArchive), String> {
    let explicit_mode = parse_mode_str(mode_str)?;
    let explicit_gc = alphabet::GeneticCode::parse_spec(gcode_str)?;
    let (mut raw_seqs, mut ref_aligned, hnex_mode, hnex_gc) =
        extract_sequences_for_stage0(input_text)?;
    let eff_explicit_mode = explicit_mode.or(hnex_mode);
    let eff_explicit_gc = explicit_gc.or(hnex_gc);
    if raw_seqs.is_empty() {
        return Err("No sequences found in input.".to_string());
    }
    if deduplicate {
        let gc = eff_explicit_gc
            .clone()
            .unwrap_or_else(|| alphabet::GeneticCode::for_cohort(&raw_seqs));
        let eff_mode = eff_explicit_mode.unwrap_or_else(|| alphabet::detect_seq_mode(&raw_seqs, &gc));
        let mut seen: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
        let mut keep_flags = Vec::with_capacity(raw_seqs.len());
        for raw in &raw_seqs {
            let canon: Vec<u8> = raw
                .raw_bytes
                .iter()
                .filter(|b| b.is_ascii_alphabetic())
                .map(|b| {
                    let u = b.to_ascii_uppercase();
                    if eff_mode != alphabet::SeqMode::Protein && u == b'U' {
                        b'T'
                    } else {
                        u
                    }
                })
                .collect();
            keep_flags.push(seen.insert(canon));
        }
        let mut k_idx = 0usize;
        raw_seqs.retain(|_| {
            let keep = keep_flags[k_idx];
            k_idx += 1;
            keep
        });
        if ref_aligned.len() == keep_flags.len() {
            let mut r_idx = 0usize;
            ref_aligned.retain(|_| {
                let keep = keep_flags[r_idx];
                r_idx += 1;
                keep
            });
        }
    }
    let ledger =
        multiseq::analyze_unaligned_cohort_with_gcode(&raw_seqs, eff_explicit_mode, eff_explicit_gc);
    let arch = storage::HierarchicalArchive::from_ledger(&ledger);
    let ref_audit = if eval_ref && ledger.components.len() == 1 {
        evaluate_against_reference_msa(
            &ref_aligned,
            &ledger.components[0].aligned_fasta,
            ledger.mode,
            &ledger.components[0].frameshifts_repaired,
        )
        .map(|(pair_prec, pair_recall_q, pair_f1, exact_col_tc)| RefAuditMetrics {
            pair_prec,
            pair_recall_q,
            pair_f1,
            exact_col_tc,
        })
    } else {
        None
    };
    let payload = build_align_payload(ledger, &arch, ref_audit);
    let json = serde_json::to_string(&payload)
        .map_err(|e| format!("Failed serializing alignment payload: {e}"))?;
    Ok((json, arch))
}

pub fn load_hnex_with_archive(
    hnex_text: &str,
) -> Result<(String, storage::HierarchicalArchive), String> {
    let arch = storage::read_hnex_str(hnex_text)?;
    let ui_arch_opt = compact_archive_for_large_ui(&arch);
    let view_arch = ui_arch_opt.as_ref().unwrap_or(&arch);
    for comp in &view_arch.components {
        storage::check_render_cell_budget(comp)?;
    }
    let ledger = view_arch.to_ledger();
    let mut payload = build_align_payload(ledger, view_arch, None);
    payload.rle_blocks_total = arch.components.iter().map(|c| c.blocks.len()).sum();
    let json = serde_json::to_string(&payload)
        .map_err(|e| format!("Failed serializing .hnex archive payload: {e}"))?;
    Ok((json, arch))
}

pub fn subset_archive_json(
    arch: &storage::HierarchicalArchive,
    comp_id: i32,
    clade: &str,
    taxa_csv: &str,
    region_str: &str,
    global_core_only: bool,
) -> Result<String, String> {
    let mut spec = storage::SubsetSpec {
        component_id: if comp_id >= 0 {
            Some(comp_id as usize)
        } else {
            None
        },
        clade: if clade.trim().is_empty() {
            None
        } else {
            Some(clade.trim().to_string())
        },
        taxa: None,
        region: None,
        global_core_only,
    };
    let taxa: Vec<String> = taxa_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if !taxa.is_empty() {
        spec.taxa = Some(taxa);
    }
    if !region_str.trim().is_empty() {
        spec.region = Some(parse_region_spec_str(region_str.trim())?);
    }

    let sub = storage::subset_archive(arch, &spec)?;
    let ledger = sub.to_ledger();
    let mut fasta_text = String::new();
    let multi = ledger.components.len() > 1;
    for comp in &ledger.components {
        for (name, aln) in &comp.aligned_fasta {
            if multi {
                fasta_text.push_str(&format!(">{} component={}\n{}\n", name, comp.component_id, aln));
            } else {
                fasta_text.push_str(&format!(">{}\n{}\n", name, aln));
            }
        }
    }
    let payload = SubsetPayload {
        num_seqs: sub.seqs.len(),
        num_components: sub.components.len(),
        total_cols: sub.components.iter().map(|c| c.num_columns).sum(),
        total_blocks: sub.components.iter().map(|c| c.blocks.len()).sum(),
        inspect_summary: storage::inspect_archive_summary(&sub),
        fasta_text,
        horizon_fasta_text: storage::write_flat_fasta_str(&sub, true),
        hnex_text: storage::write_hnex_str(&sub),
        ledger,
    };
    serde_json::to_string(&payload).map_err(|e| format!("Failed serializing subset payload: {e}"))
}

#[derive(serde::Serialize)]
struct AncestorsJsonPayload {
    reports: Vec<ancestors::ComponentAncestorsReport>,
    fasta_all: String,
    fasta_global_core: String,
    profiles_tsv: String,
}

/// Reconstructs scale-aware marginal ancestral states and bubble profiles for a
/// cached archive (or a single component if `comp_id >= 0`), returning JSON for WASM/UI.
pub fn reconstruct_ancestors_json(
    arch: &storage::HierarchicalArchive,
    comp_id: i32,
    optimize_branch_lengths: bool,
) -> Result<String, String> {
    reconstruct_ancestors_json_with_tree(arch, comp_id, optimize_branch_lengths, None)
}

/// Same as `reconstruct_ancestors_json`, optionally pinned to an external Newick topology.
pub fn reconstruct_ancestors_json_with_tree(
    arch: &storage::HierarchicalArchive,
    comp_id: i32,
    optimize_branch_lengths: bool,
    fixed_tree_newick: Option<&str>,
) -> Result<String, String> {
    let fixed_tree_newick = fixed_tree_newick
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let opts = ancestors::AncestorsOptions {
        fixed_tree_newick,
        component_id: if comp_id >= 0 {
            Some(comp_id as usize)
        } else {
            None
        },
        optimize_branch_lengths,
    };
    let reports = ancestors::reconstruct_ancestors(arch, &opts)?;
    let fasta_all = ancestors::write_ancestors_fasta_str(&reports, false);
    let fasta_global_core = ancestors::write_ancestors_fasta_str(&reports, true);
    let profiles_tsv = ancestors::write_ancestors_profiles_tsv_str(&reports);
    let payload = AncestorsJsonPayload {
        reports,
        fasta_all,
        fasta_global_core,
        profiles_tsv,
    };
    serde_json::to_string(&payload)
        .map_err(|e| format!("Failed serializing ancestors payload: {e}"))
}

/// Extracts contiguous alignable islands (`GlobalFine` and optionally `CladeLocalFine`)
/// from a cached archive and returns a JSON payload for CLI/WASM inspection.
pub fn extract_islands_json(
    arch: &storage::HierarchicalArchive,
    comp_id: i32,
    global_core_only: bool,
    min_cols: usize,
    min_taxa: usize,
    min_pcore: f64,
    max_gap_cols: usize,
) -> Result<String, String> {
    let spec = storage::IslandsSpec {
        component_id: if comp_id >= 0 {
            Some(comp_id as usize)
        } else {
            None
        },
        global_core_only,
        min_cols,
        min_taxa,
        min_pcore,
        max_gap_cols,
        drop_private_cols: false,
    };
    let islands = storage::extract_alignable_islands(arch, &spec);
    serde_json::to_string(&islands)
        .map_err(|e| format!("Failed serializing alignable islands payload: {e}"))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub struct WasmSquint {
    last_arch: Option<storage::HierarchicalArchive>,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WasmSquint {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self { last_arch: None }
    }

    pub fn inspect_stage0(
        &self,
        input_text: &str,
        mode_str: &str,
        deduplicate: bool,
    ) -> Result<String, JsValue> {
        inspect_stage0_json(input_text, mode_str, deduplicate).map_err(|e| JsValue::from_str(&e))
    }

    pub fn inspect_stage0_with_gcode(
        &self,
        input_text: &str,
        mode_str: &str,
        deduplicate: bool,
        gcode_str: &str,
    ) -> Result<String, JsValue> {
        inspect_stage0_json_with_gcode(input_text, mode_str, deduplicate, gcode_str)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn align_cohort(
        &mut self,
        input_text: &str,
        mode_str: &str,
        eval_ref: bool,
    ) -> Result<String, JsValue> {
        // Release previous cached archive before running a new alignment to reduce peak WASM RSS
        self.last_arch = None;
        let (json, arch) = align_cohort_with_archive(input_text, mode_str, eval_ref)
            .map_err(|e| JsValue::from_str(&e))?;
        self.last_arch = Some(arch);
        Ok(json)
    }

    pub fn align_cohort_with_options(
        &mut self,
        input_text: &str,
        mode_str: &str,
        eval_ref: bool,
        deduplicate: bool,
    ) -> Result<String, JsValue> {
        let (json, arch) =
            align_cohort_with_archive_opts(input_text, mode_str, eval_ref, deduplicate)
                .map_err(|e| JsValue::from_str(&e))?;
        self.last_arch = Some(arch);
        Ok(json)
    }

    pub fn align_cohort_with_gcode(
        &mut self,
        input_text: &str,
        mode_str: &str,
        eval_ref: bool,
        deduplicate: bool,
        gcode_str: &str,
    ) -> Result<String, JsValue> {
        let (json, arch) = align_cohort_with_archive_opts_gcode(
            input_text,
            mode_str,
            eval_ref,
            deduplicate,
            gcode_str,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        self.last_arch = Some(arch);
        Ok(json)
    }

    pub fn load_hnex(&mut self, hnex_text: &str) -> Result<String, JsValue> {
        self.last_arch = None;
        let (json, arch) =
            load_hnex_with_archive(hnex_text).map_err(|e| JsValue::from_str(&e))?;
        self.last_arch = Some(arch);
        Ok(json)
    }

    pub fn export_cached_hnex(&self) -> Result<String, JsValue> {
        let arch = self.last_arch.as_ref().ok_or_else(|| {
            JsValue::from_str("No alignment archive loaded in WASM worker cache.")
        })?;
        Ok(storage::write_hnex_str(arch))
    }

    pub fn export_cached_fasta(&self, distinguish_horizon: bool) -> Result<String, JsValue> {
        let arch = self.last_arch.as_ref().ok_or_else(|| {
            JsValue::from_str("No alignment archive loaded in WASM worker cache.")
        })?;
        Ok(storage::write_flat_fasta_str(arch, distinguish_horizon))
    }

    pub fn subset_cached(
        &self,
        comp_id: i32,
        clade: &str,
        taxa_csv: &str,
        region_str: &str,
        global_core_only: bool,
    ) -> Result<String, JsValue> {
        let arch = self.last_arch.as_ref().ok_or_else(|| {
            JsValue::from_str("No alignment archive loaded in WASM worker cache.")
        })?;
        subset_archive_json(arch, comp_id, clade, taxa_csv, region_str, global_core_only)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn reconstruct_ancestors_cached(
        &self,
        comp_id: i32,
        optimize_branch_lengths: bool,
    ) -> Result<String, JsValue> {
        let arch = self.last_arch.as_ref().ok_or_else(|| {
            JsValue::from_str("No alignment archive loaded in WASM worker cache.")
        })?;
        reconstruct_ancestors_json(arch, comp_id, optimize_branch_lengths)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn reconstruct_ancestors_with_tree(
        &self,
        comp_id: i32,
        optimize_branch_lengths: bool,
        fixed_tree_newick: &str,
    ) -> Result<String, JsValue> {
        let arch = self.last_arch.as_ref().ok_or_else(|| {
            JsValue::from_str("No alignment archive loaded in WASM worker cache.")
        })?;
        reconstruct_ancestors_json_with_tree(
            arch,
            comp_id,
            optimize_branch_lengths,
            Some(fixed_tree_newick),
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    pub fn extract_islands_cached(
        &self,
        comp_id: i32,
        global_core_only: bool,
        min_cols: usize,
        min_taxa: usize,
        min_pcore: f64,
        max_gap_cols: usize,
    ) -> Result<String, JsValue> {
        let arch = self.last_arch.as_ref().ok_or_else(|| {
            JsValue::from_str("No alignment archive loaded in WASM worker cache.")
        })?;
        extract_islands_json(
            arch,
            comp_id,
            global_core_only,
            min_cols,
            min_taxa,
            min_pcore,
            max_gap_cols,
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    pub fn clear_cache(&mut self) {
        self.last_arch = None;
        clear_global_caches();
    }
}

/// Flush process-global path-partition memoization tables across transducer and hybrid engines.
pub fn clear_global_caches() {
    transducer::clear_transducer_path_cache();
    hybrid::clear_hybrid_path_cache();
}

#[cfg(test)]
mod tests {
    use crate::alphabet::{
        parse_sequences_str, EncodedSeq, GeneticCode, RawSeq, SeqMode, AA_CHARS,
    };
    use crate::mdl::{elias_rissanen_nats, logsumexp2, SingleSeqNullProfile, NEG_INF};
    use crate::models::{
        build_mechanistic_aa_matrix, build_telescoping_codon_matrix, column_niche_mixture_ln_prob,
        default_background_pi,
    };
    use crate::multiseq::analyze_unaligned_cohort;
    use crate::transducer::{
        build_copula_ratio_matrix, coarse_regime_for, compute_ln_path_partition,
        compute_ln_path_partition_corridor, evaluate_pair_homology, exact_marginal_mass_up_to_len,
        get_global_regime_tables, precompute_local_coarse_tilts, run_forward_backward_regime,
        run_forward_backward_regime_corridor, CorridorBounds, PreparedSeq, SegmentKind,
        TransducerRegime,
    };

    #[test]
    fn test_elias_rissanen_kraft_tight() {
        let mut sum = 0.0f64;
        let n_max = 200_000usize;
        for n in 0..=n_max {
            sum += (-elias_rissanen_nats(n)).exp();
        }
        // Exact analytical tail for n > n_max: 0.5 * ln(2) / ln(n_max + 2)
        let tail = 0.5 * std::f64::consts::LN_2 / ((n_max + 2) as f64).ln();
        let total = sum + tail;
        assert!(
            (total - 1.0).abs() < 1e-13,
            "Elias-Rissanen Kraft sum deviated from 1.0: {}",
            total
        );
    }

    #[test]
    fn test_single_seq_null_m0_kraft_and_repeat_deflation() {
        let gc = GeneticCode::standard();
        let bg = default_background_pi(SeqMode::Codon, &gc);
        // 15 varied codons followed by 35 tandem CAG (Gln) repeats
        let raw_dna = format!(
            "ATGGCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCC{}",
            "CAGCAGCAG".repeat(12)
        );
        let raw = RawSeq {
            id: "polyq_test".into(),
            raw_bytes: raw_dna.into_bytes(),
        };
        let enc = EncodedSeq::from_raw(&raw, SeqMode::Codon, &gc);
        let prof = SingleSeqNullProfile::compute(&enc.tokens, 61, &bg);

        // 1. Verify exact normalization \sum_{a=0..60} M_0(a | X_{<i}) == 1.0 at every site i
        for i in 0..enc.len() {
            let mut s = 0.0;
            for a in 0..61 {
                s += prof.m0_prob(i, a);
            }
            assert!(
                (s - 1.0).abs() < 1e-13,
                "M_0 distribution at pos {} summed to {}",
                i,
                s
            );
        }

        // 2. Verify repeat deflation inside the CAG tract: late CAG codons must cost < 0.25 nats (vs ~4.11 nats uniform!)
        let last_ln_p = prof.site_ln_m0[enc.len() - 1];
        assert!(
            -last_ln_p < 0.25,
            "Expected poly-Q repeat surprise < 0.25 nats, got {}",
            -last_ln_p
        );
        assert!(
            prof.site_repeat_weight[enc.len() - 1] > 0.85,
            "Expected high repeat weight in poly-Q tract, got {}",
            prof.site_repeat_weight[enc.len() - 1]
        );
    }

    #[test]
    fn test_telescoping_codon_matrix_kraft_and_saturation() {
        let gc = GeneticCode::standard();
        // Extreme 90% GC3 biased target codon distribution
        let mut pi_gc3 = vec![0.0f64; 61];
        for s in 0..61 {
            let t = gc.sense_to_triplet[s];
            let b2 = t & 3;
            pi_gc3[s] = if b2 == 1 || b2 == 2 { 9.0 } else { 1.0 };
        }
        let tot: f64 = pi_gc3.iter().sum();
        for v in &mut pi_gc3 {
            *v /= tot;
        }

        for &(ta, ts) in &[(0.0, 0.0), (0.05, 0.2), (0.8, 3.0), (200.0, 200.0)] {
            let mat = build_telescoping_codon_matrix(ta, ts, &pi_gc3, &gc);
            for c1 in 0..61 {
                let rsum: f64 = mat[c1 * 61..(c1 + 1) * 61].iter().sum();
                assert!(
                    (rsum - 1.0).abs() < 1e-13,
                    "Row {} at ({}, {}) summed to {}",
                    c1,
                    ta,
                    ts,
                    rsum
                );
            }
            if ta == 0.0 && ts == 0.0 {
                for c1 in 0..61 {
                    assert!((mat[c1 * 61 + c1] - 1.0).abs() < 1e-12);
                }
            }
            if ta >= 200.0 && ts >= 200.0 {
                // At deep saturation, every row must converge to target pi_gc3 so log-odds -> 0!
                for c1 in 0..61 {
                    for c2 in 0..61 {
                        assert!(
                            (mat[c1 * 61 + c2] - pi_gc3[c2]).abs() < 1e-3,
                            "Saturation mismatch at ({}, {}): {} vs {}",
                            c1,
                            c2,
                            mat[c1 * 61 + c2],
                            pi_gc3[c2]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_transducer_exact_kraft_sum_over_all_strings() {
        let gc = GeneticCode::standard();
        let bg = default_background_pi(SeqMode::Dna, &gc);
        let raw_x = RawSeq {
            id: "X".into(),
            raw_bytes: b"ACG".to_vec(),
        };
        let seq_x = EncodedSeq::from_raw(&raw_x, SeqMode::Dna, &gc);
        let prof_x = SingleSeqNullProfile::compute(&seq_x.tokens, 4, &bg);
        let reg = TransducerRegime {
            t_primary: 0.25,
            t_syn: 0.25,
        };
        let cop_mat = build_copula_ratio_matrix(SeqMode::Dna, reg, &bg, &gc);
        let cop_coarse =
            build_copula_ratio_matrix(SeqMode::Dna, coarse_regime_for(SeqMode::Dna, reg), &bg, &gc);
        let local_coarse = precompute_local_coarse_tilts(&seq_x, &cop_coarse, 4);

        // 1. Exact analytical marginal mass propagation up to L_Y = 300: must equal 1.0000000000000!
        for &lx_test in &[1usize, 3, 12] {
            let exact_mass = exact_marginal_mass_up_to_len(lx_test, reg, 0.8, 300);
            assert!(
                (exact_mass - 1.0).abs() < 1e-12,
                "Automaton Kraft mass for Lx={} deviated from 1.0: {}",
                lx_test,
                exact_mass
            );
        }

        // 2. Explicit brute-force string enumeration over ALL 21,845 DNA strings Y of length 0..=7
        // under causal non-stationary M_0(Y_{<j}), confirming:
        //   (a) exact match to global analytical mass at L_Y = 7, AND
        //   (b) exact pointwise Length-Copula Kraft sum == 1.000000000000 for EVERY individual L_Y in 1..=7!
        let expected_mass_7 = exact_marginal_mass_up_to_len(seq_x.len(), reg, 0.8, 7);
        let mut ln_total = NEG_INF;
        let letters = *b"ACGT";
        for ly in 0..=7usize {
            let num_strs = 1usize << (2 * ly);
            let mut ln_len_slice = NEG_INF;
            for mask in 0..num_strs {
                let mut bytes = Vec::with_capacity(ly);
                for pos in 0..ly {
                    let code = (mask >> (2 * pos)) & 3;
                    bytes.push(letters[code]);
                }
                let raw_y = RawSeq {
                    id: "Y".into(),
                    raw_bytes: bytes,
                };
                let seq_y = EncodedSeq::from_raw(&raw_y, SeqMode::Dna, &gc);
                let prof_y = SingleSeqNullProfile::compute(&seq_y.tokens, 4, &bg);
                let fb = run_forward_backward_regime(
                    &seq_x,
                    &seq_y,
                    &prof_x,
                    &prof_y,
                    &local_coarse,
                    &cop_mat,
                    &gc,
                    reg,
                    0.8,
                    true,
                );
                let fb_fast = run_forward_backward_regime(
                    &seq_x,
                    &seq_y,
                    &prof_x,
                    &prof_y,
                    &local_coarse,
                    &cop_mat,
                    &gc,
                    reg,
                    0.8,
                    false,
                );
                assert!(
                    fb_fast.ln_prob_y_given_x == fb.ln_prob_y_given_x
                        || (fb_fast.ln_prob_y_given_x - fb.ln_prob_y_given_x).abs() < 1e-13,
                    "2-row rolling Forward diverged from full FB: {} vs {}",
                    fb_fast.ln_prob_y_given_x,
                    fb.ln_prob_y_given_x
                );
                ln_total = logsumexp2(ln_total, fb.ln_prob_y_given_x);
                ln_len_slice = logsumexp2(ln_len_slice, fb.ln_prob_y_given_x);
                for &p in &fb.post_fine {
                    assert!(
                        (-1e-9..=1.0 + 1e-9).contains(&p),
                        "Posterior fine out of [0,1]: {}",
                        p
                    );
                }
            }
            if ly >= 1 {
                let ln_part = compute_ln_path_partition(seq_x.len(), ly, reg, 0.8);
                let slice_kraft = (ln_len_slice - ln_part).exp();
                assert!(
                    (slice_kraft - 1.0).abs() < 1e-11,
                    "Length-Copula Kraft sum for L_Y={} deviated from 1.0: {}",
                    ly,
                    slice_kraft
                );
            }
        }
        let prob_mass = ln_total.exp();
        assert!(
            (prob_mass - expected_mass_7).abs() < 1e-11 && prob_mass <= 1.0,
            "Enumerated string Kraft sum ({}) mismatched exact analytical mass ({})!",
            prob_mass,
            expected_mass_7
        );
    }

    #[test]
    fn test_easy_identical_snp_and_clean_indel() {
        let gc = GeneticCode::standard();
        let cds_a = "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCTGTCCCTTCCCAGAAAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCTGGGACAGCCAAGTCTGTGACTTGCACGTACTCCCCTGCCCTCAACAAGATGTTTTGCCAACTGGCCAAGACCTGCCCTGTGCAGCTGTGGGTTGATTCCACACCCCCGCCCGGCACCCGCGTCCGCGCCATGGCCATCTACAAGCAGTCACAGCACATGACGGAGGTTGTGAGGCGCTGCCCCCACCATGAGCGCTGCTCAGATAGCGATGGTCTGGCCCCTCCTCAGCATCTTATCCGAGTGGAAGGAAATTTGCGTGTGGAGTATTTGGATGACAGAAACACTTTTCGACATAGTGTGGTGGTGCCCTATGAGCCGCCTGAGGTTGGCTCTGACTGTACCACCATCCACTACAACTACATGTGTAACAGTTCCTGCATGGGCGGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAGGTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAGCACTGCCCAACAACACCAGCTCCTCTCCCCAGCCAAAGAAGAAACCACTGGATGGAGAATATTTCACCCTTCAGATCCGTGGGCGTGAGCGCTTCGAGATGTTCCGAGAGCTGAATGAGGCCTTGGAACTCAAGGATGCCCAGGCTGGGAAGGAGCCAGGGGGGAGCAGGGCTCACTCCAGCCACCTGAAGTCCAAAAAGGGTCAGTCTACCTCCCGCCATAAAAAACTCATGTTCAAGACAGAAGGGCCTGACTCAGACTGA";
        // Create cds_b with a 3-codon (9-bp) clean deletion at codon 40 and 4 point mutations
        let mut bytes_b = cds_a.as_bytes().to_vec();
        // Point mutations
        bytes_b[12] = b'A';
        bytes_b[60] = b'T';
        bytes_b[300] = b'C';
        // Delete 9 bp (codons 40..43: bytes 120..129)
        bytes_b.drain(120..129);

        let raw_a = RawSeq {
            id: "TP53_WT".into(),
            raw_bytes: cds_a.as_bytes().to_vec(),
        };
        let raw_b = RawSeq {
            id: "TP53_del3".into(),
            raw_bytes: bytes_b,
        };
        let sa = EncodedSeq::from_raw(&raw_a, SeqMode::Codon, &gc);
        let sb = EncodedSeq::from_raw(&raw_b, SeqMode::Codon, &gc);
        let res = evaluate_pair_homology(&sa, &sb, &gc, true);

        assert!(
            res.mdl_gain_nats > 800.0,
            "Expected massive MDL homology gain on clean orthologs, got {}",
            res.mdl_gain_nats
        );
        assert!((res.homology_posterior - 1.0).abs() < 1e-12);

        // Check exact 1-to-1 recovery upstream (i == j for i < 40) and downstream (i == j + 3 for i >= 43)!
        let mut map = std::collections::HashMap::new();
        for e in &res.fine_edges {
            if e.posterior > 0.80 {
                map.insert(e.idx_x, e.idx_y);
            }
        }
        let mut exact_hits = 0usize;
        let mut expected = 0usize;
        for i in 0..sa.len() {
            if i < 39 {
                expected += 1;
                if map.get(&i) == Some(&i) {
                    exact_hits += 1;
                }
            } else if i >= 44 {
                expected += 1;
                if map.get(&i) == Some(&(i - 3)) {
                    exact_hits += 1;
                }
            }
        }
        let acc = exact_hits as f64 / expected as f64;
        assert!(
            acc > 0.99,
            "Expected >99% exact codon accuracy around clean 3-codon indel, got {:.4}",
            acc
        );
    }

    #[test]
    fn test_frameshift_detection_and_repair() {
        let cds_wt = "ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACACCGGCGGCCCCTGCACCAGCCCCCTCCTGGCCCCTGTCATCTTCTGTCCCTTCCCAGAAAACCTACCAGGGCAGCTACGGTTTCCGTCTGGGCTTCTTGCATTCTGGGACAGCCAAGTCTGTGACTTGCACGTACTCCCCTGCCCTCAACAAGATGTTTTGCCAACTGGCCAAGACCTGCCCTGTGCAGCTGTGGGTTGATTCCACACCCCCGCCCGGCACCCGCGTCCGCGCCATGGCCATCTACAAGCAGTCACAGCACATGACGGAGGTTGTGAGGCGCTGCCCCCACCATGAGCGCTGCTCAGATAGCGATGGTCTGGCCCCTCCTCAGCATCTTATCCGAGTGGAAGGAAATTTGCGTGTGGAGTATTTGGATGACAGAAACACTTTTCGACATAGTGTGGTGGTGCCCTATGAGCCGCCTGAGGTTGGCTCTGACTGTACCACCATCCACTACAACTACATGTGTAACAGTTCCTGCATGGGCGGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAGGTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAGCACTGCCCAACAACACCAGCTCCTCTCCCCAGCCAAAGAAGAAACCACTGGATGGAGAATATTTCACCCTTCAGATCCGTGGGCGTGAGCGCTTCGAGATGTTCCGAGAGCTGAATGAGGCCTTGGAACTCAAGGATGCCCAGGCTGGGAAGGAGCCAGGGGGGAGCAGGGCTCACTCCAGCCACCTGAAGTCCAAAAAGGGTCAGTCTACCTCCCGCCATAAAAAACTCATGTTCAAGACAGAAGGGCCTGACTCAGACTGA";
        // Insert a stray single 'A' nucleotide at byte 301 (+1 bp frameshift!)
        let mut fs_bytes = cds_wt.as_bytes().to_vec();
        fs_bytes.insert(301, b'A');

        let raw_wt = RawSeq {
            id: "WT".into(),
            raw_bytes: cds_wt.as_bytes().to_vec(),
        };
        let raw_fs = RawSeq {
            id: "FS_plus1".into(),
            raw_bytes: fs_bytes,
        };
        let ledger = analyze_unaligned_cohort(&[raw_wt, raw_fs], Some(SeqMode::Codon));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert!(
            !comp.frameshifts_repaired.is_empty(),
            "Expected automatic detection and repair of +1 bp frameshift!"
        );
        let ev = &comp.frameshifts_repaired[0];
        assert!(
            (ev.nt_pos as isize - 301).abs() <= 6,
            "Expected frameshift near nt 301, got {}",
            ev.nt_pos
        );
        assert!(
            comp.num_global_fine_cols >= 385,
            "Expected >=385 recovered global fine codons after frameshift repair, got {}",
            comp.num_global_fine_cols
        );
    }

    #[test]
    fn test_negative_controls_reversed_gc3_polyq_and_contaminant() {
        let gc = GeneticCode::standard();
        let tp53_aa = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD";
        let rev_aa: String = tp53_aa.chars().rev().collect();

        let s_fwd = EncodedSeq::from_raw(
            &RawSeq {
                id: "TP53_fwd".into(),
                raw_bytes: tp53_aa.as_bytes().to_vec(),
            },
            SeqMode::Protein,
            &gc,
        );
        let s_rev = EncodedSeq::from_raw(
            &RawSeq {
                id: "TP53_rev".into(),
                raw_bytes: rev_aa.into_bytes(),
            },
            SeqMode::Protein,
            &gc,
        );

        // 1. Reversed sequence (exact same length, AA composition, and proline-rich region!) MUST give <= 0 MDL gain!
        let rev_res = evaluate_pair_homology(&s_fwd, &s_rev, &gc, false);
        assert!(
            rev_res.mdl_gain_nats < 0.0,
            "Reversed sequence false positive! Expected < 0 nats, got {:.3}",
            rev_res.mdl_gain_nats
        );

        // 2. Two unrelated Poly-Q + different flanking sequences MUST give <= 0 MDL gain!
        let pq1 = format!("MKTLLIAAVVFF{}{}", "QQQ".repeat(15), "WYYFFCCVVAAGGLLII");
        let pq2 = format!("RHKDESTNQGPC{}{}", "QQQ".repeat(15), "DDDEEEKKKRRRHHHPP");
        let spq1 = EncodedSeq::from_raw(
            &RawSeq {
                id: "PQ1".into(),
                raw_bytes: pq1.into_bytes(),
            },
            SeqMode::Protein,
            &gc,
        );
        let spq2 = EncodedSeq::from_raw(
            &RawSeq {
                id: "PQ2".into(),
                raw_bytes: pq2.into_bytes(),
            },
            SeqMode::Protein,
            &gc,
        );
        let pq_res = evaluate_pair_homology(&spq1, &spq2, &gc, false);
        assert!(
            pq_res.mdl_gain_nats < 0.0,
            "Poly-Q low-complexity false positive! Expected < 0 nats, got {:.3}",
            pq_res.mdl_gain_nats
        );

        // 3. Two unrelated 100%-GC3 coding genes MUST give <= 0 MDL gain!
        // Gene 1: hydrophobic-rich with C/G 3rd positions; Gene 2: charged/polar with C/G 3rd positions
        let gc3_gene1 = "CTGATCGTGGCCCTGTTCGTGATCCTGGCCGTGCTGATCGGCCTGTTCGTGATCCTGGCC".repeat(4);
        let gc3_gene2 = "GACGAGGACAAGAAGCGCGAGCACGACCAGAACAGCTCCGACGAGGACAAGAAGCGCGAG".repeat(4);
        let sg1 = EncodedSeq::from_raw(
            &RawSeq {
                id: "GC3_1".into(),
                raw_bytes: gc3_gene1.into_bytes(),
            },
            SeqMode::Codon,
            &gc,
        );
        let sg2 = EncodedSeq::from_raw(
            &RawSeq {
                id: "GC3_2".into(),
                raw_bytes: gc3_gene2.into_bytes(),
            },
            SeqMode::Codon,
            &gc,
        );
        let gc3_res = evaluate_pair_homology(&sg1, &sg2, &gc, false);
        assert!(
            gc3_res.mdl_gain_nats < 0.0,
            "GC3 compositional false positive! Expected < 0 nats, got {:.3}",
            gc3_res.mdl_gain_nats
        );

        // 4. Multi-sequence cohort with 2 TP53 homologs + 1 reversed non-homolog MUST split into 2 components!
        let mut tp53_mut = tp53_aa.as_bytes().to_vec();
        tp53_mut[5] = b'A';
        tp53_mut[50] = b'D';
        let cohort = vec![
            RawSeq {
                id: "TP53_1".into(),
                raw_bytes: tp53_aa.as_bytes().to_vec(),
            },
            RawSeq {
                id: "TP53_2".into(),
                raw_bytes: tp53_mut,
            },
            RawSeq {
                id: "Contaminant_Rev".into(),
                raw_bytes: tp53_aa.chars().rev().collect::<String>().into_bytes(),
            },
        ];
        let ledger = analyze_unaligned_cohort(&cohort, Some(SeqMode::Protein));
        assert_eq!(
            ledger.num_homology_components, 2,
            "Expected contaminant non-homolog to split cleanly into a 2nd component!"
        );
    }

    #[test]
    fn test_clade_local_homology_horizon_and_coarse_bubble() {
        // Construct two 2-taxon clades sharing conserved N- and C-terminal globular cores (45 aa each)
        // flanking a completely turned-over acidic/proline IDR loop (24 aa in Clade A vs 18 aa in Clade B):
        // Within Clade A, A1 and A2 share 1-to-1 loop homology;
        // Within Clade B, B1 and B2 share 1-to-1 loop homology;
        // Between Clade A and Clade B, the loop has 0% 1-to-1 positional homology (completely different length & order),
        // yet conserved Acidic(DE)/Proline biophysical character!
        let n_core = "MKTWCGHCKALAPEYAKAAGKLKAEGSEIRLAKVDATEESDLAQQY";
        let c_core = "FVTGYHPTILFFKNGELNRPVKYGQRSVDALIGFIKNHQGLPAVCW";

        let loop_a1 = "DDSSNNDDSSTTDDSSEENNDDSQ"; // 24 aa Acidic + Polar (non-collinear with Clade B)
        let loop_a2 = "DDSSNNDDSSTTDDSSEENNDDSN";
        let loop_b1 = "GGEEDDPPGGEEDDPPGGE"; // 19 aa Acidic + Pro/Gly
        let loop_b2 = "GGEEDDPPGGEEDDPPGGD";

        let fasta = format!(
            ">A1\n{}{}{}\n>A2\n{}{}{}\n>B1\n{}{}{}\n>B2\n{}{}{}\n",
            n_core, loop_a1, c_core,
            n_core, loop_a2, c_core,
            n_core, loop_b1, c_core,
            n_core, loop_b2, c_core,
        );
        let (raws, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&raws, Some(SeqMode::Protein));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];

        // Core N + Core C = 46 + 46 = 92 GlobalFine columns!
        assert!(
            comp.num_global_fine_cols >= 90 && comp.num_global_fine_cols <= 96,
            "Expected ~92 GlobalFine core columns, got {} (clade_local={})",
            comp.num_global_fine_cols,
            comp.num_clade_local_cols
        );
        // Clade A loop (24) + Clade B loop (19) should stay CladeLocalFine (~43 columns) instead of falsely packed!
        assert!(
            comp.num_clade_local_cols >= 35,
            "Expected clade-local loop columns to stay unmerged across the homology horizon, got {}",
            comp.num_clade_local_cols
        );
        assert!(
            !comp.horizon_bubbles.is_empty(),
            "Expected HorizonBubbleReport across the clade stem!"
        );
        let hb = &comp.horizon_bubbles[0];
        assert!(
            hb.dominant_biophys_class
                .as_deref()
                .unwrap_or("")
                .contains("Acidic"),
            "Expected Macro-PRIME dominant class Acidic(DE) on coarse bubble, got {:?}",
            hb.dominant_biophys_class
        );

        // Verify 100% lossless character round-trip on every sequence!
        for (orig, (_, aln)) in raws.iter().zip(comp.aligned_fasta.iter()) {
            let stripped: Vec<u8> = aln.bytes().filter(|&b| b != b'-').collect();
            assert_eq!(orig.raw_bytes, stripped, "Lossless round-trip violated!");
        }
        let _ = (loop_a1, loop_a2, loop_b1, loop_b2);
    }

    #[test]
    fn test_pairwise_coarse_bubble_detection() {
        let gc = GeneticCode::standard();
        let n_core = "MKTWCGHCKALAPEYAKAAGKLKAEGSEIRLAKVDATEESDLAQQY";
        let c_core = "FVTGYHPTILFFKNGELNRPVKYGQRSVDALIGFIKNHQGLPAVCW";
        let s1 = format!("{}{}{}", n_core, "DSDSEESDDSEDESEDSSEEDESD", c_core);
        let s2 = format!("{}{}{}", n_core, "EGEGEEGDDEGEGEEGDDE", c_core);

        let e1 = EncodedSeq::from_raw(
            &RawSeq {
                id: "S1".into(),
                raw_bytes: s1.into_bytes(),
            },
            SeqMode::Protein,
            &gc,
        );
        let e2 = EncodedSeq::from_raw(
            &RawSeq {
                id: "S2".into(),
                raw_bytes: s2.into_bytes(),
            },
            SeqMode::Protein,
            &gc,
        );
        let res = evaluate_pair_homology(&e1, &e2, &gc, true);
        let has_bubble = res
            .segments
            .iter()
            .any(|seg| seg.kind == SegmentKind::CoarseBubble);
        assert!(
            has_bubble,
            "Expected pairwise segmenter to identify interior CoarseBubble, got {:?}",
            res.segments
        );
    }

    #[test]
    fn test_cr_nexus_iupac_and_mito_tga_roundtrip() {
        // 1. Classic MacOS `\r`-only NEXUS with IUPAC codes (`AAY`, `AGR`, `TAN`) AND mitochondrial `TGA = Trp` codons!
        let seq1 = "ATGTTCATTAATCGTTGATTATTCTCAACCAATCACAAAGATATCGGAACCCTCTATCTACTATTCGGAGCCTGAGCGGGAATAGTGGGTACTGCACTAAGTATTTTAATTCGAGCAGAATTAGGTCAACCAGGTGCACTTTTAGGAGATGACCAAATTTACAATGTTATCGTAACTGCCCATGCTTTTGTT";
        let seq2 = "ATGTTCATTAATAAYTGATTATTCTCAACCAATCACAAAGATATCGGAACCCTCTATCTAAGRTTCGGAGCCTGAGCGGGAATAGTGGGTACTGCACTAAGTATTTTAATTCGAGCAGAATTAGGTCAACCAGGTGCACTTTTAGGAGATGACCAAATTTANAATGTTATCGTAACTGCCCATGCTTTTGTT";
        let cr_nexus = format!(
            "#NEXUS\r\rBEGIN CHARACTERS;\rDIMENSIONS NCHAR = 192;\rFORMAT DATATYPE=DNA GAP=- MISSING=?;\rMATRIX\r'Taxon_WT' {}\r'Taxon_IUPAC' {}\r;\rEND;\r",
            seq1, seq2
        );
        let (raws, alns) = parse_sequences_str(&cr_nexus);
        assert_eq!(raws.len(), 2, "Failed to parse \\r-delimited NEXUS!");
        assert_eq!(alns.len(), 2);

        let gc_mito = GeneticCode::for_cohort(&raws);
        assert!(
            gc_mito.mito_tga_trp && gc_mito.num_sense == 62,
            "Expected automatic 62-sense mitochondrial TGA=Trp detection!"
        );
        let bg62 = default_background_pi(SeqMode::Codon, &gc_mito);
        let mat62 = build_telescoping_codon_matrix(0.2, 0.8, &bg62, &gc_mito);
        for c1 in 0..62 {
            let rsum: f64 = mat62[c1 * 62..(c1 + 1) * 62].iter().sum();
            assert!((rsum - 1.0).abs() < 1e-13, "62-codon row sum = {}", rsum);
        }

        let ledger = analyze_unaligned_cohort(&raws, None);
        assert_eq!(ledger.mode, SeqMode::Codon);
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert!(
            comp.frameshifts_repaired.is_empty(),
            "IUPAC or mitochondrial TGA codons must NOT trigger bogus frameshifts! got {:?}",
            comp.frameshifts_repaired
        );
        assert_eq!(comp.num_global_fine_cols, 64);

        // Verify 100% verbatim lossless preservation of IUPAC `AAY`, `AGR`, `TAN` and `TGA`!
        for (orig, (_, aln)) in raws.iter().zip(comp.aligned_fasta.iter()) {
            let stripped: Vec<u8> = aln.bytes().filter(|&b| b != b'-').collect();
            assert_eq!(orig.raw_bytes, stripped, "Verbatim IUPAC/TGA round-trip failed!");
        }
    }

    #[test]
    fn test_corridor_exact_kraft_and_full_grid_equivalence() {
        let gc = GeneticCode::standard();
        let bg = default_background_pi(SeqMode::Dna, &gc);
        let tables = get_global_regime_tables(SeqMode::Dna, &gc);
        let reg_idx = 0usize;
        let reg = tables.regimes[reg_idx];
        let cop_mat = &tables.copulas[reg_idx];
        let ln_r_base = &tables.ln_r_bases[reg_idx];

        let raw_x = RawSeq {
            id: "X".into(),
            raw_bytes: b"ACG".to_vec(),
        };
        let seq_x = EncodedSeq::from_raw(&raw_x, SeqMode::Dna, &gc);
        let px = PreparedSeq::new(seq_x.clone(), &gc);
        let prof_x = SingleSeqNullProfile::compute(&seq_x.tokens, 4, &bg);
        let cop_coarse =
            build_copula_ratio_matrix(SeqMode::Dna, coarse_regime_for(SeqMode::Dna, reg), &bg, &gc);
        let local_coarse = precompute_local_coarse_tilts(&seq_x, &cop_coarse, 4);

        // 1. CorridorBounds::full must agree with run_forward_backward_regime to <= 1e-12
        for y_bytes in [b"".as_slice(), b"A", b"ACG", b"ATGCG", b"TTTTTTT"] {
            let raw_y = RawSeq {
                id: "Y".into(),
                raw_bytes: y_bytes.to_vec(),
            };
            let seq_y = EncodedSeq::from_raw(&raw_y, SeqMode::Dna, &gc);
            let py = PreparedSeq::new(seq_y.clone(), &gc);
            let prof_y = SingleSeqNullProfile::compute(&seq_y.tokens, 4, &bg);
            let full_corr = CorridorBounds::full(seq_x.len(), seq_y.len());

            if !seq_y.is_empty() {
                let p_full = compute_ln_path_partition(seq_x.len(), seq_y.len(), reg, 0.8);
                let p_corr = compute_ln_path_partition_corridor(
                    seq_x.len(),
                    seq_y.len(),
                    &full_corr,
                    reg,
                    0.8,
                );
                assert!(
                    (p_full - p_corr).abs() < 1e-12,
                    "Full partition mismatch for ly={}: {} vs {}",
                    seq_y.len(),
                    p_full,
                    p_corr
                );
            }

            let fb_dense = run_forward_backward_regime(
                &seq_x,
                &seq_y,
                &prof_x,
                &prof_y,
                &local_coarse,
                cop_mat,
                &gc,
                reg,
                0.8,
                true,
            );
            let fb_corr = run_forward_backward_regime_corridor(
                &px,
                &py,
                &full_corr,
                px.get_local_coarse(reg_idx, &tables),
                cop_mat,
                ln_r_base,
                None,
                reg,
                0.8,
                true,
            );
            assert!(
                fb_dense.ln_prob_y_given_x == fb_corr.ln_prob_y_given_x
                    || (fb_dense.ln_prob_y_given_x - fb_corr.ln_prob_y_given_x).abs() < 1e-12,
                "CorridorBounds::full log-prob mismatch for Y={}: {} vs {}",
                String::from_utf8_lossy(y_bytes),
                fb_dense.ln_prob_y_given_x,
                fb_corr.ln_prob_y_given_x
            );
            assert_eq!(fb_dense.post_fine.len(), fb_corr.post_fine_banded.len());
            for (k, (&a, &b)) in fb_dense
                .post_fine
                .iter()
                .zip(fb_corr.post_fine_banded.iter())
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 1e-11,
                    "post_fine mismatch at {} for Y={}: {} vs {}",
                    k,
                    String::from_utf8_lossy(y_bytes),
                    a,
                    b
                );
            }
            for (k, (&a, &b)) in fb_dense.post_bx.iter().zip(fb_corr.post_bx.iter()).enumerate() {
                assert!((a - b).abs() < 1e-11, "post_bx mismatch at {}: {} vs {}", k, a, b);
            }
            for (k, (&a, &b)) in fb_dense.post_by.iter().zip(fb_corr.post_by.iter()).enumerate() {
                assert!((a - b).abs() < 1e-11, "post_by mismatch at {}: {} vs {}", k, a, b);
            }
        }

        // 2. Brute-force enumeration over ALL 21,845 DNA strings Y of length 0..=7
        // under fixed Y-independent CorridorBounds::diagonal_band(3, ly, 1)
        let letters = *b"ACGT";
        let mut ln_total_corr = NEG_INF;
        let expected_mass_7 = exact_marginal_mass_up_to_len(seq_x.len(), reg, 0.8, 7);

        for ly in 0..=7usize {
            let num_strs = 1usize << (2 * ly);
            let band = CorridorBounds::diagonal_band(seq_x.len(), ly, 1);
            let mut ln_len_slice_corr = NEG_INF;

            for mask in 0..num_strs {
                let mut bytes = Vec::with_capacity(ly);
                for pos in 0..ly {
                    bytes.push(letters[(mask >> (2 * pos)) & 3]);
                }
                let raw_y = RawSeq {
                    id: "Y".into(),
                    raw_bytes: bytes,
                };
                let seq_y = EncodedSeq::from_raw(&raw_y, SeqMode::Dna, &gc);
                let py = PreparedSeq::new(seq_y, &gc);

                let fb_post = run_forward_backward_regime_corridor(
                    &px,
                    &py,
                    &band,
                    px.get_local_coarse(reg_idx, &tables),
                    cop_mat,
                    ln_r_base,
                    None,
                    reg,
                    0.8,
                    true,
                );
                let fb_fast = run_forward_backward_regime_corridor(
                    &px,
                    &py,
                    &band,
                    px.get_local_coarse(reg_idx, &tables),
                    cop_mat,
                    ln_r_base,
                    None,
                    reg,
                    0.8,
                    false,
                );
                assert!(
                    fb_post.ln_prob_y_given_x == fb_fast.ln_prob_y_given_x
                        || (fb_post.ln_prob_y_given_x - fb_fast.ln_prob_y_given_x).abs() < 1e-13,
                    "2-row rolling corridor Forward diverged for ly={}: {} vs {}",
                    ly,
                    fb_post.ln_prob_y_given_x,
                    fb_fast.ln_prob_y_given_x
                );
                ln_len_slice_corr = logsumexp2(ln_len_slice_corr, fb_post.ln_prob_y_given_x);
                ln_total_corr = logsumexp2(ln_total_corr, fb_post.ln_prob_y_given_x);
            }

            if ly >= 1 {
                let ln_part_corr =
                    compute_ln_path_partition_corridor(seq_x.len(), ly, &band, reg, 0.8);
                let slice_kraft_corr = (ln_len_slice_corr - ln_part_corr).exp();
                assert!(
                    (slice_kraft_corr - 1.0).abs() < 1e-11,
                    "Corridor pointwise Kraft sum for L_Y={} deviated from 1.0: {}",
                    ly,
                    slice_kraft_corr
                );

                let ln_part_full = compute_ln_path_partition(seq_x.len(), ly, reg, 0.8);
                let slice_full_norm = (ln_len_slice_corr - ln_part_full).exp();
                assert!(
                    slice_full_norm <= 1.0 + 1e-11,
                    "Full-partition normalized corridor mass exceeded 1.0 at L_Y={}: {}",
                    ly,
                    slice_full_norm
                );
            }
        }
        assert!(
            ln_total_corr.exp() <= expected_mass_7 + 1e-11,
            "Total corridor mass {} exceeded full mass {}",
            ln_total_corr.exp(),
            expected_mass_7
        );
    }

    #[test]
    fn test_sparse_large_cohort_accuracy_and_contaminant_isolation() {
        // Deterministic PRNG helper for realistic non-repetitive protein generation
        let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
        fn next_u64(s: &mut u64) -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        }
        fn gen_aa_seq(len: usize, s: &mut u64) -> Vec<u8> {
            (0..len)
                .map(|_| AA_CHARS[(next_u64(s) >> 32) as usize % 20])
                .collect()
        }
        fn mutate_aa(base: &[u8], rate_pct: usize, s: &mut u64) -> Vec<u8> {
            base.iter()
                .map(|&aa| {
                    if (next_u64(s) >> 24) as usize % 100 < rate_pct {
                        let cand = AA_CHARS[(next_u64(s) >> 32) as usize % 20];
                        if cand == aa {
                            AA_CHARS[((next_u64(s) >> 16) as usize % 19 + 1) % 20]
                        } else {
                            cand
                        }
                    } else {
                        aa
                    }
                })
                .collect()
        }

        let anc_core = gen_aa_seq(90, &mut seed);
        let clade_a_proto = mutate_aa(&anc_core, 10, &mut seed);
        let clade_b_proto = mutate_aa(&anc_core, 12, &mut seed);

        let mut raw_seqs: Vec<RawSeq> = Vec::with_capacity(36);
        let mut expected_homologs: Vec<String> = Vec::with_capacity(32);

        // 16 Clade A sequences
        for i in 0..16 {
            let id = format!("CladeA_{}", i);
            let bytes = mutate_aa(&clade_a_proto, 6, &mut seed);
            expected_homologs.push(id.clone());
            raw_seqs.push(RawSeq {
                id,
                raw_bytes: bytes,
            });
        }

        // 16 Clade B sequences: full-length, N-fragments, C-fragments, clean interior del, clean interior ins
        let ins_block = gen_aa_seq(6, &mut seed);
        for i in 0..16 {
            let id = format!("CladeB_{}", i);
            let base = mutate_aa(&clade_b_proto, 6, &mut seed);
            let bytes = match i {
                0 | 1 => base[..60].to_vec(),                      // N-terminal fragment (67%)
                2 | 3 => base[30..].to_vec(),                      // C-terminal fragment (67%)
                4 | 5 => {
                    // Clean 6-AA interior deletion
                    let mut v = base[..40].to_vec();
                    v.extend_from_slice(&base[46..]);
                    v
                }
                6 | 7 => {
                    // Clean 6-AA interior insertion
                    let mut v = base[..45].to_vec();
                    v.extend_from_slice(&ins_block);
                    v.extend_from_slice(&base[45..]);
                    v
                }
                _ => base,
            };
            expected_homologs.push(id.clone());
            raw_seqs.push(RawSeq {
                id,
                raw_bytes: bytes,
            });
        }

        // 2 reversed controls (mirror of CladeA_0, and mirror of an independent non-homologous protein)
        let mut rev_a = raw_seqs[0].raw_bytes.clone();
        rev_a.reverse();
        raw_seqs.push(RawSeq {
            id: "Control_RevA".into(),
            raw_bytes: rev_a,
        });
        let mut rev_indep = gen_aa_seq(90, &mut seed);
        rev_indep.reverse();
        raw_seqs.push(RawSeq {
            id: "Control_RevIndep".into(),
            raw_bytes: rev_indep,
        });

        // 2 completely unrelated non-homologous proteins
        raw_seqs.push(RawSeq {
            id: "Control_Unrel1".into(),
            raw_bytes: gen_aa_seq(88, &mut seed),
        });
        raw_seqs.push(RawSeq {
            id: "Control_Unrel2".into(),
            raw_bytes: gen_aa_seq(92, &mut seed),
        });

        let ledger = analyze_unaligned_cohort(&raw_seqs, Some(SeqMode::Protein));
        assert_eq!(ledger.num_sequences, 36);
        assert_eq!(
            ledger.num_homology_components, 5,
            "Expected exact 5 components (32 homologs + 4 isolated controls), got {}",
            ledger.num_homology_components
        );

        let main_comp = ledger
            .components
            .iter()
            .find(|c| c.sequence_ids.len() == 32)
            .expect("Expected main component of size 32");

        for hid in &expected_homologs {
            assert!(
                main_comp.sequence_ids.contains(hid),
                "Missing homologous sequence {} from main component!",
                hid
            );
        }
        for ctrl_id in [
            "Control_RevA",
            "Control_RevIndep",
            "Control_Unrel1",
            "Control_Unrel2",
        ] {
            assert!(
                !main_comp.sequence_ids.contains(&ctrl_id.to_string()),
                "False merge of control {} into main component!",
                ctrl_id
            );
            let singleton = ledger
                .components
                .iter()
                .find(|c| c.sequence_ids == vec![ctrl_id.to_string()])
                .expect("Control must remain isolated as singleton component");
            assert_eq!(singleton.num_global_fine_cols, 0);
        }

        // Lossless round-trip across ALL components
        let raw_by_id: std::collections::HashMap<&str, &[u8]> = raw_seqs
            .iter()
            .map(|r| (r.id.as_str(), r.raw_bytes.as_slice()))
            .collect();
        for comp in &ledger.components {
            for (id, aln) in &comp.aligned_fasta {
                let stripped: Vec<u8> = aln.bytes().filter(|&b| b != b'-').collect();
                assert_eq!(
                    stripped.as_slice(),
                    raw_by_id[id.as_str()],
                    "Lossless round-trip failed for {}",
                    id
                );
            }
        }

        assert!(
            main_comp.num_global_fine_cols >= 75,
            "Expected full GlobalFine core recovery (>= 75 cols of 90 AA core), got {}",
            main_comp.num_global_fine_cols
        );
        assert!(
            main_comp.mean_core_posterior >= 0.90,
            "Expected high mean_core_posterior >= 0.90, got {}",
            main_comp.mean_core_posterior
        );
    }

    #[test]
    fn test_mechanistic_aa_partition_of_unity_detailed_balance_and_saturation() {
        let aa_idx = |ch: u8| AA_CHARS.iter().position(|&c| c == ch).unwrap();
        let raw_pi = [
            0.12, 0.015, 0.07, 0.08, 0.03, 0.09, 0.02, 0.06, 0.07, 0.10, 0.02, 0.04, 0.05, 0.04,
            0.05, 0.06, 0.05, 0.07, 0.01, 0.025,
        ];
        let s_pi: f64 = raw_pi.iter().sum();
        let pi: Vec<f64> = raw_pi.iter().map(|x| x / s_pi).collect();

        for &t in &[0.0, 0.25, 0.65, 1.20, 200.0] {
            let p = build_mechanistic_aa_matrix(t, &pi);
            for a in 0..20 {
                let row_sum: f64 = p[a * 20..(a + 1) * 20].iter().sum();
                assert!(
                    (row_sum - 1.0).abs() < 1e-13,
                    "Row sum at t={t} row={a} was {row_sum}"
                );
                for b in 0..20 {
                    let db_err = (pi[a] * p[a * 20 + b] - pi[b] * p[b * 20 + a]).abs();
                    assert!(
                        db_err < 1e-13,
                        "Detailed balance err {db_err} at t={t} ({a},{b})"
                    );
                    if t == 0.0 {
                        let target = if a == b { 1.0 } else { 0.0 };
                        assert!((p[a * 20 + b] - target).abs() < 1e-13);
                    }
                    if t >= 200.0 {
                        assert!(
                            (p[a * 20 + b] - pi[b]).abs() < 1e-9,
                            "Saturation err at t={t} ({a},{b}): got {} vs pi {}",
                            p[a * 20 + b],
                            pi[b]
                        );
                    }
                }
            }
        }

        let p_twi = build_mechanistic_aa_matrix(1.20, &pi);
        for &(ca, cb) in &[
            (b'I', b'V'),
            (b'F', b'Y'),
            (b'Y', b'W'),
            (b'K', b'R'),
            (b'D', b'E'),
            (b'N', b'Q'),
        ] {
            let a = aa_idx(ca);
            let b = aa_idx(cb);
            let lo = (p_twi[a * 20 + b] / pi[b]).ln();
            assert!(
                lo > 0.2,
                "Expected twilight conservative log-odds > 0.2 for {}{}, got {lo}",
                ca as char,
                cb as char
            );
        }
        for &(ca, cb) in &[(b'I', b'D'), (b'L', b'K'), (b'W', b'G'), (b'V', b'E')] {
            let a = aa_idx(ca);
            let b = aa_idx(cb);
            let lo = (p_twi[a * 20 + b] / pi[b]).ln();
            assert!(
                lo < -1.0,
                "Expected clash log-odds < -1.0 for {}{}, got {lo}",
                ca as char,
                cb as char
            );
        }
    }

    #[test]
    fn test_cohort_biophysical_dirichlet_column_mdl() {
        let counts_of = |res: &[u8]| -> [f64; 20] {
            let mut c = [0.0f64; 20];
            for &r in res {
                let idx = AA_CHARS.iter().position(|&x| x == r).unwrap();
                c[idx] += 1.0;
            }
            c
        };
        let delta_of = |a: &[u8], b: &[u8]| -> f64 {
            let ca = counts_of(a);
            let cb = counts_of(b);
            let mut cj = [0.0f64; 20];
            for k in 0..20 {
                cj[k] = ca[k] + cb[k];
            }
            column_niche_mixture_ln_prob(SeqMode::Protein, &cj)
                - column_niche_mixture_ln_prob(SeqMode::Protein, &ca)
                - column_niche_mixture_ln_prob(SeqMode::Protein, &cb)
        };

        let d_hyd = delta_of(b"IILIM", b"VVVVM");
        assert!(
            d_hyd > 1.0,
            "Expected hydrophobic twilight delta_col > 1.0, got {d_hyd}"
        );
        let d_arom = delta_of(b"FFYF", b"YYWY");
        assert!(
            d_arom > 1.0,
            "Expected aromatic twilight delta_col > 1.0, got {d_arom}"
        );
        let d_clash = delta_of(b"ILVIM", b"DEKRD");
        assert!(
            d_clash < -4.0,
            "Expected cross-niche clash delta_col < -4.0, got {d_clash}"
        );
    }

    fn build_two_clade_fixture_ledger() -> crate::multiseq::CohortHomologyLedger {
        use crate::multiseq::{
            AnnotatedColumn, CohortHomologyLedger, ColumnScale, HomologyComponentReport,
            HorizonBubbleReport, TreeNodeRecord,
        };
        // Topology: ((A1:0.12,A2:0.18)N0:0.45,(B1:0.22,B2:0.28)N1:0.55)N2;
        let tree_nodes = vec![
            TreeNodeRecord {
                node_id: 0,
                is_leaf: true,
                label: "A1".to_string(),
                left_node_id: None,
                right_node_id: None,
                len_left: 0.0,
                len_right: 0.0,
                local_seq_idx: Some(0),
            },
            TreeNodeRecord {
                node_id: 1,
                is_leaf: true,
                label: "A2".to_string(),
                left_node_id: None,
                right_node_id: None,
                len_left: 0.0,
                len_right: 0.0,
                local_seq_idx: Some(1),
            },
            TreeNodeRecord {
                node_id: 2,
                is_leaf: true,
                label: "B1".to_string(),
                left_node_id: None,
                right_node_id: None,
                len_left: 0.0,
                len_right: 0.0,
                local_seq_idx: Some(2),
            },
            TreeNodeRecord {
                node_id: 3,
                is_leaf: true,
                label: "B2".to_string(),
                left_node_id: None,
                right_node_id: None,
                len_left: 0.0,
                len_right: 0.0,
                local_seq_idx: Some(3),
            },
            TreeNodeRecord {
                node_id: 4,
                is_leaf: false,
                label: "N0".to_string(),
                left_node_id: Some(0),
                right_node_id: Some(1),
                len_left: 0.12,
                len_right: 0.18,
                local_seq_idx: None,
            },
            TreeNodeRecord {
                node_id: 5,
                is_leaf: false,
                label: "N1".to_string(),
                left_node_id: Some(2),
                right_node_id: Some(3),
                len_left: 0.22,
                len_right: 0.28,
                local_seq_idx: None,
            },
            TreeNodeRecord {
                node_id: 6,
                is_leaf: false,
                label: "N2".to_string(),
                left_node_id: Some(4),
                right_node_id: Some(5),
                len_left: 0.45,
                len_right: 0.55,
                local_seq_idx: None,
            },
        ];

        // Columns (total 34):
        //  0..10: GlobalFine (owner=6, all 4 present)
        // 10..12: GlobalFine internal deletion in A2 (owner=6, A1,B1,B2 present)
        // 12..14: CladeLocalFine N0 loop part 1 (owner=4, A1,A2 present)
        // 14..15: CladeLocalFine N0 loop gap in A2 (owner=4, A1 present; Wait: keep occ=1 or make N0 owner=4)
        // 15..18: CladeLocalFine N0 loop part 2 (owner=4, A1,A2 present)
        // 18..24: CladeLocalFine N1 loop (owner=5, B1,B2 present)
        // 24..34: GlobalFine right anchor (owner=6, all 4 present)
        let row_a1 = "ACDEFGHIKLMNPQRSTVWY------ACDEFGHIKL";
        let row_a2 = "ACDEFGHIKL--PQ-STVWY------ACDEFGHIKL";
        let row_b1 = "ACDEFGHIKLMN--------DEFGHIACDEFGHIKL";
        let row_b2 = "ACDEFGHIKLMN--------DEFGHIACDEFGHIKL";
        assert_eq!(row_a1.len(), 36);
        assert_eq!(row_a2.len(), 36);
        assert_eq!(row_b1.len(), 36);
        assert_eq!(row_b2.len(), 36);
        let strip_gaps = |s: &str| s.chars().filter(|&c| c != '-').collect::<String>();

        let mut cols = Vec::with_capacity(36);
        for c in 0..36usize {
            let (scale, owner, occ, p_f, p_b) = if c < 10 {
                (ColumnScale::GlobalFine, 6, 4, 0.99, 0.01)
            } else if c < 12 {
                (ColumnScale::GlobalFine, 6, 3, 0.95, 0.02)
            } else if c < 14 {
                (ColumnScale::CladeLocalFine, 4, 2, 0.90, 0.72)
            } else if c < 15 {
                (ColumnScale::CladeLocalFine, 4, 1, 0.85, 0.75)
            } else if c < 20 {
                (ColumnScale::CladeLocalFine, 4, 2, 0.90, 0.72)
            } else if c < 26 {
                (ColumnScale::CladeLocalFine, 5, 2, 0.88, 0.74)
            } else {
                (ColumnScale::GlobalFine, 6, 4, 0.99, 0.01)
            };
            cols.push(AnnotatedColumn {
                col_index: c,
                scale,
                owner_node_id: owner,
                num_present: occ,
                mean_fine_posterior: p_f,
                coarse_bubble_posterior: p_b,
                coding_posterior: 0.0,
            });
        }

        // Unaligned lengths:
        // A1: 10 + 2 + 8 + 10 = 30 (loop is tokens 12..20, start=12 len=8)
        // A2: 10 + 0 + 7 + 10 = 27 (loop is tokens 10..17, start=10 len=7)
        // B1: 10 + 2 + 6 + 10 = 28 (loop is tokens 12..18, start=12 len=6)
        // B2: 28
        let bubble = HorizonBubbleReport {
            tree_merge_step: 3,
            split_node_id: 6,
            left_node_id: 4,
            right_node_id: 5,
            left_clade_size: 2,
            right_clade_size: 2,
            left_col_span: 8,
            right_col_span: 6,
            left_intervals: vec![(0, 12, 8), (1, 10, 7)],
            right_intervals: vec![(2, 12, 6), (3, 12, 6)],
            dominant_biophys_class: Some("Polar_SerThr".to_string()),
            macro_biophys_gain_nats: 2.34,
            delta_hydropathy: -0.45,
            delta_charge: 0.12,
            delta_gc: None,
            delta_purine: None,
        };

        CohortHomologyLedger {
            mode: SeqMode::Protein,
            mito_tga_trp: false,
            genetic_code_id: 1,
            num_sequences: 4,
            raw_null_cohort_nats: 320.0,
            provenance_cohort_nats: 180.0,
            net_cohort_gain_nats: 140.0,
            num_homology_components: 1,
            components: vec![HomologyComponentReport {
                component_id: 0,
                sequence_ids: vec!["A1".into(), "A2".into(), "B1".into(), "B2".into()],
                newick_tree: "((A1:0.12000,A2:0.18000)N0:0.45000,(B1:0.22000,B2:0.28000)N1:0.55000)N2;".to_string(),
                root_node_id: 6,
                tree_nodes,
                unaligned_seqs: vec![
                    ("A1".into(), strip_gaps(row_a1)),
                    ("A2".into(), strip_gaps(row_a2)),
                    ("B1".into(), strip_gaps(row_b1)),
                    ("B2".into(), strip_gaps(row_b2)),
                ],
                orig_input_seqs: vec![
                    ("A1".into(), strip_gaps(row_a1)),
                    ("A2".into(), strip_gaps(row_a2)),
                    ("B1".into(), strip_gaps(row_b1)),
                    ("B2".into(), strip_gaps(row_b2)),
                ],
                num_columns: 36,
                num_global_fine_cols: 22,
                num_clade_local_cols: 14,
                num_lineage_private_cols: 0,
                mean_core_posterior: 0.985,
                horizon_bubbles: vec![bubble],
                frameshifts_repaired: Vec::new(),
                aligned_fasta: vec![
                    ("A1".into(), row_a1.into()),
                    ("A2".into(), row_a2.into()),
                    ("B1".into(), row_b1.into()),
                    ("B2".into(), row_b2.into()),
                ],
                columns: cols,
            }],
            pairwise_summary: Vec::new(),
        }
    }

    #[test]
    fn test_hnex_hdb_lossless_roundtrip_and_horizon_gap_semantics() {
        use crate::storage::{
            read_hdb_file, read_hnex_file, render_component_matrix, write_hdb_file,
            write_hnex_file, write_hnex_str, HierarchicalArchive,
        };

        let ledger = build_two_clade_fixture_ledger();
        let arch = HierarchicalArchive::from_ledger(&ledger);
        assert!(arch.components[0].blocks.len() < 36);

        let hnex0 = write_hnex_str(&arch);
        assert!(hnex0.contains("FORMAT DATATYPE=PROTEIN GAP=- MISSING=.;"));

        let mat0 = render_component_matrix(&arch.components[0], &arch.seqs, arch.mode, true);
        // Check Clade A deletion emits '-' and Clade A/B horizon emits '.'
        assert_eq!(mat0[0].1, "ACDEFGHIKLMNPQRSTVWY......ACDEFGHIKL");
        assert_eq!(mat0[1].1, "ACDEFGHIKL--PQ-STVWY......ACDEFGHIKL");
        assert_eq!(mat0[2].1, "ACDEFGHIKLMN........DEFGHIACDEFGHIKL");
        assert_eq!(mat0[3].1, "ACDEFGHIKLMN........DEFGHIACDEFGHIKL");

        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let p_hnex1 = tmp_dir.join(format!("squint_test_{pid}_1.hnex"));
        let p_hdb = tmp_dir.join(format!("squint_test_{pid}.hdb"));
        let p_hnex2 = tmp_dir.join(format!("squint_test_{pid}_2.hnex"));

        write_hnex_file(&p_hnex1, &arch).unwrap();
        let arch_from_hnex = read_hnex_file(&p_hnex1).unwrap();
        write_hdb_file(&p_hdb, &arch_from_hnex).unwrap();
        let arch_from_hdb = read_hdb_file(&p_hdb).unwrap();
        let hnex2 = write_hnex_str(&arch_from_hdb);
        write_hnex_file(&p_hnex2, &arch_from_hdb).unwrap();

        let _ = std::fs::remove_file(&p_hnex1);
        let _ = std::fs::remove_file(&p_hdb);
        let _ = std::fs::remove_file(&p_hnex2);

        assert_eq!(hnex0, hnex2, "Lossless .hnex -> .hdb -> .hnex mismatch");
        assert_eq!(arch.seqs.len(), arch_from_hdb.seqs.len());
        assert_eq!(
            arch.components[0].blocks.len(),
            arch_from_hdb.components[0].blocks.len()
        );
        assert_eq!(
            arch.components[0].horizon_bubbles.len(),
            arch_from_hdb.components[0].horizon_bubbles.len()
        );
    }

    #[test]
    fn test_hdb_to_hnex_clade_and_spatial_region_subsetting() {
        use crate::multiseq::ColumnScale;
        use crate::storage::{
            read_hdb_file, render_component_matrix, subset_hdb_file, write_hdb_file,
            write_hnex_file, read_hnex_file, HierarchicalArchive, SubsetSpec,
        };

        let ledger = build_two_clade_fixture_ledger();
        let arch = HierarchicalArchive::from_ledger(&ledger);
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let p_hdb = tmp_dir.join(format!("squint_sub_{pid}.hdb"));
        write_hdb_file(&p_hdb, &arch).unwrap();

        // (a) Clade N0 subsetting: drops B1/B2 & N1 loop, promotes N0 loop to GlobalFine!
        let sub_clade = subset_hdb_file(
            &p_hdb,
            &SubsetSpec {
                clade: Some("N0".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sub_clade.seqs.len(), 2);
        let c0 = &sub_clade.components[0];
        assert_eq!(c0.num_columns, 30); // 36 - 6 N1-only loop cols
        assert_eq!(c0.num_clade_local_cols, 0);
        // Check patristic distance A1-A2 == 0.12 + 0.18 = 0.30
        let root = &c0.tree_nodes[c0.root_node_id];
        assert!(((root.len_left + root.len_right) - 0.30).abs() < 1e-9);
        assert!(c0.blocks.iter().any(|b| b.scale == ColumnScale::GlobalFine));
        let mat_clade = render_component_matrix(c0, &sub_clade.seqs, sub_clade.mode, true);
        assert!(!mat_clade[0].1.contains('.') && !mat_clade[1].1.contains('.'));

        // (b) Taxa subsetting {A1, B1, B2}: N0 contracts away preserving d(A1, root) == 0.12 + 0.45 == 0.57
        let sub_taxa = subset_hdb_file(
            &p_hdb,
            &SubsetSpec {
                taxa: Some(vec!["A1".into(), "B1".into(), "B2".into()]),
                ..Default::default()
            },
        )
        .unwrap();
        let ct = &sub_taxa.components[0];
        let rt = &ct.tree_nodes[ct.root_node_id];
        assert!((rt.len_left - 0.57).abs() < 1e-9, "got {}", rt.len_left);
        assert!((rt.len_right - 0.55).abs() < 1e-9, "got {}", rt.len_right);

        // (c) Spatial --region A1:9-22 bracketing the Horizon Bubble via SQLite indexes!
        let sub_reg = subset_hdb_file(
            &p_hdb,
            &SubsetSpec {
                region: Some(("A1".to_string(), 9, 22)),
                ..Default::default()
            },
        )
        .unwrap();
        let seq_a1 = sub_reg.seqs.iter().find(|s| s.name == "A1").unwrap();
        assert_eq!(seq_a1.orig_offset, 8);
        assert!(seq_a1.seq_len < 30);
        assert_eq!(sub_reg.components[0].horizon_bubbles.len(), 1);
        let p_reg_hnex = tmp_dir.join(format!("squint_reg_{pid}.hnex"));
        let p_reg_hdb = tmp_dir.join(format!("squint_reg_{pid}.hdb"));
        write_hnex_file(&p_reg_hnex, &sub_reg).unwrap();
        let reg_reread = read_hnex_file(&p_reg_hnex).unwrap();
        write_hdb_file(&p_reg_hdb, &reg_reread).unwrap();
        let reg_hdb = read_hdb_file(&p_reg_hdb).unwrap();
        assert_eq!(reg_hdb.seqs[0].orig_offset, seq_a1.orig_offset);
        assert_eq!(reg_hdb.components[0].num_columns, sub_reg.components[0].num_columns);

        let _ = std::fs::remove_file(&p_hdb);
        let _ = std::fs::remove_file(&p_reg_hnex);
        let _ = std::fs::remove_file(&p_reg_hdb);
    }

    #[test]
    fn test_multi_component_and_codon_frameshift_archive_roundtrip() {
        use crate::storage::{
            read_hnex_file, subset_hdb_file, write_hdb_file, write_hnex_file, write_hnex_str,
            HierarchicalArchive, SubsetSpec,
        };

        let fam1_a = "ATGAAGGCCTTCAACTTCAACTTCAACAAGTCCAAGGCCTTCAACGTGAAGACCTACCTGGACTACTACCTGGACTACAAGGACTACCTGGAC";
        let fam1_b = "ATGAAGGCCTTCAACTTCAACTTCAACAAGTCCAAGGCCTTCAAACGTGAAGACCTACCTGGACTACTACCTGGACTACAAGGACTACCTGGAC";
        let fam1_c = "ATGAAGGCCTTCAACTTCAACTTCAACAAGTCCAAGGCCTTCAACGTGAAGACCTACCTGGACTACTACCTGGACTACAAGGACTACCTGGAC";
        let fam2_a = "GGTCCCTGGTGGTACTGCCAGATCAGGATGCACTGGCCCTACTACTGGTGGATCTGCCAGGGTCCCTGGTGGTACTGCCAGATC";
        let fam2_b = "GGTCCCTGGTGGTACTGCCAGATCAGGATGCACTGGCCCTACTACTGGTGGATCTGCCAGGGTCCCTGGTGGTACTGCCAGATC";
        let raw = vec![
            RawSeq { id: "F1_ref1".into(), raw_bytes: fam1_a.as_bytes().to_vec() },
            RawSeq { id: "F1_fs".into(), raw_bytes: fam1_b.as_bytes().to_vec() },
            RawSeq { id: "F1_ref2".into(), raw_bytes: fam1_c.as_bytes().to_vec() },
            RawSeq { id: "F2_ref1".into(), raw_bytes: fam2_a.as_bytes().to_vec() },
            RawSeq { id: "F2_ref2".into(), raw_bytes: fam2_b.as_bytes().to_vec() },
        ];

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Codon));
        assert_eq!(ledger.num_homology_components, 2);

        let arch = HierarchicalArchive::from_ledger(&ledger);
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let p_hdb = tmp_dir.join(format!("squint_multi_{pid}.hdb"));
        let p_hnex = tmp_dir.join(format!("squint_multi_{pid}_c0.hnex"));
        write_hdb_file(&p_hdb, &arch).unwrap();

        let fs_comp_id = arch
            .components
            .iter()
            .position(|c| c.seq_ids.iter().any(|&sid| arch.seqs[sid].name == "F1_fs"))
            .unwrap();
        let sub_c0 = subset_hdb_file(
            &p_hdb,
            &SubsetSpec {
                component_id: Some(fs_comp_id),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sub_c0.components.len(), 1);
        assert_eq!(sub_c0.mode, SeqMode::Codon);
        assert!(!sub_c0.components[0].frameshifts_repaired.is_empty());

        let hnex_c0 = write_hnex_str(&sub_c0);
        assert!(hnex_c0.contains("FORMAT DATATYPE=DNA GAP=- MISSING=.;"));
        write_hnex_file(&p_hnex, &sub_c0).unwrap();
        let reread_c0 = read_hnex_file(&p_hnex).unwrap();
        assert_eq!(
            reread_c0.components[0].frameshifts_repaired.len(),
            sub_c0.components[0].frameshifts_repaired.len()
        );
        assert_eq!(reread_c0.mito_tga_trp, sub_c0.mito_tga_trp);

        let _ = std::fs::remove_file(&p_hdb);
        let _ = std::fs::remove_file(&p_hnex);
    }

    #[test]
    fn test_asymmetric_domain_extension_corridor_recovery() {
        let mut seed: u64 = 0xA571_9900_0001_2345;
        fn next_u64(s: &mut u64) -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        }
        fn gen_aa(len: usize, s: &mut u64) -> Vec<u8> {
            (0..len)
                .map(|_| AA_CHARS[(next_u64(s) >> 32) as usize % 20])
                .collect()
        }
        fn mutate_aa(base: &[u8], rate_pct: usize, s: &mut u64) -> Vec<u8> {
            base.iter()
                .map(|&aa| {
                    if (next_u64(s) >> 24) as usize % 100 < rate_pct {
                        let cand = AA_CHARS[(next_u64(s) >> 32) as usize % 20];
                        if cand == aa {
                            AA_CHARS[((next_u64(s) >> 16) as usize % 19 + 1) % 20]
                        } else {
                            cand
                        }
                    } else {
                        aa
                    }
                })
                .collect()
        }

        let core = gen_aa(85, &mut seed);
        let flank_n1 = gen_aa(300, &mut seed);
        let flank_c1 = gen_aa(280, &mut seed);
        let flank_n2 = gen_aa(290, &mut seed);
        let flank_c2 = gen_aa(270, &mut seed);

        // Include a 2-aa insertion right before the first exact 4-mer anchor inside the core!
        let mut s2 = flank_n1;
        let core2 = mutate_aa(&core, 10, &mut seed);
        s2.extend_from_slice(&core2[..2]);
        s2.extend_from_slice(b"PG");
        s2.extend_from_slice(&core2[2..]);
        s2.extend_from_slice(&flank_c1);

        let mut s3 = flank_n2;
        s3.extend_from_slice(&mutate_aa(&core, 10, &mut seed));
        s3.extend_from_slice(&flank_c2);

        let raw = vec![
            RawSeq {
                id: "Short_Domain".into(),
                raw_bytes: core,
            },
            RawSeq {
                id: "Long_Ext_A".into(),
                raw_bytes: s2,
            },
            RawSeq {
                id: "Long_Ext_B".into(),
                raw_bytes: s3,
            },
        ];

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Protein));
        assert_eq!(
            ledger.num_homology_components, 1,
            "Asymmetric domain-extension homologs should unite into 1 component"
        );
        let comp = &ledger.components[0];
        assert!(
            comp.num_global_fine_cols >= 70,
            "Expected >= 70 GlobalFine core columns across asymmetric extensions, got {}",
            comp.num_global_fine_cols
        );
    }

    #[test]
    fn test_progressive_merge_rare_leaf_indels_preserve_core_and_bubbles() {
        let mut seed: u64 = 0x51A7_BEEF_9988_7766;
        fn next_u64(s: &mut u64) -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        }
        fn mutate_aa(base: &[u8], rate_pct: usize, s: &mut u64) -> Vec<u8> {
            base.iter()
                .map(|&aa| {
                    if (next_u64(s) >> 24) as usize % 100 < rate_pct {
                        let cand = AA_CHARS[(next_u64(s) >> 32) as usize % 20];
                        if cand == aa {
                            AA_CHARS[((next_u64(s) >> 16) as usize % 19 + 1) % 20]
                        } else {
                            cand
                        }
                    } else {
                        aa
                    }
                })
                .collect()
        }

        let n_core = b"MKTWCGHCKALAPEYAKAAGKLKAEGSEIRLAKVDATEESDLAQQY";
        let c_core = b"FVTGYHPTILFFKNGELNRPVKYGQRSVDALIGFIKNHQGLPAVCW";
        let loop_a = b"DDSSNNDDSSTTDDSSEENNDDSQ"; // 24 aa Acidic/Polar
        let loop_b = b"GGEEDDPPGGEEDDPPGGE"; // 19 aa Acidic/Special

        let mut raw = Vec::new();
        for k in 0..4usize {
            let mut nc = mutate_aa(n_core, 4, &mut seed);
            // Scattered single-leaf private insertion near core middle on leaf A1
            if k == 1 {
                nc.insert(20, b'Q');
            } else if k == 2 {
                nc.insert(34, b'S');
            }
            let la = mutate_aa(loop_a, 4, &mut seed);
            let mut cc = mutate_aa(c_core, 4, &mut seed);
            if k == 3 {
                cc.insert(15, b'A');
            }
            let mut seq = Vec::new();
            seq.extend_from_slice(&nc);
            seq.extend_from_slice(&la);
            seq.extend_from_slice(&cc);
            raw.push(RawSeq {
                id: format!("CladeA_{k}"),
                raw_bytes: seq,
            });
        }
        for k in 0..4usize {
            let mut nc = mutate_aa(n_core, 6, &mut seed);
            // Nearby single-leaf private insertion in CladeB leaf B1 at core pos 21
            if k == 1 {
                nc.insert(21, b'N');
            } else if k == 0 {
                nc.insert(10, b'T');
            }
            let lb = mutate_aa(loop_b, 4, &mut seed);
            let mut cc = mutate_aa(c_core, 6, &mut seed);
            if k == 2 {
                cc.insert(16, b'G');
            }
            let mut seq = Vec::new();
            seq.extend_from_slice(&nc);
            seq.extend_from_slice(&lb);
            seq.extend_from_slice(&cc);
            raw.push(RawSeq {
                id: format!("CladeB_{k}"),
                raw_bytes: seq,
            });
        }

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Protein));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert!(
            comp.num_global_fine_cols >= 84,
            "Rare leaf indels must not collapse GlobalFine core blocks! got {} (clade_local={})",
            comp.num_global_fine_cols,
            comp.num_clade_local_cols
        );
        assert!(
            !comp.horizon_bubbles.is_empty(),
            "Genuine clade-wide disordered loop must still emit a HorizonBubbleReport!"
        );
    }

    #[test]
    fn test_stealth_div3_frameshift_with_terminal_extensions() {
        let gc = GeneticCode::standard();
        let mut seed: u64 = 0xC0D0_F51F_0000_0042;
        fn next_u64(s: &mut u64) -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        }

        // Stop-free codon pool (only A/C/G or C/G/T safe codons so +1/-1 shifted frame has 0 stop codons)
        let domain_codons = [
            "ATG", "AAG", "GAC", "GCC", "GAG", "CAG", "AAC", "ACC", "AGG", "GGC", "ATC", "CTG",
            "GTG", "TTC", "TAC", "TCC",
        ];
        let ext_codons = ["AAG", "GAC", "GCC", "GAG", "CAG", "AAC", "ACC", "GGC", "CTG", "GTG"];
        let mut anc_codons = Vec::with_capacity(90);
        for c in 0..90 {
            if (30..45).contains(&c) {
                // Inside compensated frameshift block, use strictly stop-free {A,C,G} codons
                let acg_only = ["AAG", "GAC", "GCC", "GAG", "CAG", "AAC", "ACC", "GGC"];
                let idx = (next_u64(&mut seed) >> 32) as usize % acg_only.len();
                anc_codons.push(acg_only[idx]);
            } else {
                let idx = (next_u64(&mut seed) >> 32) as usize % domain_codons.len();
                anc_codons.push(domain_codons[idx]);
            }
        }
        let mut ext_nt = String::new();
        for _ in 0..150 {
            let idx = (next_u64(&mut seed) >> 32) as usize % ext_codons.len();
            ext_nt.push_str(ext_codons[idx]);
        }

        // Build Seq1, Seq2 (90 codons clean), Seq3 (240 codons clean w/ C-term extension),
        // Seq4 (240 codons w/ +1 at codon 30 and -1 at codon 45 -> nt_len % 3 == 0, 0 stops!)
        let nt_dom: String = anc_codons.concat();
        let mut nt_dom_syn = anc_codons.clone();
        // Minor synonymous tweak on Seq2 so it isn't identical bytes
        nt_dom_syn[5] = "AAA";

        let mut nt_fs = String::new();
        for (c, &cod) in anc_codons.iter().enumerate() {
            if c == 30 {
                nt_fs.push('C'); // +1 insertion
            }
            if c == 45 {
                nt_fs.push_str(&cod[1..]); // -1 deletion -> restores mod-3 parity!
            } else {
                nt_fs.push_str(cod);
            }
        }
        nt_fs.push_str(&ext_nt);
        assert_eq!(nt_fs.len() % 3, 0);

        let enc_fs = EncodedSeq::from_raw(
            &RawSeq {
                id: "Seq4_stealth_fs".into(),
                raw_bytes: nt_fs.as_bytes().to_vec(),
            },
            SeqMode::Codon,
            &gc,
        );
        assert!(
            !enc_fs.has_unambiguous_internal_stop,
            "Stealth frameshift fixture should have zero internal stop codons"
        );

        let mut nt_s3 = nt_dom.clone();
        nt_s3.push_str(&ext_nt);

        let raw = vec![
            RawSeq {
                id: "Seq1_clean".into(),
                raw_bytes: nt_dom.into_bytes(),
            },
            RawSeq {
                id: "Seq2_clean".into(),
                raw_bytes: nt_dom_syn.concat().into_bytes(),
            },
            RawSeq {
                id: "Seq3_clean_ext".into(),
                raw_bytes: nt_s3.into_bytes(),
            },
            RawSeq {
                id: "Seq4_stealth_fs".into(),
                raw_bytes: nt_fs.into_bytes(),
            },
        ];

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Codon));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        let fs_seq4: Vec<_> = comp
            .frameshifts_repaired
            .iter()
            .filter(|ev| ev.seq_id == "Seq4_stealth_fs")
            .collect();
        assert!(
            fs_seq4.len() >= 2,
            "Expected compensated +1/-1 stealth frameshift repair on Seq4_stealth_fs, got {:?}",
            comp.frameshifts_repaired
        );
        for clean_id in ["Seq1_clean", "Seq2_clean", "Seq3_clean_ext"] {
            assert!(
                !comp
                    .frameshifts_repaired
                    .iter()
                    .any(|ev| ev.seq_id == clean_id),
                "False frameshift repair triggered on clean sequence {}!",
                clean_id
            );
        }
    }

    #[test]
    fn test_bionj_fragment_rescue_and_topology_free_refinement() {
        use crate::multiseq::ColumnScale;
        use crate::storage::{
            read_hdb_file, read_hnex_file, render_component_matrix, subset_hdb_file,
            write_hdb_file, write_hnex_file, write_hnex_str, HierarchicalArchive, SubsetSpec,
        };

        let mut seed: u64 = 0xB10A_7090_F4A6_0021;
        fn next_u64(s: &mut u64) -> u64 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *s
        }
        fn gen_aa(len: usize, s: &mut u64) -> Vec<u8> {
            (0..len)
                .map(|_| AA_CHARS[(next_u64(s) >> 32) as usize % 20])
                .collect()
        }
        fn mutate_aa(base: &[u8], rate_pct: usize, s: &mut u64) -> Vec<u8> {
            base.iter()
                .map(|&aa| {
                    if (next_u64(s) >> 24) as usize % 100 < rate_pct {
                        let cand = AA_CHARS[(next_u64(s) >> 32) as usize % 20];
                        if cand == aa {
                            AA_CHARS[((next_u64(s) >> 16) as usize % 19 + 1) % 20]
                        } else {
                            cand
                        }
                    } else {
                        aa
                    }
                })
                .collect()
        }

        // 135 aa conserved structural ancestor + N/C flanks
        let anc_core = gen_aa(135, &mut seed);
        let fam_a_core = mutate_aa(&anc_core, 10, &mut seed);
        let fam_b_core = mutate_aa(&anc_core, 30, &mut seed);
        let flank_n = gen_aa(30, &mut seed);
        let flank_c = gen_aa(30, &mut seed);

        // Domain-truncated ~35% central fragment of Family A (`anc_core` slice ~48 aa vs ~195 aa full)
        let frag_a = mutate_aa(&fam_a_core[42..90], 8, &mut seed);

        let make_full = |core: &[u8], s: &mut u64| -> Vec<u8> {
            let mut out = mutate_aa(&flank_n, 15, s);
            out.extend_from_slice(core);
            out.extend_from_slice(&mutate_aa(&flank_c, 15, s));
            out
        };

        // Negative control: unrelated synthetic reversed/permuted non-homolog
        let mut rev_seq = gen_aa(140, &mut seed);
        rev_seq.reverse();

        let raw = vec![
            RawSeq { id: "A1".into(), raw_bytes: make_full(&mutate_aa(&fam_a_core, 8, &mut seed), &mut seed) },
            RawSeq { id: "A2".into(), raw_bytes: make_full(&mutate_aa(&fam_a_core, 10, &mut seed), &mut seed) },
            RawSeq { id: "A3".into(), raw_bytes: make_full(&mutate_aa(&fam_a_core, 12, &mut seed), &mut seed) },
            RawSeq { id: "A_frag".into(), raw_bytes: frag_a },
            RawSeq { id: "B1".into(), raw_bytes: make_full(&mutate_aa(&fam_b_core, 10, &mut seed), &mut seed) },
            RawSeq { id: "B2".into(), raw_bytes: make_full(&mutate_aa(&fam_b_core, 12, &mut seed), &mut seed) },
            RawSeq { id: "REV_CTRL".into(), raw_bytes: rev_seq },
        ];

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Protein));
        assert_eq!(
            ledger.num_homology_components, 2,
            "Expected REV_CTRL isolated and all 6 homologs (including 35% A_frag) unified"
        );

        let hom_comp = ledger
            .components
            .iter()
            .find(|c| c.sequence_ids.len() == 6)
            .expect("Expected 6-sequence homologous component");
        let rev_comp = ledger
            .components
            .iter()
            .find(|c| c.sequence_ids.len() == 1)
            .expect("Expected singleton REV_CTRL component");
        assert_eq!(rev_comp.sequence_ids[0], "REV_CTRL");
        assert!(
            hom_comp.num_global_fine_cols >= 100,
            "Expected >= 100 GlobalFine columns across full core, got {}",
            hom_comp.num_global_fine_cols
        );

        // Specifically verify `A_frag` participates directly in GlobalFine columns with the other 5 homologs
        let frag_row_idx = hom_comp
            .aligned_fasta
            .iter()
            .position(|(id, _)| id == "A_frag")
            .unwrap();
        let frag_bytes = hom_comp.aligned_fasta[frag_row_idx].1.as_bytes();
        let frag_global_fine_cols = hom_comp
            .columns
            .iter()
            .filter(|col| {
                col.scale == ColumnScale::GlobalFine
                    && col.num_present >= 6
                    && frag_bytes[col.col_index] != b'-'
            })
            .count();
        assert!(
            frag_global_fine_cols >= 35,
            "Expected >= 35 6-way GlobalFine columns containing A_frag, got {}",
            frag_global_fine_cols
        );

        // Verify .hnex <-> .hdb round-trip & subsetting preserve exact LCA invariants on refined core
        let arch = HierarchicalArchive::from_ledger(&ledger);
        let hnex0 = write_hnex_str(&arch);
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let p_hnex = tmp_dir.join(format!("squint_p2_{pid}.hnex"));
        let p_hdb = tmp_dir.join(format!("squint_p2_{pid}.hdb"));

        write_hnex_file(&p_hnex, &arch).unwrap();
        let arch_reread = read_hnex_file(&p_hnex).unwrap();
        write_hdb_file(&p_hdb, &arch_reread).unwrap();
        let arch_hdb = read_hdb_file(&p_hdb).unwrap();
        assert_eq!(hnex0, write_hnex_str(&arch_hdb));

        let sub = subset_hdb_file(
            &p_hdb,
            &SubsetSpec {
                taxa: Some(vec!["A_frag".into(), "A1".into(), "B1".into()]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sub.components.len(), 1);
        let mat = render_component_matrix(&sub.components[0], &sub.seqs, sub.mode, true);
        assert_eq!(mat.len(), 3);
        for (name, row) in mat {
            let clean: String = row.chars().filter(|&c| c != '-' && c != '.').collect();
            let orig = raw.iter().find(|r| r.id == name).unwrap();
            assert_eq!(clean.as_bytes(), orig.raw_bytes.as_slice());
        }

        let _ = std::fs::remove_file(&p_hnex);
        let _ = std::fs::remove_file(&p_hdb);
    }

    #[test]
    fn test_linear_corridor_matches_logspace_across_modes_and_lengths() {
        let gc = GeneticCode::standard();
        let mut seed: u64 = 0x1122_3344_5566_7788;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let nt_chars = *b"ACGT";
        let mut sense_codons: Vec<[u8; 3]> = Vec::new();
        for &a in &nt_chars {
            for &b in &nt_chars {
                for &c in &nt_chars {
                    let tri = [a, b, c];
                    if tri != *b"TAA" && tri != *b"TAG" && tri != *b"TGA" {
                        sense_codons.push(tri);
                    }
                }
            }
        }

        for (mode, len_x, len_y, reg_idx, pml, mutate_pct) in [
            (SeqMode::Dna, 220usize, 240usize, 1usize, 0.8f64, 0usize),
            (SeqMode::Dna, 260usize, 250usize, 4usize, 350.0f64, 25usize),
            (SeqMode::Protein, 650usize, 635usize, 2usize, 350.0f64, 0usize),
            (SeqMode::Protein, 420usize, 440usize, 5usize, 0.8f64, 30usize),
            (SeqMode::Codon, 180usize, 185usize, 1usize, 350.0f64, 0usize),
            (SeqMode::Codon, 160usize, 150usize, 7usize, 0.8f64, 35usize),
        ] {
            let (raw_x_bytes, raw_y_bytes) = match mode {
                SeqMode::Dna | SeqMode::Hybrid => {
                    let x: Vec<u8> = (0..len_x)
                        .map(|_| nt_chars[(next_u64() >> 32) as usize % 4])
                        .collect();
                    let mut y: Vec<u8> = (0..len_y)
                        .map(|k| {
                            let base = x[k.min(len_x - 1)];
                            if (next_u64() >> 24) as usize % 100 < mutate_pct {
                                nt_chars[(next_u64() >> 32) as usize % 4]
                            } else {
                                base
                            }
                        })
                        .collect();
                    if mutate_pct == 0 && len_y > len_x {
                        for k in len_x..len_y {
                            y[k] = nt_chars[(next_u64() >> 32) as usize % 4];
                        }
                    }
                    (x, y)
                }
                SeqMode::Protein => {
                    let x: Vec<u8> = (0..len_x)
                        .map(|_| AA_CHARS[(next_u64() >> 32) as usize % 20])
                        .collect();
                    let y: Vec<u8> = (0..len_y)
                        .map(|k| {
                            if k < len_x && (next_u64() >> 24) as usize % 100 >= mutate_pct {
                                x[k]
                            } else {
                                AA_CHARS[(next_u64() >> 32) as usize % 20]
                            }
                        })
                        .collect();
                    (x, y)
                }
                SeqMode::Codon => {
                    let cx: Vec<[u8; 3]> = (0..len_x)
                        .map(|_| sense_codons[(next_u64() >> 32) as usize % sense_codons.len()])
                        .collect();
                    let cy: Vec<[u8; 3]> = (0..len_y)
                        .map(|k| {
                            if k < len_x && (next_u64() >> 24) as usize % 100 >= mutate_pct {
                                cx[k]
                            } else {
                                sense_codons[(next_u64() >> 32) as usize % sense_codons.len()]
                            }
                        })
                        .collect();
                    (cx.concat(), cy.concat())
                }
            };

            let seq_x = EncodedSeq::from_raw(
                &RawSeq {
                    id: "X".into(),
                    raw_bytes: raw_x_bytes,
                },
                mode,
                &gc,
            );
            let seq_y = EncodedSeq::from_raw(
                &RawSeq {
                    id: "Y".into(),
                    raw_bytes: raw_y_bytes,
                },
                mode,
                &gc,
            );
            let bg = default_background_pi(mode, &gc);
            let prof_x = SingleSeqNullProfile::compute(&seq_x.tokens, seq_x.alphabet_size(), &bg);
            let prof_y = SingleSeqNullProfile::compute(&seq_y.tokens, seq_y.alphabet_size(), &bg);
            let px = PreparedSeq::new(seq_x.clone(), &gc);
            let py = PreparedSeq::new(seq_y.clone(), &gc);
            let tables = get_global_regime_tables(mode, &gc);
            let reg = tables.regimes[reg_idx];
            let full_corr = CorridorBounds::full(seq_x.len(), seq_y.len());

            let p_part = compute_ln_path_partition(seq_x.len(), seq_y.len(), reg, pml);
            let p_part_corr = compute_ln_path_partition_corridor(
                seq_x.len(),
                seq_y.len(),
                &full_corr,
                reg,
                pml,
            );
            assert!(
                (p_part - p_part_corr).abs() < 1e-10,
                "Path partition mismatch for {:?} ({}, {}): {} vs {}",
                mode,
                len_x,
                len_y,
                p_part,
                p_part_corr
            );

            let fb_dense = run_forward_backward_regime(
                &seq_x,
                &seq_y,
                &prof_x,
                &prof_y,
                px.get_local_coarse(reg_idx, &tables),
                &tables.copulas[reg_idx],
                &gc,
                reg,
                pml,
                true,
            );
            let fb_corr = run_forward_backward_regime_corridor(
                &px,
                &py,
                &full_corr,
                px.get_local_coarse(reg_idx, &tables),
                &tables.copulas[reg_idx],
                &tables.ln_r_bases[reg_idx],
                None,
                reg,
                pml,
                true,
            );
            let fb_corr_fast = run_forward_backward_regime_corridor(
                &px,
                &py,
                &full_corr,
                px.get_local_coarse(reg_idx, &tables),
                &tables.copulas[reg_idx],
                &tables.ln_r_bases[reg_idx],
                None,
                reg,
                pml,
                false,
            );

            assert!(
                (fb_dense.ln_prob_y_given_x - fb_corr.ln_prob_y_given_x).abs() < 1e-9,
                "Corridor FB log-prob mismatch for {:?} ({}, {}, pml={}): {} vs {}",
                mode,
                len_x,
                len_y,
                pml,
                fb_dense.ln_prob_y_given_x,
                fb_corr.ln_prob_y_given_x
            );
            assert!(
                (fb_corr.ln_prob_y_given_x - fb_corr_fast.ln_prob_y_given_x).abs() < 1e-12,
                "Fast vs full linear corridor log-prob mismatch for {:?}: {} vs {}",
                mode,
                fb_corr.ln_prob_y_given_x,
                fb_corr_fast.ln_prob_y_given_x
            );

            let max_fine_diff = fb_dense
                .post_fine
                .iter()
                .zip(fb_corr.post_fine_banded.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_fine_diff < 1e-9,
                "post_fine max diff {} exceeded 1e-9 for {:?}",
                max_fine_diff,
                mode
            );
            let max_bx_diff = fb_dense
                .post_bx
                .iter()
                .zip(fb_corr.post_bx.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_bx_diff < 1e-9,
                "post_bx max diff {} exceeded 1e-9 for {:?}",
                max_bx_diff,
                mode
            );
            let max_by_diff = fb_dense
                .post_by
                .iter()
                .zip(fb_corr.post_by.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_by_diff < 1e-9,
                "post_by max diff {} exceeded 1e-9 for {:?}",
                max_by_diff,
                mode
            );
        }
    }

    #[test]
    fn test_ambiguous_iupac_and_nnn_marginalization_kraft_and_alignment() {
        let gc = GeneticCode::standard();
        let mut seed: u64 = 0x9988_7766_5544_3322;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        // 1. Dense vs corridor < 1e-10 parity under IUPAC ambiguities in Dna, Protein, and Codon
        let nt_exact = *b"ACGT";
        let nt_iupac = *b"NRYW";
        let aa_iupac = *b"XBZJ";
        let mut sense_codons: Vec<[u8; 3]> = Vec::new();
        for &a in &nt_exact {
            for &b in &nt_exact {
                for &c in &nt_exact {
                    let tri = [a, b, c];
                    if tri != *b"TAA" && tri != *b"TAG" && tri != *b"TGA" {
                        sense_codons.push(tri);
                    }
                }
            }
        }
        let codon_iupac: [[u8; 3]; 4] = [*b"NNN", *b"GGN", *b"GNN", *b"AYR"];

        let dna_x: Vec<u8> = (0..75)
            .map(|k| {
                if k % 11 == 3 {
                    nt_iupac[(next_u64() >> 32) as usize % nt_iupac.len()]
                } else {
                    nt_exact[(next_u64() >> 32) as usize % 4]
                }
            })
            .collect();
        let mut dna_y = dna_x.clone();
        for k in (5..70).step_by(9) {
            dna_y[k] = if k % 2 == 0 { b'N' } else { nt_exact[(next_u64() >> 32) as usize % 4] };
        }

        let prot_x: Vec<u8> = (0..60)
            .map(|k| {
                if k % 10 == 2 {
                    aa_iupac[(next_u64() >> 32) as usize % aa_iupac.len()]
                } else {
                    AA_CHARS[(next_u64() >> 32) as usize % 20]
                }
            })
            .collect();
        let mut prot_y = prot_x.clone();
        for k in (4..56).step_by(8) {
            prot_y[k] = if k % 16 == 4 { b'X' } else { AA_CHARS[(next_u64() >> 32) as usize % 20] };
        }

        let cod_x: Vec<u8> = (0..50)
            .flat_map(|k| {
                if k % 9 == 4 {
                    codon_iupac[(next_u64() >> 32) as usize % codon_iupac.len()]
                } else {
                    sense_codons[(next_u64() >> 32) as usize % sense_codons.len()]
                }
            })
            .collect();
        let mut cod_y = cod_x.clone();
        for k in [12usize, 13, 14, 30, 31] {
            let tri = codon_iupac[k % codon_iupac.len()];
            cod_y[k * 3..k * 3 + 3].copy_from_slice(&tri);
        }

        for (mode, rx, ry, reg_idx, pml) in [
            (SeqMode::Dna, dna_x, dna_y, 2usize, 180.0f64),
            (SeqMode::Protein, prot_x, prot_y, 3usize, 240.0f64),
            (SeqMode::Codon, cod_x, cod_y, 2usize, 200.0f64),
        ] {
            let seq_x = EncodedSeq::from_raw(&RawSeq { id: "AX".into(), raw_bytes: rx }, mode, &gc);
            let seq_y = EncodedSeq::from_raw(&RawSeq { id: "AY".into(), raw_bytes: ry }, mode, &gc);
            let px = PreparedSeq::new(seq_x.clone(), &gc);
            let py = PreparedSeq::new(seq_y.clone(), &gc);
            let tables = get_global_regime_tables(mode, &gc);
            let reg = tables.regimes[reg_idx];
            let full_corr = CorridorBounds::full(seq_x.len(), seq_y.len());

            let fb_dense = run_forward_backward_regime(
                &seq_x,
                &seq_y,
                &px.prof,
                &py.prof,
                px.get_local_coarse(reg_idx, &tables),
                &tables.copulas[reg_idx],
                &gc,
                reg,
                pml,
                true,
            );
            let fb_corr = run_forward_backward_regime_corridor(
                &px,
                &py,
                &full_corr,
                px.get_local_coarse(reg_idx, &tables),
                &tables.copulas[reg_idx],
                &tables.ln_r_bases[reg_idx],
                None,
                reg,
                pml,
                true,
            );

            assert!(
                (fb_dense.ln_prob_y_given_x - fb_corr.ln_prob_y_given_x).abs() < 1e-10,
                "IUPAC dense vs corridor log-prob mismatch for {:?}: {} vs {}",
                mode,
                fb_dense.ln_prob_y_given_x,
                fb_corr.ln_prob_y_given_x
            );
            let max_fine_diff = fb_dense
                .post_fine
                .iter()
                .zip(fb_corr.post_fine_banded.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_fine_diff < 1e-10,
                "IUPAC post_fine diff {} exceeded 1e-10 for {:?}",
                max_fine_diff,
                mode
            );
            let max_bx_diff = fb_dense
                .post_bx
                .iter()
                .zip(fb_corr.post_bx.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_bx_diff < 1e-10,
                "IUPAC post_bx diff {} exceeded 1e-10 for {:?}",
                max_bx_diff,
                mode
            );
            let max_by_diff = fb_dense
                .post_by
                .iter()
                .zip(fb_corr.post_by.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_by_diff < 1e-10,
                "IUPAC post_by diff {} exceeded 1e-10 for {:?}",
                max_by_diff,
                mode
            );
        }

        // 2. All-wildcard sequences yield zero SingleSeqNullProfile ln_m0 and <= 1e-9 MDL homology gain
        for (mode, wild_bytes) in [
            (SeqMode::Dna, vec![b'N'; 60]),
            (SeqMode::Protein, vec![b'X'; 60]),
            (SeqMode::Codon, b"NNN".repeat(60)),
        ] {
            let wild_seq =
                EncodedSeq::from_raw(&RawSeq { id: "WILD".into(), raw_bytes: wild_bytes }, mode, &gc);
            let bg = default_background_pi(mode, &gc);
            let prof = SingleSeqNullProfile::compute_with_masks(
                &wild_seq.tokens,
                &wild_seq.ambig_masks,
                wild_seq.alphabet_size(),
                &bg,
            );
            assert!(
                prof.payload_nats.abs() < 1e-12
                    && prof.site_ln_m0.iter().all(|&v| v.abs() < 1e-12),
                "Expected all-wildcard payload_nats == 0 for {:?}, got {}",
                mode,
                prof.payload_nats
            );
            if mode == SeqMode::Codon {
                let real_cods: Vec<u8> = (0..60)
                    .flat_map(|_| sense_codons[(next_u64() >> 32) as usize % sense_codons.len()])
                    .collect();
                let real_seq =
                    EncodedSeq::from_raw(&RawSeq { id: "REAL".into(), raw_bytes: real_cods }, mode, &gc);
                let pair = evaluate_pair_homology(&real_seq, &wild_seq, &gc, false);
                assert!(
                    pair.mdl_gain_nats <= 1e-9,
                    "Expected real vs all-NNN gain <= 1e-9, got {}",
                    pair.mdl_gain_nats
                );
            }
        }

        // 3. 6-sequence homologous coding cohort with internal 15-codon & 3'-terminal 40-codon NNN spans
        let anc: Vec<[u8; 3]> = (0..120)
            .map(|_| sense_codons[(next_u64() >> 32) as usize % sense_codons.len()])
            .collect();
        let mut make_child = |pct: usize| -> Vec<u8> {
            anc.iter()
                .flat_map(|&c| {
                    if (next_u64() >> 24) as usize % 100 < pct {
                        sense_codons[(next_u64() >> 32) as usize % sense_codons.len()]
                    } else {
                        c
                    }
                })
                .collect()
        };
        let s0 = make_child(8);
        let s1 = make_child(9);
        let mut s2 = make_child(10);
        let mut s3 = make_child(10);
        let mut s4 = make_child(11);
        let mut s5 = make_child(11);
        for k in 40..55 {
            s2[k * 3..k * 3 + 3].copy_from_slice(b"NNN");
            s3[k * 3..k * 3 + 3].copy_from_slice(b"NNN");
        }
        for k in 80..120 {
            s4[k * 3..k * 3 + 3].copy_from_slice(b"NNN");
            s5[k * 3..k * 3 + 3].copy_from_slice(b"NNN");
        }

        let raw = vec![
            RawSeq { id: "S0".into(), raw_bytes: s0 },
            RawSeq { id: "S1".into(), raw_bytes: s1 },
            RawSeq { id: "S2_INT".into(), raw_bytes: s2 },
            RawSeq { id: "S3_INT".into(), raw_bytes: s3 },
            RawSeq { id: "S4_TAIL".into(), raw_bytes: s4 },
            RawSeq { id: "S5_TAIL".into(), raw_bytes: s5 },
        ];
        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Codon));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert_eq!(
            comp.num_global_fine_cols, 120,
            "Expected 120 GlobalFine cols without C-terminal duplication, got {}",
            comp.num_global_fine_cols
        );
        assert_eq!(
            comp.num_lineage_private_cols, 0,
            "Expected 0 LineagePrivate cols from NNN blocks, got {}",
            comp.num_lineage_private_cols
        );
        assert!(
            comp.horizon_bubbles.is_empty(),
            "Expected 0 horizon bubbles from NNN blocks, got {}",
            comp.horizon_bubbles.len()
        );
        for (id, aln) in &comp.aligned_fasta {
            let clean: String = aln.chars().filter(|&c| c != '-' && c != '.').collect();
            let orig = raw.iter().find(|r| r.id == *id).unwrap();
            assert_eq!(
                clean.as_bytes(),
                orig.raw_bytes.as_slice(),
                "Verbatim round-trip failed for {}",
                id
            );
        }
    }

    #[test]
    fn test_compensatory_paired_frameshift_detection_and_repair() {
        let gc = GeneticCode::standard();
        let mut seed: u64 = 0x51A7_E9C0_D2B3_0415;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let nt_chars = *b"ACGT";
        let is_stop = |tri: &[u8]| tri == b"TAA" || tri == b"TAG" || tri == b"TGA";
        let mut sense_codons: Vec<[u8; 3]> = Vec::new();
        for &a in &nt_chars {
            for &b in &nt_chars {
                for &c in &nt_chars {
                    let tri = [a, b, c];
                    if !is_stop(&tri) {
                        sense_codons.push(tri);
                    }
                }
            }
        }

        // 90-codon clean ancestor with a stop-free shifted window across codons 34..42
        let mut anc: Vec<[u8; 3]> = (0..90)
            .map(|_| sense_codons[(next_u64() >> 32) as usize % sense_codons.len()])
            .collect();
        // Fixed GC-rich codons in 34..42 guarantee no stop codons in shifted frame or after +/-1 nt shift
        let window_codons: [[u8; 3]; 8] = [
            *b"GCC", *b"ATC", *b"GCG", *b"CCC", *b"GGC", *b"ACC", *b"CCG", *b"ACG",
        ];
        for (off, &wc) in window_codons.iter().enumerate() {
            anc[34 + off] = wc;
        }

        let mut mutate_hom = |pct_nt: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(270);
            for &cod in &anc {
                let mut cur = cod;
                for _attempt in 0..8 {
                    let mut cand = cod;
                    for p in 0..3 {
                        if (next_u64() >> 24) as usize % 100 < pct_nt {
                            cand[p] = nt_chars[(next_u64() >> 32) as usize % 4];
                        }
                    }
                    if !is_stop(&cand) {
                        cur = cand;
                        break;
                    }
                }
                out.extend_from_slice(&cur);
            }
            out
        };

        let s0 = mutate_hom(3);
        let s1 = mutate_hom(3);
        let s2 = mutate_hom(3);
        let s3 = mutate_hom(3);
        let s4 = mutate_hom(3);

        // FS_COMP: derived from ancestor with -1 nt deletion at codon 35 (+1) and +1 nt insertion at codon 40
        // => net len = 270 nt (len % 3 == 0) and 0 internal stops!
        let mut fs_nt: Vec<u8> = anc.iter().flat_map(|c| c.iter().copied()).collect();
        let del_pos = 35 * 3 + 1;
        fs_nt.remove(del_pos);
        // After deleting 1 nt at 106, old codon 40's end (122) moved to 121; insert 'G' there -> net shift 0
        let ins_pos = 40 * 3 + 1;
        fs_nt.insert(ins_pos, b'G');
        assert_eq!(fs_nt.len(), 270);
        let fs_check = EncodedSeq::from_raw(
            &RawSeq { id: "FS_COMP".into(), raw_bytes: fs_nt.clone() },
            SeqMode::Codon,
            &gc,
        );
        assert!(
            !fs_check.has_unambiguous_internal_stop,
            "Test precondition failed: FS_COMP must have 0 internal stops so Pass B handles it"
        );

        let raw = vec![
            RawSeq { id: "C0".into(), raw_bytes: s0 },
            RawSeq { id: "C1".into(), raw_bytes: s1 },
            RawSeq { id: "C2".into(), raw_bytes: s2 },
            RawSeq { id: "C3".into(), raw_bytes: s3 },
            RawSeq { id: "C4".into(), raw_bytes: s4 },
            RawSeq { id: "FS_COMP".into(), raw_bytes: fs_nt.clone() },
        ];

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Codon));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert_eq!(
            comp.frameshifts_repaired.len(),
            2,
            "Expected exactly 2 compensated frameshift events on FS_COMP, got {:?}",
            comp.frameshifts_repaired
        );
        assert!(
            comp.frameshifts_repaired.iter().all(|e| e.seq_id == "FS_COMP"),
            "Expected frameshift repairs ONLY on FS_COMP (0 FPs), got {:?}",
            comp.frameshifts_repaired
        );

        let mut keep = vec![true; fs_nt.len()];
        let mut ins_at: Vec<usize> = Vec::new();
        for ev in &comp.frameshifts_repaired {
            if ev.edit_kind == "del_cod2" {
                ins_at.push(ev.nt_pos.min(fs_nt.len()));
            } else {
                for idx in ev.nt_pos..(ev.nt_pos + ev.phase_shift as usize).min(fs_nt.len()) {
                    keep[idx] = false;
                }
            }
        }
        ins_at.sort_unstable();
        let mut expected_repaired: Vec<u8> = Vec::with_capacity(fs_nt.len() + ins_at.len());
        let mut ins_i = 0usize;
        for (idx, (&b, &k)) in fs_nt.iter().zip(keep.iter()).enumerate() {
            while ins_i < ins_at.len() && ins_at[ins_i] == idx {
                expected_repaired.push(b'N');
                ins_i += 1;
            }
            if k {
                expected_repaired.push(b);
            }
        }
        while ins_i < ins_at.len() {
            expected_repaired.push(b'N');
            ins_i += 1;
        }
        let fs_aln = comp
            .aligned_fasta
            .iter()
            .find(|(id, _)| id == "FS_COMP")
            .expect("FS_COMP missing from aligned_fasta");
        let fs_ungapped: Vec<u8> = fs_aln
            .1
            .bytes()
            .filter(|&b| b != b'-' && b != b'.')
            .collect();
        assert_eq!(
            fs_ungapped, expected_repaired,
            "Repaired FS_COMP sequence did not match exact frameshift edit replay"
        );
        assert!(
            comp.num_global_fine_cols >= 88,
            "Expected >= 88 GlobalFine cols after paired frameshift repair, got {}",
            comp.num_global_fine_cols
        );
    }

    #[test]
    fn test_cross_kingdom_zero_homology_forest_header_calibration() {
        let mut seed: u64 = 0xD3C0_11AA_55BB_7799;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let pools: [&[u8]; 8] = [
            b"ACDEFGHIKLMNPQRSTVWY",                     // Uniform 20
            b"AILMVAILMVFWPSTQG",                        // Hydrophobic-rich
            b"STNQSTNQDEKRAGPVL",                        // Polar-rich
            b"DEDEDEDEKRAVLIMST",                        // Acidic-rich
            b"KRHKRHKRSTNQGPVLA",                        // Basic-rich
            b"FWYFWYAILMVGPSCDE",                        // Aromatic/hydrophobic
            b"GPGPGPSASTVAILMKR",                        // Loop/turn Pro-Gly enriched
            b"VLIAMFYWCDEKRHNQST",                       // Distinct uniform-shuffled
        ];
        let lens: [usize; 8] = [108, 124, 138, 152, 168, 184, 200, 218];

        let mut prot_raw = Vec::with_capacity(8);
        let mut cod_raw = Vec::with_capacity(8);

        // Build distinct synonymous codon lists per AA (standard genetic code)
        let aa_to_codons: std::collections::BTreeMap<u8, Vec<[u8; 3]>> = {
            let gc = GeneticCode::standard();
            let mut m: std::collections::BTreeMap<u8, Vec<[u8; 3]>> =
                std::collections::BTreeMap::new();
            for s in 0..gc.num_sense {
                let aa_ch = AA_CHARS[gc.sense_to_aa[s] as usize];
                let cs = gc.codon_to_string(s as u8);
                let cb = cs.as_bytes();
                m.entry(aa_ch).or_default().push([cb[0], cb[1], cb[2]]);
            }
            m
        };

        for k in 0..8 {
            let pool = pools[k];
            let l = lens[k];
            let mut aa_bytes = Vec::with_capacity(l);
            let mut nt_bytes = Vec::with_capacity(l * 3);
            for _ in 0..l {
                let aa = pool[(next_u64() >> 32) as usize % pool.len()];
                aa_bytes.push(aa);
                let cands = &aa_to_codons[&aa];
                let cod = cands[(next_u64() >> 24) as usize % cands.len()];
                nt_bytes.extend_from_slice(&cod);
            }
            prot_raw.push(RawSeq {
                id: format!("UNREL_PROT_{}", k),
                raw_bytes: aa_bytes,
            });
            cod_raw.push(RawSeq {
                id: format!("UNREL_COD_{}", k),
                raw_bytes: nt_bytes,
            });
        }

        let prot_ledger = analyze_unaligned_cohort(&prot_raw, Some(SeqMode::Protein));
        assert_eq!(
            prot_ledger.num_homology_components, 8,
            "Expected 8 singleton components in unrelated Protein cohort, got {} (components={:?})",
            prot_ledger.num_homology_components,
            prot_ledger
                .components
                .iter()
                .map(|c| c.sequence_ids.clone())
                .collect::<Vec<_>>()
        );

        let cod_ledger = analyze_unaligned_cohort(&cod_raw, Some(SeqMode::Codon));
        assert_eq!(
            cod_ledger.num_homology_components, 8,
            "Expected 8 singleton components in unrelated Codon cohort, got {} (components={:?})",
            cod_ledger.num_homology_components,
            cod_ledger
                .components
                .iter()
                .map(|c| c.sequence_ids.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_dna_mode_wobble_and_corridor_no_pinch() {
        // 4 homologous 1,500-nt coding sequences (~78% NT ID driven by 3rd-codon wobble + moderate
        // divergence), plus an off-diagonal shared 9-mer (|Delta d| = 55) inside a wobble-heavy stretch.
        // Verifies that wobble-invariant 9-of-13 seeds + corridor c_drift=0.08 prevent off-diagonal
        // corridor pinching and recover all 1,500 colinear columns without spurious gap blocks.
        let mut seed: u64 = 0x517A_99C0_D04A_1357;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        const BASES: [u8; 4] = *b"ACGT";
        let n_codons = 500usize;
        let len_nt = n_codons * 3;
        let mut anc = Vec::with_capacity(len_nt);
        for _ in 0..len_nt {
            anc.push(BASES[(next_u64() >> 32) as usize % 4]);
        }

        let mut seqs = vec![anc.clone(); 4];
        for t in 0..4 {
            for c in 0..n_codons {
                for pos in 0..3 {
                    let idx = c * 3 + pos;
                    let r = (next_u64() >> 32) as usize % 100;
                    if pos == 2 {
                        // Heavy synonymous/wobble turnover (~50% substitution at 3rd codon pos)
                        if r < 50 {
                            // Prefer transition A<->G (0<->2), C<->T (1<->3)
                            let cur = seqs[t][idx];
                            seqs[t][idx] = match cur {
                                b'A' => b'G',
                                b'G' => b'A',
                                b'C' => b'T',
                                b'T' => b'C',
                                _ => b'A',
                            };
                        }
                    } else {
                        // Sparse nonsynonymous changes (~6% per 1st/2nd codon position)
                        if r < 6 {
                            let step = 1 + ((next_u64() >> 24) as usize % 3);
                            let cur_i = BASES.iter().position(|&b| b == seqs[t][idx]).unwrap();
                            seqs[t][idx] = BASES[(cur_i + step) % 4];
                        }
                    }
                }
            }
        }

        // Plant an identical off-diagonal 9-mer in a short diverged subwindow between two taxa
        // (|Delta d| = 55) while keeping the rest of the cohort homologous.
        let motif = b"ATGCGTACA";
        seqs[0][700..709].copy_from_slice(motif);
        seqs[1][755..764].copy_from_slice(motif);
        // Slightly diversify local wobble around 700..770 between seq 0 and seq 1 without adding indels
        for idx in (692..770).step_by(3) {
            if !(700..709).contains(&idx) {
                seqs[0][idx] = if seqs[2][idx] == b'A' { b'G' } else { b'A' };
            }
            if !(755..764).contains(&idx) {
                seqs[1][idx] = if seqs[3][idx] == b'C' { b'T' } else { b'C' };
            }
        }

        let raw: Vec<RawSeq> = seqs
            .into_iter()
            .enumerate()
            .map(|(i, b)| RawSeq {
                id: format!("WOBBLE_SEQ_{}", i),
                raw_bytes: b,
            })
            .collect();

        let ledger = analyze_unaligned_cohort(&raw, Some(SeqMode::Dna));
        assert_eq!(
            ledger.num_homology_components, 1,
            "Expected 1 homology component in DNA wobble test, got {}",
            ledger.num_homology_components
        );
        let comp = &ledger.components[0];
        assert!(
            comp.num_columns <= len_nt + 6,
            "Expected colinear ~1500 DNA columns without corridor pinch, got {} (GlobalFine={}, CladeLocal={}, Private={})",
            comp.num_columns,
            comp.num_global_fine_cols,
            comp.num_clade_local_cols,
            comp.num_lineage_private_cols
        );
        assert!(
            comp.num_global_fine_cols >= len_nt - 30,
            "Expected >= 1470 GlobalFine cols in DNA wobble test, got {}",
            comp.num_global_fine_cols
        );
    }

    #[test]
    fn test_large_cohort_skeleton_collapse_and_grafting_exactness() {
        use crate::storage::{
            read_hdb_file, read_hnex_file, render_component_matrix, write_hdb_file,
            write_hnex_file, HierarchicalArchive,
        };
        use std::collections::HashMap;
        use std::time::{Instant, SystemTime, UNIX_EPOCH};

        let mut seed: u64 = 0x9E37_79B9_CAFE_1337;
        fn next_u64(s: &mut u64) -> u64 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        }

        let gc = GeneticCode::standard();
        let sense_codons: Vec<[u8; 3]> = (0..64u8)
            .filter_map(|c| {
                if gc.triplet_to_sense[c as usize].is_none() {
                    None
                } else {
                    let bases = *b"ACGT";
                    Some([
                        bases[(c / 16) as usize],
                        bases[((c / 4) % 4) as usize],
                        bases[(c % 4) as usize],
                    ])
                }
            })
            .collect();

        fn gen_codons(n_cod: usize, sense_codons: &[[u8; 3]], seed: &mut u64) -> Vec<u8> {
            let mut v = Vec::with_capacity(n_cod * 3);
            for _ in 0..n_cod {
                let c = sense_codons[(next_u64(seed) >> 32) as usize % sense_codons.len()];
                v.extend_from_slice(&c);
            }
            v
        }

        let anc = gen_codons(120, &sense_codons, &mut seed);

        // Subfamily A prototype (~10% synonymous/AA diversity from anc)
        let mut sub_a = anc.clone();
        for c in 0..120 {
            if ((next_u64(&mut seed) >> 32) as usize).is_multiple_of(10) {
                let nc = sense_codons[(next_u64(&mut seed) >> 24) as usize % sense_codons.len()];
                sub_a[c * 3..c * 3 + 3].copy_from_slice(&nc);
            }
        }

        // Subfamily B prototype: 4-codon deletion (48..52) + deeper divergence (~18% codon diff)
        let mut sub_b = Vec::with_capacity(116 * 3);
        for c in 0..120 {
            if (48..52).contains(&c) {
                continue;
            }
            let src = &anc[c * 3..c * 3 + 3];
            if ((next_u64(&mut seed) >> 32) as usize).is_multiple_of(6) {
                let nc = sense_codons[(next_u64(&mut seed) >> 24) as usize % sense_codons.len()];
                sub_b.extend_from_slice(&nc);
            } else {
                sub_b.extend_from_slice(src);
            }
        }

        let mut raw_seqs: Vec<RawSeq> = Vec::with_capacity(260);
        // 140 Subfamily A members (including 5'-partial and 3'-partial colinear fragments)
        for i in 0..140 {
            let mut s = sub_a.clone();
            for c in 0..120 {
                if ((next_u64(&mut seed) >> 32) as usize).is_multiple_of(50) {
                    let nc = sense_codons[(next_u64(&mut seed) >> 20) as usize % sense_codons.len()];
                    s[c * 3..c * 3 + 3].copy_from_slice(&nc);
                }
            }
            let raw_bytes = if (10..20).contains(&i) {
                s[..(75 * 3)].to_vec()
            } else if (20..30).contains(&i) {
                s[(40 * 3)..].to_vec()
            } else {
                s
            };
            raw_seqs.push(RawSeq {
                id: format!("SubA_{:03}", i),
                raw_bytes,
            });
        }

        // 118 Subfamily B members
        for i in 0..118 {
            let mut s = sub_b.clone();
            for c in 0..116 {
                if ((next_u64(&mut seed) >> 32) as usize).is_multiple_of(45) {
                    let nc = sense_codons[(next_u64(&mut seed) >> 20) as usize % sense_codons.len()];
                    s[c * 3..c * 3 + 3].copy_from_slice(&nc);
                }
            }
            raw_seqs.push(RawSeq {
                id: format!("SubB_{:03}", i),
                raw_bytes: s,
            });
        }

        // 1 frameshifted Subfamily A sequence (+1 nt insertion at nt 90)
        let mut fs_seq = Vec::with_capacity(sub_a.len() + 1);
        fs_seq.extend_from_slice(&sub_a[..90]);
        fs_seq.push(b'A');
        fs_seq.extend_from_slice(&sub_a[90..]);
        raw_seqs.push(RawSeq {
            id: "SubA_FS".to_string(),
            raw_bytes: fs_seq,
        });

        // 1 unrelated random decoy singleton
        let decoy = gen_codons(120, &sense_codons, &mut seed);
        raw_seqs.push(RawSeq {
            id: "Decoy_Singleton".to_string(),
            raw_bytes: decoy,
        });

        let t0 = Instant::now();
        let ledger = analyze_unaligned_cohort(&raw_seqs, Some(SeqMode::Codon));
        let elapsed = t0.elapsed().as_secs_f64();

        assert!(
            elapsed < 5.0,
            "Expected large N=260 skeleton-collapsed run < 5.0s, took {:.2}s",
            elapsed
        );
        assert_eq!(
            ledger.num_homology_components, 2,
            "Expected 2 components (259 homologs + 1 decoy), got {}",
            ledger.num_homology_components
        );

        let big_comp = ledger
            .components
            .iter()
            .find(|c| c.sequence_ids.len() == 259)
            .expect("missing 259-sequence homology component");
        let small_comp = ledger
            .components
            .iter()
            .find(|c| c.sequence_ids.len() == 1)
            .expect("missing 1-sequence decoy component");
        assert_eq!(small_comp.sequence_ids[0], "Decoy_Singleton");
        assert_eq!(big_comp.frameshifts_repaired.len(), 1);
        assert_eq!(big_comp.frameshifts_repaired[0].seq_id, "SubA_FS");
        assert_eq!(big_comp.tree_nodes.len(), 2 * 259 - 1);
        assert!(ledger.net_cohort_gain_nats > 50_000.0);

        // Verify exact sequence round-trip on all aligned rows
        let unaligned_map: HashMap<&str, &str> = big_comp
            .unaligned_seqs
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        for (id, aln) in &big_comp.aligned_fasta {
            let degapped: String = aln.chars().filter(|&c| c != '-' && c != '.').collect();
            assert_eq!(
                degapped, unaligned_map[id.as_str()],
                "Mismatch after ungapping for {}",
                id
            );
        }

        // Verify .hnex and .hdb serialization + lossless render round-trip
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let hnex_path = std::env::temp_dir().join(format!("squint_skel_{stamp}.hnex"));
        let hdb_path = std::env::temp_dir().join(format!("squint_skel_{stamp}.hdb"));
        let arch = HierarchicalArchive::from_ledger(&ledger);
        write_hnex_file(&hnex_path, &arch).expect("write hnex");
        write_hdb_file(&hdb_path, &arch).expect("write hdb");
        let arch_hnex = read_hnex_file(&hnex_path).expect("read hnex");
        let arch_hdb = read_hdb_file(&hdb_path).expect("read hdb");
        assert_eq!(arch_hnex.components[0].num_columns, arch_hdb.components[0].num_columns);
        let mat_hdb = render_component_matrix(
            &arch_hdb.components[0],
            &arch_hdb.seqs,
            arch_hdb.mode,
            false,
        );
        assert_eq!(mat_hdb.len(), big_comp.aligned_fasta.len());
        assert_eq!(mat_hdb, big_comp.aligned_fasta);
        let _ = std::fs::remove_file(&hnex_path);
        let _ = std::fs::remove_file(&hdb_path);
    }

    #[test]
    fn test_fast_impulse_path_partition_matches_2d_exact() {
        use crate::transducer::{
            compute_ln_path_partition_vec, compute_ln_path_partition_vec_2d_exact,
            TransducerRegime, PRIOR_MEAN_LEN,
        };

        let regimes = [
            TransducerRegime {
                t_primary: 0.02,
                t_syn: 0.02,
            },
            TransducerRegime {
                t_primary: 0.32,
                t_syn: 0.32,
            },
            TransducerRegime {
                t_primary: 2.00,
                t_syn: 2.00,
            },
        ];
        let max_ly = 850usize;
        for &reg in &regimes {
            for &lx in &[1usize, 5, 65, 180, 720] {
                let exact = compute_ln_path_partition_vec_2d_exact(lx, max_ly, reg, PRIOR_MEAN_LEN);
                let fast = compute_ln_path_partition_vec(lx, max_ly, reg, PRIOR_MEAN_LEN);
                assert_eq!(exact.len(), max_ly + 1);
                assert_eq!(fast.len(), max_ly + 1);
                let mut max_diff = 0.0f64;
                let mut sum_p = 0.0f64;
                for ly in 1..=max_ly {
                    let d = (fast[ly] - exact[ly]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    sum_p += fast[ly].exp();
                }
                assert!(
                    max_diff < 1e-11,
                    "Impulse path partition mismatch for lx={}, t={}: max_diff={:.3e}",
                    lx,
                    reg.t_primary,
                    max_diff
                );
                if lx <= 180 {
                    assert!(
                        sum_p > 0.5 && sum_p <= 1.0 + 1e-6,
                        "Kraft path partition sum violated for lx={}, sum={}",
                        lx,
                        sum_p
                    );
                }
            }
            // Verify tail normalization when max_ly >> lx
            let v1 = compute_ln_path_partition_vec(70, 4_000, reg, PRIOR_MEAN_LEN);
            let s1: f64 = v1[1..].iter().map(|&x| x.exp()).sum();
            assert!(
                (s1 - 1.0).abs() < 1e-4,
                "Expected normalized tail sum ~1.0 for lx=70, max_ly=4000, got {}",
                s1
            );
        }
    }

    #[test]
    fn test_long_dna_corridor_chaining_and_dna_horizon_bubbles() {
        let mut seed: u64 = 0xD4A0_517A_99C1_0423;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        const BASES: [u8; 4] = *b"ACGT";
        let mut core_5 = Vec::with_capacity(1_000);
        let mut core_3 = Vec::with_capacity(1_000);
        for _ in 0..1_000 {
            core_5.push(BASES[(next_u64() >> 32) as usize % 4]);
            core_3.push(BASES[(next_u64() >> 32) as usize % 4]);
        }

        // Shared off-diagonal 12-mer chaff block inserted into AT-rich loops to ensure chaining ignores chaff
        let chaff_motif = b"ATGCTAGCTAGC";
        let mut make_at_loop = |tag: u8| -> Vec<u8> {
            let at_heavy = *b"AAATTTGC";
            let mut v = Vec::with_capacity(400);
            for idx in 0..400 {
                if (120..132).contains(&idx) {
                    v.push(chaff_motif[idx - 120]);
                } else {
                    let b = at_heavy[((next_u64() >> 32) as usize + tag as usize) % at_heavy.len()];
                    v.push(b);
                }
            }
            v
        };
        let loop_a = make_at_loop(0);
        let loop_b = make_at_loop(3);

        let mut raw_seqs = Vec::new();
        for &(name, clade_loop, rate) in &[
            ("CladeA_1", &loop_a, 0.02f64),
            ("CladeA_2", &loop_a, 0.02f64),
            ("CladeB_1", &loop_b, 0.03f64),
            ("CladeB_2", &loop_b, 0.03f64),
        ] {
            let mut s = Vec::with_capacity(2_400);
            let mut mutate_append = |src: &[u8], out: &mut Vec<u8>, r: f64| {
                for (pos, &b) in src.iter().enumerate() {
                    let u = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                    // Inject chaff motif at a non-homologous off-diagonal site inside core_5 on CladeA vs core_3 on CladeB
                    if name.starts_with("CladeA") && (200..212).contains(&pos) && out.len() < 1000 {
                        out.push(chaff_motif[pos - 200]);
                    } else if u < r {
                        let off = ((next_u64() >> 32) as usize % 3) + 1;
                        let bi = BASES.iter().position(|&x| x == b).unwrap_or(0);
                        out.push(BASES[(bi + off) % 4]);
                    } else {
                        out.push(b);
                    }
                }
            };
            mutate_append(&core_5, &mut s, rate);
            mutate_append(clade_loop, &mut s, rate * 0.5);
            mutate_append(&core_3, &mut s, rate);
            raw_seqs.push(RawSeq {
                id: name.to_string(),
                raw_bytes: s,
            });
        }

        let ledger = analyze_unaligned_cohort(&raw_seqs, Some(SeqMode::Dna));
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert!(
            comp.num_global_fine_cols >= 1_850 && comp.num_global_fine_cols <= 2_050,
            "Expected ~2000 GlobalFine DNA core columns, got {} (clade_local={})",
            comp.num_global_fine_cols,
            comp.num_clade_local_cols
        );
        assert!(
            comp.num_clade_local_cols >= 650,
            "Expected 400-nt clade-A + 400-nt clade-B AT-rich loops isolated in CladeLocal, got {}",
            comp.num_clade_local_cols
        );
        assert!(
            !comp.horizon_bubbles.is_empty(),
            "Expected non-empty DNA HorizonBubbleReport"
        );
        assert!(
            comp.horizon_bubbles
                .iter()
                .any(|hb| hb.dominant_biophys_class.as_deref() == Some("AT-rich(AT)")),
            "Expected AT-rich(AT) DNA horizon bubble, got {:?}",
            comp.horizon_bubbles
                .iter()
                .map(|hb| hb.dominant_biophys_class.clone())
                .collect::<Vec<_>>()
        );
        for (orig, (_, aln)) in raw_seqs.iter().zip(comp.aligned_fasta.iter()) {
            let degapped: Vec<u8> = aln.bytes().filter(|&b| b != b'-').collect();
            assert_eq!(orig.raw_bytes, degapped);
        }
    }

    #[test]
    fn test_long_profile_banded_5state_equivalence() {
        use std::time::Instant;

        let mut seed: u64 = 0x5B17_2026_1500_ABCD;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        const BASES: [u8; 4] = *b"ACGT";
        let core_len = 1_560usize;
        let anc: Vec<u8> = (0..core_len)
            .map(|_| BASES[(next_u64() >> 32) as usize % 4])
            .collect();

        let mut raw_seqs = Vec::new();
        for idx in 0..4usize {
            let mut s = Vec::with_capacity(core_len + 120);
            for (pos, &b) in anc.iter().enumerate() {
                if pos == 750 && idx >= 2 {
                    // Shared 48-nt insertion in lineage B (exercises ml, mr > 1_200 banded 5-state DP)
                    for k in 0..48usize {
                        s.push(BASES[(k * 3 + 1) % 4]);
                    }
                }
                let u = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                if u < 0.03 {
                    let bi = BASES.iter().position(|&x| x == b).unwrap();
                    s.push(BASES[(bi + 1 + (idx % 3)) % 4]);
                } else {
                    s.push(b);
                }
            }
            raw_seqs.push(RawSeq {
                id: format!("Seq_{}", idx),
                raw_bytes: s,
            });
        }

        let t0 = Instant::now();
        let ledger = analyze_unaligned_cohort(&raw_seqs, Some(SeqMode::Dna));
        let elapsed = t0.elapsed().as_secs_f64();
        assert_eq!(ledger.num_homology_components, 1);
        let comp = &ledger.components[0];
        assert!(
            elapsed < 5.0,
            "Expected >1500-nt banded 5-state alignment to finish quickly (<5s), took {:.2}s",
            elapsed
        );
        let full_occ = comp.columns.iter().filter(|c| c.num_present == 4).count();
        assert!(
            full_occ >= 1_540 && comp.num_columns >= 1_595 && comp.num_columns <= 1_620,
            "Expected ~1560 4-taxon core columns and ~1608 total cols (with 48-nt indel), got full_occ={}, num_columns={}, global_fine={}",
            full_occ,
            comp.num_columns,
            comp.num_global_fine_cols
        );
        for (orig, (_, aln)) in raw_seqs.iter().zip(comp.aligned_fasta.iter()) {
            let degapped: Vec<u8> = aln.bytes().filter(|&b| b != b'-').collect();
            assert_eq!(orig.raw_bytes, degapped);
        }
    }

    #[test]
    fn test_wasm_json_entrypoints_and_hnex_to_ledger() {
        let fasta = ">SeqA\nATGGCTGAAGCTACTCAGATGGTTCTGAAAGACTTTATGGGTACTGAAGTTGCTTAA\n\
                     >SeqB\nATGGCTGAAGCCACCCAGATGGTTCTGAAGGACTTTATGGGCACTGAAGTTGCCTAA\n\
                     >SeqA_dup\nATGGCTGAAGCTACTCAGATGGTTCTGAAAGACTTTATGGGTACTGAAGTTGCTTAA\n";
        let qa_json = crate::inspect_stage0_json(fasta, "auto", true).unwrap();
        let qa_val: serde_json::Value = serde_json::from_str(&qa_json).unwrap();
        assert_eq!(qa_val["total_sequences"], 3);
        assert_eq!(qa_val["duplicate_count"], 1);
        assert_eq!(qa_val["admitted_sequences"], 2);
        assert_eq!(qa_val["mode"], "Codon");

        let (aln_json, arch) = crate::align_cohort_with_archive(fasta, "codon", false).unwrap();
        let aln_val: serde_json::Value = serde_json::from_str(&aln_json).unwrap();
        assert_eq!(aln_val["ledger"]["num_homology_components"], 1);

        let hnex_str = crate::storage::write_hnex_str(&arch);
        let (reloaded_json, _) = crate::load_hnex_with_archive(&hnex_str).unwrap();
        let reloaded_val: serde_json::Value = serde_json::from_str(&reloaded_json).unwrap();
        assert_eq!(
            reloaded_val["ledger"]["components"][0]["aligned_fasta"],
            aln_val["ledger"]["components"][0]["aligned_fasta"]
        );

        let sub_json =
            crate::subset_archive_json(&arch, 0, "", "SeqA,SeqB", "SeqA:1-10", true).unwrap();
        let sub_val: serde_json::Value = serde_json::from_str(&sub_json).unwrap();
        assert_eq!(sub_val["num_seqs"], 2);
        assert_eq!(sub_val["total_cols"], 10);

        let anc_json = crate::reconstruct_ancestors_json(&arch, 0, true).unwrap();
        let anc_val: serde_json::Value = serde_json::from_str(&anc_json).unwrap();
        assert_eq!(anc_val["reports"].as_array().unwrap().len(), 1);
        assert!(!anc_val["fasta_all"].as_str().unwrap().is_empty());
        assert!(!anc_val["profiles_tsv"].as_str().unwrap().is_empty());

        let phylip = " 2 9\nTax1      ATGGCTGAA\nTax2      ATGGCCGAA\n";
        let (phy_raw, _) = parse_sequences_str(phylip);
        assert_eq!(phy_raw.len(), 2);
        assert_eq!(phy_raw[0].id, "Tax1");
        assert_eq!(phy_raw[1].raw_bytes, b"ATGGCCGAA");
    }

    #[test]
    fn test_ancestors_zero_divergence_and_simplex() {
        // Test exact ancestral recovery + probability simplex normalization across DNA, Protein, Codon
        for (mode, seq_a, seq_b, seq_c) in [
            (
                SeqMode::Dna,
                "ACGTACGTACGTACGTACGTACGTACGTACGT",
                "ACGTACGTACGTACGTACGTACGTACGTACGT",
                "ACGTACGTACGTACGTACGTACGTACGTACGT",
            ),
            (
                SeqMode::Protein,
                "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
                "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
                "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
            ),
            (
                SeqMode::Codon,
                "ATGGCTGAAGCTACTCAGATGGTTCTGAAAGACTTTATGGGTACTGAAGTTGCTGAA",
                "ATGGCTGAAGCTACTCAGATGGTTCTGAAAGACTTTATGGGTACTGAAGTTGCTGAA",
                "ATGGCTGAAGCTACTCAGATGGTTCTGAAAGACTTTATGGGTACTGAAGTTGCTGAA",
            ),
        ] {
            let raw = vec![
                RawSeq { id: "A".into(), raw_bytes: seq_a.as_bytes().to_vec() },
                RawSeq { id: "B".into(), raw_bytes: seq_b.as_bytes().to_vec() },
                RawSeq { id: "C".into(), raw_bytes: seq_c.as_bytes().to_vec() },
            ];
            let ledger = analyze_unaligned_cohort(&raw, Some(mode));
            let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
            let reps = crate::ancestors::reconstruct_ancestors(
                &arch,
                &crate::ancestors::AncestorsOptions::with_defaults(),
            )
            .unwrap();
            assert_eq!(reps.len(), 1);
            assert_eq!(reps[0].nodes.len(), 2);
            for nd in &reps[0].nodes {
                assert_eq!(nd.map_sequence, seq_a);
                assert!(nd.mean_map_posterior > 0.99);
                for sp in &nd.sites {
                    let s: f32 = sp.probs.iter().sum();
                    assert!((s - 1.0).abs() < 1e-4, "Simplex sum {s} != 1.0");
                }
            }
        }
    }

    #[test]
    fn test_ancestors_scale_aware_tgfb2_and_gjd2() {
        let tgfb2_raw = std::fs::read_to_string("docs/examples/tetrapod_tgfb2_prodomain.faa").unwrap();
        let (seqs, _) = parse_sequences_str(&tgfb2_raw);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let reps = crate::ancestors::reconstruct_ancestors(
            &arch,
            &crate::ancestors::AncestorsOptions::with_defaults(),
        )
        .unwrap();
        let comp = &reps[0];
        let root_node = comp
            .nodes
            .iter()
            .max_by_key(|n| n.descendant_leaves.len())
            .unwrap();
        let placental_node = comp
            .nodes
            .iter()
            .find(|n| n.label == "N12")
            .expect("Expected placental clade N12 in tgfb2");

        // At tetrapod root, CladeLocalFine placental columns 178..=202 must abstain (present == false)
        let root_absent = (178..=202)
            .filter(|&c| !root_node.sites[c].present)
            .count();
        assert_eq!(root_absent, 25);
        // Inside placental ancestor N12, all 25 sites must be present with non-empty profile
        let plac_present = (178..=202)
            .filter(|&c| placental_node.sites[c].present && !placental_node.sites[c].probs.is_empty())
            .count();
        assert_eq!(plac_present, 25);

        let gjd2_raw = std::fs::read_to_string("docs/examples/tetrapod_gjd2_phase_transition.faa").unwrap();
        let (g_seqs, _) = parse_sequences_str(&gjd2_raw);
        let g_ledger = analyze_unaligned_cohort(&g_seqs, Some(SeqMode::Protein));
        let g_arch = crate::storage::HierarchicalArchive::from_ledger(&g_ledger);
        let g_reps = crate::ancestors::reconstruct_ancestors(
            &g_arch,
            &crate::ancestors::AncestorsOptions::with_defaults(),
        )
        .unwrap();
        assert!(!g_reps[0].bubble_profiles.is_empty());
        let b0 = &g_reps[0].bubble_profiles[0];
        assert!(
            (b0.left_mean_len - 4.0).abs() < 1e-6 && (b0.right_mean_len - 19.0).abs() < 1e-6,
            "Expected GJD2 bubble len split 4 vs 19, got {} vs {}",
            b0.left_mean_len,
            b0.right_mean_len
        );
    }

    #[test]
    fn test_ancestors_frameshift_kringle_codon() {
        let kr_raw = std::fs::read_to_string("docs/examples/kringle_frameshift.fa").unwrap();
        let (seqs, _) = parse_sequences_str(&kr_raw);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Codon));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let reps = crate::ancestors::reconstruct_ancestors(
            &arch,
            &crate::ancestors::AncestorsOptions::with_defaults(),
        )
        .unwrap();
        assert_eq!(reps[0].nodes.len(), 4);
        let tsv = crate::ancestors::write_ancestors_profiles_tsv_str(&reps);
        assert!(tsv.starts_with("Comp\tNode\tSite\tScale\tState\tp_max\tH_bits\tp_"));
    }

    #[test]
    fn test_audit_utf8_hnex_and_newick_roundtrip() {
        let fasta = "\
>Mäuse_α1
ACDEFGHIKLMNPQRSTVWYACDEFGHIKL
>Bären_β2
ACDEFGHIKLMNPQRSTVWYACDEFGHIKM
>Löwe_γ3
ACDEFGHIKLMNPQRSTVWYACDEFGHIKV
";
        let (seqs, _) = parse_sequences_str(fasta);
        assert_eq!(seqs.len(), 3);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let hnex = crate::storage::write_hnex_str(&arch);
        let roundtrip = crate::storage::read_hnex_str(&hnex).expect("UTF-8 .hnex must parse");
        let names: Vec<&str> = roundtrip.seqs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["Mäuse_α1", "Bären_β2", "Löwe_γ3"]);

        let opts = crate::ancestors::AncestorsOptions {
            fixed_tree_newick: Some(
                "(('Mäuse_α1':0.05,'Bären_β2':0.05)Clade_Δ:0.10,'Löwe_γ3':0.12)Root_Ω;".to_string(),
            ),
            component_id: None,
            optimize_branch_lengths: false,
        };
        let reps = crate::ancestors::reconstruct_ancestors(&roundtrip, &opts)
            .expect("Quoted UTF-8 Newick labels must match archive sequences");
        assert_eq!(reps.len(), 1);
        assert_eq!(reps[0].nodes.len(), 2);
        let root_rep = reps[0]
            .nodes
            .iter()
            .find(|n| n.label == "Root_Ω")
            .expect("Expected Root_Ω internal label");
        assert_eq!(root_rep.descendant_leaves.len(), 3);
    }

    #[test]
    fn test_audit_bom_multibyte_slice_and_iupac_bdhv_mode() {
        // 1. Byte index 6 landing mid-UTF8 codepoint must never panic
        let non_fasta_utf8 = "äöüß€_not_nexus";
        let (empty_seqs, _) = parse_sequences_str(non_fasta_utf8);
        assert!(empty_seqs.is_empty());

        // 2. UTF-8 BOM before FASTA must preserve the very first sequence
        let bom_fasta = "\u{FEFF}>seq_first\nACGTACGTACGT\n>seq_second\nACGTACGTACGA\n";
        let (f_seqs, _) = parse_sequences_str(bom_fasta);
        assert_eq!(f_seqs.len(), 2);
        assert_eq!(f_seqs[0].id, "seq_first");

        // 3. UTF-8 BOM before #NEXUS + escaped single quotes in taxon label
        let bom_nexus = "\u{FEFF}#NEXUS\nBEGIN DATA;\nDIMENSIONS NTAX=2 NCHAR=12;\nFORMAT DATATYPE=DNA GAP=-;\nMATRIX\n'O''Connor_1' ACGTACGTACGT\nTaxon_2       ACGTACGTACGA\n;\nEND;\n";
        let (n_seqs, _) = parse_sequences_str(bom_nexus);
        assert_eq!(n_seqs.len(), 2);
        assert_eq!(n_seqs[0].id, "O'Connor_1");

        // 4. Ambiguous IUPAC DNA with >10% B/D/H/V codes must NOT be misclassified as Protein
        let ambig_dna = "\
>ambig1
ACGTBDHVACGTBDHVACGTACGTACGTBDHVACGTACGTACGT
>ambig2
ACGTBDHVACGTBDHVACGTACGTACGTBDHVACGTACGTACGA
";
        let (d_seqs, _) = parse_sequences_str(ambig_dna);
        let gc = GeneticCode::for_cohort(&d_seqs);
        let mode = crate::alphabet::detect_seq_mode(&d_seqs, &gc);
        assert_ne!(mode, SeqMode::Protein);
    }

    #[test]
    fn test_audit_malformed_hnex_cycle_and_oob_rejected() {
        let fasta = ">s1\nACDEFGHIKLMNPQRSTVWY\n>s2\nACDEFGHIKLMNPQRSTVWF\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let valid_hnex = crate::storage::write_hnex_str(&arch);

        // Mutate internal root node 2 to point to itself (cycle) instead of stack-overflowing
        let cyclic_hnex = valid_hnex.replace("id=2 leaf=false label=\"N0\" left=0 right=1", "id=2 leaf=false label=\"N0\" left=2 right=1");
        assert!(crate::storage::read_hnex_str(&cyclic_hnex).is_err());

        // Mutate leaf local_seq_idx out of bounds
        let oob_leaf_hnex = valid_hnex.replace("seq=1;", "seq=99;");
        assert!(crate::storage::read_hnex_str(&oob_leaf_hnex).is_err());

        // Mutate block length past num_columns
        let oob_blk_hnex = valid_hnex.replace("col_len=20", "col_len=9999");
        assert!(crate::storage::read_hnex_str(&oob_blk_hnex).is_err());
    }

    #[test]
    fn test_audit_hybrid_subnormal_canon_scalar() {
        for &bits in &[
            1u64,                       // smallest positive subnormal 2^-1074
            0x0000_0000_0000_1234u64,   // mid subnormal
            0x000f_ffff_ffff_ffffu64,   // largest positive subnormal
            0x8000_0000_0000_0005u64,   // negative subnormal
        ] {
            let orig = f64::from_bits(bits);
            assert!(orig != 0.0 && orig.abs() < f64::MIN_POSITIVE);
            let mut m = orig;
            let mut e = 0i32;
            crate::hybrid::canon_scalar(&mut m, &mut e);
            assert!(
                (1.0..2.0).contains(&m.abs()),
                "Normalized mantissa {} out of [1, 2) for subnormal {:x}",
                m,
                bits
            );
            // Reconstruct via two-step power-of-2 scaling so subnormal exponent underflow doesn't zero out early
            let reconstructed = m * 2.0f64.powi(e + 600) * 2.0f64.powi(-600);
            assert_eq!(
                reconstructed.to_bits(),
                orig.to_bits(),
                "Subnormal canon_scalar lost precision: got {:x}, expected {:x}",
                reconstructed.to_bits(),
                orig.to_bits()
            );
        }
    }

    #[test]
    fn test_ancestors_zero_length_branch_optimization() {
        // Two divergent clades separated by an explicit 0.0-length internal branch in --tree.
        let s_a = "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTP";
        let s_b = "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTA";
        let s_c = "MRILFAAILITFLSGCQAKIEQAIETDPDPDLRQQTDWQAGQRWEMALGRYWDYMRWVQTMADQVQDDLLSSQITQELKAMMDETMKDLKSYKSDLEEQLTP";
        let s_d = "MRILFAAILITFLSGCQAKIEQAIETDPDPDLRQQTDWQAGQRWEMALGRYWDYMRWVQTMADQVQDDLLSSQITQELKAMMDETMKDLKSYKSDLEEQLTA";
        let fasta = format!(">A\n{s_a}\n>B\n{s_b}\n>C\n{s_c}\n>D\n{s_d}\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let opts = crate::ancestors::AncestorsOptions {
            fixed_tree_newick: Some("((A:0.05,B:0.05):0.0,(C:0.05,D:0.05):0.0);".to_string()),
            component_id: None,
            optimize_branch_lengths: true,
        };
        let reps = crate::ancestors::reconstruct_ancestors(&arch, &opts).unwrap();
        let rep = &reps[0];
        assert!(rep.log_likelihood.is_finite(), "lnL must remain finite");
        assert!(
            rep.tree_length > 0.25,
            "ML must recover non-zero divergence from 0.0-length starting branch, got tree_length={}",
            rep.tree_length
        );
    }

    #[test]
    fn test_ancestors_fitch_two_pass_no_overinsertion() {
        // Construct a 4-taxon GlobalFine alignment where col 10 is present only in leaf A (deleted in B, C, D).
        let core = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let mut s_a = core.to_string();
        s_a.insert(10, 'W');
        let fasta = format!(">A\n{s_a}\n>B\n{core}\n>C\n{core}\n>D\n{core}\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let opts = crate::ancestors::AncestorsOptions {
            fixed_tree_newick: Some("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);".to_string()),
            component_id: None,
            optimize_branch_lengths: false,
        };
        let reps = crate::ancestors::reconstruct_ancestors(&arch, &opts).unwrap();
        let rep = &reps[0];
        // Find the column that contains only A's inserted 'W' (occupancy 1 across the 4 leaves).
        let ab_node = rep
            .nodes
            .iter()
            .find(|n| n.descendant_leaves.len() == 2 && n.descendant_leaves.contains(&"A".to_string()))
            .expect("Expected internal node (A,B)");
        let aligned_map: std::collections::HashMap<_, _> =
            ledger.components[0].aligned_fasta.iter().cloned().collect();
        let n_cols = aligned_map["A"].len();
        let mut checked_singleton = false;
        for c in 0..n_cols {
            let occ = ["A", "B", "C", "D"]
                .iter()
                .filter(|&&k| {
                    let ch = aligned_map[k].as_bytes()[c];
                    ch != b'-' && ch != b'.'
                })
                .count();
            if occ == 1 {
                checked_singleton = true;
                assert!(
                    !ab_node.sites[c].present,
                    "Two-pass Fitch must resolve ambiguous {{P,G}} at (A,B) to parent Gap (not over-insert) at col {c}"
                );
            }
        }
        assert!(checked_singleton, "Expected at least one singleton insertion column");
    }

    #[test]
    fn test_telescoping_codon_detailed_balance_and_stationarity() {
        use crate::models::{build_mechanistic_aa_matrix_for_gc, build_telescoping_codon_matrix};
        let codes = [
            GeneticCode::standard(),
            GeneticCode::mitochondrial_tga_trp(),
            GeneticCode::vertebrate_mitochondrial(),
        ];
        assert_eq!(codes[2].num_sense, 60);
        for gc in &codes {
            let k = gc.num_sense;
            // Non-uniform stationary distribution to stress-test Sinkhorn balancing
            let mut pi = vec![0.0f64; k];
            for (i, v) in pi.iter_mut().enumerate() {
                *v = 0.5 + ((i * 17 + 3) % 11) as f64;
            }
            let sum_pi: f64 = pi.iter().sum();
            for v in &mut pi {
                *v /= sum_pi;
            }
            let mut pi_aa = [0.0f64; 20];
            for c in 0..k {
                pi_aa[gc.sense_to_aa[c] as usize] += pi[c];
            }
            for &(t_aa, t_syn) in &[(0.15, 0.35), (0.8, 1.5), (2.5, 4.0)] {
                let p_cod = build_telescoping_codon_matrix(t_aa, t_syn, &pi, gc);
                let p_aa = build_mechanistic_aa_matrix_for_gc(t_aa, &pi_aa, Some(gc));
                // 1. Row-stochasticity and non-negativity
                for c1 in 0..k {
                    let row_sum: f64 = (0..k).map(|c2| p_cod[c1 * k + c2]).sum();
                    assert!(
                        (row_sum - 1.0).abs() < 1e-10,
                        "Row sum != 1 (k={k}, t_aa={t_aa}): {row_sum}"
                    );
                    for c2 in 0..k {
                        assert!(p_cod[c1 * k + c2] >= -1e-15);
                    }
                }
                // 2. Detailed balance: pi(c1) P(c2|c1) == pi(c2) P(c1|c2)
                let mut max_db = 0.0f64;
                for c1 in 0..k {
                    for c2 in (c1 + 1)..k {
                        let lhs = pi[c1] * p_cod[c1 * k + c2];
                        let rhs = pi[c2] * p_cod[c2 * k + c1];
                        max_db = max_db.max((lhs - rhs).abs());
                    }
                }
                assert!(
                    max_db < 1e-10,
                    "Detailed balance violated (k={k}, t_aa={t_aa}, t_syn={t_syn}): max_err={max_db:.3e}"
                );
                // 3. Exact stationarity: pi * P == pi
                let mut max_stat = 0.0f64;
                for c2 in 0..k {
                    let post: f64 = (0..k).map(|c1| pi[c1] * p_cod[c1 * k + c2]).sum();
                    max_stat = max_stat.max((post - pi[c2]).abs());
                }
                assert!(
                    max_stat < 1e-10,
                    "Stationarity violated (k={k}): max_err={max_stat:.3e}"
                );
                // 4. Exact AA marginal lumpability for every codon c1 -> target AA a2
                let mut max_aa_err = 0.0f64;
                for c1 in 0..k {
                    let a1 = gc.sense_to_aa[c1] as usize;
                    for a2 in 0..20 {
                        let block_sum: f64 = (0..k)
                            .filter(|&c2| gc.sense_to_aa[c2] as usize == a2)
                            .map(|c2| p_cod[c1 * k + c2])
                            .sum();
                        max_aa_err = max_aa_err.max((block_sum - p_aa[a1 * 20 + a2]).abs());
                    }
                }
                assert!(
                    max_aa_err < 1e-10,
                    "AA marginal mismatch (k={k}): max_err={max_aa_err:.3e}"
                );
            }
        }
    }

    #[test]
    fn test_matrix_exp_true_inf_norm_accuracy() {
        use crate::models::{build_purine_pyrimidine_nt_generator, matrix_exp_stochastic};
        let pi = [0.35, 0.15, 0.20, 0.30];
        let q = build_purine_pyrimidine_nt_generator(&pi);
        let p4 = matrix_exp_stochastic(&q, 4, 4.0);
        let p8 = matrix_exp_stochastic(&q, 4, 8.0);
        let mut max_err = 0.0f64;
        for i in 0..4 {
            let rsum: f64 = (0..4).map(|j| p8[i * 4 + j]).sum();
            assert!((rsum - 1.0).abs() < 1e-12);
            for j in 0..4 {
                let prod: f64 = (0..4).map(|k| p4[i * 4 + k] * p4[k * 4 + j]).sum();
                max_err = max_err.max((prod - p8[i * 4 + j]).abs());
            }
        }
        assert!(
            max_err < 1e-10,
            "Semigroup identity P(4)^2 == P(8) failed: max_err={max_err:.3e}"
        );
    }

    #[test]
    fn test_codon_regimes_monotone_and_skeleton_bounds() {
        let regs = crate::transducer::candidate_regimes(SeqMode::Codon);
        assert_eq!(regs.len(), 13);
        for w in regs.windows(2) {
            assert!(
                w[0].t_primary <= w[1].t_primary
                    && (w[0].t_primary < w[1].t_primary || w[0].t_syn <= w[1].t_syn),
                "Codon regimes must be monotonically sorted by (t_primary, t_syn): {:?} vs {:?}",
                (w[0].t_primary, w[0].t_syn),
                (w[1].t_primary, w[1].t_syn)
            );
        }
    }

    #[test]
    fn test_frameshift_delcod2_lossless_orig_seq_roundtrip() {
        let gc = GeneticCode::standard();
        // Build a 60-codon template with diverse codons
        let mut template = String::new();
        for c in 0..60 {
            template.push_str(&gc.codon_to_string(((c * 13 + 7) % gc.num_sense) as u8));
        }
        // Mutant has a 1-nt deletion inside codon 20 and a compensating 1-nt insertion inside codon 38
        let mut mut_nt = template.clone();
        mut_nt.remove(20 * 3 + 1);
        mut_nt.insert(38 * 3, 'G');
        assert_eq!(mut_nt.len(), template.len());

        let fasta = format!(">Ref1\n{template}\n>Ref2\n{template}\n>Mut\n{mut_nt}\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Codon));
        assert_eq!(ledger.components.len(), 1);
        let comp = &ledger.components[0];
        assert!(
            comp.frameshifts_repaired
                .iter()
                .any(|ev| ev.seq_id == "Mut" && ev.edit_kind == "del_cod2"),
            "Expected a DelCod2 repair event with edit_kind='del_cod2', got {:?}",
            comp.frameshifts_repaired
        );

        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let mut_arch = arch.seqs.iter().find(|s| s.name == "Mut").unwrap();
        assert_eq!(
            mut_arch.orig_input_seq.as_deref(),
            Some(mut_nt.as_str()),
            "orig_input_seq must preserve unmodified raw input nucleotide string"
        );

        // Round-trip through .hnex
        let hnex = crate::storage::write_hnex_str(&arch);
        let arch_hnex = crate::storage::read_hnex_str(&hnex).unwrap();
        let mut_hnex = arch_hnex.seqs.iter().find(|s| s.name == "Mut").unwrap();
        assert_eq!(mut_hnex.orig_input_seq.as_deref(), Some(mut_nt.as_str()));
        assert!(arch_hnex.components[0]
            .frameshifts_repaired
            .iter()
            .any(|ev| ev.edit_kind == "del_cod2"));

        // Round-trip through .hdb
        let tmp_hdb = std::env::temp_dir().join("squint_test_delcod2_roundtrip.hdb");
        crate::storage::write_hdb_file(&tmp_hdb, &arch).unwrap();
        let arch_hdb = crate::storage::read_hdb_file(&tmp_hdb).unwrap();
        let _ = std::fs::remove_file(&tmp_hdb);
        let mut_hdb = arch_hdb.seqs.iter().find(|s| s.name == "Mut").unwrap();
        assert_eq!(mut_hdb.orig_input_seq.as_deref(), Some(mut_nt.as_str()));
        assert!(arch_hdb.components[0]
            .frameshifts_repaired
            .iter()
            .any(|ev| ev.edit_kind == "del_cod2"));
    }

    #[test]
    fn test_frameshift_m4_fourth_position_and_deferred_terminal_stop() {
        let gc = GeneticCode::standard();
        let mut template = String::new();
        for c in 0..50 {
            template.push_str(&gc.codon_to_string(((c * 11 + 5) % gc.num_sense) as u8));
        }
        // Append a frame-0 terminal stop codon (len % 3 == 0) and verify EncodedSeq does not clip nt_tokens prematurely
        let mut with_stop = template.clone();
        with_stop.push_str("TAA");
        let raw_stop = RawSeq {
            id: "StopTest".to_string(),
            raw_bytes: with_stop.as_bytes().to_vec(),
        };
        let enc_stop = EncodedSeq::from_raw(&raw_stop, SeqMode::Codon, &gc);
        assert_eq!(
            enc_stop.nt_tokens.len(),
            with_stop.len(),
            "nt_tokens must preserve trailing stop bases before frameshift repair"
        );
        assert_eq!(enc_stop.orig_raw_seq, with_stop);

        // Test 4th-position insertion (skip=3) in m4_score: insert 'C' right after codon 25 (index 78)
        let mut mut4 = template.clone();
        mut4.insert(25 * 3 + 3, 'C');
        let ref_raw = RawSeq {
            id: "Ref".to_string(),
            raw_bytes: template.as_bytes().to_vec(),
        };
        let mut_raw = RawSeq {
            id: "Mut4".to_string(),
            raw_bytes: mut4.as_bytes().to_vec(),
        };
        let ref_enc = EncodedSeq::from_raw(&ref_raw, SeqMode::Codon, &gc);
        let mut_enc = EncodedSeq::from_raw(&mut_raw, SeqMode::Codon, &gc);
        let repaired = crate::transducer::attempt_frameshift_repair(&ref_enc, &mut_enc, &gc);
        assert!(
            repaired.is_some(),
            "attempt_frameshift_repair must detect and repair a 4th-position single-base insertion"
        );
    }

    #[test]
    fn test_hybrid_coding_posterior_archive_roundtrip() {
        // Construct an exon with synonymous 3rd-position wobble divergence (30% wobble subs, 0 AA subs)
        // flanked by a divergent non-coding intron so Hybrid mode strongly classifies exon columns as coding.
        let exon_codons_1 = [
            "GCT", "GGA", "CCT", "ACT", "GTT", "CTT", "CGT", "TCT", "GCT", "GGA",
            "CCT", "ACT", "GTT", "CTT", "CGT", "TCT", "TTC", "TAC", "CAC", "AAC",
            "GAC", "GAA", "CAA", "AAA", "ATT", "GCT", "GGA", "CCT", "ACT", "GTT",
            "CTT", "CGT", "TCT", "TTC", "TAC", "CAC", "AAC", "GAC", "GAA", "CAA",
        ];
        let exon_codons_2 = [
            "GCC", "GGG", "CCC", "ACC", "GTC", "CTC", "CGC", "TCC", "GCA", "GGC",
            "CCA", "ACA", "GTA", "CTA", "CGA", "TCA", "TTT", "TAT", "CAT", "AAT",
            "GAT", "GAG", "CAG", "AAG", "ATC", "GCG", "GGT", "CCG", "ACG", "GTG",
            "CTG", "CGG", "TCG", "TTT", "TAT", "CAT", "AAT", "GAT", "GAG", "CAG",
        ];
        let exon1: String = exon_codons_1.concat();
        let exon2: String = exon_codons_2.concat();
        let intron1 = "GTAAGTCTAGCTGATCGATCGATCGATCGTAGCTAGCTAG";
        let intron2 = "GTACGTCTCGCTAATCGATCAATCGTTCGAAGCTAGCAAG";
        let s1 = format!("{exon1}{intron1}{exon1}");
        let s2 = format!("{exon2}{intron2}{exon2}");
        // Include identical duplicates/followers to also exercise the n_followers > 0 preservation path
        let fasta = format!(">H1\n{s1}\n>H2\n{s2}\n>H3\n{s1}\n>H4\n{s2}\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Hybrid));
        let comp = &ledger.components[0];
        let max_pcod = comp
            .columns
            .iter()
            .map(|p| p.coding_posterior)
            .fold(0.0f64, f64::max);
        assert!(
            max_pcod > 0.6,
            "Hybrid cohort with wobble-diverged exons must retain high coding_posterior, got max={max_pcod}"
        );

        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let hnex = crate::storage::write_hnex_str(&arch);
        let arch_hnex = crate::storage::read_hnex_str(&hnex).unwrap();
        let led_hnex = arch_hnex.to_ledger();
        let max_pcod_hnex = led_hnex.components[0]
            .columns
            .iter()
            .map(|p| p.coding_posterior)
            .fold(0.0f64, f64::max);
        assert!(
            (max_pcod_hnex - max_pcod).abs() < 1e-2,
            "coding_posterior must survive .hnex roundtrip: {max_pcod} vs {max_pcod_hnex}"
        );

        let tmp_hdb = std::env::temp_dir().join("squint_test_hybrid_pcod.hdb");
        crate::storage::write_hdb_file(&tmp_hdb, &arch).unwrap();
        let arch_hdb = crate::storage::read_hdb_file(&tmp_hdb).unwrap();
        let _ = std::fs::remove_file(&tmp_hdb);
        let led_hdb = arch_hdb.to_ledger();
        let max_pcod_hdb = led_hdb.components[0]
            .columns
            .iter()
            .map(|p| p.coding_posterior)
            .fold(0.0f64, f64::max);
        assert!(
            (max_pcod_hdb - max_pcod).abs() < 1e-2,
            "coding_posterior must survive .hdb roundtrip: {max_pcod} vs {max_pcod_hdb}"
        );
    }

    #[test]
    fn test_subset_lca_owner_and_is_hdb_sdb_atomic() {
        let gjd2_raw =
            std::fs::read_to_string("docs/examples/tetrapod_gjd2_phase_transition.faa").unwrap();
        let (seqs, _) = parse_sequences_str(&gjd2_raw);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);

        // Write to a .sdb extension and verify is_hdb_file detects it via 16-byte header
        let tmp_sdb = std::env::temp_dir().join("squint_test_atomic.sdb");
        crate::storage::write_hdb_file(&tmp_sdb, &arch).unwrap();
        assert!(
            crate::storage::is_hdb_file(&tmp_sdb),
            "is_hdb_file must recognize .sdb SQLite archives"
        );
        // Atomic overwrite of an existing .sdb file must succeed cleanly
        crate::storage::write_hdb_file(&tmp_sdb, &arch).unwrap();
        let loaded = crate::storage::read_archive_auto(&tmp_sdb).unwrap();
        let _ = std::fs::remove_file(&tmp_sdb);
        assert_eq!(loaded.seqs.len(), arch.seqs.len());

        // Subset to 4 taxa spanning both sides of the GJD2 bubble and check LineagePrivate leaf ownership
        let sub_taxa = vec![
            arch.seqs[0].name.clone(),
            arch.seqs[1].name.clone(),
            arch.seqs[arch.seqs.len() - 2].name.clone(),
            arch.seqs[arch.seqs.len() - 1].name.clone(),
        ];
        let spec = crate::storage::SubsetSpec {
            component_id: Some(0),
            clade: None,
            taxa: Some(sub_taxa),
            region: None,
            global_core_only: false,
        };
        let sub = crate::storage::subset_archive(&arch, &spec).unwrap();
        let comp = &sub.components[0];
        let leaf_ids: std::collections::HashSet<usize> = comp
            .tree_nodes
            .iter()
            .filter(|n| n.is_leaf)
            .map(|n| n.node_id)
            .collect();
        for blk in &comp.blocks {
            if blk.scale == crate::multiseq::ColumnScale::LineagePrivate {
                assert!(
                    leaf_ids.contains(&blk.owner_node_id),
                    "Subset LineagePrivate block must be owned by its surviving leaf node, got owner={}",
                    blk.owner_node_id
                );
            }
        }
    }

    #[test]
    fn test_detect_seq_mode_frame2_and_iupac_bdhv() {
        // 9-mer "TAACTAAGC" repeated 15x:
        //   Frame 0: TAA (stop), CTA, AGC -> 15 stops
        //   Frame 1: AAC, TAA (stop), GCT -> 15 stops
        //   Frame 2: ACT (Thr), AAG (Lys), CTA (Leu) -> 0 stops
        let f2_seq = "TAACTAAGC".repeat(15);
        let raw_f2 = vec![
            RawSeq {
                id: "S1".to_string(),
                raw_bytes: f2_seq.as_bytes().to_vec(),
            },
            RawSeq {
                id: "S2".to_string(),
                raw_bytes: f2_seq.as_bytes().to_vec(),
            },
        ];
        let gc = GeneticCode::for_cohort(&raw_f2);
        assert_eq!(
            crate::alphabet::detect_seq_mode(&raw_f2, &gc),
            SeqMode::Codon,
            "detect_seq_mode must recognize stop-free frame 2 over stopped frames 0 and 1"
        );

        // DNA cohort with IUPAC B, D, H, V ambiguities must not be misclassified as Protein
        let dna_iupac = "ACGTACGTBDHVACGTACGTBDHVACGTACGTBDHVTAATAG";
        let raw_dna = vec![
            RawSeq {
                id: "D1".to_string(),
                raw_bytes: dna_iupac.as_bytes().to_vec(),
            },
            RawSeq {
                id: "D2".to_string(),
                raw_bytes: dna_iupac.as_bytes().to_vec(),
            },
        ];
        let gc_dna = GeneticCode::for_cohort(&raw_dna);
        assert!(
            crate::alphabet::detect_seq_mode(&raw_dna, &gc_dna).is_dna_alphabet(),
            "DNA containing IUPAC B/D/H/V must be classified as DNA/Codon, not Protein"
        );
    }

    #[test]
    fn test_extract_alignable_islands_embedded_and_divergent() {
        use crate::storage::{
            extract_alignable_islands, write_islands_bed_str, write_islands_fasta_str,
            write_islands_tsv_str, HierarchicalArchive, IslandsSpec,
        };

        // 1. Two conserved protein domains embedded inside unrelated divergent flanks + divergent linker
        let dom1 = "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGR";
        let dom2 = "FWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQL";
        // Deterministic unrelated non-homologous pseudo-random flank/linker sequences
        let mk_rand = |mut seed: u64, len: usize| -> String {
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let idx = ((seed >> 33) as usize) % 20;
                s.push(AA_CHARS[idx] as char);
            }
            s
        };
        let s1 = format!("{}{}{}{}{}", mk_rand(11, 35), dom1, mk_rand(22, 40), dom2, mk_rand(33, 30));
        let s2 = format!("{}{}{}{}{}", mk_rand(44, 25), dom1, mk_rand(55, 45), dom2, mk_rand(66, 35));
        let s3 = format!("{}{}{}{}{}", mk_rand(77, 40), dom1, mk_rand(88, 35), dom2, mk_rand(99, 25));
        // Also insert a 1-aa private insertion into dom1 in s4 to test max_gap_cols bridging
        let mut dom1_ins = dom1.to_string();
        dom1_ins.insert(25, 'W');
        let s4 = format!("{}{}{}{}{}", mk_rand(111, 30), dom1_ins, mk_rand(222, 38), dom2, mk_rand(333, 28));

        let fasta = format!(">T1\n{s1}\n>T2\n{s2}\n>T3\n{s3}\n>T4\n{s4}\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        assert_eq!(ledger.components.len(), 1);
        let arch = HierarchicalArchive::from_ledger(&ledger);

        // Strict contiguous islands (min_cols = 10)
        let strict = extract_alignable_islands(
            &arch,
            &IslandsSpec {
                global_core_only: true,
                min_cols: 10,
                ..IslandsSpec::default()
            },
        );
        assert!(
            strict.len() >= 2,
            "Expected at least 2 alignable islands for the two embedded domains, got {}",
            strict.len()
        );
        // Verify exact coordinate slicing invariant: raw_seq[char_start0..char_end0] == unaligned_seq
        let raw_by_name: std::collections::HashMap<_, _> =
            [("T1", &s1), ("T2", &s2), ("T3", &s3), ("T4", &s4)]
                .into_iter()
                .collect();
        for isl in &strict {
            assert_eq!(isl.num_taxa, 4);
            assert!(isl.mean_fine_posterior > 0.8);
            for t in &isl.taxa {
                let expected = &raw_by_name[t.seq_name.as_str()][t.char_start_0based..t.char_end_0based];
                assert_eq!(t.unaligned_seq, expected, "BED/coordinate slice mismatch for {}", t.seq_name);
                assert_eq!(t.token_start_1based, t.char_start_0based + 1);
                assert_eq!(t.token_end_1based, t.char_end_0based);
            }
        }

        // Bridging max_gap_cols = 2 should stitch dom1 across T4's 1-aa private insertion into 2 islands total
        let bridged = extract_alignable_islands(
            &arch,
            &IslandsSpec {
                global_core_only: true,
                min_cols: 10,
                max_gap_cols: 2,
                ..IslandsSpec::default()
            },
        );
        assert_eq!(
            bridged.len(),
            2,
            "Bridging <=2 private cols should yield exactly 2 domain islands, got {}",
            bridged.len()
        );
        // Verify formatters emit valid non-empty TSV, BED6, and FASTA
        let tsv = write_islands_tsv_str(&bridged);
        let bed = write_islands_bed_str(&bridged);
        let fa = write_islands_fasta_str(&bridged);
        assert_eq!(tsv.lines().count(), 3); // header + 2 islands
        assert_eq!(bed.lines().count(), 8); // 2 islands * 4 taxa
        assert!(fa.contains("island=0") && fa.contains("island=1"));

        // 2. Completely unrelated sequences must report 0 alignable islands (clean abstention)
        let decoy_fa = format!(
            ">D1\n{}\n>D2\n{}\n>D3\n{}\n",
            mk_rand(1001, 120),
            mk_rand(2002, 120),
            mk_rand(3003, 120)
        );
        let (d_seqs, _) = parse_sequences_str(&decoy_fa);
        let d_ledger = analyze_unaligned_cohort(&d_seqs, Some(SeqMode::Protein));
        let d_arch = HierarchicalArchive::from_ledger(&d_ledger);
        let d_islands = extract_alignable_islands(&d_arch, &IslandsSpec::default());
        assert!(
            d_islands.is_empty(),
            "Unrelated decoys must yield 0 alignable islands, got {}",
            d_islands.len()
        );

        // 3. CladeLocalFine vs GlobalFine filtering on TGFB2 pro-domain
        let tgfb2_raw =
            std::fs::read_to_string("docs/examples/tetrapod_tgfb2_prodomain.faa").unwrap();
        let (t_seqs, _) = parse_sequences_str(&tgfb2_raw);
        let t_ledger = analyze_unaligned_cohort(&t_seqs, Some(SeqMode::Protein));
        let t_arch = HierarchicalArchive::from_ledger(&t_ledger);
        let all_isl = extract_alignable_islands(&t_arch, &IslandsSpec::default());
        let core_isl = extract_alignable_islands(
            &t_arch,
            &IslandsSpec {
                global_core_only: true,
                ..IslandsSpec::default()
            },
        );
        assert!(
            all_isl.len() > core_isl.len(),
            "Expected CladeLocalFine islands in TGFB2 beyond GlobalFine: all={}, core={}",
            all_isl.len(),
            core_isl.len()
        );
    }

    #[test]
    fn test_hybrid_banded_corridor_backward_matches_full_grid() {
        use crate::hybrid::{
            candidate_hybrid_regimes, compute_hybrid_ln_path_partition, get_hybrid_global_tables,
            run_hybrid_fb_corridor, TripletCache,
        };
        use crate::transducer::{precompute_local_coarse_tilts, CorridorBounds, PreparedSeq, PRIOR_MEAN_LEN};

        let gc = GeneticCode::standard();
        let exon1 = "GCTGGACCTACTGTTCTTCGTTCTGCTGGACCTACTGTTCTTCGTTCTTTCTACCACAACGACGAA";
        let exon2 = "GCCGGGCCCACCGTCCTCCGCTCCGCAAGGCCAACAGTACTACGATCATTTTATCATAATGATGAG";
        let intron1 = "GTAAGTCTAGCTGATCGATCGATCGTAGCTAG";
        let intron2 = "GTACGTCTCGCTAATCGATCAATCGAAGCTAG";
        let s1 = format!("{exon1}{intron1}{exon1}");
        let s2 = format!("{exon2}{intron2}{exon2}");
        let rx = RawSeq { id: "X".to_string(), raw_bytes: s1.as_bytes().to_vec() };
        let ry = RawSeq { id: "Y".to_string(), raw_bytes: s2.as_bytes().to_vec() };
        let px = PreparedSeq::new(EncodedSeq::from_raw(&rx, SeqMode::Hybrid, &gc), &gc);
        let py = PreparedSeq::new(EncodedSeq::from_raw(&ry, SeqMode::Hybrid, &gc), &gc);
        let tables = get_hybrid_global_tables(&gc);
        let tx = TripletCache::for_x(&px, &tables);
        let ty = TripletCache::for_y(&py, &tables);
        let lx = px.seq.len();
        let ly = py.seq.len();
        let local_coarse_x = precompute_local_coarse_tilts(&px.seq, &tables.dna_coarse_copulas[1], 4);

        // Build a narrow staircase diagonal band (width 18) where j_hi[i+1] > j_hi[i] on nearly every row
        let band = CorridorBounds::diagonal_band(lx, ly, 18);
        let full = CorridorBounds::full(lx, ly);

        let fb_band = run_hybrid_fb_corridor(&px, &py, &band, &tx, &ty, &local_coarse_x, &tables, 1, PRIOR_MEAN_LEN, true);
        let fb_full = run_hybrid_fb_corridor(&px, &py, &full, &tx, &ty, &local_coarse_x, &tables, 1, PRIOR_MEAN_LEN, true);

        // Banded log-likelihood must be strictly finite and very close to full-grid (diagonal pair)
        assert!(fb_band.ln_prob_y_given_x.is_finite());
        assert!(
            (fb_band.ln_prob_y_given_x - fb_full.ln_prob_y_given_x).abs() < 1.0,
            "Diagonal staircase corridor ln_prob {} diverged from full grid {}",
            fb_band.ln_prob_y_given_x,
            fb_full.ln_prob_y_given_x
        );
        // Sum of posterior diagonal fine match mass along each row x must match full grid closely
        let row_sums = |cor: &CorridorBounds, arr: &[f64]| -> Vec<f64> {
            (0..lx)
                .map(|r| {
                    let lo = cor.emit_lo[r];
                    let hi = cor.emit_hi[r];
                    let base = cor.emit_offset[r];
                    (lo..hi).map(|j| arr[base + (j - lo)]).sum()
                })
                .collect()
        };
        let cov_band = row_sums(&band, &fb_band.post_fine_banded);
        let cov_full = row_sums(&full, &fb_full.post_fine_banded);
        let mean_diff_fine: f64 = cov_band
            .iter()
            .zip(cov_full.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / (lx as f64);
        assert!(
            mean_diff_fine < 0.03,
            "Staircase banded fine posterior diverged from full grid: mean_abs_diff={mean_diff_fine:.4}"
        );

        // Verify HYBRID_PATH_CACHE differentiates distinct prior_mean_len values
        let reg = candidate_hybrid_regimes()[0];
        let z_short = compute_hybrid_ln_path_partition(lx, ly, 0, reg, 80.0);
        let z_long = compute_hybrid_ln_path_partition(lx, ly, 0, reg, 1200.0);
        assert!(
            (z_short - z_long).abs() > 1e-4,
            "HYBRID_PATH_CACHE must not collide across distinct prior_mean_len values: {z_short} vs {z_long}"
        );
    }

    #[test]
    fn test_genetic_code_table_id_cache_isolation_and_archive_roundtrip() {
        use crate::hybrid::get_hybrid_global_tables;
        use crate::multiseq::analyze_unaligned_cohort_with_gcode;
        use crate::storage::{read_hdb_file, read_hnex_str, subset_archive, write_hdb_file, write_hnex_str, HierarchicalArchive, SubsetSpec};
        use crate::transducer::get_global_regime_tables;

        let gc1 = GeneticCode::from_table_id(1).unwrap();
        let gc2 = GeneticCode::from_table_id(2).unwrap();
        let gc4 = GeneticCode::from_table_id(4).unwrap();
        assert_eq!((gc1.table_id, gc1.num_sense), (1, 61));
        assert_eq!((gc2.table_id, gc2.num_sense), (2, 60));
        assert_eq!((gc4.table_id, gc4.num_sense), (4, 62));

        // Verify global regime tables and hybrid tables stay strictly isolated between Table 2 (60) and Table 4 (62)
        let t2 = get_global_regime_tables(SeqMode::Codon, &gc2);
        let t4 = get_global_regime_tables(SeqMode::Codon, &gc4);
        assert_eq!(t2.k_alpha, 60);
        assert_eq!(t4.k_alpha, 62);
        assert_eq!(t2.copulas[0].len(), 60 * 60);
        assert_eq!(t4.copulas[0].len(), 62 * 62);
        let h2 = get_hybrid_global_tables(&gc2);
        let h4 = get_hybrid_global_tables(&gc4);
        assert_eq!(h2.n_sense, 60);
        assert_eq!(h4.n_sense, 62);

        // Build a vertebrate mitochondrial coding cohort with TGA (Trp), ATA (Met), and terminal AGA (Stop)
        let mut s1 = String::new();
        for i in 0..35 {
            s1.push_str(match i % 5 {
                0 => "TGA",
                1 => "ATA",
                2 => "GCT",
                3 => "TTC",
                _ => "CAG",
            });
        }
        s1.push_str("AGA"); // Vertebrate mito terminal stop
        let mut s2 = s1.clone();
        s2.replace_range(6..9, "GCC");
        let s3 = s1.clone();
        let fasta = format!(">M1\n{s1}\n>M2\n{s2}\n>M3\n{s3}\n");
        let (seqs, _) = parse_sequences_str(&fasta);

        let ledger = analyze_unaligned_cohort_with_gcode(&seqs, Some(SeqMode::Codon), Some(gc2));
        assert_eq!(ledger.genetic_code_id, 2);
        let arch = HierarchicalArchive::from_ledger(&ledger);
        assert_eq!(arch.genetic_code_id, 2);
        assert_eq!(arch.genetic_code().num_sense, 60);

        // .hnex roundtrip preserves genetic_code_id = 2
        let hnex = write_hnex_str(&arch);
        let arch_hnex = read_hnex_str(&hnex).unwrap();
        assert_eq!(arch_hnex.genetic_code_id, 2);
        assert_eq!(arch_hnex.genetic_code().num_sense, 60);

        // .hdb roundtrip + subset + ASR all honor genetic_code_id = 2 without panicking on 60 vs 62 dim
        let tmp_hdb = std::env::temp_dir().join("squint_test_gcode2.hdb");
        write_hdb_file(&tmp_hdb, &arch).unwrap();
        let arch_hdb = read_hdb_file(&tmp_hdb).unwrap();
        let _ = std::fs::remove_file(&tmp_hdb);
        assert_eq!(arch_hdb.genetic_code_id, 2);
        let sub = subset_archive(
            &arch_hdb,
            &SubsetSpec {
                taxa: Some(vec!["M1".to_string(), "M2".to_string()]),
                ..SubsetSpec::default()
            },
        )
        .unwrap();
        assert_eq!(sub.genetic_code_id, 2);
        let reps = crate::ancestors::reconstruct_ancestors(
            &arch_hdb,
            &crate::ancestors::AncestorsOptions::with_defaults(),
        )
        .unwrap();
        assert_eq!(reps[0].nodes.len(), 2);
        assert!(reps[0].log_likelihood.is_finite());
    }

    #[test]
    fn test_validate_archive_rejects_cyclic_nodes_oob_and_preserves_utf8() {
        use crate::storage::{read_hnex_str, write_hnex_str, HierarchicalArchive};

        // 1. Cyclic NODE graph must return Err (never stack overflow)
        let cyclic_hnex = "#NEXUS\nBEGIN HOMOLOGY;\n\
            META version=1 mode=protein mito_tga_trp=false gcode=1 raw_null_nats=10.0 prov_nats=5.0 net_gain_nats=5.0 nseqs=1 ncomps=1;\n\
            SEQ id=0 name=\"A\" comp=0 local=0 orig_offset=0 len=4 raw=\"ACDE\";\n\
            COMP id=0 root=0 n_cols=4 n_global=4 n_clade=0 n_priv=0 mean_p_core=1.0 seq_ids=\"0\" newick=\"(A);\";\n\
            NODE comp=0 id=0 leaf=false label=\"N0\" left=1 right=1 len_l=0.1 len_r=0.1 seq=-;\n\
            NODE comp=0 id=1 leaf=false label=\"N1\" left=0 right=0 len_l=0.1 len_r=0.1 seq=-;\n\
            END;\n";
        let err_cyc = read_hnex_str(cyclic_hnex).unwrap_err();
        assert!(
            err_cyc.contains("Cycle"),
            "Expected cyclic tree rejection, got: {err_cyc}"
        );

        // 2. Untrusted huge col_len must be rejected before allocating Vec
        let oom_hnex = "#NEXUS\nBEGIN HOMOLOGY;\n\
            META version=1 mode=protein mito_tga_trp=false gcode=1 raw_null_nats=10.0 prov_nats=5.0 net_gain_nats=5.0 nseqs=1 ncomps=1;\n\
            SEQ id=0 name=\"A\" comp=0 local=0 orig_offset=0 len=4 raw=\"ACDE\";\n\
            COMP id=0 root=0 n_cols=4 n_global=4 n_clade=0 n_priv=0 mean_p_core=1.0 seq_ids=\"0\" newick=\"A;\";\n\
            NODE comp=0 id=0 leaf=true label=\"A\" left=- right=- len_l=0.0 len_r=0.0 seq=0;\n\
            BLOCK comp=0 id=0 col_start=0 col_len=999999999 scale=GlobalFine owner=0 segs=\"0:0:0:4\" p_fine=\"1\" p_bub=\"0\";\n\
            END;\n";
        let err_oom = read_hnex_str(oom_hnex).unwrap_err();
        assert!(
            err_oom.contains("exceeds safe limit"),
            "Expected safe-limit rejection on huge col_len, got: {err_oom}"
        );

        // 3. Multi-byte UTF-8 taxon names must round-trip losslessly through .hnex without Latin-1 mojibake
        let utf8_name = "Homo_sápiens_αβ";
        let fasta = format!(
            ">{utf8_name}\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS\n>Mus_müsculus\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQA\n"
        );
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = HierarchicalArchive::from_ledger(&ledger);
        let hnex = write_hnex_str(&arch);
        let loaded = read_hnex_str(&hnex).unwrap();
        assert!(
            loaded.seqs.iter().any(|s| s.name == utf8_name),
            "UTF-8 taxon name corrupted during .hnex roundtrip: {:?}",
            loaded.seqs.iter().map(|s| &s.name).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_phylip_sequential_multiline_parsing() {
        let phylip = " 3 30\n\
TaxonA    ACDEFGHIKL\n\
MNPQRSTVWY\n\
ACDEFGHIKL\n\
TaxonB    ACDEFGHIKM\n\
MNPQRSTVWY\n\
ACDEFGHIKM\n\
TaxonC    ACDEFGHIKL\n\
MNPQRSTVWF\n\
ACDEFGHIKL\n";
        let (raw_seqs, aligned) = parse_sequences_str(phylip);
        assert_eq!(raw_seqs.len(), 3);
        assert_eq!(aligned.len(), 3);
        assert_eq!(raw_seqs[0].id, "TaxonA");
        assert_eq!(
            std::str::from_utf8(&raw_seqs[0].raw_bytes).unwrap(),
            "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        );
        assert_eq!(
            std::str::from_utf8(&raw_seqs[1].raw_bytes).unwrap(),
            "ACDEFGHIKMMNPQRSTVWYACDEFGHIKM"
        );
        assert_eq!(
            std::str::from_utf8(&raw_seqs[2].raw_bytes).unwrap(),
            "ACDEFGHIKLMNPQRSTVWFACDEFGHIKL"
        );
    }

    #[test]
    fn test_frameshift_terminal_delcod2_guarded() {
        // A clean coding sequence with 2 extra terminal bases should NOT trigger an unlogged DelCod2 'N' splice at the terminus
        let gc = GeneticCode::standard();
        let mut template = String::new();
        for c in 0..45 {
            template.push_str(&gc.codon_to_string(((c * 13 + 7) % gc.num_sense) as u8));
        }
        let with_tail = format!("{template}GC");
        let r_ref = RawSeq { id: "Ref".to_string(), raw_bytes: template.as_bytes().to_vec() };
        let r_tar = RawSeq { id: "Tar".to_string(), raw_bytes: with_tail.as_bytes().to_vec() };
        let enc_ref = EncodedSeq::from_raw(&r_ref, SeqMode::Codon, &gc);
        let enc_tar = EncodedSeq::from_raw(&r_tar, SeqMode::Codon, &gc);
        if let Some((repaired, events, _)) = crate::transducer::attempt_frameshift_repair(&enc_ref, &enc_tar, &gc) {
            // If repaired at all, there must be no unlogged 'N' imputed at the terminal codon
            let has_n = repaired.token_ascii.contains(&b'N');
            assert!(
                !has_n || events.iter().any(|e| e.edit_kind == "del_cod2"),
                "Terminal DelCod2 must never splice 'N' without logging a del_cod2 FrameshiftEvent"
            );
        }
    }

    #[test]
    fn test_protein_asr_unit_flux_and_fast_ml_opt() {
        let fasta = ">A\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRA\n\
                     >B\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRS\n\
                     >C\nMRILFAAILITFLSGCQAKIEQAIETDPDPDLRQQTDWQAGQRWEMALGRYWDYMRWVQTMADQVQDDLLSSQITQELKA\n\
                     >D\nMRILFAAILITFLSGCQAKIEQAIETDPDPDLRQQTDWQAGQRWEMALGRYWDYMRWVQTMADQVQDDLLSSQITQELKS\n\
                     >E\nMKILWAAILVTFLAGCQAKIEQAVETEPDPELRQQTEWQSGQRWEMALGRFWDYMRWVQTLADQVQEELLSSQITQELRA\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let reps_no_opt = crate::ancestors::reconstruct_ancestors(
            &arch,
            &crate::ancestors::AncestorsOptions {
                fixed_tree_newick: None,
                component_id: None,
                optimize_branch_lengths: false,
            },
        )
        .unwrap();
        let reps_opt = crate::ancestors::reconstruct_ancestors(
            &arch,
            &crate::ancestors::AncestorsOptions::with_defaults(),
        )
        .unwrap();
        assert!(reps_opt[0].log_likelihood.is_finite());
        assert!(
            reps_opt[0].log_likelihood >= reps_no_opt[0].log_likelihood - 1e-4,
            "ML branch optimization must not decrease log-likelihood: opt={} vs init={}",
            reps_opt[0].log_likelihood,
            reps_no_opt[0].log_likelihood
        );
    }

    #[test]
    fn test_utf8_bom_fasta_and_nexus_parsing() {
        let bom_fasta = "\u{FEFF}>FirstTaxon\nACGTACGTACGT\n>SecondTaxon\nACGTACGTACGA\n";
        let (seqs, _) = parse_sequences_str(bom_fasta);
        assert_eq!(seqs.len(), 2, "UTF-8 BOM must not drop the first FASTA record");
        assert_eq!(seqs[0].id, "FirstTaxon");
        assert_eq!(seqs[1].id, "SecondTaxon");

        let bom_nex = "\u{FEFF}#NEXUS\nBEGIN DATA;\nDIMENSIONS NTAX=2 NCHAR=12;\nFORMAT DATATYPE=DNA;\nMATRIX\nT1 ACGTACGTACGT\nT2 ACGTACGTACGA\n;\nEND;\n";
        let (nseqs, _) = parse_sequences_str(bom_nex);
        assert_eq!(nseqs.len(), 2, "UTF-8 BOM must not break NEXUS detection");
        assert_eq!(nseqs[0].id, "T1");
    }

    #[test]
    fn test_gcode_mito_ambiguous_error_and_wasm_gcode_api() {
        let err = GeneticCode::parse_spec("mito").unwrap_err();
        assert!(
            err.contains("vert-mito") && err.contains("mito-tga"),
            "Ambiguous 'mito' spec should guide users to table 2 vs 4, got: {err}"
        );
        // Vertebrate mitochondrial sequences with TGA=Trp and ATA=Met
        let fasta = ">M1\nATGTGAGCAATAATGGCTTTTAAATGAGCAATAATGGCTTTTAAATGAGCAATAATGGCT\n\
                     >M2\nATGTGAGCAATAATGGCTTTCAAGTGAGCAATAATGGCTTTCAAGTGAGCAATAATGGCT\n";
        let s0 = crate::inspect_stage0_json_with_gcode(fasta, "codon", false, "2").unwrap();
        let s0_v: serde_json::Value = serde_json::from_str(&s0).unwrap();
        assert_eq!(s0_v["genetic_code_id"], 2);
        let (aln_json, arch) =
            crate::align_cohort_with_archive_opts_gcode(fasta, "codon", false, false, "2").unwrap();
        assert_eq!(arch.genetic_code_id, 2);
        assert!(aln_json.contains("\"genetic_code_id\":2"));
    }

    #[test]
    fn test_uniform_5prime_clipped_codon_cohort_reencodes_in_phase() {
        // 3 homologous sequences all clipped by 1 nt at 5' end (phase 1 is stop-free, frame 0 has 30 TAA stops).
        // Leading 'T' + 30x "AAGCTAGGCGAT" => frame 1: AAG(K) CTA(L) GGC(G) GAT(D) (0 stops),
        // frame 0: TAA(STOP) GCT AGG CGA repeated 30 times!
        let mut orf1 = String::new();
        for _ in 0..30 {
            orf1.push_str("AAGCTAGGCGAT");
        }
        let s1 = format!("T{orf1}");
        let s2 = format!("T{}", orf1.replacen("GGC", "GGT", 4));
        let s3 = format!("T{}", orf1.replacen("GAT", "GAC", 4));
        let fasta = format!(">A\n{s1}\n>B\n{s2}\n>C\n{s3}\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let gc = GeneticCode::standard();
        assert_eq!(crate::alphabet::detect_seq_mode(&seqs, &gc), SeqMode::Codon);
        let ledger = analyze_unaligned_cohort(&seqs, None);
        assert_eq!(ledger.mode, SeqMode::Codon);
        assert_eq!(ledger.components.len(), 1);
        let comp = &ledger.components[0];
        // All 3 sequences must have been phase-clipped cleanly into frame 1 (no frame-0 TAA stops left)
        assert_eq!(comp.frameshifts_repaired.len(), 3);
        assert!(comp
            .frameshifts_repaired
            .iter()
            .all(|e| e.edit_kind == "phase_clip" && e.phase_shift == 1));
        for (_, unaln) in &comp.unaligned_seqs {
            assert!(unaln.starts_with("AAGCTA"), "Expected frame-1 ORF, got prefix {}", &unaln[..12]);
        }
        // Lossless original input preserved
        assert_eq!(comp.orig_input_seqs[0].1, s1);
    }

    #[test]
    fn test_crafted_archives_rejected_cleanly_no_panic() {
        let fasta = ">A\nACGTACGTACGTACGTACGT\n>B\nACGTACGTACGTACGTACGA\n>C\nACGTACGTACGTACGTACGG\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Dna));
        let base_arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        assert!(crate::storage::validate_archive(&base_arch).is_ok());

        // 1. Missing root_node_id
        let mut bad_root = base_arch.clone();
        bad_root.components[0].root_node_id = 999;
        assert!(crate::storage::validate_archive(&bad_root).is_err());

        // 2. Tree node with two parents
        let mut two_parents = base_arch.clone();
        if let Some(root_rec) = two_parents.components[0]
            .tree_nodes
            .iter_mut()
            .find(|n| !n.is_leaf)
        {
            root_rec.right_node_id = root_rec.left_node_id;
        }
        assert!(crate::storage::validate_archive(&two_parents).is_err());

        // 3. Block segment seq_id mismatch with comp.seq_ids[local_seq_idx]
        let mut bad_seg_sid = base_arch.clone();
        bad_seg_sid.components[0].blocks[0].segments[0].seq_id = 1;
        assert!(crate::storage::validate_archive(&bad_seg_sid).is_err());

        // 4. Block segment span != blk.col_len
        let mut bad_span = base_arch.clone();
        if bad_span.components[0].blocks[0].col_len > 1 {
            bad_span.components[0].blocks[0].segments[0].end_pos -= 1;
            assert!(crate::storage::validate_archive(&bad_span).is_err());
        }

        // 5. Duplicate COMP in .hnex
        let hnex = crate::storage::write_hnex_str(&base_arch);
        let dup_comp_line = hnex
            .lines()
            .find(|l| l.trim_start().starts_with("COMP "))
            .unwrap()
            .to_string();
        let bad_hnex = hnex.replacen(&dup_comp_line, &format!("{dup_comp_line}\n{dup_comp_line}"), 1);
        assert!(crate::storage::read_hnex_str(&bad_hnex).is_err());

        // 6. subset_hdb_file validates and rejects corrupted .hdb cleanly without panicking
        #[cfg(not(target_arch = "wasm32"))]
        {
            let tmp = std::env::temp_dir().join(format!(
                "squint_r3_corrupt_{}.hdb",
                std::process::id()
            ));
            let mut bad_hdb_arch = base_arch.clone();
            bad_hdb_arch.components[0].root_node_id = 99;
            crate::storage::write_hdb_file(&tmp, &bad_hdb_arch).unwrap();
            let sub_res = crate::storage::subset_hdb_file(
                &tmp,
                &crate::storage::SubsetSpec {
                    taxa: Some(vec!["A".to_string(), "B".to_string()]),
                    ..Default::default()
                },
            );
            let _ = std::fs::remove_file(&tmp);
            assert!(sub_res.is_err(), "Corrupted .hdb must return Err from subset_hdb_file, not panic");
        }
    }

    #[test]
    fn test_newick_quoted_utf8_and_nonfinite_branch_rejected() {
        let fasta = ">café\nACGTACGTACGTACGTACGT\n>naïve\nACGTACGTACGTACGTACGA\n>plain\nACGTACGTACGTACGTACGG\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Dna));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);

        // Quoted UTF-8 Newick labels must decode cleanly (no Latin-1 mojibake)
        let ok_nwk = "(('café':0.1,'naïve':0.1):0.1,'plain':0.2);";
        let reps = crate::ancestors::reconstruct_ancestors(
            &arch,
            &crate::ancestors::AncestorsOptions {
                fixed_tree_newick: Some(ok_nwk.to_string()),
                component_id: None,
                optimize_branch_lengths: false,
            },
        );
        assert!(reps.is_ok(), "Quoted UTF-8 Newick should succeed: {:?}", reps.err());

        // Non-finite branch lengths ("inf", "NaN") must be rejected
        for bad_nwk in [
            "(('café':inf,'naïve':0.1):0.1,'plain':0.2);",
            "(('café':NaN,'naïve':0.1):0.1,'plain':0.2);",
        ] {
            let err = crate::ancestors::reconstruct_ancestors(
                &arch,
                &crate::ancestors::AncestorsOptions {
                    fixed_tree_newick: Some(bad_nwk.to_string()),
                    component_id: None,
                    optimize_branch_lengths: false,
                },
            );
            assert!(err.is_err(), "Non-finite Newick branch length must be rejected: {bad_nwk}");
        }
    }

    #[test]
    fn test_unrepaired_frameshift_cohort_keeps_coordinates_in_sync() {
        // Two sequences that both have interior frame-0 stops and no clean sister in any reading frame:
        // pairwise alignment must NOT mutate local clones out of sync with `comp_seqs`.
        let s1 = "ATGGCTTAAGCTATGGCTTAAGCTATGGCTTAAGCTATGGCTTAAGCTATGGCTTAAGCT";
        let s2 = "ATGGCTTAAGCTATGGCTTAAGCAATGGCTTAAGCTATGGCTTAAGCAATGGCTTAAGCT";
        let fasta = format!(">Dirty1\n{s1}A\n>Dirty2\n{s2}G\n");
        let (seqs, _) = parse_sequences_str(&fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Codon));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        assert!(
            crate::storage::validate_archive(&arch).is_ok(),
            "Archive from unrepaired dirty codon cohort must have synchronized coordinates"
        );
    }

    #[test]
    fn test_archive_validator_and_ancestors_tree_invariants() {
        let fasta = ">A\nACGTACGTACGTACGTACGT\n>B\nACGTACGTACGTACGTACGA\n>C\nACGTACGTACGTACGTACGG\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Dna));
        let base_arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);

        // 1. Reordered tree_nodes with contiguous node_ids still work cleanly in reconstruct_ancestors
        let mut reordered = base_arch.clone();
        reordered.components[0].tree_nodes.reverse();
        assert!(crate::storage::validate_archive(&reordered).is_ok());
        assert!(crate::ancestors::reconstruct_ancestors(
            &reordered,
            &crate::ancestors::AncestorsOptions {
                fixed_tree_newick: None,
                component_id: None,
                optimize_branch_lengths: false,
            }
        )
        .is_ok());

        // 2. Non-binary internal node (missing right child) must be rejected cleanly
        let mut unary_int = base_arch.clone();
        if let Some(nd) = unary_int.components[0]
            .tree_nodes
            .iter_mut()
            .find(|n| !n.is_leaf)
        {
            nd.right_node_id = None;
        }
        assert!(crate::storage::validate_archive(&unary_int).is_err());
        assert!(crate::ancestors::reconstruct_ancestors(
            &unary_int,
            &crate::ancestors::AncestorsOptions::with_defaults()
        )
        .is_err());

        // 3. Block column sum != num_columns must be rejected
        let mut bad_cols = base_arch.clone();
        bad_cols.components[0].num_columns += 1;
        assert!(crate::storage::validate_archive(&bad_cols).is_err());

        // 4. Out-of-bounds bubble interval must be rejected
        let mut bad_bub = base_arch.clone();
        let bub_root = bad_bub.components[0].root_node_id;
        bad_bub.components[0]
            .horizon_bubbles
            .push(crate::multiseq::HorizonBubbleReport {
                tree_merge_step: 1,
                split_node_id: bub_root,
                left_node_id: 0,
                right_node_id: 1,
                left_clade_size: 1,
                right_clade_size: 1,
                left_col_span: 5,
                right_col_span: 5,
                left_intervals: vec![(0, 0, 9999)],
                right_intervals: vec![(1, 0, 5)],
                dominant_biophys_class: None,
                macro_biophys_gain_nats: 0.0,
                delta_hydropathy: 0.0,
                delta_charge: 0.0,
                delta_gc: None,
                delta_purine: None,
            });
        assert!(crate::storage::validate_archive(&bad_bub).is_err());
    }

    #[test]
    fn test_frameshift_pair_null_uses_raw_pre_repair_sequence() {
        let gc = GeneticCode::standard();
        let mut orf = String::new();
        for c in 0..80 {
            orf.push_str(&gc.codon_to_string(((c * 17 + 3) % gc.num_sense) as u8));
        }
        // Insert 1 nt ('G') in the middle of seq_y to induce a +1 frameshift
        let mut fs_seq = orf.clone();
        fs_seq.insert(120, 'G');
        let rx = RawSeq { id: "X".to_string(), raw_bytes: orf.as_bytes().to_vec() };
        let ry = RawSeq { id: "Y".to_string(), raw_bytes: fs_seq.as_bytes().to_vec() };
        let ex = EncodedSeq::from_raw(&rx, SeqMode::Codon, &gc);
        let ey = EncodedSeq::from_raw(&ry, SeqMode::Codon, &gc);

        let bg_pi = crate::models::default_background_pi(SeqMode::Codon, &gc);
        let expected_raw_l0_x = SingleSeqNullProfile::compute_with_masks(
            &ex.tokens,
            &ex.ambig_masks,
            ex.alphabet_size(),
            &bg_pi,
        )
        .payload_nats
            + crate::transducer::geometric_len_nats(ex.len());
        let expected_raw_l0_y = SingleSeqNullProfile::compute_with_masks(
            &ey.tokens,
            &ey.ambig_masks,
            ey.alphabet_size(),
            &bg_pi,
        )
        .payload_nats
            + crate::transducer::geometric_len_nats(ey.len())
            + ((ey.nt_tokens.len() % 3) as f64) * 4.0f64.ln();

        let res = crate::transducer::evaluate_pair_homology(&ex, &ey, &gc, false);
        assert!(!res.frameshifts.is_empty(), "Expected frameshift repair on inserted nt");
        assert!(
            (res.null_joint_nats - (expected_raw_l0_x + expected_raw_l0_y)).abs() < 1e-6,
            "null_joint_nats ({}) must equal pre-repair raw L0(X)+L0(Y_raw) ({})",
            res.null_joint_nats,
            expected_raw_l0_x + expected_raw_l0_y
        );
    }

    #[test]
    fn test_fasta_question_mark_table2_fallback_and_hnex_align() {
        // 1. FASTA '?' stripped identically to PHYLIP/NEXUS
        let fa = ">Q1\nACGT??ACGT\n>Q2\nACGT--ACGT\n";
        let (seqs, _) = parse_sequences_str(fa);
        assert_eq!(seqs[0].raw_bytes.len(), 8);
        assert_eq!(seqs[1].raw_bytes.len(), 8);

        // 2. Table 2 internal AGA/AGG stop falls back to Arg (CGA) rather than Tyr (TAC)
        let gc2 = GeneticCode::vertebrate_mitochondrial();
        let raw = RawSeq { id: "M".to_string(), raw_bytes: b"ATGAGAGCT".to_vec() };
        let enc = EncodedSeq::from_raw(&raw, SeqMode::Codon, &gc2);
        assert!(enc.has_unambiguous_internal_stop);
        let fallback_aa = gc2.sense_to_aa[enc.tokens[1] as usize];
        assert_eq!(AA_CHARS[fallback_aa as usize], b'R', "Table 2 AGA stop fallback should map to Arg (R)");

        // 3. align_cohort_with_archive_opts_gcode accepts .hnex cleanly
        let (seqs2, _) = parse_sequences_str(">A\nACGTACGTACGTACGT\n>B\nACGTACGTACGTACGA\n");
        let ledger = analyze_unaligned_cohort(&seqs2, Some(SeqMode::Dna));
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let hnex = crate::storage::write_hnex_str(&arch);
        let res = crate::align_cohort_with_archive_opts_gcode(&hnex, "auto", false, false, "auto");
        assert!(res.is_ok(), "align_cohort should accept .hnex cleanly: {:?}", res.err());
    }

    #[test]
    fn test_region_subset_respects_component_and_hybrid_tilt_cache() {
        // 1. Duplicate taxon name across two components: --component + --region must match target component
        let fasta = ">Dup\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQT\n\
                     >A2\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQS\n\
                     >Dup\nMNVYPKDFHGRTLICSQWENMPYKFQHDGLIRTSVWCEPMNYAKFDHGRTLCSQWEPYKF\n\
                     >B2\nMNVYPKDFHGRTLICSQWENMPYKFQHDGLIRTSVWCEPMNYAKFDHGRTLCSQWEPYKW\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        if ledger.components.len() >= 2 {
            let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
            let sub = crate::storage::subset_archive(
                &arch,
                &crate::storage::SubsetSpec {
                    component_id: Some(1),
                    region: Some(("Dup".to_string(), 1, 10)),
                    ..Default::default()
                },
            );
            assert!(sub.is_ok(), "Region lookup with --component 1 must find Dup in component 1: {:?}", sub.err());
        }

        // 2. Hybrid mode tilt caching via PreparedSeq::local_coarse_locks
        let hfa = ">H1\nATGAAAGCGCTGGCCGGTTTTACCGATGAACAGTACCTGAAAGCCATGGACGAA\n\
                   >H2\nATGAAAGCCCTGGCTGGATTCACCGACGAGCAATACCTGAAGGCTATGGACGAG\n";
        let (hseqs, _) = parse_sequences_str(hfa);
        let hled = analyze_unaligned_cohort(&hseqs, Some(SeqMode::Hybrid));
        assert_eq!(hled.mode, SeqMode::Hybrid);
        assert_eq!(hled.components.len(), 1);
    }

    #[test]
    fn test_storage_render_limits_nan_and_euler_descendants() {
        use crate::storage::{
            ArchComponent, ArchSeq, BlockSegment, CollinearBlock, HierarchicalArchive,
            read_hnex_str, render_component_matrix, validate_archive,
        };
        use crate::multiseq::{ColumnScale, TreeNodeRecord};

        // 1. Parse-time cell-budget rejection: 10_000_000 cols x 100 seqs exceeds MAX_RENDER_CELLS (500M)
        let mut crafted = String::from("#NEXUS\nBEGIN HOMOLOGY;\n");
        crafted.push_str(
            "    META version=1 mode=dna mito_tga_trp=false gcode=1 raw_null_nats=0.0 prov_nats=0.0 net_gain_nats=0.0 nseqs=100 ncomps=1;\n",
        );
        for i in 0..100 {
            crafted.push_str(&format!(
                "    SEQ id={i} name=\"T{i}\" comp=0 local={i} orig_offset=0 len=1 raw=\"A\";\n"
            ));
        }
        let seq_ids_csv = (0..100).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        crafted.push_str(&format!(
            "    COMP id=0 root=0 n_cols=10000000 n_global=10000000 n_clade=0 n_priv=0 mean_p_core=1.0 seq_ids=\"{seq_ids_csv}\" newick=\"T0;\";\n"
        ));
        crafted.push_str(
            "    NODE comp=0 id=0 leaf=true label=\"T0\" left=- right=- len_l=0.0 len_r=0.0 seq=0;\n",
        );
        crafted.push_str(
            "    BLOCK comp=0 id=0 col_start=0 col_len=10000000 scale=global_fine owner=0 segs=\"\" p_fine=\"\" p_bub=\"\";\n",
        );
        crafted.push_str("END;\n");
        let parsed = read_hnex_str(&crafted);
        let err_msg = parsed.expect_err("10M cols empty-segment .hnex must be rejected before allocating render buffers");
        assert!(
            err_msg.contains("zero segments") || err_msg.contains("safe limit"),
            "Expected parse-time empty-segment/column limit error, got: {err_msg}"
        );

        // 2. Build a small valid 3-taxon archive with clade C=(A,B) and outgroup O
        let make_base = || HierarchicalArchive {
            format_version: 1,
            mode: SeqMode::Dna,
            mito_tga_trp: false,
            genetic_code_id: 1,
            raw_null_cohort_nats: 0.0,
            provenance_cohort_nats: 0.0,
            net_cohort_gain_nats: 0.0,
            seqs: vec![
                ArchSeq { seq_id: 0, name: "A".into(), comp_id: 0, local_seq_idx: 0, orig_offset: 0, seq_len: 4, raw_seq: "ACGT".into(), orig_input_seq: None },
                ArchSeq { seq_id: 1, name: "B".into(), comp_id: 0, local_seq_idx: 1, orig_offset: 0, seq_len: 2, raw_seq: "AC".into(), orig_input_seq: None },
                ArchSeq { seq_id: 2, name: "O".into(), comp_id: 0, local_seq_idx: 2, orig_offset: 0, seq_len: 2, raw_seq: "TT".into(), orig_input_seq: None },
            ],
            components: vec![ArchComponent {
                comp_id: 0,
                seq_ids: vec![0, 1, 2],
                root_node_id: 4,
                mean_core_posterior: 0.9,
                newick_tree: "((A:0.1,B:0.1)Clade_AB:0.2,O:0.2)Root;".into(),
                tree_nodes: vec![
                    TreeNodeRecord { node_id: 0, is_leaf: true, label: "A".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(0) },
                    TreeNodeRecord { node_id: 1, is_leaf: true, label: "B".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(1) },
                    TreeNodeRecord { node_id: 2, is_leaf: true, label: "O".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(2) },
                    TreeNodeRecord { node_id: 3, is_leaf: false, label: "Clade_AB".into(), left_node_id: Some(0), right_node_id: Some(1), len_left: 0.1, len_right: 0.1, local_seq_idx: None },
                    TreeNodeRecord { node_id: 4, is_leaf: false, label: "Root".into(), left_node_id: Some(3), right_node_id: Some(2), len_left: 0.2, len_right: 0.2, local_seq_idx: None },
                ],
                num_columns: 4,
                num_global_fine_cols: 0,
                num_clade_local_cols: 4,
                num_lineage_private_cols: 0,
                blocks: vec![
                    CollinearBlock {
                        block_id: 0,
                        col_start: 0,
                        col_len: 2,
                        scale: ColumnScale::CladeLocalFine,
                        owner_node_id: 3,
                        fine_posteriors: vec![0.9, 0.9],
                        bubble_posteriors: vec![0.0, 0.0],
                        coding_posteriors: vec![0.0, 0.0],
                        segments: vec![
                            BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 0, end_pos: 2 },
                            BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 0, end_pos: 2 },
                        ],
                    },
                    CollinearBlock {
                        block_id: 1,
                        col_start: 2,
                        col_len: 2,
                        scale: ColumnScale::CladeLocalFine,
                        owner_node_id: 3,
                        fine_posteriors: vec![0.9, 0.9],
                        bubble_posteriors: vec![0.0, 0.0],
                        coding_posteriors: vec![0.0, 0.0],
                        segments: vec![
                            BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 2, end_pos: 4 },
                        ],
                    },
                ],
                horizon_bubbles: Vec::new(),
                frameshifts_repaired: Vec::new(),
            }],
        };

        let base = make_base();
        assert!(validate_archive(&base).is_ok(), "Baseline archive should validate cleanly: {:?}", validate_archive(&base));

        // Euler-tour render check: for CladeLocalFine owned by Clade_AB (node 3),
        // B (in-clade, missing cols 2..4) gets '-', whereas O (outgroup) gets '.'!
        let mat = render_component_matrix(&base.components[0], &base.seqs, base.mode, true);
        assert_eq!(mat[0], ("A".to_string(), "ACGT".to_string()));
        assert_eq!(mat[1], ("B".to_string(), "AC--".to_string()));
        assert_eq!(mat[2], ("O".to_string(), "....".to_string()));

        // 3. NaN branch length / posterior rejected
        let mut bad_nan = make_base();
        bad_nan.components[0].tree_nodes[3].len_left = f64::NAN;
        assert!(validate_archive(&bad_nan).is_err(), "NaN branch length must fail validation");

        let mut bad_nan_p = make_base();
        bad_nan_p.components[0].blocks[0].fine_posteriors[0] = f64::NAN;
        assert!(validate_archive(&bad_nan_p).is_err(), "NaN fine_posterior must fail validation");

        // 4. Non-contiguous / overlapping col_start rejected
        let mut bad_col = make_base();
        bad_col.components[0].blocks[1].col_start = 1;
        assert!(validate_archive(&bad_col).is_err(), "Overlapping col_start must fail validation");

        // 5. Duplicate segment local_seq_idx in same block rejected
        let mut bad_dup = make_base();
        bad_dup.components[0].blocks[0].segments.push(BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 0, end_pos: 2 });
        assert!(validate_archive(&bad_dup).is_err(), "Duplicate segment local_seq_idx must fail validation");
    }

    #[test]
    fn test_extract_islands_no_allgap_cols_on_outgroup_private_bridge() {
        use crate::storage::{
            ArchComponent, ArchSeq, BlockSegment, CollinearBlock, HierarchicalArchive,
            IslandsSpec, extract_alignable_islands,
        };
        use crate::multiseq::{ColumnScale, TreeNodeRecord};

        // Two CladeLocalFine blocks owned by Clade_AB (node 3) separated by an outgroup-only
        // LineagePrivate block of length 10 owned by O (node 2).
        // Even with max_gap_cols = 2 (< 10), outgroup-only private cols should NOT prevent
        // bridging and must NOT inject all-gap columns into the extracted island MSA.
        let arch = HierarchicalArchive {
            format_version: 1,
            mode: SeqMode::Dna,
            mito_tga_trp: false,
            genetic_code_id: 1,
            raw_null_cohort_nats: 0.0,
            provenance_cohort_nats: 0.0,
            net_cohort_gain_nats: 0.0,
            seqs: vec![
                ArchSeq { seq_id: 0, name: "A".into(), comp_id: 0, local_seq_idx: 0, orig_offset: 0, seq_len: 8, raw_seq: "ACGTACGT".into(), orig_input_seq: None },
                ArchSeq { seq_id: 1, name: "B".into(), comp_id: 0, local_seq_idx: 1, orig_offset: 0, seq_len: 8, raw_seq: "ACGTACGT".into(), orig_input_seq: None },
                ArchSeq { seq_id: 2, name: "O".into(), comp_id: 0, local_seq_idx: 2, orig_offset: 0, seq_len: 10, raw_seq: "TTTTTTTTTT".into(), orig_input_seq: None },
            ],
            components: vec![ArchComponent {
                comp_id: 0,
                seq_ids: vec![0, 1, 2],
                root_node_id: 4,
                mean_core_posterior: 0.95,
                newick_tree: "((A:0.1,B:0.1)Clade_AB:0.2,O:0.2)Root;".into(),
                tree_nodes: vec![
                    TreeNodeRecord { node_id: 0, is_leaf: true, label: "A".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(0) },
                    TreeNodeRecord { node_id: 1, is_leaf: true, label: "B".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(1) },
                    TreeNodeRecord { node_id: 2, is_leaf: true, label: "O".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(2) },
                    TreeNodeRecord { node_id: 3, is_leaf: false, label: "Clade_AB".into(), left_node_id: Some(0), right_node_id: Some(1), len_left: 0.1, len_right: 0.1, local_seq_idx: None },
                    TreeNodeRecord { node_id: 4, is_leaf: false, label: "Root".into(), left_node_id: Some(3), right_node_id: Some(2), len_left: 0.2, len_right: 0.2, local_seq_idx: None },
                ],
                num_columns: 18,
                num_global_fine_cols: 0,
                num_clade_local_cols: 8,
                num_lineage_private_cols: 10,
                blocks: vec![
                    CollinearBlock {
                        block_id: 0,
                        col_start: 0,
                        col_len: 4,
                        scale: ColumnScale::CladeLocalFine,
                        owner_node_id: 3,
                        fine_posteriors: vec![0.95; 4],
                        bubble_posteriors: vec![0.0; 4],
                        coding_posteriors: vec![0.0; 4],
                        segments: vec![
                            BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 0, end_pos: 4 },
                            BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 0, end_pos: 4 },
                        ],
                    },
                    CollinearBlock {
                        block_id: 1,
                        col_start: 4,
                        col_len: 10,
                        scale: ColumnScale::LineagePrivate,
                        owner_node_id: 2,
                        fine_posteriors: vec![0.0; 10],
                        bubble_posteriors: vec![0.0; 10],
                        coding_posteriors: vec![0.0; 10],
                        segments: vec![
                            BlockSegment { local_seq_idx: 2, seq_id: 2, start_pos: 0, end_pos: 10 },
                        ],
                    },
                    CollinearBlock {
                        block_id: 2,
                        col_start: 14,
                        col_len: 4,
                        scale: ColumnScale::CladeLocalFine,
                        owner_node_id: 3,
                        fine_posteriors: vec![0.95; 4],
                        bubble_posteriors: vec![0.0; 4],
                        coding_posteriors: vec![0.0; 4],
                        segments: vec![
                            BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 4, end_pos: 8 },
                            BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 4, end_pos: 8 },
                        ],
                    },
                ],
                horizon_bubbles: Vec::new(),
                frameshifts_repaired: Vec::new(),
            }],
        };

        let islands = extract_alignable_islands(
            &arch,
            &IslandsSpec {
                min_cols: 4,
                min_taxa: 2,
                max_gap_cols: 2,
                ..Default::default()
            },
        );
        assert_eq!(islands.len(), 1, "Outgroup-only private block should bridge cleanly into 1 island");
        let isl = &islands[0];
        assert_eq!(isl.num_cols, 8, "Outgroup-only private cols must not inject all-gap columns");
        assert_eq!(isl.num_alignable_cols, 8);
        assert_eq!(isl.taxa.len(), 2);
        for t in &isl.taxa {
            assert_eq!(t.aligned_seq, "ACGTACGT");
        }
    }

    #[test]
    fn test_eval_ref_rejects_duplicate_names_and_handles_protein_stop_star() {
        // 1. Duplicate sequence names in reference or inferred must return None
        let ref_dup = vec![
            ("X".to_string(), b"AC-GT".to_vec()),
            ("X".to_string(), b"AC-GT".to_vec()),
        ];
        let inf_dup = vec![
            ("X".to_string(), "AC-GT".to_string()),
            ("X".to_string(), "AC-GT".to_string()),
        ];
        assert!(
            crate::evaluate_against_reference_msa(&ref_dup, &inf_dup, SeqMode::Dna, &[]).is_none(),
            "Duplicate sequence names must be rejected by evaluate_against_reference_msa"
        );

        // 2. Protein reference with '*' stop character must stay coordinate-synchronized
        let ref_prot = vec![
            ("P1".to_string(), b"MKV*L-WA".to_vec()),
            ("P2".to_string(), b"MKV-LAWA".to_vec()),
        ];
        let inf_prot = vec![
            ("P1".to_string(), "MKVL-WA".to_string()),
            ("P2".to_string(), "MKVLAWA".to_string()),
        ];
        let scores = crate::evaluate_against_reference_msa(&ref_prot, &inf_prot, SeqMode::Protein, &[]);
        assert!(scores.is_some(), "Protein ref with '*' should evaluate cleanly");
        let (prec, rec, f1, tc) = scores.unwrap();
        assert!(
            (prec - 1.0).abs() < 1e-9
                && (rec - 1.0).abs() < 1e-9
                && (f1 - 1.0).abs() < 1e-9
                && (tc - 1.0).abs() < 1e-9,
            "Expected perfect prec=rec=f1=tc=1.0 after filtering '*', got ({prec}, {rec}, {f1}, {tc})"
        );
    }

    #[test]
    fn test_hybrid_populates_segments_and_multicomp_fixed_tree_errors() {
        // 1. Hybrid pairwise analysis populates res.segments (non-empty on homologous pair)
        let gc = GeneticCode::standard();
        let raw_x = RawSeq {
            id: "H1".into(),
            raw_bytes: b"ATGAAAGCGCTGGCCGGTTTTACCGATGAACAGTACCTGAAAGCCATGGACGAA".to_vec(),
        };
        let raw_y = RawSeq {
            id: "H2".into(),
            raw_bytes: b"ATGAAAGCCCTGGCTGGATTCACCGACGAGCAATACCTGAAGGCTATGGACGAG".to_vec(),
        };
        let enc_x = EncodedSeq::from_raw(&raw_x, SeqMode::Hybrid, &gc);
        let enc_y = EncodedSeq::from_raw(&raw_y, SeqMode::Hybrid, &gc);
        let px = crate::transducer::PreparedSeq::new(enc_x, &gc);
        let py = crate::transducer::PreparedSeq::new(enc_y, &gc);
        let (res, _) = crate::hybrid::evaluate_hybrid_pair_homology_prepared(
            &px, &py, &gc, true, Vec::new(), 0.0,
        );
        assert!(
            !res.segments.is_empty(),
            "Hybrid posterior population must produce multiscale segments"
        );

        // 2. reconstruct_ancestors with fixed --tree on multi-component archive without --component returns Err
        let fasta = ">A1\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQT\n\
                     >A2\nMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQS\n\
                     >B1\nMNVYPKDFHGRTLICSQWENMPYKFQHDGLIRTSVWCEPMNYAKFDHGRTLCSQWEPYKF\n\
                     >B2\nMNVYPKDFHGRTLICSQWENMPYKFQHDGLIRTSVWCEPMNYAKFDHGRTLCSQWEPYKW\n";
        let (seqs, _) = parse_sequences_str(fasta);
        let ledger = analyze_unaligned_cohort(&seqs, Some(SeqMode::Protein));
        assert!(ledger.components.len() >= 2, "Expected 2 disjoint protein components");
        let arch = crate::storage::HierarchicalArchive::from_ledger(&ledger);
        let err = crate::ancestors::reconstruct_ancestors(
            &arch,
            &crate::ancestors::AncestorsOptions {
                component_id: None,
                fixed_tree_newick: Some("(A1:0.1,A2:0.1);".to_string()),
                ..Default::default()
            },
        );
        assert!(
            err.is_err(),
            "reconstruct_ancestors must reject --tree without --component on a multi-component archive"
        );
    }

    #[test]
    fn test_utf8_first_header_no_panic_and_phase_clip_frame0_preserved() {
        // 1. Non-ASCII UTF-8 bytes crossing byte index 6 in the first header must never panic
        let utf8_fa = ">样本1\nACGTACGTACGT\n>Homo–sapiens\nACGTACGTACGA\n";
        let (seqs, _) = parse_sequences_str(utf8_fa);
        assert_eq!(seqs.len(), 2);
        assert_eq!(seqs[0].id, "样本1");
        assert_eq!(seqs[1].id, "Homo–sapiens");

        // 2. Stop-free frame-0 coding sequences with a partial 3' codon (len % 3 == 1) must NOT be shifted
        // into phase 1 or 2 by the phase_clip fallback even when phase 1/2 also has zero stops.
        // Repeat "ATGGCC" (Met-Ala in frame 0; TGG-CCA = Trp-Pro in frame 1; GGC-CAT = Gly-His in frame 2 — all stop-free!)
        let mut s = "ATGGCC".repeat(15);
        s.push('A'); // 91 nt -> len % 3 == 1, frame 0 is completely stop-free!
        let fa = format!(">F0_A\n{s}\n>F0_B\n{s}\n>F0_C\n{s}\n");
        let (cseqs, _) = parse_sequences_str(&fa);
        let ledger = analyze_unaligned_cohort(&cseqs, Some(SeqMode::Codon));
        assert_eq!(ledger.components.len(), 1);
        let comp = &ledger.components[0];
        assert!(
            comp.frameshifts_repaired
                .iter()
                .all(|ev| ev.edit_kind != "phase_clip"),
            "Stop-free frame-0 sequences with trailing 3' base must not be phase-clipped: {:?}",
            comp.frameshifts_repaired
        );
        for (_, unaln) in &comp.unaligned_seqs {
            assert!(
                unaln.starts_with("ATGGCC"),
                "Expected frame-0 ATGGCC preserved, got {}",
                &unaln[..6.min(unaln.len())]
            );
        }
    }

    #[test]
    fn test_hnex_realign_preserves_table2_gcode_and_orig_input_seq() {
        // Build a Table 2 (Vertebrate Mitochondrial: TGA=Trp, ATA=Met) cohort, serialize to .hnex,
        // and verify both Stage-0 inspection and re-alignment with gcode="auto" preserve Table 2.
        let fasta = ">M1\nATGTGAGCAATAATGGCTTTTAAATGAGCAATAATGGCTTTTAAATGAGCAATAATGGCT\n\
                     >M2\nATGTGAGCAATAATGGCTTTCAAGTGAGCAATAATGGCTTTCAAGTGAGCAATAATGGCT\n";
        let (_, mut arch) =
            crate::align_cohort_with_archive_opts_gcode(fasta, "codon", false, false, "2").unwrap();
        assert_eq!(arch.genetic_code_id, 2);
        // Simulate an archive where orig_input_seq differs from post-repair raw_seq
        let custom_orig = format!("G{}", arch.seqs[0].raw_seq);
        arch.seqs[0].orig_input_seq = Some(custom_orig.clone());
        let hnex = crate::storage::write_hnex_str(&arch);

        let s0_json = crate::inspect_stage0_json_with_gcode(&hnex, "auto", false, "auto").unwrap();
        let s0_v: serde_json::Value = serde_json::from_str(&s0_json).unwrap();
        assert_eq!(
            s0_v["genetic_code_id"], 2,
            "Stage-0 on Table 2 .hnex under gcode=auto must preserve Table 2"
        );
        // First taxon raw_nt_or_aa_len should reflect orig_input_seq (len + 1), not post-repair raw_seq
        assert_eq!(
            s0_v["taxa"][0]["raw_nt_or_aa_len"].as_u64().unwrap() as usize,
            custom_orig.len(),
            "Stage-0 on .hnex must read orig_input_seq when present"
        );
        let (_, arch2) =
            crate::align_cohort_with_archive_opts_gcode(&hnex, "auto", false, false, "auto")
                .unwrap();
        assert_eq!(
            arch2.genetic_code_id, 2,
            "Re-aligning Table 2 .hnex under gcode=auto must preserve Table 2"
        );
    }

    #[test]
    fn test_storage_round6_validation_and_no_opt_bl_zero_branch_floor() {
        use crate::storage::{
            ArchComponent, ArchSeq, BlockSegment, CollinearBlock, HierarchicalArchive,
            validate_archive,
        };
        use crate::multiseq::{ColumnScale, TreeNodeRecord};

        let make_valid = || HierarchicalArchive {
            format_version: 1,
            mode: SeqMode::Dna,
            mito_tga_trp: false,
            genetic_code_id: 1,
            raw_null_cohort_nats: 0.0,
            provenance_cohort_nats: 0.0,
            net_cohort_gain_nats: 0.0,
            seqs: vec![
                ArchSeq { seq_id: 0, name: "A".into(), comp_id: 0, local_seq_idx: 0, orig_offset: 0, seq_len: 4, raw_seq: "ACGT".into(), orig_input_seq: None },
                ArchSeq { seq_id: 1, name: "B".into(), comp_id: 0, local_seq_idx: 1, orig_offset: 0, seq_len: 4, raw_seq: "ACGA".into(), orig_input_seq: None },
            ],
            components: vec![ArchComponent {
                comp_id: 0,
                seq_ids: vec![0, 1],
                root_node_id: 2,
                mean_core_posterior: 1.0,
                newick_tree: "(A:0.0,B:0.0)Root;".into(),
                tree_nodes: vec![
                    TreeNodeRecord { node_id: 0, is_leaf: true, label: "A".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(0) },
                    TreeNodeRecord { node_id: 1, is_leaf: true, label: "B".into(), left_node_id: None, right_node_id: None, len_left: 0.0, len_right: 0.0, local_seq_idx: Some(1) },
                    TreeNodeRecord { node_id: 2, is_leaf: false, label: "Root".into(), left_node_id: Some(0), right_node_id: Some(1), len_left: 0.0, len_right: 0.0, local_seq_idx: None },
                ],
                num_columns: 4,
                num_global_fine_cols: 4,
                num_clade_local_cols: 0,
                num_lineage_private_cols: 0,
                blocks: vec![CollinearBlock {
                    block_id: 0,
                    col_start: 0,
                    col_len: 4,
                    scale: ColumnScale::GlobalFine,
                    owner_node_id: 2,
                    fine_posteriors: vec![1.0; 4],
                    bubble_posteriors: vec![0.0; 4],
                    coding_posteriors: Vec::new(),
                    segments: vec![
                        BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 0, end_pos: 4 },
                        BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 0, end_pos: 4 },
                    ],
                }],
                horizon_bubbles: Vec::new(),
                frameshifts_repaired: Vec::new(),
            }],
        };

        let base = make_valid();
        assert!(validate_archive(&base).is_ok());

        // 1. Internal node with local_seq_idx: Some(_) must be rejected
        let mut bad_int = make_valid();
        bad_int.components[0].tree_nodes[2].local_seq_idx = Some(99);
        assert!(validate_archive(&bad_int).is_err());

        // 2. Inflated num_global_fine_cols must be rejected
        let mut bad_gf = make_valid();
        bad_gf.components[0].num_global_fine_cols = 999_999;
        assert!(validate_archive(&bad_gf).is_err());

        // 3. seq_len exceeding raw_seq len must be rejected
        let mut bad_slen = make_valid();
        bad_slen.seqs[0].seq_len = 50;
        assert!(validate_archive(&bad_slen).is_err());

        // 4. Empty-segment block with col_len > 0 must be rejected
        let mut bad_empty = make_valid();
        bad_empty.components[0].blocks[0].segments.clear();
        assert!(validate_archive(&bad_empty).is_err());

        // 5. --no-opt-bl on differing leaves (T vs A at col 3) with 0.0 branches must NOT hit -1e9 sentinel
        let reps = crate::ancestors::reconstruct_ancestors(
            &base,
            &crate::ancestors::AncestorsOptions {
                fixed_tree_newick: None,
                component_id: None,
                optimize_branch_lengths: false,
            },
        )
        .unwrap();
        assert!(
            reps[0].log_likelihood.is_finite() && reps[0].log_likelihood > -1000.0,
            "Expected finite non-sentinel lnL under --no-opt-bl with 0.0 branches, got {}",
            reps[0].log_likelihood
        );

        // 6. clear_global_caches must run cleanly without panicking
        crate::clear_global_caches();
    }

    #[test]
    fn test_trim_terminal_x_preserves_internal_x_and_eval_ref() {
        let fasta = "\
>s1
--XXXACXDEFXX--
>s2
XXXX-ACXDEF-XXX
>s3
XXXXX
";
        let (mut seqs, mut ref_aln) = parse_sequences_str(fasta);
        let (n_tr, n_x) = crate::alphabet::trim_terminal_x_in_place(&mut seqs, Some(&mut ref_aln));
        assert_eq!(n_tr, 2, "Only s1 and s2 should be trimmed (all-X s3 stays intact)");
        assert_eq!(n_x, 12, "Expected 5 + 7 = 12 terminal X chars removed");
        assert_eq!(seqs[0].raw_bytes, b"ACXDEF");
        assert_eq!(seqs[1].raw_bytes, b"ACXDEF");
        assert_eq!(seqs[2].raw_bytes, b"XXXXX");
        assert_eq!(ref_aln[0].1, b"-----ACXDEF----");
        assert_eq!(ref_aln[1].1, b"-----ACXDEF----");
        assert_eq!(ref_aln[2].1, b"XXXXX");
    }

    #[test]
    fn test_extract_islands_drop_private_bridges_sparse_insertions() {
        use crate::multiseq::{ColumnScale, TreeNodeRecord};
        use crate::storage::{
            extract_alignable_islands, ArchComponent, ArchSeq, BlockSegment, CollinearBlock,
            HierarchicalArchive, IslandsSpec,
        };
        // 3 taxa share two GlobalFine blocks (6 aa each) separated by 3 separate single-taxon
        // LineagePrivate insertions of 3 aa each (total sparse gap = 9 cols, max per-taxon = 3 aa).
        let arch = HierarchicalArchive {
            format_version: 1,
            mode: SeqMode::Protein,
            mito_tga_trp: false,
            genetic_code_id: 1,
            raw_null_cohort_nats: 100.0,
            provenance_cohort_nats: 50.0,
            net_cohort_gain_nats: 50.0,
            seqs: vec![
                ArchSeq {
                    seq_id: 0,
                    name: "A".to_string(),
                    comp_id: 0,
                    local_seq_idx: 0,
                    orig_offset: 0,
                    seq_len: 15,
                    raw_seq: "ACDEFGKKKLMNPQR".to_string(),
                    orig_input_seq: None,
                },
                ArchSeq {
                    seq_id: 1,
                    name: "B".to_string(),
                    comp_id: 0,
                    local_seq_idx: 1,
                    orig_offset: 0,
                    seq_len: 15,
                    raw_seq: "ACDEFGRRRLMNPQR".to_string(),
                    orig_input_seq: None,
                },
                ArchSeq {
                    seq_id: 2,
                    name: "C".to_string(),
                    comp_id: 0,
                    local_seq_idx: 2,
                    orig_offset: 0,
                    seq_len: 15,
                    raw_seq: "ACDEFGDDDL MNPQR".replace(' ', ""),
                    orig_input_seq: None,
                },
            ],
            components: vec![ArchComponent {
                comp_id: 0,
                root_node_id: 4,
                num_columns: 21,
                num_global_fine_cols: 12,
                num_clade_local_cols: 0,
                num_lineage_private_cols: 9,
                mean_core_posterior: 0.95,
                seq_ids: vec![0, 1, 2],
                tree_nodes: vec![
                    TreeNodeRecord {
                        node_id: 0,
                        is_leaf: true,
                        label: "A".to_string(),
                        left_node_id: None,
                        right_node_id: None,
                        len_left: 0.0,
                        len_right: 0.0,
                        local_seq_idx: Some(0),
                    },
                    TreeNodeRecord {
                        node_id: 1,
                        is_leaf: true,
                        label: "B".to_string(),
                        left_node_id: None,
                        right_node_id: None,
                        len_left: 0.0,
                        len_right: 0.0,
                        local_seq_idx: Some(1),
                    },
                    TreeNodeRecord {
                        node_id: 2,
                        is_leaf: true,
                        label: "C".to_string(),
                        left_node_id: None,
                        right_node_id: None,
                        len_left: 0.0,
                        len_right: 0.0,
                        local_seq_idx: Some(2),
                    },
                    TreeNodeRecord {
                        node_id: 3,
                        is_leaf: false,
                        label: "N0".to_string(),
                        left_node_id: Some(0),
                        right_node_id: Some(1),
                        len_left: 0.1,
                        len_right: 0.1,
                        local_seq_idx: None,
                    },
                    TreeNodeRecord {
                        node_id: 4,
                        is_leaf: false,
                        label: "N1".to_string(),
                        left_node_id: Some(3),
                        right_node_id: Some(2),
                        len_left: 0.1,
                        len_right: 0.1,
                        local_seq_idx: None,
                    },
                ],
                blocks: vec![
                    CollinearBlock {
                        block_id: 0,
                        col_start: 0,
                        col_len: 6,
                        scale: ColumnScale::GlobalFine,
                        owner_node_id: 4,
                        segments: vec![
                            BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 0, end_pos: 6 },
                            BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 0, end_pos: 6 },
                            BlockSegment { local_seq_idx: 2, seq_id: 2, start_pos: 0, end_pos: 6 },
                        ],
                        fine_posteriors: vec![0.95; 6],
                        bubble_posteriors: Vec::new(),
                        coding_posteriors: Vec::new(),
                    },
                    CollinearBlock {
                        block_id: 1,
                        col_start: 6,
                        col_len: 3,
                        scale: ColumnScale::LineagePrivate,
                        owner_node_id: 0,
                        segments: vec![BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 6, end_pos: 9 }],
                        fine_posteriors: Vec::new(),
                        bubble_posteriors: Vec::new(),
                        coding_posteriors: Vec::new(),
                    },
                    CollinearBlock {
                        block_id: 2,
                        col_start: 9,
                        col_len: 3,
                        scale: ColumnScale::LineagePrivate,
                        owner_node_id: 1,
                        segments: vec![BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 6, end_pos: 9 }],
                        fine_posteriors: Vec::new(),
                        bubble_posteriors: Vec::new(),
                        coding_posteriors: Vec::new(),
                    },
                    CollinearBlock {
                        block_id: 3,
                        col_start: 12,
                        col_len: 3,
                        scale: ColumnScale::LineagePrivate,
                        owner_node_id: 2,
                        segments: vec![BlockSegment { local_seq_idx: 2, seq_id: 2, start_pos: 6, end_pos: 9 }],
                        fine_posteriors: Vec::new(),
                        bubble_posteriors: Vec::new(),
                        coding_posteriors: Vec::new(),
                    },
                    CollinearBlock {
                        block_id: 4,
                        col_start: 15,
                        col_len: 6,
                        scale: ColumnScale::GlobalFine,
                        owner_node_id: 4,
                        segments: vec![
                            BlockSegment { local_seq_idx: 0, seq_id: 0, start_pos: 9, end_pos: 15 },
                            BlockSegment { local_seq_idx: 1, seq_id: 1, start_pos: 9, end_pos: 15 },
                            BlockSegment { local_seq_idx: 2, seq_id: 2, start_pos: 9, end_pos: 15 },
                        ],
                        fine_posteriors: vec![0.95; 6],
                        bubble_posteriors: Vec::new(),
                        coding_posteriors: Vec::new(),
                    },
                ],
                newick_tree: "((A:0.1,B:0.1)N0:0.1,C:0.1)N1;".to_string(),
                horizon_bubbles: Vec::new(),
                frameshifts_repaired: Vec::new(),
            }],
        };

        // Without drop_private_cols: sparse active_gap_cols = 9 > max_gap_cols = 4 => 2 separate 6-aa islands
        let split_isls = extract_alignable_islands(
            &arch,
            &IslandsSpec {
                global_core_only: true,
                min_cols: 6,
                min_taxa: 3,
                max_gap_cols: 4,
                drop_private_cols: false,
                ..Default::default()
            },
        );
        assert_eq!(split_isls.len(), 2);

        // With drop_private_cols: max per-taxon gap = 3 <= 4 => 1 dense 12-aa island with private cols omitted!
        let merged_isls = extract_alignable_islands(
            &arch,
            &IslandsSpec {
                global_core_only: true,
                min_cols: 10,
                min_taxa: 3,
                max_gap_cols: 4,
                drop_private_cols: true,
                ..Default::default()
            },
        );
        assert_eq!(merged_isls.len(), 1);
        assert_eq!(merged_isls[0].num_cols, 12);
        assert_eq!(merged_isls[0].num_alignable_cols, 12);
        assert_eq!(merged_isls[0].taxa.len(), 3);
        for t in &merged_isls[0].taxa {
            assert_eq!(t.aligned_seq, "ACDEFGLMNPQR");
            assert_eq!(t.unaligned_seq, "ACDEFGLMNPQR");
            assert_eq!(t.token_start_1based, 1);
            assert_eq!(t.token_end_1based, 15);
        }
    }
}
