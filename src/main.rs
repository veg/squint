use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use squint::alphabet::{parse_sequences_str, trim_terminal_x_in_place, GeneticCode, SeqMode};
use squint::ancestors::{
    reconstruct_ancestors, write_ancestors_fasta_str, write_ancestors_profiles_tsv_str,
    AncestorsOptions,
};
use squint::{evaluate_against_reference_msa, parse_region_spec_str};
use squint::multiseq::{analyze_unaligned_cohort_with_gcode, ColumnScale};
use squint::storage::{
    extract_alignable_islands, inspect_archive_summary, is_hdb_file, read_archive_auto,
    read_hnex_str, subset_archive, subset_hdb_file, write_flat_fasta_file, write_hdb_file,
    write_hnex_file, write_islands_bed_str, write_islands_fasta_str, write_islands_tsv_str,
    write_single_island_fasta_str, HierarchicalArchive, IslandsSpec, SubsetSpec,
};

fn print_usage() {
    eprintln!(
        "SQUINT v0.1.0 — Scale-Quotiented Unaligned-Interval Network Transducer\n\
         Usage:\n  \
           squint <input.fa|input.nex> [-o out.fa|out.hnex|out.hdb|-] [--hnex out.hnex] [--hdb out.hdb] [-j ledger.json] [--mode auto|codon|protein|dna|hybrid] [--gcode auto|1|2|4|11] [--trim-terminal-x] [--ancestors] [--anc-fasta out.anc.fa] [--anc-profiles out.tsv] [--anc-json out.anc.json] [--tree fixed.nwk] [--no-opt-bl] [-T threads] [--eval-ref]\n  \
           squint ancestors <in.hdb|in.hnex> [-o out.anc.fa] [--profiles out.tsv] [-j out.anc.json] [--tree fixed.nwk] [--no-opt-bl] [--component id] [--scale all|global-core] [-T threads]\n  \
           squint convert <in.hnex|in.hdb> -o <out.hdb|out.hnex|out.fa>\n  \
           squint subset  <in.hdb|in.hnex> -o <out.hnex|out.hdb|out.fa> [--component id] [--clade node] [--taxa id1,id2] [--region seq:start-end] [--scale all|global-core]\n  \
           squint islands|blocks <in.hdb|in.hnex|in.fa|in.nex> [-o out.tsv|out.bed|out.json|out.fa|-] [--format tsv|bed|json|fasta] [--out-dir dir] [--scale all|global-core] [--component id] [--min-cols N] [--min-taxa N] [--min-pcore F] [--max-gap-cols N] [--drop-private] [--trim-terminal-x] [--mode auto|codon|protein|dna|hybrid] [--gcode auto|1|2|4|11] [-T threads]\n  \
           squint inspect <in.hdb|in.hnex>\n"
    );
}

fn require_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> &'a str {
    *i += 1;
    match args.get(*i) {
        Some(v) => v.as_str(),
        None => {
            eprintln!("Missing value for {flag}");
            print_usage();
            process::exit(1);
        }
    }
}

fn init_rayon_pool(threads: Option<usize>) {
    let mut b = rayon::ThreadPoolBuilder::new().stack_size(8 * 1024 * 1024);
    if let Some(t) = threads {
        b = b.num_threads(t.max(1));
    }
    let _ = b.build_global();
}

fn parse_threads_arg(val: &str, flag: &str) -> usize {
    match val.parse::<usize>() {
        Ok(t) if t >= 1 => t,
        _ => {
            eprintln!("Invalid {flag} '{val}': expected a positive integer.");
            process::exit(1);
        }
    }
}

fn write_archive_by_ext(out_path: &Path, arch: &HierarchicalArchive) -> Result<(), String> {
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "hdb" | "sdb" | "sqlite" | "db" => write_hdb_file(out_path, arch),
        "hnex" | "snex" | "nex" | "nexus" => write_hnex_file(out_path, arch),
        _ => write_flat_fasta_file(out_path, arch),
    }
}

fn cmd_convert(args: &[String]) {
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(require_arg(args, &mut i, &flag).to_string());
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            arg if !arg.starts_with('-') && in_path.is_none() => {
                in_path = Some(arg.to_string());
            }
            other => {
                eprintln!("Unrecognized convert argument: {other}");
                print_usage();
                process::exit(1);
            }
        }
        i += 1;
    }
    let (Some(ip), Some(op)) = (in_path, out_path) else {
        eprintln!("Usage: squint convert <in.hnex|in.hdb> -o <out.hdb|out.hnex|out.fa>");
        process::exit(1);
    };
    let arch = match read_archive_auto(Path::new(&ip)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Failed reading '{ip}': {e}");
            process::exit(1);
        }
    };
    if let Err(e) = write_archive_by_ext(Path::new(&op), &arch) {
        eprintln!("Failed writing '{op}': {e}");
        process::exit(1);
    }
    eprintln!(
        "[squint convert] {} -> {} (seqs={}, components={})",
        ip,
        op,
        arch.seqs.len(),
        arch.components.len()
    );
}

fn cmd_subset(args: &[String]) {
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut spec = SubsetSpec::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(require_arg(args, &mut i, &flag).to_string());
            }
            "--component" => {
                let v = require_arg(args, &mut i, "--component");
                spec.component_id = Some(v.parse::<usize>().unwrap_or_else(|e| {
                    eprintln!("Invalid --component '{v}': {e}");
                    process::exit(1);
                }));
            }
            "--clade" => {
                spec.clade = Some(require_arg(args, &mut i, "--clade").to_string());
            }
            "--taxa" => {
                let v = require_arg(args, &mut i, "--taxa");
                spec.taxa = Some(
                    v.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect(),
                );
            }
            "--region" => {
                let v = require_arg(args, &mut i, "--region");
                spec.region = Some(parse_region_spec_str(v).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                }));
            }
            "--scale" => {
                let v = require_arg(args, &mut i, "--scale");
                match v {
                    "all" => spec.global_core_only = false,
                    "global-core" => spec.global_core_only = true,
                    other => {
                        eprintln!("Invalid --scale '{other}'. Expected all|global-core.");
                        process::exit(1);
                    }
                }
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            arg if !arg.starts_with('-') && in_path.is_none() => {
                in_path = Some(arg.to_string());
            }
            other => {
                eprintln!("Unrecognized subset argument: {other}");
                print_usage();
                process::exit(1);
            }
        }
        i += 1;
    }
    let (Some(ip), Some(op)) = (in_path, out_path) else {
        eprintln!(
            "Usage: squint subset <in.hnex|in.hdb> -o <out.hnex|out.hdb|out.fa> [--component id] [--clade node] [--taxa csv] [--region seq:start-end] [--scale all|global-core]"
        );
        process::exit(1);
    };
    let in_p = Path::new(&ip);
    let sub_arch = if is_hdb_file(in_p) {
        subset_hdb_file(in_p, &spec)
    } else {
        read_archive_auto(in_p).and_then(|a| subset_archive(&a, &spec))
    };
    let arch = match sub_arch {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Subset failed for '{ip}': {e}");
            process::exit(1);
        }
    };
    if let Err(e) = write_archive_by_ext(Path::new(&op), &arch) {
        eprintln!("Failed writing '{op}': {e}");
        process::exit(1);
    }
    eprintln!(
        "[squint subset] {} -> {} (seqs={}, components={}, cols={})",
        ip,
        op,
        arch.seqs.len(),
        arch.components.len(),
        arch.components.iter().map(|c| c.num_columns).sum::<usize>(),
    );
}

fn cmd_ancestors(args: &[String]) {
    let mut in_path: Option<String> = None;
    let mut out_fa: Option<String> = None;
    let mut out_tsv: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut tree_path: Option<String> = None;
    let mut comp_id: Option<usize> = None;
    let mut global_core_only = false;
    let mut no_opt_bl = false;
    let mut threads: Option<usize> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let flag = args[i].clone();
                out_fa = Some(require_arg(args, &mut i, &flag).to_string());
            }
            "--profiles" | "--tsv" => {
                let flag = args[i].clone();
                out_tsv = Some(require_arg(args, &mut i, &flag).to_string());
            }
            "-j" | "--json" => {
                let flag = args[i].clone();
                out_json = Some(require_arg(args, &mut i, &flag).to_string());
            }
            "--tree" => {
                tree_path = Some(require_arg(args, &mut i, "--tree").to_string());
            }
            "--component" => {
                let v = require_arg(args, &mut i, "--component");
                comp_id = Some(v.parse::<usize>().unwrap_or_else(|e| {
                    eprintln!("Invalid --component '{v}': {e}");
                    process::exit(1);
                }));
            }
            "--scale" => {
                let v = require_arg(args, &mut i, "--scale");
                match v {
                    "all" => global_core_only = false,
                    "global-core" => global_core_only = true,
                    other => {
                        eprintln!("Invalid --scale '{other}'. Expected all|global-core.");
                        process::exit(1);
                    }
                }
            }
            "--no-opt-bl" => {
                no_opt_bl = true;
            }
            "-T" | "--threads" => {
                let flag = args[i].clone();
                let v = require_arg(args, &mut i, &flag);
                threads = Some(parse_threads_arg(v, &flag));
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            arg if !arg.starts_with('-') && in_path.is_none() => {
                in_path = Some(arg.to_string());
            }
            other => {
                eprintln!("Unrecognized ancestors argument: {other}");
                print_usage();
                process::exit(1);
            }
        }
        i += 1;
    }

    let Some(ip) = in_path else {
        eprintln!("Usage: squint ancestors <in.hdb|in.hnex> [-o out.anc.fa] [--profiles out.tsv] [-j out.anc.json] [--tree fixed.nwk]");
        process::exit(1);
    };

    init_rayon_pool(threads);

    let arch = match read_archive_auto(Path::new(&ip)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Failed reading archive '{ip}': {e}");
            process::exit(1);
        }
    };
    let fixed_tree_newick = tree_path.map(|tp| {
        fs::read_to_string(&tp).unwrap_or_else(|e| {
            eprintln!("Failed reading tree '{}': {e}", tp);
            process::exit(1);
        })
    });
    let opts = AncestorsOptions {
        fixed_tree_newick,
        component_id: comp_id,
        optimize_branch_lengths: !no_opt_bl,
    };

    let t0 = Instant::now();
    let reports = match reconstruct_ancestors(&arch, &opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Ancestral reconstruction failed: {e}");
            process::exit(1);
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    for rep in &reports {
        eprintln!(
            "[squint ancestors] comp={} | mode={:?} | nodes={} | lnL={:.2} | tree_len={:.4} | bubbles={}",
            rep.component_id,
            rep.mode,
            rep.nodes.len(),
            rep.log_likelihood,
            rep.tree_length,
            rep.bubble_profiles.len(),
        );
    }
    eprintln!(
        "[squint ancestors] total_components={} | total_time={:.1} ms",
        reports.len(),
        elapsed_ms,
    );

    if out_fa.is_none() && out_tsv.is_none() && out_json.is_none() {
        print!("{}", write_ancestors_fasta_str(&reports, global_core_only));
        return;
    }
    if let Some(ref p) = out_fa {
        if let Err(e) = fs::write(p, write_ancestors_fasta_str(&reports, global_core_only)) {
            eprintln!("Failed writing ancestral FASTA '{p}': {e}");
            process::exit(1);
        }
    }
    if let Some(ref p) = out_tsv {
        if let Err(e) = fs::write(p, write_ancestors_profiles_tsv_str(&reports)) {
            eprintln!("Failed writing ancestral profiles TSV '{p}': {e}");
            process::exit(1);
        }
    }
    if let Some(ref p) = out_json {
        let j = serde_json::to_string_pretty(&reports).unwrap();
        if let Err(e) = fs::write(p, j) {
            eprintln!("Failed writing ancestral JSON '{p}': {e}");
            process::exit(1);
        }
    }
}

fn cmd_islands(args: &[String]) {
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut format_opt: Option<String> = None;
    let mut mode_opt: Option<SeqMode> = None;
    let mut gcode_opt: Option<GeneticCode> = None;
    let mut threads: Option<usize> = None;
    let mut trim_terminal_x = false;
    let mut spec = IslandsSpec::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(require_arg(args, &mut i, &flag).to_string());
            }
            "--out-dir" => {
                out_dir = Some(require_arg(args, &mut i, "--out-dir").to_string());
            }
            "--format" | "-f" => {
                let flag = args[i].clone();
                format_opt = Some(require_arg(args, &mut i, &flag).to_ascii_lowercase());
            }
            "--component" => {
                let v = require_arg(args, &mut i, "--component");
                spec.component_id = Some(v.parse::<usize>().unwrap_or_else(|e| {
                    eprintln!("Invalid --component '{v}': {e}");
                    process::exit(1);
                }));
            }
            "--scale" => {
                let v = require_arg(args, &mut i, "--scale");
                match v {
                    "all" => spec.global_core_only = false,
                    "global-core" => spec.global_core_only = true,
                    other => {
                        eprintln!("Invalid --scale '{other}'. Expected all|global-core.");
                        process::exit(1);
                    }
                }
            }
            "--min-cols" => {
                let v = require_arg(args, &mut i, "--min-cols");
                spec.min_cols = v.parse::<usize>().unwrap_or_else(|e| {
                    eprintln!("Invalid --min-cols '{v}': {e}");
                    process::exit(1);
                });
            }
            "--min-taxa" => {
                let v = require_arg(args, &mut i, "--min-taxa");
                let parsed = v.parse::<usize>().unwrap_or_else(|e| {
                    eprintln!("Invalid --min-taxa '{v}': {e}");
                    process::exit(1);
                });
                if parsed == 0 {
                    eprintln!("Invalid --min-taxa '{v}': expected >= 1.");
                    process::exit(1);
                }
                spec.min_taxa = parsed;
            }
            "--min-pcore" => {
                let v = require_arg(args, &mut i, "--min-pcore");
                let parsed = v.parse::<f64>().unwrap_or_else(|e| {
                    eprintln!("Invalid --min-pcore '{v}': {e}");
                    process::exit(1);
                });
                if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
                    eprintln!("Invalid --min-pcore '{v}': expected finite value in [0.0, 1.0].");
                    process::exit(1);
                }
                spec.min_pcore = parsed;
            }
            "--max-gap-cols" => {
                let v = require_arg(args, &mut i, "--max-gap-cols");
                spec.max_gap_cols = v.parse::<usize>().unwrap_or_else(|e| {
                    eprintln!("Invalid --max-gap-cols '{v}': {e}");
                    process::exit(1);
                });
            }
            "--drop-private" => {
                spec.drop_private_cols = true;
            }
            "--trim-terminal-x" => {
                trim_terminal_x = true;
            }
            "--mode" => {
                let m = require_arg(args, &mut i, "--mode");
                mode_opt = match m.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "codon" => Some(SeqMode::Codon),
                    "protein" | "aa" => Some(SeqMode::Protein),
                    "dna" | "nt" => Some(SeqMode::Dna),
                    "hybrid" | "exon-intron" | "codon+dna" => Some(SeqMode::Hybrid),
                    other => {
                        eprintln!("Unknown mode '{other}'. Expected auto|codon|protein|dna|hybrid.");
                        process::exit(1);
                    }
                };
            }
            "--gcode" | "--genetic-code" => {
                let flag = args[i].clone();
                let g = require_arg(args, &mut i, &flag);
                gcode_opt = GeneticCode::parse_spec(g).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                });
            }
            "-T" | "--threads" => {
                let flag = args[i].clone();
                let v = require_arg(args, &mut i, &flag);
                threads = Some(parse_threads_arg(v, &flag));
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            arg if !arg.starts_with('-') && in_path.is_none() => {
                in_path = Some(arg.to_string());
            }
            other => {
                eprintln!("Unrecognized islands argument: {other}");
                print_usage();
                process::exit(1);
            }
        }
        i += 1;
    }

    let Some(ip) = in_path else {
        eprintln!(
            "Usage: squint islands <in.hdb|in.hnex|in.fa|in.nex> [-o out.tsv|out.bed|out.json|out.fa] [--format tsv|bed|json|fasta] [--out-dir dir] [--scale all|global-core] [--min-cols N] [--min-taxa N] [--min-pcore F] [--max-gap-cols N]"
        );
        process::exit(1);
    };

    // Validate output format upfront before loading/aligning or creating --out-dir files.
    let fmt = format_opt.unwrap_or_else(|| {
        if let Some(ref op) = out_path {
            let ext = Path::new(op)
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            match ext.as_str() {
                "bed" => "bed".to_string(),
                "json" => "json".to_string(),
                "fa" | "fasta" | "fna" | "faa" => "fasta".to_string(),
                _ => "tsv".to_string(),
            }
        } else {
            "tsv".to_string()
        }
    });
    if !matches!(fmt.as_str(), "tsv" | "bed" | "fasta" | "fa" | "json") {
        eprintln!("Invalid --format '{fmt}'. Expected tsv|bed|json|fasta.");
        process::exit(1);
    }

    init_rayon_pool(threads);

    let t0 = Instant::now();
    let in_p = Path::new(&ip);
    let arch = if is_hdb_file(in_p) {
        match read_archive_auto(in_p) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("Failed reading archive '{ip}': {e}");
                process::exit(1);
            }
        }
    } else {
        let content = match fs::read_to_string(in_p) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Failed reading '{ip}': {e}");
                process::exit(1);
            }
        };
        if content.to_ascii_uppercase().contains("BEGIN HOMOLOGY;") {
            match read_hnex_str(&content) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("Failed parsing .hnex '{ip}': {e}");
                    process::exit(1);
                }
            }
        } else {
            let (mut raw_seqs, _) = parse_sequences_str(&content);
            if raw_seqs.is_empty() {
                eprintln!("No sequences found in '{ip}'.");
                process::exit(1);
            }
            if trim_terminal_x {
                let (n_tr, n_x) = trim_terminal_x_in_place(&mut raw_seqs, None);
                if n_tr > 0 {
                    eprintln!(
                        "  [Trim Terminal X] Stripped {n_x} flanking 'X' residues across {n_tr}/{} sequences.",
                        raw_seqs.len()
                    );
                }
            }
            let ledger = analyze_unaligned_cohort_with_gcode(&raw_seqs, mode_opt, gcode_opt);
            HierarchicalArchive::from_ledger(&ledger)
        }
    };

    let islands = extract_alignable_islands(&arch, &spec);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_global = islands
        .iter()
        .filter(|x| x.scale == ColumnScale::GlobalFine)
        .count();
    let n_clade = islands
        .iter()
        .filter(|x| x.scale == ColumnScale::CladeLocalFine)
        .count();
    let total_aln_cols: usize = islands.iter().map(|x| x.num_alignable_cols).sum();

    eprintln!(
        "[squint islands] has_alignable_regions={} | islands={} [GlobalFine={}, CladeLocal={}] | alignable_cols={} | components={} | time={:.1} ms",
        !islands.is_empty(),
        islands.len(),
        n_global,
        n_clade,
        total_aln_cols,
        arch.components.len(),
        elapsed_ms,
    );

    if let Some(ref dir) = out_dir {
        let dp = Path::new(dir);
        if let Err(e) = fs::create_dir_all(dp) {
            eprintln!("Failed creating output directory '{dir}': {e}");
            process::exit(1);
        }
        let summary_tsv = dp.join("islands.tsv");
        if let Err(e) = fs::write(&summary_tsv, write_islands_tsv_str(&islands)) {
            eprintln!("Failed writing '{}': {e}", summary_tsv.display());
            process::exit(1);
        }
        for isl in &islands {
            let sc = match isl.scale {
                ColumnScale::GlobalFine => "GlobalFine",
                ColumnScale::CladeLocalFine => "CladeLocalFine",
                ColumnScale::LineagePrivate => "LineagePrivate",
            };
            let clean_clade: String = isl
                .owner_label
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let fname = format!(
                "island_{:03}_comp{}_{}_{}.fa",
                isl.island_id, isl.comp_id, sc, clean_clade
            );
            let fp = dp.join(fname);
            if let Err(e) = fs::write(&fp, write_single_island_fasta_str(isl)) {
                eprintln!("Failed writing '{}': {e}", fp.display());
                process::exit(1);
            }
        }
        eprintln!(
            "[squint islands] wrote {} island FASTA file(s) + islands.tsv -> {}",
            islands.len(),
            dp.display()
        );
    }

    let rendered = match fmt.as_str() {
        "tsv" => write_islands_tsv_str(&islands),
        "bed" => write_islands_bed_str(&islands),
        "fasta" | "fa" => write_islands_fasta_str(&islands),
        "json" => serde_json::to_string_pretty(&islands).unwrap_or_else(|e| {
            eprintln!("Failed serializing islands JSON: {e}");
            process::exit(1);
        }),
        other => {
            eprintln!("Invalid --format '{other}'. Expected tsv|bed|json|fasta.");
            process::exit(1);
        }
    };

    if let Some(ref op) = out_path {
        if op == "-" {
            print!("{rendered}");
        } else if let Err(e) = fs::write(op, rendered) {
            eprintln!("Failed writing '{op}': {e}");
            process::exit(1);
        }
    } else if out_dir.is_none() {
        print!("{rendered}");
    }
}

fn cmd_inspect(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return;
    }
    let Some(ip) = args.first().filter(|a| !a.starts_with('-')) else {
        eprintln!("Usage: squint inspect <in.hdb|in.hnex>");
        process::exit(1);
    };
    match read_archive_auto(Path::new(ip)) {
        Ok(arch) => print!("{}", inspect_archive_summary(&arch)),
        Err(e) => {
            eprintln!("Inspect failed for '{ip}': {e}");
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "ancestors" => {
            cmd_ancestors(&args[2..]);
            return;
        }
        "convert" => {
            cmd_convert(&args[2..]);
            return;
        }
        "subset" => {
            cmd_subset(&args[2..]);
            return;
        }
        "islands" | "blocks" => {
            cmd_islands(&args[2..]);
            return;
        }
        "inspect" => {
            cmd_inspect(&args[2..]);
            return;
        }
        _ => {}
    }

    let mut input_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut out_hnex: Option<String> = None;
    let mut out_hdb: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut run_ancestors = false;
    let mut anc_fasta_path: Option<String> = None;
    let mut anc_profiles_path: Option<String> = None;
    let mut anc_json_path: Option<String> = None;
    let mut fixed_tree_path: Option<String> = None;
    let mut no_opt_bl = false;
    let mut mode_opt: Option<SeqMode> = None;
    let mut gcode_opt: Option<GeneticCode> = None;
    let mut threads: Option<usize> = None;
    let mut eval_ref = false;
    let mut trim_terminal_x = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "-o" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(require_arg(&args, &mut i, &flag).to_string());
            }
            "--hnex" => {
                out_hnex = Some(require_arg(&args, &mut i, "--hnex").to_string());
            }
            "--hdb" => {
                out_hdb = Some(require_arg(&args, &mut i, "--hdb").to_string());
            }
            "-j" | "--json" => {
                let flag = args[i].clone();
                out_json = Some(require_arg(&args, &mut i, &flag).to_string());
            }
            "--ancestors" => {
                run_ancestors = true;
            }
            "--anc-fasta" => {
                run_ancestors = true;
                anc_fasta_path = Some(require_arg(&args, &mut i, "--anc-fasta").to_string());
            }
            "--anc-profiles" => {
                run_ancestors = true;
                anc_profiles_path = Some(require_arg(&args, &mut i, "--anc-profiles").to_string());
            }
            "--anc-json" => {
                run_ancestors = true;
                anc_json_path = Some(require_arg(&args, &mut i, "--anc-json").to_string());
            }
            "--tree" => {
                fixed_tree_path = Some(require_arg(&args, &mut i, "--tree").to_string());
            }
            "--no-opt-bl" => {
                no_opt_bl = true;
            }
            "--mode" => {
                let m = require_arg(&args, &mut i, "--mode");
                mode_opt = match m.to_ascii_lowercase().as_str() {
                    "auto" => None,
                    "codon" => Some(SeqMode::Codon),
                    "protein" | "aa" => Some(SeqMode::Protein),
                    "dna" | "nt" => Some(SeqMode::Dna),
                    "hybrid" | "exon-intron" | "codon+dna" => Some(SeqMode::Hybrid),
                    other => {
                        eprintln!(
                            "Unknown mode '{}'. Expected auto|codon|protein|dna|hybrid.",
                            other
                        );
                        process::exit(1);
                    }
                };
            }
            "--gcode" | "--genetic-code" => {
                let flag = args[i].clone();
                let g = require_arg(&args, &mut i, &flag);
                gcode_opt = GeneticCode::parse_spec(g).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                });
            }
            "-T" | "--threads" => {
                let flag = args[i].clone();
                let v = require_arg(&args, &mut i, &flag);
                threads = Some(parse_threads_arg(v, &flag));
            }
            "--eval-ref" => {
                eval_ref = true;
            }
            "--trim-terminal-x" => {
                trim_terminal_x = true;
            }
            arg if !arg.starts_with('-') && input_path.is_none() => {
                input_path = Some(arg.to_string());
            }
            other => {
                eprintln!("Unrecognized argument: {}", other);
                print_usage();
                process::exit(1);
            }
        }
        i += 1;
    }

    let Some(in_path) = input_path else {
        print_usage();
        process::exit(1);
    };

    // Fail fast on stdout conflict and warn on ignored ASR flags before running full alignment.
    if run_ancestors
        && out_path.as_deref() == Some("-")
        && anc_fasta_path.is_none()
        && anc_profiles_path.is_none()
        && anc_json_path.is_none()
    {
        eprintln!(
            "Cannot write both aligned FASTA (-o -) and ancestral FASTA to stdout; pass --anc-fasta <file>."
        );
        process::exit(1);
    }
    if !run_ancestors && (fixed_tree_path.is_some() || no_opt_bl) {
        eprintln!(
            "  [Warning] --tree and --no-opt-bl only apply when --ancestors (or --anc-*) is enabled; ignoring."
        );
    }

    init_rayon_pool(threads);

    let content = match fs::read_to_string(&in_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Failed to read '{}': {}", in_path, e);
            process::exit(1);
        }
    };

    let t0 = Instant::now();
    let (mut raw_seqs, ref_aligned) = parse_sequences_str(&content);
    drop(content);
    let mut ref_aligned = if eval_ref { ref_aligned } else { Vec::new() };
    if raw_seqs.is_empty() {
        eprintln!("No sequences found in '{}'.", in_path);
        process::exit(1);
    }
    if trim_terminal_x {
        let ref_opt = if eval_ref {
            Some(ref_aligned.as_mut_slice())
        } else {
            None
        };
        let (n_tr, n_x) = trim_terminal_x_in_place(&mut raw_seqs, ref_opt);
        if n_tr > 0 {
            eprintln!(
                "  [Trim Terminal X] Stripped {n_x} flanking 'X' residues across {n_tr}/{} sequences.",
                raw_seqs.len()
            );
        }
    }

    let ledger = analyze_unaligned_cohort_with_gcode(&raw_seqs, mode_opt, gcode_opt);
    drop(raw_seqs);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let comp_ratio = if ledger.raw_null_cohort_nats > 0.0 {
        100.0 * ledger.net_cohort_gain_nats / ledger.raw_null_cohort_nats
    } else {
        0.0
    };

    eprintln!(
        "[squint] N={} | mode={:?} | time={:.1} ms | L0={:.1} nats -> L_prov={:.1} nats (saved {:+.1} nats, {:.1}%) | components={}",
        ledger.num_sequences,
        ledger.mode,
        elapsed_ms,
        ledger.raw_null_cohort_nats,
        ledger.provenance_cohort_nats,
        ledger.net_cohort_gain_nats,
        comp_ratio,
        ledger.num_homology_components,
    );

    for comp in &ledger.components {
        eprintln!(
            "  Component #{} ({} seqs): cols={} [GlobalFine={}, CladeLocal={}, Private={}] | mean_P_core={:.4} | horizons={} | frameshifts={}",
            comp.component_id,
            comp.sequence_ids.len(),
            comp.num_columns,
            comp.num_global_fine_cols,
            comp.num_clade_local_cols,
            comp.num_lineage_private_cols,
            comp.mean_core_posterior,
            comp.horizon_bubbles.len(),
            comp.frameshifts_repaired.len(),
        );
        for hb in &comp.horizon_bubbles {
            if let (Some(d_gc), Some(d_pur)) = (hb.delta_gc, hb.delta_purine) {
                eprintln!(
                    "    -> Coarse Horizon Bubble (step #{}): {}x{} clades, {} vs {} local cols | class={} | Macro-PRIME={:+.2} nats | dGC={:+.2} | dPur={:+.2}",
                    hb.tree_merge_step,
                    hb.left_clade_size,
                    hb.right_clade_size,
                    hb.left_col_span,
                    hb.right_col_span,
                    hb.dominant_biophys_class.as_deref().unwrap_or("n/a"),
                    hb.macro_biophys_gain_nats,
                    d_gc,
                    d_pur,
                );
            } else {
                eprintln!(
                    "    -> Coarse Horizon Bubble (step #{}): {}x{} clades, {} vs {} local cols | class={} | Macro-PRIME={:+.2} nats | dHydro={:+.2} | dCharge={:+.2}",
                    hb.tree_merge_step,
                    hb.left_clade_size,
                    hb.right_clade_size,
                    hb.left_col_span,
                    hb.right_col_span,
                    hb.dominant_biophys_class.as_deref().unwrap_or("n/a"),
                    hb.macro_biophys_gain_nats,
                    hb.delta_hydropathy,
                    hb.delta_charge,
                );
            }
        }
        for fs in &comp.frameshifts_repaired {
            eprintln!(
                "    -> Repaired Frameshift in '{}': nt={} (~codon {}), phase=+{:}, gain={:+.1} nats",
                fs.seq_id, fs.nt_pos, fs.approx_codon_pos, fs.phase_shift, fs.mdl_gain_nats
            );
        }
    }

    if eval_ref {
        if ledger.components.len() != 1 {
            eprintln!(
                "  [Warning] --eval-ref skipped because alignment produced {} homology components (reference audit requires 1 component).",
                ledger.components.len()
            );
        } else {
            let has_ref_gaps = ref_aligned
                .iter()
                .any(|(_, s)| s.iter().any(|&b| b == b'-' || b == b'.'));
            if !has_ref_gaps {
                eprintln!(
                    "  [Warning] --eval-ref input has no gap characters ('-'/'.'); equal-length unaligned sequences will trivially score 1.0."
                );
            }
            if let Some((prec, rec, f1, tc)) = evaluate_against_reference_msa(
                &ref_aligned,
                &ledger.components[0].aligned_fasta,
                ledger.mode,
                &ledger.components[0].frameshifts_repaired,
            ) {
                eprintln!(
                    "  [Reference MSA Audit (blind from unaligned)] Pair Precision={:.4} | Recall={:.4} | F1={:.4} | Exact Column TC={:.4}",
                    prec, rec, f1, tc
                );
            } else {
                eprintln!(
                    "  [Reference MSA Audit] Skipped: input did not contain an aligned reference matrix matching all component sequences."
                );
            }
        }
    }

    let mut arch_opt: Option<HierarchicalArchive> = None;
    let need_arch = out_hnex.is_some()
        || out_hdb.is_some()
        || run_ancestors
        || out_path.as_deref().map_or(false, |p| {
            let low = p.to_ascii_lowercase();
            low.ends_with(".hnex")
                || low.ends_with(".snex")
                || low.ends_with(".nex")
                || low.ends_with(".nexus")
                || low.ends_with(".hdb")
                || low.ends_with(".sdb")
                || low.ends_with(".sqlite")
                || low.ends_with(".db")
        });
    if need_arch {
        arch_opt = Some(HierarchicalArchive::from_ledger(&ledger));
    }

    let wrote_fasta_stdout = out_path.as_deref() == Some("-");
    if let Some(f_path) = out_path {
        let low = f_path.to_ascii_lowercase();
        if low.ends_with(".hnex")
            || low.ends_with(".snex")
            || low.ends_with(".nex")
            || low.ends_with(".nexus")
        {
            if let Err(e) = write_hnex_file(Path::new(&f_path), arch_opt.as_ref().unwrap()) {
                eprintln!("{e}");
                process::exit(1);
            }
        } else if low.ends_with(".hdb")
            || low.ends_with(".sdb")
            || low.ends_with(".sqlite")
            || low.ends_with(".db")
        {
            if let Err(e) = write_hdb_file(Path::new(&f_path), arch_opt.as_ref().unwrap()) {
                eprintln!("{e}");
                process::exit(1);
            }
        } else {
            use std::io::{self, BufWriter, Write};
            let multi = ledger.components.len() > 1;
            let write_fasta = |w: &mut dyn Write| -> io::Result<()> {
                for comp in &ledger.components {
                    for (id, seq) in &comp.aligned_fasta {
                        if multi {
                            writeln!(w, ">{} component={}\n{}", id, comp.component_id, seq)?;
                        } else {
                            writeln!(w, ">{}\n{}", id, seq)?;
                        }
                    }
                }
                w.flush()
            };
            let res = if f_path == "-" {
                let stdout = io::stdout();
                let mut w = BufWriter::with_capacity(262_144, stdout.lock());
                write_fasta(&mut w)
            } else {
                match fs::File::create(&f_path) {
                    Ok(file) => {
                        let mut w = BufWriter::with_capacity(262_144, file);
                        write_fasta(&mut w)
                    }
                    Err(e) => {
                        eprintln!("Failed to create FASTA '{}': {}", f_path, e);
                        process::exit(1);
                    }
                }
            };
            if let Err(e) = res {
                eprintln!("Failed to write FASTA '{}': {}", f_path, e);
                process::exit(1);
            }
        }
    }

    if let Some(ref hnex_path) = out_hnex {
        if let Err(e) = write_hnex_file(Path::new(hnex_path), arch_opt.as_ref().unwrap()) {
            eprintln!("{e}");
            process::exit(1);
        }
    }

    if let Some(ref hdb_path) = out_hdb {
        if let Err(e) = write_hdb_file(Path::new(hdb_path), arch_opt.as_ref().unwrap()) {
            eprintln!("{e}");
            process::exit(1);
        }
    }

    if let Some(j_path) = out_json {
        let j = serde_json::to_string_pretty(&ledger).unwrap_or_else(|e| {
            eprintln!("Failed serializing ledger JSON: {e}");
            process::exit(1);
        });
        if let Err(e) = fs::write(&j_path, j) {
            eprintln!("Failed to write JSON '{}': {}", j_path, e);
            process::exit(1);
        }
    }

    if run_ancestors {
        let fixed_tree_newick = fixed_tree_path.map(|tp| {
            fs::read_to_string(&tp).unwrap_or_else(|e| {
                eprintln!("Failed reading tree '{}': {e}", tp);
                process::exit(1);
            })
        });
        let opts = AncestorsOptions {
            fixed_tree_newick,
            component_id: None,
            optimize_branch_lengths: !no_opt_bl,
        };
        let reports = match reconstruct_ancestors(arch_opt.as_ref().unwrap(), &opts) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Ancestral reconstruction failed: {e}");
                process::exit(1);
            }
        };
        for rep in &reports {
            eprintln!(
                "  [Ancestors Comp #{}] nodes={} | lnL={:.2} | tree_len={:.4} | bubbles={}",
                rep.component_id,
                rep.nodes.len(),
                rep.log_likelihood,
                rep.tree_length,
                rep.bubble_profiles.len(),
            );
        }
        if let Some(ref p) = anc_fasta_path {
            if let Err(e) = fs::write(p, write_ancestors_fasta_str(&reports, false)) {
                eprintln!("Failed writing ancestral FASTA '{p}': {e}");
                process::exit(1);
            }
        } else if anc_profiles_path.is_none() && anc_json_path.is_none() {
            if wrote_fasta_stdout {
                eprintln!(
                    "Cannot write both aligned FASTA (-o -) and ancestral FASTA to stdout; pass --anc-fasta <file>."
                );
                process::exit(1);
            }
            print!("{}", write_ancestors_fasta_str(&reports, false));
        }
        if let Some(ref p) = anc_profiles_path {
            if let Err(e) = fs::write(p, write_ancestors_profiles_tsv_str(&reports)) {
                eprintln!("Failed writing ancestral profiles TSV '{p}': {e}");
                process::exit(1);
            }
        }
        if let Some(ref p) = anc_json_path {
            let j = serde_json::to_string_pretty(&reports).unwrap_or_else(|e| {
                eprintln!("Failed serializing ancestral JSON: {e}");
                process::exit(1);
            });
            if let Err(e) = fs::write(p, j) {
                eprintln!("Failed writing ancestral JSON '{p}': {e}");
                process::exit(1);
            }
        }
    }
}
