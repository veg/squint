use std::collections::{BTreeMap, HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::ffi::{CStr, CString};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::os::raw::{c_char, c_int, c_void};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::alphabet::{
    byte_to_aa_mask, byte_to_nt_mask, GeneticCode, SeqMode, AA_PROPERTIES, AA_TO_BIOPHYS,
    BIOPHYS_CLASS_NAMES, NUM_BIOPHYS_CLASSES,
};
use crate::mdl::exchangeable_dirichlet_seq_ln_prob;
use crate::multiseq::{
    AnnotatedColumn, CohortHomologyLedger, ColumnScale, HomologyComponentReport,
    HorizonBubbleReport, TreeNodeRecord,
};
use crate::transducer::FrameshiftEvent;

// -----------------------------------------------------------------------------
// Native macOS libsqlite3 FFI (zero external Cargo dependencies)
// -----------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
mod sqlite_ffi {
    use super::*;

#[repr(C)]
pub(super) struct sqlite3 {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct sqlite3_stmt {
    _private: [u8; 0],
}

pub(super) const SQLITE_OK: c_int = 0;
pub(super) const SQLITE_ROW: c_int = 100;
pub(super) const SQLITE_DONE: c_int = 101;
pub(super) const SQLITE_NULL: c_int = 5;
pub(super) const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
pub(super) const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
pub(super) const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;

#[link(name = "sqlite3")]
extern "C" {
    fn sqlite3_open_v2(
        filename: *const c_char,
        pp_db: *mut *mut sqlite3,
        flags: c_int,
        z_vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close_v2(db: *mut sqlite3) -> c_int;
    fn sqlite3_exec(
        db: *mut sqlite3,
        sql: *const c_char,
        callback: Option<unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int>,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char;
    fn sqlite3_prepare_v2(
        db: *mut sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut sqlite3_stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_reset(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_clear_bindings(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_double(stmt: *mut sqlite3_stmt, idx: c_int, val: f64) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut sqlite3_stmt,
        idx: c_int,
        val: *const c_char,
        n_bytes: c_int,
        destructor: isize,
    ) -> c_int;
    fn sqlite3_bind_null(stmt: *mut sqlite3_stmt, idx: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut sqlite3_stmt, col: c_int) -> f64;
    fn sqlite3_column_text(stmt: *mut sqlite3_stmt, col: c_int) -> *const u8;
    fn sqlite3_column_bytes(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
    fn sqlite3_column_type(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
}

/// SQLite C API sentinel `SQLITE_TRANSIENT = ((sqlite3_destructor_type)-1)`.
/// Passed as `isize` directly to avoid constructing an invalid Rust function pointer.
const SQLITE_TRANSIENT: isize = -1;

pub(super) struct SqliteDb {
    raw: *mut sqlite3,
}

impl Drop for SqliteDb {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                sqlite3_close_v2(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl SqliteDb {
    pub(super) fn open(path: &Path, flags: c_int) -> Result<Self, String> {
        let p_str = path
            .to_str()
            .ok_or_else(|| format!("Non-UTF8 path: {}", path.display()))?;
        let c_path = CString::new(p_str).map_err(|e| format!("Invalid path: {e}"))?;
        let mut raw: *mut sqlite3 = std::ptr::null_mut();
        let rc = unsafe { sqlite3_open_v2(c_path.as_ptr(), &mut raw, flags, std::ptr::null()) };
        if rc != SQLITE_OK {
            let msg = if !raw.is_null() {
                let err_ptr = unsafe { sqlite3_errmsg(raw) };
                let s = if !err_ptr.is_null() {
                    unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    format!("sqlite3_open_v2 failed with rc={rc}")
                };
                unsafe { sqlite3_close_v2(raw) };
                s
            } else {
                format!("sqlite3_open_v2 failed with rc={rc}")
            };
            return Err(msg);
        }
        let db = Self { raw };
        let _ = db.exec("PRAGMA trusted_schema = OFF;");
        Ok(db)
    }

    fn err_msg(&self) -> String {
        let ptr = unsafe { sqlite3_errmsg(self.raw) };
        if ptr.is_null() {
            "SQLite error (null errmsg)".to_string()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    pub(super) fn exec(&self, sql: &str) -> Result<(), String> {
        let c_sql = CString::new(sql).map_err(|e| format!("Invalid SQL: {e}"))?;
        let mut errmsg: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            sqlite3_exec(
                self.raw,
                c_sql.as_ptr(),
                None,
                std::ptr::null_mut(),
                &mut errmsg,
            )
        };
        if rc != SQLITE_OK {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { sqlite3_free(errmsg as *mut c_void) };
                s
            } else {
                self.err_msg()
            };
            return Err(format!("SQLite exec error ({rc}): {msg}"));
        }
        Ok(())
    }

    pub(super) fn prepare<'a>(&'a self, sql: &str) -> Result<SqliteStmt<'a>, String> {
        let n_byte = c_int::try_from(sql.len())
            .map_err(|_| format!("SQL statement length exceeds c_int::MAX ({})", sql.len()))?;
        let mut raw_stmt: *mut sqlite3_stmt = std::ptr::null_mut();
        let rc = unsafe {
            sqlite3_prepare_v2(
                self.raw,
                sql.as_ptr() as *const c_char,
                n_byte,
                &mut raw_stmt,
                std::ptr::null_mut(),
            )
        };
        if rc != SQLITE_OK || raw_stmt.is_null() {
            if !raw_stmt.is_null() {
                unsafe {
                    sqlite3_finalize(raw_stmt);
                }
            }
            return Err(format!("SQLite prepare error ({rc}): {}", self.err_msg()));
        }
        Ok(SqliteStmt {
            raw: raw_stmt,
            db: self,
        })
    }
}

pub(super) struct SqliteStmt<'a> {
    raw: *mut sqlite3_stmt,
    db: &'a SqliteDb,
}

impl<'a> Drop for SqliteStmt<'a> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                sqlite3_finalize(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl<'a> SqliteStmt<'a> {
    pub(super) fn reset(&self) -> Result<(), String> {
        let rc1 = unsafe { sqlite3_reset(self.raw) };
        let rc2 = unsafe { sqlite3_clear_bindings(self.raw) };
        if rc1 != SQLITE_OK || rc2 != SQLITE_OK {
            return Err(format!("SQLite reset error: {}", self.db.err_msg()));
        }
        Ok(())
    }

    pub(super) fn bind_i64(&self, idx: c_int, val: i64) -> Result<(), String> {
        let rc = unsafe { sqlite3_bind_int64(self.raw, idx, val) };
        if rc != SQLITE_OK {
            return Err(format!("SQLite bind_int64({idx}): {}", self.db.err_msg()));
        }
        Ok(())
    }

    pub(super) fn bind_f64(&self, idx: c_int, val: f64) -> Result<(), String> {
        let rc = unsafe { sqlite3_bind_double(self.raw, idx, val) };
        if rc != SQLITE_OK {
            return Err(format!("SQLite bind_double({idx}): {}", self.db.err_msg()));
        }
        Ok(())
    }

    pub(super) fn bind_text(&self, idx: c_int, val: &str) -> Result<(), String> {
        let n_bytes = c_int::try_from(val.len())
            .map_err(|_| format!("SQLite bind_text({idx}) length exceeds c_int::MAX"))?;
        let ptr = if val.is_empty() {
            b"\0".as_ptr() as *const c_char
        } else {
            val.as_ptr() as *const c_char
        };
        let rc = unsafe {
            sqlite3_bind_text(self.raw, idx, ptr, n_bytes, SQLITE_TRANSIENT)
        };
        if rc != SQLITE_OK {
            return Err(format!("SQLite bind_text({idx}): {}", self.db.err_msg()));
        }
        Ok(())
    }

    pub(super) fn bind_opt_f64(&self, idx: c_int, val: Option<f64>) -> Result<(), String> {
        match val {
            Some(v) => self.bind_f64(idx, v),
            None => {
                let rc = unsafe { sqlite3_bind_null(self.raw, idx) };
                if rc != SQLITE_OK {
                    return Err(format!("SQLite bind_null({idx}): {}", self.db.err_msg()));
                }
                Ok(())
            }
        }
    }

    pub(super) fn bind_opt_i64(&self, idx: c_int, val: Option<usize>) -> Result<(), String> {
        match val {
            Some(v) => self.bind_i64(idx, v as i64),
            None => {
                let rc = unsafe { sqlite3_bind_null(self.raw, idx) };
                if rc != SQLITE_OK {
                    return Err(format!("SQLite bind_null({idx}): {}", self.db.err_msg()));
                }
                Ok(())
            }
        }
    }

    pub(super) fn bind_opt_text(&self, idx: c_int, val: Option<&str>) -> Result<(), String> {
        match val {
            Some(v) => self.bind_text(idx, v),
            None => {
                let rc = unsafe { sqlite3_bind_null(self.raw, idx) };
                if rc != SQLITE_OK {
                    return Err(format!("SQLite bind_null({idx}): {}", self.db.err_msg()));
                }
                Ok(())
            }
        }
    }

    pub(super) fn step_done(&self) -> Result<(), String> {
        let rc = unsafe { sqlite3_step(self.raw) };
        if rc != SQLITE_DONE {
            return Err(format!("SQLite step_done error ({rc}): {}", self.db.err_msg()));
        }
        Ok(())
    }

    pub(super) fn step_row(&self) -> Result<bool, String> {
        let rc = unsafe { sqlite3_step(self.raw) };
        match rc {
            SQLITE_ROW => Ok(true),
            SQLITE_DONE => Ok(false),
            _ => Err(format!("SQLite step_row error ({rc}): {}", self.db.err_msg())),
        }
    }

    pub(super) fn col_i64(&self, col: c_int) -> i64 {
        unsafe { sqlite3_column_int64(self.raw, col) }
    }

    pub(super) fn col_usize(&self, col: c_int) -> usize {
        unsafe { sqlite3_column_int64(self.raw, col) }.max(0) as usize
    }

    pub(super) fn col_opt_usize(&self, col: c_int) -> Option<usize> {
        if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
            None
        } else {
            Some(self.col_usize(col))
        }
    }

    pub(super) fn col_f64(&self, col: c_int) -> f64 {
        unsafe { sqlite3_column_double(self.raw, col) }
    }

    pub(super) fn col_opt_f64(&self, col: c_int) -> Option<f64> {
        if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
            None
        } else {
            Some(self.col_f64(col))
        }
    }

    pub(super) fn col_text(&self, col: c_int) -> String {
        if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
            return String::new();
        }
        let ptr = unsafe { sqlite3_column_text(self.raw, col) };
        let len = unsafe { sqlite3_column_bytes(self.raw, col) }.max(0) as usize;
        if ptr.is_null() || len == 0 {
            return String::new();
        }
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        String::from_utf8_lossy(slice).into_owned()
    }

    pub(super) fn col_opt_text(&self, col: c_int) -> Option<String> {
        if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
            None
        } else {
            Some(self.col_text(col))
        }
    }
}
} // mod sqlite_ffi

#[cfg(not(target_arch = "wasm32"))]
use sqlite_ffi::*;

// -----------------------------------------------------------------------------
// Hierarchical Alignment Archive Model
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchSeq {
    pub seq_id: usize,
    pub name: String,
    pub comp_id: usize,
    pub local_seq_idx: usize,
    pub orig_offset: usize,
    pub seq_len: usize,
    pub raw_seq: String,
    /// Unmodified raw input string when distinct from post-repair/tokenized `raw_seq`.
    #[serde(default)]
    pub orig_input_seq: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSegment {
    pub local_seq_idx: usize,
    pub seq_id: usize,
    pub start_pos: usize,
    pub end_pos: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollinearBlock {
    pub block_id: usize,
    pub col_start: usize,
    pub col_len: usize,
    pub scale: ColumnScale,
    pub owner_node_id: usize,
    pub segments: Vec<BlockSegment>,
    pub fine_posteriors: Vec<f64>,
    pub bubble_posteriors: Vec<f64>,
    #[serde(default)]
    pub coding_posteriors: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchComponent {
    pub comp_id: usize,
    pub root_node_id: usize,
    pub num_columns: usize,
    pub num_global_fine_cols: usize,
    pub num_clade_local_cols: usize,
    pub num_lineage_private_cols: usize,
    pub mean_core_posterior: f64,
    pub seq_ids: Vec<usize>,
    pub newick_tree: String,
    pub tree_nodes: Vec<TreeNodeRecord>,
    pub blocks: Vec<CollinearBlock>,
    pub horizon_bubbles: Vec<HorizonBubbleReport>,
    pub frameshifts_repaired: Vec<FrameshiftEvent>,
}

fn default_arch_genetic_code_id() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalArchive {
    pub format_version: u32,
    pub mode: SeqMode,
    pub mito_tga_trp: bool,
    /// NCBI translation table ID (1=Standard, 2=Vertebrate Mito, 4=Mito TGA=Trp, 11=Bacterial).
    #[serde(default = "default_arch_genetic_code_id")]
    pub genetic_code_id: u8,
    pub raw_null_cohort_nats: f64,
    pub provenance_cohort_nats: f64,
    pub net_cohort_gain_nats: f64,
    pub seqs: Vec<ArchSeq>,
    pub components: Vec<ArchComponent>,
}

const MAX_ARCHIVE_COLUMNS: usize = 10_000_000;
const MAX_ARCHIVE_NODES: usize = 2_000_000;
const MAX_RENDER_CELLS: usize = 500_000_000;

/// Validate structural integrity and safety invariants on an archive loaded from untrusted `.hnex`/`.hdb`.
fn resolve_archive_genetic_code(genetic_code_id: u8, mito_tga_trp: bool) -> GeneticCode {
    if genetic_code_id != 0 && genetic_code_id != 1 {
        if let Ok(gc) = GeneticCode::from_table_id(genetic_code_id) {
            return gc;
        }
    }
    if mito_tga_trp {
        GeneticCode::mitochondrial_tga_trp()
    } else {
        GeneticCode::standard()
    }
}

/// Guard dense full-matrix expansion (e.g., flat FASTA rendering or full-matrix ASR) against
/// excessive `m * num_columns` allocations without blocking metadata `inspect` or `subset`
/// operations on valid large RLE `.hdb` cohorts.
pub fn check_render_cell_budget(comp: &ArchComponent) -> Result<(), String> {
    let m = comp.seq_ids.len();
    if m.checked_mul(comp.num_columns)
        .map_or(true, |cells| cells > MAX_RENDER_CELLS)
    {
        return Err(format!(
            "Component {} dense matrix size {}x{} exceeds safe render cell limit {} (use `squint subset` to extract a smaller clade/region)",
            comp.comp_id, m, comp.num_columns, MAX_RENDER_CELLS
        ));
    }
    Ok(())
}

fn validate_component(
    comp: &ArchComponent,
    seq_by_id: &HashMap<usize, &ArchSeq>,
    mode: SeqMode,
    partial_window: bool,
) -> Result<(), String> {
    let step = token_step(mode);
    if comp.num_columns > MAX_ARCHIVE_COLUMNS {
        return Err(format!(
            "Component {} num_columns {} exceeds safe limit {}",
            comp.comp_id, comp.num_columns, MAX_ARCHIVE_COLUMNS
        ));
    }
    if comp.num_global_fine_cols > comp.num_columns
        || comp.num_clade_local_cols > comp.num_columns
        || comp.num_lineage_private_cols > comp.num_columns
    {
        return Err(format!(
            "Component {} scale column counts exceed num_columns {}",
            comp.comp_id, comp.num_columns
        ));
    }
    if !comp.mean_core_posterior.is_finite() {
        return Err(format!(
            "Component {} mean_core_posterior is non-finite",
            comp.comp_id
        ));
    }
    let m = comp.seq_ids.len();
    let mut seen_comp_sids: HashSet<usize> = HashSet::with_capacity(m);
    for &sid in &comp.seq_ids {
        if !seq_by_id.contains_key(&sid) {
            return Err(format!(
                "Component {} references missing seq_id {}",
                comp.comp_id, sid
            ));
        }
        if !seen_comp_sids.insert(sid) {
            return Err(format!(
                "Component {} has duplicate seq_id {}",
                comp.comp_id, sid
            ));
        }
    }
    if comp.tree_nodes.len() > MAX_ARCHIVE_NODES {
        return Err(format!(
            "Component {} tree node count {} exceeds safe limit",
            comp.comp_id,
            comp.tree_nodes.len()
        ));
    }
    let n_tree = comp.tree_nodes.len();
    let mut node_map: HashMap<usize, &TreeNodeRecord> = HashMap::with_capacity(n_tree);
    let mut seen_leaf_locs: HashSet<usize> = HashSet::with_capacity(m);
    for nd in &comp.tree_nodes {
        if nd.node_id >= MAX_ARCHIVE_NODES {
            return Err(format!(
                "Component {} node_id {} exceeds safe limit",
                comp.comp_id, nd.node_id
            ));
        }
        if nd.node_id >= n_tree {
            return Err(format!(
                "Component {} node_id {} out of contiguous range 0..{}",
                comp.comp_id, nd.node_id, n_tree
            ));
        }
        if node_map.insert(nd.node_id, nd).is_some() {
            return Err(format!(
                "Component {} has duplicate node_id {}",
                comp.comp_id, nd.node_id
            ));
        }
        if !nd.len_left.is_finite() || !nd.len_right.is_finite() {
            return Err(format!(
                "Component {} node {} has non-finite branch length",
                comp.comp_id, nd.node_id
            ));
        }
        if nd.is_leaf {
            let loc = nd.local_seq_idx.ok_or_else(|| {
                format!(
                    "Component {} leaf node {} is missing local_seq_idx",
                    comp.comp_id, nd.node_id
                )
            })?;
            if loc >= m {
                return Err(format!(
                    "Component {} leaf node {} local_seq_idx {} >= {}",
                    comp.comp_id, nd.node_id, loc, m
                ));
            }
            if !seen_leaf_locs.insert(loc) {
                return Err(format!(
                    "Component {} has duplicate tree leaf for local_seq_idx {}",
                    comp.comp_id, loc
                ));
            }
            if nd.left_node_id.is_some() || nd.right_node_id.is_some() {
                return Err(format!(
                    "Component {} leaf node {} cannot have children",
                    comp.comp_id, nd.node_id
                ));
            }
        } else {
            if nd.local_seq_idx.is_some() {
                return Err(format!(
                    "Component {} internal node {} cannot carry local_seq_idx",
                    comp.comp_id, nd.node_id
                ));
            }
            if nd.left_node_id.is_none() || nd.right_node_id.is_none() {
                return Err(format!(
                    "Component {} internal node {} must have both left and right children",
                    comp.comp_id, nd.node_id
                ));
            }
        }
    }
    if (!comp.tree_nodes.is_empty() || m > 0) && !node_map.contains_key(&comp.root_node_id) {
        return Err(format!(
            "Component {} root_node_id {} not found in tree_nodes",
            comp.comp_id, comp.root_node_id
        ));
    }
    // Child existence check
    for nd in &comp.tree_nodes {
        for child_opt in [nd.left_node_id, nd.right_node_id] {
            if let Some(cid) = child_opt {
                if !node_map.contains_key(&cid) {
                    return Err(format!(
                        "Component {} node {} references missing child {}",
                        comp.comp_id, nd.node_id, cid
                    ));
                }
            }
        }
    }
    // Acyclicity check using iterative 3-color DFS (0=unvisited, 1=visiting, 2=done)
    let mut color: HashMap<usize, u8> = HashMap::with_capacity(comp.tree_nodes.len());
    for nd in &comp.tree_nodes {
        if color.get(&nd.node_id).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(usize, bool)> = vec![(nd.node_id, false)];
        while let Some((nid, expanded)) = stack.pop() {
            if expanded {
                color.insert(nid, 2);
                continue;
            }
            match color.get(&nid).copied().unwrap_or(0) {
                2 => continue,
                1 => {
                    return Err(format!(
                        "Cycle detected in component {} tree at node {}",
                        comp.comp_id, nid
                    ));
                }
                _ => {}
            }
            let rec = node_map.get(&nid).ok_or_else(|| {
                format!(
                    "Component {} references missing tree node {}",
                    comp.comp_id, nid
                )
            })?;
            color.insert(nid, 1);
            stack.push((nid, true));
            if let Some(lid) = rec.left_node_id {
                stack.push((lid, false));
            }
            if let Some(rid) = rec.right_node_id {
                stack.push((rid, false));
            }
        }
    }
    // Single-parent tree invariant (rejects non-cyclic DAG diamonds / shared children)
    let mut parent_count: HashMap<usize, usize> = HashMap::with_capacity(comp.tree_nodes.len());
    for nd in &comp.tree_nodes {
        for child_opt in [nd.left_node_id, nd.right_node_id] {
            if let Some(cid) = child_opt {
                let cnt = parent_count.entry(cid).or_insert(0);
                *cnt += 1;
                if *cnt > 1 {
                    return Err(format!(
                        "Component {} tree node {} has multiple parents",
                        comp.comp_id, cid
                    ));
                }
            }
        }
    }
    if !comp.tree_nodes.is_empty() && parent_count.get(&comp.root_node_id).copied().unwrap_or(0) > 0
    {
        return Err(format!(
            "Component {} root_node_id {} cannot have a parent",
            comp.comp_id, comp.root_node_id
        ));
    }
    // Root reachability check: every declared tree node must be reachable from root_node_id
    if !comp.tree_nodes.is_empty() {
        let mut reachable: HashSet<usize> = HashSet::with_capacity(comp.tree_nodes.len());
        let mut stack = vec![comp.root_node_id];
        while let Some(nid) = stack.pop() {
            if !reachable.insert(nid) {
                continue;
            }
            if let Some(rec) = node_map.get(&nid) {
                if let Some(lid) = rec.left_node_id {
                    stack.push(lid);
                }
                if let Some(rid) = rec.right_node_id {
                    stack.push(rid);
                }
            }
        }
        if reachable.len() != comp.tree_nodes.len() {
            return Err(format!(
                "Component {} has {} unreachable tree nodes (expected {} reachable from root {})",
                comp.comp_id,
                comp.tree_nodes.len() - reachable.len(),
                comp.tree_nodes.len(),
                comp.root_node_id
            ));
        }
    }

    let mut total_block_cols = 0usize;
    let mut expected_col_start = 0usize;
    let mut prev_window_end = 0usize;
    let mut last_seg_end = vec![0usize; m];
    let mut seen_gf = 0usize;
    let mut seen_cl = 0usize;
    let mut seen_lp = 0usize;
    for blk in &comp.blocks {
        if blk.col_len > MAX_ARCHIVE_COLUMNS {
            return Err(format!(
                "Component {} block {} col_len {} exceeds safe limit",
                comp.comp_id, blk.block_id, blk.col_len
            ));
        }
        if blk.col_len > 0 && blk.segments.is_empty() {
            return Err(format!(
                "Component {} block {} has col_len={} with zero segments",
                comp.comp_id, blk.block_id, blk.col_len
            ));
        }
        match blk.scale {
            ColumnScale::GlobalFine => seen_gf = seen_gf.saturating_add(blk.col_len),
            ColumnScale::CladeLocalFine => seen_cl = seen_cl.saturating_add(blk.col_len),
            ColumnScale::LineagePrivate => seen_lp = seen_lp.saturating_add(blk.col_len),
        }
        if !partial_window {
            if blk.col_start != expected_col_start {
                return Err(format!(
                    "Component {} block {} col_start {} != expected {} (out-of-order or overlapping blocks)",
                    comp.comp_id, blk.block_id, blk.col_start, expected_col_start
                ));
            }
            expected_col_start = expected_col_start
                .checked_add(blk.col_len)
                .ok_or_else(|| "Archive column coordinate overflow".to_string())?;
        } else {
            if blk.col_start < prev_window_end {
                return Err(format!(
                    "Component {} windowed block {} overlaps previous block (col_start {} < {})",
                    comp.comp_id, blk.block_id, blk.col_start, prev_window_end
                ));
            }
            prev_window_end = blk
                .col_start
                .checked_add(blk.col_len)
                .ok_or_else(|| "Archive column coordinate overflow".to_string())?;
        }
        if blk.fine_posteriors.iter().any(|v| !v.is_finite())
            || blk.bubble_posteriors.iter().any(|v| !v.is_finite())
            || blk.coding_posteriors.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "Component {} block {} contains non-finite posterior value",
                comp.comp_id, blk.block_id
            ));
        }
        if !blk.fine_posteriors.is_empty() && blk.fine_posteriors.len() != blk.col_len {
            return Err(format!(
                "Component {} block {} fine_posteriors len {} != col_len {}",
                comp.comp_id,
                blk.block_id,
                blk.fine_posteriors.len(),
                blk.col_len
            ));
        }
        if !blk.bubble_posteriors.is_empty() && blk.bubble_posteriors.len() != blk.col_len {
            return Err(format!(
                "Component {} block {} bubble_posteriors len {} != col_len {}",
                comp.comp_id,
                blk.block_id,
                blk.bubble_posteriors.len(),
                blk.col_len
            ));
        }
        if !blk.coding_posteriors.is_empty() && blk.coding_posteriors.len() != blk.col_len {
            return Err(format!(
                "Component {} block {} coding_posteriors len {} != col_len {}",
                comp.comp_id,
                blk.block_id,
                blk.coding_posteriors.len(),
                blk.col_len
            ));
        }
        total_block_cols = total_block_cols
            .checked_add(blk.col_len)
            .ok_or_else(|| "Archive column count overflow".to_string())?;
        let mut seen_seg_loc: HashSet<usize> = HashSet::with_capacity(blk.segments.len());
        for seg in &blk.segments {
            if seg.local_seq_idx >= m {
                return Err(format!(
                    "Component {} block {} segment local_seq_idx {} >= {}",
                    comp.comp_id, blk.block_id, seg.local_seq_idx, m
                ));
            }
            if !seen_seg_loc.insert(seg.local_seq_idx) {
                return Err(format!(
                    "Component {} block {} has duplicate segment for local_seq_idx {}",
                    comp.comp_id, blk.block_id, seg.local_seq_idx
                ));
            }
            if comp.seq_ids[seg.local_seq_idx] != seg.seq_id {
                return Err(format!(
                    "Component {} block {} segment seq_id {} does not match component seq_ids[{}]={}",
                    comp.comp_id,
                    blk.block_id,
                    seg.seq_id,
                    seg.local_seq_idx,
                    comp.seq_ids[seg.local_seq_idx]
                ));
            }
            let aseq = seq_by_id.get(&seg.seq_id).ok_or_else(|| {
                format!(
                    "Component {} block {} references missing seq_id {}",
                    comp.comp_id, blk.block_id, seg.seq_id
                )
            })?;
            let end_bytes = seg.end_pos.checked_mul(step).ok_or_else(|| {
                format!(
                    "Component {} block {} segment end_pos {} overflow for '{}'",
                    comp.comp_id, blk.block_id, seg.end_pos, aseq.name
                )
            })?;
            if seg.start_pos > seg.end_pos
                || seg.end_pos - seg.start_pos != blk.col_len
                || end_bytes > aseq.raw_seq.len()
            {
                return Err(format!(
                    "Component {} block {} segment {}..{} incompatible with col_len {} or raw_seq len {} for '{}'",
                    comp.comp_id,
                    blk.block_id,
                    seg.start_pos,
                    seg.end_pos,
                    blk.col_len,
                    aseq.raw_seq.len(),
                    aseq.name
                ));
            }
            if seg.start_pos < last_seg_end[seg.local_seq_idx] {
                return Err(format!(
                    "Component {} block {} segment {}..{} overlaps or moves backward past {} for '{}'",
                    comp.comp_id,
                    blk.block_id,
                    seg.start_pos,
                    seg.end_pos,
                    last_seg_end[seg.local_seq_idx],
                    aseq.name
                ));
            }
            last_seg_end[seg.local_seq_idx] = seg.end_pos;
        }
    }
    if total_block_cols > MAX_ARCHIVE_COLUMNS {
        return Err(format!(
            "Component {} total block columns {} exceeds safe limit",
            comp.comp_id, total_block_cols
        ));
    }
    if !partial_window {
        if total_block_cols != comp.num_columns {
            return Err(format!(
                "Component {} block columns sum {} != num_columns {}",
                comp.comp_id, total_block_cols, comp.num_columns
            ));
        }
        if seen_gf != comp.num_global_fine_cols
            || seen_cl != comp.num_clade_local_cols
            || seen_lp != comp.num_lineage_private_cols
        {
            return Err(format!(
                "Component {} block scale counts ({seen_gf}/{seen_cl}/{seen_lp}) != header ({}/{}/{})",
                comp.comp_id,
                comp.num_global_fine_cols,
                comp.num_clade_local_cols,
                comp.num_lineage_private_cols
            ));
        }
    }
    if partial_window && total_block_cols > comp.num_columns {
        return Err(format!(
            "Component {} windowed block columns {} > num_columns {}",
            comp.comp_id, total_block_cols, comp.num_columns
        ));
    }
    // Validate Horizon Bubble float finiteness & interval bounds against component sequences
    for (bidx, hb) in comp.horizon_bubbles.iter().enumerate() {
        if !hb.macro_biophys_gain_nats.is_finite()
            || !hb.delta_hydropathy.is_finite()
            || !hb.delta_charge.is_finite()
            || hb.delta_gc.map_or(false, |v| !v.is_finite())
            || hb.delta_purine.map_or(false, |v| !v.is_finite())
        {
            return Err(format!(
                "Component {} bubble {} contains non-finite numeric field",
                comp.comp_id, bidx
            ));
        }
        for &(loc, st, ln) in hb.left_intervals.iter().chain(hb.right_intervals.iter()) {
            if loc >= m {
                return Err(format!(
                    "Component {} bubble {} interval local_seq_idx {} >= {}",
                    comp.comp_id, bidx, loc, m
                ));
            }
            let sid = comp.seq_ids[loc];
            if let Some(aseq) = seq_by_id.get(&sid) {
                let end_tok = st.checked_add(ln).ok_or_else(|| {
                    format!(
                        "Component {} bubble {} interval overflow ({}+{})",
                        comp.comp_id, bidx, st, ln
                    )
                })?;
                let end_b = end_tok.checked_mul(step).ok_or_else(|| {
                    format!(
                        "Component {} bubble {} interval byte overflow",
                        comp.comp_id, bidx
                    )
                })?;
                if end_b > aseq.raw_seq.len() {
                    return Err(format!(
                        "Component {} bubble {} interval {}..{} exceeds raw_seq len {} for '{}'",
                        comp.comp_id, bidx, st, end_tok, aseq.raw_seq.len(), aseq.name
                    ));
                }
            }
        }
    }
    for (fidx, fs) in comp.frameshifts_repaired.iter().enumerate() {
        if !fs.mdl_gain_nats.is_finite() {
            return Err(format!(
                "Component {} frameshift {} mdl_gain_nats is non-finite",
                comp.comp_id, fidx
            ));
        }
    }
    Ok(())
}

pub fn validate_archive(arch: &HierarchicalArchive) -> Result<(), String> {
    if arch.format_version == 0 || arch.format_version > 1 {
        return Err(format!(
            "Unsupported archive format_version {} (supported: 1)",
            arch.format_version
        ));
    }
    if !arch.raw_null_cohort_nats.is_finite()
        || !arch.provenance_cohort_nats.is_finite()
        || !arch.net_cohort_gain_nats.is_finite()
    {
        return Err("Archive header contains non-finite MDL float".to_string());
    }
    let step = token_step(arch.mode);
    let mut seq_by_id: HashMap<usize, &ArchSeq> = HashMap::with_capacity(arch.seqs.len());
    for s in &arch.seqs {
        if seq_by_id.insert(s.seq_id, s).is_some() {
            return Err(format!("Duplicate seq_id {} in archive", s.seq_id));
        }
        if !s.raw_seq.is_ascii() {
            return Err(format!(
                "Sequence {} ('{}') contains non-ASCII bytes in raw_seq",
                s.seq_id, s.name
            ));
        }
        if s.seq_len
            .checked_mul(step)
            .is_none_or(|bytes| bytes > s.raw_seq.len())
        {
            return Err(format!(
                "Sequence {} ('{}') seq_len {} * {} exceeds raw_seq byte len {}",
                s.seq_id,
                s.name,
                s.seq_len,
                step,
                s.raw_seq.len()
            ));
        }
    }
    let mut total_archive_cols = 0usize;
    for comp in &arch.components {
        total_archive_cols = total_archive_cols
            .checked_add(comp.num_columns)
            .ok_or_else(|| "Archive total column count overflow".to_string())?;
        if total_archive_cols > MAX_ARCHIVE_COLUMNS {
            return Err(format!(
                "Archive total columns {total_archive_cols} across components exceeds safe limit {MAX_ARCHIVE_COLUMNS}"
            ));
        }
        validate_component(comp, &seq_by_id, arch.mode, false)?;
    }
    Ok(())
}

impl HierarchicalArchive {
    pub fn validate(&self) -> Result<(), String> {
        validate_archive(self)
    }
}

#[derive(Debug, Clone, Default)]
pub struct SubsetSpec {
    pub component_id: Option<usize>,
    pub clade: Option<String>,
    pub taxa: Option<Vec<String>>,
    /// `(seq_name, start1, end1)` in 1-based inclusive coordinates.
    pub region: Option<(String, usize, usize)>,
    pub global_core_only: bool,
}

#[inline]
fn token_step(mode: SeqMode) -> usize {
    if mode == SeqMode::Codon {
        3
    } else {
        1
    }
}

#[inline]
fn mode_to_str(mode: SeqMode) -> &'static str {
    match mode {
        SeqMode::Protein => "protein",
        SeqMode::Dna => "dna",
        SeqMode::Codon => "codon",
        SeqMode::Hybrid => "hybrid",
    }
}

fn str_to_mode(s: &str) -> Result<SeqMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "protein" | "aa" => Ok(SeqMode::Protein),
        "dna" | "nt" => Ok(SeqMode::Dna),
        "codon" => Ok(SeqMode::Codon),
        "hybrid" | "exon-intron" | "codon+dna" => Ok(SeqMode::Hybrid),
        other => Err(format!("Unknown sequence mode in archive: '{other}'")),
    }
}

#[inline]
fn scale_to_str(scale: ColumnScale) -> &'static str {
    match scale {
        ColumnScale::GlobalFine => "GlobalFine",
        ColumnScale::CladeLocalFine => "CladeLocalFine",
        ColumnScale::LineagePrivate => "LineagePrivate",
    }
}

fn str_to_scale(s: &str) -> Result<ColumnScale, String> {
    match s {
        "GlobalFine" => Ok(ColumnScale::GlobalFine),
        "CladeLocalFine" => Ok(ColumnScale::CladeLocalFine),
        "LineagePrivate" => Ok(ColumnScale::LineagePrivate),
        other => Err(format!("Unknown ColumnScale: '{other}'")),
    }
}

impl HierarchicalArchive {
    pub fn from_ledger(ledger: &CohortHomologyLedger) -> Self {
        let step = token_step(ledger.mode);
        let mut seqs = Vec::new();
        let mut components = Vec::with_capacity(ledger.components.len());

        for comp in &ledger.components {
            let m = comp.sequence_ids.len();
            let mut comp_seq_ids = Vec::with_capacity(m);
            for local_idx in 0..m {
                let global_id = seqs.len();
                let (ref name, ref raw_seq) = comp.unaligned_seqs[local_idx];
                let orig_input_seq = comp
                    .orig_input_seqs
                    .get(local_idx)
                    .map(|(_, o)| o)
                    .filter(|o| !o.is_empty() && o.as_str() != raw_seq.as_str())
                    .cloned();
                comp_seq_ids.push(global_id);
                seqs.push(ArchSeq {
                    seq_id: global_id,
                    name: name.clone(),
                    comp_id: comp.component_id,
                    local_seq_idx: local_idx,
                    orig_offset: 0,
                    seq_len: raw_seq.len() / step,
                    raw_seq: raw_seq.clone(),
                    orig_input_seq,
                });
            }

            let aln_bytes: Vec<&[u8]> = comp
                .aligned_fasta
                .iter()
                .map(|(_, s)| s.as_bytes())
                .collect();
            let mut cursors = vec![0usize; m];
            let mut blocks: Vec<CollinearBlock> = Vec::new();

            for c_idx in 0..comp.num_columns {
                let meta_c = &comp.columns[c_idx];
                let mut present_pos: Vec<(usize, usize)> = Vec::new();
                for t in 0..m {
                    let sl = &aln_bytes[t][c_idx * step..(c_idx + 1) * step];
                    let is_gap = sl.iter().all(|&b| b == b'-' || b == b'.' || b == b'?');
                    if !is_gap {
                        present_pos.push((t, cursors[t]));
                        cursors[t] += 1;
                    }
                }

                let can_coalesce = if let Some(last) = blocks.last() {
                    last.scale == meta_c.scale
                        && last.owner_node_id == meta_c.owner_node_id
                        && last.segments.len() == present_pos.len()
                        && last
                            .segments
                            .iter()
                            .zip(present_pos.iter())
                            .all(|(seg, &(t, pos))| {
                                seg.local_seq_idx == t && seg.end_pos == pos
                            })
                } else {
                    false
                };

                if can_coalesce {
                    let last = blocks.last_mut().unwrap();
                    last.col_len += 1;
                    for seg in &mut last.segments {
                        seg.end_pos += 1;
                    }
                    last.fine_posteriors.push(meta_c.mean_fine_posterior);
                    last.bubble_posteriors.push(meta_c.coarse_bubble_posterior);
                    last.coding_posteriors.push(meta_c.coding_posterior);
                } else {
                    let block_id = blocks.len();
                    let segments = present_pos
                        .into_iter()
                        .map(|(t, pos)| BlockSegment {
                            local_seq_idx: t,
                            seq_id: comp_seq_ids[t],
                            start_pos: pos,
                            end_pos: pos + 1,
                        })
                        .collect();
                    blocks.push(CollinearBlock {
                        block_id,
                        col_start: c_idx,
                        col_len: 1,
                        scale: meta_c.scale,
                        owner_node_id: meta_c.owner_node_id,
                        segments,
                        fine_posteriors: vec![meta_c.mean_fine_posterior],
                        bubble_posteriors: vec![meta_c.coarse_bubble_posterior],
                        coding_posteriors: vec![meta_c.coding_posterior],
                    });
                }
            }

            components.push(ArchComponent {
                comp_id: comp.component_id,
                root_node_id: comp.root_node_id,
                num_columns: comp.num_columns,
                num_global_fine_cols: comp.num_global_fine_cols,
                num_clade_local_cols: comp.num_clade_local_cols,
                num_lineage_private_cols: comp.num_lineage_private_cols,
                mean_core_posterior: comp.mean_core_posterior,
                seq_ids: comp_seq_ids,
                newick_tree: comp.newick_tree.clone(),
                tree_nodes: comp.tree_nodes.clone(),
                blocks,
                horizon_bubbles: comp.horizon_bubbles.clone(),
                frameshifts_repaired: comp.frameshifts_repaired.clone(),
            });
        }

        HierarchicalArchive {
            format_version: 1,
            mode: ledger.mode,
            mito_tga_trp: ledger.mito_tga_trp,
            genetic_code_id: if ledger.genetic_code_id != 0 {
                ledger.genetic_code_id
            } else if ledger.mito_tga_trp {
                4
            } else {
                1
            },
            raw_null_cohort_nats: ledger.raw_null_cohort_nats,
            provenance_cohort_nats: ledger.provenance_cohort_nats,
            net_cohort_gain_nats: ledger.net_cohort_gain_nats,
            seqs,
            components,
        }
    }

    /// Resolve the active `GeneticCode` for this archive (backward-compatible with pre-`genetic_code_id` archives).
    pub fn genetic_code(&self) -> GeneticCode {
        resolve_archive_genetic_code(self.genetic_code_id, self.mito_tga_trp)
    }

    pub fn to_ledger(&self) -> CohortHomologyLedger {
        let seqs_by_id: HashMap<usize, &ArchSeq> =
            self.seqs.iter().map(|s| (s.seq_id, s)).collect();
        let mut components = Vec::with_capacity(self.components.len());
        for comp in &self.components {
            let mut sequence_ids = Vec::with_capacity(comp.seq_ids.len());
            let mut unaligned_seqs = Vec::with_capacity(comp.seq_ids.len());
            let mut orig_input_seqs = Vec::with_capacity(comp.seq_ids.len());
            for &sid in &comp.seq_ids {
                if let Some(s) = seqs_by_id.get(&sid) {
                    sequence_ids.push(s.name.clone());
                    unaligned_seqs.push((s.name.clone(), s.raw_seq.clone()));
                    orig_input_seqs.push((
                        s.name.clone(),
                        s.orig_input_seq.clone().unwrap_or_else(|| s.raw_seq.clone()),
                    ));
                }
            }
            let aligned_fasta = render_component_matrix(comp, &self.seqs, self.mode, false);
            let mut columns = Vec::with_capacity(comp.num_columns);
            let mut sorted_blocks: Vec<&CollinearBlock> = comp.blocks.iter().collect();
            sorted_blocks.sort_by_key(|b| b.col_start);
            for blk in sorted_blocks {
                let np = blk.segments.len();
                for offset in 0..blk.col_len {
                    let c_idx = blk.col_start + offset;
                    let fine_p = blk.fine_posteriors.get(offset).copied().unwrap_or(1.0);
                    let bub_p = blk.bubble_posteriors.get(offset).copied().unwrap_or(0.0);
                    let cod_p = blk.coding_posteriors.get(offset).copied().unwrap_or(0.0);
                    columns.push(AnnotatedColumn {
                        col_index: c_idx,
                        scale: blk.scale,
                        owner_node_id: blk.owner_node_id,
                        num_present: np,
                        mean_fine_posterior: fine_p,
                        coarse_bubble_posterior: bub_p,
                        coding_posterior: cod_p,
                    });
                }
            }
            components.push(HomologyComponentReport {
                component_id: comp.comp_id,
                sequence_ids,
                newick_tree: comp.newick_tree.clone(),
                root_node_id: comp.root_node_id,
                tree_nodes: comp.tree_nodes.clone(),
                unaligned_seqs,
                orig_input_seqs,
                num_columns: comp.num_columns,
                num_global_fine_cols: comp.num_global_fine_cols,
                num_clade_local_cols: comp.num_clade_local_cols,
                num_lineage_private_cols: comp.num_lineage_private_cols,
                mean_core_posterior: comp.mean_core_posterior,
                horizon_bubbles: comp.horizon_bubbles.clone(),
                frameshifts_repaired: comp.frameshifts_repaired.clone(),
                aligned_fasta,
                columns,
            });
        }
        CohortHomologyLedger {
            mode: self.mode,
            mito_tga_trp: self.mito_tga_trp,
            genetic_code_id: self.genetic_code().table_id,
            num_sequences: self.seqs.len(),
            raw_null_cohort_nats: self.raw_null_cohort_nats,
            provenance_cohort_nats: self.provenance_cohort_nats,
            net_cohort_gain_nats: self.net_cohort_gain_nats,
            num_homology_components: components.len(),
            components,
            pairwise_summary: Vec::new(),
        }
    }
}

/// Iterative O(N)-space Euler-tour ancestor/descendant index for a component's guide tree.
/// Replaces the O(M^2) dense boolean table (902 MB at 20k taxa -> ~1 MB) and avoids stack
/// overflow on arbitrarily deep caterpillar trees.
struct TreeEulerIndex {
    tin: Vec<usize>,
    tout: Vec<usize>,
    leaf_node_of: Vec<usize>,
    subtree_leaves: Vec<usize>,
}

impl TreeEulerIndex {
    fn build(tree_nodes: &[TreeNodeRecord], root_node_id: usize, m: usize) -> Self {
        let mut node_by_id: HashMap<usize, usize> = HashMap::with_capacity(tree_nodes.len());
        let mut max_id = root_node_id;
        let mut leaf_node_of = vec![usize::MAX; m];
        for (idx, rec) in tree_nodes.iter().enumerate() {
            node_by_id.insert(rec.node_id, idx);
            max_id = max_id.max(rec.node_id);
            if rec.is_leaf {
                if let Some(loc) = rec.local_seq_idx {
                    if loc < m {
                        leaf_node_of[loc] = rec.node_id;
                    }
                }
            }
        }
        let n_slots = max_id + 1;
        let mut tin = vec![usize::MAX; n_slots];
        let mut tout = vec![0usize; n_slots];
        let mut subtree_leaves = vec![0usize; n_slots];
        let mut visited = vec![false; n_slots];
        let mut timer = 0usize;

        // Start from root_node_id first, then any remaining roots defensively
        let mut seeds = Vec::with_capacity(1 + tree_nodes.len());
        seeds.push(root_node_id);
        for rec in tree_nodes {
            if rec.node_id != root_node_id {
                seeds.push(rec.node_id);
            }
        }
        let mut stack: Vec<(usize, bool)> = Vec::new();
        for start in seeds {
            if start >= n_slots || visited[start] || !node_by_id.contains_key(&start) {
                continue;
            }
            stack.push((start, false));
            while let Some((nid, exiting)) = stack.pop() {
                if exiting {
                    tout[nid] = timer;
                    if let Some(&ridx) = node_by_id.get(&nid) {
                        let rec = &tree_nodes[ridx];
                        if rec.is_leaf {
                            subtree_leaves[nid] = 1;
                        } else {
                            let l_cnt = rec
                                .left_node_id
                                .and_then(|l| subtree_leaves.get(l).copied())
                                .unwrap_or(0);
                            let r_cnt = rec
                                .right_node_id
                                .and_then(|r| subtree_leaves.get(r).copied())
                                .unwrap_or(0);
                            subtree_leaves[nid] = l_cnt + r_cnt;
                        }
                    }
                    continue;
                }
                if visited[nid] {
                    continue;
                }
                visited[nid] = true;
                tin[nid] = timer;
                timer += 1;
                stack.push((nid, true));
                if let Some(&ridx) = node_by_id.get(&nid) {
                    let rec = &tree_nodes[ridx];
                    if let Some(rid) = rec.right_node_id {
                        if rid < n_slots && !visited[rid] {
                            stack.push((rid, false));
                        }
                    }
                    if let Some(lid) = rec.left_node_id {
                        if lid < n_slots && !visited[lid] {
                            stack.push((lid, false));
                        }
                    }
                }
            }
        }
        Self {
            tin,
            tout,
            leaf_node_of,
            subtree_leaves,
        }
    }

    #[inline]
    fn is_descendant(&self, owner_node_id: usize, local_seq_idx: usize) -> bool {
        if owner_node_id >= self.tin.len() || local_seq_idx >= self.leaf_node_of.len() {
            return true;
        }
        let ln = self.leaf_node_of[local_seq_idx];
        if ln >= self.tin.len() || self.tin[owner_node_id] == usize::MAX || self.tin[ln] == usize::MAX {
            return true;
        }
        self.tin[owner_node_id] <= self.tin[ln] && self.tout[ln] <= self.tout[owner_node_id]
    }

    #[inline]
    fn subtree_leaf_count(&self, node_id: usize) -> usize {
        self.subtree_leaves.get(node_id).copied().unwrap_or(0)
    }
}

/// Expand RLE collinear blocks back into per-sequence aligned strings.
/// When `distinguish_horizon` is true, absent descendants of `block.owner_node_id` emit `-`/`---`
/// (genuine clade-internal indels), while absent non-descendants emit `.`/`...` (across a Coarse Horizon).
pub fn render_component_matrix(
    comp: &ArchComponent,
    seqs: &[ArchSeq],
    mode: SeqMode,
    distinguish_horizon: bool,
) -> Vec<(String, String)> {
    let m = comp.seq_ids.len();
    let step = token_step(mode);
    let gap_tok = if mode == SeqMode::Codon { "---" } else { "-" };
    let miss_tok = if mode == SeqMode::Codon { "..." } else { "." };

    let euler_opt = if distinguish_horizon {
        Some(TreeEulerIndex::build(&comp.tree_nodes, comp.root_node_id, m))
    } else {
        None
    };

    let mut rows: Vec<String> = (0..m)
        .map(|_| String::with_capacity(comp.num_columns.saturating_mul(step)))
        .collect();
    let comp_set: HashSet<usize> = comp.seq_ids.iter().copied().collect();
    let mut seq_map: HashMap<usize, &ArchSeq> = HashMap::with_capacity(m);
    for s in seqs {
        if comp_set.contains(&s.seq_id) {
            seq_map.insert(s.seq_id, s);
        }
    }
    // Dense index by local_seq_idx to eliminate per-cell HashMap lookups.
    let seq_by_local: Vec<&ArchSeq> = comp.seq_ids.iter().map(|sid| seq_map[sid]).collect();

    let mut present_start: Vec<Option<usize>> = vec![None; m];
    let mut gap_run = String::new();
    let mut miss_run = String::new();
    for block in &comp.blocks {
        if block.col_len == 0 {
            continue;
        }
        present_start.fill(None);
        for seg in &block.segments {
            present_start[seg.local_seq_idx] = Some(seg.start_pos);
        }
        let span_bytes = block.col_len * step;
        if gap_run.len() < span_bytes {
            gap_run.reserve(span_bytes - gap_run.len());
            while gap_run.len() < span_bytes {
                gap_run.push_str(gap_tok);
            }
        }
        if miss_run.len() < span_bytes {
            miss_run.reserve(span_bytes - miss_run.len());
            while miss_run.len() < span_bytes {
                miss_run.push_str(miss_tok);
            }
        }
        let gap_slice = &gap_run[..span_bytes];
        let miss_slice = &miss_run[..span_bytes];

        for t in 0..m {
            if let Some(st) = present_start[t] {
                let s = &seq_by_local[t].raw_seq;
                let a = st * step;
                let b = a + span_bytes;
                if let Some(chunk) = s.get(a..b) {
                    rows[t].push_str(chunk);
                } else {
                    for off in 0..block.col_len {
                        let p = (st + off) * step;
                        if let Some(tok) = s.get(p..p + step) {
                            rows[t].push_str(tok);
                        } else {
                            rows[t].push_str(miss_tok);
                        }
                    }
                }
            } else if let Some(ref euler) = euler_opt {
                if !euler.is_descendant(block.owner_node_id, t) {
                    rows[t].push_str(miss_slice);
                } else {
                    rows[t].push_str(gap_slice);
                }
            } else {
                rows[t].push_str(gap_slice);
            }
        }
    }

    seq_by_local
        .iter()
        .enumerate()
        .map(|(t, s)| (s.name.clone(), std::mem::take(&mut rows[t])))
        .collect()
}

pub fn write_flat_fasta_str(arch: &HierarchicalArchive, distinguish_horizon: bool) -> String {
    let mut buf = String::new();
    let multi = arch.components.len() > 1;
    for comp in &arch.components {
        for (name, aln) in render_component_matrix(comp, &arch.seqs, arch.mode, distinguish_horizon) {
            if multi {
                buf.push_str(&format!(">{} component={}\n{}\n", name, comp.comp_id, aln));
            } else {
                buf.push_str(&format!(">{}\n{}\n", name, aln));
            }
        }
    }
    buf
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_flat_fasta_file(path: &Path, arch: &HierarchicalArchive) -> Result<(), String> {
    for comp in &arch.components {
        check_render_cell_budget(comp)?;
    }
    let buf = write_flat_fasta_str(arch, false);
    fs::write(path, buf).map_err(|e| format!("Failed to write FASTA '{}': {e}", path.display()))
}

// -----------------------------------------------------------------------------
// Tier 1: Extended NEXUS (.hnex)
// -----------------------------------------------------------------------------

fn nexus_safe_label(s: &str) -> String {
    let needs_quotes = s.is_empty()
        || s.bytes().any(|b| {
            b.is_ascii_whitespace()
                || matches!(
                    b,
                    b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'/' | b'\\' | b',' | b';' | b':' | b'=' | b'*' | b'\'' | b'"' | b'<' | b'>' | b'^' | b'+' | b'-'
                )
        });
    if needs_quotes {
        format!("'{}'", s.replace('\'', "''"))
    } else {
        s.to_string()
    }
}

/// Escape attribute string so NO `;`, `[`, `]`, `"`, `%`, CR, or LF appears unencoded inside `BEGIN HOMOLOGY;`,
/// preserving multi-byte UTF-8 characters losslessly.
fn hnex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '"' => out.push_str("%22"),
            ';' => out.push_str("%3B"),
            '[' => out.push_str("%5B"),
            ']' => out.push_str("%5D"),
            '\n' => out.push_str("%0A"),
            '\r' => out.push_str("%0D"),
            _ => out.push(ch),
        }
    }
    out
}

fn hnex_unescape(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn fmt_f64_csv(vals: &[f64]) -> String {
    let mut out = String::new();
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out
}

fn parse_f64_csv(s: &str) -> Result<Vec<f64>, String> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| tok.parse::<f64>().map_err(|e| format!("Invalid f64 '{tok}': {e}")))
        .collect()
}

fn fmt_intervals(ivs: &[(usize, usize, usize)]) -> String {
    let mut out = String::new();
    for (i, &(t, st, len)) in ivs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{t}:{st}:{len}"));
    }
    out
}

fn parse_intervals(s: &str) -> Result<Vec<(usize, usize, usize)>, String> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| {
            let mut it = tok.split(':');
            let a = it
                .next()
                .ok_or_else(|| format!("Malformed interval '{tok}'"))?
                .parse::<usize>()
                .map_err(|e| format!("Malformed interval '{tok}': {e}"))?;
            let b = it
                .next()
                .ok_or_else(|| format!("Malformed interval '{tok}'"))?
                .parse::<usize>()
                .map_err(|e| format!("Malformed interval '{tok}': {e}"))?;
            let c = it
                .next()
                .ok_or_else(|| format!("Malformed interval '{tok}'"))?
                .parse::<usize>()
                .map_err(|e| format!("Malformed interval '{tok}': {e}"))?;
            Ok((a, b, c))
        })
        .collect()
}

fn fmt_segments(segs: &[BlockSegment]) -> String {
    let mut out = String::new();
    for (i, seg) in segs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{}:{}:{}:{}",
            seg.local_seq_idx, seg.seq_id, seg.start_pos, seg.end_pos
        ));
    }
    out
}

fn parse_segments(s: &str) -> Result<Vec<BlockSegment>, String> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| {
            let parts: Vec<&str> = tok.split(':').collect();
            if parts.len() != 4 {
                return Err(format!("Malformed segment '{tok}'"));
            }
            Ok(BlockSegment {
                local_seq_idx: parts[0].parse().map_err(|e| format!("{e}"))?,
                seq_id: parts[1].parse().map_err(|e| format!("{e}"))?,
                start_pos: parts[2].parse().map_err(|e| format!("{e}"))?,
                end_pos: parts[3].parse().map_err(|e| format!("{e}"))?,
            })
        })
        .collect()
}

pub fn write_hnex_str(arch: &HierarchicalArchive) -> String {
    let mut out = String::new();
    out.push_str("#NEXUS\n");
    out.push_str("[Generated by SQUINT (Scale-Quotiented Unaligned-Interval Network Transducer) - Two-Tier Multi-Scale Homology Archive]\n\n");

    let datatype = match arch.mode {
        SeqMode::Protein => "PROTEIN",
        SeqMode::Dna | SeqMode::Codon | SeqMode::Hybrid => "DNA",
    };

    if let Some(comp0) = arch.components.first() {
        let step = token_step(arch.mode);
        let ntax = comp0.seq_ids.len();
        let nchar = comp0.num_columns * step;
        if ntax > 0 && nchar > 0 {
            out.push_str("BEGIN DATA;\n");
            out.push_str(&format!("    DIMENSIONS NTAX={} NCHAR={};\n", ntax, nchar));
            out.push_str(&format!(
                "    FORMAT DATATYPE={} GAP=- MISSING=.;\n",
                datatype
            ));
            out.push_str("    MATRIX\n");
            for (name, row) in render_component_matrix(comp0, &arch.seqs, arch.mode, true) {
                out.push_str(&format!("    {} {}\n", nexus_safe_label(&name), row));
            }
            out.push_str("    ;\n");
            out.push_str("END;\n\n");
        }
    }

    if !arch.components.is_empty() {
        out.push_str("BEGIN TREES;\n");
        for comp in &arch.components {
            let tree_body = comp.newick_tree.trim_end_matches(';');
            out.push_str(&format!(
                "    TREE comp_{} = {};\n",
                comp.comp_id, tree_body
            ));
        }
        out.push_str("END;\n\n");
    }

    out.push_str("BEGIN HOMOLOGY;\n");
    out.push_str(&format!(
        "    META version={} mode={} mito_tga_trp={} gcode={} raw_null_nats={} prov_nats={} net_gain_nats={} nseqs={} ncomps={};\n",
        arch.format_version,
        mode_to_str(arch.mode),
        arch.mito_tga_trp,
        arch.genetic_code().table_id,
        arch.raw_null_cohort_nats,
        arch.provenance_cohort_nats,
        arch.net_cohort_gain_nats,
        arch.seqs.len(),
        arch.components.len()
    ));

    for seq in &arch.seqs {
        let orig_extra = match &seq.orig_input_seq {
            Some(orig) if orig != &seq.raw_seq => {
                format!(" orig_input=\"{}\"", hnex_escape(orig))
            }
            _ => String::new(),
        };
        out.push_str(&format!(
            "    SEQ id={} name=\"{}\" comp={} local={} orig_offset={} len={} raw=\"{}\"{};\n",
            seq.seq_id,
            hnex_escape(&seq.name),
            seq.comp_id,
            seq.local_seq_idx,
            seq.orig_offset,
            seq.seq_len,
            hnex_escape(&seq.raw_seq),
            orig_extra,
        ));
    }

    for comp in &arch.components {
        out.push_str(&format!(
            "    COMP id={} root={} n_cols={} n_global={} n_clade={} n_priv={} mean_p_core={} seq_ids=\"{}\" newick=\"{}\";\n",
            comp.comp_id,
            comp.root_node_id,
            comp.num_columns,
            comp.num_global_fine_cols,
            comp.num_clade_local_cols,
            comp.num_lineage_private_cols,
            comp.mean_core_posterior,
            comp.seq_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(","),
            hnex_escape(&comp.newick_tree),
        ));

        for node in &comp.tree_nodes {
            let l_str = node
                .left_node_id
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string());
            let r_str = node
                .right_node_id
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string());
            let s_str = node
                .local_seq_idx
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string());
            out.push_str(&format!(
                "    NODE comp={} id={} leaf={} label=\"{}\" left={} right={} len_l={} len_r={} seq={};\n",
                comp.comp_id,
                node.node_id,
                node.is_leaf,
                hnex_escape(&node.label),
                l_str,
                r_str,
                node.len_left,
                node.len_right,
                s_str,
            ));
        }

        for blk in &comp.blocks {
            let cod_csv = if blk.coding_posteriors.iter().any(|&v| v > 0.0) {
                format!(" p_cod=\"{}\"", fmt_f64_csv(&blk.coding_posteriors))
            } else {
                String::new()
            };
            out.push_str(&format!(
                "    BLOCK comp={} id={} col_start={} col_len={} scale={} owner={} segs=\"{}\" p_fine=\"{}\" p_bub=\"{}\"{};\n",
                comp.comp_id,
                blk.block_id,
                blk.col_start,
                blk.col_len,
                scale_to_str(blk.scale),
                blk.owner_node_id,
                fmt_segments(&blk.segments),
                fmt_f64_csv(&blk.fine_posteriors),
                fmt_f64_csv(&blk.bubble_posteriors),
                cod_csv,
            ));
        }

        for hb in &comp.horizon_bubbles {
            let cls_str = hb.dominant_biophys_class.as_deref().unwrap_or("-");
            let dna_extra = match (hb.delta_gc, hb.delta_purine) {
                (Some(dgc), Some(dpur)) => format!(" d_gc={} d_pur={}", dgc, dpur),
                (Some(dgc), None) => format!(" d_gc={}", dgc),
                (None, Some(dpur)) => format!(" d_pur={}", dpur),
                (None, None) => String::new(),
            };
            out.push_str(&format!(
                "    BUBBLE comp={} step={} split={} left_node={} right_node={} l_size={} r_size={} l_span={} r_span={} l_iv=\"{}\" r_iv=\"{}\" class=\"{}\" gain={} d_hydro={} d_chg={}{};\n",
                comp.comp_id,
                hb.tree_merge_step,
                hb.split_node_id,
                hb.left_node_id,
                hb.right_node_id,
                hb.left_clade_size,
                hb.right_clade_size,
                hb.left_col_span,
                hb.right_col_span,
                fmt_intervals(&hb.left_intervals),
                fmt_intervals(&hb.right_intervals),
                hnex_escape(cls_str),
                hb.macro_biophys_gain_nats,
                hb.delta_hydropathy,
                hb.delta_charge,
                dna_extra,
            ));
        }

        for fs_ev in &comp.frameshifts_repaired {
            let kind_extra = if !fs_ev.edit_kind.is_empty() {
                format!(" kind=\"{}\"", hnex_escape(&fs_ev.edit_kind))
            } else {
                String::new()
            };
            let bases_extra = if !fs_ev.orig_bases.is_empty() {
                format!(" orig_bases=\"{}\"", hnex_escape(&fs_ev.orig_bases))
            } else {
                String::new()
            };
            out.push_str(&format!(
                "    FS comp={} seq=\"{}\" codon_pos={} nt_pos={} shift={} gain={}{}{};\n",
                comp.comp_id,
                hnex_escape(&fs_ev.seq_id),
                fs_ev.approx_codon_pos,
                fs_ev.nt_pos,
                fs_ev.phase_shift,
                fs_ev.mdl_gain_nats,
                kind_extra,
                bases_extra,
            ));
        }
    }

    out.push_str("END;\n");
    out
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_hnex_file(path: &Path, arch: &HierarchicalArchive) -> Result<(), String> {
    let text = write_hnex_str(arch);
    fs::write(path, text).map_err(|e| format!("Failed to write .hnex '{}': {e}", path.display()))
}

fn parse_kv_tokens(line: &str) -> Result<(&str, HashMap<String, String>), String> {
    let trimmed = line.trim().trim_end_matches(';').trim();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let tag = &trimmed[..i];
    let mut map = HashMap::new();

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(format!("Expected '=' in HOMOLOGY record: {line}"));
        }
        let key = trimmed[k_start..i].to_string();
        i += 1; // skip '='
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            if i >= bytes.len() {
                return Err(format!("Unterminated quote in HOMOLOGY record: {line}"));
            }
            let val = hnex_unescape(&trimmed[v_start..i]);
            map.insert(key, val);
            i += 1;
        } else {
            let v_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            map.insert(key, trimmed[v_start..i].to_string());
        }
    }
    Ok((tag, map))
}

fn req_str<'a>(m: &'a HashMap<String, String>, k: &str) -> Result<&'a str, String> {
    m.get(k)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Missing key '{k}' in HOMOLOGY record"))
}

fn req_parse<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str) -> Result<T, String>
where
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    let s = req_str(m, k)?;
    s.parse::<T>()
        .map_err(|e| format!("Failed parsing '{k}'='{s}': {e}"))
}

fn req_opt_usize(m: &HashMap<String, String>, k: &str) -> Result<Option<usize>, String> {
    let s = req_str(m, k)?;
    if s == "-" {
        Ok(None)
    } else {
        s.parse::<usize>()
            .map(Some)
            .map_err(|e| format!("Failed parsing '{k}'='{s}': {e}"))
    }
}

pub fn read_hnex_str(text: &str) -> Result<HierarchicalArchive, String> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut in_homology = false;
    let mut saw_meta = false;
    let mut format_version = 1u32;
    let mut mode = SeqMode::Protein;
    let mut mito_tga_trp = false;
    let mut genetic_code_id: Option<u8> = None;
    let mut raw_null_cohort_nats = 0.0;
    let mut provenance_cohort_nats = 0.0;
    let mut net_cohort_gain_nats = 0.0;

    let mut seqs: Vec<ArchSeq> = Vec::new();
    let mut comps: BTreeMap<usize, ArchComponent> = BTreeMap::new();
    let mut comp_block_cols: HashMap<usize, usize> = HashMap::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let upper = line.to_ascii_uppercase();
        if !in_homology {
            if upper.starts_with("BEGIN HOMOLOGY") {
                in_homology = true;
            }
            continue;
        }
        if upper == "END;" || upper == "END" {
            break;
        }

        let (tag, kv) = parse_kv_tokens(line)?;
        match tag {
            "META" => {
                saw_meta = true;
                format_version = req_parse(&kv, "version")?;
                mode = str_to_mode(req_str(&kv, "mode")?)?;
                mito_tga_trp = req_parse(&kv, "mito_tga_trp")?;
                genetic_code_id = kv
                    .get("gcode")
                    .map(|s| s.parse::<u8>().map_err(|e| format!("Invalid gcode '{s}': {e}")))
                    .transpose()?;
                raw_null_cohort_nats = req_parse(&kv, "raw_null_nats")?;
                provenance_cohort_nats = req_parse(&kv, "prov_nats")?;
                net_cohort_gain_nats = req_parse(&kv, "net_gain_nats")?;
            }
            "SEQ" => {
                seqs.push(ArchSeq {
                    seq_id: req_parse(&kv, "id")?,
                    name: req_str(&kv, "name")?.to_string(),
                    comp_id: req_parse(&kv, "comp")?,
                    local_seq_idx: req_parse(&kv, "local")?,
                    orig_offset: req_parse(&kv, "orig_offset")?,
                    seq_len: req_parse(&kv, "len")?,
                    raw_seq: req_str(&kv, "raw")?.to_string(),
                    orig_input_seq: kv.get("orig_input").cloned(),
                });
            }
            "COMP" => {
                let comp_id: usize = req_parse(&kv, "id")?;
                let seq_ids_s = req_str(&kv, "seq_ids")?;
                let seq_ids: Vec<usize> = if seq_ids_s.is_empty() {
                    Vec::new()
                } else {
                    seq_ids_s
                        .split(',')
                        .map(|t| t.parse::<usize>().map_err(|e| format!("{e}")))
                        .collect::<Result<Vec<_>, _>>()?
                };
                if comps.contains_key(&comp_id) {
                    return Err(format!("Duplicate COMP id {} in .hnex archive", comp_id));
                }
                comps.insert(
                    comp_id,
                    ArchComponent {
                        comp_id,
                        root_node_id: req_parse(&kv, "root")?,
                        num_columns: req_parse(&kv, "n_cols")?,
                        num_global_fine_cols: req_parse(&kv, "n_global")?,
                        num_clade_local_cols: req_parse(&kv, "n_clade")?,
                        num_lineage_private_cols: req_parse(&kv, "n_priv")?,
                        mean_core_posterior: req_parse(&kv, "mean_p_core")?,
                        seq_ids,
                        newick_tree: req_str(&kv, "newick")?.to_string(),
                        tree_nodes: Vec::new(),
                        blocks: Vec::new(),
                        horizon_bubbles: Vec::new(),
                        frameshifts_repaired: Vec::new(),
                    },
                );
            }
            "NODE" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("NODE before COMP {comp_id}"))?;
                comp.tree_nodes.push(TreeNodeRecord {
                    node_id: req_parse(&kv, "id")?,
                    is_leaf: req_parse(&kv, "leaf")?,
                    label: req_str(&kv, "label")?.to_string(),
                    left_node_id: req_opt_usize(&kv, "left")?,
                    right_node_id: req_opt_usize(&kv, "right")?,
                    len_left: req_parse(&kv, "len_l")?,
                    len_right: req_parse(&kv, "len_r")?,
                    local_seq_idx: req_opt_usize(&kv, "seq")?,
                });
            }
            "BLOCK" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("BLOCK before COMP {comp_id}"))?;
                let col_len: usize = req_parse(&kv, "col_len")?;
                let segments = parse_segments(req_str(&kv, "segs")?)?;
                if col_len > 0 && segments.is_empty() {
                    return Err(format!(
                        "BLOCK in component {comp_id} has col_len={col_len} with zero segments"
                    ));
                }
                let running_cols = comp_block_cols.entry(comp_id).or_insert(0);
                let new_tot = running_cols
                    .checked_add(col_len)
                    .ok_or_else(|| "BLOCK total col_len overflow".to_string())?;
                if col_len > MAX_ARCHIVE_COLUMNS || new_tot > MAX_ARCHIVE_COLUMNS {
                    return Err(format!(
                        "BLOCK cumulative col_len {new_tot} exceeds safe limit {MAX_ARCHIVE_COLUMNS}"
                    ));
                }
                *running_cols = new_tot;
                let total_all_cols: usize = comp_block_cols.values().copied().fold(0usize, usize::saturating_add);
                if total_all_cols > MAX_ARCHIVE_COLUMNS {
                    return Err(format!(
                        "Archive cumulative BLOCK columns {total_all_cols} exceeds safe limit {MAX_ARCHIVE_COLUMNS}"
                    ));
                }
                let coding_posteriors = match kv.get("p_cod") {
                    Some(s) if !s.is_empty() => parse_f64_csv(s)?,
                    _ => Vec::new(),
                };
                comp.blocks.push(CollinearBlock {
                    block_id: req_parse(&kv, "id")?,
                    col_start: req_parse(&kv, "col_start")?,
                    col_len,
                    scale: str_to_scale(req_str(&kv, "scale")?)?,
                    owner_node_id: req_parse(&kv, "owner")?,
                    segments,
                    fine_posteriors: parse_f64_csv(req_str(&kv, "p_fine")?)?,
                    bubble_posteriors: parse_f64_csv(req_str(&kv, "p_bub")?)?,
                    coding_posteriors,
                });
            }
            "BUBBLE" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("BUBBLE before COMP {comp_id}"))?;
                let cls_raw = req_str(&kv, "class")?;
                let cls = if cls_raw == "-" {
                    None
                } else {
                    Some(cls_raw.to_string())
                };
                let delta_gc = kv
                    .get("d_gc")
                    .map(|s| s.parse::<f64>().map_err(|e| format!("Failed parsing d_gc: {e}")))
                    .transpose()?;
                let delta_purine = kv
                    .get("d_pur")
                    .map(|s| s.parse::<f64>().map_err(|e| format!("Failed parsing d_pur: {e}")))
                    .transpose()?;
                comp.horizon_bubbles.push(HorizonBubbleReport {
                    tree_merge_step: req_parse(&kv, "step")?,
                    split_node_id: req_parse(&kv, "split")?,
                    left_node_id: req_parse(&kv, "left_node")?,
                    right_node_id: req_parse(&kv, "right_node")?,
                    left_clade_size: req_parse(&kv, "l_size")?,
                    right_clade_size: req_parse(&kv, "r_size")?,
                    left_col_span: req_parse(&kv, "l_span")?,
                    right_col_span: req_parse(&kv, "r_span")?,
                    left_intervals: parse_intervals(req_str(&kv, "l_iv")?)?,
                    right_intervals: parse_intervals(req_str(&kv, "r_iv")?)?,
                    dominant_biophys_class: cls,
                    macro_biophys_gain_nats: req_parse(&kv, "gain")?,
                    delta_hydropathy: req_parse(&kv, "d_hydro")?,
                    delta_charge: req_parse(&kv, "d_chg")?,
                    delta_gc,
                    delta_purine,
                });
            }
            "FS" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("FS before COMP {comp_id}"))?;
                comp.frameshifts_repaired.push(FrameshiftEvent {
                    seq_id: req_str(&kv, "seq")?.to_string(),
                    approx_codon_pos: req_parse(&kv, "codon_pos")?,
                    nt_pos: req_parse(&kv, "nt_pos")?,
                    phase_shift: req_parse(&kv, "shift")?,
                    mdl_gain_nats: req_parse(&kv, "gain")?,
                    edit_kind: kv.get("kind").cloned().unwrap_or_default(),
                    orig_bases: kv.get("orig_bases").cloned().unwrap_or_default(),
                });
            }
            other => return Err(format!("Unknown HOMOLOGY statement '{other}'")),
        }
    }

    if !saw_meta {
        return Err("Missing BEGIN HOMOLOGY / META block in .hnex input".to_string());
    }

    seqs.sort_by_key(|s| s.seq_id);
    for comp in comps.values_mut() {
        comp.tree_nodes.sort_by_key(|n| n.node_id);
        comp.blocks.sort_by_key(|b| b.block_id);
    }

    let arch = HierarchicalArchive {
        format_version,
        mode,
        mito_tga_trp,
        genetic_code_id: genetic_code_id.unwrap_or(if mito_tga_trp { 4 } else { 1 }),
        raw_null_cohort_nats,
        provenance_cohort_nats,
        net_cohort_gain_nats,
        seqs,
        components: comps.into_values().collect(),
    };
    validate_archive(&arch)?;
    Ok(arch)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_hnex_file(path: &Path) -> Result<HierarchicalArchive, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read .hnex '{}': {e}", path.display()))?;
    read_hnex_str(&text)
}

// -----------------------------------------------------------------------------
// Tier 2: Native SQLite (.hdb)
// -----------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
const HDB_SCHEMA: &str = r#"
PRAGMA synchronous = NORMAL;
PRAGMA journal_mode = MEMORY;
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    val TEXT NOT NULL
);
CREATE TABLE sequences (
    seq_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    comp_id INTEGER NOT NULL,
    local_seq_idx INTEGER NOT NULL,
    orig_offset INTEGER NOT NULL,
    seq_len INTEGER NOT NULL,
    raw_seq TEXT NOT NULL,
    orig_input_seq TEXT
);
CREATE INDEX idx_sequences_name ON sequences(name);
CREATE TABLE components (
    comp_id INTEGER PRIMARY KEY,
    root_node_id INTEGER NOT NULL,
    num_columns INTEGER NOT NULL,
    num_global_fine_cols INTEGER NOT NULL,
    num_clade_local_cols INTEGER NOT NULL,
    num_lineage_private_cols INTEGER NOT NULL,
    mean_core_posterior REAL NOT NULL,
    seq_ids_csv TEXT NOT NULL,
    newick_tree TEXT NOT NULL
);
CREATE TABLE tree_nodes (
    comp_id INTEGER NOT NULL,
    node_id INTEGER NOT NULL,
    is_leaf INTEGER NOT NULL,
    label TEXT NOT NULL,
    left_node_id INTEGER,
    right_node_id INTEGER,
    len_left REAL NOT NULL,
    len_right REAL NOT NULL,
    local_seq_idx INTEGER,
    PRIMARY KEY (comp_id, node_id)
);
CREATE TABLE blocks (
    comp_id INTEGER NOT NULL,
    block_id INTEGER NOT NULL,
    col_start INTEGER NOT NULL,
    col_len INTEGER NOT NULL,
    scale TEXT NOT NULL,
    owner_node_id INTEGER NOT NULL,
    fine_posteriors_csv TEXT NOT NULL,
    bubble_posteriors_csv TEXT NOT NULL,
    coding_posteriors_csv TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (comp_id, block_id)
);
CREATE INDEX idx_blocks_cols ON blocks(comp_id, col_start);
CREATE TABLE block_segments (
    comp_id INTEGER NOT NULL,
    block_id INTEGER NOT NULL,
    local_seq_idx INTEGER NOT NULL,
    seq_id INTEGER NOT NULL,
    start_pos INTEGER NOT NULL,
    end_pos INTEGER NOT NULL,
    PRIMARY KEY (comp_id, block_id, local_seq_idx)
);
CREATE INDEX idx_segments_spatial ON block_segments(seq_id, start_pos, end_pos);
CREATE TABLE horizon_bubbles (
    comp_id INTEGER NOT NULL,
    bubble_idx INTEGER NOT NULL,
    tree_merge_step INTEGER NOT NULL,
    split_node_id INTEGER NOT NULL,
    left_node_id INTEGER NOT NULL,
    right_node_id INTEGER NOT NULL,
    left_clade_size INTEGER NOT NULL,
    right_clade_size INTEGER NOT NULL,
    left_col_span INTEGER NOT NULL,
    right_col_span INTEGER NOT NULL,
    left_intervals_str TEXT NOT NULL,
    right_intervals_str TEXT NOT NULL,
    dominant_biophys_class TEXT,
    macro_biophys_gain_nats REAL NOT NULL,
    delta_hydropathy REAL NOT NULL,
    delta_charge REAL NOT NULL,
    delta_gc REAL,
    delta_purine REAL,
    PRIMARY KEY (comp_id, bubble_idx)
);
CREATE TABLE frameshifts (
    comp_id INTEGER NOT NULL,
    fs_idx INTEGER NOT NULL,
    seq_id TEXT NOT NULL,
    approx_codon_pos INTEGER NOT NULL,
    nt_pos INTEGER NOT NULL,
    phase_shift INTEGER NOT NULL,
    mdl_gain_nats REAL NOT NULL,
    edit_kind TEXT NOT NULL DEFAULT '',
    orig_bases TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (comp_id, fs_idx)
);
"#;

#[cfg(not(target_arch = "wasm32"))]
fn write_hdb_to_path(path: &Path, arch: &HierarchicalArchive) -> Result<(), String> {
    let db = SqliteDb::open(path, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)?;
    db.exec(HDB_SCHEMA)?;
    db.exec("BEGIN TRANSACTION;")?;

    {
        let st_meta = db.prepare("INSERT INTO meta(key, val) VALUES(?1, ?2);")?;
        let metas = [
            ("format_version", arch.format_version.to_string()),
            ("mode", mode_to_str(arch.mode).to_string()),
            ("mito_tga_trp", arch.mito_tga_trp.to_string()),
            ("genetic_code_id", arch.genetic_code().table_id.to_string()),
            ("raw_null_cohort_nats", arch.raw_null_cohort_nats.to_string()),
            ("provenance_cohort_nats", arch.provenance_cohort_nats.to_string()),
            ("net_cohort_gain_nats", arch.net_cohort_gain_nats.to_string()),
        ];
        for (k, v) in &metas {
            st_meta.reset()?;
            st_meta.bind_text(1, k)?;
            st_meta.bind_text(2, v)?;
            st_meta.step_done()?;
        }

        let st_seq = db.prepare(
            "INSERT INTO sequences(seq_id, name, comp_id, local_seq_idx, orig_offset, seq_len, raw_seq, orig_input_seq) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8);",
        )?;
        for s in &arch.seqs {
            st_seq.reset()?;
            st_seq.bind_i64(1, s.seq_id as i64)?;
            st_seq.bind_text(2, &s.name)?;
            st_seq.bind_i64(3, s.comp_id as i64)?;
            st_seq.bind_i64(4, s.local_seq_idx as i64)?;
            st_seq.bind_i64(5, s.orig_offset as i64)?;
            st_seq.bind_i64(6, s.seq_len as i64)?;
            st_seq.bind_text(7, &s.raw_seq)?;
            st_seq.bind_opt_text(8, s.orig_input_seq.as_deref())?;
            st_seq.step_done()?;
        }

        let st_comp = db.prepare(
            "INSERT INTO components(comp_id, root_node_id, num_columns, num_global_fine_cols, num_clade_local_cols, num_lineage_private_cols, mean_core_posterior, seq_ids_csv, newick_tree) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
        )?;
        let st_node = db.prepare(
            "INSERT INTO tree_nodes(comp_id, node_id, is_leaf, label, left_node_id, right_node_id, len_left, len_right, local_seq_idx) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
        )?;
        let st_blk = db.prepare(
            "INSERT INTO blocks(comp_id, block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv, coding_posteriors_csv) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
        )?;
        let st_seg = db.prepare(
            "INSERT INTO block_segments(comp_id, block_id, local_seq_idx, seq_id, start_pos, end_pos) VALUES(?1, ?2, ?3, ?4, ?5, ?6);",
        )?;
        let st_hb = db.prepare(
            "INSERT INTO horizon_bubbles(comp_id, bubble_idx, tree_merge_step, split_node_id, left_node_id, right_node_id, left_clade_size, right_clade_size, left_col_span, right_col_span, left_intervals_str, right_intervals_str, dominant_biophys_class, macro_biophys_gain_nats, delta_hydropathy, delta_charge, delta_gc, delta_purine) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18);",
        )?;
        let st_fs = db.prepare(
            "INSERT INTO frameshifts(comp_id, fs_idx, seq_id, approx_codon_pos, nt_pos, phase_shift, mdl_gain_nats, edit_kind, orig_bases) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
        )?;

        for comp in &arch.components {
            st_comp.reset()?;
            st_comp.bind_i64(1, comp.comp_id as i64)?;
            st_comp.bind_i64(2, comp.root_node_id as i64)?;
            st_comp.bind_i64(3, comp.num_columns as i64)?;
            st_comp.bind_i64(4, comp.num_global_fine_cols as i64)?;
            st_comp.bind_i64(5, comp.num_clade_local_cols as i64)?;
            st_comp.bind_i64(6, comp.num_lineage_private_cols as i64)?;
            st_comp.bind_f64(7, comp.mean_core_posterior)?;
            let sids_csv: String = comp
                .seq_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",");
            st_comp.bind_text(8, &sids_csv)?;
            st_comp.bind_text(9, &comp.newick_tree)?;
            st_comp.step_done()?;

            for node in &comp.tree_nodes {
                st_node.reset()?;
                st_node.bind_i64(1, comp.comp_id as i64)?;
                st_node.bind_i64(2, node.node_id as i64)?;
                st_node.bind_i64(3, if node.is_leaf { 1 } else { 0 })?;
                st_node.bind_text(4, &node.label)?;
                st_node.bind_opt_i64(5, node.left_node_id)?;
                st_node.bind_opt_i64(6, node.right_node_id)?;
                st_node.bind_f64(7, node.len_left)?;
                st_node.bind_f64(8, node.len_right)?;
                st_node.bind_opt_i64(9, node.local_seq_idx)?;
                st_node.step_done()?;
            }

            for blk in &comp.blocks {
                st_blk.reset()?;
                st_blk.bind_i64(1, comp.comp_id as i64)?;
                st_blk.bind_i64(2, blk.block_id as i64)?;
                st_blk.bind_i64(3, blk.col_start as i64)?;
                st_blk.bind_i64(4, blk.col_len as i64)?;
                st_blk.bind_text(5, scale_to_str(blk.scale))?;
                st_blk.bind_i64(6, blk.owner_node_id as i64)?;
                st_blk.bind_text(7, &fmt_f64_csv(&blk.fine_posteriors))?;
                st_blk.bind_text(8, &fmt_f64_csv(&blk.bubble_posteriors))?;
                let cod_csv = if blk.coding_posteriors.iter().any(|&v| v > 0.0) {
                    fmt_f64_csv(&blk.coding_posteriors)
                } else {
                    String::new()
                };
                st_blk.bind_text(9, &cod_csv)?;
                st_blk.step_done()?;

                for seg in &blk.segments {
                    st_seg.reset()?;
                    st_seg.bind_i64(1, comp.comp_id as i64)?;
                    st_seg.bind_i64(2, blk.block_id as i64)?;
                    st_seg.bind_i64(3, seg.local_seq_idx as i64)?;
                    st_seg.bind_i64(4, seg.seq_id as i64)?;
                    st_seg.bind_i64(5, seg.start_pos as i64)?;
                    st_seg.bind_i64(6, seg.end_pos as i64)?;
                    st_seg.step_done()?;
                }
            }

            for (b_idx, hb) in comp.horizon_bubbles.iter().enumerate() {
                st_hb.reset()?;
                st_hb.bind_i64(1, comp.comp_id as i64)?;
                st_hb.bind_i64(2, b_idx as i64)?;
                st_hb.bind_i64(3, hb.tree_merge_step as i64)?;
                st_hb.bind_i64(4, hb.split_node_id as i64)?;
                st_hb.bind_i64(5, hb.left_node_id as i64)?;
                st_hb.bind_i64(6, hb.right_node_id as i64)?;
                st_hb.bind_i64(7, hb.left_clade_size as i64)?;
                st_hb.bind_i64(8, hb.right_clade_size as i64)?;
                st_hb.bind_i64(9, hb.left_col_span as i64)?;
                st_hb.bind_i64(10, hb.right_col_span as i64)?;
                st_hb.bind_text(11, &fmt_intervals(&hb.left_intervals))?;
                st_hb.bind_text(12, &fmt_intervals(&hb.right_intervals))?;
                st_hb.bind_opt_text(13, hb.dominant_biophys_class.as_deref())?;
                st_hb.bind_f64(14, hb.macro_biophys_gain_nats)?;
                st_hb.bind_f64(15, hb.delta_hydropathy)?;
                st_hb.bind_f64(16, hb.delta_charge)?;
                st_hb.bind_opt_f64(17, hb.delta_gc)?;
                st_hb.bind_opt_f64(18, hb.delta_purine)?;
                st_hb.step_done()?;
            }

            for (f_idx, fs_ev) in comp.frameshifts_repaired.iter().enumerate() {
                st_fs.reset()?;
                st_fs.bind_i64(1, comp.comp_id as i64)?;
                st_fs.bind_i64(2, f_idx as i64)?;
                st_fs.bind_text(3, &fs_ev.seq_id)?;
                st_fs.bind_i64(4, fs_ev.approx_codon_pos as i64)?;
                st_fs.bind_i64(5, fs_ev.nt_pos as i64)?;
                st_fs.bind_i64(6, fs_ev.phase_shift as i64)?;
                st_fs.bind_f64(7, fs_ev.mdl_gain_nats)?;
                st_fs.bind_text(8, &fs_ev.edit_kind)?;
                st_fs.bind_text(9, &fs_ev.orig_bases)?;
                st_fs.step_done()?;
            }
        }
    }

    db.exec("COMMIT;")?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn write_hdb_file(path: &Path, arch: &HierarchicalArchive) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("archive.hdb");
    let tmp_path = path.with_file_name(format!(".{file_name}.squint_tmp.{pid}.{seq}"));
    if tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
    }
    if let Err(e) = write_hdb_to_path(&tmp_path, arch) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Failed atomically replacing .hdb '{}': {e}",
            path.display()
        )
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn hdb_table_has_column(db: &SqliteDb, table: &str, col_name: &str) -> bool {
    let sql = format!("PRAGMA table_info({table});");
    let Ok(st) = db.prepare(&sql) else {
        return false;
    };
    while let Ok(true) = st.step_row() {
        if st.col_text(1) == col_name {
            return true;
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn read_hdb_meta(db: &SqliteDb) -> Result<HashMap<String, String>, String> {
    let st = db.prepare("SELECT key, val FROM meta;")?;
    let mut map = HashMap::new();
    while st.step_row()? {
        map.insert(st.col_text(0), st.col_text(1));
    }
    Ok(map)
}

#[cfg(not(target_arch = "wasm32"))]
fn load_hdb_component(
    db: &SqliteDb,
    comp_id: usize,
    col_window: Option<(usize, usize)>,
) -> Result<ArchComponent, String> {
    let st_c = db.prepare(
        "SELECT root_node_id, num_columns, num_global_fine_cols, num_clade_local_cols, num_lineage_private_cols, mean_core_posterior, seq_ids_csv, newick_tree FROM components WHERE comp_id = ?1;",
    )?;
    st_c.bind_i64(1, comp_id as i64)?;
    if !st_c.step_row()? {
        return Err(format!("Component {comp_id} not found in .hdb"));
    }
    let root_node_id = st_c.col_usize(0);
    let num_columns = st_c.col_usize(1);
    let num_global_fine_cols = st_c.col_usize(2);
    let num_clade_local_cols = st_c.col_usize(3);
    let num_lineage_private_cols = st_c.col_usize(4);
    let mean_core_posterior = st_c.col_f64(5);
    let seq_ids_csv = st_c.col_text(6);
    let newick_tree = st_c.col_text(7);
    let seq_ids: Vec<usize> = if seq_ids_csv.is_empty() {
        Vec::new()
    } else {
        seq_ids_csv
            .split(',')
            .map(|t| t.parse::<usize>().map_err(|e| format!("{e}")))
            .collect::<Result<Vec<_>, _>>()?
    };

    let mut tree_nodes = Vec::new();
    let st_n = db.prepare(
        "SELECT node_id, is_leaf, label, left_node_id, right_node_id, len_left, len_right, local_seq_idx FROM tree_nodes WHERE comp_id = ?1 ORDER BY node_id;",
    )?;
    st_n.bind_i64(1, comp_id as i64)?;
    while st_n.step_row()? {
        tree_nodes.push(TreeNodeRecord {
            node_id: st_n.col_usize(0),
            is_leaf: st_n.col_i64(1) != 0,
            label: st_n.col_text(2),
            left_node_id: st_n.col_opt_usize(3),
            right_node_id: st_n.col_opt_usize(4),
            len_left: st_n.col_f64(5),
            len_right: st_n.col_f64(6),
            local_seq_idx: st_n.col_opt_usize(7),
        });
    }

    let has_cod_col = hdb_table_has_column(db, "blocks", "coding_posteriors_csv");
    let has_dna_hb_cols = hdb_table_has_column(db, "horizon_bubbles", "delta_gc");
    let mut blocks = Vec::new();
    let mut blk_idx_by_id: HashMap<usize, usize> = HashMap::new();
    if let Some((w_lo, w_hi)) = col_window {
        let blk_sql = if has_cod_col {
            "SELECT block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv, coding_posteriors_csv FROM blocks WHERE comp_id = ?1 AND (col_start + col_len) > ?2 AND col_start < ?3 ORDER BY col_start;"
        } else {
            "SELECT block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv FROM blocks WHERE comp_id = ?1 AND (col_start + col_len) > ?2 AND col_start < ?3 ORDER BY col_start;"
        };
        let st_b = db.prepare(blk_sql)?;
        st_b.bind_i64(1, comp_id as i64)?;
        st_b.bind_i64(2, w_lo as i64)?;
        st_b.bind_i64(3, w_hi as i64)?;
        let mut running_cols = 0usize;
        while st_b.step_row()? {
            let bid = st_b.col_usize(0);
            let col_len = st_b.col_usize(2);
            running_cols = running_cols
                .checked_add(col_len)
                .ok_or_else(|| "Archive .hdb block col_len overflow".to_string())?;
            if col_len > MAX_ARCHIVE_COLUMNS || running_cols > MAX_ARCHIVE_COLUMNS {
                return Err(format!(
                    "Component {} block {} col_len {} (total {}) exceeds safe limit {}",
                    comp_id, bid, col_len, running_cols, MAX_ARCHIVE_COLUMNS
                ));
            }
            let cod_csv = if has_cod_col { st_b.col_text(7) } else { String::new() };
            let coding_posteriors = if cod_csv.is_empty() {
                Vec::new()
            } else {
                parse_f64_csv(&cod_csv)?
            };
            blk_idx_by_id.insert(bid, blocks.len());
            blocks.push(CollinearBlock {
                block_id: bid,
                col_start: st_b.col_usize(1),
                col_len,
                scale: str_to_scale(&st_b.col_text(3))?,
                owner_node_id: st_b.col_usize(4),
                segments: Vec::new(),
                fine_posteriors: parse_f64_csv(&st_b.col_text(5))?,
                bubble_posteriors: parse_f64_csv(&st_b.col_text(6))?,
                coding_posteriors,
            });
        }
        let st_s = db.prepare(
            "SELECT s.block_id, s.local_seq_idx, s.seq_id, s.start_pos, s.end_pos FROM block_segments s JOIN blocks b ON b.comp_id = s.comp_id AND b.block_id = s.block_id WHERE b.comp_id = ?1 AND (b.col_start + b.col_len) > ?2 AND b.col_start < ?3 ORDER BY s.block_id, s.local_seq_idx;",
        )?;
        st_s.bind_i64(1, comp_id as i64)?;
        st_s.bind_i64(2, w_lo as i64)?;
        st_s.bind_i64(3, w_hi as i64)?;
        while st_s.step_row()? {
            let bid = st_s.col_usize(0);
            if let Some(&idx) = blk_idx_by_id.get(&bid) {
                blocks[idx].segments.push(BlockSegment {
                    local_seq_idx: st_s.col_usize(1),
                    seq_id: st_s.col_usize(2),
                    start_pos: st_s.col_usize(3),
                    end_pos: st_s.col_usize(4),
                });
            }
        }
    } else {
        let blk_sql = if has_cod_col {
            "SELECT block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv, coding_posteriors_csv FROM blocks WHERE comp_id = ?1 ORDER BY block_id;"
        } else {
            "SELECT block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv FROM blocks WHERE comp_id = ?1 ORDER BY block_id;"
        };
        let st_b = db.prepare(blk_sql)?;
        st_b.bind_i64(1, comp_id as i64)?;
        let mut running_cols = 0usize;
        while st_b.step_row()? {
            let bid = st_b.col_usize(0);
            let col_len = st_b.col_usize(2);
            running_cols = running_cols
                .checked_add(col_len)
                .ok_or_else(|| "Archive .hdb block col_len overflow".to_string())?;
            if col_len > MAX_ARCHIVE_COLUMNS || running_cols > MAX_ARCHIVE_COLUMNS {
                return Err(format!(
                    "Component {} block {} col_len {} (total {}) exceeds safe limit {}",
                    comp_id, bid, col_len, running_cols, MAX_ARCHIVE_COLUMNS
                ));
            }
            let cod_csv = if has_cod_col { st_b.col_text(7) } else { String::new() };
            let coding_posteriors = if cod_csv.is_empty() {
                Vec::new()
            } else {
                parse_f64_csv(&cod_csv)?
            };
            blk_idx_by_id.insert(bid, blocks.len());
            blocks.push(CollinearBlock {
                block_id: bid,
                col_start: st_b.col_usize(1),
                col_len,
                scale: str_to_scale(&st_b.col_text(3))?,
                owner_node_id: st_b.col_usize(4),
                segments: Vec::new(),
                fine_posteriors: parse_f64_csv(&st_b.col_text(5))?,
                bubble_posteriors: parse_f64_csv(&st_b.col_text(6))?,
                coding_posteriors,
            });
        }
        let st_s = db.prepare(
            "SELECT block_id, local_seq_idx, seq_id, start_pos, end_pos FROM block_segments WHERE comp_id = ?1 ORDER BY block_id, local_seq_idx;",
        )?;
        st_s.bind_i64(1, comp_id as i64)?;
        while st_s.step_row()? {
            let bid = st_s.col_usize(0);
            if let Some(&idx) = blk_idx_by_id.get(&bid) {
                blocks[idx].segments.push(BlockSegment {
                    local_seq_idx: st_s.col_usize(1),
                    seq_id: st_s.col_usize(2),
                    start_pos: st_s.col_usize(3),
                    end_pos: st_s.col_usize(4),
                });
            }
        }
    }

    let mut horizon_bubbles = Vec::new();
    let hb_sql = if has_dna_hb_cols {
        "SELECT tree_merge_step, split_node_id, left_node_id, right_node_id, left_clade_size, right_clade_size, left_col_span, right_col_span, left_intervals_str, right_intervals_str, dominant_biophys_class, macro_biophys_gain_nats, delta_hydropathy, delta_charge, delta_gc, delta_purine FROM horizon_bubbles WHERE comp_id = ?1 ORDER BY bubble_idx;"
    } else {
        "SELECT tree_merge_step, split_node_id, left_node_id, right_node_id, left_clade_size, right_clade_size, left_col_span, right_col_span, left_intervals_str, right_intervals_str, dominant_biophys_class, macro_biophys_gain_nats, delta_hydropathy, delta_charge FROM horizon_bubbles WHERE comp_id = ?1 ORDER BY bubble_idx;"
    };
    let st_hb = db.prepare(hb_sql)?;
    st_hb.bind_i64(1, comp_id as i64)?;
    while st_hb.step_row()? {
        horizon_bubbles.push(HorizonBubbleReport {
            tree_merge_step: st_hb.col_usize(0),
            split_node_id: st_hb.col_usize(1),
            left_node_id: st_hb.col_usize(2),
            right_node_id: st_hb.col_usize(3),
            left_clade_size: st_hb.col_usize(4),
            right_clade_size: st_hb.col_usize(5),
            left_col_span: st_hb.col_usize(6),
            right_col_span: st_hb.col_usize(7),
            left_intervals: parse_intervals(&st_hb.col_text(8))?,
            right_intervals: parse_intervals(&st_hb.col_text(9))?,
            dominant_biophys_class: st_hb.col_opt_text(10),
            macro_biophys_gain_nats: st_hb.col_f64(11),
            delta_hydropathy: st_hb.col_f64(12),
            delta_charge: st_hb.col_f64(13),
            delta_gc: if has_dna_hb_cols { st_hb.col_opt_f64(14) } else { None },
            delta_purine: if has_dna_hb_cols { st_hb.col_opt_f64(15) } else { None },
        });
    }

    let has_fs_meta_cols = hdb_table_has_column(db, "frameshifts", "edit_kind");
    let mut frameshifts_repaired = Vec::new();
    let fs_sql = if has_fs_meta_cols {
        "SELECT seq_id, approx_codon_pos, nt_pos, phase_shift, mdl_gain_nats, edit_kind, orig_bases FROM frameshifts WHERE comp_id = ?1 ORDER BY fs_idx;"
    } else {
        "SELECT seq_id, approx_codon_pos, nt_pos, phase_shift, mdl_gain_nats FROM frameshifts WHERE comp_id = ?1 ORDER BY fs_idx;"
    };
    let st_fs = db.prepare(fs_sql)?;
    st_fs.bind_i64(1, comp_id as i64)?;
    while st_fs.step_row()? {
        frameshifts_repaired.push(FrameshiftEvent {
            seq_id: st_fs.col_text(0),
            approx_codon_pos: st_fs.col_usize(1),
            nt_pos: st_fs.col_usize(2),
            phase_shift: st_fs.col_usize(3) as u8,
            mdl_gain_nats: st_fs.col_f64(4),
            edit_kind: if has_fs_meta_cols { st_fs.col_text(5) } else { String::new() },
            orig_bases: if has_fs_meta_cols { st_fs.col_text(6) } else { String::new() },
        });
    }

    Ok(ArchComponent {
        comp_id,
        root_node_id,
        num_columns,
        num_global_fine_cols,
        num_clade_local_cols,
        num_lineage_private_cols,
        mean_core_posterior,
        seq_ids,
        newick_tree,
        tree_nodes,
        blocks,
        horizon_bubbles,
        frameshifts_repaired,
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_hdb_file(path: &Path) -> Result<HierarchicalArchive, String> {
    let db = SqliteDb::open(path, SQLITE_OPEN_READONLY)?;
    let meta = read_hdb_meta(&db)?;

    let format_version: u32 = meta
        .get("format_version")
        .ok_or_else(|| "Missing format_version in .hdb meta".to_string())?
        .parse()
        .map_err(|e| format!("{e}"))?;
    let mode = str_to_mode(
        meta.get("mode")
            .ok_or_else(|| "Missing mode in .hdb meta".to_string())?,
    )?;
    let mito_tga_trp: bool = meta
        .get("mito_tga_trp")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(false);
    let genetic_code_id: u8 = meta
        .get("genetic_code_id")
        .map(|s| s.parse::<u8>())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(if mito_tga_trp { 4 } else { 1 });
    let raw_null_cohort_nats: f64 = meta
        .get("raw_null_cohort_nats")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(0.0);
    let provenance_cohort_nats: f64 = meta
        .get("provenance_cohort_nats")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(0.0);
    let net_cohort_gain_nats: f64 = meta
        .get("net_cohort_gain_nats")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(0.0);

    let has_orig_seq_col = hdb_table_has_column(&db, "sequences", "orig_input_seq");
    let mut seqs = Vec::new();
    let seq_sql = if has_orig_seq_col {
        "SELECT seq_id, name, comp_id, local_seq_idx, orig_offset, seq_len, raw_seq, orig_input_seq FROM sequences ORDER BY seq_id;"
    } else {
        "SELECT seq_id, name, comp_id, local_seq_idx, orig_offset, seq_len, raw_seq FROM sequences ORDER BY seq_id;"
    };
    let st_s = db.prepare(seq_sql)?;
    while st_s.step_row()? {
        seqs.push(ArchSeq {
            seq_id: st_s.col_usize(0),
            name: st_s.col_text(1),
            comp_id: st_s.col_usize(2),
            local_seq_idx: st_s.col_usize(3),
            orig_offset: st_s.col_usize(4),
            seq_len: st_s.col_usize(5),
            raw_seq: st_s.col_text(6),
            orig_input_seq: if has_orig_seq_col { st_s.col_opt_text(7) } else { None },
        });
    }

    let mut comp_ids = Vec::new();
    let st_cid = db.prepare("SELECT comp_id FROM components ORDER BY comp_id;")?;
    while st_cid.step_row()? {
        comp_ids.push(st_cid.col_usize(0));
    }
    let mut components = Vec::with_capacity(comp_ids.len());
    for cid in comp_ids {
        components.push(load_hdb_component(&db, cid, None)?);
    }

    let arch = HierarchicalArchive {
        format_version,
        mode,
        mito_tga_trp,
        genetic_code_id,
        raw_null_cohort_nats,
        provenance_cohort_nats,
        net_cohort_gain_nats,
        seqs,
        components,
    };
    validate_archive(&arch)?;
    Ok(arch)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn is_hdb_file(path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()).map_or(false, |e| {
        e.eq_ignore_ascii_case("hdb")
            || e.eq_ignore_ascii_case("sdb")
            || e.eq_ignore_ascii_case("sqlite")
            || e.eq_ignore_ascii_case("db")
    }) {
        return true;
    }
    if let Ok(mut f) = fs::File::open(path) {
        let mut hdr = [0u8; 16];
        if f.read_exact(&mut hdr).is_ok() {
            return &hdr == b"SQLite format 3\0";
        }
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_archive_auto(path: &Path) -> Result<HierarchicalArchive, String> {
    if is_hdb_file(path) {
        read_hdb_file(path)
    } else {
        read_hnex_file(path)
    }
}

// -----------------------------------------------------------------------------
// Hierarchical Subsetting (2 -> 1 / Component / Clade / Taxa / Spatial Region)
// -----------------------------------------------------------------------------

/// Prune `tree_nodes` down to leaves where `keep_leaf[old_local_idx]` is true,
/// contracting degree-2 internal nodes while adding branch lengths (preserving patristic distances).
/// Also returns `old_to_new: Vec<Option<usize>>` mapping every old `node_id` to its surviving
/// descendant representative in the pruned tree.
fn prune_and_contract_tree(
    root_node_id: usize,
    tree_nodes: &[TreeNodeRecord],
    keep_leaf: &[bool],
    old_to_new_leaf: &[Option<usize>],
) -> Result<(Vec<TreeNodeRecord>, usize, String, Vec<Option<usize>>), String> {
    let mut node_by_id: HashMap<usize, usize> = HashMap::with_capacity(tree_nodes.len());
    let mut max_old_id = 0usize;
    for (i, rec) in tree_nodes.iter().enumerate() {
        node_by_id.insert(rec.node_id, i);
        max_old_id = max_old_id.max(rec.node_id);
    }

    let new_m = keep_leaf.iter().filter(|&&b| b).count();
    let mut records: Vec<Option<TreeNodeRecord>> = vec![None; 2 * new_m - 1];
    let mut next_internal = new_m;
    let mut old_to_new = vec![None; max_old_id + 1];

    // Iterative post-order traversal (stack-safe on arbitrarily deep caterpillar trees).
    let mut results: Vec<Option<(usize, f64, String)>> = vec![None; max_old_id + 1];
    let mut stack: Vec<(usize, bool)> = vec![(root_node_id, false)];
    let mut visited = vec![false; max_old_id + 1];
    while let Some((old_id, exiting)) = stack.pop() {
        let Some(&rec_idx) = node_by_id.get(&old_id) else {
            continue;
        };
        let rec = &tree_nodes[rec_idx];
        if !exiting {
            if visited[old_id] {
                continue;
            }
            visited[old_id] = true;
            stack.push((old_id, true));
            if !rec.is_leaf {
                if let Some(rid) = rec.right_node_id {
                    if rid <= max_old_id && !visited[rid] {
                        stack.push((rid, false));
                    }
                }
                if let Some(lid) = rec.left_node_id {
                    if lid <= max_old_id && !visited[lid] {
                        stack.push((lid, false));
                    }
                }
            }
            continue;
        }
        if rec.is_leaf {
            if let Some(loc) = rec.local_seq_idx {
                if loc < keep_leaf.len() && keep_leaf[loc] {
                    if let Some(new_loc) = old_to_new_leaf[loc] {
                        records[new_loc] = Some(TreeNodeRecord {
                            node_id: new_loc,
                            is_leaf: true,
                            label: rec.label.clone(),
                            left_node_id: None,
                            right_node_id: None,
                            len_left: 0.0,
                            len_right: 0.0,
                            local_seq_idx: Some(new_loc),
                        });
                        old_to_new[old_id] = Some(new_loc);
                        results[old_id] = Some((new_loc, 0.0, rec.label.clone()));
                    }
                }
            }
            continue;
        }
        let res_l = rec
            .left_node_id
            .and_then(|lid| results.get_mut(lid).and_then(Option::take))
            .map(|(nid, d, s)| (nid, d + rec.len_left, s));
        let res_r = rec
            .right_node_id
            .and_then(|rid| results.get_mut(rid).and_then(Option::take))
            .map(|(nid, d, s)| (nid, d + rec.len_right, s));
        results[old_id] = match (res_l, res_r) {
            (None, None) => None,
            (Some((nl, dl, sl)), None) => {
                old_to_new[old_id] = Some(nl);
                Some((nl, dl, sl))
            }
            (None, Some((nr, dr, sr))) => {
                old_to_new[old_id] = Some(nr);
                Some((nr, dr, sr))
            }
            (Some((nl, dl, sl)), Some((nr, dr, sr))) => {
                let id = next_internal;
                next_internal += 1;
                let dl = dl.max(0.0);
                let dr = dr.max(0.0);
                records[id] = Some(TreeNodeRecord {
                    node_id: id,
                    is_leaf: false,
                    label: rec.label.clone(),
                    left_node_id: Some(nl),
                    right_node_id: Some(nr),
                    len_left: dl,
                    len_right: dr,
                    local_seq_idx: None,
                });
                old_to_new[old_id] = Some(id);
                let newick_sub = format!("({}:{:.5},{}:{:.5}){}", sl, dl, sr, dr, rec.label);
                Some((id, 0.0, newick_sub))
            }
        };
    }

    let (new_root, _, newick_body) = results
        .get_mut(root_node_id)
        .and_then(Option::take)
        .ok_or_else(|| "No surviving taxa remain in tree after subsetting".to_string())?;

    let out_nodes: Vec<TreeNodeRecord> = records
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "Malformed or non-binary tree: unpopulated pruned tree node".to_string())?;
    Ok((out_nodes, new_root, format!("{};", newick_body), old_to_new))
}

fn find_clade_node_id(comp: &ArchComponent, clade_str: &str) -> Option<usize> {
    // Prefer internal clade labels so a leaf named e.g. `N3` never shadows internal node `N3`.
    if let Some(rec) = comp
        .tree_nodes
        .iter()
        .find(|n| !n.is_leaf && n.label == clade_str)
    {
        return Some(rec.node_id);
    }
    if let Some(rec) = comp.tree_nodes.iter().find(|n| n.label == clade_str) {
        return Some(rec.node_id);
    }
    if let Ok(nid) = clade_str.parse::<usize>() {
        if comp.tree_nodes.iter().any(|n| n.node_id == nid) {
            return Some(nid);
        }
    }
    None
}

fn pack_subset_component(
    comp: &ArchComponent,
    seqs_by_id: &HashMap<usize, &ArchSeq>,
    mode: SeqMode,
    gc_recomp: &GeneticCode,
    spec: &SubsetSpec,
    col_window: Option<(usize, usize)>,
    new_comp_id: usize,
    next_seq_id: &mut usize,
) -> Result<Option<(ArchComponent, Vec<ArchSeq>)>, String> {
    let old_m = comp.seq_ids.len();
    if old_m == 0 {
        return Ok(None);
    }

    // 1. Resolve initial surviving leaf mask from --clade and --taxa
    let mut keep_leaf = vec![true; old_m];
    if let Some(ref clade_lbl) = spec.clade {
        let Some(clade_id) = find_clade_node_id(comp, clade_lbl) else {
            return Ok(None);
        };
        let euler = TreeEulerIndex::build(&comp.tree_nodes, comp.root_node_id, old_m);
        for t in 0..old_m {
            if !euler.is_descendant(clade_id, t) {
                keep_leaf[t] = false;
            }
        }
    }
    if let Some(ref taxa_names) = spec.taxa {
        let allowed: HashSet<&str> = taxa_names.iter().map(|s| s.as_str()).collect();
        for t in 0..old_m {
            let sid = comp.seq_ids[t];
            if !allowed.contains(seqs_by_id[&sid].name.as_str()) {
                keep_leaf[t] = false;
            }
        }
    }
    if !keep_leaf.iter().any(|&b| b) {
        return Ok(None);
    }

    // 2. If a column window is active, find token span [p_lo, p_hi) per surviving taxon within [w_lo, w_hi)
    // and ensure only taxa with residues in the sliced window (if region is set) stay active.
    let (w_lo, w_hi) = col_window.unwrap_or((0, comp.num_columns));
    let has_region = spec.region.is_some();
    let mut tok_bounds: Vec<Option<(usize, usize)>> = vec![None; old_m];

    // Check Identity fast path when no filters shrink anything
    if spec.clade.is_none()
        && spec.taxa.is_none()
        && col_window.is_none()
        && !spec.global_core_only
    {
        let mut out_seqs = Vec::with_capacity(old_m);
        let mut new_seq_ids = Vec::with_capacity(old_m);
        let mut seg_map_seq: HashMap<usize, usize> = HashMap::with_capacity(old_m);
        for (t, &old_sid) in comp.seq_ids.iter().enumerate() {
            let new_sid = *next_seq_id;
            *next_seq_id += 1;
            let orig = seqs_by_id[&old_sid];
            seg_map_seq.insert(old_sid, new_sid);
            new_seq_ids.push(new_sid);
            out_seqs.push(ArchSeq {
                seq_id: new_sid,
                name: orig.name.clone(),
                comp_id: new_comp_id,
                local_seq_idx: t,
                orig_offset: orig.orig_offset,
                seq_len: orig.seq_len,
                raw_seq: orig.raw_seq.clone(),
                orig_input_seq: orig.orig_input_seq.clone(),
            });
        }
        let mut new_blocks = comp.blocks.clone();
        for blk in &mut new_blocks {
            for seg in &mut blk.segments {
                seg.seq_id = seg_map_seq[&seg.seq_id];
            }
        }
        let mut out_comp = comp.clone();
        out_comp.comp_id = new_comp_id;
        out_comp.seq_ids = new_seq_ids;
        out_comp.blocks = new_blocks;
        return Ok(Some((out_comp, out_seqs)));
    }

    // Collect filtered column slices before coalescing into RLE blocks
    struct TmpCol {
        scale: ColumnScale,
        old_owner: usize,
        present: Vec<(usize, usize)>, // (old_local_idx, old_pos)
        p_fine: f64,
        p_bub: f64,
        p_cod: f64,
    }
    let mut raw_cols: Vec<TmpCol> = Vec::new();
    for blk in &comp.blocks {
        let b_lo = blk.col_start;
        let b_hi = blk.col_start + blk.col_len;
        let ov_lo = b_lo.max(w_lo);
        let ov_hi = b_hi.min(w_hi);
        if ov_lo >= ov_hi {
            continue;
        }
        if spec.global_core_only && blk.scale != ColumnScale::GlobalFine {
            continue;
        }
        for col_abs in ov_lo..ov_hi {
            let off = col_abs - b_lo;
            let mut present = Vec::new();
            for seg in &blk.segments {
                if keep_leaf[seg.local_seq_idx] {
                    let pos = seg.start_pos + off;
                    present.push((seg.local_seq_idx, pos));
                }
            }
            if present.is_empty() {
                continue;
            }
            if has_region {
                for &(t, pos) in &present {
                    tok_bounds[t] = match tok_bounds[t] {
                        None => Some((pos, pos + 1)),
                        Some((lo, hi)) => Some((lo.min(pos), hi.max(pos + 1))),
                    };
                }
            }
            raw_cols.push(TmpCol {
                scale: blk.scale,
                old_owner: blk.owner_node_id,
                present,
                p_fine: blk.fine_posteriors.get(off).copied().unwrap_or(1.0),
                p_bub: blk.bubble_posteriors.get(off).copied().unwrap_or(0.0),
                p_cod: blk.coding_posteriors.get(off).copied().unwrap_or(0.0),
            });
        }
    }

    if raw_cols.is_empty() {
        return Ok(None);
    }

    if has_region {
        for t in 0..old_m {
            if keep_leaf[t] && tok_bounds[t].is_none() {
                keep_leaf[t] = false;
            }
        }
        if !keep_leaf.iter().any(|&b| b) {
            return Ok(None);
        }
    }

    // 3. Re-index surviving leaves tightly 0..new_m
    let mut old_to_new_leaf = vec![None; old_m];
    let mut surviving_old_indices = Vec::new();
    for t in 0..old_m {
        if keep_leaf[t] {
            old_to_new_leaf[t] = Some(surviving_old_indices.len());
            surviving_old_indices.push(t);
        }
    }
    let new_m = surviving_old_indices.len();

    // 4. Prune and contract phylogeny
    let (new_tree_nodes, new_root_id, new_newick, old_to_new_node) =
        prune_and_contract_tree(comp.root_node_id, &comp.tree_nodes, &keep_leaf, &old_to_new_leaf)?;

    // 5. Build sliced/unaligned ArchSeq records
    let step = token_step(mode);
    let mut out_seqs = Vec::with_capacity(new_m);
    let mut new_seq_ids = Vec::with_capacity(new_m);
    let mut seq_offsets = vec![0usize; old_m];
    let mut seq_slice_lens = vec![0usize; old_m];

    for (new_loc, &old_loc) in surviving_old_indices.iter().enumerate() {
        let old_sid = comp.seq_ids[old_loc];
        let orig = seqs_by_id[&old_sid];
        let new_sid = *next_seq_id;
        *next_seq_id += 1;

        let (p_lo, p_hi) = if let Some(b) = tok_bounds[old_loc] {
            b
        } else {
            (0, orig.seq_len)
        };
        seq_offsets[old_loc] = p_lo;
        seq_slice_lens[old_loc] = p_hi - p_lo;
        let sub_raw = orig
            .raw_seq
            .get(p_lo * step..p_hi * step)
            .ok_or_else(|| {
                format!(
                    "Malformed archive sequence '{}': slice {}..{} out of bounds (len={})",
                    orig.name,
                    p_lo * step,
                    p_hi * step,
                    orig.raw_seq.len()
                )
            })?
            .to_string();

        new_seq_ids.push(new_sid);
        out_seqs.push(ArchSeq {
            seq_id: new_sid,
            name: orig.name.clone(),
            comp_id: new_comp_id,
            local_seq_idx: new_loc,
            orig_offset: orig.orig_offset + p_lo,
            seq_len: p_hi - p_lo,
            raw_seq: sub_raw,
            orig_input_seq: if has_region { None } else { orig.orig_input_seq.clone() },
        });
    }

    // 6. Re-compute exact column LCA owners & scales on pruned tree and pack into RLE CollinearBlocks
    let new_num_nodes = new_tree_nodes.len();
    let mut new_leaf_to_node = vec![0usize; new_m];
    let mut new_parent_of = vec![usize::MAX; new_num_nodes];
    let mut new_depth = vec![0usize; new_num_nodes];
    for rec in &new_tree_nodes {
        if rec.is_leaf {
            if let Some(t) = rec.local_seq_idx {
                if t < new_m {
                    new_leaf_to_node[t] = rec.node_id;
                }
            }
        } else {
            if let Some(lid) = rec.left_node_id {
                if lid < new_num_nodes {
                    new_parent_of[lid] = rec.node_id;
                }
            }
            if let Some(rid) = rec.right_node_id {
                if rid < new_num_nodes {
                    new_parent_of[rid] = rec.node_id;
                }
            }
        }
    }
    let mut depth_stack = vec![(new_root_id, 0usize)];
    while let Some((u, d)) = depth_stack.pop() {
        if u >= new_tree_nodes.len() {
            continue;
        }
        new_depth[u] = d;
        if let Some(rid) = new_tree_nodes[u].right_node_id {
            depth_stack.push((rid, d + 1));
        }
        if let Some(lid) = new_tree_nodes[u].left_node_id {
            depth_stack.push((lid, d + 1));
        }
    }

    let mut blocks: Vec<CollinearBlock> = Vec::new();
    let mut num_global_fine_cols = 0usize;
    let mut num_clade_local_cols = 0usize;
    let mut num_lineage_private_cols = 0usize;
    let mut core_post_acc = 0.0f64;
    let mut core_post_cnt = 0usize;

    for (new_c_idx, col) in raw_cols.into_iter().enumerate() {
        let new_present: Vec<(usize, usize)> = col
            .present
            .into_iter()
            .map(|(old_loc, old_pos)| {
                let new_loc = old_to_new_leaf[old_loc].unwrap();
                let new_pos = old_pos - seq_offsets[old_loc];
                (new_loc, new_pos)
            })
            .collect();

        // Exact LCA over surviving present taxa on pruned tree
        let mut lca_owner = new_leaf_to_node[new_present[0].0];
        for &(nl, _) in &new_present[1..] {
            let mut a = lca_owner;
            let mut b = new_leaf_to_node[nl];
            while new_depth[a] > new_depth[b] && new_parent_of[a] != usize::MAX {
                a = new_parent_of[a];
            }
            while new_depth[b] > new_depth[a] && new_parent_of[b] != usize::MAX {
                b = new_parent_of[b];
            }
            while a != b && new_parent_of[a] != usize::MAX && new_parent_of[b] != usize::MAX {
                a = new_parent_of[a];
                b = new_parent_of[b];
            }
            lca_owner = a;
        }

        let occ = new_present.len();
        // When an originally aligned column (GlobalFine/CladeLocalFine) drops to occ == 1
        // due to deletions in surviving sister taxa, preserve its mapped owning clade so
        // in-clade deletions remain `-` rather than becoming out-of-horizon `.`.
        let new_owner = if occ >= 2 || col.scale == ColumnScale::LineagePrivate {
            lca_owner
        } else {
            col.old_owner
                .lt(&old_to_new_node.len())
                .then(|| old_to_new_node[col.old_owner])
                .flatten()
                .unwrap_or(lca_owner)
        };
        let new_scale = if occ == 1 {
            ColumnScale::LineagePrivate
        } else if new_owner == new_root_id
            || (col.scale == ColumnScale::GlobalFine && new_m >= 4 && occ * 3 > 2 * new_m)
        {
            ColumnScale::GlobalFine
        } else {
            ColumnScale::CladeLocalFine
        };

        match new_scale {
            ColumnScale::GlobalFine => {
                num_global_fine_cols += 1;
                core_post_acc += col.p_fine;
                core_post_cnt += 1;
            }
            ColumnScale::CladeLocalFine => num_clade_local_cols += 1,
            ColumnScale::LineagePrivate => num_lineage_private_cols += 1,
        }

        let can_coalesce = if let Some(last) = blocks.last() {
            last.scale == new_scale
                && last.owner_node_id == new_owner
                && last.segments.len() == new_present.len()
                && last
                    .segments
                    .iter()
                    .zip(new_present.iter())
                    .all(|(seg, &(nl, np))| seg.local_seq_idx == nl && seg.end_pos == np)
        } else {
            false
        };

        if can_coalesce {
            let last = blocks.last_mut().unwrap();
            last.col_len += 1;
            for seg in &mut last.segments {
                seg.end_pos += 1;
            }
            last.fine_posteriors.push(col.p_fine);
            last.bubble_posteriors.push(col.p_bub);
            last.coding_posteriors.push(col.p_cod);
        } else {
            let bid = blocks.len();
            let segments = new_present
                .into_iter()
                .map(|(nl, np)| BlockSegment {
                    local_seq_idx: nl,
                    seq_id: new_seq_ids[nl],
                    start_pos: np,
                    end_pos: np + 1,
                })
                .collect();
            blocks.push(CollinearBlock {
                block_id: bid,
                col_start: new_c_idx,
                col_len: 1,
                scale: new_scale,
                owner_node_id: new_owner,
                segments,
                fine_posteriors: vec![col.p_fine],
                bubble_posteriors: vec![col.p_bub],
                coding_posteriors: vec![col.p_cod],
            });
        }
    }

    let num_columns = blocks.iter().map(|b| b.col_len).sum();
    let new_euler = TreeEulerIndex::build(&new_tree_nodes, new_root_id, new_m);

    // 7. Rebase surviving HorizonBubbleReports and recompute spans & biophysics on surviving sequences
    let mut horizon_bubbles = Vec::new();
    for hb in &comp.horizon_bubbles {
        let Some(new_split) = old_to_new_node.get(hb.split_node_id).copied().flatten() else {
            continue;
        };
        let Some(new_l) = old_to_new_node.get(hb.left_node_id).copied().flatten() else {
            continue;
        };
        let Some(new_r) = old_to_new_node.get(hb.right_node_id).copied().flatten() else {
            continue;
        };
        if new_l == new_r {
            continue;
        }

        let rebase_ivs = |ivs: &[(usize, usize, usize)]| -> Vec<(usize, usize, usize)> {
            let mut out = Vec::new();
            for &(old_loc, st, len) in ivs {
                let Some(new_loc) = old_to_new_leaf.get(old_loc).copied().flatten() else {
                    continue;
                };
                let off = seq_offsets[old_loc];
                let slen = seq_slice_lens[old_loc];
                let hi_bound = off + slen;
                let ov_lo = st.max(off);
                let ov_hi = (st + len).min(hi_bound);
                if ov_lo < ov_hi {
                    out.push((new_loc, ov_lo - off, ov_hi - ov_lo));
                }
            }
            out
        };

        let left_intervals = rebase_ivs(&hb.left_intervals);
        let right_intervals = rebase_ivs(&hb.right_intervals);
        if left_intervals.is_empty() || right_intervals.is_empty() {
            continue;
        }

        let l_sz = new_euler.subtree_leaf_count(new_l);
        let r_sz = new_euler.subtree_leaf_count(new_r);
        let left_col_span = left_intervals.iter().map(|x| x.2).max().unwrap_or(0);
        let right_col_span = right_intervals.iter().map(|x| x.2).max().unwrap_or(0);

        let mut h2 = hb.clone();
        h2.split_node_id = new_split;
        h2.left_node_id = new_l;
        h2.right_node_id = new_r;
        h2.left_clade_size = l_sz;
        h2.right_clade_size = r_sz;
        h2.left_col_span = left_col_span;
        h2.right_col_span = right_col_span;

        // Recompute biophysical / nucleotide composition summary on surviving intervals
        if mode.is_dna_alphabet() {
            let count_nt = |ivs: &[(usize, usize, usize)]| -> [usize; 4] {
                let mut c = [0usize; 4];
                for &(nl, st, len) in ivs {
                    if let Some(s) = out_seqs.get(nl).and_then(|seq| seq.raw_seq.as_bytes().get(st..st + len)) {
                        for &b in s {
                            if let Some(m) = byte_to_nt_mask(b) {
                                if m.count_ones() == 1 {
                                    c[m.trailing_zeros() as usize] += 1;
                                }
                            }
                        }
                    }
                }
                c
            };
            let nt_l = count_nt(&left_intervals);
            let nt_r = count_nt(&right_intervals);
            let nl: usize = nt_l.iter().sum();
            let nr: usize = nt_r.iter().sum();
            if nl > 0 && nr > 0 {
                let joint = [
                    nt_l[0] + nt_r[0],
                    nt_l[1] + nt_r[1],
                    nt_l[2] + nt_r[2],
                    nt_l[3] + nt_r[3],
                ];
                let alpha = [1.0f64; 4];
                let gn = exchangeable_dirichlet_seq_ln_prob(&joint, &alpha)
                    - exchangeable_dirichlet_seq_ln_prob(&nt_l, &alpha)
                    - exchangeable_dirichlet_seq_ln_prob(&nt_r, &alpha);
                let gc_l = (nt_l[1] + nt_l[2]) as f64 / nl as f64;
                let gc_r = (nt_r[1] + nt_r[2]) as f64 / nr as f64;
                let pur_l = (nt_l[0] + nt_l[2]) as f64 / nl as f64;
                let pur_r = (nt_r[0] + nt_r[2]) as f64 / nr as f64;
                let tot = (nl + nr) as f64;
                let gc_tot = (joint[1] + joint[2]) as f64 / tot;
                let pur_tot = (joint[0] + joint[2]) as f64 / tot;
                let lbl = if gc_tot >= 0.60 {
                    "GC-rich(GC)"
                } else if gc_tot <= 0.40 {
                    "AT-rich(AT)"
                } else if pur_tot >= 0.60 {
                    "Purine-rich(AG)"
                } else if pur_tot <= 0.40 {
                    "Pyrimidine-rich(CT)"
                } else {
                    "Balanced-NT(ACGT)"
                };
                h2.dominant_biophys_class = Some(lbl.to_string());
                h2.macro_biophys_gain_nats = gn;
                h2.delta_hydropathy = 0.0;
                h2.delta_charge = 0.0;
                h2.delta_gc = Some(gc_r - gc_l);
                h2.delta_purine = Some(pur_r - pur_l);
            }
        } else {
            let count_aa = |ivs: &[(usize, usize, usize)]| -> ([usize; NUM_BIOPHYS_CLASSES], f64, f64, usize) {
                let mut c = [0usize; NUM_BIOPHYS_CLASSES];
                let mut hyd = 0.0f64;
                let mut chg = 0.0f64;
                let mut n = 0usize;
                for &(nl, st, len) in ivs {
                    if let Some(bytes) = out_seqs
                        .get(nl)
                        .and_then(|seq| seq.raw_seq.as_bytes().get(st * step..(st + len) * step))
                    {
                        if mode == SeqMode::Protein {
                            for &b in bytes {
                                if let Some(m) = byte_to_aa_mask(b) {
                                    if m.count_ones() == 1 {
                                        let aa = m.trailing_zeros() as usize;
                                        c[AA_TO_BIOPHYS[aa]] += 1;
                                        hyd += AA_PROPERTIES[aa][0];
                                        chg += AA_PROPERTIES[aa][2];
                                        n += 1;
                                    }
                                }
                            }
                        } else {
                            for ch in bytes.chunks_exact(3) {
                                if let (Some(m0), Some(m1), Some(m2)) = (
                                    byte_to_nt_mask(ch[0]),
                                    byte_to_nt_mask(ch[1]),
                                    byte_to_nt_mask(ch[2]),
                                ) {
                                    if m0.count_ones() == 1
                                        && m1.count_ones() == 1
                                        && m2.count_ones() == 1
                                    {
                                        let tr = ((m0.trailing_zeros() << 4)
                                            | (m1.trailing_zeros() << 2)
                                            | m2.trailing_zeros())
                                            as usize;
                                        if let Some(s) = gc_recomp.triplet_to_sense[tr] {
                                            let aa = gc_recomp.sense_to_aa[s as usize] as usize;
                                            c[AA_TO_BIOPHYS[aa]] += 1;
                                            hyd += AA_PROPERTIES[aa][0];
                                            chg += AA_PROPERTIES[aa][2];
                                            n += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (c, hyd, chg, n)
            };
            let (cl, hl, ql, nl) = count_aa(&left_intervals);
            let (cr, hr, qr, nr) = count_aa(&right_intervals);
            if nl > 0 && nr > 0 {
                let mut joint = [0usize; NUM_BIOPHYS_CLASSES];
                let mut dom = 0usize;
                for k in 0..NUM_BIOPHYS_CLASSES {
                    joint[k] = cl[k] + cr[k];
                    if joint[k] > joint[dom] {
                        dom = k;
                    }
                }
                let alpha = [1.0f64; NUM_BIOPHYS_CLASSES];
                let gn = exchangeable_dirichlet_seq_ln_prob(&joint, &alpha)
                    - exchangeable_dirichlet_seq_ln_prob(&cl, &alpha)
                    - exchangeable_dirichlet_seq_ln_prob(&cr, &alpha);
                h2.dominant_biophys_class = Some(BIOPHYS_CLASS_NAMES[dom].to_string());
                h2.macro_biophys_gain_nats = gn;
                h2.delta_hydropathy = (hr / nr as f64) - (hl / nl as f64);
                h2.delta_charge = (qr / nr as f64) - (ql / nl as f64);
                h2.delta_gc = None;
                h2.delta_purine = None;
            }
        }

        h2.left_intervals = left_intervals;
        h2.right_intervals = right_intervals;
        horizon_bubbles.push(h2);
    }

    // 8. Filter surviving FrameshiftEvents
    let surviving_name_idx: HashMap<&str, usize> = surviving_old_indices
        .iter()
        .map(|&old_loc| (seqs_by_id[&comp.seq_ids[old_loc]].name.as_str(), old_loc))
        .collect();
    let mut frameshifts_repaired = Vec::new();
    for ev in &comp.frameshifts_repaired {
        if let Some(&old_loc) = surviving_name_idx.get(ev.seq_id.as_str()) {
            let off = seq_offsets[old_loc];
            let slen = seq_slice_lens[old_loc];
            if !has_region || (ev.approx_codon_pos >= off && ev.approx_codon_pos < off + slen) {
                let mut e2 = ev.clone();
                e2.approx_codon_pos -= off;
                e2.nt_pos = e2.nt_pos.saturating_sub(off * 3);
                frameshifts_repaired.push(e2);
            }
        }
    }

    Ok(Some((
        ArchComponent {
            comp_id: new_comp_id,
            root_node_id: new_root_id,
            num_columns,
            num_global_fine_cols,
            num_clade_local_cols,
            num_lineage_private_cols,
            mean_core_posterior: if core_post_cnt > 0 {
                core_post_acc / (core_post_cnt as f64)
            } else {
                1.0
            },
            seq_ids: new_seq_ids,
            newick_tree: new_newick,
            tree_nodes: new_tree_nodes,
            blocks,
            horizon_bubbles,
            frameshifts_repaired,
        },
        out_seqs,
    )))
}

fn find_col_window_in_component(
    comp: &ArchComponent,
    seqs_by_id: &HashMap<usize, &ArchSeq>,
    seq_name: &str,
    start1: usize,
    end1: usize,
) -> Result<(usize, usize), String> {
    if start1 == 0 || end1 < start1 {
        return Err(format!("Invalid 1-based region {start1}-{end1}"));
    }
    let Some(old_loc) = comp
        .seq_ids
        .iter()
        .position(|sid| seqs_by_id[sid].name == seq_name)
    else {
        return Err(format!("Sequence '{seq_name}' not found in component {}", comp.comp_id));
    };
    let anchor = seqs_by_id[&comp.seq_ids[old_loc]];
    let q_lo = (start1 - 1).saturating_sub(anchor.orig_offset);
    let q_hi = end1.saturating_sub(anchor.orig_offset).min(anchor.seq_len);
    if q_lo >= q_hi {
        return Err(format!(
            "Region {seq_name}:{start1}-{end1} does not overlap stored span {}..={}",
            anchor.orig_offset + 1,
            anchor.orig_offset + anchor.seq_len
        ));
    }

    let mut col_min = usize::MAX;
    let mut col_max = 0usize;
    for blk in &comp.blocks {
        if let Some(seg) = blk.segments.iter().find(|s| s.local_seq_idx == old_loc) {
            if seg.end_pos > q_lo && seg.start_pos < q_hi {
                let off_lo = q_lo.saturating_sub(seg.start_pos);
                let off_hi = q_hi.min(seg.end_pos) - seg.start_pos;
                col_min = col_min.min(blk.col_start + off_lo);
                col_max = col_max.max(blk.col_start + off_hi);
            }
        }
    }
    if col_min >= col_max {
        return Err(format!("No blocks overlap region {seq_name}:{start1}-{end1}"));
    }

    // Expand window if anchor's intervals overlap a sister-clade Horizon Bubble so both sides are included
    for hb in &comp.horizon_bubbles {
        let mut hits_hb = false;
        for &(loc, st, len) in hb.left_intervals.iter().chain(hb.right_intervals.iter()) {
            if loc == old_loc && st + len > q_lo && st < q_hi {
                hits_hb = true;
                break;
            }
        }
        if hits_hb {
            for &(loc, st, len) in hb.left_intervals.iter().chain(hb.right_intervals.iter()) {
                for blk in &comp.blocks {
                    if let Some(seg) = blk.segments.iter().find(|s| s.local_seq_idx == loc) {
                        if seg.end_pos > st && seg.start_pos < st + len {
                            let off_lo = st.saturating_sub(seg.start_pos);
                            let off_hi = (st + len).min(seg.end_pos) - seg.start_pos;
                            col_min = col_min.min(blk.col_start + off_lo);
                            col_max = col_max.max(blk.col_start + off_hi);
                        }
                    }
                }
            }
        }
    }

    Ok((col_min, col_max))
}

pub fn subset_archive(
    arch: &HierarchicalArchive,
    spec: &SubsetSpec,
) -> Result<HierarchicalArchive, String> {
    let seqs_by_id: HashMap<usize, &ArchSeq> =
        arch.seqs.iter().map(|s| (s.seq_id, s)).collect();

    let region_comp_id = if let Some((ref r_seq, _, _)) = spec.region {
        let found = if let Some(cid) = spec.component_id {
            arch.seqs
                .iter()
                .find(|s| s.comp_id == cid && s.name == *r_seq)
                .ok_or_else(|| {
                    format!("Region sequence '{r_seq}' not found in component {cid}")
                })?
        } else {
            arch.seqs
                .iter()
                .find(|s| s.name == *r_seq)
                .ok_or_else(|| format!("Region sequence '{r_seq}' not found in archive"))?
        };
        Some(found.comp_id)
    } else {
        spec.component_id
    };

    let mut out_seqs = Vec::new();
    let mut out_comps = Vec::new();
    let mut next_sid = 0usize;

    for comp in &arch.components {
        if let Some(cid) = region_comp_id {
            if comp.comp_id != cid {
                continue;
            }
        }
        let col_window = if let Some((ref r_seq, s1, e1)) = spec.region {
            Some(find_col_window_in_component(comp, &seqs_by_id, r_seq, s1, e1)?)
        } else {
            None
        };
        let new_cid = out_comps.len();
        let arch_gc = arch.genetic_code();
        if let Some((c2, mut s2)) = pack_subset_component(
            comp,
            &seqs_by_id,
            arch.mode,
            &arch_gc,
            spec,
            col_window,
            new_cid,
            &mut next_sid,
        )? {
            out_comps.push(c2);
            out_seqs.append(&mut s2);
        }
    }

    if out_comps.is_empty() {
        return Err("Subset matched zero components/columns".to_string());
    }

    let (raw_null, prov_nats, net_gain) = if out_comps.len() == arch.components.len()
        && out_seqs.len() == arch.seqs.len()
        && spec.region.is_none()
        && !spec.global_core_only
    {
        (
            arch.raw_null_cohort_nats,
            arch.provenance_cohort_nats,
            arch.net_cohort_gain_nats,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(HierarchicalArchive {
        format_version: arch.format_version,
        mode: arch.mode,
        mito_tga_trp: arch.mito_tga_trp,
        genetic_code_id: arch.genetic_code().table_id,
        raw_null_cohort_nats: raw_null,
        provenance_cohort_nats: prov_nats,
        net_cohort_gain_nats: net_gain,
        seqs: out_seqs,
        components: out_comps,
    })
}

/// Indexed SQLite subsetting (`2 -> 1`): queries `sequences`, `idx_segments_spatial`, and
/// `idx_blocks_cols` directly so whole-genome/large `.hdb` files load only matching components and loci.
#[cfg(not(target_arch = "wasm32"))]
pub fn subset_hdb_file(path: &Path, spec: &SubsetSpec) -> Result<HierarchicalArchive, String> {
    let db = SqliteDb::open(path, SQLITE_OPEN_READONLY)?;
    let meta = read_hdb_meta(&db)?;

    let format_version: u32 = meta
        .get("format_version")
        .ok_or_else(|| "Missing format_version in .hdb meta".to_string())?
        .parse()
        .map_err(|e| format!("{e}"))?;
    let mode = str_to_mode(
        meta.get("mode")
            .ok_or_else(|| "Missing mode in .hdb meta".to_string())?,
    )?;
    let mito_tga_trp: bool = meta
        .get("mito_tga_trp")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(false);
    let genetic_code_id: u8 = meta
        .get("genetic_code_id")
        .map(|s| s.parse::<u8>())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(if mito_tga_trp { 4 } else { 1 });
    let raw_null: f64 = meta
        .get("raw_null_cohort_nats")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(0.0);
    let prov_nats: f64 = meta
        .get("provenance_cohort_nats")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(0.0);
    let net_gain: f64 = meta
        .get("net_cohort_gain_nats")
        .map(|s| s.parse())
        .transpose()
        .map_err(|e| format!("{e}"))?
        .unwrap_or(0.0);

    // 1. Resolve target components & optional spatial column window via SQLite indexes
    let mut region_window_by_comp: HashMap<usize, (usize, usize)> = HashMap::new();
    let target_cids: Vec<usize> = if let Some((ref r_seq, start1, end1)) = spec.region {
        if start1 == 0 || end1 < start1 {
            return Err(format!("Invalid 1-based region {start1}-{end1}"));
        }
        let (r_sid, r_cid, r_loc, r_off, r_len) = if let Some(cid) = spec.component_id {
            let st_r = db.prepare(
                "SELECT seq_id, comp_id, local_seq_idx, orig_offset, seq_len FROM sequences WHERE comp_id = ?1 AND name = ?2 LIMIT 1;",
            )?;
            st_r.bind_i64(1, cid as i64)?;
            st_r.bind_text(2, r_seq)?;
            if !st_r.step_row()? {
                return Err(format!("Sequence '{r_seq}' not found in component {cid} of .hdb"));
            }
            (
                st_r.col_usize(0),
                st_r.col_usize(1),
                st_r.col_usize(2),
                st_r.col_usize(3),
                st_r.col_usize(4),
            )
        } else {
            let st_r = db.prepare(
                "SELECT seq_id, comp_id, local_seq_idx, orig_offset, seq_len FROM sequences WHERE name = ?1 LIMIT 1;",
            )?;
            st_r.bind_text(1, r_seq)?;
            if !st_r.step_row()? {
                return Err(format!("Sequence '{r_seq}' not found in .hdb"));
            }
            (
                st_r.col_usize(0),
                st_r.col_usize(1),
                st_r.col_usize(2),
                st_r.col_usize(3),
                st_r.col_usize(4),
            )
        };
        let q_lo = (start1 - 1).saturating_sub(r_off);
        let q_hi = end1.saturating_sub(r_off).min(r_len);
        if q_lo >= q_hi {
            return Err(format!(
                "Region {r_seq}:{start1}-{end1} outside stored span {}..={}",
                r_off + 1,
                r_off + r_len
            ));
        }

        // Spatial index lookup!
        let st_sp = db.prepare(
            "SELECT b.col_start, b.col_len, s.start_pos, s.end_pos FROM block_segments s JOIN blocks b ON b.comp_id = s.comp_id AND b.block_id = s.block_id WHERE s.seq_id = ?1 AND s.end_pos > ?2 AND s.start_pos < ?3 ORDER BY b.col_start;",
        )?;
        st_sp.bind_i64(1, r_sid as i64)?;
        st_sp.bind_i64(2, q_lo as i64)?;
        st_sp.bind_i64(3, q_hi as i64)?;
        let mut col_min = usize::MAX;
        let mut col_max = 0usize;
        while st_sp.step_row()? {
            let cs = st_sp.col_usize(0);
            let _cl = st_sp.col_usize(1);
            let ss = st_sp.col_usize(2);
            let se = st_sp.col_usize(3);
            if se < ss {
                return Err(format!("Corrupt .hdb segment span: end_pos {se} < start_pos {ss}"));
            }
            let off_lo = q_lo.saturating_sub(ss);
            let off_hi = q_hi.min(se).saturating_sub(ss);
            col_min = col_min.min(cs.saturating_add(off_lo));
            col_max = col_max.max(cs.saturating_add(off_hi));
        }

        // Expand window if anchor overlaps any Horizon Bubble in this component
        let st_hb = db.prepare(
            "SELECT left_intervals_str, right_intervals_str FROM horizon_bubbles WHERE comp_id = ?1;",
        )?;
        st_hb.bind_i64(1, r_cid as i64)?;
        let mut extra_ivs = Vec::new();
        while st_hb.step_row()? {
            let liv = parse_intervals(&st_hb.col_text(0))?;
            let riv = parse_intervals(&st_hb.col_text(1))?;
            let hits = liv
                .iter()
                .chain(riv.iter())
                .any(|&(loc, st, len)| loc == r_loc && st + len > q_lo && st < q_hi);
            if hits {
                extra_ivs.extend(liv);
                extra_ivs.extend(riv);
            }
        }
        if !extra_ivs.is_empty() {
            let st_loc_sid = db.prepare(
                "SELECT seq_id FROM sequences WHERE comp_id = ?1 AND local_seq_idx = ?2 LIMIT 1;",
            )?;
            let st_sp2 = db.prepare(
                "SELECT b.col_start, s.start_pos, s.end_pos FROM block_segments s JOIN blocks b ON b.comp_id = s.comp_id AND b.block_id = s.block_id WHERE s.seq_id = ?1 AND s.end_pos > ?2 AND s.start_pos < ?3;",
            )?;
            for (loc, st, len) in extra_ivs {
                st_loc_sid.reset()?;
                st_loc_sid.bind_i64(1, r_cid as i64)?;
                st_loc_sid.bind_i64(2, loc as i64)?;
                if st_loc_sid.step_row()? {
                    let partner_sid = st_loc_sid.col_usize(0);
                    st_sp2.reset()?;
                    st_sp2.bind_i64(1, partner_sid as i64)?;
                    st_sp2.bind_i64(2, st as i64)?;
                    st_sp2.bind_i64(3, (st + len) as i64)?;
                    while st_sp2.step_row()? {
                        let cs = st_sp2.col_usize(0);
                        let ss = st_sp2.col_usize(1);
                        let se = st_sp2.col_usize(2);
                        if se < ss {
                            return Err(format!(
                                "Corrupt .hdb bubble segment span: end_pos {se} < start_pos {ss}"
                            ));
                        }
                        let off_lo = st.saturating_sub(ss);
                        let off_hi = st.saturating_add(len).min(se).saturating_sub(ss);
                        col_min = col_min.min(cs.saturating_add(off_lo));
                        col_max = col_max.max(cs.saturating_add(off_hi));
                    }
                }
            }
        }

        if col_min >= col_max {
            return Err(format!("No blocks overlap region {r_seq}:{start1}-{end1}"));
        }
        region_window_by_comp.insert(r_cid, (col_min, col_max));
        vec![r_cid]
    } else if let Some(cid) = spec.component_id {
        vec![cid]
    } else {
        let mut cids = Vec::new();
        let st_cid = db.prepare("SELECT comp_id FROM components ORDER BY comp_id;")?;
        while st_cid.step_row()? {
            cids.push(st_cid.col_usize(0));
        }
        cids
    };

    let mut out_seqs = Vec::new();
    let mut out_comps = Vec::new();
    let mut next_sid = 0usize;
    let total_comps = {
        let st = db.prepare("SELECT COUNT(*) FROM components;")?;
        st.step_row()?;
        st.col_usize(0)
    };
    let total_seqs = {
        let st = db.prepare("SELECT COUNT(*) FROM sequences;")?;
        st.step_row()?;
        st.col_usize(0)
    };

    let has_orig_seq_col = hdb_table_has_column(&db, "sequences", "orig_input_seq");
    let cseq_sql = if has_orig_seq_col {
        "SELECT seq_id, name, comp_id, local_seq_idx, orig_offset, seq_len, raw_seq, orig_input_seq FROM sequences WHERE comp_id = ?1 ORDER BY local_seq_idx;"
    } else {
        "SELECT seq_id, name, comp_id, local_seq_idx, orig_offset, seq_len, raw_seq FROM sequences WHERE comp_id = ?1 ORDER BY local_seq_idx;"
    };
    let st_cseqs = db.prepare(cseq_sql)?;

    for cid in target_cids {
        let win = region_window_by_comp.get(&cid).copied();
        let comp = load_hdb_component(&db, cid, win)?;

        let mut comp_seqs = Vec::new();
        st_cseqs.reset()?;
        st_cseqs.bind_i64(1, cid as i64)?;
        while st_cseqs.step_row()? {
            comp_seqs.push(ArchSeq {
                seq_id: st_cseqs.col_usize(0),
                name: st_cseqs.col_text(1),
                comp_id: st_cseqs.col_usize(2),
                local_seq_idx: st_cseqs.col_usize(3),
                orig_offset: st_cseqs.col_usize(4),
                seq_len: st_cseqs.col_usize(5),
                raw_seq: st_cseqs.col_text(6),
                orig_input_seq: if has_orig_seq_col {
                    st_cseqs.col_opt_text(7)
                } else {
                    None
                },
            });
        }
        let seqs_by_id: HashMap<usize, &ArchSeq> =
            comp_seqs.iter().map(|s| (s.seq_id, s)).collect();
        validate_component(&comp, &seqs_by_id, mode, win.is_some())?;

        let sub_gc = resolve_archive_genetic_code(genetic_code_id, mito_tga_trp);
        let new_cid = out_comps.len();
        if let Some((c2, mut s2)) = pack_subset_component(
            &comp,
            &seqs_by_id,
            mode,
            &sub_gc,
            spec,
            win,
            new_cid,
            &mut next_sid,
        )? {
            out_comps.push(c2);
            out_seqs.append(&mut s2);
        }
    }

    if out_comps.is_empty() {
        return Err("Subset matched zero components/columns".to_string());
    }

    let keep_totals = out_comps.len() == total_comps
        && out_seqs.len() == total_seqs
        && spec.region.is_none()
        && !spec.global_core_only;

    Ok(HierarchicalArchive {
        format_version,
        mode,
        mito_tga_trp,
        genetic_code_id,
        raw_null_cohort_nats: if keep_totals { raw_null } else { 0.0 },
        provenance_cohort_nats: if keep_totals { prov_nats } else { 0.0 },
        net_cohort_gain_nats: if keep_totals { net_gain } else { 0.0 },
        seqs: out_seqs,
        components: out_comps,
    })
}

pub fn inspect_archive_summary(arch: &HierarchicalArchive) -> String {
    let total_cols: usize = arch.components.iter().map(|c| c.num_columns).sum();
    let total_blocks: usize = arch.components.iter().map(|c| c.blocks.len()).sum();
    let ratio = if total_blocks > 0 {
        (total_cols as f64) / (total_blocks as f64)
    } else {
        1.0
    };
    let mut s = format!(
        "HierarchicalArchive v{} | mode={} (mito_tga_trp={}) | seqs={} | components={} | cols={} -> RLE blocks={} ({:.2}x) | L0={:.1} -> L_prov={:.1} (net {:+.1} nats)\n",
        arch.format_version,
        mode_to_str(arch.mode),
        arch.mito_tga_trp,
        arch.seqs.len(),
        arch.components.len(),
        total_cols,
        total_blocks,
        ratio,
        arch.raw_null_cohort_nats,
        arch.provenance_cohort_nats,
        arch.net_cohort_gain_nats,
    );
    for comp in &arch.components {
        let clades: Vec<&str> = comp
            .tree_nodes
            .iter()
            .filter(|n| !n.is_leaf)
            .map(|n| n.label.as_str())
            .collect();
        s.push_str(&format!(
            "  Component #{} (root_node={}): ntax={} | cols={} [GlobalFine={}, CladeLocal={}, Private={}] | blocks={} | bubbles={} | frameshifts={} | clades=[{}]\n",
            comp.comp_id,
            comp.root_node_id,
            comp.seq_ids.len(),
            comp.num_columns,
            comp.num_global_fine_cols,
            comp.num_clade_local_cols,
            comp.num_lineage_private_cols,
            comp.blocks.len(),
            comp.horizon_bubbles.len(),
            comp.frameshifts_repaired.len(),
            clades.join(", "),
        ));
    }
    s
}

// -----------------------------------------------------------------------------
// Contiguous Alignable Island Extraction (`squint islands`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct IslandsSpec {
    pub component_id: Option<usize>,
    /// If true, include only `GlobalFine` islands; if false, include both `GlobalFine` and `CladeLocalFine`.
    pub global_core_only: bool,
    /// Minimum number of alignable (`GlobalFine`/`CladeLocalFine`) columns in an island.
    pub min_cols: usize,
    /// Minimum number of participating taxa in an island.
    pub min_taxa: usize,
    /// Minimum mean `fine_posterior` across the island's alignable columns.
    pub min_pcore: f64,
    /// Maximum number of intervening `LineagePrivate` columns to bridge between two adjacent islands
    /// sharing the same `(scale, owner_node_id)`. Default 0 = strictly contiguous alignable runs.
    /// When `drop_private_cols` is true, this bound is applied to the maximum per-taxon insertion
    /// length across participating taxa (avoiding sparse `N_taxa * insertion_len` column inflation),
    /// and bridged non-qualifying columns are omitted from the emitted island MSA.
    pub max_gap_cols: usize,
    /// When true, bridge non-qualifying insertion blocks (e.g. single-taxon `LineagePrivate` loops,
    /// and subclade `CladeLocalFine` insertions when `global_core_only` is true) up to `max_gap_cols`
    /// per participating taxon, and omit those non-qualifying columns when rendering each island MSA.
    pub drop_private_cols: bool,
}

impl Default for IslandsSpec {
    fn default() -> Self {
        Self {
            component_id: None,
            global_core_only: false,
            min_cols: 1,
            min_taxa: 2,
            min_pcore: 0.0,
            max_gap_cols: 0,
            drop_private_cols: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandTaxonSpan {
    pub seq_name: String,
    /// 1-based inclusive start coordinate in token units (aa for Protein, nt for DNA/Hybrid, codon for Codon).
    pub token_start_1based: usize,
    /// 1-based inclusive end coordinate in token units.
    pub token_end_1based: usize,
    /// 0-based half-open start coordinate in residue/nucleotide characters (for BED).
    pub char_start_0based: usize,
    /// 0-based half-open end coordinate in residue/nucleotide characters (for BED).
    pub char_end_0based: usize,
    pub aligned_seq: String,
    pub unaligned_seq: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignableIsland {
    pub island_id: usize,
    pub comp_id: usize,
    pub scale: ColumnScale,
    pub owner_node_id: usize,
    pub owner_label: String,
    pub col_start: usize,
    pub col_end: usize,
    pub num_cols: usize,
    pub num_alignable_cols: usize,
    pub num_taxa: usize,
    pub mean_fine_posterior: f64,
    pub mean_coding_posterior: f64,
    pub taxa: Vec<IslandTaxonSpan>,
}

/// Extract contiguous alignable islands (`GlobalFine` and optionally `CladeLocalFine`)
/// from a `HierarchicalArchive`, merging adjacent collinear blocks of identical `(scale, owner_node_id)`
/// and optionally bridging small intervening `LineagePrivate` insertion runs up to `spec.max_gap_cols`.
pub fn extract_alignable_islands(
    arch: &HierarchicalArchive,
    spec: &IslandsSpec,
) -> Vec<AlignableIsland> {
    let seqs_by_id: HashMap<usize, &ArchSeq> = arch.seqs.iter().map(|s| (s.seq_id, s)).collect();
    let step = token_step(arch.mode);
    let gap_tok = if arch.mode == SeqMode::Codon { "---" } else { "-" };
    let miss_tok = if arch.mode == SeqMode::Codon { "..." } else { "." };

    let mut islands = Vec::new();

    for comp in &arch.components {
        if let Some(cid) = spec.component_id {
            if comp.comp_id != cid {
                continue;
            }
        }
        if comp.blocks.is_empty() {
            continue;
        }

        let node_labels: HashMap<usize, &str> = comp
            .tree_nodes
            .iter()
            .map(|n| (n.node_id, n.label.as_str()))
            .collect();

        let is_qualifying = |b: &CollinearBlock| -> bool {
            match b.scale {
                ColumnScale::GlobalFine => true,
                ColumnScale::CladeLocalFine => !spec.global_core_only,
                ColumnScale::LineagePrivate => false,
            }
        };

        // Pass 1: collect maximal strictly contiguous qualifying runs with identical (scale, owner_node_id)
        let mut runs: Vec<(usize, usize, ColumnScale, usize)> = Vec::new();
        let mut bi = 0usize;
        while bi < comp.blocks.len() {
            let blk = &comp.blocks[bi];
            if !is_qualifying(blk) {
                bi += 1;
                continue;
            }
            let sc = blk.scale;
            let owner = blk.owner_node_id;
            let start_bi = bi;
            let mut end_bi = bi;
            while end_bi + 1 < comp.blocks.len() {
                let nxt = &comp.blocks[end_bi + 1];
                if is_qualifying(nxt) && nxt.scale == sc && nxt.owner_node_id == owner {
                    end_bi += 1;
                } else {
                    break;
                }
            }
            runs.push((start_bi, end_bi, sc, owner));
            bi = end_bi + 1;
        }

        // Pass 2: optionally bridge intervening non-qualifying blocks between two runs
        // sharing the exact same (scale, owner_node_id).
        // - Default (`drop_private_cols == false`): only `LineagePrivate` blocks belonging to
        //   participating taxa count toward `max_gap_cols` (total bridged sparse columns).
        // - `drop_private_cols == true`: any non-qualifying insertion block (`!is_qualifying(b)`)
        //   may be bridged when the maximum per-taxon inserted length across participating taxa
        //   is `<= spec.max_gap_cols`, and those non-qualifying columns are omitted during MSA rendering.
        let mut merged_runs: Vec<(usize, usize, ColumnScale, usize)> = Vec::with_capacity(runs.len());
        for run in runs {
            if let Some(prev) = merged_runs.last_mut() {
                if prev.2 == run.2 && prev.3 == run.3 {
                    let gap_slice = &comp.blocks[(prev.1 + 1)..run.0];
                    let gap_allowed = if spec.drop_private_cols {
                        gap_slice.iter().all(|b| !is_qualifying(b))
                    } else {
                        gap_slice
                            .iter()
                            .all(|b| b.scale == ColumnScale::LineagePrivate)
                    };
                    if gap_allowed {
                        let mut island_taxa: HashSet<usize> = HashSet::new();
                        for b in &comp.blocks[prev.0..=prev.1] {
                            if is_qualifying(b) {
                                for s in &b.segments {
                                    island_taxa.insert(s.local_seq_idx);
                                }
                            }
                        }
                        for b in &comp.blocks[run.0..=run.1] {
                            if is_qualifying(b) {
                                for s in &b.segments {
                                    island_taxa.insert(s.local_seq_idx);
                                }
                            }
                        }
                        let gap_metric: usize = if spec.drop_private_cols {
                            let mut per_taxon_ins: HashMap<usize, usize> = HashMap::new();
                            for b in gap_slice {
                                for s in &b.segments {
                                    if island_taxa.contains(&s.local_seq_idx) {
                                        *per_taxon_ins.entry(s.local_seq_idx).or_insert(0) +=
                                            b.col_len;
                                    }
                                }
                            }
                            per_taxon_ins.values().copied().max().unwrap_or(0)
                        } else {
                            gap_slice
                                .iter()
                                .filter(|b| {
                                    b.segments
                                        .iter()
                                        .any(|s| island_taxa.contains(&s.local_seq_idx))
                                })
                                .map(|b| b.col_len)
                                .sum()
                        };
                        if gap_metric <= spec.max_gap_cols {
                            prev.1 = run.1;
                            continue;
                        }
                    }
                }
            }
            merged_runs.push(run);
        }

        let m = comp.seq_ids.len();
        for (start_bi, end_bi, scale, owner_node_id) in merged_runs {
            let run_blocks = &comp.blocks[start_bi..=end_bi];
            let col_start = run_blocks.first().map(|b| b.col_start).unwrap_or(0);
            let col_end = run_blocks
                .last()
                .map(|b| b.col_start + b.col_len)
                .unwrap_or(col_start);
            let num_cols = col_end.saturating_sub(col_start);

            let mut num_alignable_cols = 0usize;
            let mut sum_p_fine = 0.0f64;
            let mut sum_p_cod = 0.0f64;
            let mut n_cod_vals = 0usize;

            let mut qual_present = vec![false; m];
            let mut min_tok = vec![usize::MAX; m];
            let mut max_tok = vec![0usize; m];

            for blk in run_blocks {
                let qual = is_qualifying(blk);
                if qual {
                    num_alignable_cols += blk.col_len;
                    if blk.fine_posteriors.is_empty() {
                        // Align with `to_ledger` default when omitted in compact archives.
                        sum_p_fine += blk.col_len as f64;
                    } else {
                        for &p in &blk.fine_posteriors {
                            sum_p_fine += p;
                        }
                    }
                    for &pc in &blk.coding_posteriors {
                        sum_p_cod += pc;
                        n_cod_vals += 1;
                    }
                }
                if !spec.drop_private_cols || qual {
                    for seg in &blk.segments {
                        if seg.local_seq_idx < m {
                            if qual {
                                qual_present[seg.local_seq_idx] = true;
                            }
                            min_tok[seg.local_seq_idx] =
                                min_tok[seg.local_seq_idx].min(seg.start_pos);
                            max_tok[seg.local_seq_idx] =
                                max_tok[seg.local_seq_idx].max(seg.end_pos);
                        }
                    }
                }
            }

            if num_alignable_cols < spec.min_cols {
                continue;
            }
            let mean_fine_posterior = if num_alignable_cols > 0 {
                sum_p_fine / (num_alignable_cols as f64)
            } else {
                0.0
            };
            if mean_fine_posterior < spec.min_pcore {
                continue;
            }
            let mean_coding_posterior = if n_cod_vals > 0 {
                sum_p_cod / (n_cod_vals as f64)
            } else {
                0.0
            };

            let active_taxa: Vec<usize> = (0..m)
                .filter(|&t| qual_present[t] && min_tok[t] < max_tok[t])
                .collect();
            if active_taxa.len() < spec.min_taxa {
                continue;
            }

            // Render aligned slices for participating taxa across run_blocks,
            // skipping any outgroup-only bridged LineagePrivate blocks (zero active taxa)
            // so islands never contain all-gap columns.
            let mut rendered_cols = 0usize;
            let mut aligned_rows: Vec<String> = (0..active_taxa.len())
                .map(|_| String::with_capacity(num_cols * step))
                .collect();
            let mut loc_to_active = vec![usize::MAX; m];
            for (ai, &loc) in active_taxa.iter().enumerate() {
                loc_to_active[loc] = ai;
            }
            let mut blk_seg_start: Vec<Option<(usize, usize)>> = vec![None; active_taxa.len()];
            for blk in run_blocks {
                if spec.drop_private_cols && !is_qualifying(blk) {
                    continue;
                }
                blk_seg_start.fill(None);
                let mut any_active = false;
                for seg in &blk.segments {
                    if seg.local_seq_idx < m {
                        let ai = loc_to_active[seg.local_seq_idx];
                        if ai != usize::MAX {
                            blk_seg_start[ai] = Some((seg.seq_id, seg.start_pos));
                            any_active = true;
                        }
                    }
                }
                if !any_active {
                    continue;
                }
                rendered_cols += blk.col_len;
                for off in 0..blk.col_len {
                    for ai in 0..active_taxa.len() {
                        if let Some((sid, st)) = blk_seg_start[ai] {
                            let s = &seqs_by_id[&sid].raw_seq;
                            let a = (st + off) * step;
                            if let Some(tok) = s.get(a..a + step) {
                                aligned_rows[ai].push_str(tok);
                            } else {
                                aligned_rows[ai].push_str(miss_tok);
                            }
                        } else {
                            aligned_rows[ai].push_str(gap_tok);
                        }
                    }
                }
            }
            let num_cols = rendered_cols;

            let mut taxa_spans = Vec::with_capacity(active_taxa.len());
            for (ai, &loc) in active_taxa.iter().enumerate() {
                let sid = comp.seq_ids[loc];
                let aseq = seqs_by_id[&sid];
                let tok_lo = min_tok[loc];
                let tok_hi = max_tok[loc];
                let aligned_seq = std::mem::take(&mut aligned_rows[ai]);
                let unaligned_seq = if spec.drop_private_cols {
                    aligned_seq.replace('-', "")
                } else {
                    aseq.raw_seq
                        .get((tok_lo * step)..(tok_hi * step))
                        .unwrap_or("")
                        .to_string()
                };
                let abs_tok_lo = aseq.orig_offset + tok_lo;
                let abs_tok_hi = aseq.orig_offset + tok_hi;
                taxa_spans.push(IslandTaxonSpan {
                    seq_name: aseq.name.clone(),
                    token_start_1based: abs_tok_lo + 1,
                    token_end_1based: abs_tok_hi,
                    char_start_0based: abs_tok_lo * step,
                    char_end_0based: abs_tok_hi * step,
                    aligned_seq,
                    unaligned_seq,
                });
            }

            let owner_label = node_labels
                .get(&owner_node_id)
                .map(|s| (*s).to_string())
                .unwrap_or_else(|| format!("N{owner_node_id}"));

            let island_id = islands.len();
            islands.push(AlignableIsland {
                island_id,
                comp_id: comp.comp_id,
                scale,
                owner_node_id,
                owner_label,
                col_start,
                col_end,
                num_cols,
                num_alignable_cols,
                num_taxa: taxa_spans.len(),
                mean_fine_posterior,
                mean_coding_posterior,
                taxa: taxa_spans,
            });
        }
    }

    islands
}

pub fn write_islands_tsv_str(islands: &[AlignableIsland]) -> String {
    let mut out = String::from(
        "island_id\tcomp_id\tscale\towner_clade\tcol_start\tcol_end\tnum_cols\talignable_cols\tnum_taxa\tmean_p_core\tmean_p_cod\tspans_1based\n",
    );
    for isl in islands {
        let spans: Vec<String> = isl
            .taxa
            .iter()
            .map(|t| {
                format!(
                    "{}:{}-{}",
                    t.seq_name,
                    t.char_start_0based + 1,
                    t.char_end_0based
                )
            })
            .collect();
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\n",
            isl.island_id,
            isl.comp_id,
            scale_to_str(isl.scale),
            isl.owner_label,
            isl.col_start,
            isl.col_end,
            isl.num_cols,
            isl.num_alignable_cols,
            isl.num_taxa,
            isl.mean_fine_posterior,
            isl.mean_coding_posterior,
            spans.join(";"),
        ));
    }
    out
}

pub fn write_islands_bed_str(islands: &[AlignableIsland]) -> String {
    let mut out = String::new();
    for isl in islands {
        let score = (isl.mean_fine_posterior.clamp(0.0, 1.0) * 1000.0).round() as usize;
        let name = format!(
            "island_{:03}_comp{}_{}_{}",
            isl.island_id,
            isl.comp_id,
            scale_to_str(isl.scale),
            isl.owner_label
        );
        for t in &isl.taxa {
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t+\n",
                t.seq_name, t.char_start_0based, t.char_end_0based, name, score
            ));
        }
    }
    out
}

pub fn write_single_island_fasta_str(island: &AlignableIsland) -> String {
    let mut out = String::new();
    let sc = scale_to_str(island.scale);
    for t in &island.taxa {
        out.push_str(&format!(
            ">{} island={} comp={} scale={} clade={} pos={}..{} cols={}..{} p_core={:.4}\n{}\n",
            t.seq_name,
            island.island_id,
            island.comp_id,
            sc,
            island.owner_label,
            t.char_start_0based + 1,
            t.char_end_0based,
            island.col_start,
            island.col_end,
            island.mean_fine_posterior,
            t.aligned_seq,
        ));
    }
    out
}

pub fn write_islands_fasta_str(islands: &[AlignableIsland]) -> String {
    let mut out = String::new();
    for isl in islands {
        out.push_str(&write_single_island_fasta_str(isl));
    }
    out
}
