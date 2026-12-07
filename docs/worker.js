// SQUINT // Dedicated Rust WebAssembly Worker (Off-Main-Thread MDL Sequence Homology Engine)
import init, { WasmSquint } from './pkg/squint.js';

let engine = null;
let initPromise = null;

async function ensureInitialized() {
  if (engine) return;
  if (!initPromise) {
    initPromise = (async () => {
      await init();
      engine = new WasmSquint();
    })().catch((err) => {
      initPromise = null;
      throw err;
    });
  }
  await initPromise;
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  const { id, type } = msg;
  try {
    if (type === 'init') {
      await ensureInitialized();
      self.postMessage({ id, type: 'ready' });
      return;
    }

    await ensureInitialized();

    if (type === 'inspect_stage0') {
      const t0 = performance.now();
      const gcode = String(msg.gcode || 'auto').trim() || 'auto';
      let jsonStr;
      if (gcode !== 'auto') {
        if (typeof engine.inspect_stage0_with_gcode !== 'function') {
          throw new Error('WASM bundle (docs/pkg/) is outdated: inspect_stage0_with_gcode is not exported. Rebuild with wasm-pack.');
        }
        jsonStr = engine.inspect_stage0_with_gcode(
          String(msg.inputText || ''),
          String(msg.mode || 'auto'),
          Boolean(msg.deduplicate),
          gcode
        );
      } else {
        jsonStr = engine.inspect_stage0(
          String(msg.inputText || ''),
          String(msg.mode || 'auto'),
          Boolean(msg.deduplicate)
        );
      }
      const wallMs = performance.now() - t0;
      self.postMessage({ id, type: 'stage0_result', jsonStr, wallMs });
      return;
    }

    if (type === 'align_cohort') {
      const t0 = performance.now();
      const gcode = String(msg.gcode || 'auto').trim() || 'auto';
      let jsonStr;
      if (gcode !== 'auto') {
        if (typeof engine.align_cohort_with_gcode !== 'function') {
          throw new Error('WASM bundle (docs/pkg/) is outdated: align_cohort_with_gcode is not exported. Rebuild with wasm-pack.');
        }
        jsonStr = engine.align_cohort_with_gcode(
          String(msg.inputText || ''),
          String(msg.mode || 'auto'),
          Boolean(msg.evalRef),
          Boolean(msg.deduplicate),
          gcode
        );
      } else if (msg.deduplicate) {
        if (typeof engine.align_cohort_with_options !== 'function') {
          throw new Error('WASM bundle (docs/pkg/) is outdated: align_cohort_with_options is not exported. Rebuild with wasm-pack.');
        }
        jsonStr = engine.align_cohort_with_options(
          String(msg.inputText || ''),
          String(msg.mode || 'auto'),
          Boolean(msg.evalRef),
          true
        );
      } else {
        jsonStr = engine.align_cohort(
          String(msg.inputText || ''),
          String(msg.mode || 'auto'),
          Boolean(msg.evalRef)
        );
      }
      const wallMs = performance.now() - t0;
      self.postMessage({ id, type: 'align_result', jsonStr, wallMs });
      return;
    }

    if (type === 'clear_cache') {
      if (engine) {
        try {
          if (typeof engine.clear_cache === 'function') {
            engine.clear_cache();
          }
          engine.free();
        } catch (_e) {}
        engine = new WasmSquint();
      }
      self.postMessage({ id, type: 'cleared' });
      return;
    }

    if (type === 'load_hnex') {
      const t0 = performance.now();
      const jsonStr = engine.load_hnex(String(msg.hnexText || ''));
      const wallMs = performance.now() - t0;
      self.postMessage({ id, type: 'align_result', jsonStr, wallMs });
      return;
    }

    if (type === 'export_hnex') {
      const text = engine.export_cached_hnex();
      self.postMessage({ id, type: 'export_hnex_result', text });
      return;
    }

    if (type === 'export_fasta') {
      const text = engine.export_cached_fasta(Boolean(msg.distinguishHorizon));
      self.postMessage({ id, type: 'export_fasta_result', text });
      return;
    }

    if (type === 'subset_cached') {
      const t0 = performance.now();
      const jsonStr = engine.subset_cached(
        Number(msg.compId ?? -1),
        String(msg.clade || ''),
        String(msg.taxaCsv || ''),
        String(msg.regionStr || ''),
        Boolean(msg.globalCoreOnly)
      );
      const wallMs = performance.now() - t0;
      self.postMessage({ id, type: 'subset_result', jsonStr, wallMs });
      return;
    }

    if (type === 'reconstruct_ancestors') {
      const t0 = performance.now();
      const fixedTree = String(msg.fixedTreeNewick || '').trim();
      let jsonStr;
      if (fixedTree) {
        if (typeof engine.reconstruct_ancestors_with_tree !== 'function') {
          throw new Error('WASM bundle (docs/pkg/) is outdated: reconstruct_ancestors_with_tree is not exported. Rebuild with wasm-pack.');
        }
        jsonStr = engine.reconstruct_ancestors_with_tree(
          Number(msg.compId ?? -1),
          msg.optimizeBranchLengths !== false,
          fixedTree
        );
      } else {
        jsonStr = engine.reconstruct_ancestors_cached(
          Number(msg.compId ?? -1),
          msg.optimizeBranchLengths !== false
        );
      }
      const wallMs = performance.now() - t0;
      self.postMessage({ id, type: 'ancestors_result', jsonStr, wallMs });
      return;
    }

    if (type === 'extract_islands') {
      const t0 = performance.now();
      if (typeof engine.extract_islands_cached !== 'function') {
        throw new Error('WASM bundle (docs/pkg/) is outdated: extract_islands_cached is not exported. Rebuild with wasm-pack.');
      }
      const jsonStr = engine.extract_islands_cached(
        Number(msg.compId ?? -1),
        Boolean(msg.globalCoreOnly),
        Number(msg.minCols ?? 1),
        Number(msg.minTaxa ?? 2),
        Number(msg.minPcore ?? 0.0),
        Number(msg.maxGapCols ?? 0)
      );
      const wallMs = performance.now() - t0;
      self.postMessage({ id, type: 'islands_result', jsonStr, wallMs });
      return;
    }

    throw new Error(`Unknown worker command: ${type}`);
  } catch (err) {
    const errMsg = (err && err.message) ? err.message : String(err);
    // Recover cleanly if a WASM trap/panic poisoned the wasm-bindgen instance borrow state.
    const isTrap = (err instanceof WebAssembly.RuntimeError) || /recursive use of an object|unreachable/i.test(errMsg);
    if (isTrap) {
      engine = null;
      initPromise = null;
    }
    self.postMessage({ id, type: 'error', error: errMsg, wasmTrap: isTrap });
  }
};
