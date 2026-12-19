// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GGUF routed experts partly in host memory (expert offload).
//
// The load leaves each layer's cold experts in device-mapped pinned host memory and gives every
// expert an address (device bank or mapped host). The GGUF MoE kernels take a per-layer table of
// those addresses, so a small pass (decode) reads cold weights in place over PCIe. A large pass
// (prefill) would read a cold expert once per routed slot, so from `GGUF_STAGE_MIN_TOKENS` tokens
// the layer's cold experts are first copied into a device staging buffer (one PCIe read each)
// and a second table points there. Two buffers serve alternate layers: while a layer computes, a
// copy stream stages the next layer's experts. Every address is fixed at load: no allocation, no
// host sync.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, Session, Stream};
use onecat_weights::{ExpertColdBlock, WeightArena};

use super::moe_gguf_cache::ExpertHomes;
use super::types::GgufExpertTables;

/// Tokens from which a pass stages the layer's cold experts instead of reading them per slot:
/// 384 experts / top-6 = 64 tokens route about as many slots as the layer has experts.
pub(super) const GGUF_STAGE_MIN_TOKENS: usize = 64;
const ALIGN: u64 = 256;

/// A layer's cold experts and where a large pass copies them.
pub(super) struct ColdStaging {
    /// `[E]` tables with the cold experts pointing into the staging buffer.
    pub(super) w13_table: DeviceBuffer,
    pub(super) w2_table: DeviceBuffer,
    w13: (ExpertColdBlock, u64),
    w2: (ExpertColdBlock, u64),
    pipe: Arc<StagePipe>,
    layer: usize,
}

impl ColdStaging {
    /// Tables for staging layer `layer` of `pipe` (W13 first, W2 256-byte aligned after).
    pub(super) fn new(
        sess: &Session,
        tables: (&[u64], &[u64]),
        pipe: &Arc<StagePipe>,
        layer: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let Some((w13, w2)) = pipe.run(layer) else {
            bail!("layer {layer} has no GGUF experts to stage");
        };
        let t13 = staged_table(tables.0, w13.0, w13.1);
        let t2 = staged_table(tables.1, w2.0, w2.1);
        let (w13_table, w2_table) = upload_tables(sess, &t13, &t2, stream)?;
        Ok(Self {
            w13_table,
            w2_table,
            w13,
            w2,
            pipe: Arc::clone(pipe),
            layer,
        })
    }

    /// Points the staged tables at `live` with every host-resident expert moved into the staging
    /// buffer (a slot cache moves experts between slots and host positions at run time).
    pub(super) fn rebase(
        &self,
        live: (&DeviceBuffer, &DeviceBuffer),
        stream: OnecatStream,
    ) -> Result<()> {
        for (src, dst, (cold, to)) in [
            (live.0, &self.w13_table, self.w13),
            (live.1, &self.w2_table, self.w2),
        ] {
            ops_moe::moe_gguf_expert_table_rebase(
                DevicePtr::from_buf(src),
                DeviceMutPtr::from_buf(dst),
                src.len() / 8,
                (cold.device_addr, cold.bytes, to),
                stream,
            )?;
        }
        Ok(())
    }

    /// Has the layer's cold experts in its staging buffer before `stream` goes on (staged ahead
    /// on the copy stream, else copied now), and starts staging the next layer's.
    pub(super) fn copy_in(&self, stream: OnecatStream) -> Result<()> {
        self.pipe.stage(self.layer, stream)
    }
}

/// One layer's cold runs and where they are staged: ((W13 run, dst), (W2 run, dst)).
pub(super) type StagedRuns = ((ExpertColdBlock, u64), (ExpertColdBlock, u64));

/// The stage's two staging buffers (even layers use the first) and the copy stream that fills
/// the next layer's buffer while a layer computes.
pub(super) struct StagePipe {
    bufs: [DeviceBuffer; 2],
    first: usize,
    runs: Vec<Option<(ExpertColdBlock, ExpertColdBlock)>>,
    copy: Mutex<CopyState>,
}

struct CopyState {
    stream: Stream,
    issued: Event,
    staged: Event,
    /// Layer whose experts were queued on `stream` and not yet waited for.
    pending: Option<usize>,
}

impl StagePipe {
    /// Buffers for the cold runs of layers `first..first + runs.len()`; `None` when no layer has any.
    pub(super) fn new(
        sess: &Session,
        first: usize,
        runs: Vec<Option<(ExpertColdBlock, ExpertColdBlock)>>,
    ) -> Result<Option<Arc<Self>>> {
        let need = runs
            .iter()
            .flatten()
            .map(|(a, b)| staging_bytes(a.bytes, b.bytes))
            .fold(0, u64::max);
        if need == 0 {
            return Ok(None);
        }
        let bufs = [
            sess.alloc_buffer(need as usize)?,
            sess.alloc_buffer(need as usize)?,
        ];
        let copy = CopyState {
            stream: Stream::new(sess, false)?,
            issued: Event::new(sess, false)?,
            staged: Event::new(sess, false)?,
            pending: None,
        };
        Ok(Some(Arc::new(Self {
            bufs,
            first,
            runs,
            copy: Mutex::new(copy),
        })))
    }

    pub(super) fn run(&self, layer: usize) -> Option<StagedRuns> {
        let i = layer.checked_sub(self.first)?;
        let (w13, w2) = (*self.runs.get(i)?)?;
        let dst13 = DevicePtr::from_buf(&self.bufs[i % 2]).as_u64();
        Some((
            (w13, dst13),
            (w2, dst13 + w13.bytes.div_ceil(ALIGN) * ALIGN),
        ))
    }

    /// Stages `layer` for `stream` (see `ColdStaging::copy_in`).
    pub(super) fn stage(&self, layer: usize, stream: OnecatStream) -> Result<()> {
        let Some(runs) = self.run(layer) else {
            bail!("layer {layer} has no GGUF experts to stage");
        };
        let mut st = self
            .copy
            .lock()
            .map_err(|_| anyhow::anyhow!("GGUF expert staging lock poisoned"))?;
        // A copy still queued may write the buffer this layer uses: wait for it either way.
        let ahead = st.pending.take();
        if ahead.is_some() {
            ops_mem::stream_wait_event(stream, &st.staged)?;
        }
        if ahead != Some(layer) {
            copy_runs(runs, stream)?;
        }
        // The next layer's buffer was last read by the previous layer, already queued on `stream`.
        if let Some(next) = self.run(layer + 1) {
            ops_mem::event_record(&st.issued, stream)?;
            st.stream.wait_event(&st.issued)?;
            copy_runs(next, st.stream.raw())?;
            ops_mem::event_record(&st.staged, st.stream.raw())?;
            st.pending = Some(layer + 1);
        }
        Ok(())
    }

    /// Makes `stream` wait for a copy still queued (host runs are about to change).
    pub(super) fn settle(&self, stream: OnecatStream) -> Result<()> {
        let mut st = self
            .copy
            .lock()
            .map_err(|_| anyhow::anyhow!("GGUF expert staging lock poisoned"))?;
        if st.pending.take().is_some() {
            ops_mem::stream_wait_event(stream, &st.staged)?;
        }
        Ok(())
    }
}

fn copy_runs(runs: StagedRuns, stream: OnecatStream) -> Result<()> {
    for (cold, dst) in [runs.0, runs.1] {
        ops_mem::memcpy_h2d_ptr_async(
            DeviceMutPtr::from_raw_u64(dst),
            DevicePtr::from_raw_u64(cold.host_addr),
            cold.bytes as usize,
            stream,
        )?;
    }
    Ok(())
}

/// Bytes a staging buffer needs for one layer's W13 and W2 cold experts.
pub(super) fn staging_bytes(w13: u64, w2: u64) -> u64 {
    w13.div_ceil(ALIGN) * ALIGN + w2
}

/// `table` with every address inside `cold` moved to the same offset from `dst`.
pub(super) fn staged_table(table: &[u64], cold: ExpertColdBlock, dst: u64) -> Vec<u64> {
    let end = cold.device_addr + cold.bytes;
    table
        .iter()
        .map(|&a| {
            if (cold.device_addr..end).contains(&a) {
                dst + (a - cold.device_addr)
            } else {
                a
            }
        })
        .collect()
}

/// Uploads one layer's per-expert W13 / W2 address tables (fixed for the engine's lifetime).
pub(super) fn upload_tables(
    sess: &Session,
    w13: &[u64],
    w2: &[u64],
    stream: OnecatStream,
) -> Result<(DeviceBuffer, DeviceBuffer)> {
    if w13.len() != w2.len() || w13.is_empty() {
        bail!(
            "GGUF expert tables of {} / {} experts do not match",
            w13.len(),
            w2.len()
        );
    }
    let up = |t: &[u64]| -> Result<DeviceBuffer> {
        let buf = sess.alloc_buffer(t.len() * 8)?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), t, stream)?;
        Ok(buf)
    };
    let tables = (up(w13)?, up(w2)?);
    onecat_ops::stream_sync(stream)?;
    Ok(tables)
}

fn expert_names(layer: usize) -> (String, String) {
    (
        format!("layers.{layer}.ffn.experts.w13.weight"),
        format!("layers.{layer}.ffn.experts.w2.weight"),
    )
}

/// The stage's staging buffers, sized for the layer with the most cold bytes; `None` when
/// nothing was offloaded.
pub(super) fn alloc_cold_staging(
    sess: &Session,
    arena: &WeightArena,
    layers: Range<usize>,
) -> Result<Option<Arc<StagePipe>>> {
    let first = layers.start;
    let runs = layers
        .map(|l| {
            let (n13, n2) = expert_names(l);
            arena
                .expert_cold_block(&n13)
                .zip(arena.expert_cold_block(&n2))
        })
        .collect();
    StagePipe::new(sess, first, runs)
}

/// The expert tables of a layer whose experts were partly offloaded, else `None`.
pub(super) fn offload_tables(
    sess: &Session,
    arena: &WeightArena,
    names: (&str, &str),
    staging: Option<(&Arc<StagePipe>, usize)>,
    stream: OnecatStream,
) -> Result<Option<GgufExpertTables>> {
    let (t13, t2) = match (arena.expert_table(names.0), arena.expert_table(names.1)) {
        (None, None) => return Ok(None),
        (Some(a), Some(b)) => (a, b),
        _ => bail!(
            "'{}' / '{}': experts offloaded for one projection only",
            names.0,
            names.1
        ),
    };
    let (w13, w2) = upload_tables(sess, t13, t2, stream)?;
    let cold = arena
        .expert_cold_block(names.0)
        .zip(arena.expert_cold_block(names.1));
    let staged = match (cold, staging) {
        (Some(_), Some((pipe, layer))) => {
            Some(ColdStaging::new(sess, (t13, t2), pipe, layer, stream)?)
        }
        _ => None,
    };
    let homes = cold.map(|cold| ExpertHomes {
        w13: t13.to_vec(),
        w2: t2.to_vec(),
        cold,
    });
    Ok(Some(GgufExpertTables {
        w13,
        w2,
        staged,
        homes,
        cache: None,
    }))
}

/// `[E]` table of expert bases for a kernel descriptor.
pub(super) fn table_ptr(t: &DeviceBuffer) -> *const *const c_void {
    DevicePtr::from_buf(t).as_typed_ptr::<*const c_void>()
}

/// The routed experts of a pass: `[routes]` I32 ids on the device.
pub(super) struct PassRoutes {
    pub(super) ids: DevicePtr,
    pub(super) routes: usize,
}

/// The W13 / W2 expert tables a pass of `tokens` tokens reads through: a large pass stages the
/// host experts first; a smaller one first swaps its routed host experts into device slots when
/// the layer has a slot cache. Null tables when every expert is in the device bank.
pub(super) fn pass_tables(
    sess: &Session,
    tables: Option<&GgufExpertTables>,
    tokens: usize,
    stage_min_tokens: usize,
    routes: PassRoutes,
    stream: OnecatStream,
) -> Result<(*const *const c_void, *const *const c_void)> {
    let Some(t) = tables else {
        return Ok((std::ptr::null(), std::ptr::null()));
    };
    match (&t.staged, &t.cache) {
        (Some(s), cache) if tokens >= stage_min_tokens => {
            s.copy_in(stream)?;
            if cache.is_some() {
                s.rebase((&t.w13, &t.w2), stream)?;
            }
            Ok((table_ptr(&s.w13_table), table_ptr(&s.w2_table)))
        }
        (staged, Some(c)) => {
            if let Some(s) = staged {
                s.pipe.settle(stream)?;
            }
            c.step(sess, (&t.w13, &t.w2), routes.ids, routes.routes, stream)?;
            Ok((table_ptr(&t.w13), table_ptr(&t.w2)))
        }
        _ => Ok((table_ptr(&t.w13), table_ptr(&t.w2))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_table_moves_only_the_cold_run() {
        let cold = ExpertColdBlock {
            host_addr: 0x7000_0000,
            device_addr: 0x9000_0000,
            bytes: 3 * 0x100,
        };
        let table = [0x1000, 0x9000_0000, 0x1100, 0x9000_0200, 0x9000_0100];
        let got = staged_table(&table, cold, 0x5000);
        assert_eq!(got, vec![0x1000, 0x5000, 0x1100, 0x5200, 0x5100]);
        assert_eq!(staging_bytes(0x101, 7), 0x200 + 7);
        assert_eq!(staging_bytes(0x100, 7), 0x100 + 7);
    }
}
