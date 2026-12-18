// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Streaming a rank file with its routed experts split: hot experts and every
// other tensor through the pinned ring into a smaller device arena, cold experts read straight
// into one device-mapped pinned host arena (placed on the GPU's NUMA node). Cold experts are
// never copied to the GPU.

use std::collections::HashMap;
use std::fs::File;
use std::time::Instant;

use anyhow::{Context, Result};
use onecat_ops::mapped::{MappedHostArena, gpu_numa_node, with_thread_numa_preferred};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, PinnedRing, Session, stream_sync};
use tracing::info;

use crate::expert_offload::{
    ExpertHome, ExpertOffloadConfig, load_routing_profile, offload_layout, plan_expert_offload,
};
use crate::format::{OnecwHeader, OnecwManifest};
use crate::loader::LoadOptions;
use crate::loader_io::{advise_sequential, pread_parallel};

/// Host bytes read per `pread` into the mapped arena (keeps reads interleaved with H2D).
const HOST_READ_CHUNK: usize = 64 * 1024 * 1024;

/// An offloaded tensor's cold experts: one contiguous run of the mapped host arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertColdBlock {
    /// Host address (source of a staging copy).
    pub host_addr: u64,
    /// Device-visible address of the same bytes (what the expert table points into).
    pub device_addr: u64,
    pub bytes: u64,
}

/// The host half of an offloaded load: the mapped arena and each expert's device-visible address.
pub(crate) struct OffloadedExperts {
    _host: MappedHostArena,
    host_bytes: u64,
    tables: HashMap<String, Vec<u64>>,
    cold: HashMap<String, ExpertColdBlock>,
}

impl OffloadedExperts {
    pub(crate) fn table(&self, name: &str) -> Option<&[u64]> {
        self.tables.get(name).map(Vec::as_slice)
    }

    pub(crate) fn cold_block(&self, name: &str) -> Option<ExpertColdBlock> {
        self.cold.get(name).copied()
    }

    pub(crate) fn host_bytes(&self) -> u64 {
        self.host_bytes
    }
}

pub(crate) struct OffloadedStream {
    pub(crate) arena: DeviceBuffer,
    pub(crate) offsets: HashMap<String, u64>,
    pub(crate) experts: OffloadedExperts,
}

/// Plans the split from `cfg`, allocates both arenas and streams the rank file into them.
pub(crate) fn stream_offloaded(
    sess: &Session,
    file: &File,
    header: &OnecwHeader,
    manifest: &OnecwManifest,
    cfg: &ExpertOffloadConfig,
    rank: usize,
    opts: &LoadOptions,
) -> Result<OffloadedStream> {
    let profile = cfg
        .profile
        .as_deref()
        .map(load_routing_profile)
        .transpose()?;
    let plan = plan_expert_offload(&manifest.tensors, cfg, profile.as_ref())?;
    let lay = offload_layout(manifest, header.data_bytes, &plan)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;

    let arena = sess
        .alloc_buffer(lay.device_bytes as usize)
        .with_context(|| {
            format!(
                "failed to allocate {:.2} GiB VRAM Weight Arena on rank {rank} (experts offloaded)",
                gib(lay.device_bytes)
            )
        })?;
    let node = gpu_numa_node(sess.device_id());
    let host = with_thread_numa_preferred(node, || MappedHostArena::new(lay.host_bytes as usize))
        .with_context(|| {
        format!(
            "failed to pin {:.2} GiB of host memory for offloaded experts on rank {rank}",
            gib(lay.host_bytes)
        )
    })?;

    let t_io = Instant::now();
    advise_sequential(file, header.data_offset, header.data_bytes);
    let chunk_bytes = opts.chunk_bytes.max(1024 * 1024);
    let ring = PinnedRing::new(sess, opts.ring_slots.max(2), chunk_bytes)?;
    let copy_stream = sess.copy_stream();
    let threads = opts.loader_threads.clamp(1, 32);
    for seg in &lay.segments {
        let mut done = 0u64;
        while done < seg.len {
            let file_off = header.data_offset + seg.file_off + done;
            match seg.dest {
                ExpertHome::Device(off) => {
                    let n = (seg.len - done).min(chunk_bytes as u64) as usize;
                    let (slot, host_ptr) = ring.acquire()?;
                    pread_parallel(file, host_ptr, file_off, n, threads)?;
                    let dst = DeviceMutPtr::from_buf_offset(&arena, (off + done) as usize);
                    ops_mem::pinned_ring_submit_h2d(&ring, slot, dst, n, copy_stream)?;
                    done += n as u64;
                }
                ExpertHome::Host(off) => {
                    let n = (seg.len - done).min(HOST_READ_CHUNK as u64) as usize;
                    let dst = host.host_ptr((off + done) as usize).as_u64() as usize as *mut u8;
                    pread_parallel(file, dst, file_off, n, threads)?;
                    done += n as u64;
                }
            }
        }
    }
    ring.sync_all()?;
    stream_sync(copy_stream)?;

    let mut tables = HashMap::with_capacity(lay.homes.len());
    for (name, homes) in &lay.homes {
        let t: Vec<u64> = homes
            .iter()
            .map(|h| match *h {
                ExpertHome::Device(o) => arena.offset_ptr(o as usize) as u64,
                ExpertHome::Host(o) => host.device_ptr(o as usize).as_u64(),
            })
            .collect();
        tables.insert(name.clone(), t);
    }
    let cold: HashMap<String, ExpertColdBlock> = lay
        .cold_spans
        .iter()
        .map(|(name, &(off, bytes))| {
            let block = ExpertColdBlock {
                host_addr: host.host_ptr(off as usize).as_u64(),
                device_addr: host.device_ptr(off as usize).as_u64(),
                bytes,
            };
            (name.clone(), block)
        })
        .collect();
    let cold_per_layer = plan
        .splits
        .values()
        .map(|s| s.cold.len())
        .max()
        .unwrap_or(0);
    let experts = plan
        .splits
        .values()
        .map(|s| s.num_experts)
        .max()
        .unwrap_or(0);
    info!(
        rank,
        cold = cold_per_layer,
        experts,
        tensors = plan.splits.len(),
        numa_node = node.unwrap_or(-1),
        device_gib = format_args!("{:.2}", gib(lay.device_bytes)),
        pack_arena_gib = format_args!("{:.2}", gib(manifest.arena_bytes)),
        host_gib = format_args!("{:.2}", gib(lay.host_bytes)),
        stream_s = format_args!("{:.2}", t_io.elapsed().as_secs_f64()),
        "routed experts offloaded to mapped host memory"
    );
    Ok(OffloadedStream {
        arena,
        offsets: lay.offsets,
        experts: OffloadedExperts {
            host_bytes: lay.host_bytes,
            _host: host,
            tables,
            cold,
        },
    })
}
