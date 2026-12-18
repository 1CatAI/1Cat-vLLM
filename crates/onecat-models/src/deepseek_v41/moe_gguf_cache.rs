// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GGUF: a device slot cache over the routed experts of a layer
// whose cold experts were offloaded to device-mapped pinned host memory.
//
// Every expert of a layer is either in a device slot (the hot experts where the load put them,
// plus spare slots sized from the VRAM left after the load) or at a position of the layer's host
// run. Before a decode-sized pass, `onecat_moe_gguf_expert_cache_step` gives each routed expert
// at a host position the least recently used slot the pass does not route to and swaps the
// bytes (the slot's previous expert goes back to that position), so a host expert crosses PCIe
// once per step instead of once per token slot, and stays for the next steps while it is used.
// The kernels then read every expert through the same per-expert tables as before. All state is
// in device memory; the step is two fixed-size launches, captured in the decode graphs as is.
// V1's design (`SharedOriginalExpertCache`) swaps the same way: cold experts stored once, a
// routed miss exchanged with an LRU resident in place. Here each rank's host run holds only its
// own slices, so the ranks need no coordination.

use std::sync::{Arc, Weak};
use std::time::Duration;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, MappedHostArena, OnecatMoeGgufExpertCacheDesc,
    OnecatStream, Session, device_query,
};
use onecat_weights::ExpertColdBlock;
use tracing::{info, warn};

use super::types::DeepseekV41Layer;

/// Swaps one pass may make; routed experts beyond it are read in place.
pub(super) const CACHE_MAX_SWAPS: usize = 64;
const ALIGN: u64 = 256;
const MAX_EXPERTS: usize = 1024;
const MAX_SLOTS: usize = 2048;
const STATS_PERIOD: Duration = Duration::from_secs(30);

/// Where a layer's experts were put by the load: per-expert W13 / W2 bases and the host runs.
pub(super) struct ExpertHomes {
    pub(super) w13: Vec<u64>,
    pub(super) w2: Vec<u64>,
    pub(super) cold: (ExpertColdBlock, ExpertColdBlock),
}

/// The slot / position bookkeeping of one layer, laid out for the kernel (`ops_moe.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CacheLayout {
    pub(super) state: Vec<i32>,
    pub(super) addrs: Vec<u64>,
    pub(super) num_slots: usize,
    pub(super) num_host: usize,
    /// Bytes of one expert's W13 / W2 slice.
    pub(super) bytes: (u64, u64),
}

/// Bytes of one spare slot (W13, then W2 at the next 256-byte boundary).
pub(super) fn slot_bytes(bytes: (u64, u64)) -> u64 {
    (bytes.0.div_ceil(ALIGN) * ALIGN + bytes.1).div_ceil(ALIGN) * ALIGN
}

/// The bytes of one expert's W13 / W2 slice: the host runs hold whole experts in id order.
pub(super) fn expert_bytes(homes: &ExpertHomes) -> Result<(u64, u64)> {
    let (c13, c2) = homes.cold;
    let cold = homes
        .w13
        .iter()
        .filter(|&&a| a.wrapping_sub(c13.device_addr) < c13.bytes)
        .count() as u64;
    if cold == 0 || !c13.bytes.is_multiple_of(cold) || !c2.bytes.is_multiple_of(cold) {
        bail!(
            "expert cache: host runs of {} / {} B do not hold {cold} experts",
            c13.bytes,
            c2.bytes
        );
    }
    Ok((c13.bytes / cold, c2.bytes / cold))
}

/// Slots: the device experts in id order, then `spare` empty slots at `spare_base`; host
/// positions: the host runs in order. Every expert's W13 and W2 must agree on its home.
pub(super) fn cache_layout(
    homes: &ExpertHomes,
    spare: usize,
    spare_base: u64,
) -> Result<CacheLayout> {
    let e_n = homes.w13.len();
    let bytes = expert_bytes(homes)?;
    let (c13, c2) = homes.cold;
    let num_host = (c13.bytes / bytes.0) as usize;
    let mut where_ = vec![0i32; e_n];
    let (mut slot13, mut slot2, mut owner) = (Vec::new(), Vec::new(), Vec::new());
    for (e, slot) in where_.iter_mut().enumerate() {
        let (a13, a2) = (homes.w13[e], homes.w2[e]);
        let off13 = a13.wrapping_sub(c13.device_addr);
        if off13 < c13.bytes {
            let p = off13 / bytes.0;
            if off13 % bytes.0 != 0 || a2 != c2.device_addr + p * bytes.1 {
                bail!("expert cache: expert {e}'s W13 and W2 host homes do not match");
            }
            *slot = -(p as i32) - 1;
        } else {
            if a2.wrapping_sub(c2.device_addr) < c2.bytes {
                bail!("expert cache: expert {e} is on the device for W13 only");
            }
            *slot = slot13.len() as i32;
            slot13.push(a13);
            slot2.push(a2);
            owner.push(e as i32);
        }
    }
    let w2_off = bytes.0.div_ceil(ALIGN) * ALIGN;
    for k in 0..spare as u64 {
        let base = spare_base + k * slot_bytes(bytes);
        slot13.push(base);
        slot2.push(base + w2_off);
        owner.push(-1);
    }
    let num_slots = slot13.len();
    let mut state = where_;
    state.extend_from_slice(&owner);
    state.extend(std::iter::repeat_n(0, num_slots + 1));
    let mut addrs = slot13;
    addrs.extend_from_slice(&slot2);
    addrs.extend((0..num_host as u64).map(|p| c13.device_addr + p * bytes.0));
    addrs.extend((0..num_host as u64).map(|p| c2.device_addr + p * bytes.1));
    addrs.extend([0u64; 4]);
    Ok(CacheLayout {
        state,
        addrs,
        num_slots,
        num_host,
        bytes,
    })
}

/// Spare slots per layer: the VRAM free beyond `headroom` and the KV kept free, spread over the
/// layers (`per_layer`: one spare slot of every layer), at most `cap` (no more than host experts).
pub(super) fn spare_slots(
    free: u64,
    headroom: u64,
    min_kv: u64,
    per_layer: u64,
    cap: usize,
) -> usize {
    if per_layer == 0 {
        return 0;
    }
    let room = free.saturating_sub(headroom).saturating_sub(min_kv);
    ((room / per_layer) as usize).min(cap)
}

/// What a rank's layer caches share: the swap job list, the spare slot bank and the counters
/// mirrored to host memory (4 per layer).
pub(super) struct CacheShared {
    jobs: DeviceBuffer,
    bank: Option<DeviceBuffer>,
    stats: MappedHostArena,
}

impl CacheShared {
    pub(super) fn new(
        sess: &Session,
        bank: Option<DeviceBuffer>,
        layers: usize,
        stream: OnecatStream,
    ) -> Result<Arc<Self>> {
        let stats = MappedHostArena::new(layers.max(1) * 32)?;
        stats.host_ptr(0).write_bytes(0, layers.max(1) * 32);
        Ok(Arc::new(Self {
            jobs: sess.alloc_zeroed((1 + 2 * CACHE_MAX_SWAPS) * 4, stream)?,
            bank,
            stats,
        }))
    }

    /// Device address of the spare slot bank (0: none).
    pub(super) fn bank_base(&self) -> u64 {
        self.bank
            .as_ref()
            .map_or(0, |b| DevicePtr::from_buf(b).as_u64())
    }

    /// Counters of layer `l`: hits, misses, swaps, read in place.
    pub(super) fn stats(&self, l: usize) -> [u64; 4] {
        let s: &[u64] = self.stats.host_ptr(l * 32).read_slice(4);
        [s[0], s[1], s[2], s[3]]
    }
}

/// One layer's slot cache.
pub(super) struct ExpertSlotCache {
    state: DeviceBuffer,
    addrs: DeviceBuffer,
    shared: Arc<CacheShared>,
    stats_off: usize,
    num_experts: usize,
    num_slots: usize,
    num_host: usize,
    bytes: (u64, u64),
}

impl ExpertSlotCache {
    /// Uploads `lay` (state and addresses) as layer `layer_index` of `shared`.
    pub(super) fn upload(
        sess: &Session,
        lay: &CacheLayout,
        shared: &Arc<CacheShared>,
        layer_index: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let state = sess.alloc_buffer(lay.state.len() * 4)?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&state), &lay.state, stream)?;
        let addrs = sess.alloc_buffer(lay.addrs.len() * 8)?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&addrs), &lay.addrs, stream)?;
        Ok(Self {
            state,
            addrs,
            shared: Arc::clone(shared),
            stats_off: layer_index * 32,
            num_experts: lay.state.len() - 2 * lay.num_slots - 1,
            num_slots: lay.num_slots,
            num_host: lay.num_host,
            bytes: lay.bytes,
        })
    }

    /// Brings the experts routed by `ids[..routes]` into device slots (up to `CACHE_MAX_SWAPS`)
    /// and points `tables` at every expert's home.
    pub(super) fn step(
        &self,
        sess: &Session,
        tables: (&DeviceBuffer, &DeviceBuffer),
        ids: DevicePtr,
        routes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = |v: usize| i32::try_from(v);
        let desc = OnecatMoeGgufExpertCacheDesc {
            expert_ids: ids.as_typed_ptr::<i32>(),
            w13_table: DeviceMutPtr::from_buf(tables.0).as_typed_mut_ptr::<u64>(),
            w2_table: DeviceMutPtr::from_buf(tables.1).as_typed_mut_ptr::<u64>(),
            state: DeviceMutPtr::from_buf(&self.state).as_typed_mut_ptr::<i32>(),
            addrs: DeviceMutPtr::from_buf(&self.addrs).as_typed_mut_ptr::<u64>(),
            jobs: DeviceMutPtr::from_buf(&self.shared.jobs).as_typed_mut_ptr::<i32>(),
            host_stats: self.shared.stats.device_ptr(self.stats_off).as_u64() as usize as *mut u64,
            w13_expert_bytes: self.bytes.0,
            w2_expert_bytes: self.bytes.1,
            num_routes: n(routes)?,
            num_experts: n(self.num_experts)?,
            num_slots: n(self.num_slots)?,
            num_host: n(self.num_host)?,
            max_swaps: n(CACHE_MAX_SWAPS.min(self.num_slots))?,
        };
        ops_moe::moe_gguf_expert_cache_step(sess, &desc, stream)
    }
}

/// Gives every offloaded layer of `layers` a slot cache, its spare slots sized from the VRAM
/// free now beyond `headroom` and the KV the settings keep free (`--expert-cache-min-kv-gib`).
pub(super) fn attach_caches(
    sess: &Session,
    layers: &mut [DeepseekV41Layer],
    headroom: u64,
    rank: usize,
    stream: OnecatStream,
) -> Result<()> {
    let mut plans = Vec::new();
    for (i, layer) in layers.iter().enumerate() {
        let Some(t) = layer.moe.gguf.as_ref().and_then(|g| g.tables.as_ref()) else {
            continue;
        };
        let Some(homes) = t.homes.as_ref() else {
            continue;
        };
        let bytes = expert_bytes(homes)?;
        let host = (homes.cold.0.bytes / bytes.0) as usize;
        plans.push((i, bytes, host, homes.w13.len()));
    }
    if plans.is_empty() {
        return Ok(());
    }
    let Some(min_kv) = onecat_plan::expert_cache_min_kv_from_env()? else {
        return Ok(());
    };
    let per_layer: u64 = plans.iter().map(|p| slot_bytes(p.1)).sum();
    let cap = plans.iter().map(|p| p.2).min().unwrap_or(0);
    let free = device_query(sess.device_id())?.free_vram_bytes;
    let mut spare = spare_slots(free, headroom, min_kv, per_layer, cap);
    let max_resident = plans.iter().map(|p| p.3 - p.2).max().unwrap_or(0);
    let max_experts = plans.iter().map(|p| p.3).max().unwrap_or(0);
    if max_experts > MAX_EXPERTS || max_resident > MAX_SLOTS {
        warn!(
            rank,
            max_experts, "expert slot cache: layer too large, experts read in place"
        );
        return Ok(());
    }
    spare = spare.min(MAX_SLOTS - max_resident);
    let bank = (spare > 0)
        .then(|| sess.alloc_buffer((spare as u64 * per_layer) as usize))
        .transpose()?;
    let shared = CacheShared::new(sess, bank, layers.len(), stream)?;
    let mut base = shared.bank_base();
    for &(i, bytes, _, _) in &plans {
        let Some(t) = layers[i].moe.gguf.as_mut().and_then(|g| g.tables.as_mut()) else {
            continue;
        };
        let Some(homes) = t.homes.as_ref() else {
            continue;
        };
        let lay = cache_layout(homes, spare, base)?;
        base += spare as u64 * slot_bytes(bytes);
        t.cache = Some(ExpertSlotCache::upload(sess, &lay, &shared, i, stream)?);
    }
    onecat_ops::stream_sync(stream)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    info!(
        rank,
        layers = plans.len(),
        spare_slots = spare,
        device_experts = plans[0].3 - plans[0].2 + spare,
        experts = plans[0].3,
        bank_gib = format_args!("{:.2}", gib(spare as u64 * per_layer)),
        kv_room_gib = format_args!(
            "{:.2}",
            gib(free.saturating_sub(headroom + spare as u64 * per_layer))
        ),
        "expert slot cache: routed experts swapped into device slots per decode step"
    );
    if rank == 0 {
        report_stats(Arc::downgrade(&shared), layers.len());
    }
    Ok(())
}

/// Logs the summed counters of rank 0's layers every `STATS_PERIOD` while they change; stops
/// with the rank.
fn report_stats(shared: Weak<CacheShared>, layers: usize) {
    let spawned = std::thread::Builder::new()
        .name("expert-cache-stats".into())
        .spawn(move || {
            let mut last = [0u64; 4];
            loop {
                std::thread::sleep(STATS_PERIOD);
                let Some(shared) = shared.upgrade() else {
                    return;
                };
                let mut now = [0u64; 4];
                for l in 0..layers {
                    for (v, x) in now.iter_mut().zip(shared.stats(l)) {
                        *v += x;
                    }
                }
                drop(shared);
                let d: Vec<u64> = now
                    .iter()
                    .zip(&last)
                    .map(|(a, b)| a.wrapping_sub(*b))
                    .collect();
                last = now;
                let routed = d[0] + d[1];
                if routed == 0 {
                    continue;
                }
                info!(
                    routed,
                    hit_pct = format_args!("{:.1}", 100.0 * d[0] as f64 / routed as f64),
                    swapped = d[2],
                    read_in_place = d[3],
                    total_hit_pct = format_args!(
                        "{:.1}",
                        100.0 * now[0] as f64 / (now[0] + now[1]).max(1) as f64
                    ),
                    "expert slot cache (rank 0, routed experts per pass, last 30 s)"
                );
            }
        });
    if let Err(e) = spawned {
        warn!(error = %e, "expert slot cache: no stats thread");
    }
}

#[cfg(test)]
#[path = "moe_gguf_cache_tests.rs"]
mod tests;
