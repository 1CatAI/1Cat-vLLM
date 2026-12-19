// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Node-shared CPU Engram host (TP4 deduped async prefetch & DSpark5 history rollback).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, Weak};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DeviceBuffer, OnecatStream, PinnedBuf};
use onecat_plan::model_config::ModelSources;
use onecat_weights::{SafetensorsSource, WeightSource};
use tracing::info;

use crate::StepInput;

use super::engram_io::{
    EngramPreadPool, EngramRowRamCache, EngramRows, engram_paths, fill_engram_rows_cached,
    open_engram_rows,
};
use super::engram_peer::EngramRamPool;
use super::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PAD_TOKEN_ID, DSV41_ENGRAM_PREAD_THREADS,
    DSV41_IMAGE_TOKEN_ID, EngramRowCodec,
};

const DSV41_ENGRAM_PINNED_TOKENS: usize = 4096;
const DSV41_ENGRAM_PINNED_SLOTS: usize = 6;
const DSV41_ENGRAM_DMA_SLOTS: usize = 4;

pub(super) struct EngramDmaRing {
    dma_done: [onecat_ops::Event; DSV41_ENGRAM_DMA_SLOTS],
    in_flight: Mutex<(usize, VecDeque<(usize, EngramPayload)>)>,
}

impl EngramDmaRing {
    pub(super) fn new(sess: &onecat_ops::Session) -> Result<Self> {
        Ok(Self {
            dma_done: [
                onecat_ops::Event::new(sess, false)?,
                onecat_ops::Event::new(sess, false)?,
                onecat_ops::Event::new(sess, false)?,
                onecat_ops::Event::new(sess, false)?,
            ],
            in_flight: Mutex::new((0, VecDeque::with_capacity(DSV41_ENGRAM_DMA_SLOTS))),
        })
    }

    pub(super) fn drain_ready(&self) -> Result<()> {
        let Ok(mut guard) = self.in_flight.lock() else {
            return Ok(());
        };
        while let Some(&(slot, _)) = guard.1.front() {
            if onecat_ops::mem::event_is_ready(&self.dma_done[slot])? {
                guard.1.pop_front();
            } else {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn record_pinned(
        &self,
        payload: &EngramPayload,
        stream: OnecatStream,
    ) -> Result<()> {
        let Ok(mut guard) = self.in_flight.lock() else {
            return Ok(());
        };
        while let Some(&(slot, _)) = guard.1.front() {
            if onecat_ops::mem::event_is_ready(&self.dma_done[slot])? {
                guard.1.pop_front();
            } else {
                break;
            }
        }
        while guard.1.len() >= DSV41_ENGRAM_DMA_SLOTS {
            if let Some((slot, _old)) = guard.1.pop_front() {
                self.dma_done[slot].sync()?;
            }
        }
        let slot = guard.0;
        guard.0 = (slot + 1) % DSV41_ENGRAM_DMA_SLOTS;
        onecat_ops::mem::event_record(&self.dma_done[slot], stream)?;
        guard.1.push_back((slot, payload.clone()));
        Ok(())
    }
}

#[derive(Clone)]
pub(super) enum EngramPayload {
    Pinned { buf: Arc<PinnedBuf<u8>>, len: usize },
    Heap(Arc<Vec<u8>>),
}

impl EngramPayload {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            EngramPayload::Pinned { buf, len } => &buf.as_slice()[..*len],
            EngramPayload::Heap(v) => v.as_slice(),
        }
    }
}

pub(super) enum EngramTicketState {
    Pending,
    Ready(EngramPayload),
    Err(String),
}

pub(super) type EngramTicket = Arc<(Mutex<EngramTicketState>, Condvar)>;

struct PendingEngramTicket {
    seen_ranks_mask: u8,
    ticket: EngramTicket,
}

struct EngramChannelCache {
    base_seq: u64,
    rank_seq: [u64; 8],
    commit_seq: u64,
    rank_commit_seq: [u64; 8],
    pending: VecDeque<PendingEngramTicket>,
    histories: Vec<[i64; 3]>,
    // Saved pre-verify history & compressed tokens per slot for exact DSpark5 rollback.
    verify_prev_hist: Vec<[i64; 3]>,
    verify_comp: Vec<[i64; 8]>,
    verify_len: Vec<usize>,
    next_pinned_slot: usize,
    pinned_slots: Vec<Arc<PinnedBuf<u8>>>,
}

pub(super) struct SharedEngramHost {
    token_map: Vec<i32>,
    primes: [i64; DSV41_ENGRAM_HEADS],
    offsets: [i64; DSV41_ENGRAM_HEADS],
    multipliers: [i64; 4],
    pad_compressed: i64,
    sources: Arc<ModelSources>,
    channel: usize,
    rows: Arc<EngramRows>,
    pub(super) codec: EngramRowCodec,
    pub(super) row_bias: i32,
    pub(super) small_path: PathBuf,
    pread_pool: Arc<EngramPreadPool>,
    ram_cache: Arc<Mutex<EngramRowRamCache>>,
    ram_pool: Arc<EngramRamPool>,
    cache: Mutex<EngramChannelCache>,
}

/// Ranks of one engine share a host. Dropping the last rank releases the
/// row cache, pinned buffers and I/O workers. Failed loads never poison a retry.
pub(super) fn load_shared_engram_host(
    sources: &Arc<ModelSources>,
    channel: usize,
    max_slots: usize,
) -> Result<Arc<SharedEngramHost>> {
    static HOSTS: Mutex<Vec<Weak<SharedEngramHost>>> = Mutex::new(Vec::new());
    let mut hosts = HOSTS
        .lock()
        .map_err(|_| anyhow::anyhow!("Engram registry poisoned"))?;
    hosts.retain(|host| host.strong_count() > 0);
    if let Some(host) = hosts
        .iter()
        .filter_map(Weak::upgrade)
        .find(|h| h.channel == channel && Arc::ptr_eq(&h.sources, sources))
    {
        return Ok(host);
    }
    let layer = [1, 14][channel];
    let (hash_path, small_path, row_path) = engram_paths(sources, layer)?;
    let hf = SafetensorsSource::open(&hash_path)?;
    let tm_bytes = hf.read_tensor_vec("model.engram_token_map")?;
    ensure!(
        tm_bytes.len().is_multiple_of(4) && tm_bytes.len() / 4 > DSV41_ENGRAM_PAD_TOKEN_ID,
        "invalid Engram token map in {}",
        hash_path.display()
    );
    let mut token_map: Vec<i32> = tm_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect();
    // DeepSeek-V4.1 vision contract: image token positions block Engram n-grams (`-1`).
    if (DSV41_IMAGE_TOKEN_ID as usize) < token_map.len() {
        token_map[DSV41_IMAGE_TOKEN_ID as usize] = -1;
    }
    fn channel_vector<const N: usize>(
        hf: &SafetensorsSource,
        name: &str,
        channel: usize,
    ) -> Result<[i64; N]> {
        let raw = hf.read_row_slice(name, channel, 1)?;
        ensure!(raw.len() == 8 * N, "invalid {name} row width");
        let (bytes, _) = raw.as_chunks::<8>();
        Ok(std::array::from_fn(|i| i64::from_le_bytes(bytes[i])))
    }
    let primes = channel_vector::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_primes", channel)?;
    let offsets = channel_vector::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_offsets", channel)?;
    let multipliers = channel_vector(&hf, "model.engram_multipliers", channel)?;
    let pad_compressed = token_map[DSV41_ENGRAM_PAD_TOKEN_ID] as i64;
    let mut rows = 0i64;
    for (&offset, &prime) in offsets.iter().zip(&primes) {
        ensure!(
            prime > 0 && offset >= 0,
            "invalid Engram offset or prime for layer {layer}"
        );
        rows = rows.max(
            offset
                .checked_add(prime)
                .context("Engram row count overflow")?,
        );
    }
    let row_src = open_engram_rows(&row_path, layer, rows as u64)?;
    let (codec, row_bias) = (row_src.codec, row_src.row_bias);
    let slots_cap = max_slots.max(128) + 8;
    let pinned_bytes = DSV41_ENGRAM_PINNED_TOKENS * DSV41_ENGRAM_HEADS * codec.row_bytes();
    let mut pinned_slots = Vec::with_capacity(DSV41_ENGRAM_PINNED_SLOTS);
    for _ in 0..DSV41_ENGRAM_PINNED_SLOTS {
        if let Ok(b) = PinnedBuf::filled(pinned_bytes, 0u8) {
            pinned_slots.push(Arc::new(b));
        }
    }
    let cache = Mutex::new(EngramChannelCache {
        base_seq: 0,
        rank_seq: [0u64; 8],
        commit_seq: 0,
        rank_commit_seq: [0u64; 8],
        pending: VecDeque::new(),
        histories: vec![[-1i64; 3]; slots_cap],
        verify_prev_hist: vec![[-1i64; 3]; slots_cap],
        verify_comp: vec![[-1i64; 8]; slots_cap],
        verify_len: vec![0usize; slots_cap],
        next_pinned_slot: 0,
        pinned_slots,
    });
    let ram_pool = Arc::new(EngramRamPool::from_env(layer, &row_src, rows as u64));
    info!(layer, row_bias, rows, ?codec, path = %row_src.path.display(), offset = row_src.base, "loaded DeepSeek-V4.1 Engram");
    let host = Arc::new(SharedEngramHost {
        token_map,
        primes,
        offsets,
        multipliers,
        pad_compressed,
        sources: Arc::clone(sources),
        channel,
        rows: Arc::new(row_src),
        codec,
        row_bias,
        small_path,
        cache,
        pread_pool: Arc::new(EngramPreadPool::new(DSV41_ENGRAM_PREAD_THREADS)?),
        ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new(codec.row_bytes()))),
        ram_pool,
    });
    hosts.push(Arc::downgrade(&host));
    Ok(host)
}

impl SharedEngramHost {
    pub(super) fn start_fetch_for_step(
        &self,
        rank: usize,
        tp_size: usize,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
    ) -> Result<EngramTicket> {
        ensure!(
            (1..=8).contains(&tp_size) && rank < tp_size,
            "invalid Engram TP rank/size: rank={rank}, tp_size={tp_size}"
        );
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram channel mutex poisoned"))?;
        let full_mask: u8 = if tp_size >= 8 {
            0xFF
        } else {
            ((1u16 << tp_size) - 1) as u8
        };
        let seq = guard.rank_seq[rank];
        let idx = seq.checked_sub(guard.base_seq).ok_or_else(|| {
            anyhow::anyhow!(
                "Engram rank {rank} step seq {seq} behind queue base_seq {}",
                guard.base_seq
            )
        })? as usize;
        ensure!(
            idx <= guard.pending.len(),
            "Engram rank {rank} step seq {seq} skipped ahead (base={}, pending={})",
            guard.base_seq,
            guard.pending.len()
        );

        if idx == guard.pending.len() {
            for &slot in &input.reset_state_slots {
                if slot >= 0 && (slot as usize) < guard.histories.len() {
                    guard.histories[slot as usize] = [-1i64; 3];
                }
            }

            let num_tokens = input.num_tokens as usize;
            let total_tokens = padded_tokens.max(num_tokens);
            let mut row_ids = vec![0u64; num_tokens * DSV41_ENGRAM_HEADS];
            let vocab = self.token_map.len();
            let primes = &self.primes;
            let offsets = &self.offsets;
            let mults = &self.multipliers;
            let pad_c = self.pad_compressed;

            for s in 0..(input.num_seqs as usize) {
                let first = input.query_start_loc[s] as usize;
                let end = input.query_start_loc[s + 1] as usize;
                if end <= first {
                    continue;
                }
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                let start_pos = input.positions[first];
                let hist = if start_pos <= 0 || slot < 0 || (slot as usize) >= guard.histories.len()
                {
                    [-1i64; 3]
                } else if let Some(&seed_toks) = input.engram_prefix_seeds.get(s)
                    && seed_toks.iter().any(|&t| t >= 0)
                {
                    // Always honor scheduler-provided prefix-tail seeds so prefix-cache hits
                    // reusing a previously occupied state_slot never inherit stale Engram history.
                    let map_tok = |tid: i32| -> i64 {
                        if tid < 0 {
                            -1i64
                        } else if (tid as usize) < vocab {
                            self.token_map[tid as usize] as i64
                        } else {
                            pad_c
                        }
                    };
                    [
                        map_tok(seed_toks[0]),
                        map_tok(seed_toks[1]),
                        map_tok(seed_toks[2]),
                    ]
                } else {
                    guard.histories[slot as usize]
                };

                let seq_n = end - first;
                let mut comp = Vec::with_capacity(seq_n);
                for &tid in &input.token_ids[first..end] {
                    let c = if tid >= 0 && (tid as usize) < vocab {
                        self.token_map[tid as usize] as i64
                    } else {
                        pad_c
                    };
                    comp.push(c);
                }

                // Save pre-verify history & compressed tokens for exact DSpark5 rollback (seq_n <= 8).
                if slot >= 0 && (slot as usize) < guard.histories.len() && seq_n <= 8 {
                    let su = slot as usize;
                    guard.verify_prev_hist[su] = hist;
                    guard.verify_len[su] = seq_n;
                    guard.verify_comp[su][..seq_n].copy_from_slice(&comp[..seq_n]);
                }

                for i in 0..seq_n {
                    let mut blocked = false;
                    let mut prods = [0i64; 4];
                    for lag in 0..4usize {
                        let at = (i as isize) - (lag as isize);
                        let cur = if at >= 0 {
                            comp[at as usize]
                        } else if at >= -3 {
                            hist[(at + 3) as usize]
                        } else {
                            -1
                        };
                        if cur == -1 {
                            blocked = true;
                        }
                        let eff = if blocked { pad_c } else { cur };
                        prods[lag] = eff.wrapping_mul(mults[lag]);
                    }
                    let tok_base = (first + i) * DSV41_ENGRAM_HEADS;
                    for h in 0..DSV41_ENGRAM_HEADS {
                        let mut val = prods[0] ^ prods[1];
                        if h >= 8 {
                            val ^= prods[2];
                        }
                        if h >= 16 {
                            val ^= prods[3];
                        }
                        let r = (val.rem_euclid(primes[h]) + offsets[h]) as u64;
                        row_ids[tok_base + h] = r;
                    }
                }

                if slot >= 0 && (slot as usize) < guard.histories.len() {
                    let new_hist: [i64; 3] = std::array::from_fn(|col| {
                        let at = (seq_n as isize) - 3 + (col as isize);
                        if at >= 0 {
                            comp[at as usize]
                        } else if at >= -3 {
                            hist[(at + 3) as usize]
                        } else {
                            -1
                        }
                    });
                    guard.histories[slot as usize] = new_hist;
                }
            }

            let total_bytes = total_tokens * DSV41_ENGRAM_HEADS * self.codec.row_bytes();
            let pinned_slot =
                if !guard.pinned_slots.is_empty() && total_bytes <= guard.pinned_slots[0].len() {
                    let n_slots = guard.pinned_slots.len();
                    let chosen = (0..n_slots).find_map(|off| {
                        let slot_idx = (guard.next_pinned_slot + off) % n_slots;
                        (Arc::strong_count(&guard.pinned_slots[slot_idx]) == 1).then_some(slot_idx)
                    });
                    if let Some(slot_idx) = chosen {
                        guard.next_pinned_slot = (slot_idx + 1) % n_slots;
                        Some(Arc::clone(&guard.pinned_slots[slot_idx]))
                    } else {
                        None
                    }
                } else {
                    None
                };

            let ticket: EngramTicket =
                Arc::new((Mutex::new(EngramTicketState::Pending), Condvar::new()));
            let pread_pool = Arc::clone(&self.pread_pool);
            let ram_cache = Arc::clone(&self.ram_cache);
            let ram_pool = Arc::clone(&self.ram_pool);
            let rows_c = Arc::clone(&self.rows);
            let ticket_c = Arc::clone(&ticket);

            let run_fill = move || {
                let res = if let Some(pbuf) = pinned_slot {
                    // Rotating 4-slot pinned ring guarantees disjoint slot ownership.
                    let dst = pbuf.as_host_mut_ptr().write_slice::<u8>(total_bytes);
                    fill_engram_rows_cached(
                        &pread_pool,
                        &ram_cache,
                        &ram_pool,
                        &rows_c,
                        &row_ids,
                        dst,
                    )
                    .map(|()| EngramPayload::Pinned {
                        buf: pbuf,
                        len: total_bytes,
                    })
                } else {
                    let mut raw = vec![0u8; total_bytes];
                    fill_engram_rows_cached(
                        &pread_pool,
                        &ram_cache,
                        &ram_pool,
                        &rows_c,
                        &row_ids,
                        &mut raw,
                    )
                    .map(|()| EngramPayload::Heap(Arc::new(raw)))
                };
                let (mu, cv) = &*ticket_c;
                if let Ok(mut st) = mu.lock() {
                    *st = match res {
                        Ok(p) => EngramTicketState::Ready(p),
                        Err(e) => EngramTicketState::Err(e.to_string()),
                    };
                    cv.notify_all();
                }
            };

            if async_bg {
                self.pread_pool.spawn(run_fill);
            } else {
                run_fill();
            }

            guard.pending.push_back(PendingEngramTicket {
                seen_ranks_mask: 0,
                ticket,
            });
        }

        let entry = guard
            .pending
            .get_mut(idx)
            .ok_or_else(|| anyhow::anyhow!("missing Engram prefetch ticket at queue idx {idx}"))?;
        let rank_bit = 1u8 << rank;
        ensure!(
            (entry.seen_ranks_mask & rank_bit) == 0,
            "Engram rank {rank} already consumed step seq {seq}"
        );
        entry.seen_ranks_mask |= rank_bit;
        let out = Arc::clone(&entry.ticket);
        guard.rank_seq[rank] = seq + 1;
        while guard
            .pending
            .front()
            .is_some_and(|front| (front.seen_ranks_mask & full_mask) == full_mask)
        {
            guard.pending.pop_front();
            guard.base_seq += 1;
        }
        Ok(out)
    }

    pub(super) fn commit_verify_accept(
        &self,
        rank: usize,
        state_slots: &[i32],
        accept_lens: &[usize],
    ) {
        let Ok(mut guard) = self.cache.lock() else {
            return;
        };
        if rank >= guard.rank_commit_seq.len() {
            return;
        }
        let seq = guard.rank_commit_seq[rank];
        guard.rank_commit_seq[rank] = seq + 1;
        // Deduplicate across all TP ranks: whichever rank reaches commit `seq` first
        // applies the rollback exactly once before advancing `commit_seq`.
        if seq < guard.commit_seq {
            return;
        }
        guard.commit_seq = seq + 1;
        for (&slot, &acc_len) in state_slots.iter().zip(accept_lens.iter()) {
            if slot < 0 || (slot as usize) >= guard.histories.len() {
                continue;
            }
            let su = slot as usize;
            let eff = acc_len.min(guard.verify_len[su]);
            let prev = guard.verify_prev_hist[su];
            let new_hist: [i64; 3] = std::array::from_fn(|col| {
                let at = (eff as isize) - 3 + (col as isize);
                if at >= 0 {
                    guard.verify_comp[su][at as usize]
                } else if at >= -3 {
                    prev[(at + 3) as usize]
                } else {
                    -1
                }
            });
            guard.histories[su] = new_hist;
        }
    }
}

pub(super) fn wait_engram_ticket_and_upload(
    ticket: &EngramTicket,
    d_engram_raw: &DeviceBuffer,
    dma_ring: &EngramDmaRing,
    stream: OnecatStream,
) -> Result<()> {
    // Non-blockingly release completed pinned host payloads without stalling CPU behind GPU compute.
    dma_ring.drain_ready()?;
    let (mu, cv) = &**ticket;
    let mut guard = mu
        .lock()
        .map_err(|_| anyhow::anyhow!("Engram ticket mutex poisoned"))?;
    loop {
        match &*guard {
            EngramTicketState::Pending => {
                guard = cv
                    .wait(guard)
                    .map_err(|_| anyhow::anyhow!("Engram ticket condvar poisoned"))?;
            }
            EngramTicketState::Ready(payload) => {
                d_engram_raw.copy_from_host_slice(payload.as_slice(), stream)?;
                if matches!(payload, EngramPayload::Pinned { .. }) {
                    dma_ring.record_pinned(payload, stream)?;
                }
                return Ok(());
            }
            EngramTicketState::Err(msg) => {
                bail!("Engram async fetch failed: {msg}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn make_single_token_step(token_id: i32, pos: i32, slot: i32) -> StepInput {
        StepInput {
            token_ids: vec![token_id],
            positions: vec![pos],
            slot_mapping: vec![0],
            block_table: vec![0],
            max_blocks_per_seq: 1,
            seq_lens: vec![pos + 1],
            query_start_loc: vec![0, 1],
            state_slots: vec![slot],
            reset_state_slots: Vec::new(),
            logit_token_indices: vec![0],
            num_seqs: 1,
            num_tokens: 1,
            max_q_len: 1,
            max_kv_len: pos + 1,
            is_pure_decode: pos > 0,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        }
    }

    fn make_synthetic_host(tag: &str) -> (SharedEngramHost, TempFileGuard) {
        let num_rows = 64usize;
        let codec = EngramRowCodec::Fp8Rows264;
        let mut raw = vec![0u8; num_rows * codec.row_bytes()];
        for r in 0..num_rows {
            let off = r * codec.row_bytes();
            raw[off..off + 8].copy_from_slice(&(r as u64).to_le_bytes());
            raw[off + 8] = (r as u8) ^ 0xA5;
        }
        let path = std::env::temp_dir().join(format!(
            "onecat_engram_fifo_test_{}_{tag}.rows",
            std::process::id()
        ));
        std::fs::write(&path, &raw).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let host = SharedEngramHost {
            token_map: (0..16).collect(),
            primes: [31; DSV41_ENGRAM_HEADS],
            offsets: [0; DSV41_ENGRAM_HEADS],
            multipliers: [1, 3, 5, 7],
            pad_compressed: 2,
            sources: Arc::new(ModelSources {
                model_dir: PathBuf::new(),
                pack_dir: PathBuf::new(),
            }),
            channel: 0,
            rows: Arc::new(EngramRows {
                file: Arc::new(file),
                path: path.clone(),
                base: 0,
                codec,
                row_bias: 0,
            }),
            codec,
            row_bias: 0,
            small_path: PathBuf::new(),
            pread_pool: Arc::new(EngramPreadPool::new(2).unwrap()),
            ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new(codec.row_bytes()))),
            ram_pool: Arc::new(EngramRamPool {
                local_slab: None,
                peer: None,
            }),
            cache: Mutex::new(EngramChannelCache {
                base_seq: 0,
                rank_seq: [0u64; 8],
                commit_seq: 0,
                rank_commit_seq: [0u64; 8],
                pending: VecDeque::new(),
                histories: vec![[-1i64; 3]; 16],
                verify_prev_hist: vec![[-1i64; 3]; 16],
                verify_comp: vec![[-1i64; 8]; 16],
                verify_len: vec![0usize; 16],
                next_pinned_slot: 0,
                pinned_slots: Vec::new(),
            }),
        };
        (host, TempFileGuard(path))
    }

    fn read_ticket_bytes(ticket: &EngramTicket) -> Vec<u8> {
        let (mu, cv) = &**ticket;
        let mut st = mu.lock().unwrap();
        loop {
            match &*st {
                EngramTicketState::Pending => st = cv.wait(st).unwrap(),
                EngramTicketState::Ready(p) => return p.as_slice().to_vec(),
                EngramTicketState::Err(e) => panic!("unexpected Engram ticket error: {e}"),
            }
        }
    }

    #[test]
    fn fifo_queue_prevents_tp_desync_when_rank0_runs_next_microbatch_before_rank3() {
        let (host, _guard) = make_synthetic_host("ooo_tp4");
        let tp = 4usize;

        let step0 = make_single_token_step(4, 0, 0);
        let step1 = make_single_token_step(9, 1, 0);
        let step2 = make_single_token_step(13, 2, 0);

        // Micro-batch N (seq 0): ranks 0, 1, 2 arrive first.
        let t0_r0 = host.start_fetch_for_step(0, tp, &step0, 1, false).unwrap();
        let t0_r1 = host.start_fetch_for_step(1, tp, &step0, 1, false).unwrap();
        let t0_r2 = host.start_fetch_for_step(2, tp, &step0, 1, false).unwrap();
        assert!(Arc::ptr_eq(&t0_r0, &t0_r1));
        assert!(Arc::ptr_eq(&t0_r0, &t0_r2));

        // Out-of-order skew: Rank 0 already starts micro-batch N+1 (and N+2!) BEFORE Rank 3
        // arrives for micro-batch N. Previously, single-slot `seen_ranks_mask` returned stale t0!
        let t1_r0 = host.start_fetch_for_step(0, tp, &step1, 1, false).unwrap();
        let t2_r0 = host.start_fetch_for_step(0, tp, &step2, 1, false).unwrap();
        assert!(!Arc::ptr_eq(&t1_r0, &t0_r0));
        assert!(!Arc::ptr_eq(&t2_r0, &t1_r0));
        {
            let st = host.cache.lock().unwrap();
            assert_eq!(st.base_seq, 0);
            assert_eq!(st.pending.len(), 3);
            assert_eq!(st.rank_seq[0], 3);
            assert_eq!(st.rank_seq[3], 0);
        }

        // Rank 3 finally arrives for micro-batch N: MUST receive exact t0 and pop front.
        let t0_r3 = host.start_fetch_for_step(3, tp, &step0, 1, false).unwrap();
        assert!(Arc::ptr_eq(&t0_r3, &t0_r0));
        {
            let st = host.cache.lock().unwrap();
            assert_eq!(st.base_seq, 1);
            assert_eq!(st.pending.len(), 2);
        }

        // Ranks 1, 2, 3 complete micro-batch N+1 and N+2; all ranks share exact tickets & payloads.
        let t1_r1 = host.start_fetch_for_step(1, tp, &step1, 1, false).unwrap();
        let t1_r2 = host.start_fetch_for_step(2, tp, &step1, 1, false).unwrap();
        let t1_r3 = host.start_fetch_for_step(3, tp, &step1, 1, false).unwrap();
        assert!(Arc::ptr_eq(&t1_r0, &t1_r1));
        assert!(Arc::ptr_eq(&t1_r0, &t1_r2));
        assert!(Arc::ptr_eq(&t1_r0, &t1_r3));

        let t2_r1 = host.start_fetch_for_step(1, tp, &step2, 1, false).unwrap();
        let t2_r2 = host.start_fetch_for_step(2, tp, &step2, 1, false).unwrap();
        let t2_r3 = host.start_fetch_for_step(3, tp, &step2, 1, false).unwrap();
        assert!(Arc::ptr_eq(&t2_r0, &t2_r1));
        assert!(Arc::ptr_eq(&t2_r0, &t2_r2));
        assert!(Arc::ptr_eq(&t2_r0, &t2_r3));

        let b0 = read_ticket_bytes(&t0_r0);
        let b1 = read_ticket_bytes(&t1_r0);
        let b2 = read_ticket_bytes(&t2_r0);
        assert_ne!(b0, b1);
        assert_ne!(b1, b2);

        let st = host.cache.lock().unwrap();
        assert_eq!(st.base_seq, 3);
        assert!(st.pending.is_empty());
        assert_eq!(&st.rank_seq[..tp], [3, 3, 3, 3].as_slice());
    }
}
