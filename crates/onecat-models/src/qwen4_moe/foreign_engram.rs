// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Cross-Model Foreign Engram Bridge for Qwen4-MoE (DeepSeek-V4.1-Flash-1214 L1 & L14).
//
// Zero offline table translation & zero new CUDA kernels:
//   - Key-space bridge: causal W=24 rolling Qwen4->DeepSeek dual-tokenizer aligner (`tokenizers`)
//     matching `engram_bridge/key_bridge.py` bit-for-bit, with per-slot DFlash2 rollback semantics.
//   - Disk streaming: reuses `deepseek_v41::engram_io::{EngramPreadPool, EngramRowRamCache,
//     open_engram_rows, fill_engram_rows_cached}` directly from `/home/munchie/Discos/6/deepseek-v41-engram`.
//   - GPU execution: reuses existing SM70 kernels `ops_mhc::ngram_embed_decode_rows_fp16` (264B -> 6144 FP16),
//     `linear_forward_fast` / `gemm_int8_qpn8_sm70`, `ops_hc::ngram_embed_gate_norm_fp16` (H=2048, HC=4),
//     and `ops_hc::ngram_embed_dilated_conv_add_fp16` (d=3, k=4) into `self.scratch.d_hyper`.

use std::cell::Cell;
use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatGemmInt8Qpn8Desc,
    OnecatNgramDilatedConvDesc, OnecatNgramGateDesc, OnecatStream, PinnedRing, Session,
};
use onecat_weights::{SafetensorsSource, WeightArena, WeightSource};
use rayon::prelude::*;
use tokenizers::Tokenizer;
use tracing::info;

use crate::LinearWeight;
use crate::deepseek_v41::engram_io::{
    EngramPreadPool, EngramRowRamCache, fill_engram_rows_cached, open_engram_rows,
};
use crate::deepseek_v41::engram_peer::EngramRamPool;
use crate::deepseek_v41::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PAD_TOKEN_ID, DSV41_ENGRAM_PREAD_THREADS,
    DSV41_ENGRAM_ROW_BYTES, DSV41_IMAGE_TOKEN_ID,
};

use super::linear::{linear_forward_fast, pack_m8_concat};
use super::shared::Qwen4ExecView;
use super::types::PackedM8Weight;

pub(crate) const FOREIGN_ENGRAM_ROLLING_WINDOW: usize = 24;
const FOREIGN_ENGRAM_CONCAT_DIM: usize = DSV41_ENGRAM_HEADS * 256; // 6144
const LAG_CACHE_SHARDS: usize = 16;
const LAG_CACHE_SLOTS_PER_SHARD: usize = 4096; // 64K total memoized QwenHist -> lag-4 entries (~3 MB RAM)
const MAX_FACTORIZED_RANK: usize = 512;

#[derive(Clone, Copy)]
struct LagCacheEntry {
    valid: bool,
    hist: QwenHist,
    lags: [i64; 4],
}

impl Default for LagCacheEntry {
    fn default() -> Self {
        Self {
            valid: false,
            hist: QwenHist::default(),
            lags: [-1i64; 4],
        }
    }
}

#[inline]
fn hash_qwen_hist(hist: &QwenHist) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ (hist.len as u64);
    for &tok in hist.as_slice() {
        h ^= tok as u32 as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ (h >> 33)
}

/// Fixed-capacity rolling Qwen4 token history (100 bytes, Copy, zero heap allocs per step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QwenHist {
    pub(crate) buf: [i32; FOREIGN_ENGRAM_ROLLING_WINDOW],
    pub(crate) len: u8,
}

impl Default for QwenHist {
    fn default() -> Self {
        Self {
            buf: [0i32; FOREIGN_ENGRAM_ROLLING_WINDOW],
            len: 0,
        }
    }
}

impl QwenHist {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, tok: i32) {
        let l = self.len as usize;
        if l < FOREIGN_ENGRAM_ROLLING_WINDOW {
            self.buf[l] = tok;
            self.len = (l + 1) as u8;
        } else {
            self.buf.copy_within(1..FOREIGN_ENGRAM_ROLLING_WINDOW, 0);
            self.buf[FOREIGN_ENGRAM_ROLLING_WINDOW - 1] = tok;
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[i32] {
        &self.buf[..self.len as usize]
    }
}

/// Runtime dual-tokenizer causal key aligner matching `engram_bridge/key_bridge.py` bit-for-bit,
/// accelerated by a 16-sharded 64K direct-mapped `QwenHist -> [i64; 4]` memoization cache.
pub(crate) struct DualTokenizerKeyBridge {
    qwen_tok: Tokenizer,
    ds_tok: Tokenizer,
    qwen_special_ids: HashSet<i32>,
    token_map: Vec<i32>,
    pad_compressed: i64,
    primes: [[i64; DSV41_ENGRAM_HEADS]; 2],
    offsets: [[i64; DSV41_ENGRAM_HEADS]; 2],
    multipliers: [[i64; 4]; 2],
    lag_cache: [Mutex<Vec<LagCacheEntry>>; LAG_CACHE_SHARDS],
}

impl DualTokenizerKeyBridge {
    pub(crate) fn load(qwen_tokenizer_path: &Path, engram_dir: &Path) -> Result<Self> {
        let qwen_raw = std::fs::read_to_string(qwen_tokenizer_path).with_context(|| {
            format!(
                "failed to read Qwen4 tokenizer {}",
                qwen_tokenizer_path.display()
            )
        })?;
        let qwen_json: serde_json::Value = serde_json::from_str(&qwen_raw)?;
        let mut qwen_special_ids = HashSet::new();
        if let Some(added) = qwen_json.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if item.get("special").and_then(|v| v.as_bool()) == Some(true)
                    && let Some(id) = item.get("id").and_then(|v| v.as_i64())
                {
                    qwen_special_ids.insert(id as i32);
                }
            }
        }
        let qwen_tok = Tokenizer::from_file(qwen_tokenizer_path).map_err(|e| {
            anyhow::anyhow!(
                "failed to load Qwen4 tokenizer {}: {e}",
                qwen_tokenizer_path.display()
            )
        })?;
        let ds_tok_path = engram_dir.join("tokenizer.json");
        let ds_tok = Tokenizer::from_file(&ds_tok_path).map_err(|e| {
            anyhow::anyhow!(
                "failed to load DeepSeek tokenizer {}: {e}",
                ds_tok_path.display()
            )
        })?;

        let hash_path = engram_dir.join("engram_hash.safetensors");
        let hf = SafetensorsSource::open(&hash_path).with_context(|| {
            format!(
                "failed to open DeepSeek hash contract {}",
                hash_path.display()
            )
        })?;
        let tm_bytes = hf.read_tensor_vec("model.engram_token_map")?;
        ensure!(
            tm_bytes.len().is_multiple_of(4) && tm_bytes.len() / 4 > DSV41_ENGRAM_PAD_TOKEN_ID,
            "invalid model.engram_token_map in {}",
            hash_path.display()
        );
        let mut token_map: Vec<i32> = tm_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        if (DSV41_IMAGE_TOKEN_ID as usize) < token_map.len() {
            token_map[DSV41_IMAGE_TOKEN_ID as usize] = -1;
        }
        let pad_compressed = token_map[DSV41_ENGRAM_PAD_TOKEN_ID] as i64;

        fn read_channel_vec<const N: usize>(
            hf: &SafetensorsSource,
            name: &str,
            channel: usize,
        ) -> Result<[i64; N]> {
            let raw = hf.read_row_slice(name, channel, 1)?;
            ensure!(raw.len() == 8 * N, "invalid {name} row width");
            let (chunks, _) = raw.as_chunks::<8>();
            Ok(std::array::from_fn(|i| i64::from_le_bytes(chunks[i])))
        }

        let primes = [
            read_channel_vec::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_primes", 0)?,
            read_channel_vec::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_primes", 1)?,
        ];
        let offsets = [
            read_channel_vec::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_offsets", 0)?,
            read_channel_vec::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_offsets", 1)?,
        ];
        let multipliers = [
            read_channel_vec::<4>(&hf, "model.engram_multipliers", 0)?,
            read_channel_vec::<4>(&hf, "model.engram_multipliers", 1)?,
        ];

        let lag_cache = std::array::from_fn(|_| {
            Mutex::new(vec![LagCacheEntry::default(); LAG_CACHE_SLOTS_PER_SHARD])
        });

        Ok(Self {
            qwen_tok,
            ds_tok,
            qwen_special_ids,
            token_map,
            pad_compressed,
            primes,
            offsets,
            multipliers,
            lag_cache,
        })
    }

    #[inline]
    pub(crate) fn channel_total_rows(&self, channel: usize) -> Result<u64> {
        let mut rows = 0i64;
        for (&off, &prime) in self.offsets[channel].iter().zip(&self.primes[channel]) {
            ensure!(prime > 0 && off >= 0, "invalid Engram offset/prime");
            rows = rows.max(
                off.checked_add(prime)
                    .context("Engram row count overflow")?,
            );
        }
        Ok(rows as u64)
    }

    #[inline]
    fn map_ds_id(&self, tid: u32) -> i64 {
        let idx = tid as usize;
        if idx < self.token_map.len() {
            self.token_map[idx] as i64
        } else {
            self.pad_compressed
        }
    }

    #[inline]
    pub(crate) fn is_qwen_boundary(&self, qtok: i32) -> bool {
        qtok < 0 || self.qwen_special_ids.contains(&qtok)
    }

    #[inline]
    pub(crate) fn window_to_lags(&self, hist: &QwenHist) -> [i64; 4] {
        if hist.len == 0 {
            return [-1i64; 4];
        }
        let h = hash_qwen_hist(hist);
        let shard = (h as usize) & (LAG_CACHE_SHARDS - 1);
        let slot = ((h >> 4) as usize) & (LAG_CACHE_SLOTS_PER_SHARD - 1);
        if let Ok(table) = self.lag_cache[shard].lock() {
            let entry = table[slot];
            if entry.valid && entry.hist == *hist {
                return entry.lags;
            }
        }

        let mut u32_ids = [0u32; FOREIGN_ENGRAM_ROLLING_WINDOW];
        let n = hist.len as usize;
        for (dst, &src) in u32_ids[..n].iter_mut().zip(hist.as_slice()) {
            *dst = src as u32;
        }
        let lags = match self.qwen_tok.decode(&u32_ids[..n], false) {
            Ok(text) if !text.is_empty() => match self.ds_tok.encode(text, false) {
                Ok(enc) => {
                    let ds_ids = enc.get_ids();
                    let m = ds_ids.len();
                    if m == 0 {
                        [-1i64; 4]
                    } else {
                        std::array::from_fn(|lag| {
                            if lag < m {
                                self.map_ds_id(ds_ids[m - 1 - lag])
                            } else {
                                -1i64
                            }
                        })
                    }
                }
                Err(_) => [-1i64; 4],
            },
            _ => [-1i64; 4],
        };

        if let Ok(mut table) = self.lag_cache[shard].lock() {
            table[slot] = LagCacheEntry {
                valid: true,
                hist: *hist,
                lags,
            };
        }
        lags
    }

    #[inline]
    pub(crate) fn hash_lags_for_channel(
        &self,
        channel: usize,
        comp_lags: [i64; 4],
        out: &mut [u64],
    ) {
        let pad_c = self.pad_compressed;
        let mults = &self.multipliers[channel];
        let primes = &self.primes[channel];
        let offsets = &self.offsets[channel];
        let mut blocked = false;
        let mut prods = [0i64; 4];
        for lag in 0..4usize {
            let cur = comp_lags[lag];
            if cur == -1 {
                blocked = true;
            }
            let eff = if blocked { pad_c } else { cur };
            prods[lag] = eff.wrapping_mul(mults[lag]);
        }
        let v2 = prods[0] ^ prods[1];
        let v3 = v2 ^ prods[2];
        let v4 = v3 ^ prods[3];
        for h in 0..8usize {
            out[h] = (v2.rem_euclid(primes[h]) + offsets[h]) as u64;
        }
        for h in 8..16usize {
            out[h] = (v3.rem_euclid(primes[h]) + offsets[h]) as u64;
        }
        for h in 16..24usize {
            out[h] = (v4.rem_euclid(primes[h]) + offsets[h]) as u64;
        }
    }

    #[cfg(test)]
    pub(crate) fn qwen_ids_to_dual_rows(&self, qwen_ids: &[i32]) -> (Vec<u64>, Vec<u64>) {
        let n = qwen_ids.len();
        let mut l1 = vec![0u64; n * DSV41_ENGRAM_HEADS];
        let mut l14 = vec![0u64; n * DSV41_ENGRAM_HEADS];
        let mut hist = QwenHist::default();
        for (i, &qid) in qwen_ids.iter().enumerate() {
            let lags = if self.is_qwen_boundary(qid) {
                hist.clear();
                [-1i64; 4]
            } else {
                hist.push(qid);
                self.window_to_lags(&hist)
            };
            let base = i * DSV41_ENGRAM_HEADS;
            self.hash_lags_for_channel(0, lags, &mut l1[base..base + DSV41_ENGRAM_HEADS]);
            self.hash_lags_for_channel(1, lags, &mut l14[base..base + DSV41_ENGRAM_HEADS]);
        }
        (l1, l14)
    }
}

// Load-time-only enum: constructed once per layer while loading weights, never in the decode
// hot path; boxing the larger variant would only churn the loader for no runtime gain.
#[allow(clippy::large_enum_variant)]
pub(super) enum ForeignEngramProj {
    FullRank {
        _key_proj_buf: DeviceBuffer,
        _value_proj_buf: DeviceBuffer,
        key_proj: LinearWeight,
        value_proj: LinearWeight,
        m8_kv_proj: Option<PackedM8Weight>,
        m8_kv_ns: [i32; 2],
    },
    Factorized {
        _key_down_buf: DeviceBuffer,
        _key_up_buf: DeviceBuffer,
        _val_down_buf: DeviceBuffer,
        _val_up_buf: DeviceBuffer,
        key_down: LinearWeight,
        key_up: LinearWeight,
        val_down: LinearWeight,
        val_up: LinearWeight,
        m8_down: Option<PackedM8Weight>,
        m8_down_ns: [i32; 2],
        m8_key_up: Option<PackedM8Weight>,
        m8_key_up_ns: [i32; 1],
        m8_val_up: Option<PackedM8Weight>,
        m8_val_up_ns: [i32; 1],
    },
}

pub(super) struct ForeignEngramLayerWeights {
    pub(super) target_layer_idx: usize,
    pub(super) channel: usize,
    pub(super) row_bias: i32,
    pub(super) row_file: Arc<File>,
    pub(super) ram_cache: Arc<Mutex<EngramRowRamCache>>,
    pub(super) ram_pool: Arc<EngramRamPool>,
    pub(super) proj: ForeignEngramProj,
    _norm_key_buf: DeviceBuffer,
    _norm_query_buf: DeviceBuffer,
    _norm_conv_buf: DeviceBuffer,
    _conv_weight_buf: DeviceBuffer,
    pub(super) norm_key: DevicePtr,
    pub(super) norm_query: DevicePtr,
    pub(super) norm_conv: DevicePtr,
    pub(super) conv_weight: DevicePtr,
    pub(super) conv_state: DeviceBuffer,
    pub(super) conv_slot_bytes: usize,
}

pub(super) struct ForeignEngramShared {
    pub(super) bridge: DualTokenizerKeyBridge,
    pub(super) pread_pool: Arc<EngramPreadPool>,
    pub(super) layers: Vec<ForeignEngramLayerWeights>,
    pub(super) q_hists: Vec<Mutex<QwenHist>>,
}

impl ForeignEngramShared {
    #[inline]
    pub(super) fn layer_for(
        &self,
        layer_idx: usize,
    ) -> Option<(usize, &ForeignEngramLayerWeights)> {
        self.layers
            .iter()
            .enumerate()
            .find(|(_, l)| l.target_layer_idx == layer_idx)
    }

    #[inline]
    fn hist_at(&self, slot: i32) -> QwenHist {
        if slot < 0 {
            return QwenHist::default();
        }
        self.q_hists
            .get(slot as usize)
            .and_then(|m| m.lock().ok().map(|g| *g))
            .unwrap_or_default()
    }

    #[inline]
    fn set_hist(&self, slot: i32, h: QwenHist) {
        if slot >= 0
            && let Some(m) = self.q_hists.get(slot as usize)
            && let Ok(mut g) = m.lock()
        {
            *g = h;
        }
    }

    #[inline]
    pub(super) fn copy_ctx(&self, src_slot: usize, dst_slot: usize) {
        if src_slot == dst_slot {
            return;
        }
        if let (Some(src), Some(dst)) = (self.q_hists.get(src_slot), self.q_hists.get(dst_slot))
            && let Ok(s) = src.lock()
        {
            let h = *s;
            drop(s);
            if let Ok(mut d) = dst.lock() {
                *d = h;
            }
        }
    }

    #[inline]
    pub(super) fn reset_slot(&self, slot: usize) {
        if let Some(m) = self.q_hists.get(slot)
            && let Ok(mut g) = m.lock()
        {
            g.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_batch_rows(
        &self,
        scratch: &mut ForeignEngramScratch,
        token_ids: &[i32],
        query_start_loc: &[i32],
        state_slots: &[i32],
        out_state_slots: Option<&[i32]>,
        num_seqs: usize,
        num_tokens: usize,
        compute_stream: OnecatStream,
        h2d_stream: OnecatStream,
        overlap_layer0: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        // 1. Build per-token rolling QwenHist snapshots (sequential per seq, <10us for 4k tokens)
        //    and update slot histories (supporting DFlash2 `out_state_slots`).
        let mut tok_hists = vec![QwenHist::default(); num_tokens];
        let mut is_boundary = vec![false; num_tokens];
        for s in 0..num_seqs {
            let start = query_start_loc[s] as usize;
            let end = query_start_loc[s + 1] as usize;
            let mut h = self.hist_at(state_slots[s]);
            for tok in start..end {
                let qid = token_ids[tok];
                if self.bridge.is_qwen_boundary(qid) {
                    h.clear();
                    is_boundary[tok] = true;
                } else {
                    h.push(qid);
                    tok_hists[tok] = h;
                }
                if let Some(out_slots) = out_state_slots {
                    self.set_hist(out_slots[tok], h);
                }
            }
            if out_state_slots.is_none() {
                self.set_hist(state_slots[s], h);
            }
        }

        // 2. Compute DeepSeek compressed lag-4 quads (data-parallel on CPU for prefill chunks!)
        let lags_per_tok: Vec<[i64; 4]> = if num_tokens >= 64 {
            tok_hists
                .par_iter()
                .zip(is_boundary.par_iter())
                .map(|(h, &b)| {
                    if b {
                        [-1i64; 4]
                    } else {
                        self.bridge.window_to_lags(h)
                    }
                })
                .collect()
        } else {
            tok_hists
                .iter()
                .zip(is_boundary.iter())
                .map(|(h, &b)| {
                    if b {
                        [-1i64; 4]
                    } else {
                        self.bridge.window_to_lags(h)
                    }
                })
                .collect()
        };

        // 3. For each attached foreign Engram channel (Layer 1 & Layer 14), hash -> disk/cache fetch -> pinned H2D.
        let total_rows = num_tokens * DSV41_ENGRAM_HEADS;
        let total_bytes = total_rows * DSV41_ENGRAM_ROW_BYTES;
        if self.layers.len() == 2 && scratch.channels.len() == 2 {
            let (ch0_slice, ch1_slice) = scratch.channels.split_at_mut(1);
            let ch0 = &mut ch0_slice[0];
            let ch1 = &mut ch1_slice[0];
            let l0 = &self.layers[0];
            let l1 = &self.layers[1];
            let (slot0, h0) =
                ops_mem::pinned_ring_acquire_slice::<u8>(&mut ch0.pinned_ring, total_bytes)?;
            let (slot1, h1) =
                ops_mem::pinned_ring_acquire_slice::<u8>(&mut ch1.pinned_ring, total_bytes)?;
            let (r0, r1) = rayon::join(
                || -> Result<()> {
                    let mut row_ids = vec![0u64; total_rows];
                    for (tok, &lags) in lags_per_tok.iter().enumerate() {
                        let base = tok * DSV41_ENGRAM_HEADS;
                        self.bridge.hash_lags_for_channel(
                            l0.channel,
                            lags,
                            &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                        );
                    }
                    fill_engram_rows_cached(
                        &self.pread_pool,
                        &l0.ram_cache,
                        &l0.ram_pool,
                        &l0.row_file,
                        &row_ids,
                        h0,
                    )
                },
                || -> Result<()> {
                    let mut row_ids = vec![0u64; total_rows];
                    for (tok, &lags) in lags_per_tok.iter().enumerate() {
                        let base = tok * DSV41_ENGRAM_HEADS;
                        self.bridge.hash_lags_for_channel(
                            l1.channel,
                            lags,
                            &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                        );
                    }
                    fill_engram_rows_cached(
                        &self.pread_pool,
                        &l1.ram_cache,
                        &l1.ram_pool,
                        &l1.row_file,
                        &row_ids,
                        h1,
                    )
                },
            );
            r0?;
            r1?;
            ch0.submit_h2d(
                slot0,
                total_bytes,
                Some(compute_stream),
                h2d_stream,
                overlap_layer0,
            )?;
            ch1.submit_h2d(
                slot1,
                total_bytes,
                Some(compute_stream),
                h2d_stream,
                overlap_layer0,
            )?;
        } else {
            let mut row_ids = vec![0u64; total_rows];
            for (ci, layer) in self.layers.iter().enumerate() {
                for (tok, &lags) in lags_per_tok.iter().enumerate() {
                    let base = tok * DSV41_ENGRAM_HEADS;
                    self.bridge.hash_lags_for_channel(
                        layer.channel,
                        lags,
                        &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                    );
                }
                let ch_scratch = &mut scratch.channels[ci];
                let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u8>(
                    &mut ch_scratch.pinned_ring,
                    total_bytes,
                )?;
                fill_engram_rows_cached(
                    &self.pread_pool,
                    &layer.ram_cache,
                    &layer.ram_pool,
                    &layer.row_file,
                    &row_ids,
                    h_buf,
                )?;
                ch_scratch.submit_h2d(
                    slot_idx,
                    total_bytes,
                    Some(compute_stream),
                    h2d_stream,
                    overlap_layer0,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn prepare_padded_decode_rows(
        &self,
        scratch: &mut ForeignEngramScratch,
        token_ids: &[i32],
        state_slots: &[i32],
        actual_b: usize,
        bucket_size: usize,
        h2d_stream: OnecatStream,
    ) -> Result<()> {
        let mut lags_per_tok = vec![[-1i64; 4]; actual_b];
        for i in 0..actual_b {
            let slot = state_slots[i];
            let qid = token_ids[i];
            let mut h = self.hist_at(slot);
            if self.bridge.is_qwen_boundary(qid) {
                h.clear();
                lags_per_tok[i] = [-1i64; 4];
            } else {
                h.push(qid);
                lags_per_tok[i] = self.bridge.window_to_lags(&h);
            }
            self.set_hist(slot, h);
        }

        let active_rows = actual_b * DSV41_ENGRAM_HEADS;
        let bucket_bytes = bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
        let mut row_ids = vec![0u64; active_rows];

        for (ci, layer) in self.layers.iter().enumerate() {
            for (i, &lags) in lags_per_tok.iter().enumerate() {
                let base = i * DSV41_ENGRAM_HEADS;
                self.bridge.hash_lags_for_channel(
                    layer.channel,
                    lags,
                    &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                );
            }
            let ch_scratch = &mut scratch.channels[ci];
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u8>(
                &mut ch_scratch.pinned_ring,
                bucket_bytes,
            )?;
            fill_engram_rows_cached(
                &self.pread_pool,
                &layer.ram_cache,
                &layer.ram_pool,
                &layer.row_file,
                &row_ids,
                h_buf,
            )?;
            ch_scratch.submit_h2d(slot_idx, bucket_bytes, None, h2d_stream, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_split_verify_rows(
        &self,
        scratch: &mut ForeignEngramScratch,
        anchor_tokens: &[i32],
        draft_ids: &[i32],
        state_slots: &[i32],
        out_state_slots: &[i32],
        actual_b: usize,
        eff_b: usize,
        k: usize,
        h2d_stream: OnecatStream,
    ) -> Result<()> {
        let k1 = k + 1;
        let total = eff_b * k1;
        let mut q_tokens = vec![0i32; total];
        let mut qsl = Vec::with_capacity(eff_b + 1);
        for s in 0..eff_b {
            qsl.push((s * k1) as i32);
            for j in 0..k1 {
                let tok = s * k1 + j;
                q_tokens[tok] = if s >= actual_b {
                    -1
                } else if j == 0 {
                    anchor_tokens[s]
                } else {
                    draft_ids[s * k + (j - 1)]
                };
            }
        }
        qsl.push(total as i32);
        self.prepare_batch_rows(
            scratch,
            &q_tokens,
            &qsl,
            state_slots,
            Some(out_state_slots),
            eff_b,
            total,
            h2d_stream,
            h2d_stream,
            true,
        )
    }
}

pub(super) struct ForeignEngramChannelScratch {
    pub(super) d_raw: DeviceBuffer, // [max_tokens * 24 * 264] u8
    pub(super) pinned_ring: PinnedRing,
    pub(super) h2d_done: Event,
    pub(super) d_raw_safe: Event,
    pub(super) pending_async_wait: Cell<bool>,
}

impl ForeignEngramChannelScratch {
    fn alloc(sess: &Session, max_tokens: usize, stream: OnecatStream) -> Result<Self> {
        let raw_bytes = max_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
        Ok(Self {
            d_raw: sess.alloc_zeroed(raw_bytes, stream)?,
            pinned_ring: PinnedRing::new(sess, 2, raw_bytes)?,
            h2d_done: Event::new(sess, false)?,
            d_raw_safe: Event::new(sess, false)?,
            pending_async_wait: Cell::new(false),
        })
    }

    #[inline]
    fn submit_h2d(
        &self,
        slot_idx: u32,
        nbytes: usize,
        wait_compute_stream: Option<OnecatStream>,
        h2d_stream: OnecatStream,
        overlap: bool,
    ) -> Result<()> {
        if let Some(comp_stream) = wait_compute_stream
            && comp_stream != h2d_stream
        {
            ops_mem::stream_wait_event(h2d_stream, &self.d_raw_safe)?;
        }
        ops_mem::pinned_ring_submit_h2d(
            &self.pinned_ring,
            slot_idx,
            DeviceMutPtr::from_buf(&self.d_raw),
            nbytes,
            h2d_stream,
        )?;
        if overlap {
            self.h2d_done.record(h2d_stream)?;
            self.pending_async_wait.set(true);
        } else {
            self.pending_async_wait.set(false);
        }
        Ok(())
    }
}

pub(super) struct ForeignEngramScratch {
    pub(super) channels: Vec<ForeignEngramChannelScratch>,
    pub(super) d_emb: DeviceBuffer,          // [max_tokens, 6144] FP16
    pub(super) d_gated_val: DeviceBuffer,    // [max_tokens, 8192] FP16
    pub(super) d_bottleneck_k: DeviceBuffer, // [max_tokens, MAX_FACTORIZED_RANK] FP16
    pub(super) d_bottleneck_v: DeviceBuffer, // [max_tokens, MAX_FACTORIZED_RANK] FP16
}

impl ForeignEngramScratch {
    pub(super) fn alloc(
        sess: &Session,
        num_channels: usize,
        hyper_dim: i32,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let mut channels = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            channels.push(ForeignEngramChannelScratch::alloc(
                sess, max_tokens, stream,
            )?);
        }
        Ok(Self {
            channels,
            d_emb: sess.alloc_zeroed(max_tokens * FOREIGN_ENGRAM_CONCAT_DIM * 2, stream)?,
            d_gated_val: sess.alloc_buffer(max_tokens * (hyper_dim as usize) * 2)?,
            d_bottleneck_k: sess.alloc_buffer(max_tokens * MAX_FACTORIZED_RANK * 2)?,
            d_bottleneck_v: sess.alloc_buffer(max_tokens * MAX_FACTORIZED_RANK * 2)?,
        })
    }

    pub(super) fn wait_all_pending(&self, stream: OnecatStream) -> Result<()> {
        for ch in &self.channels {
            if ch.pending_async_wait.replace(false) {
                ops_mem::stream_wait_event(stream, &ch.h2d_done)?;
            }
        }
        Ok(())
    }

    pub(super) fn zero_for_capture(&self, num_tokens: usize, stream: OnecatStream) -> Result<()> {
        let nbytes = num_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
        for ch in &self.channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&ch.d_raw),
                0,
                nbytes.min(ch.d_raw.len()),
                stream,
            )?;
            ch.pending_async_wait.set(false);
        }
        Ok(())
    }
}

fn upload_fp16_tensor(
    sess: &Session,
    sf: &SafetensorsSource,
    name: &str,
    expected_bytes: usize,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let raw = sf.read_tensor_vec(name).with_context(|| {
        format!("missing tensor '{name}' in foreign Engram adapter safetensors")
    })?;
    ensure!(
        raw.len() == expected_bytes,
        "foreign Engram tensor '{name}' has {} bytes, expected {expected_bytes}",
        raw.len()
    );
    let buf = sess.alloc_buffer(expected_bytes)?;
    buf.copy_from_host_slice(&raw, stream)?;
    Ok(buf)
}

static FOREIGN_ENGRAM_CLI_PATHS: OnceLock<(Option<PathBuf>, Option<PathBuf>)> = OnceLock::new();

/// Sets explicit foreign Engram paths from CLI flags (`--foreign-engram-dir`, `--foreign-engram-adapter`)
/// without requiring `unsafe` env mutation. Falls back to `ONECAT_FOREIGN_ENGRAM_{DIR,ADAPTER}` env vars.
pub fn set_foreign_engram_config(engram_dir: Option<PathBuf>, adapter_path: Option<PathBuf>) {
    let _ = FOREIGN_ENGRAM_CLI_PATHS.set((engram_dir, adapter_path));
}

pub(super) fn resolve_foreign_engram_paths() -> Option<(PathBuf, PathBuf)> {
    let cli = FOREIGN_ENGRAM_CLI_PATHS.get();
    let engram_dir = cli.and_then(|(d, _)| d.clone()).or_else(|| {
        std::env::var_os("ONECAT_FOREIGN_ENGRAM_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    let adapter_path = cli.and_then(|(_, a)| a.clone()).or_else(|| {
        std::env::var_os("ONECAT_FOREIGN_ENGRAM_ADAPTER")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    match (engram_dir, adapter_path) {
        (Some(d), Some(a)) => Some((d, a)),
        _ => None,
    }
}

/// Exact per-rank VRAM reserve for dual-layer DeepSeek-V4.1 foreign Engram adapter weights,
/// packed M8 projections, conv states, and main + optional Mini-PD prefill lane scratch buffers.
/// Returns `0` when foreign Engram is disabled so stock Qwen4 KV budgeting is untouched.
pub(super) fn foreign_engram_vram_reserve_bytes(
    max_step_tokens: usize,
    has_prefill_lane: bool,
) -> usize {
    let Some((_, adapter_path)) = resolve_foreign_engram_paths() else {
        return 0;
    };
    // Factorized v2 adapters (< 100 MiB on disk) use ~10x less weight+M8 VRAM than folded full-rank (~252 MiB).
    let file_bytes = std::fs::metadata(&adapter_path)
        .map(|m| m.len())
        .unwrap_or(u64::MAX);
    let weights_and_m8: usize = if file_bytes < 100 * 1024 * 1024 {
        96 * 1024 * 1024
    } else {
        442 * 1024 * 1024
    };
    let per_tok_scratch = (2 * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES)
        + (FOREIGN_ENGRAM_CONCAT_DIM * 2)
        + (8192 * 2)
        + (2 * MAX_FACTORIZED_RANK * 2);
    let main_scratch = max_step_tokens.saturating_mul(per_tok_scratch);
    let lane_scratch = if has_prefill_lane { main_scratch } else { 0 };
    weights_and_m8
        .saturating_add(main_scratch)
        .saturating_add(lane_scratch)
        .saturating_add(64 * 1024 * 1024)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn init_foreign_engram_state(
    sess: &Session,
    arena: &WeightArena,
    rank: usize,
    hidden_size: i32,
    hyper_dim: i32,
    max_step_tokens: usize,
    total_gdn_slots: usize,
    stream: OnecatStream,
) -> Result<Option<(Arc<ForeignEngramShared>, ForeignEngramScratch)>> {
    let Some((engram_dir, adapter_path)) = resolve_foreign_engram_paths() else {
        return Ok(None);
    };

    ensure!(
        hidden_size == 2048 && hyper_dim == 8192,
        "Foreign Engram adapter expects Qwen4 H=2048, HC=4 (hyper_dim=8192), got H={hidden_size}, hyper={hyper_dim}"
    );

    let qwen_tok_path = arena.pack_dir().join("tokenizer.json");
    let bridge = DualTokenizerKeyBridge::load(&qwen_tok_path, &engram_dir)?;
    let pread_pool = Arc::new(EngramPreadPool::new(DSV41_ENGRAM_PREAD_THREADS)?);
    let sf = SafetensorsSource::open(&adapter_path).with_context(|| {
        format!(
            "failed to open foreign Engram adapter {}",
            adapter_path.display()
        )
    })?;

    // Discover which target layers exist in the adapter safetensors (supports L1 only or L1 + L14)
    let mut layers = Vec::new();
    let conv_slot_bytes = (hyper_dim as usize) * 9 * 2;
    let candidates: [(usize, usize); 2] = [(0, 1), (1, 14)];

    for (channel, ds_layer) in candidates {
        let prefix = format!("layers.{ds_layer}.foreign_engram");
        let k_name = format!("{prefix}.key_proj.weight");
        let k_down_name = format!("{prefix}.key_down.weight");
        let is_factorized = sf.read_tensor_vec(&k_down_name).is_ok();
        if !is_factorized && sf.read_tensor_vec(&k_name).is_err() {
            continue;
        }
        let rows = bridge.channel_total_rows(channel)?;
        let row_path = engram_dir.join(format!("engram-{ds_layer:02}.rows"));
        let (row_file, row_bias) = open_engram_rows(&row_path, ds_layer, rows)?;
        let ram_cache = Arc::new(Mutex::new(EngramRowRamCache::new()));
        let ram_pool = Arc::new(EngramRamPool::from_env(ds_layer, &row_path, rows));

        let proj = if is_factorized {
            let raw_kd = sf.read_tensor_vec(&k_down_name)?;
            let row_bytes = FOREIGN_ENGRAM_CONCAT_DIM * 2;
            ensure!(
                raw_kd.len().is_multiple_of(row_bytes) && !raw_kd.is_empty(),
                "invalid factorized tensor '{k_down_name}' byte length {}",
                raw_kd.len()
            );
            let r = raw_kd.len() / row_bytes;
            ensure!(
                r <= MAX_FACTORIZED_RANK,
                "factorized rank {r} exceeds MAX_FACTORIZED_RANK ({MAX_FACTORIZED_RANK})"
            );
            let key_down_buf = upload_fp16_tensor(sess, &sf, &k_down_name, r * row_bytes, stream)?;
            let key_up_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.key_up.weight"),
                (hyper_dim as usize) * r * 2,
                stream,
            )?;
            let val_down_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.val_down.weight"),
                r * row_bytes,
                stream,
            )?;
            let val_up_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.val_up.weight"),
                (hidden_size as usize) * r * 2,
                stream,
            )?;
            let kd_ptr = DevicePtr::from_buf(&key_down_buf);
            let ku_ptr = DevicePtr::from_buf(&key_up_buf);
            let vd_ptr = DevicePtr::from_buf(&val_down_buf);
            let vu_ptr = DevicePtr::from_buf(&val_up_buf);
            let r_i32 = r as i32;
            let m8_down = pack_m8_concat(
                sess,
                &[(kd_ptr, r_i32), (vd_ptr, r_i32)],
                FOREIGN_ENGRAM_CONCAT_DIM as i32,
                stream,
            )?;
            let m8_key_up = pack_m8_concat(sess, &[(ku_ptr, hyper_dim)], r_i32, stream)?;
            let m8_val_up = pack_m8_concat(sess, &[(vu_ptr, hidden_size)], r_i32, stream)?;
            ForeignEngramProj::Factorized {
                _key_down_buf: key_down_buf,
                _key_up_buf: key_up_buf,
                _val_down_buf: val_down_buf,
                _val_up_buf: val_up_buf,
                key_down: LinearWeight::Fp16 {
                    weight: kd_ptr,
                    n: r_i32,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                key_up: LinearWeight::Fp16 {
                    weight: ku_ptr,
                    n: hyper_dim,
                    k: r_i32,
                },
                val_down: LinearWeight::Fp16 {
                    weight: vd_ptr,
                    n: r_i32,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                val_up: LinearWeight::Fp16 {
                    weight: vu_ptr,
                    n: hidden_size,
                    k: r_i32,
                },
                m8_down,
                m8_down_ns: [r_i32, r_i32],
                m8_key_up,
                m8_key_up_ns: [hyper_dim],
                m8_val_up,
                m8_val_up_ns: [hidden_size],
            }
        } else {
            let key_proj_buf = upload_fp16_tensor(
                sess,
                &sf,
                &k_name,
                (hyper_dim as usize) * FOREIGN_ENGRAM_CONCAT_DIM * 2,
                stream,
            )?;
            let value_proj_buf = upload_fp16_tensor(
                sess,
                &sf,
                &format!("{prefix}.value_proj.weight"),
                (hidden_size as usize) * FOREIGN_ENGRAM_CONCAT_DIM * 2,
                stream,
            )?;
            let key_ptr = DevicePtr::from_buf(&key_proj_buf);
            let val_ptr = DevicePtr::from_buf(&value_proj_buf);
            let m8_kv_proj = pack_m8_concat(
                sess,
                &[(key_ptr, hyper_dim), (val_ptr, hidden_size)],
                FOREIGN_ENGRAM_CONCAT_DIM as i32,
                stream,
            )?;
            ForeignEngramProj::FullRank {
                _key_proj_buf: key_proj_buf,
                _value_proj_buf: value_proj_buf,
                key_proj: LinearWeight::Fp16 {
                    weight: key_ptr,
                    n: hyper_dim,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                value_proj: LinearWeight::Fp16 {
                    weight: val_ptr,
                    n: hidden_size,
                    k: FOREIGN_ENGRAM_CONCAT_DIM as i32,
                },
                m8_kv_proj,
                m8_kv_ns: [hyper_dim, hidden_size],
            }
        };

        let norm_key_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.norm_key.weight"),
            (hyper_dim as usize) * 2,
            stream,
        )?;
        let norm_query_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.norm_query.weight"),
            (hyper_dim as usize) * 2,
            stream,
        )?;
        let norm_conv_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.norm_conv.weight"),
            (hyper_dim as usize) * 2,
            stream,
        )?;
        let conv_weight_buf = upload_fp16_tensor(
            sess,
            &sf,
            &format!("{prefix}.conv1d.weight"),
            (hyper_dim as usize) * 4 * 2,
            stream,
        )?;
        let conv_state = sess.alloc_zeroed(total_gdn_slots * conv_slot_bytes, stream)?;

        let norm_key = DevicePtr::from_buf(&norm_key_buf);
        let norm_query = DevicePtr::from_buf(&norm_query_buf);
        let norm_conv = DevicePtr::from_buf(&norm_conv_buf);
        let conv_weight = DevicePtr::from_buf(&conv_weight_buf);

        if rank == 0 {
            info!(
                target_layer = ds_layer,
                channel,
                rows,
                row_bias,
                factorized = is_factorized,
                table = %row_path.display(),
                adapter = %adapter_path.display(),
                "attached disk-streamed DeepSeek-V4.1 foreign Engram adapter to Qwen4"
            );
        }

        layers.push(ForeignEngramLayerWeights {
            target_layer_idx: ds_layer,
            channel,
            row_bias,
            row_file,
            ram_cache,
            ram_pool,
            proj,
            _norm_key_buf: norm_key_buf,
            _norm_query_buf: norm_query_buf,
            _norm_conv_buf: norm_conv_buf,
            _conv_weight_buf: conv_weight_buf,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            conv_state,
            conv_slot_bytes,
        });
    }

    if layers.is_empty() {
        bail!(
            "foreign Engram adapter {} contained neither Layer 1 nor Layer 14 weights",
            adapter_path.display()
        );
    }

    let num_channels = layers.len();
    let scratch =
        ForeignEngramScratch::alloc(sess, num_channels, hyper_dim, max_step_tokens, stream)?;
    let q_hists = (0..total_gdn_slots)
        .map(|_| Mutex::new(QwenHist::default()))
        .collect();

    Ok(Some((
        Arc::new(ForeignEngramShared {
            bridge,
            pread_pool,
            layers,
            q_hists,
        }),
        scratch,
    )))
}

impl Qwen4ExecView<'_> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_foreign_engram_layer(
        &self,
        sess: &Session,
        fe_scratch: &ForeignEngramScratch,
        channel_pos: usize,
        layer: &ForeignEngramLayerWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        state_slots_ptr: DevicePtr,
        out_state_slots: DevicePtr,
        query_start_loc_ptr: DevicePtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let ch_scratch = &fe_scratch.channels[channel_pos];
        let was_async = ch_scratch.pending_async_wait.replace(false);
        if was_async {
            ops_mem::stream_wait_event(stream, &ch_scratch.h2d_done)?;
        }

        // 1. Decode 24 x 264B DeepSeek rows -> [num_tokens, 6144] FP16 on V100 SM70!
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        ops_mhc::ngram_embed_decode_rows_fp16(
            DevicePtr::from_buf(&ch_scratch.d_raw),
            DeviceMutPtr::from_buf(&fe_scratch.d_emb),
            num_rows,
            layer.row_bias,
            stream,
        )?;
        if was_async {
            ch_scratch.d_raw_safe.record(stream)?;
        }

        // 2. FP16/QPN8 projections: [M, 6144] -> key [M, 8192] & value [M, 2048]
        //    Supports both FullRank (v1) and direct unfolded Factorized r=256 (v2, 10.8x lower HBM traffic).
        match &layer.proj {
            ForeignEngramProj::FullRank {
                key_proj,
                value_proj,
                m8_kv_proj,
                m8_kv_ns,
                ..
            } => {
                let mut kv_fused = false;
                if self.allow_m8_decode_proj(max_q_len)
                    && num_tokens <= 32
                    && let Some(pw) = m8_kv_proj
                {
                    let outs_arr = [
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                        DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                    ];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_emb.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_kv_ns.as_ptr(),
                            num_outs: m8_kv_ns.len() as i32,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused {
                    linear_forward_fast(
                        key_proj,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    linear_forward_fast(
                        value_proj,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
            ForeignEngramProj::Factorized {
                key_down,
                key_up,
                val_down,
                val_up,
                m8_down,
                m8_down_ns,
                m8_key_up,
                m8_key_up_ns,
                m8_val_up,
                m8_val_up_ns,
                ..
            } => {
                let use_m8 = self.allow_m8_decode_proj(max_q_len) && num_tokens <= 32;
                if use_m8 && let Some(pw) = m8_down {
                    let outs_arr = [
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_k),
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_v),
                    ];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_emb.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_down_ns.as_ptr(),
                            num_outs: m8_down_ns.len() as i32,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    linear_forward_fast(
                        key_down,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_k),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    linear_forward_fast(
                        val_down,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_v),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }

                if use_m8 && let Some(pw) = m8_key_up {
                    let outs_arr = [DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits)];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_bottleneck_k.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_key_up_ns.as_ptr(),
                            num_outs: 1,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    linear_forward_fast(
                        key_up,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_bottleneck_k),
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }

                if use_m8 && let Some(pw) = m8_val_up {
                    let outs_arr = [DeviceMutPtr::from_buf(&self.scratch.d_hidden)];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_bottleneck_v.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_val_up_ns.as_ptr(),
                            num_outs: 1,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    linear_forward_fast(
                        val_up,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_bottleneck_v),
                        DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
        }

        // 3. Existing fused Qwen4 SM70 4-stream gate + dilated causal Conv1D (d=3, k=4) -> d_hyper!
        ops_hc::ngram_embed_gate_norm_fp16(
            &OnecatNgramGateDesc {
                key: self.scratch.d_hc_gate_logits.as_ptr(),
                query: self.scratch.d_hyper.as_ptr(),
                value: self.scratch.d_hidden.as_ptr(),
                norm_key_w: layer.norm_key.as_ptr(),
                norm_query_w: layer.norm_query.as_ptr(),
                norm_conv_w: layer.norm_conv.as_ptr(),
                out_gated: fe_scratch.d_gated_val.as_mut_ptr(),
                out_normalized: self.scratch.d_hc_normed.as_mut_ptr(),
                num_tokens,
                hc_count: self.shared.hc_count,
                hidden_size: self.shared.hidden_size,
                eps: self.shared.rms_eps,
                ..Default::default()
            },
            stream,
        )?;
        ops_hc::ngram_embed_dilated_conv_add_fp16(
            &OnecatNgramDilatedConvDesc {
                conv_in: self.scratch.d_hc_normed.as_ptr(),
                gated_value: fe_scratch.d_gated_val.as_ptr(),
                conv_weight: layer.conv_weight.as_ptr(),
                conv_state: layer.conv_state.as_mut_ptr(),
                state_slots: state_slots_ptr.as_typed_ptr::<i32>(),
                out_state_slots: out_state_slots.as_typed_ptr::<i32>(),
                query_start_loc: query_start_loc_ptr.as_typed_ptr::<i32>(),
                hyper_inout: self.scratch.d_hyper.as_mut_ptr(),
                num_seqs,
                num_tokens,
                channels: self.shared.hyper_dim,
            },
            stream,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_engram_rust_matches_python_golden_vectors_bit_for_bit() -> Result<()> {
        let golden_path =
            Path::new("/home/munchie/Discos/6/engram-bridge/tests/golden_hash_vectors.json");
        let qwen_tok = Path::new(
            "/home/munchie/Discos/5/1cat-v2/packs/b59ebe5296e9409b3390ec8db9a2265a/tokenizer.json",
        );
        let engram_dir = Path::new("/home/munchie/Discos/6/deepseek-v41-engram");
        if !golden_path.is_file()
            || !qwen_tok.is_file()
            || !engram_dir.join("engram_hash.safetensors").is_file()
        {
            eprintln!("[foreign_engram] skipping golden parity test (local artifacts not present)");
            return Ok(());
        }

        let bridge = DualTokenizerKeyBridge::load(qwen_tok, engram_dir)?;
        let raw = std::fs::read_to_string(golden_path)?;
        let doc: serde_json::Value = serde_json::from_str(&raw)?;
        let cases = doc["cases"].as_array().context("missing cases array")?;
        assert!(!cases.is_empty());

        for case in cases {
            let q_ids: Vec<i32> = case["qwen_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let (got_l1, got_l14) = bridge.qwen_ids_to_dual_rows(&q_ids);
            let exp_l1: Vec<u64> = case["layer1_rows"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()))
                .collect();
            let exp_l14: Vec<u64> = case["layer14_rows"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()))
                .collect();
            assert_eq!(got_l1, exp_l1, "Layer 1 mismatch for {:?}", case["text"]);
            assert_eq!(got_l14, exp_l14, "Layer 14 mismatch for {:?}", case["text"]);
        }
        Ok(())
    }

    #[test]
    fn foreign_engram_qwen_hist_rolling_window_and_copy_semantics() {
        let mut h = QwenHist::default();
        for i in 0..30i32 {
            h.push(100 + i);
        }
        assert_eq!(h.len as usize, FOREIGN_ENGRAM_ROLLING_WINDOW);
        assert_eq!(h.as_slice()[0], 106);
        assert_eq!(h.as_slice()[23], 129);
        let snap = h;
        h.push(999);
        assert_eq!(h.as_slice()[23], 999);
        // Rollback restores exact pre-verify state
        h = snap;
        assert_eq!(h.as_slice()[23], 129);
        h.clear();
        assert_eq!(h.len, 0);
    }
}
