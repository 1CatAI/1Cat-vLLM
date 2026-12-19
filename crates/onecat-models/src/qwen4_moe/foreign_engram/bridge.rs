// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Foreign Engram key bridge: causal Qwen4 -> DeepSeek dual-tokenizer row keys.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use onecat_weights::{SafetensorsSource, WeightSource};
use tokenizers::Tokenizer;

use crate::deepseek_v41::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PAD_TOKEN_ID, DSV41_IMAGE_TOKEN_ID,
};

pub(crate) const FOREIGN_ENGRAM_ROLLING_WINDOW: usize = 24;
pub(super) const FOREIGN_ENGRAM_CONCAT_DIM: usize = DSV41_ENGRAM_HEADS * 256; // 6144
const LAG_CACHE_SHARDS: usize = 16;
const LAG_CACHE_SLOTS_PER_SHARD: usize = 4096; // 64K total memoized QwenHist -> lag-4 entries (~3 MB RAM)
pub(super) const MAX_FACTORIZED_RANK: usize = 512;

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
