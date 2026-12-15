// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Multimodal Vision Bridge (`VisionBridge`) & Bounded LRU `VisionEmbedCache`.

use std::collections::HashMap;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::{
    MediaStepItem, RgbImage, VisionTower, VisionTowerConfig, VisionWorkspace, fnv1a_64_image,
    smart_resize_grid,
};
use onecat_weights::WeightArena;

use crate::VisionStepInput;

/// Default maximum cached media entries in `VisionEmbedCache`.
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 64;

/// Default maximum host FP16 embedding memory budget in `VisionEmbedCache` (128 MiB).
pub const DEFAULT_VISION_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Maximum merged vision tokens encoded per ViT GPU sub-batch so arbitrarily many images
/// per request execute with bounded VisionWorkspace scratch VRAM (zero hardcoded image cap).
const MAX_VIT_SUBBATCH_MERGED_TOKENS: usize = 4096;

/// Canonical lookup key for a projected image or video embedding slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionCacheKey {
    pub content_hash: u64,
    pub grid_thw: [i32; 3],
}

#[derive(Debug, Clone)]
struct CachedVisionEmbed {
    embeds_fp16: Vec<u16>,
    last_used_tick: u64,
}

impl CachedVisionEmbed {
    #[inline]
    fn byte_len(&self) -> usize {
        self.embeds_fp16.len() * std::mem::size_of::<u16>()
    }
}

/// Bounded cross-prompt LRU cache for projected ViT FP16 embeddings keyed by `(content_hash, grid_thw)`.
///
/// Even when the system prompt changes (causing a KV RadixCache miss), matching images/videos hit
/// this cache and skip all ViT layers in `0 ms`, scattering cached FP16 embeddings directly into the
/// LLM hidden states.
#[derive(Debug, Clone)]
pub struct VisionEmbedCache {
    entries: HashMap<VisionCacheKey, CachedVisionEmbed>,
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl Default for VisionEmbedCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_VISION_CACHE_MAX_ENTRIES,
            DEFAULT_VISION_CACHE_MAX_BYTES,
        )
    }
}

impl VisionEmbedCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            max_bytes,
            used_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Looks up a cached FP16 embedding slice, updating LRU recency and hit/miss counters.
    pub fn get(&mut self, key: VisionCacheKey) -> Option<&[u16]> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = now;
            self.hits += 1;
            Some(entry.embeds_fp16.as_slice())
        } else {
            self.misses += 1;
            None
        }
    }

    /// Non-mutating lookup used after `get()` has already recorded recency and hit counts.
    #[inline]
    pub fn peek(&self, key: VisionCacheKey) -> Option<&[u16]> {
        self.entries.get(&key).map(|e| e.embeds_fp16.as_slice())
    }

    /// Inserts projected FP16 embeddings `[merged_tokens * hidden_size]` under `key`, evicting
    /// least-recently-used entries as needed to stay within `(max_entries, max_bytes)`.
    /// Returns `false` if the entry is invalid or larger than the total cache byte cap.
    pub fn insert(
        &mut self,
        key: VisionCacheKey,
        merged_tokens: usize,
        hidden_size: usize,
        embeds_fp16: Vec<u16>,
    ) -> bool {
        if key.content_hash == 0
            || merged_tokens == 0
            || hidden_size == 0
            || self.max_entries == 0
            || embeds_fp16.len() != merged_tokens.saturating_mul(hidden_size)
        {
            return false;
        }
        let bytes = embeds_fp16.len() * std::mem::size_of::<u16>();
        if bytes > self.max_bytes {
            return false;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.byte_len());
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.used_bytes.saturating_add(bytes) > self.max_bytes)
        {
            let lru_key = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(k, _)| *k);
            let Some(evict_k) = lru_key else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&evict_k) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.byte_len());
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(
            key,
            CachedVisionEmbed {
                embeds_fp16,
                last_used_tick: self.tick,
            },
        );
        true
    }
}

/// Optional external cache hook for projected image embeddings (device-resident override seam).
pub trait VisionEmbedCacheHook: Send {
    /// Looks up a previously projected image embedding on device by content hash.
    /// Returns `(device_ptr, merged_token_count)` on cache hit.
    fn lookup_device(&self, image_hash: u64) -> Option<(DevicePtr, usize)>;

    /// Records a newly encoded image embedding slice for subsequent reuse.
    fn record_device(
        &mut self,
        _image_hash: u64,
        _src_ptr: DevicePtr,
        _merged_tokens: usize,
        _hidden_size: i32,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }
}

enum ResolvedVisionItem {
    DeviceHit { ptr: DevicePtr, tokens: usize },
    HostHit { key: VisionCacheKey, tokens: usize },
    Miss { miss_idx: usize, tokens: usize },
}

fn resolve_cache_key(vi: &VisionStepInput, cfg: &VisionTowerConfig) -> VisionCacheKey {
    let content_hash = if vi.content_hash != 0 {
        vi.content_hash
    } else if !vi.video_frames.is_empty() {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for f in &vi.video_frames {
            h ^= fnv1a_64_image(f);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    } else {
        fnv1a_64_image(&vi.image)
    };
    let grid_thw = vi.grid_thw.unwrap_or_else(|| {
        let tp = cfg.temporal_patch_size.max(1);
        let factor = cfg.patch_size.saturating_mul(cfg.merge_size).max(1);
        let (img, t) = match vi.video_frames.first() {
            Some(first) => (first.as_ref(), vi.video_frames.len().div_ceil(tp)),
            None => (vi.image.as_ref(), 1),
        };
        let (mh, mw) = if img.height.is_multiple_of(factor) && img.width.is_multiple_of(factor) {
            (img.height / factor, img.width / factor)
        } else if let Ok(g) = smart_resize_grid(
            img.height,
            img.width,
            cfg.patch_size,
            cfg.merge_size,
            cfg.min_pixels,
            cfg.max_pixels,
        ) {
            (g.merged_h, g.merged_w)
        } else {
            (1, vi.step_token_positions.len() / t.max(1))
        };
        [t as i32, mh as i32, mw as i32]
    });
    VisionCacheKey {
        content_hash,
        grid_thw,
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_resolved_embeds(
    sess: &Session,
    ws: &mut VisionWorkspace,
    embed_cache: &VisionEmbedCache,
    resolved: &[ResolvedVisionItem],
    miss_host: Option<(&[u16], &[usize])>,
    total_tokens: usize,
    hidden: usize,
    stream: OnecatStream,
) -> Result<()> {
    ws.ensure_vision_embeds_capacity(sess, total_tokens, hidden)?;
    let dst_base = ws.vision_embeds_mut_ptr();
    let mut tok_off = 0usize;
    for item in resolved {
        match *item {
            ResolvedVisionItem::DeviceHit { ptr, tokens } => {
                ops_mem::memcpy_d2d_async(
                    dst_base.elem_add::<u16>(tok_off * hidden),
                    ptr,
                    tokens * hidden * 2,
                    stream,
                )?;
                tok_off += tokens;
            }
            ResolvedVisionItem::HostHit { key, tokens } => {
                let Some(slice) = embed_cache.peek(key) else {
                    bail!("VisionEmbedCache hit entry missing before upload");
                };
                ops_mem::memcpy_h2d_slice_async(
                    dst_base.elem_add::<u16>(tok_off * hidden),
                    slice,
                    stream,
                )?;
                tok_off += tokens;
            }
            ResolvedVisionItem::Miss { miss_idx, tokens } => {
                if let Some((host, offsets)) = miss_host {
                    let start = offsets[miss_idx] * hidden;
                    ops_mem::memcpy_h2d_slice_async(
                        dst_base.elem_add::<u16>(tok_off * hidden),
                        &host[start..start + tokens * hidden],
                        stream,
                    )?;
                }
                tok_off += tokens;
            }
        }
    }
    Ok(())
}

/// Consolidated VisionTower loader, cross-prompt `VisionEmbedCache`, multi-frame video encoder,
/// and `<|image_pad|>` / `<|video_pad|>` scatter injector.
pub struct VisionBridge {
    tower: Option<VisionTower>,
    workspace: Option<VisionWorkspace>,
    embed_cache: VisionEmbedCache,
    expected_text_hidden: i32,
    pending_vision_tokens: i32,
}

impl VisionBridge {
    /// Auto-loads `VisionTower` weights from `arena` when present (zero overhead for text-only models).
    pub fn from_arena(
        sess: &Session,
        arena: &WeightArena,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let tower = VisionTower::from_arena(sess, arena, stream)?;
        let workspace = if tower.is_some() {
            Some(VisionWorkspace::empty(sess)?)
        } else {
            None
        };
        Ok(Self {
            tower,
            workspace,
            embed_cache: VisionEmbedCache::default(),
            expected_text_hidden,
            pending_vision_tokens: 0,
        })
    }

    /// Loads `Some(VisionBridge)` only when `.1cw` contains `visual.*` weights; returns `Ok(None)`
    /// with zero allocations when absent.
    pub fn try_from_arena(
        sess: &Session,
        arena: &WeightArena,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if !onecat_vision::has_vision_weights(arena) {
            return Ok(None);
        }
        let bridge = Self::from_arena(sess, arena, expected_text_hidden, stream)?;
        if bridge.has_vision() {
            Ok(Some(bridge))
        } else {
            Ok(None)
        }
    }

    #[inline]
    pub fn has_vision(&self) -> bool {
        self.tower.is_some()
    }

    #[inline]
    pub fn pending_tokens(&self) -> i32 {
        self.pending_vision_tokens
    }

    #[inline]
    pub fn clear_pending(&mut self) {
        self.pending_vision_tokens = 0;
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.embed_cache.cache_hits()
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.embed_cache.cache_misses()
    }

    #[inline]
    pub fn embed_cache(&self) -> &VisionEmbedCache {
        &self.embed_cache
    }

    #[inline]
    pub fn embed_cache_mut(&mut self) -> &mut VisionEmbedCache {
        &mut self.embed_cache
    }

    /// Runs the SM70 VisionTower during prefill for uncached `vision_inputs` (skipping ViT entirely
    /// on `VisionEmbedCache` hits) and stages destination scatter positions in `workspace`.
    pub fn prepare_prefill(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        stream: OnecatStream,
    ) -> Result<i32> {
        self.prepare_prefill_with_cache(sess, is_pure_decode, vision_inputs, None, stream)
    }

    /// Same as `prepare_prefill`, also consulting an optional external `VisionEmbedCacheHook`
    /// ahead of the built-in bounded LRU `VisionEmbedCache`.
    pub fn prepare_prefill_with_cache(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        mut cache: Option<&mut dyn VisionEmbedCacheHook>,
        stream: OnecatStream,
    ) -> Result<i32> {
        self.pending_vision_tokens = 0;
        if is_pure_decode || vision_inputs.is_empty() {
            return Ok(0);
        }
        let (Some(vt), Some(ws)) = (self.tower.as_ref(), self.workspace.as_mut()) else {
            bail!(
                "received {} multimodal item(s) in prefill, but loaded .1cw pack has no VisionTower weights",
                vision_inputs.len()
            );
        };
        if vt.config().text_hidden_size as i32 != self.expected_text_hidden {
            bail!(
                "VisionTower out_hidden_size ({}) != model hidden_size ({})",
                vt.config().text_hidden_size,
                self.expected_text_hidden
            );
        }

        let hidden = self.expected_text_hidden as usize;
        let mut all_positions: Vec<i32> = Vec::new();
        let mut resolved: Vec<ResolvedVisionItem> = Vec::with_capacity(vision_inputs.len());
        let mut miss_entries: Vec<(usize, VisionCacheKey, usize)> = Vec::new();
        let mut total_miss_tokens = 0usize;
        let mut has_any_hit = false;

        for (i, vi) in vision_inputs.iter().enumerate() {
            let tokens = vi.step_token_positions.len();
            all_positions.extend_from_slice(&vi.step_token_positions);
            let key = resolve_cache_key(vi, vt.config());
            let expected_elems = tokens.saturating_mul(hidden);

            if let Some(ref ext) = cache
                && let Some((ptr, n_toks)) = ext.lookup_device(key.content_hash)
                && n_toks == tokens
            {
                has_any_hit = true;
                resolved.push(ResolvedVisionItem::DeviceHit { ptr, tokens });
                continue;
            }
            if let Some(cached) = self.embed_cache.get(key)
                && cached.len() == expected_elems
            {
                has_any_hit = true;
                resolved.push(ResolvedVisionItem::HostHit { key, tokens });
                continue;
            }

            let miss_idx = miss_entries.len();
            miss_entries.push((i, key, tokens));
            total_miss_tokens = total_miss_tokens.saturating_add(tokens);
            resolved.push(ResolvedVisionItem::Miss { miss_idx, tokens });
        }

        let total_tokens = all_positions.len();
        if total_tokens == 0 {
            return Ok(0);
        }

        // Fast path: 100% VisionEmbedCache hit — skip ALL ViT layers in 0 ms!
        if miss_entries.is_empty() {
            upload_resolved_embeds(
                sess,
                ws,
                &self.embed_cache,
                &resolved,
                None,
                total_tokens,
                hidden,
                stream,
            )?;
            ws.upload_vision_positions(sess, &all_positions, stream)?;
            self.pending_vision_tokens = total_tokens as i32;
            return Ok(self.pending_vision_tokens);
        }

        // Encode only cache misses (supporting both static images and multi-frame videos).
        let frame_refs: Vec<Vec<&RgbImage>> = miss_entries
            .iter()
            .map(|&(vi_idx, _, _)| {
                vision_inputs[vi_idx]
                    .video_frames
                    .iter()
                    .map(AsRef::as_ref)
                    .collect()
            })
            .collect();
        let mut media_items: Vec<MediaStepItem<'_>> = Vec::with_capacity(miss_entries.len());
        for (m_idx, &(vi_idx, _, tokens)) in miss_entries.iter().enumerate() {
            let vi = &vision_inputs[vi_idx];
            if !frame_refs[m_idx].is_empty() {
                media_items.push(MediaStepItem::Video {
                    frames: &frame_refs[m_idx],
                    expected_merged: tokens,
                });
            } else {
                media_items.push(MediaStepItem::Image {
                    image: vi.image.as_ref(),
                    expected_merged: tokens,
                });
            }
        }
        // Bounded ViT sub-batch path for large multi-image prompts (> 4096 merged tokens):
        // encodes arbitrarily many images without blowing VisionWorkspace VRAM!
        if miss_entries.len() > 1 && total_miss_tokens > MAX_VIT_SUBBATCH_MERGED_TOKENS {
            let mut miss_host = vec![0u16; total_miss_tokens.saturating_mul(hidden)];
            let mut miss_offsets: Vec<usize> = Vec::with_capacity(miss_entries.len());
            let mut m_off = 0usize;
            for &(_, _, m_toks) in &miss_entries {
                miss_offsets.push(m_off);
                m_off += m_toks;
            }
            let mut idx = 0usize;
            while idx < miss_entries.len() {
                let sb_start = idx;
                let mut sb_tokens = 0usize;
                while idx < miss_entries.len() {
                    let next_toks = miss_entries[idx].2;
                    if sb_tokens > 0 && sb_tokens + next_toks > MAX_VIT_SUBBATCH_MERGED_TOKENS {
                        break;
                    }
                    sb_tokens += next_toks;
                    idx += 1;
                }
                let batch = vt.prepare_step_media_batch(&media_items[sb_start..idx])?;
                if batch.total_merged_tokens != sb_tokens {
                    bail!(
                        "VisionTower sub-batch produced {} merged tokens != {} expected",
                        batch.total_merged_tokens,
                        sb_tokens
                    );
                }
                let sub_ptr = vt.encode_prepared(sess, ws, &batch, stream)?;
                let mut local_off = 0usize;
                for &(_, key, m_toks) in &miss_entries[sb_start..idx] {
                    if let Some(ref mut ext) = cache {
                        ext.record_device(
                            key.content_hash,
                            sub_ptr.elem_add::<u16>(local_off * hidden),
                            m_toks,
                            self.expected_text_hidden,
                            stream,
                        )?;
                    }
                    local_off += m_toks;
                }
                let dst_start = miss_offsets[sb_start] * hidden;
                let dst_end = dst_start + sb_tokens * hidden;
                ops_mem::memcpy_d2h_slice_async(
                    &mut miss_host[dst_start..dst_end],
                    sub_ptr,
                    stream,
                )?;
                ops_mem::stream_sync(stream)?;
            }
            upload_resolved_embeds(
                sess,
                ws,
                &self.embed_cache,
                &resolved,
                Some((&miss_host, &miss_offsets)),
                total_tokens,
                hidden,
                stream,
            )?;
            if self.embed_cache.max_entries() > 0 {
                for (m_idx, &(_, key, m_toks)) in miss_entries.iter().enumerate() {
                    let start = miss_offsets[m_idx] * hidden;
                    let end = start + m_toks * hidden;
                    if (end - start) * 2 <= self.embed_cache.max_bytes() {
                        self.embed_cache.insert(
                            key,
                            m_toks,
                            hidden,
                            miss_host[start..end].to_vec(),
                        );
                    }
                }
            }
            ws.upload_vision_positions(sess, &all_positions, stream)?;
            self.pending_vision_tokens = total_tokens as i32;
            return Ok(self.pending_vision_tokens);
        }

        let batch = vt.prepare_step_media_batch(&media_items)?;
        if batch.total_merged_tokens != total_miss_tokens {
            bail!(
                "VisionTower produced {} merged tokens != {} step_token_positions",
                batch.total_merged_tokens,
                total_miss_tokens
            );
        }
        let miss_out_ptr = vt.encode_prepared(sess, ws, &batch, stream)?;

        let mut miss_offsets: Vec<usize> = Vec::with_capacity(miss_entries.len());
        let mut m_off = 0usize;
        for &(_, key, m_toks) in &miss_entries {
            miss_offsets.push(m_off);
            if let Some(ref mut ext) = cache {
                ext.record_device(
                    key.content_hash,
                    miss_out_ptr.elem_add::<u16>(m_off * hidden),
                    m_toks,
                    self.expected_text_hidden,
                    stream,
                )?;
            }
            m_off += m_toks;
        }

        if !has_any_hit {
            // All misses: `ws.d_vision_embeds` is already contiguous & ready for scatter.
            // Optionally copy cacheable slices to host LRU cache with a single sync.
            if self.embed_cache.max_entries() > 0 && self.embed_cache.max_bytes() > 0 {
                let mut pending_cache: Vec<(VisionCacheKey, usize, Vec<u16>)> = Vec::new();
                for (m_idx, &(_, key, m_toks)) in miss_entries.iter().enumerate() {
                    let elems = m_toks.saturating_mul(hidden);
                    let bytes = elems.saturating_mul(2);
                    if key.content_hash != 0 && m_toks > 0 && bytes <= self.embed_cache.max_bytes()
                    {
                        let mut host = vec![0u16; elems];
                        ops_mem::memcpy_d2h_slice_async(
                            &mut host,
                            miss_out_ptr.elem_add::<u16>(miss_offsets[m_idx] * hidden),
                            stream,
                        )?;
                        pending_cache.push((key, m_toks, host));
                    }
                }
                if !pending_cache.is_empty() {
                    ops_mem::stream_sync(stream)?;
                    for (key, m_toks, host) in pending_cache {
                        self.embed_cache.insert(key, m_toks, hidden, host);
                    }
                }
            }
        } else {
            // Mixed hits + misses: read back misses and assemble ordered embeds BEFORE inserting
            // into LRU (so no active hit entry is evicted mid-assembly).
            let miss_host =
                ops_mem::read_device_vec::<u16>(miss_out_ptr, total_miss_tokens * hidden, stream)?;
            upload_resolved_embeds(
                sess,
                ws,
                &self.embed_cache,
                &resolved,
                Some((&miss_host, &miss_offsets)),
                total_tokens,
                hidden,
                stream,
            )?;
            if self.embed_cache.max_entries() > 0 {
                for (m_idx, &(_, key, m_toks)) in miss_entries.iter().enumerate() {
                    let start = miss_offsets[m_idx] * hidden;
                    let end = start + m_toks * hidden;
                    if (end - start) * 2 <= self.embed_cache.max_bytes() {
                        self.embed_cache.insert(
                            key,
                            m_toks,
                            hidden,
                            miss_host[start..end].to_vec(),
                        );
                    }
                }
            }
        }

        ws.upload_vision_positions(sess, &all_positions, stream)?;
        self.pending_vision_tokens = total_tokens as i32;
        Ok(self.pending_vision_tokens)
    }

    /// Scatters pending projected vision embeddings into `text_embeds_inout` `[num_tokens, hidden_size]`
    /// if any vision tokens were staged for this prefill step.
    #[inline]
    pub fn scatter_if_pending(
        &self,
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending_vision_tokens > 0
            && let Some(ref ws) = self.workspace
        {
            ops_vision::scatter_embed_fp16(
                ws.vision_embeds_ptr(),
                ws.vision_positions_ptr(),
                text_embeds_inout,
                self.pending_vision_tokens,
                num_text_tokens,
                self.expected_text_hidden,
                stream,
            )?;
        }
        Ok(())
    }

    /// One-shot encode (with `VisionEmbedCache` skip) and scatter into `text_embeds_inout`.
    pub fn encode_and_scatter(
        &mut self,
        sess: &Session,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        let count = self.prepare_prefill(sess, is_pure_decode, vision_inputs, stream)?;
        if count > 0 {
            self.scatter_if_pending(text_embeds_inout, num_text_tokens, stream)?;
            self.clear_pending();
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(content_hash: u64, grid_thw: [i32; 3]) -> VisionCacheKey {
        VisionCacheKey {
            content_hash,
            grid_thw,
        }
    }

    #[test]
    fn vision_embed_cache_lru_hits_misses_and_eviction() {
        let mut cache = VisionEmbedCache::new(2, 32);
        let (k1, k2, k3) = (
            mk(0x1111, [1, 2, 2]),
            mk(0x2222, [1, 2, 2]),
            mk(0x3333, [2, 2, 2]),
        );
        assert!(cache.get(k1).is_none());
        assert_eq!((cache.cache_hits(), cache.cache_misses()), (0, 1));

        assert!(cache.insert(k1, 2, 4, vec![1u16; 8]));
        assert!(cache.insert(k2, 2, 4, vec![2u16; 8]));
        assert_eq!((cache.len(), cache.used_bytes()), (2, 32));

        // Touch k1 so k2 becomes LRU (even when system prompt changes, k1 hits!).
        assert_eq!(cache.get(k1), Some([1u16; 8].as_slice()));
        assert_eq!((cache.cache_hits(), cache.cache_misses()), (1, 1));

        // Inserting k3 evicts k2 (LRU), preserving k1.
        assert!(cache.insert(k3, 2, 4, vec![3u16; 8]));
        assert_eq!((cache.len(), cache.used_bytes()), (2, 32));
        assert!(cache.peek(k1).is_some() && cache.peek(k2).is_none());
        assert_eq!(cache.peek(k3), Some([3u16; 8].as_slice()));

        // Oversized entry (> max_bytes) is rejected; distinct grid_thw misses.
        assert!(!cache.insert(mk(0x4444, [4, 4, 4]), 4, 8, vec![9u16; 32]));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(mk(0x1111, [1, 4, 4])).is_none());
        assert_eq!(cache.cache_misses(), 2);
    }

    #[test]
    fn vision_embed_cache_byte_budget_evicts_multiple_small_entries() {
        let mut cache = VisionEmbedCache::new(8, 24);
        let (k1, k2, k3) = (mk(1, [1, 1, 2]), mk(2, [1, 1, 2]), mk(3, [1, 2, 2]));
        assert!(cache.insert(k1, 2, 2, vec![10u16; 4]));
        assert!(cache.insert(k2, 2, 2, vec![20u16; 4]));
        assert!(cache.insert(k3, 2, 5, vec![30u16; 10]));
        assert_eq!((cache.len(), cache.used_bytes()), (1, 20));
        assert!(cache.peek(k1).is_none() && cache.peek(k2).is_none() && cache.peek(k3).is_some());
    }
}
