// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 Pixtral Vision State, Bounded Sub-Batching & LRU Embed Cache.
//
// Features:
//   - Automatically enabled whenever `.1cw` arena contains `vision_encoder.patch_conv.weight`
//   - Zero hardcoded image count cap: sub-batches arbitrarily many images in chunks of
//     `<= MAX_VIT_SUBBATCH_MERGED_TOKENS` (4096) so `PixtralWorkspace` VRAM stays bounded
//   - Preserves `[IMG_BREAK]` (12) and `[IMG_END]` (13) `tok_embeddings` by filtering step
//     positions from `H_m * (W_m + 1)` down to the exact `H_m * W_m` `[IMG]` patch positions
//   - Supports TP1/TP2/TP4/TP8 sharded ViT execution + cross-prompt host FP16 `VisionEmbedCache`
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::{
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, PIXTRAL_DEFAULT_MERGE_SIZE, PIXTRAL_DEFAULT_NORM_EPS,
    PIXTRAL_DEFAULT_PATCH_SIZE, PIXTRAL_DEFAULT_ROPE_THETA, PixtralVisionConfig,
    PixtralVisionTower, PixtralWorkspace, RgbImage,
};
use onecat_weights::WeightArena;

use crate::VisionStepInput;
use crate::blocks::vision_bridge::{VisionCacheKey, VisionEmbedCache};

/// Max merged visual tokens per ViT GPU sub-batch (keeps ViT scratch bounded for unlimited images).
const MAX_VIT_SUBBATCH_MERGED_TOKENS: usize = 4096;

/// VRAM safety reserve for lazy `PixtralWorkspace` growth (256 MiB).
pub(super) const MISTRAL5_VISION_SCRATCH_RESERVE_BYTES: usize = 256 * 1024 * 1024;

/// Extracts the `merged_h * merged_w` `[IMG]` scatter positions from a Mistral 5 Pixtral
/// `VisionStepInput` whose `step_token_positions` covers either the full 2D grid
/// `merged_h * (merged_w + 1)` (with trailing `[IMG_BREAK]`/`[IMG_END]` per row) or a flat
/// `merged_h * merged_w` span.
pub(super) fn extract_pixtral_patch_positions(
    step_positions: &[i32],
    merged_h: usize,
    merged_w: usize,
) -> Result<Vec<i32>> {
    let flat_n = merged_h.saturating_mul(merged_w);
    let grid_n = merged_h.saturating_mul(merged_w.saturating_add(1));
    if step_positions.len() == flat_n {
        return Ok(step_positions.to_vec());
    }
    if step_positions.len() != grid_n {
        bail!(
            "Mistral 5 Pixtral vision span mismatch: step_token_positions.len()={} != {} (H={}x(W={}+1))",
            step_positions.len(),
            grid_n,
            merged_h,
            merged_w
        );
    }
    let row_stride = merged_w + 1;
    let mut out = Vec::with_capacity(flat_n);
    for r in 0..merged_h {
        let start = r * row_stride;
        out.extend_from_slice(&step_positions[start..start + merged_w]);
    }
    Ok(out)
}

/// Rank-local Pixtral Vision state owned by `Mistral5Rank`.
pub(super) struct Mistral5VisionState {
    tower: Option<PixtralVisionTower>,
    ws: PixtralWorkspace,
    cache: VisionEmbedCache,
    pending: Vec<VisionStepInput>,
    d_scatter_embeds: Option<DeviceBuffer>,
    cap_scatter_elems: usize,
    d_scatter_pos: Option<DeviceBuffer>,
    cap_scatter_pos: usize,
}

impl Mistral5VisionState {
    /// Auto-initializes Mistral 5 Pixtral vision tower from `arena` if vision tensors are present.
    pub(super) fn from_arena(arena: &WeightArena, tp_size: usize) -> Result<Self> {
        let cfg = PixtralVisionConfig {
            num_attention_heads: 16,
            patch_size: PIXTRAL_DEFAULT_PATCH_SIZE,
            merge_size: PIXTRAL_DEFAULT_MERGE_SIZE,
            max_image_edge: PIXTRAL_DEFAULT_MAX_IMAGE_EDGE,
            rope_theta: PIXTRAL_DEFAULT_ROPE_THETA,
            norm_eps: PIXTRAL_DEFAULT_NORM_EPS,
        };
        let tower = PixtralVisionTower::from_arena(arena, tp_size, &cfg)?;
        Ok(Self {
            tower,
            ws: PixtralWorkspace::default(),
            cache: VisionEmbedCache::default(),
            pending: Vec::new(),
            d_scatter_embeds: None,
            cap_scatter_elems: 0,
            d_scatter_pos: None,
            cap_scatter_pos: 0,
        })
    }

    #[inline]
    pub(super) fn has_vision(&self) -> bool {
        self.tower.is_some()
    }

    #[inline]
    pub(super) fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Stages multimodal inputs for the upcoming prefill step (zero GPU work on pure decode).
    pub(super) fn stage_prefill(
        &mut self,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
    ) -> Result<()> {
        self.pending.clear();
        if is_pure_decode || vision_inputs.is_empty() {
            return Ok(());
        }
        if self.tower.is_none() {
            bail!(
                "Mistral 5 received {} vision input(s) but this .1cw pack does not contain vision weights",
                vision_inputs.len()
            );
        }
        self.pending.extend(vision_inputs.iter().cloned());
        Ok(())
    }

    fn ensure_scatter_pos(&mut self, sess: &Session, count: usize) -> Result<&DeviceBuffer> {
        let n = count.max(1);
        if n > self.cap_scatter_pos || self.d_scatter_pos.is_none() {
            self.d_scatter_pos = Some(sess.alloc_buffer(n * 4)?);
            self.cap_scatter_pos = n;
        }
        self.d_scatter_pos
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Mistral5VisionState d_scatter_pos missing"))
    }

    fn ensure_scatter_embeds(&mut self, sess: &Session, elems: usize) -> Result<&DeviceBuffer> {
        let n = elems.max(1);
        if n > self.cap_scatter_elems || self.d_scatter_embeds.is_none() {
            self.d_scatter_embeds = Some(sess.alloc_buffer(n * 2)?);
            self.cap_scatter_elems = n;
        }
        self.d_scatter_embeds
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Mistral5VisionState d_scatter_embeds missing"))
    }

    /// Runs Pixtral ViT (only on cache misses, sub-batched for unlimited images) and scatters
    /// projected FP16 embeddings directly into `d_hidden` (`[num_tokens, text_hidden]`).
    pub(super) fn encode_and_scatter_if_pending(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        d_hidden: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending.is_empty() || num_tokens <= 0 {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let Some(ref tower) = self.tower else {
            bail!("Mistral 5 vision tower missing while scattering pending vision inputs");
        };
        let text_h = tower.text_hidden_size;
        let ps = tower.patch_size;
        let ms = tower.merge_size;

        struct PreparedItem<'a> {
            img: &'a RgbImage,
            key: VisionCacheKey,
            merged_tokens: usize,
            positions: Vec<i32>,
        }

        let mut items: Vec<PreparedItem<'_>> = Vec::with_capacity(pending.len());
        for vi in &pending {
            if !vi.video_frames.is_empty() {
                bail!(
                    "Mistral 5 vision currently supports static image inputs (video not enabled)"
                );
            }
            let (mh, mw) = match vi.grid_thw {
                Some([_, h, w]) if h > 0 && w > 0 => (h as usize, w as usize),
                _ => {
                    let mult = ps * ms;
                    if !vi.image.height.is_multiple_of(mult) || !vi.image.width.is_multiple_of(mult)
                    {
                        bail!(
                            "Mistral 5 vision image {}x{} missing grid_thw and not divisible by {mult}",
                            vi.image.height,
                            vi.image.width
                        );
                    }
                    (vi.image.height / mult, vi.image.width / mult)
                }
            };
            let positions = extract_pixtral_patch_positions(&vi.step_token_positions, mh, mw)?;
            if !positions.iter().any(|&p| p >= 0 && p < num_tokens) {
                continue;
            }
            let key = VisionCacheKey {
                content_hash: vi.content_hash,
                grid_thw: [1, mh as i32, mw as i32],
            };
            items.push(PreparedItem {
                img: vi.image.as_ref(),
                key,
                merged_tokens: mh * mw,
                positions,
            });
        }
        if items.is_empty() {
            return Ok(());
        }

        // 1. Scatter VisionEmbedCache hits directly (0 ViT compute, 0 TP AllReduce).
        let mut hit_embeds: Vec<u16> = Vec::new();
        let mut hit_pos: Vec<i32> = Vec::new();
        let mut miss_indices: Vec<usize> = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            let expected = it.merged_tokens * text_h;
            if let Some(cached) = self.cache.get(it.key)
                && cached.len() == expected
            {
                hit_embeds.extend_from_slice(cached);
                hit_pos.extend_from_slice(&it.positions);
            } else {
                miss_indices.push(idx);
            }
        }
        if !hit_pos.is_empty() {
            let n_hit = hit_pos.len();
            let d_emb = self.ensure_scatter_embeds(sess, hit_embeds.len())?;
            d_emb.copy_from_host_slice(&hit_embeds, stream)?;
            let emb_ptr = DevicePtr::from_buf(d_emb);
            let d_pos = self.ensure_scatter_pos(sess, n_hit)?;
            d_pos.copy_from_host_slice(&hit_pos, stream)?;
            let pos_ptr = DevicePtr::from_buf(d_pos);
            ops_vision::scatter_embed_fp16(
                emb_ptr,
                pos_ptr,
                d_hidden,
                n_hit as i32,
                num_tokens,
                text_h as i32,
                stream,
            )?;
        }

        // 2. Sub-batch cache misses into bounded `<= MAX_VIT_SUBBATCH_MERGED_TOKENS` chunks
        //    so unlimited images run with bounded VRAM on every rank in lockstep.
        let mut cur = 0usize;
        while cur < miss_indices.len() {
            let sb_start = cur;
            let mut sb_tokens = 0usize;
            while cur < miss_indices.len() {
                let next_t = items[miss_indices[cur]].merged_tokens;
                if sb_tokens > 0 && sb_tokens + next_t > MAX_VIT_SUBBATCH_MERGED_TOKENS {
                    break;
                }
                sb_tokens += next_t;
                cur += 1;
            }
            let chunk = &miss_indices[sb_start..cur];
            let chunk_imgs: Vec<&RgbImage> = chunk.iter().map(|&i| items[i].img).collect();
            let mut chunk_pos: Vec<i32> = Vec::with_capacity(sb_tokens);
            for &i in chunk {
                chunk_pos.extend_from_slice(&items[i].positions);
            }
            let (out_ptr, produced) = {
                let Some(ref tower) = self.tower else {
                    bail!("Mistral 5 vision tower missing");
                };
                tower.encode_batch(sess, comm, &mut self.ws, &chunk_imgs, stream)?
            };
            if produced != sb_tokens {
                bail!("PixtralVisionTower produced {produced} tokens != {sb_tokens} expected");
            }
            let d_pos = self.ensure_scatter_pos(sess, sb_tokens)?;
            d_pos.copy_from_host_slice(&chunk_pos, stream)?;
            let pos_ptr = DevicePtr::from_buf(d_pos);
            ops_vision::scatter_embed_fp16(
                out_ptr,
                pos_ptr,
                d_hidden,
                sb_tokens as i32,
                num_tokens,
                text_h as i32,
                stream,
            )?;

            // Populate bounded LRU cache for cross-prompt / chunked-prefill reuse.
            if self.cache.max_entries() > 0 {
                let mut host_fp16 = vec![0u16; sb_tokens * text_h];
                ops_mem::memcpy_d2h_slice_async(&mut host_fp16, out_ptr, stream)?;
                ops_mem::stream_sync(stream)?;
                let mut nan_n = 0usize;
                let mut inf_n = 0usize;
                for &bits in &host_fp16 {
                    if (bits & 0x7C00) == 0x7C00 {
                        if (bits & 0x03FF) != 0 {
                            nan_n += 1;
                        } else {
                            inf_n += 1;
                        }
                    }
                }
                if nan_n > 0 || inf_n > 0 {
                    tracing::warn!(
                        sb_tokens,
                        text_h,
                        nan_n,
                        inf_n,
                        images = chunk_imgs.len(),
                        "PixtralVisionTower produced non-finite FP16 embeddings"
                    );
                }
                let mut off = 0usize;
                for &i in chunk {
                    let it = &items[i];
                    let len = it.merged_tokens * text_h;
                    if len * 2 <= self.cache.max_bytes() {
                        self.cache.insert(
                            it.key,
                            it.merged_tokens,
                            text_h,
                            host_fp16[off..off + len].to_vec(),
                        );
                    }
                    off += len;
                }
            } else if cur < miss_indices.len() {
                // Ensure scatter finishes reading `d_proj_out` before next sub-batch overwrites it.
                ops_mem::stream_sync(stream)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_pixtral_patch_positions_strips_row_breaks_and_end() {
        // 2x3 merged grid -> 2 rows of 4 tokens: [p0, p1, p2, BRK, p3, p4, p5, END]
        let pos = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let out = extract_pixtral_patch_positions(&pos, 2, 3).unwrap();
        assert_eq!(out, vec![10, 11, 12, 14, 15, 16]);
    }

    #[test]
    fn extract_pixtral_patch_positions_preserves_chunk_boundary_negatives() {
        let pos = vec![-1, -1, 0, 1, 2, 3]; // 2x2 grid: row 0 = [-1, -1, 0(BRK)], row 1 = [1, 2, 3(END)]
        let out = extract_pixtral_patch_positions(&pos, 2, 2).unwrap();
        assert_eq!(out, vec![-1, -1, 1, 2]);
    }
}
