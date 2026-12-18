// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Multimodal RadixCache Prefix Keying & Chunked Prefill Vision Routing.

use std::sync::Arc;

use anyhow::Result;
use onecat_kv::{PrefixKey, PrefixMatch};
use onecat_models::VisionStepInput;

use crate::request::VisionImageInput;

use super::ContinuousScheduler;

#[inline]
pub(super) fn image_spans(images: &[VisionImageInput]) -> Vec<(usize, usize, u64)> {
    images.iter().map(VisionImageInput::token_span).collect()
}

/// Computes the canonical last full-block hash for `tokens` overlaid with `images`.
pub(super) fn last_block_hash_for_prefix(
    tokens: &[i32],
    images: &[VisionImageInput],
    tenant: u64,
    block_size: usize,
) -> Option<u64> {
    if block_size == 0 || tokens.len() < block_size {
        return None;
    }
    if images.is_empty() {
        return PrefixKey::from_tokens_for_lora(tokens, block_size, tenant)
            .as_slice()
            .last()
            .copied();
    }
    let spans = image_spans(images);
    PrefixKey::from_tokens_with_images_for_lora(tokens, &spans, block_size, tenant)
        .as_slice()
        .last()
        .copied()
}

/// Returns the longest token-level common prefix between two (possibly multimodal) prompts,
/// treating any `<|image_pad|>` span by its `content_hash` rather than placeholder token ID.
pub(super) fn common_multimodal_prefix_len(
    a_toks: &[i32],
    a_imgs: &[VisionImageInput],
    b_toks: &[i32],
    b_imgs: &[VisionImageInput],
) -> usize {
    if a_imgs.is_empty() && b_imgs.is_empty() {
        return a_toks
            .iter()
            .zip(b_toks.iter())
            .take_while(|(x, y)| x == y)
            .count();
    }
    let len = a_toks.len().min(b_toks.len());
    let mut matched = 0usize;
    while matched < len {
        let ha = image_hash_at(a_imgs, matched);
        let hb = image_hash_at(b_imgs, matched);
        let eq = match (ha, hb) {
            (Some(x), Some(y)) => x == y,
            (None, None) => a_toks[matched] == b_toks[matched],
            _ => false,
        };
        if !eq {
            break;
        }
        matched += 1;
    }
    matched
}

#[inline]
fn image_hash_at(images: &[VisionImageInput], pos: usize) -> Option<(u64, usize)> {
    images
        .iter()
        .find(|img| pos >= img.token_offset && pos < img.token_offset + img.num_vision_tokens)
        .map(|img| (img.effective_prefix_hash(), pos - img.token_offset))
}

/// Slices `[start..end)` from a sequence's precomputed 3D M-RoPE `[T, H, W]` coordinates for
/// chunked prefill (returns `None` when `seq_mrope` is `None` for zero-cost pure-text steps).
/// If `end > seq_mrope.len()`, trailing positions advance isotropically using the prompt's
/// final M-RoPE delta.
pub fn slice_chunk_mrope_positions(
    seq_mrope: Option<&[[i32; 3]]>,
    start: usize,
    end: usize,
) -> Option<Vec<[i32; 3]>> {
    let mrope = seq_mrope?;
    if start >= end {
        return Some(Vec::new());
    }
    if end <= mrope.len() {
        return Some(mrope[start..end].to_vec());
    }
    let mut out = Vec::with_capacity(end - start);
    let in_bounds_end = end.min(mrope.len());
    if start < in_bounds_end {
        out.extend_from_slice(&mrope[start..in_bounds_end]);
    }
    let base_delta = mrope
        .last()
        .map_or(0, |&[t, h, w]| t.max(h).max(w) + 1 - (mrope.len() as i32));
    for pos in start.max(mrope.len())..end {
        let p = (pos as i32) + base_delta;
        out.push([p, p, p]);
    }
    Some(out)
}

/// Collects uncached images whose `<|image_pad|>` span overlaps `[start..end)` of a prefill
/// chunk and computes each merged vision token's destination row inside the flattened step batch.
pub(super) fn collect_chunk_vision_inputs(
    images: &[VisionImageInput],
    start: usize,
    end: usize,
    seq_step_base: usize,
    out: &mut Vec<VisionStepInput>,
) {
    if images.is_empty() || start >= end {
        return;
    }
    for img in images {
        let img_start = img.token_offset;
        let img_end = img_start.saturating_add(img.num_vision_tokens);
        if img.num_vision_tokens == 0 || img_end <= start || img_start >= end {
            continue;
        }
        let mut step_token_positions = Vec::with_capacity(img.num_vision_tokens);
        for local_idx in 0..img.num_vision_tokens {
            let prompt_pos = img_start + local_idx;
            if prompt_pos >= start && prompt_pos < end {
                step_token_positions.push((seq_step_base + (prompt_pos - start)) as i32);
            } else {
                step_token_positions.push(-1);
            }
        }
        out.push(VisionStepInput {
            image: Arc::clone(&img.image),
            video_frames: img.video_frames.clone(),
            content_hash: img.content_hash,
            grid_thw: img.grid_thw,
            step_token_positions,
        });
    }
}

impl ContinuousScheduler {
    /// Peeks the longest resident RadixCache block-hash prefix (text or multimodal),
    /// always leaving at least 1 uncached token so logits are produced.
    pub(super) fn peek_resident_hashes(
        &self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Vec<u64> {
        if images.is_empty() {
            return self
                .kv_pool
                .peek_prefix_hashes_for_lora(prompt_tokens, tenant);
        }
        let bs = self.kv_pool.block_size();
        if bs == 0 || prompt_tokens.len() <= bs {
            return Vec::new();
        }
        let max_match = (prompt_tokens.len() - 1) / bs;
        let spans = image_spans(images);
        let key = PrefixKey::from_tokens_with_images_for_lora(
            &prompt_tokens[..max_match * bs],
            &spans,
            bs,
            tenant,
        );
        let matched = self.kv_pool.match_prefix_len(key.as_slice());
        key.as_slice()[..matched].to_vec()
    }

    pub(super) fn match_req_prefix_blocks(
        &self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> usize {
        if images.is_empty() {
            return self
                .kv_pool
                .match_prompt_prefix_blocks_for_lora(prompt_tokens, tenant);
        }
        self.peek_resident_hashes(prompt_tokens, images, tenant)
            .len()
    }

    pub(super) fn detect_kv_split_boundaries(
        &self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
    ) -> Vec<usize> {
        if images.is_empty() {
            return self
                .kv_pool
                .detect_split_boundaries_for_lora(prompt_tokens, tenant);
        }
        let bs = self.kv_pool.block_size();
        if bs == 0 || prompt_tokens.len() <= bs {
            return Vec::new();
        }
        let max_blocks = (prompt_tokens.len() - 1) / bs;
        let spans = image_spans(images);
        let key = PrefixKey::from_tokens_with_images_for_lora(
            &prompt_tokens[..max_blocks * bs],
            &spans,
            bs,
            tenant,
        );
        self.kv_pool
            .detect_split_boundaries_for_keys(key.as_slice())
    }

    pub(super) fn register_kv_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
        max_blocks: usize,
    ) -> Result<PrefixMatch> {
        if images.is_empty() {
            return self.kv_pool.register_sequence_with_limit_for_lora(
                seq_id,
                prompt_tokens,
                max_blocks,
                tenant,
            );
        }
        let bs = self.kv_pool.block_size();
        let max_match = if max_blocks > 0 && prompt_tokens.len() > bs {
            ((prompt_tokens.len() - 1) / bs).min(max_blocks)
        } else {
            0
        };
        let key = if max_match > 0 {
            let spans = image_spans(images);
            PrefixKey::from_tokens_with_images_for_lora(
                &prompt_tokens[..max_match * bs],
                &spans,
                bs,
                tenant,
            )
        } else {
            PrefixKey::default()
        };
        self.kv_pool.register_sequence_with_key_for_lora(
            seq_id,
            &key,
            prompt_tokens.len(),
            max_match,
            tenant,
        )
    }
}

/// Commits newly completed full blocks of `seq_id` (up to `kv_len` accepted KV slots)
/// into `kv_pool` (text or multimodal key).
pub(super) fn commit_kv_prefix(
    kv_pool: &mut onecat_kv::PagedKvPool,
    seq_id: u64,
    all_tokens: &[i32],
    kv_len: usize,
    images: &[VisionImageInput],
) {
    if kv_len == 0 {
        return;
    }
    let valid_len = kv_len.min(all_tokens.len());
    let valid_tokens = &all_tokens[..valid_len];
    if images.is_empty() {
        kv_pool.commit_prefix_blocks(seq_id, valid_tokens);
        return;
    }
    let spans = image_spans(images);
    let key = PrefixKey::from_tokens_with_images_for_lora(
        valid_tokens,
        &spans,
        kv_pool.block_size(),
        kv_pool.sequence_lora_hash(seq_id).unwrap_or_default(),
    );
    kv_pool.commit_prefix_key(seq_id, &key);
}

/// Commits full KV blocks after a decode or post-sample step.
///
/// On Hybrid GDN models (`hybrid_active`), decode steps never save a GDN checkpoint; committing
/// uncheckpointed decode/tail blocks into `RadixCache` would leave dangling blocks past the last
/// GDN checkpoint that future sequences can never hit yet would silently adopt via
/// `commit_new_keys` canonicalization (mixing mismatched KV blocks with fresh GDN state).
pub(super) fn commit_decode_kv_prefix(
    kv_pool: &mut onecat_kv::PagedKvPool,
    hybrid_active: bool,
    seq: &super::ActiveSequence,
) {
    if !hybrid_active {
        commit_kv_prefix(
            kv_pool,
            seq.req.id,
            &seq.all_tokens,
            seq.kv_len,
            &seq.req.vision_images,
        );
    }
}

/// Commits full KV blocks after a prefill chunk.
///
/// Pure-attention models (`!hybrid_active`) commit every completed full block (`seq.kv_len`).
/// Hybrid GDN models ONLY commit KV blocks up to a planned GDN checkpoint in `pending_gdn_saves`
/// so uncheckpointed prompt tails (`prompt_len <= block_size` or post-replay tails) and aborted
/// chunks never linger as dangling `RadixCache` leaves.
pub(super) fn commit_prefill_kv_prefix(
    kv_pool: &mut onecat_kv::PagedKvPool,
    hybrid_active: bool,
    seq: &super::ActiveSequence,
    pending_gdn_saves: &[(u64, usize, i32, u64, onecat_kv::CheckpointTier)],
) {
    let commit_len = if !hybrid_active {
        seq.kv_len
    } else {
        pending_gdn_saves
            .iter()
            .find(|&&(sid, _, _, _, _)| sid == seq.req.id)
            .map_or(0, |&(_, tc, _, _, _)| tc.min(seq.kv_len))
    };
    commit_kv_prefix(
        kv_pool,
        seq.req.id,
        &seq.all_tokens,
        commit_len,
        &seq.req.vision_images,
    );
}

#[cfg(test)]
mod tests {
    use onecat_kv::PagedKvPool;
    use onecat_vision::{RgbImage, fnv1a_64_image};
    use tokenizers::Tokenizer;
    use tokio::sync::mpsc;

    use super::*;
    use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
    use crate::scheduler::ScheduledWork;

    fn dummy_tokenizer() -> Tokenizer {
        let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn make_mm_req(
        id: u64,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
    ) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens,
                vision_images,
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 1,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                priority: 0,
                cancel: CancellationToken::new(),
                tx,
            },
            rx,
        )
    }

    #[test]
    fn multimodal_radix_cache_isolates_images_and_skips_vit_on_turn2_hit() {
        let tok = dummy_tokenizer();
        let kv = PagedKvPool::new(32, 4, true);
        let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![63]);

        // Two visually distinct 32x32 images (each = 1 merged token or 4 merged tokens for 64x64).
        let img_red = RgbImage::solid(64, 64, [255, 0, 0]).unwrap();
        let img_blue = RgbImage::solid(64, 64, [0, 0, 255]).unwrap();
        let hash_red = fnv1a_64_image(&img_red);
        let hash_blue = fnv1a_64_image(&img_blue);
        assert_ne!(hash_red, hash_blue);

        // Prompt structure (12 tokens, block_size=4):
        //   [0..4): text prefix [1, 2, 3, 248053]
        //   [4..8): 4x <|image_pad|> (248056)
        //   [8..12): text suffix [248054, 10, 11, 12]
        let prompt_t1 = vec![
            1, 2, 3, 248053, 248056, 248056, 248056, 248056, 248054, 10, 11, 12,
        ];
        let v_red = VisionImageInput::new(img_red.clone(), hash_red, 4, 4);
        let (req1, _rx1) = make_mm_req(1, prompt_t1.clone(), vec![v_red]);
        sched.enqueue(req1);

        // Turn 1 (cold): runs ViT with exact step positions [4, 5, 6, 7].
        let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step 1");
        };
        assert_eq!(s1.input.num_tokens, 12);
        assert_eq!(s1.input.vision_inputs.len(), 1);
        assert_eq!(
            s1.input.vision_inputs[0].step_token_positions,
            vec![4, 5, 6, 7]
        );
        sched.commit_step(&s1, &[5], &tok);

        // Request 2: IDENTICAL token IDs (same <|image_pad|> 248056!), DIFFERENT image (blue).
        // Must ONLY reuse block 0 [0..4) (text prefix), NEVER collide on image block 1 [4..8)!
        let v_blue = VisionImageInput::new(img_blue, hash_blue, 4, 4);
        let (req2, _rx2) = make_mm_req(2, prompt_t1, vec![v_blue]);
        sched.enqueue(req2);
        let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step 2");
        };
        assert_eq!(s2.input.num_tokens, 8); // [4..12) uncached!
        assert_eq!(s2.input.positions[0], 4);
        assert_eq!(s2.input.vision_inputs.len(), 1);
        assert_eq!(
            s2.input.vision_inputs[0].step_token_positions,
            vec![0, 1, 2, 3]
        );
        sched.commit_step(&s2, &[6], &tok);

        // Turn 2: SAME red image + follow-up question tokens [20, 21, 22]!
        // Blocks [0..4) and [4..8) (entire image!) MUST HIT RadixCache -> ViT SKIPPED (empty)!
        let prompt_t2 = vec![
            1, 2, 3, 248053, 248056, 248056, 248056, 248056, 248054, 20, 21, 22,
        ];
        let v_red_t2 = VisionImageInput::new(img_red, hash_red, 4, 4);
        let (req3, _rx3) = make_mm_req(3, prompt_t2, vec![v_red_t2]);
        sched.enqueue(req3);
        let ScheduledWork::Standard(s3) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step 3");
        };
        assert_eq!(s3.input.num_tokens, 4); // [8..12) only!
        assert_eq!(s3.input.positions, vec![8, 9, 10, 11]);
        assert!(
            s3.input.vision_inputs.is_empty(),
            "Turn 2 same-image hit must skip ViT completely!"
        );
        sched.commit_step(&s3, &[7], &tok);
    }

    #[test]
    fn chunked_prefill_splits_image_positions_cleanly() {
        let img = RgbImage::solid(64, 64, [10, 20, 30]).unwrap();
        let v = VisionImageInput::new(img, 0x1234, 6, 4); // image covers prompt [6..10)
        let mut chunk0 = Vec::new();
        collect_chunk_vision_inputs(std::slice::from_ref(&v), 0, 8, 0, &mut chunk0);
        assert_eq!(chunk0.len(), 1);
        assert_eq!(chunk0[0].step_token_positions, vec![6, 7, -1, -1]);

        let mut chunk1 = Vec::new();
        collect_chunk_vision_inputs(&[v], 8, 12, 2, &mut chunk1);
        assert_eq!(chunk1.len(), 1);
        assert_eq!(chunk1[0].step_token_positions, vec![-1, -1, 2, 3]);
    }

    #[test]
    fn multiframe_video_chunk_routing_and_3d_mrope_slicing() {
        // 3 frames -> temporal_patch_size=2 => grid_t=2; 64x64 => 2x2 merged => 8 video tokens.
        let f0 = Arc::new(RgbImage::solid(64, 64, [255, 0, 0]).unwrap());
        let f1 = Arc::new(RgbImage::solid(64, 64, [0, 255, 0]).unwrap());
        let f2 = Arc::new(RgbImage::solid(64, 64, [0, 0, 255]).unwrap());
        let grid_thw = [2, 2, 2];
        // Prompt len 14: text [0..3), video [3..11), trailing text [11..14).
        let video =
            VisionImageInput::new_video(vec![f0, f1, f2], grid_thw, 0xCAFE_BABE, 3, 8).unwrap();

        let (mrope, delta) = onecat_vision::build_mrope_3d_positions(14, &[(3, grid_thw)]);
        assert_eq!(mrope.len(), 14);
        assert_eq!(delta, -6);

        // Pure text returns None with zero allocation.
        assert!(slice_chunk_mrope_positions(None, 0, 8).is_none());

        // Chunk 0: [0..7) covers text [0..3) and first 4 video tokens [3..7) (t=0 slice).
        let mut chunk0_vis = Vec::new();
        collect_chunk_vision_inputs(std::slice::from_ref(&video), 0, 7, 0, &mut chunk0_vis);
        assert_eq!(chunk0_vis.len(), 1);
        assert_eq!(chunk0_vis[0].video_frames.len(), 3);
        assert_eq!(chunk0_vis[0].grid_thw, Some([2, 2, 2]));
        assert_eq!(chunk0_vis[0].content_hash, 0xCAFE_BABE);
        assert_eq!(
            chunk0_vis[0].step_token_positions,
            vec![3, 4, 5, 6, -1, -1, -1, -1]
        );
        let c0_mrope = slice_chunk_mrope_positions(Some(&mrope), 0, 7).unwrap();
        assert_eq!(
            c0_mrope,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [3, 3, 4],
                [3, 4, 3],
                [3, 4, 4],
            ]
        );

        // Chunk 1: [7..14) covers second 4 video tokens [7..11) (t=1 slice) + trailing text [11..14).
        let mut chunk1_vis = Vec::new();
        collect_chunk_vision_inputs(std::slice::from_ref(&video), 7, 14, 5, &mut chunk1_vis);
        assert_eq!(chunk1_vis.len(), 1);
        assert_eq!(
            chunk1_vis[0].step_token_positions,
            vec![-1, -1, -1, -1, 5, 6, 7, 8]
        );
        let c1_mrope = slice_chunk_mrope_positions(Some(&mrope), 7, 14).unwrap();
        assert_eq!(
            c1_mrope,
            vec![
                [4, 3, 3],
                [4, 3, 4],
                [4, 4, 3],
                [4, 4, 4],
                [5, 5, 5],
                [6, 6, 6],
                [7, 7, 7],
            ]
        );

        // Trailing slice past prompt end advances with exact M-RoPE delta (-6): pos 14 -> 8, pos 15 -> 9.
        let tail = slice_chunk_mrope_positions(Some(&mrope), 13, 16).unwrap();
        assert_eq!(tail, vec![[7, 7, 7], [8, 8, 8], [9, 9, 9]]);
    }

    #[test]
    fn same_image_under_different_grid_thw_never_collides_in_radix_or_common_prefix() {
        let tok = dummy_tokenizer();
        let kv = PagedKvPool::new(32, 4, true);
        let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![63]);

        let img = RgbImage::solid(64, 64, [200, 100, 50]).unwrap();
        let raw_hash = fnv1a_64_image(&img);

        // Prompt with 16 vision tokens [4..20) under grid [1, 4, 4] vs grid [1, 2, 8].
        let mut prompt = vec![1, 2, 3, 248053];
        prompt.extend(std::iter::repeat_n(248056, 16));
        prompt.extend([248054, 10, 11, 12]);

        let mut v_4x4 = VisionImageInput::new(img.clone(), raw_hash, 4, 16);
        v_4x4.grid_thw = Some([1, 4, 4]);
        let mut v_2x8 = VisionImageInput::new(img.clone(), raw_hash, 4, 16);
        v_2x8.grid_thw = Some([1, 2, 8]);

        // common_multimodal_prefix_len MUST stop right before the image span (at offset 4)!
        assert_eq!(
            common_multimodal_prefix_len(
                &prompt,
                std::slice::from_ref(&v_4x4),
                &prompt,
                std::slice::from_ref(&v_2x8),
            ),
            4
        );

        // Turn 1: cache grid [1, 4, 4].
        let (r1, _rx1) = make_mm_req(1, prompt.clone(), vec![v_4x4]);
        sched.enqueue(r1);
        let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
            panic!("expected prefill 1");
        };
        assert_eq!(s1.input.num_tokens, 24);
        assert_eq!(s1.input.vision_inputs.len(), 1);
        sched.commit_step(&s1, &[5], &tok);

        // Request 2: SAME image bytes & SAME token count (16), DIFFERENT grid_thw [1, 2, 8]!
        // Must ONLY reuse text block [0..4), NEVER collide on image blocks [4..20)!
        let (r2, _rx2) = make_mm_req(2, prompt.clone(), vec![v_2x8]);
        sched.enqueue(r2);
        let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
            panic!("expected prefill 2");
        };
        assert_eq!(s2.input.num_tokens, 20);
        assert_eq!(s2.input.positions[0], 4);
        assert_eq!(s2.input.vision_inputs.len(), 1);
        sched.commit_step(&s2, &[6], &tok);

        // Request 3: SAME image resized to 4 tokens [4..8) with grid [1, 2, 2] ->
        // MUST NOT collide with [4..8) prefix of the 16-token grid [1, 4, 4]!
        let prompt_small = vec![
            1, 2, 3, 248053, 248056, 248056, 248056, 248056, 248054, 10, 11, 12,
        ];
        let mut v_2x2 = VisionImageInput::new(img, raw_hash, 4, 4);
        v_2x2.grid_thw = Some([1, 2, 2]);
        let (r3, _rx3) = make_mm_req(3, prompt_small, vec![v_2x2]);
        sched.enqueue(r3);
        let ScheduledWork::Standard(s3) = sched.schedule_next().unwrap() else {
            panic!("expected prefill 3");
        };
        assert_eq!(s3.input.num_tokens, 8);
        assert_eq!(s3.input.positions[0], 4);
        assert_eq!(s3.input.vision_inputs.len(), 1);
        sched.commit_step(&s3, &[7], &tok);
    }
}
