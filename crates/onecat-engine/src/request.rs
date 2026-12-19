// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Request, SamplingParams, CancellationToken & GenerationHandle.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use onecat_vision::RgbImage;
use tokio::sync::mpsc;

/// Incremental token-level grammar/JSON mask evaluated before sampling each generated token.
/// Receives the sequence's already-generated decoded text `prefix` and `vocab_size`, returning
/// a byte mask (`1` = allowed, `0` = disallowed) of length `vocab_size`, or `None` when
/// unconstrained (e.g. during `<think>...</think>` reasoning before structured output begins).
pub trait TokenMaskProvider: Send + Sync {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>>;

    /// Compact `u32` bitmask (`bit (v & 31)` of `bits[v >> 5]`: `1` = allowed, `0` = disallowed)
    /// consumed directly on GPU by `onecat_apply_penalties_and_mask_fp16`. Structured-output
    /// backends (e.g. `llguidance`) may override this directly to avoid byte-mask expansion.
    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        let bytes = self.allowed_token_mask(prefix, vocab_size)?;
        let words = vocab_size.div_ceil(32);
        let mut bits = vec![0u32; words];
        for (i, &b) in bytes.iter().take(vocab_size).enumerate() {
            if b != 0 {
                bits[i >> 5] |= 1u32 << (i & 31);
            }
        }
        Some(bits)
    }

    /// Deterministic Jump-Forward tokens guaranteed by the grammar at `prefix`
    /// (empty when >= 2 tokens are allowed or unconstrained).
    fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
        Vec::new()
    }

    /// Speculative verify bitmasks for `[prefix, prefix + d0, prefix + d0 + d1, ...]`
    /// (`len == draft_tokens.len() + 1`, each entry `Option<Vec<u32>>` of length `vocab_size.div_ceil(32)`).
    /// Returns `None` if unconstrained across all verify positions.
    fn spec_verify_bitmasks(
        &self,
        _prefix: &str,
        _draft_tokens: &[i32],
        _vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        None
    }

    /// Returns `true` iff this provider enforces constraints during speculative verify rounds
    /// via [`Self::spec_verify_bitmasks`]. Providers that only implement single-step masking
    /// (e.g. stateful thinking-budget counters) return `false` so the scheduler stays on 1-token
    /// decode instead of bypassing the mask during MTP rounds.
    fn supports_spec_verify(&self, prefix: &str) -> bool {
        self.spec_verify_bitmasks(prefix, &[], 1).is_some()
            || (!prefix.contains("</think>")
                && self.spec_verify_bitmasks("</think>", &[], 1).is_some())
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: usize,
    pub stop_token_ids: Vec<i32>,
    pub stop_strings: Vec<String>,
    pub seed: u64,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub min_p: f32,
    pub logit_bias: Vec<(i32, f32)>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub n: usize,
    /// Optional stable caller/session fingerprint (hashed from OpenAI `user` / `session_id` or
    /// Anthropic `metadata.user_id`) for SGLang-style per-session 2-turn soft radix protection.
    pub session_id: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            max_tokens: 256,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            seed: 42,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            min_p: 0.0,
            logit_bias: Vec::new(),
            logprobs: false,
            top_logprobs: 0,
            n: 1,
            session_id: None,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    #[inline]
    pub fn has_penalties_or_bias(&self) -> bool {
        (self.repetition_penalty != 1.0 && self.repetition_penalty > 0.0)
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || !self.logit_bias.is_empty()
    }

    #[inline]
    pub fn is_pure_greedy(&self) -> bool {
        self.is_greedy()
            && !self.has_penalties_or_bias()
            && !self.logprobs
            && self.top_logprobs == 0
    }
}

/// Maximum number of per-token `top_logprobs` entries supported by the GPU sparse Top-K sampler.
pub const MAX_TOP_LOGPROBS: usize = 20;

/// Optional exact full-vocab log-probability metadata produced alongside a sampled token
/// by the GPU sparse Top-K sampler (`onecat_tp_merge_topk_and_sample` / `onecat_spec_rejection_sample_topk`).
#[derive(Debug, Clone)]
pub struct TokenLogprobInfo {
    pub logprob: f32,
    pub top_logprobs: Vec<(i32, f32)>,
}

/// Lock-free cancellation token shared between HTTP handler and engine scheduler.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    #[inline]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    #[inline]
    pub fn raw_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    CapacityExceeded,
    InternalError,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "stop",
            Self::CapacityExceeded | Self::InternalError => "error",
        }
    }

    #[inline]
    pub fn is_capacity_error(self) -> bool {
        matches!(self, Self::CapacityExceeded)
    }

    #[inline]
    pub fn is_internal_error(self) -> bool {
        matches!(self, Self::InternalError)
    }

    #[inline]
    pub fn is_error(self) -> bool {
        matches!(self, Self::CapacityExceeded | Self::InternalError)
    }
}

/// Per-request timing and speculative-decoding telemetry attached to the terminal `TokenOutput`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestTelemetry {
    pub queue_s: f64,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub inference_s: f64,
    pub ttft_s: f64,
    pub num_spec_steps: usize,
    pub num_draft_tokens: usize,
    pub num_accepted_draft_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct TokenOutput {
    pub token_id: i32,
    pub text_delta: String,
    pub finish_reason: Option<FinishReason>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub logprob_info: Option<TokenLogprobInfo>,
    /// Exact stop sequence string that triggered `FinishReason::Stop`, if any.
    pub matched_stop: Option<String>,
    /// Per-request timings and speculative decoding counters (populated on terminal token).
    pub telemetry: Option<Box<RequestTelemetry>>,
}

/// Decoded multimodal image (or multi-frame video clip) attached to a `GenerateRequest`
/// with its exact `<|image_pad|>` / `<|video_pad|>` span.
#[derive(Debug, Clone)]
pub struct VisionImageInput {
    pub image: Arc<RgbImage>,
    /// Optional multi-frame video frames (len >= 2 for real `temporal_patch_size = 2` pairing;
    /// empty for single static image, in which case `image` is used).
    pub video_frames: Vec<Arc<RgbImage>>,
    /// Optional explicit `[T, H_merged, W_merged]` post-merge grid for 3D M-RoPE.
    pub grid_thw: Option<[i32; 3]>,
    pub content_hash: u64,
    pub token_offset: usize,
    pub num_vision_tokens: usize,
}

impl VisionImageInput {
    pub fn new(
        image: RgbImage,
        content_hash: u64,
        token_offset: usize,
        num_vision_tokens: usize,
    ) -> Self {
        Self {
            image: Arc::new(image),
            video_frames: Vec::new(),
            grid_thw: None,
            content_hash,
            token_offset,
            num_vision_tokens,
        }
    }

    pub fn new_video(
        frames: Vec<Arc<RgbImage>>,
        grid_thw: [i32; 3],
        content_hash: u64,
        token_offset: usize,
        num_vision_tokens: usize,
    ) -> Result<Self> {
        let first = frames
            .first()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("video input must contain at least 1 frame"))?;
        Ok(Self {
            image: first,
            video_frames: frames,
            grid_thw: Some(grid_thw),
            content_hash,
            token_offset,
            num_vision_tokens,
        })
    }

    pub fn from_rgb_bytes(
        rgb_bytes: Vec<u8>,
        width: u32,
        height: u32,
        content_hash: u64,
        token_offset: usize,
        num_vision_tokens: usize,
    ) -> Result<Self> {
        let img = RgbImage::new(width as usize, height as usize, rgb_bytes)?;
        Ok(Self::new(
            img,
            content_hash,
            token_offset,
            num_vision_tokens,
        ))
    }

    /// Effective multimodal prefix hash mixing `content_hash`, `num_vision_tokens`,
    /// `video_frames.len()`, and `grid_thw` so resizing or re-gridding the same raw image
    /// never collides in `RadixCache`.
    #[inline]
    pub fn effective_prefix_hash(&self) -> u64 {
        const FNV_PRIME: u64 = 1099511628211;
        let mix_bytes = |mut h: u64, bytes: &[u8]| -> u64 {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        };
        let mut h = self.content_hash;
        h = mix_bytes(h, &(self.num_vision_tokens as u64).to_le_bytes());
        h = mix_bytes(h, &(self.video_frames.len() as u64).to_le_bytes());
        match self.grid_thw {
            Some([t, gh, gw]) => {
                h = mix_bytes(h, &[1u8]);
                h = mix_bytes(h, &t.to_le_bytes());
                h = mix_bytes(h, &gh.to_le_bytes());
                h = mix_bytes(h, &gw.to_le_bytes());
            }
            None => {
                h = mix_bytes(h, &[0u8]);
            }
        }
        h
    }

    #[inline]
    pub fn token_span(&self) -> (usize, usize, u64) {
        (
            self.token_offset,
            self.token_offset.saturating_add(self.num_vision_tokens),
            self.effective_prefix_hash(),
        )
    }
}

pub struct GenerateRequest {
    pub lora_adapter: Option<crate::engine::LoraAdapter>,
    pub id: u64,
    pub prompt_tokens: Vec<i32>,
    pub vision_images: Vec<VisionImageInput>,
    /// Optional 3D M-RoPE `[T, H, W]` coordinates for each prompt token (`len == prompt_tokens.len()`);
    /// `None` for pure text (zero overhead).
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    /// 1D M-RoPE position delta (`rope_pos = kv_pos + mrope_position_delta`) applied to decode,
    /// jump-forward, and speculative draft/verify steps following a multimodal prompt (`0` for text).
    pub mrope_position_delta: i32,
    pub sampling: SamplingParams,
    pub token_mask: Option<Arc<dyn TokenMaskProvider>>,
    /// Optional sibling leader request ID for `n > 1` read-only co-prefill sharing.
    /// Followers wait until the leader commits `[0..replay_end)` into RadixCache (and
    /// HybridPrefixCache) instead of duplicating cold prefill, then share read-only prefix blocks.
    pub prefix_leader_id: Option<u64>,
    pub cancel: CancellationToken,
    pub tx: mpsc::UnboundedSender<TokenOutput>,
}

impl GenerateRequest {
    pub(crate) fn lora_hash(&self) -> u64 {
        self.lora_adapter.as_ref().map_or(0, |a| a.cache_id())
    }
}

/// Consumer handle returned by `OnecatEngine::submit`.
/// Automatically triggers upstream request cancellation if dropped before completion
/// (e.g., when an SSE HTTP client disconnects).
pub struct GenerationHandle {
    pub request_id: u64,
    rx: mpsc::UnboundedReceiver<TokenOutput>,
    cancel: CancellationToken,
    finished: bool,
}

impl GenerationHandle {
    pub(crate) fn new(
        request_id: u64,
        rx: mpsc::UnboundedReceiver<TokenOutput>,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            request_id,
            rx,
            cancel,
            finished: false,
        }
    }

    /// Constructs a `GenerationHandle` backed by an external token channel (used by
    /// downstream serving handlers and deterministic fault-injection tests).
    pub fn from_channel(
        request_id: u64,
        rx: mpsc::UnboundedReceiver<TokenOutput>,
        cancel: CancellationToken,
    ) -> Self {
        Self::new(request_id, rx, cancel)
    }

    pub async fn next_token(&mut self) -> Option<TokenOutput> {
        let item = self.rx.recv().await;
        if let Some(ref tok) = item {
            if tok.finish_reason.is_some() {
                self.finished = true;
            }
        } else {
            self.finished = true;
        }
        item
    }

    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

impl Drop for GenerationHandle {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyMask(Vec<u8>);
    impl TokenMaskProvider for DummyMask {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            let mut out = vec![0u8; vocab_size];
            for (i, &v) in self.0.iter().take(vocab_size).enumerate() {
                out[i] = v;
            }
            Some(out)
        }
    }

    #[test]
    fn sampling_params_defaults_and_bitmask_packing() {
        let p = SamplingParams::default();
        assert_eq!(p.repetition_penalty, 1.0);
        assert_eq!(p.presence_penalty, 0.0);
        assert_eq!(p.frequency_penalty, 0.0);
        assert_eq!(p.min_p, 0.0);
        assert!(p.logit_bias.is_empty());
        assert!(!p.logprobs);
        assert_eq!(p.top_logprobs, 0);
        assert_eq!(p.n, 1);
        assert!(p.is_pure_greedy());

        let mut bytes = vec![0u8; 66];
        bytes[0] = 1;
        bytes[31] = 1;
        bytes[32] = 1;
        bytes[65] = 1;
        let bits = DummyMask(bytes).allowed_token_bitmask("", 66).unwrap();
        assert_eq!(bits.len(), 3);
        assert_eq!(bits[0], (1u32 << 0) | (1u32 << 31));
        assert_eq!(bits[1], 1u32 << 0);
        assert_eq!(bits[2], 1u32 << 1);
        assert!(!DummyMask(vec![1u8; 4]).supports_spec_verify(""));
    }

    #[test]
    fn vision_token_span_distinguishes_grid_thw_and_num_vision_tokens() {
        let img = RgbImage::solid(64, 64, [12, 34, 56]).unwrap();
        let mut a = VisionImageInput::new(img.clone(), 0xABCD_1234, 4, 16);
        a.grid_thw = Some([1, 4, 4]);
        let mut b = VisionImageInput::new(img.clone(), 0xABCD_1234, 4, 16);
        b.grid_thw = Some([1, 2, 8]);
        let c = VisionImageInput::new(img.clone(), 0xABCD_1234, 4, 16);
        let mut d = VisionImageInput::new(img, 0xABCD_1234, 4, 4);
        d.grid_thw = Some([1, 2, 2]);

        assert_ne!(a.token_span().2, b.token_span().2);
        assert_ne!(a.token_span().2, c.token_span().2);
        assert_ne!(a.token_span().2, d.token_span().2);
        assert_eq!(a.token_span(), (4, 20, a.effective_prefix_hash()));
    }
}
