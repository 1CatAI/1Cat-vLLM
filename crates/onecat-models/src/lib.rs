// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Model abstractions, LinearWeight dispatch, and ModelRunner trait.

pub mod blocks;
pub mod deepseek_v41;
pub mod gemma4;
pub mod inkling2;
mod linear_weight;
pub mod llama_qwen;
pub mod mistral5;
pub mod muse_glimmer;
pub mod qwen35_dense;
pub mod qwen4_moe;

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::{
    Comm, DeviceMutPtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::{AccelerationProfile, ModelConfig, ModelFamily, SM70ExecutionPlan};
use onecat_vision::RgbImage;
use onecat_weights::WeightArena;

pub use blocks::{
    CANCEL_PACER_MIN_TOKENS, ForwardOutcome, LayerCancelPacer, PoolingStrategy, SpecGpuTiming,
    StepCancelContext, StepCancelGate, decode_f32_base64, encode_f32_base64, pool_and_normalize,
};
pub use deepseek_v41::DeepseekV41Rank;
pub use gemma4::Gemma4Rank;
pub use inkling2::Inkling2Rank;
pub use linear_weight::LinearWeight;
pub use llama_qwen::LlamaQwenRank;
pub use mistral5::Mistral5Rank;
pub use muse_glimmer::MuseGlimmerRank;
pub use qwen4_moe::{PleWarmupSnapshot, Qwen4MoeRank, ple_warmup_status};
pub use qwen35_dense::Qwen35DenseRank;

/// CUDA Graph bucket key bases for MTP draft, target verify, and MTP post-verify sync.
pub const MTP_DRAFT_GRAPH_BASE: u64 = 0x10000;
pub const MTP_VERIFY_GRAPH_BASE: u64 = 0x20000;
pub const MTP_SYNC_GRAPH_BASE: u64 = 0x30000;

/// Two-dimensional CUDA Graph cache key for `(bucket_size, k)` speculative tiers.
/// Keeps `base + bucket_size` for `k == max_k` and separates secondary tiers `k < max_k`
/// inside each phase's `0x10000`-key range (`k <= 7`, `bucket_size <= 255`).
#[inline]
pub const fn spec_graph_key(base: u64, bucket_size: usize, k: usize, max_k: usize) -> u64 {
    if k == max_k {
        base + bucket_size as u64
    } else {
        base + ((k as u64) << 8) + bucket_size as u64
    }
}

/// One uncached multimodal image or video clip overlapping the current prefill step chunk.
#[derive(Debug, Clone)]
pub struct VisionStepInput {
    /// Decoded (and pre-resized) RGB image shared zero-copy across TP ranks.
    pub image: Arc<RgbImage>,
    /// Optional multi-frame video frames (empty for static image).
    pub video_frames: Vec<Arc<RgbImage>>,
    /// Content hash for `VisionEmbedCache` cross-prompt ViT skip.
    pub content_hash: u64,
    /// Optional post-merge `[T, H_merged, W_merged]` grid.
    pub grid_thw: Option<[i32; 3]>,
    /// Destination row index in `[0..num_tokens)` for each merged vision token of this image,
    /// or `-1` when that vision token lies outside the current prefill chunk.
    pub step_token_positions: Vec<i32>,
}

/// Host-side descriptor for a single forward step (prefill, chunked prefill, or decode).
#[derive(Debug, Clone)]
pub struct StepInput {
    pub token_ids: Vec<i32>,
    pub positions: Vec<i32>,
    pub slot_mapping: Vec<i32>,
    /// Row-major `[num_seqs, max_blocks_per_seq]`.
    pub block_table: Vec<i32>,
    pub max_blocks_per_seq: i32,
    pub seq_lens: Vec<i32>,
    pub query_start_loc: Vec<i32>,
    pub state_slots: Vec<i32>,
    /// Newly allocated GDN state slots to zero-initialize before running this step.
    pub reset_state_slots: Vec<i32>,
    /// Indices into `[0..num_tokens)` whose logits should be computed (`len == num_seqs`).
    pub logit_token_indices: Vec<i32>,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub is_pure_decode: bool,
    /// Shifted input tokens `[t_1..t_L]` for MTP prefill KV sync (`len == num_tokens` on prefill).
    pub mtp_shifted_tokens: Vec<i32>,
    /// Stable per-sequence MTP hidden/draft0 slot index (`len == num_seqs` when MTP is active).
    pub mtp_seq_slots: Vec<i32>,
    /// Whether each sequence finished prefill on this step (`len == num_seqs` on prefill).
    pub mtp_produces_output: Vec<bool>,
    /// Optional 3-token pre-chunk lookback `[t_{start-3}, t_{start-2}, t_{start-1}]` per sequence
    /// (padded with `-1`) for bit-exact DeepSeek-V4.1 Engram 3-gram seeding on prefix-cache hits.
    pub engram_prefix_seeds: Vec<[i32; 3]>,
    /// Uncached multimodal images overlapping this prefill step (always empty on text-only / decode).
    pub vision_inputs: Vec<VisionStepInput>,
    /// Optional 3D M-RoPE `[T, H, W]` coordinates for each token in this step (`len == num_tokens`).
    /// `None` on pure-text requests (zero H2D overhead).
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    /// Optional per-sequence 1D M-RoPE position delta (`rope_pos = kv_pos + delta`) for VLM
    /// decode / jump-forward steps on architectures whose `positions` also drive physical KV
    /// indexing (e.g. Qwen4 QSA). Empty when all deltas are 0 (zero overhead).
    pub rope_pos_deltas: Vec<i32>,
    /// Optional per-sequence active LoRA adapter slot IDs (`len == num_seqs`; `-1` = base model).
    /// Empty when no request in this step uses a LoRA adapter (zero H2D overhead).
    pub lora_adapter_ids: Vec<i32>,
}

impl StepInput {
    #[inline]
    pub fn forward_dims(&self) -> GraphCaptureDims {
        GraphCaptureDims {
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
            max_q_len: self.max_q_len,
            max_kv_len: self.max_kv_len,
            max_blocks_per_seq: self.max_blocks_per_seq,
        }
    }
}

/// Per-sequence sampling parameters passed into speculative draft rounds for lossless
/// Leviathan stochastic drafting (`d_s ~ q_s` with zero output distribution shift).
#[derive(Debug, Clone, Copy, Default)]
pub struct DraftSamplingSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: u64,
}

/// Sparse Top-K normalized draft distribution `q(v)` returned alongside stochastic draft tokens
/// for exact Leviathan rejection sampling (`accept w.p. min(1, p(d)/q(d))`, residual
/// `norm(max(0, p - q))`).
#[derive(Debug, Clone)]
pub struct DraftTopKDist {
    /// Draft token IDs `[num_seqs * k]`.
    pub draft_tokens: Vec<i32>,
    /// Candidate token IDs `[num_seqs * k * top_k]` (`-1` for unused slots).
    pub ids: Vec<i32>,
    /// Normalized draft probabilities `[num_seqs * k * top_k]` (`sum == 1.0` per row).
    pub probs: Vec<f32>,
    /// Number of candidate slots per `(seq, step)` row.
    pub top_k: usize,
}

/// Host-side descriptor for one MTP k-step speculative draft + target verify round.
#[derive(Debug, Clone)]
pub struct MtpRoundInput {
    pub num_seqs: i32,
    pub mtp_steps: i32,
    /// Last already-accepted token per sequence (`[num_seqs]`, target verify token 0).
    pub last_accepted_tokens: Vec<i32>,
    /// Logical KV length BEFORE this verify round (`[num_seqs]`, verify positions are `L..=L+K`).
    pub base_kv_lens: Vec<i32>,
    /// Row-major `[num_seqs, K + 1]` physical KV slots for logical positions `L..=L+K`.
    pub verify_slot_mapping: Vec<i32>,
    /// Row-major `[num_seqs, max_blocks_per_seq]`.
    pub block_table: Vec<i32>,
    pub max_blocks_per_seq: i32,
    pub max_kv_len: i32,
    /// Committed input GDN state slot per sequence (`[num_seqs]`).
    pub state_slots: Vec<i32>,
    /// Row-major `[num_seqs, K + 1]` candidate output GDN state slots per verify token.
    pub out_state_slots: Vec<i32>,
    /// Stable per-sequence MTP hidden/draft0 slot index (`[num_seqs]`).
    pub mtp_seq_slots: Vec<i32>,
    /// When `true`, materialize exact `[num_seqs * (K + 1), local_vocab]` FP16 target verify
    /// logits into `runner.logits_ptr()` instead of running greedy-only quantized LM-head argmax.
    pub materialize_logits: bool,
    /// Every row samples among its 32 best tokens at most, with unmodified logits. A runner may then
    /// leave the logits out: the worker asks for [`ModelRunner::sampled_topk`] and, if it needs
    /// them after all, for [`ModelRunner::materialize_round_logits`].
    pub sampled_topk_only: bool,
    /// Optional per-sequence 1D M-RoPE position delta (`rope_pos = base_kv_len + delta + offset`)
    /// for multimodal speculative draft & verify rounds. Empty when all deltas are 0.
    pub rope_pos_deltas: Vec<i32>,
    /// Optional per-sequence sampling spec (`[num_seqs]`) for lossless stochastic draft proposal `q`.
    /// Empty for pure-greedy rounds (zero overhead).
    pub draft_sampling: Vec<DraftSamplingSpec>,
    /// Optional host-proposed drafts (`[num_seqs * K]`, row-major) from a model-free proposer
    /// (suffix matcher). Empty: the runner's own drafter proposes. Only honored by runners whose
    /// `accepts_external_drafts()` is `true`; the round's returned drafts always state which
    /// tokens were actually verified.
    pub external_drafts: Vec<i32>,
}

/// Host-side descriptor for post-verify MTP KV & hidden-state sync.
#[derive(Debug, Clone)]
pub struct MtpSyncInput {
    pub num_seqs: i32,
    pub mtp_steps: i32,
    /// Row-major `[num_seqs, K + 1]` shifted target tokens (`[v_0..=v_j, 0..]`).
    pub sync_tokens: Vec<i32>,
    /// Index `j in 0..=K` of the last accepted token per sequence (`[num_seqs]`).
    pub accept_indices: Vec<i32>,
    /// Stable per-sequence MTP slot index (`[num_seqs]`; `< 0` skips saving finished seqs).
    pub mtp_seq_slots: Vec<i32>,
    /// Active bucket size used during the immediately preceding Target Verify.
    pub bucket_size: Option<usize>,
}

/// Host-side descriptor for one Same-GPU Mini-PD Prefill Lane chunk executed concurrently
/// on a CUDA Green Context SM partition.
///
/// The scheduler guarantees that all `block_table`, `slot_mapping`, and `state_slots` entries
/// belong exclusively to `WaitingForLane` requests (strictly disjoint from Main Path requests)
/// and that only tokens `[0 .. prompt_len - 1)` are offloaded to the Prefill Lane.
#[derive(Debug, Clone)]
pub struct PrefillLaneChunkInput {
    pub step: StepInput,
    /// Optional GDN prefix-cache restores `(src_prefix_slot, dst_active_logical_slot)` run on
    /// the lane stream BEFORE this chunk (first chunk after a prefix hit).
    pub restore_gdn_copies: Vec<(i32, i32)>,
    /// Optional post-forward recurrent/GDN prefix-snapshot saves `(src_active_logical_slot,
    /// dst_prefix_slot)` run on the lane stream AFTER this chunk finishes on a checkpoint boundary.
    pub save_gdn_copies: Vec<(i32, i32)>,
}

/// Concurrent per-rank Same-GPU Mini-PD Prefill Lane runner bound to a dedicated `Session`
/// (separate `cublasHandle_t` + workspace) and optional dedicated TP `Comm`, sharing read-only
/// weights and disjoint-slot KV/GDN arenas with the rank's main `ModelRunner`.
pub trait PrefillLaneRunner: Send {
    /// Executes one chunked prefill step on `stream` (restricted Green Context SM partition when
    /// Main Decode is active, or whole-GPU stream when Main Decode is idle), populating target KV,
    /// GDN recurrent state, QSA/PLE caches, and speculative context KV (DFlash2/MTP) with zero
    /// LM-head compute.
    fn execute_lane_chunk(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        chunk: &PrefillLaneChunkInput,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Optional eager collective warmup (e.g. Qwen4 TP4 `HcPeerPool` P2P allocation) called once
    /// during `LaneWorker` boot/resume BEFORE any concurrent Main Path + Prefill Lane execution.
    fn warmup_lane(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Maximum tokens supported per lane chunk (`<= plan.prefill_lane.chunk_full`).
    fn max_chunk_tokens(&self) -> usize;
}

/// Common per-rank model execution interface used by `onecat-engine`.
pub trait ModelRunner: Send {
    /// Copies host step metadata into fixed device buffers and zeroes any newly allocated GDN slots.
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Executes the full model forward pass on `stream` (capturable inside CUDA Graph for pure decode).
    /// Returns the device pointer to FP16 logits `[num_seqs, vocab_size]` on rank 0 (null on other ranks).
    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void>;

    /// Executes a non-graph forward pass with optional cooperative inter-layer cancellation pacing.
    /// Returns `Ok(ForwardOutcome::Aborted)` when every sequence in the step was cancelled and
    /// remaining decoder layers + LM-head were skipped cleanly across all TP ranks in lockstep.
    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        _cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let ptr = self.forward_prepared(sess, comm, dims, logit_token_indices, stream)?;
        Ok(ForwardOutcome::Completed(ptr))
    }

    /// Prepares fixed dummy metadata for capturing a CUDA Graph decode bucket `bucket_size`.
    fn prepare_graph_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims>;

    /// Prepares real decode inputs padded up to `bucket_size` into the exact fixed device buffers
    /// referenced by the captured CUDA Graph (padding sequences safely target reserved dummy slots!).
    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Device pointer to FP16 logits `[bucket_size_or_num_seqs, local_or_full_vocab]` on rank 0 (or all ranks when sharded).
    fn logits_ptr(&self) -> *const c_void;

    /// Packed top-64 candidates of the last verify round's `num_rows` rows, or `Ok(false)` when the
    /// runner cannot produce them. Only for rounds with `sampled_topk_only`.
    fn sampled_topk(
        &self,
        _num_rows: i32,
        _out_packed: DeviceMutPtr,
        _stream: OnecatStream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Exact logits of the last verify round into `logits_ptr()`, for runners that left them out.
    fn materialize_round_logits(
        &self,
        _sess: &Session,
        _num_rows: i32,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Whether `lm_head.weight` is vocab-sharded across TP ranks.
    fn lm_head_is_sharded(&self) -> bool {
        false
    }

    /// Completes deterministic greedy argmax over the already-computed logits on `stream`,
    /// writing `[num_rows]` global token IDs into `out_token_ids` (replicated on all ranks when sharded or MTP active).
    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()>;

    /// Gathers full `[num_rows, vocab_size]` FP16 logits for non-greedy sampling.
    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void>;

    /// Maximum `max_kv_len` valid for captured decode CUDA Graphs.
    fn graph_max_kv_len(&self) -> i32;

    /// Number of usable KV blocks available to the scheduler (excluding the reserved dummy block).
    fn usable_kv_blocks(&self) -> usize;

    /// Number of usable GDN recurrent state slots (excluding reserved dummy & prefix-snapshot slots).
    fn usable_gdn_slots(&self) -> usize;

    /// Number of dedicated GDN prefix-cache snapshot slots `[gdn_prefix_slot_start() .. total)`.
    fn num_gdn_prefix_slots(&self) -> usize {
        0
    }

    /// Starting physical slot index of dedicated GDN prefix-cache snapshot slots.
    fn gdn_prefix_slot_start(&self) -> i32 {
        (self.usable_gdn_slots() + 1) as i32
    }

    /// Restores recurrent states from dedicated prefix-snapshot slots `(src_prefix, dst_active_log)`
    /// via async D2D copies BEFORE a step prepares/executes.
    fn restore_gdn_states(&mut self, _copies: &[(i32, i32)], _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Saves recurrent states from active slots into dedicated prefix-snapshot slots
    /// `(src_active_log, dst_prefix)` via async D2D copies AFTER forward completes.
    fn save_gdn_states(&mut self, _copies: &[(i32, i32)], _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    /// Releases physical recurrent-state slots owned by finished, cancelled, or preempted
    /// logical active slots back to the decoupled physical GDN pool.
    fn release_gdn_slots(&mut self, _slots: &[i32]) {}

    /// Active acceleration profile resolved for this model runner.
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        None
    }

    /// Whether MTP speculative decoding is active (plan enabled AND `mtp.*` weights loaded).
    fn has_mtp(&self) -> bool {
        false
    }

    /// Whether this runner actually loaded an executable vision tower / multimodal embedder.
    fn has_vision_tower(&self) -> bool {
        false
    }

    /// Number of speculative MTP draft tokens per round (0 when disabled).
    fn mtp_steps(&self) -> usize {
        0
    }

    /// Maximum batch size supported by MTP speculative decoding.
    fn mtp_max_batch(&self) -> usize {
        0
    }

    /// Whether speculative rounds can verify `MtpRoundInput::external_drafts` in place of
    /// this runner's own drafter (skipping the draft forward without desyncing drafter state).
    fn accepts_external_drafts(&self) -> bool {
        false
    }

    /// Discrete speculative draft widths (`k`, sorted descending starting with `mtp_steps()`)
    /// eligible for multi-tier Zero-Eager CUDA Graph capture.
    fn spec_capture_widths(&self) -> Vec<usize> {
        let k = self.mtp_steps();
        if k > 0 { vec![k] } else { Vec::new() }
    }

    /// Optional per-bucket override for Track B (`spec_dynamic == true`) speculative draft widths.
    /// Defaults to [`Self::spec_capture_widths`]; families whose decode-to-verify crossover drops
    /// at higher concurrency (e.g. `MuseGlimmer`: `C<=4 -> K=7`, `C=8 -> K=4`, `C>=16 -> K=3/2`)
    /// can return narrower sorted-descending tiers for larger buckets without model-name checks
    /// in `onecat-engine`. Track A (`spec_dynamic == false`) always keeps `[mtp_steps()]`.
    fn spec_capture_widths_for_bucket(&self, _bucket_size: usize) -> Vec<usize> {
        self.spec_capture_widths()
    }

    /// Selects the active draft width `k` for subsequent `prepare_mtp_*_capture` and
    /// `forward_mtp_*_prepared` calls during multi-tier CUDA Graph warmup.
    fn set_mtp_capture_width(&mut self, _k: usize) {}

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP draft capture not supported by this model runner")
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP draft forward not supported by this model runner")
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP verify capture not supported by this model runner")
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP verify forward not supported by this model runner")
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP sync capture not supported by this model runner")
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP sync forward not supported by this model runner")
    }

    /// Restore before and snapshot after the draft consumes the target's prefill taps.
    fn draft_prefix_sync(
        &self,
        _input: &StepInput,
        _copies: &[(i32, i32)],
        _restore: bool,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Populates MTP KV cache after a target prefill chunk and saves `m_{L-1}` + `draft_0`
    /// for every sequence that finished prefill on this step.
    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _input: &StepInput,
        _sampled_tokens: &[i32],
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Runs `K-1` MTP draft steps + 1 Target Verify step (`B*(K+1)` tokens with `out_state_slots`),
    /// returning `(draft_tokens [B*K], verify_tokens [B*(K+1)])` after a single stream sync.
    fn execute_mtp_round(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        _round: &MtpRoundInput,
        _bucket_size: Option<usize>,
        _stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        bail!("MTP speculative round not supported by this model runner")
    }

    /// Runs post-verify MTP Sync (`B*(K+1)` tokens) to overwrite MTP KV slots with true target
    /// hidden states and save the next round's `(m_{L'}, draft_0)` asynchronously on `stream`.
    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        _sync: &MtpSyncInput,
        _stream: OnecatStream,
    ) -> Result<()> {
        bail!("MTP post-verify sync not supported by this model runner")
    }

    /// Returns `true` when the immediately preceding `execute_mtp_round` already launched
    /// post-verify MTP/DFlash2 sync on GPU so `execute_mtp_sync` only needs host-side GDN
    /// acceptance commit and can be piggybacked onto the next `WorkerCmd::MtpRound`.
    fn mtp_sync_launched_in_round(&self) -> bool {
        false
    }

    /// Consumes the sparse draft distribution `q` recorded during the immediately preceding
    /// stochastic `execute_mtp_round` call (if any) for exact Leviathan rejection sampling.
    fn take_last_draft_dist(&mut self) -> Option<DraftTopKDist> {
        None
    }

    /// Enables or disables optional zero-extra-sync CUDA Event stage timing for speculative rounds.
    fn set_spec_gpu_timing(&mut self, _enabled: bool) {}

    /// Consumes the pure-GPU speculative round timing recorded during the most recent
    /// `execute_mtp_round` call (called after host readback sync; never forces extra sync).
    fn finish_spec_gpu_timing(&mut self) -> Option<blocks::SpecGpuTiming> {
        None
    }

    /// Contiguous host bytes required to serialize one physical KV block across all layers
    /// for L2 pinned CPU RAM HiCache DMA transfers (`0` when unsupported by this runner).
    fn kv_host_bytes_per_block(&self) -> usize {
        0
    }

    /// Asynchronously evicts one L1 GPU KV block into a caller-owned pinned host buffer on
    /// `dma_stream` and records `done_event`.
    fn evict_kv_block_to_host_async(
        &self,
        _block_id: usize,
        _dst_host_buf: HostMutPtr,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Asynchronously prefetches one L2 CPU KV block from a pinned host buffer into L1 GPU
    /// `block_id` on `dma_stream` and records `done_event`.
    fn prefetch_kv_block_from_host_async(
        &self,
        _src_host_buf: HostPtr,
        _block_id: usize,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Contiguous host bytes required to serialize one hybrid GDN checkpoint slot for L2 HiCache
    /// (`0` on pure-attention models without GDN recurrent state).
    fn gdn_host_bytes_per_slot(&self) -> usize {
        0
    }

    /// Asynchronously evicts one GPU GDN checkpoint slot into a pinned host buffer on `dma_stream`.
    fn evict_gdn_slot_to_host_async(
        &self,
        _slot: usize,
        _dst_host_buf: HostMutPtr,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Asynchronously restores one GPU GDN checkpoint slot from a pinned host buffer on `dma_stream`.
    fn prefetch_gdn_slot_from_host_async(
        &self,
        _src_host_buf: HostPtr,
        _slot: usize,
        _dma_stream: OnecatStream,
        _done_event: &Event,
    ) -> Result<usize> {
        Ok(0)
    }

    /// Whether this model runner natively extracts last-layer hidden-state embeddings.
    fn supports_embeddings(&self) -> bool {
        false
    }

    /// Executes one backbone-only forward pass (no LM head) for `step` using caller-managed
    /// temporary KV/state slots and returns `[step.num_tokens * hidden_size]` FP32 final
    /// normalized hidden states on rank 0 (empty `Some(Vec::new())` on rank > 0, or `Ok(None)`
    /// when unsupported).
    fn embed_step(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _step: &StepInput,
        _stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Extracts a pooled, L2-normalized embedding vector for `token_ids` on `stream`.
    /// Returns `Ok(None)` when the runner does not implement native hidden-state embedding extraction.
    fn embed_tokens(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _token_ids: &[i32],
        _pooling: PoolingStrategy,
        _dimensions: Option<usize>,
        _stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }

    /// Whether this model runner supports dynamic multi-tenant LoRA adapters (`lora_bgmv_add_fp16`).
    fn supports_lora(&self) -> bool {
        false
    }

    /// Hot-loads a HuggingFace PEFT LoRA adapter directory onto this rank and returns its
    /// deterministic adapter slot metadata (`slot_id >= 0`).
    fn load_lora_adapter(
        &mut self,
        _sess: &Session,
        _name: &str,
        _adapter_dir: &Path,
        _stream: OnecatStream,
    ) -> Result<LoraAdapterSummary> {
        bail!("lora_unsupported: dynamic LoRA is not supported by this model runner")
    }

    /// Unloads a loaded LoRA adapter by name, freeing its slot for future reuse.
    /// Returns `Ok(true)` if removed or `Ok(false)` if not found.
    fn unload_lora_adapter(&mut self, _name: &str) -> Result<bool> {
        bail!("lora_unsupported: dynamic LoRA is not supported by this model runner")
    }

    /// Lists all currently loaded LoRA adapters sorted by slot ID.
    fn list_lora_adapters(&self) -> Vec<LoraAdapterSummary> {
        Vec::new()
    }

    /// Optional eager collective warmup (e.g. Qwen4 TP4 `HcPeerPool` P2P allocation) called once
    /// in lockstep across all TP ranks at boot/wake BEFORE any concurrent Prefill Lane runs.
    fn warmup_comm(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// Creates a concurrent Same-GPU Mini-PD `PrefillLaneRunner` sharing this rank's read-only
    /// weights and disjoint-slot KV/GDN arenas while allocating private scratch sized for
    /// `max_chunk_tokens` (`<= plan.prefill_lane.chunk_full`).
    /// Returns `Ok(None)` when this model family does not support Prefill Lane offload.
    fn create_prefill_lane_runner(
        &self,
        _lane_sess: &Session,
        _max_chunk_tokens: usize,
        _stream: OnecatStream,
    ) -> Result<Option<Box<dyn PrefillLaneRunner>>> {
        Ok(None)
    }
}

/// Lightweight metadata describing one GPU-resident dynamic LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterSummary {
    pub name: String,
    pub slot_id: i32,
    pub rank: usize,
    pub alpha: f32,
    pub path: String,
}

#[derive(Debug, Clone, Copy)]
pub struct GraphCaptureDims {
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
}

/// Starts optional rank-local sidecar prefetch (e.g., PLE n-gram page-cache warm-up)
/// prior to `WeightArena::load_rank` so host I/O overlaps with `.1cw` H2D loading.
pub fn start_rank_sidecar_prefetch(model_cfg: &ModelConfig, pack_dir: &Path, rank: usize) {
    if rank == 0 && model_cfg.family == ModelFamily::Qwen4Moe {
        qwen4_moe::start_ple_prefetch_for_pack_dir(pack_dir);
    }
}

/// Instantiates the right rank model runner for the resolved `SM70ExecutionPlan`.
pub fn build_model_runner(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
) -> Result<Box<dyn ModelRunner>> {
    match model_cfg.family {
        ModelFamily::Qwen35Dense => {
            if model_cfg.num_gdn_layers() == 0 {
                let runner = LlamaQwenRank::new(sess, arena, model_cfg, plan, rank)?;
                Ok(Box::new(runner))
            } else {
                let runner = Qwen35DenseRank::new(sess, arena, model_cfg, plan, rank)?;
                Ok(Box::new(runner))
            }
        }
        ModelFamily::Inkling2 => {
            let runner = Inkling2Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Qwen4Moe => {
            let runner = Qwen4MoeRank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::DeepseekV41 => {
            let runner = DeepseekV41Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Gemma4 => {
            let runner = Gemma4Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Mistral5 => {
            let runner = Mistral5Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::MuseGlimmer => {
            let runner = MuseGlimmerRank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
    }
}
