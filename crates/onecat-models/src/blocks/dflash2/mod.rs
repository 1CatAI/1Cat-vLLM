// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Shared DFlash2 parallel-block speculative decoding engine (`blocks/dflash2`).
//
// Reusable across `Qwen35DenseRank` (`Qwen3.8-27B`/`Qwen3.5`/`Qwen3.6`), `Qwen4MoeRank`,
// `Gemma4Rank`, and `Inkling2Rank`:
//   - Track A Fixed-K (`active_k == max_steps`, CUDA Graph accelerated)
//   - Track B Adaptive Dynamic-K (`1 <= active_k <= max_steps`, `AdaptiveSpecController`)
//   - All KV codecs (`FP16`, `FP8_E4M3`, `INT8_PER_TOKEN_HEAD`) with 256B-aligned scales
//   - `G=4` long-context attention routing when `max_kv_len > 16384` (matching `v1.6.1`)
//   - Causal (`is_causal = true`, Qwen4) and bidirectional (`is_causal = false`, Qwen3.8) draft blocks

pub mod capture;
pub mod ctx_kv;
pub mod forward;
pub mod round;
pub mod weights;

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatKvCodec, PinnedBuf, Session};
use onecat_plan::KvCodecKind;

use crate::LinearWeight;

pub use weights::{detect_dflash2_meta, has_dflash2_weights, parse_dflash2_meta_slice};

/// Canonical `dflash2.meta` / `dflash2.config_meta` `i32` length (22 elements = 88 bytes).
/// Legacy 20-element packs are transparently accepted (`is_causal = true`, `rope_theta = None`).
pub const DFLASH2_META_LEN: usize = 22;
pub const DFLASH2_LEGACY_META_LEN: usize = 20;
pub const DFLASH2_MAX_TARGETS: usize = 8;

/// Returns discrete speculative draft widths (`k`, sorted descending starting with `max_k`)
/// captured for Zero-Eager multi-tier CUDA Graphs (`7->[7,3,1]`, `4->[4,2,1]`, etc.).
pub fn discrete_spec_capture_widths(max_k: usize) -> Vec<usize> {
    match max_k {
        0 => Vec::new(),
        1..=2 => vec![max_k],
        3 => vec![3, 2, 1],
        4 => vec![4, 2, 1],
        5 => vec![5, 2, 1],
        6 => vec![6, 3, 1],
        7 => vec![7, 3, 1],
        k => vec![k, (k / 2).max(1), 1],
    }
}

/// Computes `(total_bytes, scale_byte_offset, scale_bytes)` for one DFlash2 K or V layer buffer.
/// For `Fp8E4m3` / `Int8PerTokenHead`, quantized KV elements occupy `[0..data_bytes)` and
/// 256B-aligned per-token-head FP32 scales occupy `[scale_offset..total_bytes)` inside the buffer.
#[inline]
pub fn df_kv_buffer_layout(
    total_kv_blocks: usize,
    block_size: usize,
    df_local_kv: usize,
    df_head_dim: usize,
    kv_codec: KvCodecKind,
) -> (usize, usize, usize) {
    let data_bytes =
        (total_kv_blocks * block_size * df_local_kv * df_head_dim * kv_codec.bytes_per_elem_x2())
            / 2;
    if kv_codec.has_scales() {
        let scale_offset = data_bytes.next_multiple_of(256);
        let scale_bytes = total_kv_blocks * block_size * df_local_kv * std::mem::size_of::<f32>();
        (scale_offset + scale_bytes, scale_offset, scale_bytes)
    } else {
        (data_bytes, 0, 0)
    }
}

/// Computes total DFlash2 KV cache bytes per physical KV block across all draft layers (K + V + scales).
#[inline]
pub fn df_kv_bytes_per_block(
    df_num_layers: usize,
    df_kv_heads_total: usize,
    df_head_dim: usize,
    tp_size: usize,
    block_size: usize,
    kv_codec: KvCodecKind,
) -> usize {
    let df_local_kv = (df_kv_heads_total / tp_size.max(1)).max(1);
    let data_per_block =
        (block_size * df_local_kv * df_head_dim * kv_codec.bytes_per_elem_x2()) / 2;
    let scale_per_block = if kv_codec.has_scales() {
        block_size * df_local_kv * std::mem::size_of::<f32>()
    } else {
        0
    };
    df_num_layers * 2 * (data_per_block + scale_per_block)
}

/// Parsed DFlash2 architectural metadata loaded from `dflash2.meta` (or legacy `dflash2.config_meta`).
#[derive(Debug, Clone)]
pub struct DFlash2Meta {
    pub num_layers: usize,
    pub hidden_size: i32,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: i32,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub conv_taps: i32,
    pub conv_group_size: i32,
    pub sliding_window: i32,
    /// 0-based target decoder layer indices whose outputs are tapped (`len <= 8`).
    pub target_layer_ids: Vec<usize>,
    /// Whether draft self-attention over `[ctx_kv | query_block]` is causal (`true` for Qwen4,
    /// `false` for bidirectional DFlash2 such as `Qwen3.8-27B-DFlash2`).
    pub is_causal: bool,
    /// Optional explicit RoPE base frequency; `None` inherits the host model's `rope_theta`.
    pub rope_theta: Option<f64>,
}

impl DFlash2Meta {
    /// Maximum number of speculative draft tokens per round (`block_size - 1`, >= 1).
    #[inline]
    pub fn max_steps(&self) -> usize {
        self.block_size.saturating_sub(1).max(1)
    }

    /// DFlash2 KV cache bytes consumed per physical KV block across all draft layers.
    #[inline]
    pub fn kv_bytes_per_block(
        &self,
        tp_size: usize,
        block_size: usize,
        kv_codec: KvCodecKind,
    ) -> usize {
        df_kv_bytes_per_block(
            self.num_layers,
            self.num_key_value_heads,
            self.head_dim as usize,
            tp_size,
            block_size,
            kv_codec,
        )
    }

    /// Conservative VRAM estimate for DFlash2 runtime scratch, aux tap buffers, and QPN8 weights.
    pub fn estimate_scratch_vram_bytes(
        &self,
        tp_size: usize,
        df_max_batch: usize,
        max_step_tokens: usize,
    ) -> usize {
        let tp = tp_size.max(1);
        let h = self.hidden_size as usize;
        let k1 = self.max_steps() + 1;
        let max_df_toks = df_max_batch.max(1) * k1;
        let n_taps = self.target_layer_ids.len().max(1);
        let inter_local = (self.intermediate_size / tp).max(1);
        let q_dim_local = (self.num_attention_heads / tp).max(1) * (self.head_dim as usize);
        let kv_dim_local = (self.num_key_value_heads / tp).max(1) * (self.head_dim as usize);

        // Aux taps + aux concat + ctx_hidden + ctx_kv_all + draft activations
        let tap_bytes = (n_taps * 2 + 1) * max_step_tokens * h * 2;
        let kv_tmp_bytes = max_step_tokens * kv_dim_local * 4
            + max_df_toks * self.num_layers * 2 * kv_dim_local * 2;
        let draft_act_bytes = max_df_toks * (h * 12 + q_dim_local * 4 + inter_local * 6);

        // QPN8 packed copies of DFlash2 linear projections (~1 byte/param)
        let fc_qpn8 = h * (n_taps * h);
        let per_layer_qpn8 = (q_dim_local + 2 * kv_dim_local) * h
            + 2 * kv_dim_local * h
            + h * q_dim_local
            + 3 * inter_local * h;
        let all_ctx_kv_qpn8 = self.num_layers * 2 * kv_dim_local * h;
        let qpn8_bytes = fc_qpn8 + self.num_layers * per_layer_qpn8 + all_ctx_kv_qpn8;

        // Add 64 MiB alignment / metadata / graph pool safety margin.
        tap_bytes + kv_tmp_bytes + draft_act_bytes + qpn8_bytes + 64 * 1024 * 1024
    }
}

/// Strategy used by `SharedDFlash2Engine::forward_draft` to compute draft greedy tokens via `UnifiedLmHead`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2DraftHeadMode {
    /// Uses `UnifiedLmHead::run_hot_nvfp4_draft_and_local_argmax` + `finish_hot_nvfp4_draft_argmax`
    /// (supports any `hidden_size % 16 == 0`, e.g. `Qwen3.8-27B` `H=5120`, `Gemma4`, `Inkling2`).
    HotNvfp4OrFp16,
    /// Uses `UnifiedLmHead::run_qpn_draft_argmax` (`HotVocabQpn4`/`Qpn4`/`Qpn8` for `H=2048` Qwen4,
    /// falling back to `run_qpn8_certify_argmax`).
    QpnOrCertify,
}

/// Host runner configuration passed to `SharedDFlash2Engine::init`.
#[derive(Debug, Clone)]
pub struct DFlash2HostConfig {
    pub hidden_size: i32,
    pub vocab_size: i32,
    pub rms_eps: f32,
    /// Host target norm convention (informational; DFlash2 draft model always uses standard Qwen3 RMSNorm).
    pub gemma_rms_norm: bool,
    pub rope_theta: f64,
    pub tp_size: usize,
    pub rank: usize,
    pub kv_codec: KvCodecKind,
    pub block_size: i32,
    pub total_kv_blocks: usize,
    pub max_pos: usize,
    pub max_step_tokens: usize,
    pub max_batch: usize,
    pub max_blocks_per_seq_cap: usize,
    pub dummy_kv_block: i32,
    pub dummy_gdn_slot: i32,
    pub phys_dummy_gdn_slot: i32,
    pub df_max_batch: usize,
    /// Requested maximum draft steps (`0` uses `meta.max_steps()`, otherwise clamped to `1..=meta.max_steps()`).
    pub df_steps: usize,
    /// Optional override for 0-based tapped target decoder layer IDs (`None` uses `meta.target_layer_ids`).
    pub target_layer_ids: Option<Vec<usize>>,
    /// Optional override for DFlash2 mask token ID (`None` uses `meta.mask_token_id`).
    pub mask_token_id: Option<i32>,
    pub draft_head_mode: DFlash2DraftHeadMode,
}

/// SM70 Per-Row K=128 Signed-INT8 QPN8 decode weight (2x lower HBM2 traffic than FP16 for `1 <= M <= 128`).
pub struct PackedM8Weight {
    pub codes: DeviceBuffer,
    pub scales_f16: DeviceBuffer,
    pub n: i32,
    pub k: i32,
}

/// Device weights for one DFlash2 draft transformer layer.
pub struct DFlash2LayerWeights {
    pub input_layernorm: DevicePtr,
    pub post_attention_layernorm: DevicePtr,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub q_norm_w: DevicePtr,
    pub k_norm_w: DevicePtr,
    /// `[2, taps, hidden]` FP16 grouped convolution base kernel.
    pub attn_conv_base: DevicePtr,
    /// `[2 * taps * num_groups, hidden]` FP16 dynamic kernel projection.
    pub attn_conv_proj: LinearWeight,
    pub mlp_conv_base: DevicePtr,
    pub mlp_conv_proj: LinearWeight,
    pub gate_up_proj: LinearWeight,
    pub down_proj: LinearWeight,
    pub m8_qkv: Option<PackedM8Weight>,
    pub m8_qkv_ns: [i32; 3],
    pub m8_kv_ctx: Option<PackedM8Weight>,
    pub m8_kv_ctx_ns: [i32; 2],
    pub m8_o: Option<PackedM8Weight>,
    pub m8_attn_conv: Option<PackedM8Weight>,
    pub m8_mlp_conv: Option<PackedM8Weight>,
    pub m8_gate_up: Option<PackedM8Weight>,
    pub m8_down: Option<PackedM8Weight>,
}

/// Per-round resolved dimensions returned by `prepare_draft_round` / `draft_and_prepare_verify`.
#[derive(Debug, Clone, Copy)]
pub struct DFlash2RoundLayout {
    pub actual_b: usize,
    pub eff_b: usize,
    /// Active speculative draft steps for this round (`1 <= active_k <= max_steps`).
    pub active_k: usize,
    /// Verify tokens per sequence (`active_k + 1`).
    pub k1: usize,
    pub dst_stride: usize,
    pub use_graph: bool,
    pub has_rope_delta: bool,
}

/// Immutable / disjoint-slot shared DFlash2 state (`Send + Sync`, zero weight/KV duplication
/// between Main Path `SharedDFlash2Engine` and Same-GPU Mini-PD `PrefillLaneRunner`).
pub struct DFlash2Shared {
    pub host: DFlash2HostConfig,
    pub kv_codec: OnecatKvCodec,
    pub steps: usize,
    pub max_batch: usize,
    pub max_df_toks: usize,
    pub num_layers: usize,
    pub hidden_size: i32,
    pub inter_local: i32,
    pub local_q_heads: i32,
    pub local_kv_heads: i32,
    pub head_dim: i32,
    pub mask_token_id: i32,
    pub conv_taps: i32,
    pub conv_group_size: i32,
    pub conv_num_groups: i32,
    pub sliding_window: i32,
    pub is_causal: bool,
    /// 0-based target decoder layer indices whose post-layer residual outputs are captured.
    pub target_layer_ids: Vec<usize>,
    /// O(1) lookup table mapping `layer_idx -> tap_slot` (`-1` when not tapped).
    pub(super) tap_slot_for_layer: Vec<i8>,
    /// O(1) lookup table mapping `next_layer_idx (= target_layer_id + 1) -> tap_slot` (`-1` when not tapped).
    pub(super) tap_slot_for_next_layer: Vec<i8>,

    pub fc: LinearWeight,
    pub m8_fc: Option<PackedM8Weight>,
    pub hidden_norm: DevicePtr,
    pub final_norm: DevicePtr,
    pub layers: Vec<DFlash2LayerWeights>,

    pub cos_sin_cache: DeviceBuffer,
    pub k_caches: Vec<DeviceBuffer>,
    pub v_caches: Vec<DeviceBuffer>,
    pub df_kv_bytes: usize,
    pub df_scale_off: usize,
    pub m8_all_ctx_kv: Option<PackedM8Weight>,
}

/// Private per-lane scratch for tapping target hidden states and writing shared DFlash2 context KV.
pub struct DFlash2CtxScratch {
    pub d_aux_taps: Vec<DeviceBuffer>,
    pub d_aux_cat: DeviceBuffer,
    pub d_ctx_hidden: DeviceBuffer,
    pub d_draft_k: DeviceBuffer,
    pub d_draft_v: DeviceBuffer,
    pub ctx_chunk_cap: usize,
}

/// Borrowed scratch view passed to `DFlash2Shared::populate_context_kv_with_scratch`.
pub struct DFlash2CtxScratchRef<'a> {
    pub d_aux_taps: &'a [DeviceBuffer],
    pub d_aux_cat: &'a DeviceBuffer,
    pub d_ctx_hidden: &'a DeviceBuffer,
    pub d_draft_k: &'a DeviceBuffer,
    pub d_draft_v: &'a DeviceBuffer,
    pub d_ctx_kv_all: Option<&'a DeviceBuffer>,
    pub ctx_chunk_cap: usize,
    /// `true` on Main Path (exclusive owner of decode-only global BSS GEMMs);
    /// `false` on concurrent Mini-PD Prefill Lane (skips `m <= 64` QPN8 BSS paths).
    pub allow_global_bss: bool,
}

impl DFlash2CtxScratch {
    /// Allocates private DFlash2 context-KV tap & projection scratch sized for `max_tokens`,
    /// sub-chunking `d_aux_cat`/`d_ctx_hidden`/`d_draft_{k,v}` to `ctx_chunk_cap` rows.
    pub fn alloc(
        sess: &Session,
        shared: &DFlash2Shared,
        max_tokens: usize,
        ctx_chunk_cap: usize,
    ) -> Result<Self> {
        let max_t = max_tokens.max(1);
        let chunk_cap = ctx_chunk_cap.clamp(1, max_t);
        let h = shared.hidden_size as usize;
        let n_taps = shared.target_layer_ids.len();
        let df_kv_dim = (shared.local_kv_heads * shared.head_dim) as usize;
        let mut d_aux_taps = Vec::with_capacity(n_taps);
        for _ in 0..n_taps {
            d_aux_taps.push(sess.alloc_buffer(max_t * h * 2)?);
        }
        Ok(Self {
            d_aux_taps,
            d_aux_cat: sess.alloc_buffer(chunk_cap * n_taps * h * 2)?,
            d_ctx_hidden: sess.alloc_buffer(chunk_cap * h * 2)?,
            d_draft_k: sess.alloc_buffer(chunk_cap * df_kv_dim * 2)?,
            d_draft_v: sess.alloc_buffer(chunk_cap * df_kv_dim * 2)?,
            ctx_chunk_cap: chunk_cap,
        })
    }

    #[inline]
    pub fn as_ref(&self) -> DFlash2CtxScratchRef<'_> {
        DFlash2CtxScratchRef {
            d_aux_taps: &self.d_aux_taps,
            d_aux_cat: &self.d_aux_cat,
            d_ctx_hidden: &self.d_ctx_hidden,
            d_draft_k: &self.d_draft_k,
            d_draft_v: &self.d_draft_v,
            d_ctx_kv_all: None,
            ctx_chunk_cap: self.ctx_chunk_cap,
            allow_global_bss: false,
        }
    }
}

/// Shared DFlash2 parallel-block speculative decoding engine usable by any 1Cat V2 model runner.
pub struct SharedDFlash2Engine {
    pub shared: Arc<DFlash2Shared>,

    // Target hidden capture & context KV projection staging buffers (private to Main Path)
    pub d_aux_taps: Vec<DeviceBuffer>,
    pub d_aux_cat: DeviceBuffer,
    pub d_ctx_hidden: DeviceBuffer,
    pub d_ctx_kv_all: DeviceBuffer,

    // Coalesced single-DMA i32 metadata slabs (5 draft slots & 13 verify slots, 256B-aligned)
    pub meta_slot_elems: usize,
    pub d_df_meta_slab: DeviceBuffer,
    pub h_df_meta_slab: PinnedBuf<i32>,
    pub d_ver_meta_slab: DeviceBuffer,
    pub h_ver_meta_slab: PinnedBuf<i32>,
    pub ver_meta_safe_ev: Event,
    pub ver_meta_h2d_done_ev: Event,
    pub df_meta_h2d_done_ev: Event,
    pub draft_ids_ready_ev: Event,

    // Draft execution buffers (sized for `max_df_toks = max_batch * (steps + 1)`)
    pub d_draft_residual: DeviceBuffer,
    pub d_draft_embed_fp16: DeviceBuffer,
    pub d_draft_row_scales: DeviceBuffer,
    pub d_draft_hidden: DeviceBuffer,
    pub d_draft_conv_delta: DeviceBuffer,
    pub d_draft_conv_out: DeviceBuffer,
    pub d_draft_q: DeviceBuffer,
    pub d_draft_k: DeviceBuffer,
    pub d_draft_v: DeviceBuffer,
    pub d_draft_attn_out: DeviceBuffer,
    pub d_draft_gate_up: DeviceBuffer,
    pub d_draft_mlp_mid: DeviceBuffer,
    pub d_draft_mask_hidden: DeviceBuffer,
    pub d_draft_mask_row_ids: DeviceBuffer,
    pub draft_mask_stride: usize,
    pub d_draft_out_ids: DeviceBuffer,
    pub d_verify_out_ids: DeviceBuffer,

    // Pinned host staging & incremental active-prefix block_table cache
    pub h_ver_block_table: PinnedBuf<i32>,
    pub last_uploaded_bt: Vec<i32>,
    pub last_uploaded_bt_row_lens: Vec<usize>,
    pub last_uploaded_bt_stride: usize,
    pub(super) scratch_row_active_lens: Vec<usize>,
    pub h_draft_ids: PinnedBuf<i32>,
    pub h_verify_ids: PinnedBuf<i32>,
    pub verify_ids_done: Event,
    pub sync_launched_in_round: bool,
    pub prev_round_synced_async: bool,
    pub draft_d2h_pending: bool,
    pub last_verify_eff_b: usize,
    pub last_verify_k: usize,
    pub spec_timer: crate::blocks::SpecGpuTimer,
    pub candidate_selector: Option<crate::blocks::SpecCandidateSelector>,
}

impl SharedDFlash2Engine {
    #[inline]
    pub fn shared(&self) -> Arc<DFlash2Shared> {
        Arc::clone(&self.shared)
    }

    #[inline]
    pub fn ctx_scratch_ref(&self) -> DFlash2CtxScratchRef<'_> {
        DFlash2CtxScratchRef {
            d_aux_taps: &self.d_aux_taps,
            d_aux_cat: &self.d_aux_cat,
            d_ctx_hidden: &self.d_ctx_hidden,
            d_draft_k: &self.d_draft_k,
            d_draft_v: &self.d_draft_v,
            d_ctx_kv_all: Some(&self.d_ctx_kv_all),
            ctx_chunk_cap: self.shared.host.max_step_tokens.max(1),
            allow_global_bss: true,
        }
    }

    #[inline]
    pub fn max_steps(&self) -> usize {
        self.shared.steps
    }

    #[inline]
    pub fn max_batch(&self) -> usize {
        self.shared.max_batch
    }

    #[inline]
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.shared.target_layer_ids
    }

    #[inline]
    pub fn kv_codec_kind(&self) -> KvCodecKind {
        self.shared.host.kv_codec
    }

    /// Draft slab slots: `0=tokens`, `1=positions`, `2=slots`, `3=seq_lens`, `4=q_start`.
    #[inline]
    pub fn df_slot_ptr(&self, slot: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_df_meta_slab, slot * self.meta_slot_elems * 4)
    }

    /// Verify slab slots:
    /// `0=tokens`, `1=positions (physical KV)`, `2=slots`, `3=seq_lens`, `4=seq_lens_cb`,
    /// `5=tok_to_seq`, `6=q_start`, `7=state_slots`, `8=gdn_state_slots`, `9=gdn_replay_lens`,
    /// `10=gdn_rmap`, `11=out_state_slots`, `12=rope_positions (kv_pos + delta)`.
    #[inline]
    pub fn ver_slot_ptr(&self, slot: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_ver_meta_slab, slot * self.meta_slot_elems * 4)
    }

    #[inline]
    pub fn ver_slot_ptr_mut(&self, slot: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_ver_meta_slab, slot * self.meta_slot_elems * 4)
    }

    #[inline]
    pub fn invalidate_bt_cache(&mut self) {
        self.last_uploaded_bt_row_lens.fill(0);
        self.last_uploaded_bt_stride = 0;
        self.prev_round_synced_async = false;
    }
}

#[cfg(test)]
mod spec_graph_tests {
    use std::collections::HashSet;

    use crate::{MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, spec_graph_key};

    use super::discrete_spec_capture_widths;

    #[test]
    fn discrete_spec_capture_widths_matches_multi_tier_schedule() {
        assert_eq!(discrete_spec_capture_widths(0), Vec::<usize>::new());
        assert_eq!(discrete_spec_capture_widths(1), vec![1]);
        assert_eq!(discrete_spec_capture_widths(2), vec![2]);
        assert_eq!(discrete_spec_capture_widths(3), vec![3, 2, 1]);
        assert_eq!(discrete_spec_capture_widths(4), vec![4, 2, 1]);
        assert_eq!(discrete_spec_capture_widths(5), vec![5, 2, 1]);
        assert_eq!(discrete_spec_capture_widths(6), vec![6, 3, 1]);
        assert_eq!(discrete_spec_capture_widths(7), vec![7, 3, 1]);
    }

    #[test]
    fn spec_graph_key_is_unique_across_all_phases_buckets_and_widths() {
        let buckets = [1usize, 2, 4, 8, 16, 32, 64, 128];
        let bases = [
            MTP_DRAFT_GRAPH_BASE,
            MTP_VERIFY_GRAPH_BASE,
            MTP_SYNC_GRAPH_BASE,
        ];
        for max_k in 1..=7usize {
            let widths = discrete_spec_capture_widths(max_k);
            assert_eq!(widths[0], max_k);
            let mut seen_phase_keys = HashSet::new();
            let mut seen_sub_keys = HashSet::new();
            for &k in &widths {
                for &b in &buckets {
                    let sub_key = spec_graph_key(0, b, k, max_k) as usize;
                    assert!(sub_key > 0);
                    assert!(
                        seen_sub_keys.insert(sub_key),
                        "duplicate sub_key {sub_key} for max_k={max_k} k={k} b={b}"
                    );
                    for &base in &bases {
                        let key = spec_graph_key(base, b, k, max_k);
                        if k == max_k {
                            assert_eq!(key, base + b as u64);
                        }
                        assert!(
                            seen_phase_keys.insert(key),
                            "duplicate graph key {key:#x} for max_k={max_k} base={base:#x} k={k} b={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dflash2_shared_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}
        assert_send_sync::<super::DFlash2Shared>();
        assert_send::<super::DFlash2CtxScratch>();
    }
}
