// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE weight, state, and metadata descriptor types (safe Rust).

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use anyhow::Result;
use onecat_ops::mem::MmapReadOnly;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatGgmlType, OnecatQuantLayout,
    OnecatStream, PinnedBuf, PinnedRing, Session,
};

use crate::LinearWeight;
use crate::blocks::{BucketedGraphRunner, SpecCandidateSelector};

/// SM70 Per-Row K=128 Signed-INT8 QPN8 decode weight (47 dB SQNR, cos > 0.99998 vs FP16).
/// 1 byte/param (2x lower HBM2 traffic than FP16) covering `1 <= M <= 128` (C=1..16).
pub(super) struct PackedM8Weight {
    pub(super) codes: DeviceBuffer,
    pub(super) scales_f16: DeviceBuffer,
    pub(super) n: i32,
    pub(super) k: i32,
}

pub(super) struct HcWeights {
    pub(super) hc_norm: DevicePtr,
    pub(super) down: LinearWeight,
    pub(super) up: LinearWeight,
    pub(super) inject: Option<LinearWeight>,
    pub(super) per_branch_norm: bool,
    pub(super) m8_down_packed: Option<DeviceBuffer>,
    pub(super) m8_down_has_inj: bool,
    pub(super) m8_up_packed: Option<DeviceBuffer>,
    // 1-hop TP4 sharded FP16 weights (1.00 MiB wd + 16 KiB inj + 1.00 MiB wu per rank)
    pub(super) hcx1_down_packed: Option<DeviceBuffer>,
    pub(super) hcx1_inj_packed: Option<DeviceBuffer>,
    pub(super) hcx1_up_packed: Option<DeviceBuffer>,
}

/// Read-only PLE N-gram table state, separated from `PinnedRing`/`ngram_ctx` so
/// `prepare_batch_embeddings` can mutably borrow `pinned_ring` while reading `table`.
pub(super) struct PleTable {
    pub(super) mmap: MmapReadOnly,
    pub(super) num_rows: usize,
    pub(super) row_dim: usize,
    pub(super) eos_token_id: i64,
    pub(super) multipliers: [i64; 3],
    pub(super) head_offsets: [i64; 16],
    pub(super) head_vocab_sizes: [i64; 16],
    pub(super) fp8_lut: [u16; 256],
}

/// Shared read-only + disjoint-slot PLE state (`Send + Sync`, shared via `Arc<PleShared>`
/// between Main Path and Same-GPU Mini-PD Prefill Lane with zero weight/table duplication).
pub(super) struct PleShared {
    pub(super) layer_idx: usize,
    pub(super) key_proj: LinearWeight,
    pub(super) value_proj: LinearWeight,
    pub(super) m8_kv_proj: Option<PackedM8Weight>,
    pub(super) m8_kv_ns: [i32; 2],
    pub(super) norm_key: DevicePtr,
    pub(super) norm_query: DevicePtr,
    pub(super) norm_conv: DevicePtr,
    pub(super) conv_weight: DevicePtr,   // [8192, 4] FP16
    pub(super) conv_state: DeviceBuffer, // [total_gdn_slots, 8192, 9] FP16 (disjoint by slot)
    pub(super) conv_slot_bytes: usize,
    pub(super) table: PleTable,
    pub(super) ngram_ctx: Vec<[AtomicI64; 2]>, // indexed by disjoint gdn_slot
}

impl PleShared {
    #[inline]
    pub(super) fn ctx_at(&self, slot: i32) -> [i64; 2] {
        let eos = self.table.eos_token_id;
        if slot < 0 {
            return [eos, eos];
        }
        self.ngram_ctx.get(slot as usize).map_or([eos, eos], |a| {
            [a[0].load(Ordering::Acquire), a[1].load(Ordering::Acquire)]
        })
    }

    #[inline]
    pub(super) fn set_ctx(&self, slot: i32, ctx: [i64; 2]) {
        if slot >= 0
            && let Some(dst) = self.ngram_ctx.get(slot as usize)
        {
            dst[0].store(ctx[0], Ordering::Release);
            dst[1].store(ctx[1], Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn copy_ctx(&self, src_slot: usize, dst_slot: usize) {
        if let (Some(src), Some(dst)) = (self.ngram_ctx.get(src_slot), self.ngram_ctx.get(dst_slot))
        {
            let c0 = src[0].load(Ordering::Acquire);
            let c1 = src[1].load(Ordering::Acquire);
            dst[0].store(c0, Ordering::Release);
            dst[1].store(c1, Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn reset_slot(&self, slot: usize) {
        let eos = self.table.eos_token_id;
        if let Some(dst) = self.ngram_ctx.get(slot) {
            dst[0].store(eos, Ordering::Release);
            dst[1].store(eos, Ordering::Release);
        }
    }
}

/// Private per-runner PLE activation, pinned DMA staging ring, and overlap events.
/// Main Path and Prefill Lane each own an independent `PleScratch` (never shared).
pub(super) struct PleScratch {
    pub(super) d_emb: DeviceBuffer,       // [max_tokens, 2048] FP16
    pub(super) d_gated_val: DeviceBuffer, // [max_tokens, 8192] FP16
    pub(super) pinned_ring: PinnedRing,   // 2x pinned DMA host staging [max_tokens * 2048 * 2]
    pub(super) h2d_done: Event,           // async copy_stream completion event for Layer-0 overlap
    pub(super) d_emb_safe: Event,         // compute_stream -> copy_stream fence protecting `d_emb`
    pub(super) pending_async_wait: Cell<bool>,
    pub(super) row_offs: Vec<usize>, // reusable [512 * 16] scratch (zero per-round stack zeroing)
}

impl PleScratch {
    pub(super) fn alloc(
        sess: &Session,
        hidden_size: i32,
        hyper_dim: i32,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let d_emb_bytes = max_tokens * (hidden_size as usize) * 2;
        Ok(Self {
            d_emb: sess.alloc_zeroed(d_emb_bytes, stream)?,
            d_gated_val: sess.alloc_buffer(max_tokens * (hyper_dim as usize) * 2)?,
            pinned_ring: PinnedRing::new(sess, 2, d_emb_bytes)?,
            h2d_done: Event::new(sess, false)?,
            d_emb_safe: Event::new(sess, false)?,
            pending_async_wait: Cell::new(false),
            row_offs: vec![0usize; 512 * 16],
        })
    }
}

pub(super) struct QsaIndexerWeights {
    pub(super) qk_proj: LinearWeight,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
}

/// Polymorphic routed-expert storage format supported by `Qwen4MoeRank`.
pub(super) enum MoeExpertFormat {
    /// FP8 E4M3 block-quantized experts (block128 / block32, with optional QPN8 load-time prepack).
    Fp8Block {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        layout: OnecatQuantLayout,
        block_n: i32,
        block_k: i32,
        qpn8_prepacked: bool,
        w13_scales_f16: Option<DeviceBuffer>,
        w2_scales_f16: Option<DeviceBuffer>,
        rw_packed: Option<DeviceBuffer>,
        sw_packed: Option<DeviceBuffer>,
    },
    /// Unquantized dense FP16 / BF16 experts (`[E, 2*I, H]`, `[E, H, I]`).
    Dense {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        weight_dtype: OnecatDtype,
    },
    /// Native NVFP4 experts (ModelOpt / Compressed-Tensors `weight_packed` + `weight_scale` + per-expert `weight_scale_2`).
    Nvfp4 {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DevicePtr,
        w13_global_scale_host: f32,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DevicePtr,
        w2_global_scale_host: f32,
        layout: OnecatQuantLayout,
        vec4_interleaved: bool,
        qpn_w13_codes: Option<DeviceBuffer>,
        qpn_w13_scales: Option<DeviceBuffer>,
        qpn_w2_codes: Option<DeviceBuffer>,
        qpn_w2_scales: Option<DeviceBuffer>,
        rw_packed: Option<DeviceBuffer>,
        sw_packed: Option<DeviceBuffer>,
    },
    /// WNA16 (AWQ / GPTQ / W4A16 / W8A16) experts.
    Wna16 {
        w13_qweight: DevicePtr,
        w13_scales: DevicePtr,
        w13_qzeros: DevicePtr,
        w2_qweight: DevicePtr,
        w2_scales: DevicePtr,
        w2_qzeros: DevicePtr,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
        layout: OnecatQuantLayout,
    },
    /// Native GGUF raw-block experts (`__dp4a` + fused SwiGLU -> Q8_1).
    GgufNative {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        w13_type: OnecatGgmlType,
        w2_type: OnecatGgmlType,
    },
}

pub(super) struct MoeExpertsWeights {
    pub(super) gate: LinearWeight,
    pub(super) format: MoeExpertFormat,
    pub(super) shared_gate: Option<LinearWeight>,
    pub(super) shared_gate_up: Option<LinearWeight>,
    pub(super) shared_down: Option<LinearWeight>,
}

pub(super) enum MoeOrDenseMlp {
    Dense {
        gate_up: LinearWeight,
        down: LinearWeight,
    },
    Moe(Box<MoeExpertsWeights>),
}

pub(super) enum Qwen4GdnBa {
    Fused(LinearWeight),
    Separate {
        in_proj_a: LinearWeight,
        in_proj_b: LinearWeight,
    },
}

pub(super) struct Qwen4GdnWeights {
    pub(super) in_proj_qkv: LinearWeight,
    pub(super) in_proj_z: LinearWeight,
    pub(super) in_proj_ba: Qwen4GdnBa,
    pub(super) out_proj: LinearWeight,
    pub(super) m8_in_proj: Option<PackedM8Weight>,
    pub(super) m8_in_ns: [i32; 2],
    pub(super) m8_in_ba_fused: bool,
    pub(super) m8_ba_fp16: Option<DeviceBuffer>,
    pub(super) m8_ba_n: i32,
    pub(super) m8_out_proj: Option<PackedM8Weight>,
    pub(super) conv_weight: DevicePtr,
    pub(super) conv_bias: DevicePtr,
    pub(super) a_log: DevicePtr,
    pub(super) dt_bias: DevicePtr,
    pub(super) norm_weight: DevicePtr,
    pub(super) gdn_state_idx: usize,
}

pub(super) struct Qwen4AttnWeights {
    pub(super) q_proj: LinearWeight,
    pub(super) q_gate_proj: Option<LinearWeight>,
    pub(super) k_proj: LinearWeight,
    pub(super) v_proj: LinearWeight,
    pub(super) o_proj: LinearWeight,
    pub(super) m8_in_proj: Option<PackedM8Weight>,
    pub(super) m8_in_ns: [i32; 5],
    pub(super) m8_in_count: usize,
    pub(super) m8_in_has_gate: bool,
    pub(super) m8_in_has_idx: bool,
    pub(super) m8_o_proj: Option<PackedM8Weight>,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
    pub(super) indexer: Option<QsaIndexerWeights>,
    pub(super) kv_layer_idx: usize,
}

pub(super) enum Qwen4AttnBlock {
    Gdn(Qwen4GdnWeights),
    FullOrQsa(Qwen4AttnWeights),
}

pub(super) struct Qwen4Layer {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) attn_hc: Option<HcWeights>,
    pub(super) mlp_hc: Option<HcWeights>,
    pub(super) attn: Qwen4AttnBlock,
    pub(super) mlp: MoeOrDenseMlp,
}

// ============================================================================
// DFlash2 Speculative Draft Model State (5 layers, grouped conv, target aux tap)
// ============================================================================

pub(super) struct DFlash2LayerWeights {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) q_proj: LinearWeight,
    pub(super) k_proj: LinearWeight,
    pub(super) v_proj: LinearWeight,
    pub(super) o_proj: LinearWeight,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
    pub(super) attn_conv_base: DevicePtr, // [2, taps, hidden] FP16
    pub(super) attn_conv_proj: LinearWeight, // [2 * taps * num_groups, hidden] FP16
    pub(super) mlp_conv_base: DevicePtr,
    pub(super) mlp_conv_proj: LinearWeight,
    pub(super) gate_up_proj: LinearWeight,
    pub(super) down_proj: LinearWeight,
    pub(super) m8_qkv: Option<PackedM8Weight>,
    pub(super) m8_qkv_ns: [i32; 3],
    pub(super) m8_kv_ctx: Option<PackedM8Weight>,
    pub(super) m8_kv_ctx_ns: [i32; 2],
    pub(super) m8_o: Option<PackedM8Weight>,
    pub(super) m8_attn_conv: Option<PackedM8Weight>,
    pub(super) m8_mlp_conv: Option<PackedM8Weight>,
    pub(super) packed_attn_conv: Option<DeviceBuffer>,
    pub(super) packed_mlp_conv: Option<DeviceBuffer>,
    pub(super) m8_gate_up: Option<PackedM8Weight>,
    pub(super) m8_down: Option<PackedM8Weight>,
}

/// Shared immutable weights + disjoint-block context KV caches for Qwen4 DFlash2
/// (`Send + Sync`, shared via `Arc<Qwen4DFlash2Shared>` between Main Path and Prefill Lane).
pub(super) struct Qwen4DFlash2Shared {
    pub(super) kv_blocks: usize,
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    pub(super) num_layers: usize,
    pub(super) hidden_size: i32,
    pub(super) inter_local: i32,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) mask_token_id: i32,
    pub(super) conv_taps: i32,
    pub(super) conv_group_size: i32,
    pub(super) conv_num_groups: i32,
    pub(super) sliding_window: i32,
    pub(super) is_causal: bool,
    pub(super) target_layer_ids: Vec<usize>,

    pub(super) fc: LinearWeight,
    pub(super) m8_fc: Option<PackedM8Weight>,
    pub(super) hidden_norm: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) layers: Vec<DFlash2LayerWeights>,

    pub(super) cos_sin_cache: DeviceBuffer, // full rotary_dim = 128
    pub(super) k_caches: Vec<DeviceBuffer>,
    pub(super) v_caches: Vec<DeviceBuffer>,
    pub(super) m8_all_ctx_kv: Option<PackedM8Weight>,
    pub(super) ring_meta: Option<super::dflash2_ring::RingMeta>,
}

/// Private per-runner DFlash2 aux-tap and context-KV scratch allocated on the Prefill Lane.
pub(super) struct Qwen4DFlash2CtxScratch {
    pub(super) d_aux_taps: Vec<DeviceBuffer>,
    pub(super) d_aux_cat: DeviceBuffer,
    pub(super) d_ctx_hidden: DeviceBuffer,
    pub(super) d_draft_k: DeviceBuffer,
    pub(super) d_draft_v: DeviceBuffer,
    pub(super) d_ring_slots: Option<DeviceBuffer>,
    pub(super) h_ring_slots: Option<PinnedBuf<i32>>,
    pub(super) ctx_chunk_cap: usize,
}

impl Qwen4DFlash2CtxScratch {
    pub(super) fn alloc(
        sess: &Session,
        shared: &Qwen4DFlash2Shared,
        max_tokens: usize,
        ctx_chunk_cap: usize,
    ) -> Result<Self> {
        let cap = ctx_chunk_cap.max(1).min(max_tokens.max(1));
        let h = shared.hidden_size as usize;
        let df_kv_dim = (shared.local_kv_heads * shared.head_dim) as usize;
        let mut d_aux_taps = Vec::with_capacity(shared.target_layer_ids.len());
        for _ in 0..shared.target_layer_ids.len() {
            d_aux_taps.push(sess.alloc_buffer(max_tokens * h * 2)?);
        }
        let (d_ring_slots, h_ring_slots) = if shared.ring_meta.is_some() {
            (
                Some(sess.alloc_buffer(max_tokens * 4)?),
                Some(PinnedBuf::filled(max_tokens, -1)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            d_aux_taps,
            d_aux_cat: sess.alloc_buffer(cap * shared.target_layer_ids.len() * h * 2)?,
            d_ctx_hidden: sess.alloc_buffer(cap * h * 2)?,
            d_draft_k: sess.alloc_buffer(cap * df_kv_dim * 2)?,
            d_draft_v: sess.alloc_buffer(cap * df_kv_dim * 2)?,
            d_ring_slots,
            h_ring_slots,
            ctx_chunk_cap: cap,
        })
    }

    #[inline]
    pub(super) fn as_ref(&self) -> Qwen4DFlash2CtxScratchRef<'_> {
        Qwen4DFlash2CtxScratchRef {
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

/// Borrowed view over either Main Path (`DFlash2State`) or Prefill Lane (`Qwen4DFlash2CtxScratch`)
/// buffers for `Qwen4DFlash2Shared::populate_context_kv_with_scratch`.
pub(super) struct Qwen4DFlash2CtxScratchRef<'a> {
    pub(super) d_aux_taps: &'a [DeviceBuffer],
    pub(super) d_aux_cat: &'a DeviceBuffer,
    pub(super) d_ctx_hidden: &'a DeviceBuffer,
    pub(super) d_draft_k: &'a DeviceBuffer,
    pub(super) d_draft_v: &'a DeviceBuffer,
    pub(super) d_ctx_kv_all: Option<&'a DeviceBuffer>,
    pub(super) ctx_chunk_cap: usize,
    /// `true` on Main Path (exclusive owner of decode-only global BSS GEMMs);
    /// `false` on concurrent Mini-PD Prefill Lane (must skip `m <= 64` QPN8 BSS paths).
    pub(super) allow_global_bss: bool,
}

pub(super) struct DFlash2State {
    pub(super) ring: Option<super::dflash2_ring::Ring>,
    pub(super) shared: Arc<Qwen4DFlash2Shared>,

    // Aux hidden capture buffers during target forward ([max_step_tokens, hidden_size])
    pub(super) d_aux_taps: Vec<DeviceBuffer>,
    pub(super) d_aux_cat: DeviceBuffer, // [max_step_tokens, 5 * hidden_size]
    pub(super) d_ctx_hidden: DeviceBuffer, // [max_step_tokens, hidden_size]
    pub(super) d_ctx_kv_all: DeviceBuffer, // [max_df_toks, 5 * 2 * df_kv_dim] FP16

    // Coalesced single-DMA i32 metadata slabs (5 draft slots & 12 verify slots,
    // each `meta_slot_elems` i32s = 256B-aligned -> 2 cudaMemcpyAsync instead of 17!)
    pub(super) meta_slot_elems: usize,
    pub(super) d_df_meta_slab: DeviceBuffer,
    pub(super) h_df_meta_slab: PinnedBuf<i32>,
    pub(super) d_ver_meta_slab: DeviceBuffer,
    pub(super) h_ver_meta_slab: PinnedBuf<i32>,
    pub(super) short_verify_graphs: BucketedGraphRunner,
    pub(super) verify_l0_graphs: BucketedGraphRunner,
    pub(super) short_verify_l1_39_graphs: BucketedGraphRunner,
    pub(super) long_verify_l1_39_graphs: BucketedGraphRunner,
    pub(super) short_verify_l1_39_logit_graphs: BucketedGraphRunner,
    pub(super) long_verify_l1_39_logit_graphs: BucketedGraphRunner,
    pub(super) short_verify_l1_39_topk_graphs: BucketedGraphRunner,
    pub(super) long_verify_l1_39_topk_graphs: BucketedGraphRunner,
    pub(super) d_verify_topk_pair: DeviceBuffer,
    pub(super) d_verify_topk_gather_pair: DeviceBuffer,
    pub(super) ver_meta_safe_ev: Event,
    pub(super) ver_meta_h2d_done_ev: Event,
    pub(super) df_meta_h2d_done_ev: Event,
    pub(super) draft_ids_ready_ev: Event,
    pub(super) verify_lm_done_ev: Event,
    pub(super) d_draft_residual: DeviceBuffer, // FP32 range-preserving BF16 residual stream!
    pub(super) d_draft_embed_fp16: DeviceBuffer, // FP16 input embeddings [max_df_toks, H]
    pub(super) d_draft_row_scales: DeviceBuffer, // FP32 per-row MLP power-of-2 scales [max_df_toks]
    pub(super) d_draft_hidden: DeviceBuffer,
    pub(super) d_draft_conv_delta: DeviceBuffer,
    pub(super) d_draft_conv_out: DeviceBuffer,
    pub(super) d_draft_q: DeviceBuffer,
    pub(super) d_draft_k: DeviceBuffer,
    pub(super) d_draft_v: DeviceBuffer,
    pub(super) d_draft_attn_out: DeviceBuffer,
    pub(super) d_draft_gate_up: DeviceBuffer,
    pub(super) d_draft_mlp_mid: DeviceBuffer,
    pub(super) d_draft_mask_hidden: DeviceBuffer, // [max_batch * steps, hidden_size]
    pub(super) d_draft_mask_row_ids: DeviceBuffer, // [steps + 1, max_batch * steps] static gather LUT
    pub(super) draft_mask_stride: usize,           // max_batch * steps
    pub(super) d_draft_out_ids: DeviceBuffer,      // [max_batch * steps] i32
    pub(super) d_verify_out_ids: DeviceBuffer,     // [max_batch * (steps + 1)] i32
    pub(super) candidate_selector: Option<SpecCandidateSelector>,

    // Pinned host staging buffers for zero-alloc, zero-stall async DMA
    pub(super) h_ver_block_table: PinnedBuf<i32>,
    pub(super) last_uploaded_bt: Vec<i32>,
    pub(super) last_uploaded_bt_row_lens: Vec<usize>,
    pub(super) last_uploaded_bt_stride: usize,
    pub(super) h_draft_ids: PinnedBuf<i32>,
    pub(super) h_verify_ids: PinnedBuf<i32>,
    pub(super) verify_ids_done: Event,
    pub(super) sync_launched_in_round: bool,
    pub(super) prev_round_synced_async: bool,
    pub(super) last_verify_eff_b: usize,
    pub(super) last_verify_k: usize,
    pub(super) last_verify_topk_ready: bool,
    pub(super) last_verify_topk_rows: i32,
    pub(super) last_verify_use_graph: bool,
    pub(super) last_verify_sync_key: u64,
}

impl DFlash2State {
    // Slot 13 is private to draft sync. The next draft DMA can overwrite its own
    // metadata while the previous round is still committing target features.
    pub(super) fn sync_slots(&self) -> DevicePtr {
        self.ver_slot_ptr(if self.ring.is_some() { 13 } else { 2 })
    }
    pub(super) fn verify_slots(&self, rope: bool) -> usize {
        if self.ring.is_some() {
            14
        } else if rope {
            13
        } else {
            12
        }
    }
    // Draft slab slots: 0=tokens, 1=positions, 2=slots, 3=seq_lens, 4=q_start
    #[inline]
    pub(super) fn df_slot_ptr(&self, slot: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_df_meta_slab, slot * self.meta_slot_elems * 4)
    }

    // Verify slab slots:
    //  0=tokens, 1=positions (physical KV), 2=slots, 3=seq_lens, 4=seq_lens_cb, 5=tok_to_seq,
    //  6=q_start, 7=state_slots, 8=gdn_state_slots, 9=gdn_replay_lens, 10=gdn_rmap,
    //  11=out_state_slots, 12=rope_positions (kv_pos + mrope_position_delta)
    #[inline]
    pub(super) fn ver_slot_ptr(&self, slot: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_ver_meta_slab, slot * self.meta_slot_elems * 4)
    }

    #[inline]
    pub(super) fn ver_slot_ptr_mut(&self, slot: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_ver_meta_slab, slot * self.meta_slot_elems * 4)
    }

    #[inline]
    pub(super) fn invalidate_bt_cache(&mut self) {
        self.last_uploaded_bt_row_lens.fill(0);
        self.last_uploaded_bt_stride = 0;
        self.prev_round_synced_async = false;
    }

    #[inline]
    pub(super) fn ctx_scratch_ref(&self) -> Qwen4DFlash2CtxScratchRef<'_> {
        let row_bytes = ((self.shared.hidden_size as usize) * 2).max(2);
        Qwen4DFlash2CtxScratchRef {
            d_aux_taps: &self.d_aux_taps,
            d_aux_cat: &self.d_aux_cat,
            d_ctx_hidden: &self.d_ctx_hidden,
            d_draft_k: &self.d_draft_k,
            d_draft_v: &self.d_draft_v,
            d_ctx_kv_all: Some(&self.d_ctx_kv_all),
            ctx_chunk_cap: (self.d_ctx_hidden.len() / row_bytes).max(1),
            allow_global_bss: true,
        }
    }
}

/// Device metadata pointers resolved for a single target forward invocation.
#[derive(Copy, Clone)]
pub(super) struct TargetStepPtrs {
    pub(super) token_ids: DevicePtr,
    /// Physical KV positions (`0..kv_len`), ALWAYS used for QSA cblock/page indexing & causal masks.
    pub(super) positions: DevicePtr,
    /// 1D RoPE lookup positions (`positions + mrope_position_delta`; aliases `positions` when delta==0).
    pub(super) rope_positions: DevicePtr,
    pub(super) slot_mapping: DevicePtr,
    pub(super) seq_lens: DevicePtr,
    pub(super) seq_lens_cb: DevicePtr,
    pub(super) tok_to_seq: DevicePtr,
    pub(super) q_start: DevicePtr,
    pub(super) state_slots: DevicePtr,
    pub(super) gdn_state_slots: DevicePtr,
    pub(super) gdn_replay_lens: DevicePtr,
    pub(super) gdn_rmap: DevicePtr,
    pub(super) out_state_slots: DevicePtr,
}
