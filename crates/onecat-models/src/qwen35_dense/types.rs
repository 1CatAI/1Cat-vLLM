// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense model weight and MTP state types.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DevicePtr, Event, OnecatKvCodec, PinnedBuf, Session};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::{
    DenseMlpWeights, HybridGdnPool, KvLayerStorage, PackedQpnWeight, PagedKvArena, VisionBridge,
};

pub(super) enum GdnQkvzProj {
    Fused(LinearWeight),
    Separate {
        in_proj_qkv: LinearWeight,
        in_proj_z: LinearWeight,
    },
}

pub(super) enum GdnBaProj {
    Fused(LinearWeight),
    Separate {
        in_proj_a: LinearWeight,
        in_proj_b: LinearWeight,
    },
}

pub(super) struct GdnLayerWeights {
    pub(super) in_proj_qkvz: GdnQkvzProj,
    pub(super) in_proj_ba: GdnBaProj,
    pub(super) out_proj: LinearWeight,
    pub(super) conv_weight: DevicePtr,
    pub(super) conv_bias: DevicePtr,
    pub(super) a_log: DevicePtr,
    pub(super) dt_bias: DevicePtr,
    pub(super) norm_weight: DevicePtr,
    pub(super) gdn_state_idx: usize,
}

pub(super) enum KvProj {
    Fused(LinearWeight),
    Separate {
        k_proj: LinearWeight,
        v_proj: LinearWeight,
    },
}

impl KvProj {
    pub(super) fn resolve(arena: &WeightArena, prefix: &str) -> Result<Self> {
        if let Some(kv) = LinearWeight::resolve_opt(arena, &format!("{prefix}.kv_proj")) {
            Ok(Self::Fused(kv))
        } else {
            Ok(Self::Separate {
                k_proj: LinearWeight::resolve(arena, &format!("{prefix}.k_proj"))?,
                v_proj: LinearWeight::resolve(arena, &format!("{prefix}.v_proj"))?,
            })
        }
    }
}

pub(super) enum FullAttnQkvProj {
    FusedAll {
        qkv_gate: LinearWeight,
        has_gate: bool,
    },
    FusedQGate {
        q_qgate: LinearWeight,
        kv: KvProj,
    },
    Separate {
        q_proj: LinearWeight,
        q_gate_proj: Option<LinearWeight>,
        kv: KvProj,
    },
}

impl FullAttnQkvProj {
    pub(super) fn resolve(
        arena: &WeightArena,
        prefix: &str,
        attn_output_gate: bool,
    ) -> Result<Self> {
        if let Some(qkv_gate) = LinearWeight::resolve_opt(arena, &format!("{prefix}.qkv_gate_proj"))
        {
            return Ok(Self::FusedAll {
                qkv_gate,
                has_gate: attn_output_gate,
            });
        }
        if let Some(q_qgate) = LinearWeight::resolve_opt(arena, &format!("{prefix}.q_qgate_proj")) {
            let kv = KvProj::resolve(arena, prefix)?;
            return Ok(Self::FusedQGate { q_qgate, kv });
        }
        let q_proj = LinearWeight::resolve(arena, &format!("{prefix}.q_proj"))?;
        let q_gate_proj = if attn_output_gate {
            Some(LinearWeight::resolve(
                arena,
                &format!("{prefix}.q_gate_proj"),
            )?)
        } else {
            None
        };
        let kv = KvProj::resolve(arena, prefix)?;
        Ok(Self::Separate {
            q_proj,
            q_gate_proj,
            kv,
        })
    }

    #[inline]
    pub(super) fn has_output_gate(&self) -> bool {
        match self {
            Self::FusedAll { has_gate, .. } => *has_gate,
            Self::FusedQGate { .. } => true,
            Self::Separate { q_gate_proj, .. } => q_gate_proj.is_some(),
        }
    }
}

pub(super) struct FullAttnLayerWeights {
    pub(super) qkv: FullAttnQkvProj,
    pub(super) o_proj: LinearWeight,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
    pub(super) kv_layer_idx: usize,
}

pub(super) enum AttnBlockWeights {
    Gdn(GdnLayerWeights),
    Full(FullAttnLayerWeights),
}

pub(super) struct DecoderLayerWeights {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) attn: AttnBlockWeights,
    pub(super) mlp: DenseMlpWeights,
}

pub(super) struct QuantizedMtpWeight {
    pub(super) _codes: DeviceBuffer,
    pub(super) _scales: DeviceBuffer,
}

pub(super) struct MtpQuantizedLayer {
    pub(super) _owned: Vec<QuantizedMtpWeight>,
    pub(super) fc: LinearWeight,
    pub(super) attn_qkv: FullAttnQkvProj,
    pub(super) attn_o: LinearWeight,
    pub(super) mlp_gate_up: LinearWeight,
    pub(super) mlp_down: LinearWeight,
}

pub(super) struct MtpWeights {
    pub(super) pre_fc_norm_embedding: DevicePtr,
    pub(super) pre_fc_norm_hidden: DevicePtr,
    pub(super) fc: LinearWeight,
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) attn_qkv: FullAttnQkvProj,
    pub(super) attn_o: LinearWeight,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
    pub(super) mlp_gate_up: LinearWeight,
    pub(super) mlp_down: LinearWeight,
    pub(super) final_norm: DevicePtr,
}

/// Immutable / disjoint-slot standalone MTP state shared between Main Path and Prefill Lane.
pub(super) struct MtpShared {
    pub(super) weights: MtpWeights,
    // Boot-time NVFP4 QPN2 copies of MTP layer FP16 weights for fast M <= 40 draft/sync
    pub(super) quant_layer: Option<MtpQuantizedLayer>,
    pub(super) kv: KvLayerStorage,
    // Speculative draft layer's private KV codec: INT8 even when Target KV is FP16
    // (100% lossless on Target Verify distribution; halves draft/sync KV bandwidth & VRAM).
    pub(super) kv_codec: OnecatKvCodec,
}

/// Borrowed private MTP pre-FC staging buffers passed into `Qwen35ExecView::forward_mtp_layer_core`.
pub(super) struct Qwen35MtpCoreScratch<'a> {
    pub(super) d_norm_tmp: &'a DeviceBuffer,
    pub(super) d_fc_buf: &'a DeviceBuffer,
}

pub(super) struct MtpRunnerState {
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    pub(super) shared: Arc<MtpShared>,

    // Persistent per-sequence MTP state indexed by stable `mtp_seq_slot in 0..max_batch_total`
    pub(super) d_seq_hidden: DeviceBuffer,
    pub(super) d_seq_draft0: DeviceBuffer,

    // Fixed scratch buffers for MTP pre-FC norm, FC slice/concat, draft loop & verify outputs
    pub(super) d_norm_tmp: DeviceBuffer,
    pub(super) d_fc_buf: DeviceBuffer,
    pub(super) d_in_hidden: DeviceBuffer,
    pub(super) d_token_ids: DeviceBuffer,
    pub(super) d_positions: DeviceBuffer,
    pub(super) d_slot_mapping: DeviceBuffer,
    pub(super) d_seq_lens: DeviceBuffer,
    pub(super) d_query_start_loc: DeviceBuffer,
    pub(super) d_accept_indices: DeviceBuffer,

    // Target verify GDN per-token candidate output slots + contiguous draft+verify staging
    pub(super) d_out_state_slots: DeviceBuffer,
    pub(super) d_draft_next_tok: DeviceBuffer,
    pub(super) draft_out_cap: usize,
    pub(super) d_round_out: DeviceBuffer,
    // Packed single-H2D metadata staging buffers for coalesced MTP prep/advance/sync
    pub(super) d_round_meta: DeviceBuffer,
    pub(super) d_sync_meta: DeviceBuffer,

    // Last verify dims (used if post-verify sync runs eagerly without a captured bucket)
    pub(super) last_verify_max_blocks: i32,
    pub(super) last_verify_max_kv_len: i32,

    // Reusable page-locked host staging buffers (zero per-step heap churn or H2D/D2H stalls)
    pub(super) h_draft_pos: PinnedBuf<i32>,
    pub(super) h_draft_slots: PinnedBuf<i32>,
    pub(super) h_draft_seq_lens: PinnedBuf<i32>,
    pub(super) h_draft_q_start: PinnedBuf<i32>,
    pub(super) h_verify_tokens: PinnedBuf<i32>,
    pub(super) h_verify_pos: PinnedBuf<i32>,
    pub(super) h_verify_slots: PinnedBuf<i32>,
    pub(super) h_verify_seq_lens: PinnedBuf<i32>,
    pub(super) h_verify_q_start: PinnedBuf<i32>,
    pub(super) h_verify_state_slots: PinnedBuf<i32>,
    pub(super) h_verify_out_state_slots: PinnedBuf<i32>,
    pub(super) h_sync_tokens: PinnedBuf<i32>,
    pub(super) h_accept_indices: PinnedBuf<i32>,
    pub(super) h_round_meta: PinnedBuf<i32>,
    pub(super) h_sync_meta: PinnedBuf<i32>,
    pub(super) h_round_out: PinnedBuf<i32>,

    // Per-row active-prefix incremental block_table diff cache (avoids 1 MB/rd H2D at C=16/256K)
    pub(super) last_bt: Vec<i32>,
    pub(super) last_bt_row_lens: Vec<usize>,
    pub(super) last_bt_stride: usize,

    // Event recorded right after greedy verify D2H so MTP_SYNC_GRAPH runs overlapped on GPU
    // while host commits & dispatches Round N+1 (`sync_launched_in_round == true`).
    pub(super) verify_done_ev: Event,
    pub(super) sync_launched_in_round: bool,

    // Lazily packed INT4-QPN4 Target Verify coarse LM head (exact FP16 Stage-2 certified, M <= 8)
    pub(super) qpn4_verify_head: Option<PackedQpnWeight>,
    pub(super) qpn4_verify_initialized: bool,
}

impl MtpRunnerState {
    #[inline]
    pub(super) fn invalidate_bt_cache(&mut self) {
        self.last_bt_row_lens.fill(0);
        self.last_bt_stride = 0;
        self.sync_launched_in_round = false;
    }

    #[inline]
    pub(super) fn core_scratch(&self) -> Qwen35MtpCoreScratch<'_> {
        Qwen35MtpCoreScratch {
            d_norm_tmp: &self.d_norm_tmp,
            d_fc_buf: &self.d_fc_buf,
        }
    }
}

/// Shared read-only / disjoint-slot state (`Send + Sync`) owned via `Arc<Qwen35Shared>` by both
/// `Qwen35DenseRank` (Main Path) and `Qwen35PrefillLaneRunner` (Same-GPU Mini-PD Prefill Lane).
pub(super) struct Qwen35Shared {
    // Keep WeightArena alive for the entire lifetime of weight DevicePtr handles!
    pub(super) _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,

    // Model hyperparameters (per-rank local dims)
    pub(super) vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) inter_local: i32,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) rotary_dim: i32,
    pub(super) rope_theta: f32,
    pub(super) mrope_section: [i32; 3],
    pub(super) mrope_interleaved: bool,
    pub(super) rms_eps: f32,
    pub(super) gemma_rms_norm: bool,

    // Capacity & graph-padding sentinels
    pub(super) graph_max_kv_len: i32,
    pub(super) max_blocks_per_seq_cap: usize,
    pub(super) max_lane_seqs: usize,

    // Weight pointers into `_arena`
    pub(super) embed_tokens: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) layers: Vec<DecoderLayerWeights>,

    // Shared runtime tables & disjoint-slot KV/GDN arenas
    pub(super) cos_sin_cache: DeviceBuffer,
    pub(super) kv_arena: PagedKvArena,
    pub(super) gdn_pool: HybridGdnPool,

    // Optional shared speculative weights & context KV caches
    pub(super) dflash2_shared: Option<Arc<DFlash2Shared>>,
    pub(super) mtp_shared: Option<Arc<MtpShared>>,
}

/// Private activation & workspace scratch buffers (one instance owned by `Qwen35DenseRank`,
/// one independently allocated on `lane_sess` by `Qwen35PrefillLaneRunner`).
pub(super) struct Qwen35Scratch {
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_hidden_k16: DeviceBuffer,
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_fused_proj: DeviceBuffer,
    pub(super) d_ba_fused: DeviceBuffer,
    pub(super) d_qkv: DeviceBuffer,
    pub(super) d_z_or_gate: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_a: DeviceBuffer,
    pub(super) d_b: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_attn_out_k16: DeviceBuffer,
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_mlp_aux: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,
    pub(super) d_mlp_mid_k16: DeviceBuffer,
    pub(super) d_workspace: DeviceBuffer,
}

impl Qwen35Scratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        layers: &[DecoderLayerWeights],
        hidden_size: i32,
        inter_local: i32,
        local_q_heads: i32,
        local_kv_heads: i32,
        head_dim: i32,
        gdn_pool: &HybridGdnPool,
        max_tokens: usize,
        has_mtp: bool,
        is_lane: bool,
    ) -> Result<Self> {
        let max_t = max_tokens.max(1);
        let q_dim_local = (local_q_heads * head_dim) as usize;
        let kv_dim_local = (local_kv_heads * head_dim) as usize;
        let qkv_buf_cols = (gdn_pool.qkv_dim_local as usize).max(q_dim_local);
        let z_or_gate_cols = (gdn_pool.v_dim_local as usize).max(q_dim_local);
        let attn_out_cols = (gdn_pool.v_dim_local as usize).max(q_dim_local);
        let fused_proj_cols = (gdn_pool.qkv_dim_local as usize + gdn_pool.v_dim_local as usize)
            .max(2 * q_dim_local + 2 * kv_dim_local)
            .max(1);
        let ba_cols = (gdn_pool.v_heads_local as usize).max(1);

        let any_separate_mlp = layers.iter().any(|l| l.mlp.is_separate());
        let need_d_gate_up =
            has_mtp || any_separate_mlp || layers.iter().any(|l| match &l.mlp {
                DenseMlpWeights::FusedGateUp { gate_up_proj, .. } => {
                    !matches!(gate_up_proj, LinearWeight::Nvfp4 { n, .. } if *n > 0 && *n % 64 == 0)
                }
                DenseMlpWeights::Separate { .. } => true,
            });
        let any_fused_silu_quant = layers.iter().any(|l| {
            matches!(
                &l.mlp,
                DenseMlpWeights::FusedGateUp {
                    gate_up_proj: LinearWeight::Nvfp4 { .. }
                        | LinearWeight::Wna16 { .. }
                        | LinearWeight::GgufNative { .. },
                    ..
                }
            )
        });

        // All quantized prefill GEMM kernels (NVFP4/FP8/WNA16/GGUF) strip-chunk along N when
        // workspace is smaller than a full `[M, 2*inter_local]` gate+up tile, so cap the fused
        // gate+up workspace at 256 MiB (128 MiB on Prefill Lane) while always keeping full GDN
        // WY and in-place FP8 QPN8 prepack room. Pure FP8/FP16/BF16 models without MTP write
        // directly to `d_gate_up` and need zero `fused_gu_extra`.
        const MAX_MAIN_FUSED_GU_WS: usize = 256 * 1024 * 1024;
        const MAX_LANE_FUSED_GU_WS: usize = 128 * 1024 * 1024;
        let largest_weight_elems =
            (2 * inter_local as usize).max(hidden_size as usize) * (hidden_size as usize);
        let largest_weight_fp16 = largest_weight_elems * 2;
        let fused_gu_extra = if any_fused_silu_quant || has_mtp {
            max_t * (2 * inter_local as usize) * 2
        } else {
            0
        };
        let fused_gu_cap = if is_lane {
            MAX_LANE_FUSED_GU_WS
        } else {
            MAX_MAIN_FUSED_GU_WS
        };
        let prefill_fused_gu_ws = largest_weight_fp16
            .saturating_add(fused_gu_extra)
            .saturating_add(4096)
            .min(fused_gu_cap);
        let fp8_prepack_ws = if is_lane { 0 } else { largest_weight_elems };
        let gdn_wy_ws_bytes = if !gdn_pool.layers.is_empty() {
            let k_ws = 2 * (gdn_pool.k_heads_local as usize) * max_t * 128 * 2;
            let v_ws = (gdn_pool.v_heads_local as usize)
                * max_t
                * (2 * 128 * 2 + 64 * 2 + 128 * 4 + 2 * 4);
            k_ws + v_ws + 4096
        } else {
            0
        };
        let min_ws = if is_lane {
            32 * 1024 * 1024
        } else {
            96 * 1024 * 1024
        };
        let workspace_bytes = prefill_fused_gu_ws
            .max(gdn_wy_ws_bytes)
            .max(fp8_prepack_ws)
            .saturating_add(4 * 1024 * 1024)
            .max(min_ws);

        Ok(Self {
            d_hidden: sess.alloc_buffer(max_t * (hidden_size as usize) * 2)?,
            d_hidden_k16: sess.alloc_buffer(128 * (hidden_size as usize) * 2)?,
            d_residual: sess.alloc_buffer(max_t * (hidden_size as usize) * 2)?,
            d_fused_proj: sess.alloc_buffer(max_t * fused_proj_cols * 2)?,
            d_ba_fused: sess.alloc_buffer(max_t * 2 * ba_cols * 2)?,
            d_qkv: sess.alloc_buffer(max_t * qkv_buf_cols * 2)?,
            d_z_or_gate: sess.alloc_buffer(max_t * z_or_gate_cols * 2)?,
            d_k: sess.alloc_buffer(max_t * kv_dim_local * 2)?,
            d_v: sess.alloc_buffer(max_t * kv_dim_local * 2)?,
            d_a: sess.alloc_buffer(max_t * ba_cols * 2)?,
            d_b: sess.alloc_buffer(max_t * ba_cols * 2)?,
            d_attn_out: sess.alloc_buffer(max_t * attn_out_cols * 2)?,
            d_attn_out_k16: sess.alloc_buffer(128 * attn_out_cols * 2)?,
            d_gate_up: sess.alloc_buffer(if need_d_gate_up {
                max_t * (2 * inter_local as usize) * 2
            } else {
                256
            })?,
            d_mlp_aux: sess.alloc_buffer(if any_separate_mlp {
                max_t * (inter_local as usize) * 2
            } else {
                256
            })?,
            d_mlp_mid: sess.alloc_buffer(max_t * (inter_local as usize) * 2)?,
            d_mlp_mid_k16: sess.alloc_buffer(128 * (inter_local as usize) * 2)?,
            d_workspace: sess.alloc_buffer(workspace_bytes)?,
        })
    }
}

/// Unified zero-copy execution view shared by `Qwen35DenseRank` and `Qwen35PrefillLaneRunner`
/// so both execute the exact same 64-layer GDN/FullGQA/MLP/MTP kernels with zero duplication.
pub(super) struct Qwen35ExecView<'a> {
    pub(super) shared: &'a Qwen35Shared,
    pub(super) scratch: &'a Qwen35Scratch,
    pub(super) has_active_mrope: bool,
    pub(super) mrope_positions_ptr: DevicePtr,
    pub(super) vision: Option<&'a VisionBridge>,
    pub(super) lora: Option<&'a crate::blocks::lora::LoraPool>,
    pub(super) df_aux_taps: Option<&'a [DeviceBuffer]>,
    pub(super) allow_verify_gdn_3in1: bool,
}

/// Device metadata pointers resolved for a single `Qwen35DenseRank` target forward pass.
/// Aliases `self.step_io` + `gdn_pool.replay` for normal/MTP steps, or DFlash2's 13-slot
/// coalesced verify slab (`ver_slot_ptr(...)`) for zero-copy DFlash2 Target Verify!
#[derive(Copy, Clone)]
pub(super) struct TargetForwardPtrs {
    pub(super) token_ids: DevicePtr,
    pub(super) positions: DevicePtr,
    pub(super) slot_mapping: DevicePtr,
    pub(super) block_table: DevicePtr,
    pub(super) seq_lens: DevicePtr,
    pub(super) query_start_loc: DevicePtr,
    pub(super) state_slots: DevicePtr,
    pub(super) replay_lens: DevicePtr,
    pub(super) rmap: DevicePtr,
    pub(super) out_state_slots: DevicePtr,
}
