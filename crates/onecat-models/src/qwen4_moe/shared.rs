// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared immutable/disjoint-slot state, private scratch, and execution view
// for Qwen4-MoE Main Path and Same-GPU Mini-PD Prefill Lane (safe Rust).

use std::sync::{Arc, OnceLock};

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, HcPeerPool, OnecatStream, Session};
use onecat_plan::{AccelDecision, LmHeadAccelPolicy};
use onecat_weights::WeightArena;

use crate::blocks::{
    DcpAttentionState, HybridGdnPool, PagedKvArena, UnifiedLmHead, VisionBridge, VocabParallelEmbed,
};

use super::foreign_engram::{ForeignEngramScratch, ForeignEngramShared};
use super::mtp_weights::{Qwen4MtpShared, Qwen4MtpState};
use super::types::{
    DFlash2State, HcWeights, PleScratch, PleShared, Qwen4DFlash2Shared, Qwen4Layer,
};

/// Shared read-only weights and disjoint-slot KV/GDN/QSA/PLE/speculative caches for `Qwen4MoeRank`.
///
/// Strictly `Send + Sync` (zero `unsafe`, zero `!Sync` fields) so Main Path and
/// `Qwen4PrefillLaneRunner` share weights and KV/GDN/QSA/PLE state via `Arc<Qwen4Shared>` with
/// zero weight or KV/GDN duplication.
pub(super) struct Qwen4Shared {
    pub(super) _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) dcp_size: usize,

    pub(super) hidden_size: i32,
    pub(super) hc_count: i32,
    pub(super) hc_lowrank: i32,
    pub(super) hyper_dim: i32,
    pub(super) use_hc: bool,

    pub(super) inter_local: i32,
    pub(super) moe_inter_local: i32,
    pub(super) shared_inter_local: i32,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) norm_topk_prob: bool,

    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) rotary_dim: i32,
    pub(super) rope_theta: f32,
    pub(super) mrope_section: [i32; 3],
    pub(super) mrope_interleaved: bool,
    pub(super) rms_eps: f32,
    pub(super) gemma_rms_norm: bool,

    pub(super) qsa_indexer_heads: i32,
    pub(super) qsa_indexer_dim: i32,
    pub(super) qsa_indexer_budget: i32,
    pub(super) qsa_page_size_idx: i32,
    pub(super) qsa_topk_num_pages: i32,
    pub(super) has_qsa_indexer: bool,
    pub(super) gdn_sigmoid_output_gate: bool,
    pub(super) qsa_ring_slot_bytes: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) max_blocks_per_seq_cap: usize,

    pub(super) vocab_embed: VocabParallelEmbed,
    pub(super) final_norm: DevicePtr,
    pub(super) final_hc: Option<HcWeights>,
    pub(super) layers: Vec<Qwen4Layer>,

    pub(super) cos_sin_cache: DeviceBuffer,
    pub(super) kv_arena: PagedKvArena,
    pub(super) gdn_pool: HybridGdnPool,
    pub(super) k_idx_caches: Vec<DeviceBuffer>,
    pub(super) qsa_raw_k_rings: Vec<DeviceBuffer>,

    pub(super) ple: Option<Arc<PleShared>>,
    pub(super) foreign_engram: Option<Arc<ForeignEngramShared>>,
    pub(super) dflash2: Option<Arc<Qwen4DFlash2Shared>>,
    pub(super) mtp: Option<Arc<Qwen4MtpShared>>,
}

/// Geometry and sizing descriptor for allocating a private `Qwen4Scratch`.
pub(super) struct Qwen4ScratchConfig {
    pub(super) hidden_size: i32,
    pub(super) hc_count: i32,
    pub(super) hc_lowrank: i32,
    pub(super) hyper_dim: i32,
    pub(super) use_hc: bool,
    pub(super) alloc_residual: bool,
    pub(super) inter_local: i32,
    pub(super) moe_inter_local: i32,
    pub(super) shared_inter_local: i32,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) gdn_qkv_dim_local: i32,
    pub(super) gdn_v_dim_local: i32,
    pub(super) gdn_v_heads_local: i32,
    pub(super) has_qsa_indexer: bool,
    pub(super) qsa_indexer_heads: i32,
    pub(super) qsa_indexer_dim: i32,
    pub(super) qsa_topk_num_pages: i32,
    pub(super) max_tokens: usize,
    pub(super) moe_decode_slots: usize,
    pub(super) workspace_bytes: usize,
}

/// Private per-runner activation and workspace buffers.
/// Main Path (`Qwen4MoeRank`) and Prefill Lane (`Qwen4PrefillLaneRunner`) each own an
/// independent `Qwen4Scratch` so concurrent streams never alias activation or workspace memory.
pub(super) struct Qwen4Scratch {
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_hyper: DeviceBuffer,
    pub(super) d_hc_normed: DeviceBuffer,
    pub(super) d_hc_lora: DeviceBuffer,
    pub(super) d_hc_gate_logits: DeviceBuffer,
    pub(super) d_hc_inj: DeviceBuffer,

    pub(super) d_qkv: DeviceBuffer,
    pub(super) d_z_or_gate: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_a: DeviceBuffer,
    pub(super) d_b: DeviceBuffer,
    pub(super) d_ba_fused: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_idx_qk_raw: DeviceBuffer,
    pub(super) d_idx_q: DeviceBuffer,
    pub(super) d_topk_pages: DeviceBuffer,

    pub(super) d_router_logits: DeviceBuffer,
    pub(super) d_expert_ids: DeviceBuffer,
    pub(super) d_expert_weights: DeviceBuffer,
    pub(super) d_moe_out: DeviceBuffer,
    pub(super) d_moe_perm: DeviceBuffer,
    pub(super) d_moe_gids: DeviceBuffer,
    pub(super) d_moe_goff: DeviceBuffer,
    pub(super) d_moe_inter_slots: DeviceBuffer,
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,
    pub(super) d_shared_out: DeviceBuffer,
    pub(super) d_shared_gate_logit: DeviceBuffer,
    pub(super) d_ones_f32: DeviceBuffer,
    pub(super) d_workspace: DeviceBuffer,
}

impl Qwen4Scratch {
    pub(super) fn alloc(
        sess: &Session,
        cfg: &Qwen4ScratchConfig,
        stream: OnecatStream,
    ) -> Result<Self> {
        let max_t = cfg.max_tokens.max(1);
        let h = cfg.hidden_size as usize;
        let q_dim_local = (cfg.local_q_heads * cfg.head_dim) as usize;
        let kv_dim_local = (cfg.local_kv_heads * cfg.head_dim) as usize;
        let qkv_cols = (cfg.gdn_qkv_dim_local as usize).max(q_dim_local);
        let z_cols = (cfg.gdn_v_dim_local as usize).max(q_dim_local);
        let mlp_cols = (cfg.inter_local as usize)
            .max(cfg.shared_inter_local as usize)
            .max(cfg.moe_inter_local as usize);
        let gdn_v_heads = (cfg.gdn_v_heads_local as usize).max(1);
        let hc_buf_bytes = if cfg.use_hc {
            max_t * (cfg.hyper_dim as usize) * 2
        } else {
            0
        };
        let d_ones_f32 = sess.alloc_buffer(max_t * 4)?;
        d_ones_f32.copy_from_host_slice(&vec![1.0f32; max_t], stream)?;
        Ok(Self {
            d_hidden: sess.alloc_buffer(max_t * h * 2)?,
            d_residual: sess.alloc_buffer(if cfg.alloc_residual { max_t * h * 2 } else { 0 })?,
            d_hyper: sess.alloc_buffer(hc_buf_bytes)?,
            d_hc_normed: sess.alloc_buffer(hc_buf_bytes)?,
            d_hc_lora: sess.alloc_buffer(if cfg.use_hc {
                max_t * (cfg.hc_lowrank as usize) * 2
            } else {
                0
            })?,
            d_hc_gate_logits: sess.alloc_buffer(hc_buf_bytes)?,
            d_hc_inj: sess.alloc_buffer(if cfg.use_hc {
                max_t * (cfg.hc_count as usize) * 2
            } else {
                0
            })?,
            d_qkv: sess.alloc_buffer(max_t * qkv_cols * 2)?,
            d_z_or_gate: sess.alloc_buffer(max_t * z_cols * 2)?,
            d_k: sess.alloc_buffer(max_t * kv_dim_local * 2)?,
            d_v: sess.alloc_buffer(max_t * kv_dim_local * 2)?,
            d_a: sess.alloc_buffer(max_t * gdn_v_heads * 2)?,
            d_b: sess.alloc_buffer(max_t * gdn_v_heads * 2)?,
            d_ba_fused: sess.alloc_buffer(max_t * 2 * gdn_v_heads * 2)?,
            d_attn_out: sess.alloc_buffer(max_t * z_cols * 2)?,
            d_idx_qk_raw: sess.alloc_buffer(if cfg.has_qsa_indexer {
                max_t * ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_dim) as usize * 2
            } else {
                0
            })?,
            d_idx_q: sess.alloc_buffer(if cfg.has_qsa_indexer {
                max_t * (cfg.qsa_indexer_heads * cfg.qsa_indexer_dim) as usize * 2
            } else {
                0
            })?,
            d_topk_pages: sess.alloc_buffer(if cfg.has_qsa_indexer {
                max_t * (cfg.qsa_topk_num_pages as usize) * 4
            } else {
                0
            })?,
            d_router_logits: sess.alloc_buffer(max_t * (cfg.num_experts as usize) * 2)?,
            d_expert_ids: sess.alloc_buffer(max_t * (cfg.top_k as usize) * 4)?,
            d_expert_weights: sess.alloc_buffer(max_t * (cfg.top_k as usize) * 4)?,
            d_moe_out: sess.alloc_buffer(max_t * h * 2)?,
            d_moe_perm: sess.alloc_zeroed(cfg.moe_decode_slots * 4, stream)?,
            d_moe_gids: sess.alloc_zeroed(cfg.moe_decode_slots * 4, stream)?,
            d_moe_goff: sess.alloc_zeroed((cfg.moe_decode_slots + 1) * 4, stream)?,
            d_moe_inter_slots: sess
                .alloc_buffer(cfg.moe_decode_slots * (cfg.moe_inter_local as usize).max(128) * 2)?,
            d_gate_up: sess.alloc_buffer(max_t * 2 * mlp_cols * 2)?,
            d_mlp_mid: sess.alloc_buffer(max_t * mlp_cols * 2)?,
            d_shared_out: sess.alloc_buffer(max_t * h * 2)?,
            d_shared_gate_logit: sess.alloc_buffer(max_t * 2)?,
            d_ones_f32,
            d_workspace: sess.alloc_buffer(cfg.workspace_bytes)?,
        })
    }
}

/// Borrowed execution view unifying Main Path (`Qwen4MoeRank`) and Same-GPU Mini-PD
/// (`Qwen4PrefillLaneRunner`) so both invoke the exact same HC/PLE/GDN/QSA/MoE/MTP kernels
/// with zero code duplication and strict per-runner scratch/communicator isolation.
pub(super) struct Qwen4ExecView<'a> {
    pub(super) shared: &'a Qwen4Shared,
    pub(super) scratch: &'a Qwen4Scratch,
    pub(super) dcp: Option<&'a DcpAttentionState>,
    pub(super) d_block_table: &'a DeviceBuffer,
    pub(super) max_step_tokens: usize,
    pub(super) has_active_mrope: bool,
    pub(super) has_rope_pos_delta: bool,
    pub(super) mrope_positions_ptr: DevicePtr,
    pub(super) vision: Option<&'a VisionBridge>,
    pub(super) d_embed_local_ids: Option<&'a DeviceBuffer>,
    pub(super) hc_peer_pool: &'a OnceLock<Option<HcPeerPool>>,
    pub(super) ple_scratch: Option<&'a PleScratch>,
    pub(super) foreign_engram_scratch: Option<&'a ForeignEngramScratch>,
    pub(super) df_aux_taps: Option<&'a [DeviceBuffer]>,
    pub(super) allow_verify_gdn_3in1: bool,
    pub(super) sp_hc_graph_safe: bool,
    /// Speculative verify forward (verify slab): rows of up to `GDN_VERIFY_TMAX` tokens.
    pub(super) spec_verify_class: bool,
}

/// Returns `true` when `run_skinny_*_single_pass` is eligible: strictly on Main Path decode /
/// speculative-verify steps (`allow_global_bss && max_q_len <= 8 && 1 <= num_tokens <= 512`),
/// never on multi-token prefill chunks (`max_q_len > 8`) or concurrent `PrefillLane` chunks,
/// so all prefill chunk sizes (`16, 112, 512, 1024, 2032, 4096`) share the exact same
/// zero-BSS prefill MoE path (FP16 router + FP16 shared expert + FP32 SwiGLU).
#[inline]
pub(super) fn qwen4_allow_skinny_single_pass_moe(
    allow_global_bss: bool,
    num_tokens: i32,
    max_q_len: i32,
) -> bool {
    allow_global_bss && max_q_len <= 8 && num_tokens > 0 && num_tokens <= 512
}

/// Returns `true` when QPN8 INT8-quantized DFlash2 context KV projections (`m8_fc`,
/// `m8_all_ctx_kv`, `m8_kv_ctx`) are eligible: strictly on Main Path decode / speculative-verify
/// steps (`allow_global_bss && max_q_len <= 8 && 1 <= num_tokens <= 512`), never on multi-token
/// prefill chunks (`max_q_len > 8`) or concurrent `PrefillLane` chunks, so `PrefillLane`
/// (`sub_t <= 512`) and Main Path (`sub_t <= 1024`) populate bit-identical FP16 DFlash2 context KV.
#[inline]
pub(super) fn qwen4_allow_qpn8_ctx_gemm(
    allow_global_bss: bool,
    num_tokens: i32,
    max_q_len: i32,
) -> bool {
    allow_global_bss && max_q_len <= 8 && num_tokens > 0 && num_tokens <= 512
}

/// Returns `true` when 1-hop TP4 HCX (`p2p_ll`) is eligible on Main Path: strictly on decode /
/// speculative-verify steps (`max_q_len <= 8`), never on multi-token prefill chunks (`max_q_len > 8`),
/// so pre-SP layers (`Layer 0`) at `M <= 512` match both `M > 512` and `PrefillLane` bit-for-bit.
#[inline]
pub(super) fn qwen4_allow_hc_1hop_tp4(max_q_len: i32) -> bool {
    max_q_len <= 8
}

/// Returns `true` when QPN8 INT8-quantized decode projection shortcuts (`m8_in_proj`,
/// `m8_kv_proj`, `m8_o_proj`, `m8_out_proj`) are eligible: strictly on Main Path decode /
/// speculative-verify steps (`max_q_len <= 8`), never on multi-token prefill chunks
/// (`max_q_len > 8`), so cached prefix blocks (`M = 16, 32`) stay bit-identical to
/// larger FP16 prefill chunks (`M = 48, 64, ...`).
#[inline]
pub(super) fn qwen4_allow_m8_decode_proj(allow_global_bss: bool, max_q_len: i32) -> bool {
    allow_global_bss && max_q_len <= 8
}

impl Qwen4ExecView<'_> {
    /// Returns `true` on Main Path (`allow_verify_gdn_3in1 == true`) where process-global
    /// decode-only `__device__` BSS scratch kernels are exclusively owned, and `false` on the
    /// concurrent Same-GPU Mini-PD Prefill Lane so concurrent streams never race on static BSS.
    #[inline]
    pub(super) fn allow_global_bss_decode_kernels(&self) -> bool {
        self.allow_verify_gdn_3in1
    }

    #[inline]
    pub(super) fn allow_m8_decode_proj(&self, max_q_len: i32) -> bool {
        qwen4_allow_m8_decode_proj(
            self.allow_global_bss_decode_kernels(),
            self.path_q(max_q_len),
        )
    }

    /// Query length used to pick decode/verify vs prefill kernels for M-generic paths (M8
    /// projections, skinny MoE, HCX). Stage 2 (wide verification): a speculative verify row of
    /// up to `GDN_VERIFY_TMAX` tokens classifies as decode/verify, so wide suffix rounds run the
    /// same graph-safe kernels as K <= 7 rounds; prefill chunks keep their real length.
    #[inline]
    pub(super) fn path_q(&self, max_q_len: i32) -> i32 {
        if self.spec_verify_class && (max_q_len as usize) <= crate::blocks::GDN_VERIFY_TMAX {
            max_q_len.min(8)
        } else {
            max_q_len
        }
    }
}

impl Qwen4Shared {
    pub(super) fn scratch_config(
        &self,
        max_tokens: usize,
        moe_decode_slots: usize,
        workspace_bytes: usize,
        alloc_residual: bool,
    ) -> Qwen4ScratchConfig {
        Qwen4ScratchConfig {
            hidden_size: self.hidden_size,
            hc_count: self.hc_count,
            hc_lowrank: self.hc_lowrank,
            hyper_dim: self.hyper_dim,
            use_hc: self.use_hc,
            alloc_residual,
            inter_local: self.inter_local,
            moe_inter_local: self.moe_inter_local,
            shared_inter_local: self.shared_inter_local,
            num_experts: self.num_experts,
            top_k: self.top_k,
            local_q_heads: self.local_q_heads,
            local_kv_heads: self.local_kv_heads,
            head_dim: self.head_dim,
            gdn_qkv_dim_local: self.gdn_pool.qkv_dim_local,
            gdn_v_dim_local: self.gdn_pool.v_dim_local,
            gdn_v_heads_local: self.gdn_pool.v_heads_local,
            has_qsa_indexer: self.has_qsa_indexer,
            qsa_indexer_heads: self.qsa_indexer_heads,
            qsa_indexer_dim: self.qsa_indexer_dim,
            qsa_topk_num_pages: self.qsa_topk_num_pages,
            max_tokens,
            moe_decode_slots,
            workspace_bytes,
        }
    }

    /// Thread-safe zeroing of ALL Qwen4 recurrent states (GDN pool, QSA raw-K rings,
    /// standalone MTP QSA rings, and Layer-1 PLE conv state + atomic n-gram history) on
    /// disjoint logical slots.
    ///
    /// Pass `reclaim_verify = true` on Main Path and `false` on Prefill Lane so the lane
    /// never disrupts an active Main Path speculative verify round.
    pub(super) fn zero_recurrent_slots_shared(
        &self,
        slots: &[i32],
        reclaim_verify: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if reclaim_verify {
            self.gdn_pool.zero_slots_shared(slots, stream)?;
        } else {
            self.gdn_pool.zero_logical_slots_async(slots, stream)?;
        }
        for &slot in slots {
            if slot < 0 {
                continue;
            }
            let s = slot as usize;
            for ring in &self.qsa_raw_k_rings {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(ring, s * self.qsa_ring_slot_bytes),
                    0,
                    self.qsa_ring_slot_bytes,
                    stream,
                )?;
            }
            if let Some(ref mtp) = self.mtp {
                for ring in &mtp.qsa_raw_k_rings {
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf_offset(ring, s * self.qsa_ring_slot_bytes),
                        0,
                        self.qsa_ring_slot_bytes,
                        stream,
                    )?;
                }
            }
            if let Some(ref ple) = self.ple {
                ple.reset_slot(s);
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(&ple.conv_state, s * ple.conv_slot_bytes),
                    0,
                    ple.conv_slot_bytes,
                    stream,
                )?;
            }
            if let Some(ref fe) = self.foreign_engram {
                fe.reset_slot(s);
                for layer in &fe.layers {
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf_offset(&layer.conv_state, s * layer.conv_slot_bytes),
                        0,
                        layer.conv_slot_bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Thread-safe prefix-snapshot restoration of ALL Qwen4 recurrent states (GDN conv/ssm,
    /// QSA raw-K rings, standalone MTP QSA rings, and Layer-1 PLE dilated conv + atomic n-gram
    /// history) from `(src_prefix, dst_active_log)`.
    ///
    /// Pass `reclaim_verify = true` on Main Path and `false` on Prefill Lane.
    pub(super) fn restore_recurrent_slots_shared(
        &self,
        copies: &[(i32, i32)],
        reclaim_verify: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        if reclaim_verify {
            self.gdn_pool.restore_prefix_states_main(copies, stream)?;
        } else {
            self.gdn_pool.restore_prefix_states_shared(copies, stream)?;
        }
        let prefix_start = (self.gdn_pool.usable_slots + 1) as i32;
        for &(src_prefix, dst_active_log) in copies {
            if src_prefix < prefix_start || (src_prefix as usize) >= self.gdn_pool.total_slots {
                bail!(
                    "qwen4 restore_gdn_states: invalid src_prefix {} (valid {}..{})",
                    src_prefix,
                    prefix_start,
                    self.gdn_pool.total_slots
                );
            }
            if dst_active_log < 0 || (dst_active_log as usize) >= self.gdn_pool.usable_slots {
                bail!("qwen4 restore_gdn_states: invalid dst_active_log {dst_active_log}");
            }
            let src_s = src_prefix as usize;
            let dst_log_s = dst_active_log as usize;
            for ring in &self.qsa_raw_k_rings {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(ring, dst_log_s * self.qsa_ring_slot_bytes),
                    DevicePtr::from_buf_offset(ring, src_s * self.qsa_ring_slot_bytes),
                    self.qsa_ring_slot_bytes,
                    stream,
                )?;
            }
            if let Some(ref mtp) = self.mtp {
                for ring in &mtp.qsa_raw_k_rings {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(ring, dst_log_s * self.qsa_ring_slot_bytes),
                        DevicePtr::from_buf_offset(ring, src_s * self.qsa_ring_slot_bytes),
                        self.qsa_ring_slot_bytes,
                        stream,
                    )?;
                }
            }
            if let Some(ref ple) = self.ple {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&ple.conv_state, dst_log_s * ple.conv_slot_bytes),
                    DevicePtr::from_buf_offset(&ple.conv_state, src_s * ple.conv_slot_bytes),
                    ple.conv_slot_bytes,
                    stream,
                )?;
                ple.copy_ctx(src_s, dst_log_s);
            }
            if let Some(ref fe) = self.foreign_engram {
                for layer in &fe.layers {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(
                            &layer.conv_state,
                            dst_log_s * layer.conv_slot_bytes,
                        ),
                        DevicePtr::from_buf_offset(
                            &layer.conv_state,
                            src_s * layer.conv_slot_bytes,
                        ),
                        layer.conv_slot_bytes,
                        stream,
                    )?;
                }
                fe.copy_ctx(src_s, dst_log_s);
            }
        }
        Ok(())
    }

    /// Thread-safe prefix-snapshot save of ALL Qwen4 recurrent states from
    /// `(src_active_log, dst_prefix)`.
    pub(super) fn save_recurrent_slots_shared(
        &self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        self.gdn_pool.save_prefix_states(copies, stream)?;
        let prefix_start = (self.gdn_pool.usable_slots + 1) as i32;
        for &(src_active_log, dst_prefix) in copies {
            if dst_prefix < prefix_start || (dst_prefix as usize) >= self.gdn_pool.total_slots {
                bail!(
                    "qwen4 save_gdn_states: invalid dst_prefix {} (valid {}..{})",
                    dst_prefix,
                    prefix_start,
                    self.gdn_pool.total_slots
                );
            }
            if src_active_log < 0 || (src_active_log as usize) >= self.gdn_pool.usable_slots {
                bail!("qwen4 save_gdn_states: invalid src_active_log {src_active_log}");
            }
            let src_log_s = src_active_log as usize;
            let dst_s = dst_prefix as usize;
            for ring in &self.qsa_raw_k_rings {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(ring, dst_s * self.qsa_ring_slot_bytes),
                    DevicePtr::from_buf_offset(ring, src_log_s * self.qsa_ring_slot_bytes),
                    self.qsa_ring_slot_bytes,
                    stream,
                )?;
            }
            if let Some(ref mtp) = self.mtp {
                for ring in &mtp.qsa_raw_k_rings {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(ring, dst_s * self.qsa_ring_slot_bytes),
                        DevicePtr::from_buf_offset(ring, src_log_s * self.qsa_ring_slot_bytes),
                        self.qsa_ring_slot_bytes,
                        stream,
                    )?;
                }
            }
            if let Some(ref ple) = self.ple {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&ple.conv_state, dst_s * ple.conv_slot_bytes),
                    DevicePtr::from_buf_offset(&ple.conv_state, src_log_s * ple.conv_slot_bytes),
                    ple.conv_slot_bytes,
                    stream,
                )?;
                ple.copy_ctx(src_log_s, dst_s);
            }
            if let Some(ref fe) = self.foreign_engram {
                for layer in &fe.layers {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(
                            &layer.conv_state,
                            dst_s * layer.conv_slot_bytes,
                        ),
                        DevicePtr::from_buf_offset(
                            &layer.conv_state,
                            src_log_s * layer.conv_slot_bytes,
                        ),
                        layer.conv_slot_bytes,
                        stream,
                    )?;
                }
                fe.copy_ctx(src_log_s, dst_s);
            }
        }
        Ok(())
    }
}

/// Reconciles the post-load `[A3] LM-Head` policy and description against the actual loaded
/// speculative drafter (`DFlash2State::candidate_selector` / `Qwen4MtpState`) and `UnifiedLmHead`
/// quantization state so `READY`, `Startup Breakdown`, and `/v1/sm70/acceleration` accurately
/// distinguish full-vocab `CandidateSelector` Top-K, full-vocab greedy fallback, native MTP, and
/// `K=0` target-only paths (`RSI-0083`).
pub(super) fn resolve_loaded_lm_head_decision(
    tp_size: usize,
    lm_head: &UnifiedLmHead,
    dflash2: Option<&DFlash2State>,
    mtp: Option<&Qwen4MtpState>,
) -> AccelDecision<LmHeadAccelPolicy> {
    let sharding = if tp_size == 1 {
        "TP1".to_string()
    } else if lm_head.is_sharded() {
        format!("vocab-sharded TP{tp_size}")
    } else {
        "replicated".to_string()
    };
    let target_desc = if lm_head.qpn8_target().is_some() {
        "lossless QPN8-FP16-certify target head"
    } else {
        "FP16 target head"
    };
    if let Some(df) = dflash2 {
        if let Some(sel) = df.candidate_selector.as_ref() {
            let quant = if lm_head.qpn4_draft().is_some() {
                "QPN4/QPN8"
            } else if lm_head.qpn8_target().is_some() {
                "QPN8"
            } else {
                "FP16"
            };
            return AccelDecision::active(
                LmHeadAccelPolicy::FullVocabQpnSelector,
                format!(
                    "full-vocab {quant} Top-K + CandidateSelector (rank={}, top_k={}) DFlash2 draft ({sharding}) + {target_desc}",
                    sel.rank_dim, sel.top_k
                ),
            );
        }
        if lm_head.vocab_owned()
            && (lm_head.qpn4_draft().is_some() || lm_head.qpn8_target().is_some())
        {
            let quant = if lm_head.qpn4_draft().is_some() {
                "QPN4/QPN8"
            } else {
                "QPN8"
            };
            return AccelDecision::active(
                LmHeadAccelPolicy::FullVocabQpn,
                format!(
                    "full-vocab {quant} greedy DFlash2 draft (no CandidateSelector weights, {sharding}) + {target_desc}"
                ),
            );
        }
        return AccelDecision::fallback(
            LmHeadAccelPolicy::Fp16Sharded,
            format!(
                "FP16 greedy DFlash2 draft fallback (no CandidateSelector/QPN draft, {sharding})"
            ),
        );
    }
    if let Some(m) = mtp {
        let head_src = if m.own_lm_head.is_some() {
            "dedicated MTP head"
        } else {
            "shared full-vocab QPN4/QPN8 MTP draft"
        };
        if lm_head.vocab_owned() {
            return AccelDecision::active(
                LmHeadAccelPolicy::FullVocabQpn,
                format!("{head_src} ({sharding}) + {target_desc}"),
            );
        }
        return AccelDecision::fallback(
            LmHeadAccelPolicy::Fp16Sharded,
            format!("replicated FP16 MTP draft fallback ({sharding})"),
        );
    }
    if lm_head.vocab_owned() {
        let reason = if tp_size == 1 {
            format!("single-GPU FP16 HMMA884 + {target_desc}")
        } else {
            format!("vocab-sharded FP16 HMMA884 + {target_desc}")
        };
        AccelDecision::active(LmHeadAccelPolicy::Fp16Sharded, reason)
    } else {
        AccelDecision::fallback(LmHeadAccelPolicy::Fp16Sharded, "replicated FP16 LM head")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_skinny_single_pass_moe_blocks_prefill_and_prefill_lane() {
        // Main Path decode/verify (`allow_global_bss == true`, `max_q_len <= 8`) keeps full 1..=512.
        assert!(!qwen4_allow_skinny_single_pass_moe(true, 0, 1));
        for q in [1, 4, 8] {
            for m in [1, 4, 8, 9, 16, 17, 32, 64, 128, 256, 512] {
                assert!(
                    qwen4_allow_skinny_single_pass_moe(true, m, q),
                    "Main Path decode/verify must allow skinny single-pass MoE at m={m}, q={q}"
                );
            }
            assert!(!qwen4_allow_skinny_single_pass_moe(true, 513, q));
        }

        // Prefill chunks (`max_q_len > 8`) on Main Path MUST use prefill MoE so 16/112/512
        // match 1024/2032/4096 bit-identically (RSI-0092).
        for q in [9, 16, 112, 512] {
            for m in [16, 64, 112, 256, 512] {
                assert!(
                    !qwen4_allow_skinny_single_pass_moe(true, m, q),
                    "Prefill must skip skinny single-pass MoE at m={m}, q={q}"
                );
            }
        }

        // Concurrent Prefill Lane (`allow_global_bss == false`) MUST always use zero-BSS prefill MoE.
        for q in [1, 8, 16, 512] {
            for m in [0, 1, 8, 16, 17, 64, 256, 512, 513] {
                assert!(
                    !qwen4_allow_skinny_single_pass_moe(false, m, q),
                    "Prefill Lane must skip skinny single-pass MoE at m={m}, q={q}"
                );
            }
        }
    }

    #[test]
    fn qwen4_qpn8_ctx_gemm_blocks_prefill_and_prefill_lane() {
        // Main Path decode/verify MTP_SYNC (`max_q_len <= 8`, `m <= 512`) keeps QPN8 fast path.
        for q in [1, 6, 8] {
            for m in [1, 8, 16, 32, 64, 128, 256, 512] {
                assert!(qwen4_allow_qpn8_ctx_gemm(true, m, q));
            }
            assert!(!qwen4_allow_qpn8_ctx_gemm(true, 0, q));
            assert!(!qwen4_allow_qpn8_ctx_gemm(true, 513, q));
        }
        // Multi-token prefill chunks (`max_q_len > 8`) and Prefill Lane (`allow_global_bss == false`)
        // MUST use FP16 context KV so 512-token and 1024-token chunks match bit-identically.
        for q in [9, 16, 112, 512, 1024] {
            for m in [16, 64, 112, 256, 512] {
                assert!(!qwen4_allow_qpn8_ctx_gemm(true, m, q));
            }
        }
        for q in [1, 8, 512] {
            for m in [1, 8, 16, 64, 65, 128, 256, 512] {
                assert!(!qwen4_allow_qpn8_ctx_gemm(false, m, q));
            }
        }
    }

    #[test]
    fn qwen4_hc_1hop_tp4_blocks_multi_token_prefill() {
        for q in [1, 2, 4, 6, 8] {
            assert!(qwen4_allow_hc_1hop_tp4(q));
        }
        for q in [9, 16, 112, 512, 1024, 4096] {
            assert!(!qwen4_allow_hc_1hop_tp4(q));
        }
    }
}
