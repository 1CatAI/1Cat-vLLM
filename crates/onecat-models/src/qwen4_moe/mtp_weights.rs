// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone Qwen4 / Qwen3.8-Flash-Next (dmtp/MTP-5) & Qwen3.5/3.6-MoE MTP
// weight binding and KV/scratch allocation (safe Rust).

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, Event, OnecatStream, PinnedBuf, Session};
use onecat_plan::{KvCodecKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    BucketedGraphRunner, GraphBucketPolicy, LmHeadConfig, LmHeadWeight, PagedKvArena, UnifiedLmHead,
};

use super::mtp_round::mtp_round_meta_offsets;
use super::pack::{pack_hc_and_attn_weights, prepack_moe_nvfp4, prepack_moe_qpn8};
use super::types::{HcWeights, Qwen4AttnBlock, Qwen4Layer};
use super::weights::{resolve_hc_weights, resolve_mlp_block, resolve_qsa_or_full_attn_weights};

/// Returns true if the loaded `.1cw` arena contains standalone `mtp.*` draft weights
/// (either Flash-Next `dmtp` multi-stream HC or standard Qwen3.5/3.6-MoE single-stream MTP).
pub(super) fn has_standalone_mtp_weights(arena: &WeightArena) -> bool {
    let has_fc = arena.has("mtp.fc_embedding.weight")
        || arena.has("mtp.fc_embedding.weight_packed")
        || arena.has("mtp.fc_embedding.qweight")
        || arena.has("mtp.fc.weight")
        || arena.has("mtp.fc.weight_packed")
        || arena.has("mtp.fc.qweight");
    has_fc && count_mtp_layers(arena) > 0
}

/// Counts contiguous `mtp.layers.{0..N}` transformer/MoE layers in `arena`.
pub(super) fn count_mtp_layers(arena: &WeightArena) -> usize {
    let mut n = 0usize;
    while n < 16 {
        let p = format!("mtp.layers.{n}.self_attn.q_proj");
        if arena.has(&format!("{p}.weight"))
            || arena.has(&format!("{p}.weight_packed"))
            || arena.has(&format!("{p}.qweight"))
        {
            n += 1;
        } else {
            break;
        }
    }
    n
}

/// Input projection scheme for standalone MTP.
pub(super) enum Qwen4MtpInputProj {
    /// Qwen3.8-Flash-Next (`dmtp`) Scheme-A multi-stream HC projection:
    /// `emb = fc_embedding(pre_fc_norm_embedding(tok_emb))`
    /// `h_ms = fc_hidden(pre_fc_norm_hidden(in_multi_hidden))`
    /// `multi_hidden = h_ms + emb.unsqueeze(1)`
    FlashNextHc {
        fc_embedding: LinearWeight,
        fc_hidden: LinearWeight,
        pre_fc_norm_embedding: DevicePtr,
        pre_fc_norm_hidden: DevicePtr,
        per_branch_hidden_norm: bool,
    },
    /// Standard Qwen3.5/3.6-MoE single-stream MTP projection:
    /// `h = fc(cat[pre_fc_norm_embedding(tok_emb), pre_fc_norm_hidden(in_hidden)])`
    StandardConcat {
        fc: LinearWeight,
        pre_fc_norm_embedding: DevicePtr,
        pre_fc_norm_hidden: DevicePtr,
    },
}

/// Shared immutable weights + disjoint-slot KV/QSA caches for standalone Qwen4 / Flash-Next MTP
/// (`Send + Sync`, shared via `Arc<Qwen4MtpShared>` between Main Path and Prefill Lane).
pub(super) struct Qwen4MtpShared {
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    pub(super) use_hc: bool,
    pub(super) hc_count: i32,
    pub(super) seq_hidden_dim: i32,

    pub(super) input_proj: Qwen4MtpInputProj,
    pub(super) layers: Vec<Qwen4Layer>,
    pub(super) final_hc: Option<HcWeights>,
    pub(super) final_norm: DevicePtr,

    pub(super) kv_arena: PagedKvArena,
    pub(super) k_idx_caches: Vec<DeviceBuffer>,
    pub(super) qsa_raw_k_rings: Vec<DeviceBuffer>,
    pub(super) has_qsa_indexer: bool,
}

/// Borrowed scratch view for `Qwen4ExecView::forward_mtp_step_core`.
pub(super) struct Qwen4MtpStepScratchRef<'a> {
    pub(super) d_emb: &'a DeviceBuffer,
    pub(super) d_fc_emb: &'a DeviceBuffer,
    pub(super) d_concat_2h: &'a DeviceBuffer,
    /// `None` on Prefill Lane (skips final `d_out_multi` snapshot copy since no output token is produced).
    pub(super) d_out_multi: Option<&'a DeviceBuffer>,
}

/// Compact private MTP scratch owned by `Qwen4PrefillLaneRunner` for chunked MTP KV prefill sync.
pub(super) struct Qwen4LaneMtpScratch {
    pub(super) d_tokens: DeviceBuffer,
    pub(super) d_in_hidden: DeviceBuffer,
    pub(super) d_emb: DeviceBuffer,
    pub(super) d_fc_emb: DeviceBuffer,
    pub(super) d_concat_2h: DeviceBuffer,
}

impl Qwen4LaneMtpScratch {
    pub(super) fn alloc(
        sess: &Session,
        mtp: &Qwen4MtpShared,
        hidden_size: i32,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let h = hidden_size as usize;
        let seq_h_bytes = (mtp.seq_hidden_dim as usize) * 2;
        Ok(Self {
            d_tokens: sess.alloc_zeroed(max_tokens * 4, stream)?,
            d_in_hidden: sess.alloc_buffer(max_tokens * seq_h_bytes)?,
            d_emb: sess.alloc_buffer(max_tokens * h * 2)?,
            d_fc_emb: sess.alloc_buffer(max_tokens * h * 2)?,
            d_concat_2h: sess.alloc_buffer(if !mtp.use_hc {
                max_tokens * 2 * h * 2
            } else {
                0
            })?,
        })
    }

    #[inline]
    pub(super) fn step_scratch_ref(&self) -> Qwen4MtpStepScratchRef<'_> {
        Qwen4MtpStepScratchRef {
            d_emb: &self.d_emb,
            d_fc_emb: &self.d_fc_emb,
            d_concat_2h: &self.d_concat_2h,
            d_out_multi: None,
        }
    }
}

/// Runtime state and buffers for standalone Qwen4 / Flash-Next MTP-4/5 (`dmtp`)
/// and Qwen3.5/3.6-MoE MTP-1/4 speculative decoding.
pub(super) struct Qwen4MtpState {
    pub(super) shared: Arc<Qwen4MtpShared>,
    pub(super) own_lm_head: Option<UnifiedLmHead>,

    // Per-sequence persistent hidden state & draft_0 token across decode rounds
    pub(super) d_seq_hidden: DeviceBuffer,
    pub(super) d_seq_draft0: DeviceBuffer,
    // Target hidden/hyper snapshot captured during Verify for post-verify MTP Sync
    pub(super) d_verify_target_hidden: DeviceBuffer,

    // Scratch buffers
    pub(super) d_emb: DeviceBuffer,
    pub(super) d_fc_emb: DeviceBuffer,
    pub(super) d_concat_2h: DeviceBuffer,
    pub(super) d_in_hidden: DeviceBuffer,
    pub(super) d_out_multi: DeviceBuffer,
    pub(super) d_tokens: DeviceBuffer,
    pub(super) d_positions: DeviceBuffer,
    pub(super) d_slots: DeviceBuffer,
    pub(super) d_seq_lens: DeviceBuffer,
    pub(super) d_seq_lens_cb: DeviceBuffer,
    pub(super) d_tok_to_seq: DeviceBuffer,
    pub(super) d_q_start: DeviceBuffer,
    pub(super) d_state_slots: DeviceBuffer,
    pub(super) d_out_state_slots: DeviceBuffer,
    pub(super) d_draft_in_ss: DeviceBuffer,
    pub(super) d_draft_out_ss: DeviceBuffer,
    pub(super) d_accept_indices: DeviceBuffer,
    pub(super) d_draft_next_tok: DeviceBuffer,
    pub(super) d_gdn_replay_lens: DeviceBuffer,
    pub(super) d_gdn_rmap: DeviceBuffer,

    // Coalesced GPU-orchestrated round & sync metadata / output slabs (zero mid-round host sync)
    pub(super) draft_out_cap: usize,
    pub(super) d_round_meta: DeviceBuffer,
    pub(super) h_round_meta: PinnedBuf<i32>,
    pub(super) d_round_out: DeviceBuffer,
    pub(super) h_round_out: PinnedBuf<i32>,
    pub(super) d_sync_meta: DeviceBuffer,
    pub(super) h_sync_meta: PinnedBuf<i32>,

    // Pinned staging for Qwen4-specific verify & draft auxiliary metadata (zero per-round Vec allocs)
    pub(super) h_ver_seq_lens_cb: PinnedBuf<i32>,
    pub(super) h_ver_tok_to_seq: PinnedBuf<i32>,
    pub(super) h_ver_gdn_slots: PinnedBuf<i32>,
    pub(super) h_ver_rlen: PinnedBuf<i32>,
    pub(super) h_ver_rmap: PinnedBuf<i32>,
    pub(super) h_draft_tok_to_seq: PinnedBuf<i32>,
    pub(super) h_draft_seq_lens_cb: PinnedBuf<i32>,
    pub(super) h_draft_in_ss: PinnedBuf<i32>,
    pub(super) h_draft_out_ss: PinnedBuf<i32>,

    // Split-Verify (PLE Layer-0 / Layers 1..N overlap) & Short-context Verify graphs
    pub(super) verify_l0_graphs: BucketedGraphRunner,
    pub(super) short_verify_l1_n_graphs: BucketedGraphRunner,
    pub(super) long_verify_l1_n_graphs: BucketedGraphRunner,
    pub(super) short_verify_graphs: BucketedGraphRunner,

    // Non-timing CUDA events for zero-bubble async copy_stream overlap & in-round MTP_SYNC_GRAPH
    pub(super) draft_ids_ready_ev: Event,
    pub(super) verify_lm_done_ev: Event,
    pub(super) verify_done_ev: Event,

    // Incremental per-row active-prefix block_table diff cache (0-4B steady-state H2D vs 32 KiB+)
    pub(super) last_uploaded_bt: Vec<i32>,
    pub(super) last_uploaded_bt_row_lens: Vec<usize>,
    pub(super) last_uploaded_bt_stride: usize,

    // Last verify batch geometry & in-round sync flag
    pub(super) sync_launched_in_round: bool,
    pub(super) last_verify_max_kv_len: i32,
    pub(super) last_verify_max_blocks_per_seq: i32,
    pub(super) last_verify_k: usize,
    pub(super) last_verify_eff_b: usize,
    pub(super) last_verify_used_graph: bool,
}

impl Qwen4MtpState {
    #[inline]
    pub(super) fn step_scratch_ref(&self) -> Qwen4MtpStepScratchRef<'_> {
        Qwen4MtpStepScratchRef {
            d_emb: &self.d_emb,
            d_fc_emb: &self.d_fc_emb,
            d_concat_2h: &self.d_concat_2h,
            d_out_multi: Some(&self.d_out_multi),
        }
    }

    #[inline]
    pub(super) fn invalidate_bt_cache(&mut self) {
        self.last_uploaded_bt_row_lens.fill(0);
        self.last_uploaded_bt_stride = 0;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn init_mtp_state(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    tp_size: usize,
    hidden_size: i32,
    target_hc_count: i32,
    target_use_hc: bool,
    local_kv_heads: i32,
    head_dim: i32,
    block_size: i32,
    kv_codec: KvCodecKind,
    total_kv_blocks: usize,
    qsa_page_size_idx: i32,
    qsa_indexer_dim: i32,
    qsa_ring_slot_bytes: usize,
    total_gdn_slots: usize,
    max_step_tokens: usize,
    max_batch: usize,
    mtp_steps: usize,
    stream: OnecatStream,
) -> Result<Qwen4MtpState> {
    let num_layers = count_mtp_layers(arena);
    if num_layers == 0 {
        bail!("init_mtp_state called with 0 mtp.layers.* tensors in .1cw arena");
    }

    let is_flash_next_hc = arena.has("mtp.fc_embedding.weight")
        || arena.has("mtp.fc_embedding.weight_packed")
        || arena.has("mtp.fc_embedding.qweight");
    let use_hc = is_flash_next_hc
        && (target_use_hc
            || arena.has("mtp.layers.0.attn_hyper_connection.hc_norm.weight")
            || arena.has("mtp.hyper_connection_mixer.hc_norm.weight"));
    let hc_count = if use_hc { target_hc_count.max(1) } else { 1 };
    let seq_hidden_dim = hidden_size * hc_count;

    let input_proj = if is_flash_next_hc {
        let fc_embedding = LinearWeight::resolve(arena, "mtp.fc_embedding")?;
        let fc_hidden = LinearWeight::resolve(arena, "mtp.fc_hidden")?;
        let pre_fc_norm_embedding = arena
            .get_opt("mtp.pre_fc_norm_embedding.weight")
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let (pre_fc_norm_hidden, per_branch_hidden_norm) =
            match arena.get_opt("mtp.pre_fc_norm_hidden.weight") {
                Some((meta, p)) => {
                    let per_branch =
                        meta.shape.first().copied().unwrap_or(0) == (seq_hidden_dim as i64);
                    (DevicePtr::from_raw(p), per_branch)
                }
                None => (DevicePtr::null(), false),
            };
        Qwen4MtpInputProj::FlashNextHc {
            fc_embedding,
            fc_hidden,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            per_branch_hidden_norm,
        }
    } else {
        let fc = LinearWeight::resolve(arena, "mtp.fc")?;
        let pre_fc_norm_embedding =
            DevicePtr::from_raw(arena.get("mtp.pre_fc_norm_embedding.weight")?.1);
        let pre_fc_norm_hidden = DevicePtr::from_raw(arena.get("mtp.pre_fc_norm_hidden.weight")?.1);
        Qwen4MtpInputProj::StandardConcat {
            fc,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
        }
    };

    let mut layers = Vec::with_capacity(num_layers);
    let mut has_qsa_indexer = false;
    for idx in 0..num_layers {
        let lp = format!("mtp.layers.{idx}");
        let layer_has_hc =
            use_hc && arena.has(&format!("{lp}.attn_hyper_connection.hc_norm.weight"));
        let (input_layernorm, post_attention_layernorm, attn_hc, mlp_hc) = if layer_has_hc {
            (
                DevicePtr::null(),
                DevicePtr::null(),
                Some(resolve_hc_weights(
                    arena,
                    &format!("{lp}.attn_hyper_connection"),
                    true,
                )?),
                Some(resolve_hc_weights(
                    arena,
                    &format!("{lp}.mlp_hyper_connection"),
                    true,
                )?),
            )
        } else {
            (
                DevicePtr::from_raw(arena.get(&format!("{lp}.input_layernorm.weight"))?.1),
                DevicePtr::from_raw(
                    arena
                        .get(&format!("{lp}.post_attention_layernorm.weight"))?
                        .1,
                ),
                None,
                None,
            )
        };
        let (attn_w, idx_dims) = resolve_qsa_or_full_attn_weights(
            arena,
            &format!("{lp}.self_attn"),
            idx,
            model_cfg.attn_output_gate,
        )?;
        if idx_dims.is_some() {
            has_qsa_indexer = true;
        }
        let mlp = resolve_mlp_block(arena, &format!("{lp}.mlp"))?;
        layers.push(Qwen4Layer {
            input_layernorm,
            post_attention_layernorm,
            attn_hc,
            mlp_hc,
            attn: Qwen4AttnBlock::FullOrQsa(attn_w),
            mlp,
        });
    }

    let mut final_hc = if use_hc && arena.has("mtp.hyper_connection_mixer.hc_norm.weight") {
        Some(resolve_hc_weights(
            arena,
            "mtp.hyper_connection_mixer",
            false,
        )?)
    } else {
        None
    };
    let final_norm = arena
        .get_opt("mtp.norm.weight")
        .or_else(|| arena.get_opt("mtp.shared_head.norm.weight"))
        .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));

    // Prepack MTP MoE (FP8 QPN8 / NVFP4 QPN2 + router/shared_up) and HC/Attention decode weights
    // matching target layers so Draft & Sync steps use flagship SM70 decode & 1-hop TP4 HC kernels!
    let moe_inter_local = (model_cfg.moe_intermediate_size / tp_size).max(1) as i32;
    let shared_inter_local = (model_cfg.shared_expert_intermediate_size / tp_size).max(1) as i32;
    let num_experts = model_cfg.num_experts.max(1) as i32;
    let top_k = model_cfg.num_experts_per_tok.max(1) as i32;
    let hc_lowrank = final_hc
        .as_ref()
        .or_else(|| layers.first().and_then(|l| l.attn_hc.as_ref()))
        .map_or(1, |hc| hc.down.out_features());
    let empty_ws = sess.alloc_buffer(0)?;
    let _mtp_qpn8_moe = prepack_moe_qpn8(
        sess,
        &mut layers,
        &empty_ws,
        model_cfg,
        hidden_size,
        moe_inter_local,
        shared_inter_local,
        num_experts,
        top_k,
        stream,
    )?;
    let _mtp_nvfp4_moe = prepack_moe_nvfp4(
        sess,
        &mut layers,
        &empty_ws,
        model_cfg,
        hidden_size,
        moe_inter_local,
        shared_inter_local,
        num_experts,
        top_k,
        stream,
    )?;
    pack_hc_and_attn_weights(
        sess,
        &mut layers,
        &mut final_hc,
        use_hc,
        tp_size,
        plan.nvlink_full_mesh,
        plan.vram.total_vram_bytes,
        rank,
        hidden_size,
        hc_count,
        hc_lowrank,
        stream,
    )?;

    // Optional dedicated MTP LM head (falls back to target `self.lm_head` when absent)
    let own_lm_head = if let Some(w) = LinearWeight::resolve_opt(arena, "mtp.lm_head")
        .or_else(|| LinearWeight::resolve_opt(arena, "mtp.shared_head.head"))
    {
        let vocab_size = model_cfg.vocab_size as i32;
        let vocab_local = w.out_features();
        let sharded = vocab_local < vocab_size && vocab_local * (tp_size as i32) == vocab_size;
        let vocab_offset = if sharded {
            (rank as i32) * vocab_local
        } else {
            0
        };
        let max_rows = max_batch.max(1);
        Some(UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local,
                vocab_offset,
                sharded,
                max_logit_rows: max_rows,
                max_full_logit_rows: max_rows,
                max_last_hidden_rows: max_rows,
                alloc_packed_argmax: tp_size == 2 || tp_size == 4,
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(w),
            },
            stream,
        )?)
    } else {
        None
    };

    // Dedicated MTP PagedKvArena matching target's block_table, DCP sharding & KV codec!
    let kv_arena = PagedKvArena::alloc_dcp(
        sess,
        num_layers,
        total_kv_blocks,
        block_size as usize,
        local_kv_heads as usize,
        head_dim as usize,
        kv_codec,
        plan.dcp_size.max(1),
        plan.dcp_rank(rank),
        stream,
    )?;

    let mut k_idx_caches = Vec::new();
    let mut qsa_raw_k_rings = Vec::new();
    if has_qsa_indexer {
        let idx_cache_bytes =
            total_kv_blocks * (qsa_page_size_idx as usize) * (qsa_indexer_dim as usize) * 2;
        for _ in 0..num_layers {
            k_idx_caches.push(sess.alloc_zeroed(idx_cache_bytes, stream)?);
            qsa_raw_k_rings.push(sess.alloc_zeroed(total_gdn_slots * qsa_ring_slot_bytes, stream)?);
        }
    }

    let seq_hidden_bytes = (seq_hidden_dim as usize) * 2;

    // Optional `mtp.config_meta` informational check (non-fatal if absent)
    let meta_steps = if let Some((meta_t, meta_ptr)) = arena.get_opt("mtp.config_meta")
        && meta_t.shape.first().copied().unwrap_or(0) >= 1
    {
        let vals: Vec<i32> = ops_mem::read_device_vec(
            DevicePtr::from_raw(meta_ptr),
            meta_t.shape[0] as usize,
            stream,
        )?;
        vals.first().copied().unwrap_or(0).max(0) as usize
    } else {
        0
    };
    let effective_steps = if meta_steps > 0 {
        mtp_steps.min(meta_steps.max(mtp_steps)).min(5)
    } else {
        mtp_steps.min(5)
    };

    if rank == 0 {
        info!(
            mtp_layers = num_layers,
            mtp_steps = effective_steps,
            use_hc,
            hc_count,
            has_qsa_indexer,
            has_own_lm_head = own_lm_head.is_some(),
            kv_codec = kv_codec.as_str(),
            "initialized standalone Qwen4/Flash-Next MTP drafter"
        );
    }

    let shared = Arc::new(Qwen4MtpShared {
        steps: effective_steps,
        max_batch,
        use_hc,
        hc_count,
        seq_hidden_dim,
        input_proj,
        layers,
        final_hc,
        final_norm,
        kv_arena,
        k_idx_caches,
        qsa_raw_k_rings,
        has_qsa_indexer,
    });

    let k_cap = effective_steps.max(1);
    let max_k1 = k_cap + 1;
    let max_b = max_batch.max(1);
    let max_verify_toks = (max_b * max_k1).max(1);
    let draft_out_cap = max_b * k_cap;
    let draft_step_cap = (max_b * k_cap).max(1);
    let round_meta_cap = mtp_round_meta_offsets(max_b, k_cap).total_len;
    let sync_meta_cap = max_verify_toks + 2 * max_b;
    let round_out_cap = draft_out_cap + max_verify_toks;
    let meta_cap = max_step_tokens.max(max_verify_toks).max(max_b + 1);
    let graph_policy = GraphBucketPolicy::priority_eager_with_lazy(0);

    Ok(Qwen4MtpState {
        shared,
        own_lm_head,
        d_seq_hidden: sess.alloc_zeroed(max_b * seq_hidden_bytes, stream)?,
        d_seq_draft0: sess.alloc_zeroed(max_b * 4, stream)?,
        d_verify_target_hidden: sess.alloc_buffer(max_verify_toks * seq_hidden_bytes)?,
        d_emb: sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?,
        d_fc_emb: sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?,
        d_concat_2h: sess.alloc_buffer(if !use_hc {
            max_step_tokens * 2 * (hidden_size as usize) * 2
        } else {
            0
        })?,
        d_in_hidden: sess.alloc_zeroed(max_step_tokens * seq_hidden_bytes, stream)?,
        d_out_multi: sess.alloc_buffer(max_step_tokens * seq_hidden_bytes)?,
        d_tokens: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_positions: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_slots: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_seq_lens: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_seq_lens_cb: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_tok_to_seq: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_q_start: sess.alloc_zeroed((max_b + 1) * 4, stream)?,
        d_state_slots: sess.alloc_zeroed((max_b + 1) * 4, stream)?,
        d_out_state_slots: sess.alloc_zeroed(meta_cap * 4, stream)?,
        d_draft_in_ss: sess.alloc_zeroed(draft_step_cap * 4, stream)?,
        d_draft_out_ss: sess.alloc_zeroed(draft_step_cap * 4, stream)?,
        d_accept_indices: sess.alloc_zeroed(max_b * 4, stream)?,
        d_draft_next_tok: sess.alloc_zeroed(max_b * 4, stream)?,
        d_gdn_replay_lens: sess.alloc_zeroed((max_b + 1) * 4, stream)?,
        d_gdn_rmap: sess.alloc_zeroed((max_b + 1) * 4, stream)?,
        draft_out_cap,
        d_round_meta: sess.alloc_zeroed(round_meta_cap * 4, stream)?,
        h_round_meta: PinnedBuf::filled(round_meta_cap, 0i32)?,
        d_round_out: sess.alloc_zeroed(round_out_cap * 4, stream)?,
        h_round_out: PinnedBuf::filled(round_out_cap, 0i32)?,
        d_sync_meta: sess.alloc_zeroed(sync_meta_cap * 4, stream)?,
        h_sync_meta: PinnedBuf::filled(sync_meta_cap, 0i32)?,
        h_ver_seq_lens_cb: PinnedBuf::filled(max_b, 0i32)?,
        h_ver_tok_to_seq: PinnedBuf::filled(max_verify_toks, 0i32)?,
        h_ver_gdn_slots: PinnedBuf::filled(max_b, 0i32)?,
        h_ver_rlen: PinnedBuf::filled(max_b, 0i32)?,
        h_ver_rmap: PinnedBuf::filled(max_b, -1i32)?,
        h_draft_tok_to_seq: PinnedBuf::filled(max_b, 0i32)?,
        h_draft_seq_lens_cb: PinnedBuf::filled(draft_step_cap, 0i32)?,
        h_draft_in_ss: PinnedBuf::filled(draft_step_cap, 0i32)?,
        h_draft_out_ss: PinnedBuf::filled(draft_step_cap, -1i32)?,
        verify_l0_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        short_verify_l1_n_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        long_verify_l1_n_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        short_verify_graphs: BucketedGraphRunner::new(sess, 0, graph_policy)?,
        draft_ids_ready_ev: Event::new(sess, false)?,
        verify_lm_done_ev: Event::new(sess, false)?,
        verify_done_ev: Event::new(sess, false)?,
        last_uploaded_bt: Vec::new(),
        last_uploaded_bt_row_lens: vec![0; max_b],
        last_uploaded_bt_stride: 0,
        sync_launched_in_round: false,
        last_verify_max_kv_len: 0,
        last_verify_max_blocks_per_seq: 0,
        last_verify_k: 0,
        last_verify_eff_b: 0,
        last_verify_used_graph: false,
    })
}
