// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepseekV41Rank initialization, topology resolution, and VRAM buffer allocation.

use std::sync::Mutex;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, PinnedBuf, Session, Stream, device_query};
use onecat_plan::{AccelDecision, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    LmHeadConfig, LmHeadWeight, StepDeviceStaging, StepStagingConfig, UnifiedLmHead,
    resolve_max_batch,
};

use super::engram_host::{EngramDmaRing, load_shared_engram_host};
use super::types::{
    DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_VERIFY_K, DSV41_CAND_TOPK_BLOCKS,
    DSV41_DCP_CHUNK_ROWS, DSV41_ENGRAM_HEADS, DSV41_INDEX_TOPK, DSV41_PREFIX_SNAPSHOT_SLOTS_MAX,
    DSV41_WIN_RING_LEN, PP_ASYNC_MAX_TOKENS, PipelineStageConfig, dsv41_engram_channel,
    resolve_dsv41_prefix_snapshot_slots,
};
use super::weights::{BoundStageLayers, StageKvTopology, bind_stage_layers, prepack_stage_weights};
use super::{DeepseekV41Rank, EngramChannel};

impl DeepseekV41Rank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        Self::new_with_pp(sess, arena, model_cfg, plan, rank, None)
    }

    pub fn new_with_pp(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
        pp_cfg: Option<PipelineStageConfig>,
    ) -> Result<Self> {
        let tp_size = plan.tp_size.max(1);
        super::engram_peer::maybe_start_engram_peer_server();
        let dcp_size = plan.dcp_size.max(1).min(tp_size);
        let dcp_rank = plan.dcp_rank(rank);
        let (pp_recv_comm, pp_send_comm, pp_recv_peer, pp_send_peer, pp_stage, pp_size) =
            match pp_cfg {
                Some(cfg) => (
                    cfg.pp_recv_comm,
                    cfg.pp_send_comm,
                    cfg.pp_recv_peer,
                    cfg.pp_send_peer,
                    cfg.pp_stage,
                    cfg.pp_size.max(1),
                ),
                None => {
                    let st = arena.header.reserved as usize;
                    (
                        None,
                        None,
                        st.saturating_sub(1) as i32,
                        (st + 1) as i32,
                        st,
                        plan.pp_size.max(1),
                    )
                }
            };

        let cfg_total_layers = model_cfg.num_hidden_layers.max(1);
        let scan_limit = cfg_total_layers.max(40);
        let mut present_layers = Vec::new();
        for i in 0..scan_limit {
            if arena.has(&format!("layers.{i}.attn_norm.weight")) {
                present_layers.push(i);
            }
        }
        let Some(&start_layer) = present_layers.first() else {
            bail!("DeepseekV41Rank: no `layers.*.attn_norm.weight` tensors found in WeightArena");
        };
        let Some(&last_layer) = present_layers.last() else {
            bail!("DeepseekV41Rank: no `layers.*.attn_norm.weight` tensors found in WeightArena");
        };
        let end_layer = last_layer + 1;
        let total_layers = cfg_total_layers.max(end_layer);
        if end_layer - start_layer != present_layers.len() {
            bail!(
                "DeepseekV41Rank: non-contiguous stage layers {:?} in WeightArena",
                present_layers
            );
        }

        // Derive runtime dimensions directly from loaded arena weights.
        let first_lp = format!("layers.{start_layer}");
        let wq_a_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wq_a"))?;
        let wq_b_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wq_b"))?;
        let wkv_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wkv"))?;
        let wo_a_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wo_a"))?;
        let hc_fn_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.hc_attn_fn"))?;
        let gate_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.ffn.gate"))?;
        let sh_down_0 =
            LinearWeight::resolve(&arena, &format!("{first_lp}.ffn.shared_experts.down_proj"))?;
        let (w13_meta_0, _) = arena.get(&format!("{first_lp}.ffn.experts.w13.weight"))?;

        let hidden_size = wq_a_0.in_features();
        let q_lora_rank = wq_a_0.out_features();
        let kv_lora_rank = wkv_0.out_features();
        let head_dim = kv_lora_rank; // 512
        let local_q_heads = (wq_b_0.out_features() / head_dim).max(1);
        let hc_count = (hc_fn_0.in_features() / hidden_size).max(1);
        let wo_a_in_dim = wo_a_0.in_features();
        let wo_a_out_dim = wo_a_0.out_features();
        let q_flat_dim = local_q_heads * head_dim;
        let local_o_groups = if wo_a_in_dim > 0 && q_flat_dim % wo_a_in_dim == 0 {
            (q_flat_dim / wo_a_in_dim).max(1)
        } else {
            1
        };
        let o_lora_rank = (wo_a_out_dim / local_o_groups).max(1);

        let num_experts = gate_0.out_features();
        let top_k = if model_cfg.num_experts_per_tok > 0 {
            model_cfg.num_experts_per_tok as i32
        } else {
            6
        };
        let moe_inter_local = if w13_meta_0.shape.len() >= 2 {
            (w13_meta_0.shape[1] / 2) as i32
        } else {
            (model_cfg.moe_intermediate_size / tp_size).max(1) as i32
        };
        let shared_inter_local = sh_down_0.in_features();
        let vocab_size = model_cfg.vocab_size as i32;
        let block_size = plan.block_size as i32;

        // Stage boundary weights
        let embed_tokens = arena
            .get_opt("embed_tokens.weight")
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let final_norm = arena
            .get_opt("norm.weight")
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let (lm_head_ptr, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) = match arena
            .get_opt("lm_head.weight")
        {
            Some((meta, p)) => {
                let ptr = DevicePtr::from_raw(p);
                let n = meta.shape.first().copied().unwrap_or(vocab_size as i64) as i32;
                if n == vocab_size {
                    (ptr, vocab_size, 0, false)
                } else if n > 0 && n * (tp_size as i32) == vocab_size {
                    (ptr, n, (rank as i32) * n, true)
                } else {
                    bail!(
                        "unexpected lm_head.weight dim0={n} for vocab_size={vocab_size} tp={tp_size}"
                    );
                }
            }
            None => (DevicePtr::null(), 0, 0, false),
        };

        let max_batch = resolve_max_batch(plan);
        let dummy_state_slot = max_batch as i32;
        let active_state_slots = max_batch + 1;
        let prefix_slot_start = dummy_state_slot + 1;
        let max_engram_host_slots =
            if plan.enable_prefix_cache && plan.scheduler.pd_role != onecat_plan::PdRole::Decode {
                active_state_slots + DSV41_PREFIX_SNAPSHOT_SLOTS_MAX
            } else {
                active_state_slots
            };
        let max_step_tokens = plan.prefill_chunk.max(max_batch).max(256);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context as i32;
        let max_comp_cap = plan.max_context.max(32768);
        let idx_score_stride = ((max_comp_cap / dcp_size) + (max_comp_cap / 4) + 2048)
            .min(max_comp_cap)
            .max((DSV41_CAND_TOPK_BLOCKS as usize) * 8)
            .next_multiple_of(64);
        // Size Q/W/Pairs AllGather buffers for up to 192 rows (<= 12 MiB < 16 MiB NVLink P2P
        // limit, covers C=32xK=6 verify in 1 chunk and cuts 4096-tok prefill chunks by 2.6x!).
        // `d_idx_scores` is dynamically strided by `active_score_stride` per step.
        let idx_score_chunk_rows = DSV41_DCP_CHUNK_ROWS.min(max_step_tokens.max(16));
        let idx_score_buf_elems = (32 * 1024 * 1024usize).max(idx_score_stride * 96);
        let engram_gather_chunk_rows = max_batch.max(256).min(max_step_tokens);
        let idx_topk = DSV41_INDEX_TOPK;

        let StageKvTopology {
            mut comp_cache_ratios,
            mut kv_source_to_slot,
            import_kv_source,
            import_topk,
            export_kv_source,
            export_topk,
            has_cand_source_stage,
            has_cand_consumer_stage,
            export_cand_blocks,
            import_cand_blocks,
        } = StageKvTopology::resolve(start_layer, end_layer, total_layers);

        let stream = sess.compute_stream();
        let mut engram_channels = Vec::new();
        for layer in start_layer..end_layer {
            if let Some(ch) = dsv41_engram_channel(layer) {
                let host = load_shared_engram_host(&model_cfg.sources, ch, max_engram_host_slots)?;
                engram_channels.push(EngramChannel {
                    layer,
                    raw: sess.alloc_zeroed(
                        max_step_tokens * DSV41_ENGRAM_HEADS * host.codec.row_bytes(),
                        stream,
                    )?,
                    host,
                    pending: Mutex::new(None),
                    dma_ring: EngramDmaRing::new(sess)?,
                });
            }
        }

        let BoundStageLayers {
            mut layers,
            owned_bias_vl,
            num_c2_states,
            local_idx_heads,
            idx_dim,
        } = bind_stage_layers(
            sess,
            &arena,
            &model_cfg.sources.model_dir,
            start_layer,
            end_layer,
            rank,
            tp_size,
            hidden_size,
            num_experts,
            moe_inter_local,
            &engram_channels,
            &mut comp_cache_ratios,
            &mut kv_source_to_slot,
            stream,
        )?;

        // Dual RoPE caches: window (base=10k) and compressed (base=160k YaRN).
        let max_rope_pos = plan.max_context.max(16384) as i32;
        let window_rope_cache = sess.alloc_buffer((max_rope_pos as usize) * 64 * 4)?;
        let compressed_rope_cache = sess.alloc_buffer((max_rope_pos as usize) * 64 * 4)?;
        ops_mla::rope_init_cache(
            DeviceMutPtr::from_buf(&window_rope_cache),
            max_rope_pos,
            false,
            stream,
        )?;
        ops_mla::rope_init_cache(
            DeviceMutPtr::from_buf(&compressed_rope_cache),
            max_rope_pos,
            true,
            stream,
        )?;

        // Allocate scratch buffers BEFORE KV caches so we can size KV caches to actual free VRAM!
        let d_hidden_fp32 =
            sess.alloc_buffer(max_step_tokens * (hc_count as usize) * (hidden_size as usize) * 4)?;
        let d_pre_a = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_pre_b = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_post_fp32 = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_comb_fp32 = sess.alloc_buffer(max_step_tokens * 16 * 4)?;
        let hc_ws_floats = (max_step_tokens * 160).max(max_step_tokens + 64 * 80 * 26);
        let d_hc_mixes_ws = sess.alloc_buffer(hc_ws_floats * 4)?;

        let d_block_in = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_block_out_fp16 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_block_out_fp32 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 4)?;
        let d_q_latent = sess.alloc_buffer(max_step_tokens * (q_lora_rank as usize) * 2)?;
        let d_q_full = sess.alloc_buffer(max_step_tokens * (q_flat_dim as usize) * 2)?;
        let d_kv_latent = sess.alloc_buffer(max_step_tokens * (kv_lora_rank as usize) * 2)?;
        let d_comp_latent = sess.alloc_buffer(max_step_tokens * (kv_lora_rank as usize) * 2)?;
        let d_c2_kv_fp32 = if num_c2_states > 0 {
            sess.alloc_buffer(max_step_tokens * 512 * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_c2_score_fp32 = if num_c2_states > 0 {
            sess.alloc_buffer(max_step_tokens * 512 * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let max_verify_tokens =
            (max_batch * DSPARK_VERIFY_K).max(DSPARK_MAX_DRAFT_BATCH * DSPARK_BLOCK_SIZE);
        let mut c2_verify_hists = Vec::with_capacity(num_c2_states);
        let mut c2_slot_hists = Vec::with_capacity(num_c2_states);
        for _ in 0..num_c2_states {
            c2_verify_hists.push(sess.alloc_zeroed(max_verify_tokens * 2 * 512 * 4, stream)?);
            // Only active sequence slots `[0..=dummy_state_slot]` use verify rollback history.
            c2_slot_hists.push(
                sess.alloc_zeroed(active_state_slots * DSPARK_VERIFY_K * 2 * 512 * 4, stream)?,
            );
        }
        let max_kv_copy_pairs = (max_batch * 2).max(16);
        let d_kv_copy_src = sess.alloc_zeroed(max_kv_copy_pairs * 4, stream)?;
        let d_kv_copy_dst = sess.alloc_zeroed(max_kv_copy_pairs * 4, stream)?;
        let h_kv_copy_src = PinnedBuf::zeroed(max_kv_copy_pairs)?;
        let h_kv_copy_dst = PinnedBuf::zeroed(max_kv_copy_pairs)?;

        let d_attn_out = sess.alloc_buffer(max_step_tokens * (q_flat_dim as usize) * 2)?;
        let d_o_mid = sess.alloc_buffer(max_step_tokens * (wo_a_out_dim as usize) * 2)?;
        let has_any_indexer = layers.iter().any(|l| l.indexer.is_some());
        let idx_q_row = (local_idx_heads as usize) * (idx_dim as usize) * 2;
        let idx_qw_row = idx_q_row + (local_idx_heads as usize) * 4;
        let d_idx_q = if has_any_indexer {
            sess.alloc_buffer(max_step_tokens * idx_qw_row)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_k = sess.alloc_buffer(max_step_tokens * (idx_dim as usize) * 2)?;
        let d_idx_q_weights = if has_any_indexer {
            sess.alloc_buffer(max_step_tokens * (local_idx_heads as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_q_ag = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(dcp_size * idx_score_chunk_rows * idx_qw_row)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_w_ag = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(dcp_size * idx_score_chunk_rows * (local_idx_heads as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_scores = if has_any_indexer {
            sess.alloc_buffer(idx_score_buf_elems * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_blk_max = if has_cand_source_stage {
            sess.alloc_buffer((idx_score_buf_elems / 8) * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_owned_lb = if has_any_indexer {
            sess.alloc_buffer(max_batch * max_blocks_per_seq_cap * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_owned_counts = if has_any_indexer {
            sess.alloc_buffer(max_batch * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let max_topk_pairs = (DSV41_CAND_TOPK_BLOCKS as usize).max(idx_topk as usize);
        let d_idx_pairs_local = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(idx_score_chunk_rows * max_topk_pairs * 8)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_pairs_ag = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(dcp_size * idx_score_chunk_rows * max_topk_pairs * 8)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_topk = sess.alloc_zeroed(max_step_tokens * (idx_topk as usize) * 4, stream)?;
        let d_cand_blocks = if has_cand_source_stage
            || has_cand_consumer_stage
            || export_cand_blocks
            || import_cand_blocks
        {
            sess.alloc_zeroed(
                max_step_tokens * (DSV41_CAND_TOPK_BLOCKS as usize) * 4,
                stream,
            )?
        } else {
            sess.alloc_buffer(0)?
        };

        // Pre-allocated DCP attention scratch buffers (192-tok chunk covers C=32xK=6 in 1 chunk!).
        let dcp_chunk = DSV41_DCP_CHUNK_ROWS.min(max_step_tokens).max(1);
        let dcp_o_slice = dcp_chunk * (local_q_heads as usize) * (head_dim as usize) * 2;
        let dcp_slot_bytes =
            (dcp_o_slice + dcp_chunk * (local_q_heads as usize) * 4).next_multiple_of(16);
        let d_dcp_q_ag = if dcp_size > 1 {
            sess.alloc_buffer(dcp_size * dcp_o_slice)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_dcp_o_lse_send = sess.alloc_buffer(dcp_size * dcp_slot_bytes)?;
        let d_dcp_o_lse_recv = if dcp_size > 1 {
            sess.alloc_buffer(dcp_size * dcp_slot_bytes)?
        } else {
            sess.alloc_buffer(0)?
        };

        let d_router_logits =
            sess.alloc_buffer((max_step_tokens * 4).max(64 * 8) * (num_experts as usize))?;
        let d_expert_ids = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_expert_weights = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_moe_out_fp32 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 4)?;
        let d_shared_gate_up =
            sess.alloc_buffer(max_step_tokens * 2 * (shared_inter_local as usize) * 2)?;
        let d_shared_mid =
            sess.alloc_buffer(max_step_tokens * (shared_inter_local as usize) * 2)?;
        let d_shared_out_fp16 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;

        let has_stage_engram = layers.iter().any(|l| l.engram.is_some());
        let engram_local_cols = (5 * (hidden_size as usize)) / tp_size;
        let d_engram_emb = if has_stage_engram {
            sess.alloc_buffer(max_step_tokens * 6144 * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_engram_local = if has_stage_engram {
            sess.alloc_buffer(max_step_tokens * engram_local_cols * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_engram_gathered = if has_stage_engram && tp_size > 1 {
            sess.alloc_buffer(tp_size * engram_gather_chunk_rows * engram_local_cols * 2)?
        } else {
            sess.alloc_buffer(0)?
        };

        let has_recv = start_layer > 0;
        let has_send = end_layer < total_layers;
        let recv_per_tok = Self::pp_bytes_per_token(
            hidden_size as usize,
            hc_count as usize,
            import_kv_source.is_some(),
            import_topk,
            idx_topk as usize,
            import_cand_blocks,
        );
        let send_per_tok = Self::pp_bytes_per_token(
            hidden_size as usize,
            hc_count as usize,
            export_kv_source.is_some(),
            export_topk,
            idx_topk as usize,
            export_cand_blocks,
        );
        let d_pp_recv = if has_recv && pp_size > 1 {
            sess.alloc_zeroed(max_step_tokens * recv_per_tok, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_pp_send = if has_send && pp_size > 1 {
            sess.alloc_zeroed(max_step_tokens * send_per_tok, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let async_pp_tokens = PP_ASYNC_MAX_TOKENS.min(max_step_tokens);
        let d_pp_recv_ring = if has_recv && pp_size > 1 && rank == 0 {
            [
                sess.alloc_zeroed(async_pp_tokens * recv_per_tok, stream)?,
                sess.alloc_zeroed(async_pp_tokens * recv_per_tok, stream)?,
            ]
        } else {
            [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
        };
        let d_pp_send_ring = if has_send && pp_size > 1 && rank == 0 {
            [
                sess.alloc_zeroed(async_pp_tokens * send_per_tok, stream)?,
                sess.alloc_zeroed(async_pp_tokens * send_per_tok, stream)?,
            ]
        } else {
            [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
        };
        let d_export_kv = if export_kv_source.is_some() {
            sess.alloc_zeroed(max_step_tokens * 512 * 2, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_export_idx_k = if export_kv_source.is_some() {
            sess.alloc_zeroed(max_step_tokens * 128 * 2, stream)?
        } else {
            sess.alloc_buffer(0)?
        };

        let has_lm_head = !lm_head_ptr.is_null();
        let mut lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: lm_head_vocab_local,
                vocab_offset: lm_head_vocab_offset,
                sharded: lm_head_sharded,
                max_logit_rows: max_verify_tokens,
                max_full_logit_rows: max_batch,
                max_last_hidden_rows: max_verify_tokens,
                alloc_packed_argmax: false,
                alloc_verify_tokens: if has_lm_head {
                    max_verify_tokens.max(64)
                } else {
                    0
                },
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: if has_lm_head {
                    LmHeadWeight::RawFp16(lm_head_ptr)
                } else {
                    LmHeadWeight::Inactive
                },
            },
            stream,
        )?;
        if has_lm_head {
            lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }
        let moe_ws_need = max_step_tokens
            * (top_k as usize)
            * ((moe_inter_local as usize)
                + (hidden_size as usize).max(2 * moe_inter_local as usize))
            * 2
            + 8 * 1024 * 1024;
        let ws_alloc_bytes = (160 * 1024 * 1024).max(moe_ws_need.min(320 * 1024 * 1024));
        let d_workspace = sess.alloc_buffer(ws_alloc_bytes)?;
        let d_shared_workspace = sess.alloc_buffer(16 * 1024 * 1024)?;
        let shared_stream = Stream::new(sess, false)?;
        let ev_shared_start = Event::new(sess, false)?;
        let ev_shared_done = Event::new(sess, false)?;

        let qpn8_prepacked_count = prepack_stage_weights(
            sess,
            &mut layers,
            &d_workspace,
            local_o_groups,
            o_lora_rank,
            num_experts,
            hidden_size,
            moe_inter_local,
            stream,
        )?;

        // Size prefix snapshot slots dynamically from post-load free VRAM before INT8 KV.
        let headroom_bytes: u64 = if has_lm_head {
            5_368_709_120
        } else {
            2_147_483_648
        };
        let pre_ring_info = device_query(sess.device_id())?;
        let num_prefix_slots = resolve_dsv41_prefix_snapshot_slots(
            plan.enable_prefix_cache && plan.scheduler.pd_role != onecat_plan::PdRole::Decode,
            pre_ring_info.free_vram_bytes,
            headroom_bytes,
            active_state_slots,
            layers.len(),
            num_c2_states,
            plan.scheduler.prefix_state_vram_ratio,
        );
        let total_state_slots = active_state_slots + num_prefix_slots;
        let mut c2_partial_states = Vec::with_capacity(num_c2_states);
        for _ in 0..num_c2_states {
            c2_partial_states.push(sess.alloc_zeroed(total_state_slots * 2 * 512 * 4, stream)?);
        }
        let win_ring_bytes_per_layer = total_state_slots * (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let mut win_ring_caches = Vec::with_capacity(layers.len());
        for _ in 0..layers.len() {
            win_ring_caches.push(sess.alloc_zeroed(win_ring_bytes_per_layer, stream)?);
        }
        super::moe_gguf_cache::attach_caches(sess, &mut layers, headroom_bytes, rank, stream)?;
        // Per-physical-block INT8 compressed KV (512B + 32B scales = 544B/row) +
        // INT8 indexer K (128B + 8B scales = 136B/row) = 680B/comp_row.
        let mut bytes_per_phys_block = 0usize;
        for &r in &comp_cache_ratios {
            let comp_bs = (block_size / r.max(1)) as usize;
            bytes_per_phys_block += comp_bs * (512 + 8 * 4 + 128 + 2 * 4);
        }
        let dev_info = device_query(sess.device_id())?;
        let avail_for_kv = dev_info.free_vram_bytes.saturating_sub(headroom_bytes);
        let max_safe_phys = (avail_for_kv as usize)
            .checked_div(bytes_per_phys_block)
            .unwrap_or(65_536);
        let max_safe_virt = max_safe_phys.saturating_sub(1).saturating_mul(dcp_size);
        // Size INT8+DCP KV directly to actual post-load free VRAM (up to 2.25M blocks = 36M tokens),
        // rather than clamping down to the conservative pre-load weight estimate.
        let raw_usable_virt = max_safe_virt.min(2_250_000);
        // Align usable virtual blocks to a multiple of `dcp_size` so all shards are balanced.
        let usable_kv_blocks = (raw_usable_virt / dcp_size) * dcp_size;
        onecat_plan::VramBudget::require_blocks(usable_kv_blocks + 1, 16)?;
        let dummy_kv_block = usable_kv_blocks as i32;
        let phys_usable_blocks = usable_kv_blocks / dcp_size;
        let phys_dummy_kv_block = phys_usable_blocks as i32;
        let total_phys_blocks = phys_usable_blocks + 1;

        let mut step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_verify_tokens.max(max_batch),
                max_blocks_per_seq_cap,
                dummy_kv_block,
                dummy_state_slot,
                has_slot_mapping: false,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        let (has_vision, dsv41_vision) = if start_layer == 0 {
            let mut hv = step_io.attach_vision_from_arena(sess, &arena, hidden_size, stream)?;
            let dv = onecat_vision::deepseek_vit::DeepseekV41VisionTower::try_load_from_model_dir(
                sess,
                &model_cfg.sources.model_dir,
                hidden_size,
                stream,
            )?
            .map(Box::new);
            hv |= dv.is_some();
            (hv, dv)
        } else {
            (false, None)
        };

        let mut comp_kv_i8 = Vec::with_capacity(comp_cache_ratios.len());
        let mut comp_kv_scales = Vec::with_capacity(comp_cache_ratios.len());
        let mut k_idx_i8 = Vec::with_capacity(comp_cache_ratios.len());
        let mut k_idx_scales = Vec::with_capacity(comp_cache_ratios.len());
        for &r in &comp_cache_ratios {
            let comp_bs = (block_size / r.max(1)) as usize;
            comp_kv_i8.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 512, stream)?);
            comp_kv_scales.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 8 * 4, stream)?);
            k_idx_i8.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 128, stream)?);
            k_idx_scales.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 2 * 4, stream)?);
        }

        ops_mem::stream_sync(stream)?;
        info!(
            rank,
            pp_stage,
            pp_size,
            dcp_size,
            start_layer,
            end_layer,
            local_q_heads,
            usable_kv_blocks,
            phys_kv_blocks = total_phys_blocks,
            kv_tokens = usable_kv_blocks * (block_size as usize),
            num_prefix_slots,
            has_stage_engram,
            has_vision,
            import_kv = import_kv_source.is_some(),
            import_topk,
            import_cand_blocks,
            export_kv = export_kv_source.is_some(),
            export_topk,
            export_cand_blocks,
            qpn8_prepacked_count,
            "initialized exact DeepseekV41Rank (INT8+DCP+Ring+L20Prune)"
        );

        let mut accel = plan.accel.clone();
        if accel.spec.policy == SpecAccelPolicy::DSparkMarkov {
            // Downgrade until DSpark sidecar weights are actually loaded via `load_dspark`.
            accel.spec =
                AccelDecision::fallback(SpecAccelPolicy::None, "DSpark5 drafter pack not loaded");
            accel.spec_draft_steps = 0;
        }

        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            dcp_size,
            dcp_rank,
            pp_stage,
            pp_size,
            start_layer,
            end_layer,
            pp_recv_comm,
            pp_send_comm,
            pp_recv_peer,
            pp_send_peer,
            pp_external_io: false,
            accel,
            import_kv_source,
            import_topk,
            import_cand_blocks,
            export_kv_source,
            export_topk,
            export_cand_blocks,
            vocab_size,
            hidden_size,
            hc_count,
            q_lora_rank,
            local_q_heads,
            head_dim,
            o_lora_rank,
            local_o_groups,
            wo_a_in_dim,
            wo_a_out_dim,
            local_idx_heads,
            idx_dim,
            idx_topk,
            num_experts,
            top_k,
            moe_inter_local,
            shared_inter_local,
            block_size,
            max_rope_pos,
            dummy_state_slot,
            prefix_slot_start,
            num_prefix_slots,
            graph_max_kv_len,
            idx_score_chunk_rows,
            idx_score_stride,
            engram_gather_chunk_rows,
            usable_kv_blocks,
            dummy_kv_block,
            phys_dummy_kv_block,
            embed_tokens,
            final_norm,
            lm_head,
            step_io,
            layers,
            engram_channels,
            window_rope_cache,
            compressed_rope_cache,
            win_ring_caches,
            comp_kv_i8,
            comp_kv_scales,
            k_idx_i8,
            k_idx_scales,
            comp_cache_ratios,
            c2_partial_states,
            c2_verify_hists,
            c2_slot_hists,
            d_kv_copy_src,
            d_kv_copy_dst,
            h_kv_copy_src,
            h_kv_copy_dst,
            verify_save_c2: false,
            dspark: None,
            d_hidden_fp32,
            d_pre_a,
            d_pre_b,
            d_post_fp32,
            d_comb_fp32,
            d_hc_mixes_ws,
            d_block_in,
            d_block_out_fp16,
            d_block_out_fp32,
            d_q_latent,
            d_q_full,
            d_kv_latent,
            d_comp_latent,
            d_c2_kv_fp32,
            d_c2_score_fp32,
            d_attn_out,
            d_o_mid,
            d_idx_q,
            d_idx_k,
            d_idx_q_weights,
            d_idx_q_ag,
            d_idx_w_ag,
            d_idx_scores,
            d_idx_blk_max,
            d_idx_owned_lb,
            d_idx_owned_counts,
            d_idx_pairs_local,
            d_idx_pairs_ag,
            d_idx_topk,
            d_cand_blocks,
            d_dcp_q_ag,
            d_dcp_o_lse_send,
            d_dcp_o_lse_recv,
            d_router_logits,
            d_expert_ids,
            d_expert_weights,
            d_moe_out_fp32,
            d_shared_gate_up,
            d_shared_mid,
            d_shared_out_fp16,
            d_engram_emb,
            d_engram_local,
            d_engram_gathered,
            d_pp_recv,
            d_pp_send,
            d_pp_recv_ring,
            d_pp_send_ring,
            d_export_kv,
            d_export_idx_k,
            d_workspace,
            d_shared_workspace,
            shared_stream,
            ev_shared_start,
            ev_shared_done,
            _owned_bias_vl: owned_bias_vl,
            step_image_runs: Vec::new(),
            dsv41_vision,
        })
    }
}
