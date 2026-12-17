// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DFlash2 weight/buffer initialization and FR-Spec hot draft head (safe Rust).

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, OnecatStream, PinnedBuf, Session};
use onecat_plan::{KvCodecKind, ModelConfig};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    BucketedGraphRunner, DEFAULT_SELECTOR_TOP_K, GraphBucketPolicy, SpecCandidateSelector,
};

use super::linear::{pack_m8_concat, pack_m8_single};
use super::types::{DFlash2LayerWeights, DFlash2State, Qwen4DFlash2Shared};

#[allow(clippy::too_many_arguments)]
pub(super) fn init_dflash2_state(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    meta: &[i32],
    rank: usize,
    tp_size: usize,
    block_size: i32,
    kv_codec: KvCodecKind,
    max_pos: usize,
    total_kv_blocks: usize,
    layout: Option<super::dflash2_ring::Layout>,
    max_step_tokens: usize,
    max_batch: usize,
    max_blocks_per_seq_cap: usize,
    dummy_kv_block: i32,
    dummy_gdn_slot: i32,
    phys_dummy_gdn_slot: i32,
    df_steps: usize,
    df_max_batch: usize,
    stream: OnecatStream,
) -> Result<DFlash2State> {
    let df_num_layers = meta[0] as usize;
    let df_hidden = meta[1];
    let df_inter_total = meta[2] as usize;
    let df_q_heads_total = meta[3] as usize;
    let df_kv_heads_total = meta[4] as usize;
    let df_head_dim = meta[5];
    let df_mask_tok = meta[7];
    let df_conv_taps = meta[8];
    let df_conv_group_size = meta[9];
    let df_sliding_window = meta[10];
    let df_is_causal = meta.get(20).copied().unwrap_or(1) != 0;
    let df_rope_theta = meta
        .get(21)
        .copied()
        .filter(|&bits| bits != 0)
        .map(|bits| f32::from_bits(bits as u32) as f64)
        .filter(|t| t.is_finite() && *t > 0.0)
        .unwrap_or(model_cfg.rope_theta);
    let num_targets = (meta[11] as usize).min(8);
    // Per `eagle3_utils.py:47`, DFlash `target_layer_ids` name decoder layer outputs,
    // which are captured at the input (`block_input`) of layer `id + 1` -> [20, 24, 28, 32, 36]!
    let target_layer_ids: Vec<usize> = (0..num_targets)
        .map(|i| (meta[12 + i] as usize) + 1)
        .collect();

    let df_local_q = (df_q_heads_total / tp_size) as i32;
    let df_local_kv = (df_kv_heads_total / tp_size).max(1) as i32;
    let df_inter_local = (df_inter_total / tp_size) as i32;
    let df_conv_num_groups = df_hidden / df_conv_group_size;

    let fc = LinearWeight::resolve(arena, "dflash2.fc")?;
    let m8_fc = pack_m8_single(sess, &fc, stream)?;
    let (_, hidden_norm) = arena.get("dflash2.hidden_norm.weight")?;
    let (_, df_final_norm) = arena.get("dflash2.norm.weight")?;

    let mut df_layers = Vec::with_capacity(df_num_layers);
    for d in 0..df_num_layers {
        let p = format!("dflash2.layers.{d}");
        let q_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.q_proj"))?;
        let k_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.k_proj"))?;
        let v_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.v_proj"))?;
        let o_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.o_proj"))?;
        let attn_conv_proj =
            LinearWeight::resolve(arena, &format!("{p}.attention_conv.kernel_projection"))?;
        let mlp_conv_proj =
            LinearWeight::resolve(arena, &format!("{p}.mlp_conv.kernel_projection"))?;
        let gate_up_proj = LinearWeight::resolve(arena, &format!("{p}.mlp.gate_up_proj"))?;
        let down_proj = LinearWeight::resolve(arena, &format!("{p}.mlp.down_proj"))?;
        let (m8_qkv, m8_qkv_ns, m8_kv_ctx, m8_kv_ctx_ns) = if let (
            LinearWeight::Fp16 {
                weight: qw,
                n: qn,
                k: qk,
            },
            LinearWeight::Fp16 {
                weight: kw,
                n: kn,
                k: kk,
            },
            LinearWeight::Fp16 {
                weight: vw,
                n: vn,
                k: vk,
            },
        ) = (&q_proj, &k_proj, &v_proj)
        {
            if *qk == *kk && *qk == *vk {
                (
                    pack_m8_concat(sess, &[(*qw, *qn), (*kw, *kn), (*vw, *vn)], *qk, stream)?,
                    [*qn, *kn, *vn],
                    pack_m8_concat(sess, &[(*kw, *kn), (*vw, *vn)], *kk, stream)?,
                    [*kn, *vn],
                )
            } else {
                (None, [0; 3], None, [0; 2])
            }
        } else {
            (None, [0; 3], None, [0; 2])
        };
        let m8_o = pack_m8_single(sess, &o_proj, stream)?;
        let m8_attn_conv = pack_m8_single(sess, &attn_conv_proj, stream)?;
        let m8_mlp_conv = pack_m8_single(sess, &mlp_conv_proj, stream)?;
        let can_pack_conv = df_conv_taps == 2
            && df_conv_group_size == 16
            && (df_hidden % 16) == 0
            && (4 * df_conv_num_groups) % 8 == 0;
        let pack_conv_w = |proj: &LinearWeight| -> Result<Option<onecat_ops::DeviceBuffer>> {
            if can_pack_conv
                && let LinearWeight::Fp16 { weight, n, k } = *proj
                && n == 4 * df_conv_num_groups
                && k == df_hidden
            {
                let buf = sess.alloc_buffer((n as usize) * (k as usize) * 2)?;
                ops_spec::spec_conv_prepare_pack(
                    weight,
                    DeviceMutPtr::from_buf(&buf),
                    df_conv_num_groups,
                    df_hidden,
                    8,
                    stream,
                )?;
                return Ok(Some(buf));
            }
            Ok(None)
        };
        let packed_attn_conv = pack_conv_w(&attn_conv_proj)?;
        let packed_mlp_conv = pack_conv_w(&mlp_conv_proj)?;
        let m8_gate_up = pack_m8_single(sess, &gate_up_proj, stream)?;
        let m8_down = pack_m8_single(sess, &down_proj, stream)?;
        df_layers.push(DFlash2LayerWeights {
            input_layernorm: DevicePtr::from_raw(
                arena.get(&format!("{p}.input_layernorm.weight"))?.1,
            ),
            post_attention_layernorm: DevicePtr::from_raw(
                arena
                    .get(&format!("{p}.post_attention_layernorm.weight"))?
                    .1,
            ),
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm_w: DevicePtr::from_raw(arena.get(&format!("{p}.self_attn.q_norm.weight"))?.1),
            k_norm_w: DevicePtr::from_raw(arena.get(&format!("{p}.self_attn.k_norm.weight"))?.1),
            attn_conv_base: DevicePtr::from_raw(
                arena.get(&format!("{p}.attention_conv.base_kernel"))?.1,
            ),
            attn_conv_proj,
            mlp_conv_base: DevicePtr::from_raw(arena.get(&format!("{p}.mlp_conv.base_kernel"))?.1),
            mlp_conv_proj,
            gate_up_proj,
            down_proj,
            m8_qkv,
            m8_qkv_ns,
            m8_kv_ctx,
            m8_kv_ctx_ns,
            m8_o,
            m8_attn_conv,
            m8_mlp_conv,
            packed_attn_conv,
            packed_mlp_conv,
            m8_gate_up,
            m8_down,
        });
    }

    let df_cos_sin = sess.alloc_buffer(max_pos * (df_head_dim as usize) * 4)?;
    ops_attn::rope_init_fp64_cache(
        DeviceMutPtr::from_buf(&df_cos_sin),
        max_pos as i32,
        df_head_dim,
        df_rope_theta,
        1.0,
        stream,
    )?;

    // DFlash2 KV cache honors Qwen4's active KV codec (using INT8 when main QSA KV is TQ4-NC).
    let total_kv_blocks = layout.map_or(total_kv_blocks, |l| l.blocks());
    let df_kv_codec = super::buffers::effective_df_kv_codec(kv_codec);
    let (df_kv_bytes, df_scale_off, df_scale_bytes) = super::buffers::df_kv_buffer_layout(
        total_kv_blocks,
        block_size as usize,
        df_local_kv as usize,
        df_head_dim as usize,
        df_kv_codec,
    );
    let mut df_k_caches = Vec::with_capacity(df_num_layers);
    let mut df_v_caches = Vec::with_capacity(df_num_layers);
    for _ in 0..df_num_layers {
        df_k_caches.push(sess.alloc_zeroed(df_kv_bytes, stream)?);
        df_v_caches.push(sess.alloc_zeroed(df_kv_bytes, stream)?);
    }

    let k1 = df_steps + 1;
    let max_df_toks = df_max_batch * k1;
    let ctx_chunk_cap = max_step_tokens.min(1024).max(max_df_toks).max(1);
    let mut d_aux_taps = Vec::with_capacity(target_layer_ids.len());
    for _ in 0..target_layer_ids.len() {
        d_aux_taps.push(sess.alloc_buffer(max_step_tokens * (df_hidden as usize) * 2)?);
    }
    let d_aux_cat =
        sess.alloc_buffer(ctx_chunk_cap * target_layer_ids.len() * (df_hidden as usize) * 2)?;
    let d_ctx_hidden = sess.alloc_buffer(ctx_chunk_cap * (df_hidden as usize) * 2)?;

    let df_q_dim = (df_local_q * df_head_dim) as usize;
    let df_kv_dim = (df_local_kv * df_head_dim) as usize;
    let df_conv_delta_cols = (2 * df_conv_taps * df_conv_num_groups) as usize;

    let gdn_rbuf_nmax = max_batch.max(df_max_batch).max(1);

    if rank == 0 {
        info!(
            df_layers = df_num_layers,
            df_steps,
            df_max_batch,
            kv_codec = df_kv_codec.as_str(),
            df_kv_bytes,
            df_scale_bytes,
            is_causal = df_is_causal,
            rope_theta = df_rope_theta,
            target_layers = ?target_layer_ids,
            mask_token_id = df_mask_tok,
            "initialized DFlash2 parallel block speculative draft runner"
        );
    }

    let meta_slot_elems = max_df_toks
        .max(df_max_batch + 1)
        .max(gdn_rbuf_nmax)
        .max(64)
        .next_multiple_of(64);
    let mut h_df_meta_slab = PinnedBuf::filled(5 * meta_slot_elems, 0i32)?;
    for i in 0..df_max_batch {
        h_df_meta_slab[3 * meta_slot_elems + i] = 1;
    }
    let mut h_ver_meta_slab = PinnedBuf::filled(14 * meta_slot_elems, 0i32)?;
    for i in 0..df_max_batch {
        h_ver_meta_slab[3 * meta_slot_elems + i] = 1;
        h_ver_meta_slab[7 * meta_slot_elems + i] = dummy_gdn_slot;
        h_ver_meta_slab[8 * meta_slot_elems + i] = phys_dummy_gdn_slot;
        h_ver_meta_slab[10 * meta_slot_elems + i] = -1;
    }
    for i in 0..max_df_toks {
        h_ver_meta_slab[11 * meta_slot_elems + i] = dummy_gdn_slot;
    }

    let m8_all_ctx_kv = if df_num_layers == 5
        && df_head_dim == 128
        && (df_hidden % 128) == 0
        && df_kv_dim.is_multiple_of(16)
    {
        let mut all_fp16 = true;
        let mut kv_ptrs = Vec::with_capacity(10);
        for l in &df_layers {
            if let (
                LinearWeight::Fp16 {
                    weight: kw,
                    n: kn,
                    k: kk,
                },
                LinearWeight::Fp16 {
                    weight: vw,
                    n: vn,
                    k: vk,
                },
            ) = (&l.k_proj, &l.v_proj)
            {
                if *kn as usize == df_kv_dim
                    && *vn as usize == df_kv_dim
                    && *kk == df_hidden
                    && *vk == df_hidden
                {
                    kv_ptrs.push(*kw);
                    kv_ptrs.push(*vw);
                } else {
                    all_fp16 = false;
                    break;
                }
            } else {
                all_fp16 = false;
                break;
            }
        }
        if all_fp16 {
            let total_n = (5 * 2 * df_kv_dim) as i32;
            let chunk_bytes = df_kv_dim * (df_hidden as usize) * 2;
            let tmp = sess.alloc_buffer(10 * chunk_bytes)?;
            for (idx, p) in kv_ptrs.iter().enumerate() {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&tmp, idx * chunk_bytes),
                    *p,
                    chunk_bytes,
                    stream,
                )?;
            }
            let packed = pack_m8_concat(
                sess,
                &[(DevicePtr::from_buf(&tmp), total_n)],
                df_hidden,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            packed
        } else {
            None
        }
    } else {
        None
    };
    let d_ctx_kv_all = sess.alloc_buffer(if m8_all_ctx_kv.is_some() {
        max_df_toks * 5 * 2 * df_kv_dim * 2
    } else {
        0
    })?;

    let ring_meta = layout.map(|l| {
        let head_count = block_size as usize * df_local_kv as usize;
        let data = head_count * df_head_dim as usize * df_kv_codec.bytes_per_elem_x2() / 2;
        let scale = if df_kv_codec.has_scales() {
            head_count * 4
        } else {
            0
        };
        super::dflash2_ring::RingMeta {
            layout: l,
            active: df_max_batch,
            parts: [(0, data), (df_scale_off, scale)],
        }
    });

    let shared = Arc::new(Qwen4DFlash2Shared {
        kv_blocks: total_kv_blocks,
        steps: df_steps,
        max_batch: df_max_batch,
        num_layers: df_num_layers,
        hidden_size: df_hidden,
        inter_local: df_inter_local,
        local_q_heads: df_local_q,
        local_kv_heads: df_local_kv,
        head_dim: df_head_dim,
        mask_token_id: df_mask_tok,
        conv_taps: df_conv_taps,
        conv_group_size: df_conv_group_size,
        conv_num_groups: df_conv_num_groups,
        sliding_window: df_sliding_window,
        is_causal: df_is_causal,
        target_layer_ids,
        fc,
        m8_fc,
        hidden_norm: DevicePtr::from_raw(hidden_norm),
        final_norm: DevicePtr::from_raw(df_final_norm),
        layers: df_layers,
        cos_sin_cache: df_cos_sin,
        k_caches: df_k_caches,
        v_caches: df_v_caches,
        m8_all_ctx_kv,
        ring_meta,
    });
    let bt_cap = df_max_batch * max_blocks_per_seq_cap;
    let draft_mask_stride = df_max_batch * df_steps;
    let mut h_mask_row_ids = vec![0i32; (df_steps + 1) * draft_mask_stride];
    for k_tier in 1..=df_steps {
        let k1_tier = k_tier + 1;
        let base = k_tier * draft_mask_stride;
        for s_idx in 0..df_max_batch {
            for j in 0..k_tier {
                h_mask_row_ids[base + s_idx * k_tier + j] = (s_idx * k1_tier + 1 + j) as i32;
            }
        }
    }
    let d_draft_mask_row_ids = sess.alloc_buffer(h_mask_row_ids.len() * 4)?;
    d_draft_mask_row_ids.copy_from_host_slice(&h_mask_row_ids, stream)?;
    ops_mem::stream_sync(stream)?;
    let candidate_selector = SpecCandidateSelector::try_load(
        sess,
        arena,
        rank,
        tp_size,
        model_cfg.vocab_size as i32,
        df_hidden,
        df_max_batch,
        df_steps,
        DEFAULT_SELECTOR_TOP_K,
        stream,
    )?;
    // Keyed by 2D `spec_graph_key(0, bucket, k, max_k)` so `max_bucket = 0` allows secondary k tiers.
    let graph_policy = GraphBucketPolicy::priority_eager_with_lazy(0);
    Ok(DFlash2State {
        ring: ring_meta
            .map(|m| super::dflash2_ring::Ring::alloc(sess, m, bt_cap, max_step_tokens, stream))
            .transpose()?,
        shared,
        d_aux_taps,
        d_aux_cat,
        d_ctx_hidden,
        d_ctx_kv_all,
        meta_slot_elems,
        d_df_meta_slab: sess.alloc_zeroed(5 * meta_slot_elems * 4, stream)?,
        h_df_meta_slab,
        d_ver_meta_slab: sess.alloc_zeroed(14 * meta_slot_elems * 4, stream)?,
        h_ver_meta_slab,
        short_verify_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        verify_l0_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        short_verify_l1_39_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        long_verify_l1_39_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        short_verify_l1_39_logit_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        long_verify_l1_39_logit_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        short_verify_l1_39_topk_graphs: BucketedGraphRunner::new(sess, 0, graph_policy.clone())?,
        long_verify_l1_39_topk_graphs: BucketedGraphRunner::new(sess, 0, graph_policy)?,
        d_verify_topk_pair: sess.alloc_zeroed(2 * df_max_batch * k1 * 32 * 4, stream)?,
        d_verify_topk_gather_pair: sess.alloc_zeroed(
            if tp_size > 1 {
                tp_size * 2 * df_max_batch * k1 * 32 * 4
            } else {
                4
            },
            stream,
        )?,
        ver_meta_safe_ev: Event::new(sess, false)?,
        ver_meta_h2d_done_ev: Event::new(sess, false)?,
        df_meta_h2d_done_ev: Event::new(sess, false)?,
        draft_ids_ready_ev: Event::new(sess, false)?,
        verify_lm_done_ev: Event::new(sess, false)?,
        d_draft_residual: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 4)?,
        d_draft_embed_fp16: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
        d_draft_row_scales: sess.alloc_zeroed(max_df_toks * 4, stream)?,
        d_draft_hidden: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
        d_draft_conv_delta: sess.alloc_buffer(max_df_toks * df_conv_delta_cols * 2)?,
        d_draft_conv_out: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
        d_draft_q: sess.alloc_buffer(max_df_toks * df_q_dim * 2)?,
        d_draft_k: sess.alloc_buffer(ctx_chunk_cap * df_kv_dim * 2)?,
        d_draft_v: sess.alloc_buffer(ctx_chunk_cap * df_kv_dim * 2)?,
        d_draft_attn_out: sess.alloc_buffer(max_df_toks * df_q_dim * 2)?,
        d_draft_gate_up: sess.alloc_buffer(max_df_toks * 2 * (df_inter_local as usize) * 2)?,
        d_draft_mlp_mid: sess.alloc_buffer(max_df_toks * (df_inter_local as usize) * 2)?,
        d_draft_mask_hidden: sess
            .alloc_buffer(df_max_batch * df_steps * (df_hidden as usize) * 2)?,
        d_draft_mask_row_ids,
        draft_mask_stride,
        d_draft_out_ids: sess.alloc_zeroed(df_max_batch * df_steps * 4, stream)?,
        d_verify_out_ids: sess.alloc_zeroed(df_max_batch * k1 * 4, stream)?,
        candidate_selector,
        h_ver_block_table: PinnedBuf::filled(bt_cap, dummy_kv_block)?,
        last_uploaded_bt: vec![0i32; bt_cap],
        last_uploaded_bt_row_lens: vec![0usize; df_max_batch],
        last_uploaded_bt_stride: 0,
        h_draft_ids: PinnedBuf::filled(df_max_batch * df_steps, 0i32)?,
        h_verify_ids: PinnedBuf::filled(df_max_batch * k1, 0i32)?,
        verify_ids_done: Event::new(sess, false)?,
        sync_launched_in_round: false,
        prev_round_synced_async: false,
        last_verify_eff_b: 0,
        last_verify_k: df_steps,
        last_verify_topk_ready: false,
        last_verify_topk_rows: 0,
        last_verify_use_graph: false,
        last_verify_sync_key: 0,
    })
}
