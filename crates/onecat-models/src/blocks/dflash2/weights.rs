// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Shared DFlash2 metadata detection, weight/buffer init, and QPN8 helpers (safe Rust).

use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, Event, OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc,
    OnecatGemmInt8Qpn8Desc, OnecatStream, PinnedBuf, Session,
};
use onecat_plan::{KvCodecKind, SPEC_VERIFY_K_CEIL};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;

use super::{
    DFLASH2_LEGACY_META_LEN, DFLASH2_MAX_TARGETS, DFlash2HostConfig, DFlash2LayerWeights,
    DFlash2Meta, DFlash2Shared, PackedM8Weight, SharedDFlash2Engine, df_kv_buffer_layout,
};

/// Returns `true` when `arena` contains packed DFlash2 weights (`dflash2.meta` or `dflash2.config_meta`
/// alongside `dflash2.fc.*`).
#[inline]
pub fn has_dflash2_weights(arena: &WeightArena) -> bool {
    (arena.has("dflash2.meta") || arena.has("dflash2.config_meta"))
        && (arena.has("dflash2.fc.weight")
            || arena.has("dflash2.fc.weight_packed")
            || arena.has("dflash2.fc.qweight"))
}

/// Reads and parses `dflash2.meta` (or legacy `dflash2.config_meta`) from `WeightArena`.
/// Returns `Ok(None)` when no DFlash2 weights are packed in the checkpoint.
pub fn detect_dflash2_meta(
    arena: &WeightArena,
    stream: OnecatStream,
) -> Result<Option<DFlash2Meta>> {
    if !has_dflash2_weights(arena) {
        return Ok(None);
    }
    let Some((meta_desc, meta_ptr)) = arena
        .get_opt("dflash2.meta")
        .or_else(|| arena.get_opt("dflash2.config_meta"))
    else {
        return Ok(None);
    };
    let meta_len = meta_desc.shape.first().copied().unwrap_or(0) as usize;
    if meta_len < DFLASH2_LEGACY_META_LEN {
        bail!(
            "dflash2 metadata tensor too short: got {meta_len} i32s, need >= {DFLASH2_LEGACY_META_LEN}"
        );
    }
    let raw = ops_mem::read_device_vec::<i32>(DevicePtr::from_raw(meta_ptr), meta_len, stream)?;
    parse_dflash2_meta_slice(&raw).map(Some)
}

/// Parses a raw `i32` metadata slice (20-element legacy or 22-element v2.2.1 layout).
pub fn parse_dflash2_meta_slice(raw: &[i32]) -> Result<DFlash2Meta> {
    if raw.len() < DFLASH2_LEGACY_META_LEN {
        bail!(
            "dflash2 metadata slice too short: got {}, need >= {DFLASH2_LEGACY_META_LEN}",
            raw.len()
        );
    }
    let num_layers = raw[0] as usize;
    let hidden_size = raw[1];
    let intermediate_size = raw[2] as usize;
    let num_attention_heads = raw[3] as usize;
    let num_key_value_heads = raw[4] as usize;
    let head_dim = raw[5];
    let block_size = (raw[6] as usize).max(2);
    let mask_token_id = raw[7];
    let conv_taps = raw[8].max(1);
    let conv_group_size = raw[9].max(1);
    let sliding_window = raw[10].max(0);
    let num_targets = (raw[11] as usize).clamp(1, DFLASH2_MAX_TARGETS);
    if num_layers == 0 || hidden_size <= 0 || head_dim <= 0 || num_attention_heads == 0 {
        bail!(
            "invalid dflash2 metadata dims: layers={num_layers}, hidden={hidden_size}, heads={num_attention_heads}, head_dim={head_dim}"
        );
    }
    let mut target_layer_ids = Vec::with_capacity(num_targets);
    for &id in raw.iter().skip(12).take(num_targets) {
        if id < 0 {
            bail!("invalid negative target_layer_id {id} in dflash2 metadata");
        }
        target_layer_ids.push(id as usize);
    }
    // Legacy 20-element Qwen4 packs default to `is_causal = true`; v2.2.1 packs encode raw[20].
    let is_causal = raw.get(20).copied().unwrap_or(1) != 0;
    let rope_theta = raw
        .get(21)
        .copied()
        .filter(|&bits| bits != 0)
        .map(|bits| f32::from_bits(bits as u32) as f64)
        .filter(|t| t.is_finite() && *t > 0.0);

    Ok(DFlash2Meta {
        num_layers,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        block_size,
        mask_token_id,
        conv_taps,
        conv_group_size,
        sliding_window,
        target_layer_ids,
        is_causal,
        rope_theta,
    })
}

impl SharedDFlash2Engine {
    /// Initializes a reusable `SharedDFlash2Engine` from packed `WeightArena` tensors and host config.
    pub fn init(
        sess: &Session,
        arena: &WeightArena,
        meta: &DFlash2Meta,
        host: DFlash2HostConfig,
        stream: OnecatStream,
    ) -> Result<Self> {
        if !matches!(
            host.kv_codec,
            KvCodecKind::Fp16 | KvCodecKind::Fp8E4m3 | KvCodecKind::Int8PerTokenHead
        ) {
            bail!(
                "SharedDFlash2Engine supports fp16, fp8_e4m3, or int8_per_token_head KV codec (got {})",
                host.kv_codec.as_str()
            );
        }
        let tp_size = host.tp_size.max(1);
        let df_num_layers = meta.num_layers;
        let df_hidden = meta.hidden_size;
        if df_hidden != host.hidden_size {
            bail!(
                "DFlash2 hidden_size ({df_hidden}) does not match host hidden_size ({})",
                host.hidden_size
            );
        }
        let df_head_dim = meta.head_dim;
        let df_steps = if host.df_steps == 0 {
            meta.max_steps()
        } else {
            host.df_steps.clamp(1, meta.max_steps())
        };
        let df_max_batch = host.df_max_batch.max(1);
        let mask_token_id = host.mask_token_id.unwrap_or(meta.mask_token_id);
        let target_layer_ids = host
            .target_layer_ids
            .clone()
            .unwrap_or_else(|| meta.target_layer_ids.clone());
        if target_layer_ids.is_empty() || target_layer_ids.len() > DFLASH2_MAX_TARGETS {
            bail!(
                "DFlash2 target_layer_ids count {} out of 1..={DFLASH2_MAX_TARGETS}",
                target_layer_ids.len()
            );
        }

        let max_layer_id = target_layer_ids.iter().copied().max().unwrap_or(0);
        let mut tap_slot_for_layer = vec![-1i8; max_layer_id + 1];
        let mut tap_slot_for_next_layer = vec![-1i8; max_layer_id + 2];
        for (slot, &lid) in target_layer_ids.iter().enumerate() {
            tap_slot_for_layer[lid] = slot as i8;
            tap_slot_for_next_layer[lid + 1] = slot as i8;
        }

        let df_local_q = (meta.num_attention_heads / tp_size).max(1) as i32;
        let df_local_kv = (meta.num_key_value_heads / tp_size).max(1) as i32;
        let df_inter_local = (meta.intermediate_size / tp_size).max(1) as i32;
        if df_hidden % meta.conv_group_size != 0 {
            bail!(
                "DFlash2 hidden_size ({df_hidden}) not divisible by conv_group_size ({})",
                meta.conv_group_size
            );
        }
        let df_conv_num_groups = df_hidden / meta.conv_group_size;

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
                q_norm_w: DevicePtr::from_raw(
                    arena.get(&format!("{p}.self_attn.q_norm.weight"))?.1,
                ),
                k_norm_w: DevicePtr::from_raw(
                    arena.get(&format!("{p}.self_attn.k_norm.weight"))?.1,
                ),
                attn_conv_base: DevicePtr::from_raw(
                    arena.get(&format!("{p}.attention_conv.base_kernel"))?.1,
                ),
                attn_conv_proj,
                mlp_conv_base: DevicePtr::from_raw(
                    arena.get(&format!("{p}.mlp_conv.base_kernel"))?.1,
                ),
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
                m8_gate_up,
                m8_down,
            });
        }

        let rope_theta = meta.rope_theta.unwrap_or(host.rope_theta);
        let df_cos_sin = sess.alloc_buffer(host.max_pos * (df_head_dim as usize) * 4)?;
        ops_attn::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&df_cos_sin),
            host.max_pos as i32,
            df_head_dim,
            rope_theta,
            1.0,
            stream,
        )?;

        let (df_kv_bytes, df_scale_off, df_scale_bytes) = df_kv_buffer_layout(
            host.total_kv_blocks,
            host.block_size as usize,
            df_local_kv as usize,
            df_head_dim as usize,
            host.kv_codec,
        );
        let mut df_k_caches = Vec::with_capacity(df_num_layers);
        let mut df_v_caches = Vec::with_capacity(df_num_layers);
        for _ in 0..df_num_layers {
            df_k_caches.push(sess.alloc_zeroed(df_kv_bytes, stream)?);
            df_v_caches.push(sess.alloc_zeroed(df_kv_bytes, stream)?);
        }

        let mut d_aux_taps = Vec::with_capacity(target_layer_ids.len());
        for _ in 0..target_layer_ids.len() {
            d_aux_taps.push(sess.alloc_buffer(host.max_step_tokens * (df_hidden as usize) * 2)?);
        }
        let d_aux_cat = sess.alloc_buffer(
            host.max_step_tokens * target_layer_ids.len() * (df_hidden as usize) * 2,
        )?;
        let d_ctx_hidden = sess.alloc_buffer(host.max_step_tokens * (df_hidden as usize) * 2)?;

        let k1 = df_steps.max(SPEC_VERIFY_K_CEIL) + 1;
        let max_df_toks = df_max_batch * k1;
        let df_q_dim = (df_local_q * df_head_dim) as usize;
        let df_kv_dim = (df_local_kv * df_head_dim) as usize;
        let df_conv_delta_cols = (2 * meta.conv_taps * df_conv_num_groups) as usize;
        let gdn_rbuf_nmax = host.max_batch.max(df_max_batch).max(1);

        let meta_slot_elems = max_df_toks
            .max(df_max_batch + 1)
            .max(gdn_rbuf_nmax)
            .max(64)
            .next_multiple_of(64);
        let mut h_df_meta_slab = PinnedBuf::filled(5 * meta_slot_elems, 0i32)?;
        for i in 0..df_max_batch {
            h_df_meta_slab[3 * meta_slot_elems + i] = 1;
        }
        let mut h_ver_meta_slab = PinnedBuf::filled(13 * meta_slot_elems, 0i32)?;
        for i in 0..df_max_batch {
            h_ver_meta_slab[3 * meta_slot_elems + i] = 1;
            h_ver_meta_slab[7 * meta_slot_elems + i] = host.dummy_gdn_slot;
            h_ver_meta_slab[8 * meta_slot_elems + i] = host.phys_dummy_gdn_slot;
            h_ver_meta_slab[10 * meta_slot_elems + i] = -1;
        }
        for i in 0..max_df_toks {
            h_ver_meta_slab[11 * meta_slot_elems + i] = host.dummy_gdn_slot;
        }

        // Generalized fused all-layer context KV QPN8 GEMM for any `df_hidden % 128 == 0`
        // (covers both Qwen4 `H=2048` and Qwen3.8-27B `H=5120`!) when `kv_codec == FP16`.
        let total_ctx_kv_n = df_num_layers * 2 * df_kv_dim;
        let m8_all_ctx_kv = if host.kv_codec == KvCodecKind::Fp16
            && df_head_dim == 128
            && (df_hidden % 128) == 0
            && total_ctx_kv_n.is_multiple_of(32)
        {
            pack_all_ctx_kv_qpn8(sess, &df_layers, df_kv_dim, df_hidden, stream)?
        } else {
            None
        };
        let d_ctx_kv_all = sess.alloc_buffer(if m8_all_ctx_kv.is_some() {
            max_df_toks * total_ctx_kv_n * 2
        } else {
            0
        })?;

        if host.rank == 0 {
            info!(
                df_layers = df_num_layers,
                df_hidden,
                df_steps,
                df_max_batch,
                is_causal = meta.is_causal,
                sliding_window = meta.sliding_window,
                kv_codec = host.kv_codec.as_str(),
                df_kv_bytes,
                df_scale_bytes,
                fused_ctx_kv = m8_all_ctx_kv.is_some(),
                target_layers = ?target_layer_ids,
                mask_token_id,
                "initialized shared DFlash2 parallel-block speculative engine"
            );
        }

        let bt_cap = df_max_batch * host.max_blocks_per_seq_cap.max(1);
        let kv_codec = host.kv_codec.to_ffi();
        let max_step_tokens = host.max_step_tokens;
        let dummy_kv_block = host.dummy_kv_block;
        let shared = Arc::new(DFlash2Shared {
            host,
            kv_codec,
            steps: df_steps,
            max_batch: df_max_batch,
            max_df_toks,
            num_layers: df_num_layers,
            hidden_size: df_hidden,
            inter_local: df_inter_local,
            local_q_heads: df_local_q,
            local_kv_heads: df_local_kv,
            head_dim: df_head_dim,
            mask_token_id,
            conv_taps: meta.conv_taps,
            conv_group_size: meta.conv_group_size,
            conv_num_groups: df_conv_num_groups,
            sliding_window: meta.sliding_window,
            is_causal: meta.is_causal,
            target_layer_ids,
            tap_slot_for_layer,
            tap_slot_for_next_layer,
            fc,
            m8_fc,
            hidden_norm: DevicePtr::from_raw(hidden_norm),
            final_norm: DevicePtr::from_raw(df_final_norm),
            layers: df_layers,
            cos_sin_cache: df_cos_sin,
            k_caches: df_k_caches,
            v_caches: df_v_caches,
            df_kv_bytes,
            df_scale_off,
            m8_all_ctx_kv,
        });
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
        let candidate_selector =
            if shared.host.draft_head_mode == super::DFlash2DraftHeadMode::QpnOrCertify {
                crate::blocks::SpecCandidateSelector::try_load(
                    sess,
                    arena,
                    shared.host.rank,
                    tp_size,
                    shared.host.vocab_size,
                    df_hidden,
                    df_max_batch,
                    df_steps,
                    crate::blocks::DEFAULT_SELECTOR_TOP_K,
                    stream,
                )?
            } else {
                None
            };
        ops_mem::stream_sync(stream)?;
        Ok(Self {
            shared,
            d_aux_taps,
            d_aux_cat,
            d_ctx_hidden,
            d_ctx_kv_all,
            meta_slot_elems,
            d_df_meta_slab: sess.alloc_zeroed(5 * meta_slot_elems * 4, stream)?,
            h_df_meta_slab,
            d_ver_meta_slab: sess.alloc_zeroed(13 * meta_slot_elems * 4, stream)?,
            h_ver_meta_slab,
            ver_meta_safe_ev: Event::new(sess, false)?,
            ver_meta_h2d_done_ev: Event::new(sess, false)?,
            df_meta_h2d_done_ev: Event::new(sess, false)?,
            draft_ids_ready_ev: Event::new(sess, false)?,
            d_draft_residual: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 4)?,
            d_draft_embed_fp16: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
            d_draft_row_scales: sess.alloc_zeroed(max_df_toks * 4, stream)?,
            d_draft_hidden: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
            d_draft_conv_delta: sess.alloc_buffer(max_df_toks * df_conv_delta_cols * 2)?,
            d_draft_conv_out: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
            d_draft_q: sess.alloc_buffer(max_df_toks * df_q_dim * 2)?,
            d_draft_k: sess.alloc_buffer(max_step_tokens * df_kv_dim * 2)?,
            d_draft_v: sess.alloc_buffer(max_step_tokens * df_kv_dim * 2)?,
            d_draft_attn_out: sess.alloc_buffer(max_df_toks * df_q_dim * 2)?,
            d_draft_gate_up: sess.alloc_buffer(max_df_toks * 2 * (df_inter_local as usize) * 2)?,
            d_draft_mlp_mid: sess.alloc_buffer(max_df_toks * (df_inter_local as usize) * 2)?,
            d_draft_mask_hidden: sess
                .alloc_buffer(df_max_batch * df_steps * (df_hidden as usize) * 2)?,
            d_draft_mask_row_ids,
            draft_mask_stride,
            d_draft_out_ids: sess.alloc_zeroed(df_max_batch * df_steps * 4, stream)?,
            d_verify_out_ids: sess.alloc_zeroed(df_max_batch * k1 * 4, stream)?,
            h_ver_block_table: PinnedBuf::filled(bt_cap, dummy_kv_block)?,
            last_uploaded_bt: vec![0i32; bt_cap],
            last_uploaded_bt_row_lens: vec![0usize; df_max_batch],
            last_uploaded_bt_stride: 0,
            scratch_row_active_lens: vec![1usize; df_max_batch.max(64)],
            h_draft_ids: PinnedBuf::filled(df_max_batch * df_steps.max(SPEC_VERIFY_K_CEIL), 0i32)?,
            h_verify_ids: PinnedBuf::filled(df_max_batch * k1, 0i32)?,
            verify_ids_done: Event::new(sess, false)?,
            sync_launched_in_round: false,
            prev_round_synced_async: false,
            draft_d2h_pending: false,
            last_verify_eff_b: 0,
            last_verify_k: df_steps,
            spec_timer: crate::blocks::SpecGpuTimer::default(),
            candidate_selector,
        })
    }
}

fn pack_all_ctx_kv_qpn8(
    sess: &Session,
    layers: &[DFlash2LayerWeights],
    df_kv_dim: usize,
    df_hidden: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    let mut kv_ptrs = Vec::with_capacity(layers.len() * 2);
    for l in layers {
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
            && *kn as usize == df_kv_dim
            && *vn as usize == df_kv_dim
            && *kk == df_hidden
            && *vk == df_hidden
        {
            kv_ptrs.push(*kw);
            kv_ptrs.push(*vw);
        } else {
            return Ok(None);
        }
    }
    let total_n = (kv_ptrs.len() * df_kv_dim) as i32;
    let chunk_bytes = df_kv_dim * (df_hidden as usize) * 2;
    let tmp = sess.alloc_buffer(kv_ptrs.len() * chunk_bytes)?;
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
    Ok(packed)
}

pub fn pack_m8_concat(
    sess: &Session,
    slices: &[(DevicePtr, i32)],
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if slices.is_empty() || slices.len() > 5 || k <= 0 || (k % 128) != 0 {
        return Ok(None);
    }
    let total_n: i32 = slices.iter().map(|&(_, n)| n).sum();
    if total_n <= 0 || (total_n % 32) != 0 {
        return Ok(None);
    }
    let count = slices.len();
    let mut srcs = [DevicePtr::null(); 5];
    let mut ns = [0i32; 5];
    for (i, &(p, n)) in slices.iter().enumerate() {
        srcs[i] = p;
        ns[i] = n;
    }
    let codes = sess.alloc_buffer((total_n as usize) * (k as usize))?;
    let scales_f16 = sess.alloc_buffer(((k / 128) as usize) * (total_n as usize) * 2)?;
    ops_linear::int8_qpn8_quant_pack_fp16(
        &srcs[..count],
        &ns[..count],
        DeviceMutPtr::from_buf(&codes),
        DeviceMutPtr::from_buf(&scales_f16),
        k,
        stream,
    )?;
    Ok(Some(PackedM8Weight {
        codes,
        scales_f16,
        n: total_n,
        k,
    }))
}

pub fn pack_m8_single(
    sess: &Session,
    w: &LinearWeight,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        pack_m8_concat(sess, &[(weight, n)], k, stream)
    } else {
        Ok(None)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_m8_or_fast(
    w: &LinearWeight,
    packed: Option<&PackedM8Weight>,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if m > 0
        && let Some(pw) = packed
        && (m <= 40 || (m <= 128 && pw.n >= 4096))
    {
        let outs = [c];
        let ns = [pw.n];
        ops_linear::gemm_int8_qpn8_sm70(
            &OnecatGemmInt8Qpn8Desc {
                a: a.as_ptr(),
                codes: pw.codes.as_ptr(),
                scales_f16: pw.scales_f16.as_ptr(),
                outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
                n_list: ns.as_ptr(),
                num_outs: ns.len() as i32,
                ba_weight: ptr::null(),
                b_out: ptr::null_mut(),
                a_out: ptr::null_mut(),
                ba_n: 0,
                m,
                k: pw.k,
                alpha,
            },
            stream,
        )?;
        return Ok(());
    }
    linear_forward_fast(w, sess, a, c, m, alpha, ws_ptr, ws_bytes, stream)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_fast(
    w: &LinearWeight,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        if m > 0 && m <= 8 && (n % 8) == 0 && (k % 64) == 0 {
            ops_linear::gemm_fp16_hmma_sm70(
                sess,
                &OnecatGemmFp16HmmaDesc {
                    a: a.as_ptr(),
                    b: weight.as_ptr(),
                    c: c.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    m,
                    n,
                    k,
                    alpha,
                },
                stream,
            )?;
            return Ok(());
        }
        if alpha != 1.0 {
            let desc = OnecatGemmFp16Desc {
                a: a.as_ptr(),
                b: weight.as_ptr(),
                bias: ptr::null(),
                c: c.as_mut_ptr(),
                m,
                n,
                k,
                alpha,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &desc, stream)?;
            return Ok(());
        }
    }
    w.forward(
        sess,
        a.as_ptr(),
        c.as_mut_ptr(),
        m,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )
}
