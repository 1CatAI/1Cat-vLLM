// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & Inkling-2-Mini helper weight resolvers (SConv, AttnRes, Loop, RelAttn).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use onecat_plan::{LayerKind, ModelConfig};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::{
    f16_to_f32, get_tensor_any, get_tensor_opt_any, resolve_linear, resolve_linear_opt,
};

use super::types::{
    AttnResBlend, AttnResStackWeights, Inkling2Meta, LoopConfig, LoopControllerWeights,
    RelAttnWeights, SConvOpKind, SConvOpWeights,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_sconv_op_opt(
    arena: &WeightArena,
    prefixes: &[String],
    default_kernel: i32,
    apply_silu: bool,
    is_residual_scaled: bool,
    num_heads: i32,
    head_dim: i32,
    num_passes: usize,
    sconv_specs: &mut Vec<(i32, i32)>,
) -> Result<Option<SConvOpWeights>> {
    let passes = num_passes.max(1);
    for p in prefixes {
        if let Some((sw_meta, sw_ptr)) = arena.get_opt(&format!("{p}.static_w")) {
            if sw_meta.shape.len() < 2 {
                bail!(
                    "dynamic SConv '{p}.static_w' invalid shape {:?}",
                    sw_meta.shape
                );
            }
            let kernel_size = sw_meta.shape[0] as i32;
            let channels = sw_meta.shape[1..].iter().copied().product::<i64>() as i32;
            let weight_proj = if let Some((w, _)) =
                resolve_linear_opt(arena, std::slice::from_ref(p), "weight_proj")
            {
                w
            } else if let Some((wm, wp)) = arena.get_opt(&format!("{p}.weight_proj")) {
                if wm.shape.len() != 2 {
                    bail!(
                        "dynamic SConv '{p}.weight_proj' invalid shape {:?}",
                        wm.shape
                    );
                }
                LinearWeight::Fp16 {
                    weight: DevicePtr::from_raw(wp),
                    n: wm.shape[0] as i32,
                    k: wm.shape[1] as i32,
                }
            } else {
                bail!("dynamic SConv '{p}' has static_w but missing weight_proj");
            };
            if channels <= 0 || kernel_size <= 0 || num_heads <= 0 || head_dim <= 0 {
                bail!(
                    "invalid dynamic SConv '{p}': C={channels}, W={kernel_size}, H={num_heads}, D={head_dim}"
                );
            }
            let mut state_indices = Vec::with_capacity(passes);
            for _ in 0..passes {
                state_indices.push(sconv_specs.len());
                sconv_specs.push((channels, kernel_size));
            }
            return Ok(Some(SConvOpWeights {
                kind: SConvOpKind::Dynamic {
                    static_w: DevicePtr::from_raw(sw_ptr),
                    weight_proj,
                    num_heads,
                    head_dim,
                },
                channels,
                kernel_size,
                apply_silu: false,
                is_residual_scaled: true,
                state_indices,
            }));
        }
        for (w_suf, b_suf) in [
            ("conv1d.weight", "conv1d.bias"),
            ("conv.weight", "conv.bias"),
            ("weight", "bias"),
        ] {
            let w_name = format!("{p}.{w_suf}");
            if let Some((meta, w_ptr)) = arena.get_opt(&w_name) {
                if meta.shape.is_empty() {
                    bail!("SConv weight '{w_name}' has empty shape");
                }
                let channels = meta.shape[0] as i32;
                let kernel_size = if meta.shape.len() >= 2 {
                    *meta.shape.last().unwrap_or(&(default_kernel as i64)) as i32
                } else {
                    default_kernel
                };
                if channels <= 0 || kernel_size <= 0 {
                    bail!("invalid SConv weight '{w_name}': channels={channels}, k={kernel_size}");
                }
                let bias = arena
                    .get_opt(&format!("{p}.{b_suf}"))
                    .map_or(DevicePtr::null(), |(_, ptr)| DevicePtr::from_raw(ptr));
                let mut state_indices = Vec::with_capacity(passes);
                for _ in 0..passes {
                    state_indices.push(sconv_specs.len());
                    sconv_specs.push((channels, kernel_size));
                }
                return Ok(Some(SConvOpWeights {
                    kind: SConvOpKind::Static {
                        weight: DevicePtr::from_raw(w_ptr),
                        bias,
                    },
                    channels,
                    kernel_size,
                    apply_silu,
                    is_residual_scaled,
                    state_indices,
                }));
            }
        }
    }
    Ok(None)
}

pub(super) fn resolve_attn_res_opt<S1: AsRef<str>, S2: AsRef<str>>(
    arena: &WeightArena,
    proj_prefixes: &[S1],
    vec_names: &[S2],
    hidden_size: i32,
) -> Result<Option<AttnResBlend>> {
    for p in proj_prefixes {
        let ps = p.as_ref();
        if let Some(w) = LinearWeight::resolve_opt(arena, ps) {
            if w.out_features() != hidden_size || w.in_features() != hidden_size {
                bail!(
                    "AttnRes proj '{ps}' expected [{hidden_size}, {hidden_size}], got [{}, {}]",
                    w.out_features(),
                    w.in_features()
                );
            }
            return Ok(Some(AttnResBlend::GateProj(w)));
        }
    }
    for name in vec_names {
        let ns = name.as_ref();
        if let Some((meta, ptr)) = arena.get_opt(ns) {
            let elems: i64 = meta.shape.iter().copied().product();
            if elems != hidden_size as i64 {
                bail!(
                    "AttnRes vec '{ns}' expected {hidden_size} elems, got {:?}",
                    meta.shape
                );
            }
            return Ok(Some(AttnResBlend::StaticVec(DevicePtr::from_raw(ptr))));
        }
    }
    Ok(None)
}

fn resolve_query_fp32<S: AsRef<str>>(
    sess: &Session,
    arena: &WeightArena,
    names: &[S],
    hidden_size: i32,
    owned: &mut Vec<DeviceBuffer>,
    stream: OnecatStream,
) -> Result<(DevicePtr, i32)> {
    for name in names {
        let ns = name.as_ref();
        if let Some((meta, ptr)) = arena.get_opt(ns) {
            let elems: usize = meta.shape.iter().copied().product::<i64>().max(0) as usize;
            let num_q = (elems / (hidden_size as usize).max(1)).max(1) as i32;
            if meta.dtype == OnecatDtype::ONECAT_DTYPE_FP32 {
                return Ok((DevicePtr::from_raw(ptr), num_q));
            }
            let scale = (hidden_size as f64).powf(-0.5) as f32;
            let raw_f16 = ops_mem::read_device_vec::<u16>(DevicePtr::from_raw(ptr), elems, stream)?;
            let scaled: Vec<f32> = raw_f16.into_iter().map(|v| f16_to_f32(v) * scale).collect();
            let buf = sess.alloc_buffer(elems * 4)?;
            buf.copy_from_host_slice(&scaled, stream)?;
            let dptr = DevicePtr::from_buf(&buf);
            owned.push(buf);
            return Ok((dptr, num_q));
        }
    }
    let tried: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
    bail!(
        "missing required AttnRes query (tried: {})",
        tried.join(", ")
    )
}

pub(super) fn resolve_attn_res_stack(
    sess: &Session,
    arena: &WeightArena,
    num_layers: usize,
    hidden_size: i32,
    meta: &Inkling2Meta,
    stream: OnecatStream,
) -> Result<Option<AttnResStackWeights>> {
    let oq_names = [
        "attn_res.output_query",
        "model.attn_res.output_query",
        "model.llm.attn_res.output_query",
    ];
    if get_tensor_opt_any(arena, &oq_names).is_null() {
        return Ok(None);
    }
    let mut owned = Vec::new();
    let (output_query, _) =
        resolve_query_fp32(sess, arena, &oq_names, hidden_size, &mut owned, stream)?;
    let mut attn_queries = Vec::with_capacity(num_layers.saturating_sub(1));
    let mut attn_query_counts = Vec::with_capacity(num_layers.saturating_sub(1));
    for i in 0..num_layers.saturating_sub(1) {
        let (ptr, cnt) = resolve_query_fp32(
            sess,
            arena,
            &[
                format!("attn_res.attn_queries.{i}"),
                format!("model.attn_res.attn_queries.{i}"),
                format!("model.llm.attn_res.attn_queries.{i}"),
            ],
            hidden_size,
            &mut owned,
            stream,
        )?;
        attn_queries.push(ptr);
        attn_query_counts.push(cnt);
    }
    let mut mlp_queries = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let (ptr, _) = resolve_query_fp32(
            sess,
            arena,
            &[
                format!("attn_res.mlp_queries.{i}"),
                format!("model.attn_res.mlp_queries.{i}"),
                format!("model.llm.attn_res.mlp_queries.{i}"),
            ],
            hidden_size,
            &mut owned,
            stream,
        )?;
        mlp_queries.push(ptr);
    }
    Ok(Some(AttnResStackWeights {
        attn_queries,
        attn_query_counts,
        mlp_queries,
        output_query,
        _owned_f32_queries: owned,
        block_size: meta.n_layers_per_attn_res_block.max(1).min(num_layers),
        normalize_values: meta.attn_res_normalize_values,
    }))
}

pub(super) fn resolve_loop_config(
    arena: &WeightArena,
    num_layers: usize,
    meta: &Inkling2Meta,
) -> Result<Option<LoopConfig>> {
    if !meta.has_loop() {
        return Ok(None);
    }
    let core_start = meta.loop_core_start.min(num_layers);
    let core_end = meta.loop_core_end.min(num_layers);
    if core_end <= core_start {
        return Ok(None);
    }
    let message_queries = get_tensor_opt_any(arena, &["loop.message_queries"]);
    if message_queries.is_null() {
        bail!(
            "Inkling2 loop_config active ({core_start}..{core_end} x {}) but 'loop.message_queries' missing in .1cw — please repack with updated onecat pack",
            meta.loop_num_passes
        );
    }
    let mut controllers = Vec::with_capacity(core_end - core_start);
    for i in core_start..core_end {
        let down_weight = get_tensor_any(
            arena,
            &[
                format!("layers.{i}.controllers.down_weight"),
                format!("model.layers.{i}.controllers.down_weight"),
            ],
        )?;
        let gain_forget_weight = get_tensor_any(
            arena,
            &[
                format!("layers.{i}.controllers.gain_forget_weight"),
                format!("model.layers.{i}.controllers.gain_forget_weight"),
            ],
        )?;
        controllers.push(LoopControllerWeights {
            down_weight,
            gain_forget_weight,
        });
    }
    Ok(Some(LoopConfig {
        core_start,
        core_end,
        num_passes: meta.loop_num_passes,
        gate_rank: meta.loop_gate_rank,
        message_queries,
        controllers,
    }))
}

fn lookup_scale_with_layout(
    arena: &WeightArena,
    names: &[String],
    local_q_heads: i32,
) -> (DevicePtr, bool) {
    for n in names {
        if let Some((meta, ptr)) = arena.get_opt(n) {
            let elems: i64 = meta.shape.iter().copied().product();
            return (DevicePtr::from_raw(ptr), elems == local_q_heads as i64);
        }
    }
    (DevicePtr::null(), false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_rel_attn_layer(
    sess: &Session,
    arena: &WeightArena,
    model_cfg: &ModelConfig,
    meta: &Inkling2Meta,
    i: usize,
    hidden_size: i32,
    local_q_heads: i32,
    local_kv_heads: i32,
    head_dim: i32,
    default_kernel: i32,
    layer_passes: usize,
    attn_p: &[String],
    q_in_norm: DevicePtr,
    k_in_norm: DevicePtr,
    v_in_norm: DevicePtr,
    in_norm: DevicePtr,
    has_sep_norms: bool,
    kv_layer_indices: Vec<usize>,
    sconv_specs: &mut Vec<(i32, i32)>,
    max_sconv_channels: &mut usize,
    has_dynamic_sconv: &mut bool,
    stream: OnecatStream,
) -> Result<RelAttnWeights> {
    let (wq_du, _) = resolve_linear(arena, attn_p, "wq_du")?;
    let (wk_dv, _) = resolve_linear(arena, attn_p, "wk_dv")?;
    let (wv_dv, _) = resolve_linear(arena, attn_p, "wv_dv")?;
    let (wo_ud, wo_bias) = resolve_linear(arena, attn_p, "wo_ud")?;
    let wr_du = resolve_linear_opt(arena, attn_p, "wr_du").map(|(w, _)| w);
    let gate_attn = resolve_linear_opt(arena, attn_p, "gate_attn").map(|(w, _)| w);
    let attn_sink_proj = resolve_linear_opt(arena, attn_p, "attn_sink_proj").map(|(w, _)| w);
    let (q_scale, q_scale_per_head_only) = lookup_scale_with_layout(
        arena,
        &[
            format!("layers.{i}.attn.q_scale"),
            format!("model.layers.{i}.attn.q_scale"),
            format!("layers.{i}.attn.q_l2_clip.scale"),
        ],
        local_q_heads,
    );
    let (r_scale, r_scale_per_head_only) = lookup_scale_with_layout(
        arena,
        &[
            format!("layers.{i}.attn.r_scale"),
            format!("model.layers.{i}.attn.r_scale"),
            format!("layers.{i}.attn.rel_l2_clip.scale"),
        ],
        local_q_heads,
    );
    let rel_logits_proj = get_tensor_opt_any(
        arena,
        &[
            format!("layers.{i}.attn.rel_logits_proj"),
            format!("model.layers.{i}.attn.rel_logits_proj"),
            format!("layers.{i}.attn.rel_logits_proj.proj"),
        ],
    );
    let k_sconv = resolve_sconv_op_opt(
        arena,
        &[
            format!("layers.{i}.attn.k_sconv"),
            format!("model.layers.{i}.attn.k_sconv"),
        ],
        default_kernel,
        false,
        true,
        local_kv_heads,
        head_dim,
        layer_passes,
        sconv_specs,
    )?;
    let v_sconv = resolve_sconv_op_opt(
        arena,
        &[
            format!("layers.{i}.attn.v_sconv"),
            format!("model.layers.{i}.attn.v_sconv"),
        ],
        default_kernel,
        false,
        true,
        local_kv_heads,
        head_dim,
        layer_passes,
        sconv_specs,
    )?;
    let attn_sconv = resolve_sconv_op_opt(
        arena,
        &[
            format!("layers.{i}.attn_sconv"),
            format!("model.layers.{i}.attn_sconv"),
        ],
        default_kernel,
        false,
        true,
        0,
        0,
        layer_passes,
        sconv_specs,
    )?;
    for sc in [k_sconv.as_ref(), v_sconv.as_ref()].into_iter().flatten() {
        *max_sconv_channels = (*max_sconv_channels).max(sc.channels as usize);
        if matches!(sc.kind, SConvOpKind::Dynamic { .. }) {
            *has_dynamic_sconv = true;
        }
    }
    if let Some(ref sc) = attn_sconv {
        if sc.channels != hidden_size {
            bail!(
                "Inkling2 layer {i} attn_sconv channels {} != hidden_size {hidden_size}",
                sc.channels
            );
        }
        *max_sconv_channels = (*max_sconv_channels).max(sc.channels as usize);
    }

    let attn_norm_stacked = if has_sep_norms {
        let row_bytes = (hidden_size as usize) * 2;
        let buf = sess.alloc_buffer(3 * row_bytes)?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&buf, 0),
            q_in_norm,
            row_bytes,
            stream,
        )?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&buf, row_bytes),
            k_in_norm,
            row_bytes,
            stream,
        )?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&buf, 2 * row_bytes),
            v_in_norm,
            row_bytes,
            stream,
        )?;
        buf
    } else {
        sess.alloc_buffer(0)?
    };

    let is_local = if meta.has_local_layer_ids {
        ((meta.local_layer_mask >> (i as u64)) & 1) != 0
    } else if has_sep_norms {
        false
    } else {
        model_cfg.layer_types.get(i).copied() != Some(LayerKind::FullAttention)
            && meta.sliding_window > 0
    };
    let sliding_window = if is_local { meta.sliding_window } else { 0 };
    Ok(RelAttnWeights {
        q_norm_in: if has_sep_norms { q_in_norm } else { in_norm },
        k_norm_in: if has_sep_norms { k_in_norm } else { in_norm },
        v_norm_in: if has_sep_norms { v_in_norm } else { in_norm },
        has_separate_qkv_norms: has_sep_norms,
        attn_norm_stacked,
        wq_du,
        wr_du,
        gate_attn,
        attn_sink_proj,
        wk_dv,
        wv_dv,
        wo_ud,
        wo_bias,
        q_scale,
        r_scale,
        q_scale_per_head_only,
        r_scale_per_head_only,
        rel_logits_proj,
        k_sconv,
        v_sconv,
        attn_sconv,
        d_rel: meta.d_rel,
        rel_extent: meta.rel_extent,
        sliding_window,
        is_local,
        kv_layer_indices,
    })
}
