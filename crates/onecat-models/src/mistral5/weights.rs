// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) GPU weight loader, projection fusion & QPN prepacking.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::sync::OnceLock;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeNvfp4PrepackDesc, OnecatQuantLayout, OnecatStream, Session,
};
use onecat_plan::{ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_weights::{LoadedTensor, WeightArena};
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{LmHeadWeight, VocabParallelEmbed, resolve_max_batch};

use super::m8_pack::pack_mistral5_static_m8;
use super::types::{
    Mistral5BlockSpec, Mistral5BlockWeights, Mistral5DenseFfnWeights, Mistral5DsaIndexerWeights,
    Mistral5DsaWeights, Mistral5FfnWeights, Mistral5GdpWeights, Mistral5LatentMoEWeights,
    Mistral5MixerWeights, Mistral5MtpWeights, Mistral5Weights, WideResLogits,
};

const MXFP4_PREPACK_WS_MIN_BYTES: usize = 64 * 1024 * 1024;

/// Single reusable temporary GPU scratch buffer for load-time MXFP4/NVFP4 QPN prepacking;
/// synced and dropped before returning from `load_mistral5_weights` (zero permanent VRAM cost).
struct PrepackScratch {
    buf: Option<DeviceBuffer>,
}

impl PrepackScratch {
    fn ensure(
        &mut self,
        sess: &Session,
        min_bytes: usize,
        stream: OnecatStream,
    ) -> Result<&DeviceBuffer> {
        if self.buf.as_ref().is_none_or(|b| b.len() < min_bytes) {
            if self.buf.is_some() {
                ops_mem::stream_sync(stream)?;
            }
            self.buf = Some(sess.alloc_buffer(min_bytes)?);
        }
        self.buf
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Mistral5 QPN prepack workspace unavailable"))
    }
}

fn req_ptr<'a>(arena: &'a WeightArena, key: &str) -> Result<(&'a LoadedTensor, DevicePtr)> {
    let (meta, raw) = arena.get(key)?;
    Ok((meta, DevicePtr::from_raw(raw)))
}

fn opt_ptr(arena: &WeightArena, key: &str) -> DevicePtr {
    arena
        .get_opt(key)
        .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p))
}

fn req_first_ptr<'a>(
    arena: &'a WeightArena,
    keys: &[&str],
    label: &str,
) -> Result<(&'a LoadedTensor, DevicePtr)> {
    for &key in keys {
        if let Some((m, p)) = arena.get_opt(key) {
            return Ok((m, DevicePtr::from_raw(p)));
        }
    }
    bail!("Mistral5 missing {label}: tried {keys:?}")
}

fn req_fp32_ptr(arena: &WeightArena, key: &str) -> Result<DevicePtr> {
    let (meta, ptr) = req_ptr(arena, key)?;
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP32 {
        bail!("Mistral5 '{key}' expected FP32, got {:?}", meta.dtype);
    }
    Ok(ptr)
}

fn opt_fp32_ptr(arena: &WeightArena, key: &str) -> Result<DevicePtr> {
    if arena.has(key) {
        req_fp32_ptr(arena, key)
    } else {
        Ok(DevicePtr::null())
    }
}

fn fp16_rows_cols(meta: &LoadedTensor, key: &str) -> Result<(usize, usize)> {
    if meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!(
            "Mistral5 '{key}' expected FP16 for concat, got {:?}",
            meta.dtype
        );
    }
    match meta.shape.as_slice() {
        [r, c] | [r, 1, c] if *r > 0 && *c > 0 => Ok((*r as usize, *c as usize)),
        other => bail!("Mistral5 '{key}' expected 2D/[R,1,C] shape, got {other:?}"),
    }
}

/// Concatenates FP16 matrices `[R_i, C]` along the row dimension on GPU once at load,
/// optionally zero-padding total rows up to a multiple of `pad_rows_to` (>= 1) so downstream
/// Volta HMMA884 decode kernels satisfy `(N & 31) == 0`.
fn gpu_concat_fp16_rows_padded(
    sess: &Session,
    arena: &WeightArena,
    keys: &[String],
    pad_rows_to: usize,
    label: &str,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let mut parts = Vec::with_capacity(keys.len());
    let mut expected_cols: Option<usize> = None;
    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    for key in keys {
        let (meta, ptr) = req_ptr(arena, key)?;
        let (rows, cols) = fp16_rows_cols(meta, key)?;
        if let Some(ec) = expected_cols
            && cols != ec
        {
            bail!("Mistral5 {label}: '{key}' cols={cols} != expected {ec}");
        }
        expected_cols = Some(cols);
        let nbytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: byte overflow for '{key}'"))?;
        if (meta.nbytes as usize) < nbytes {
            bail!(
                "Mistral5 {label}: '{key}' nbytes={} < {nbytes}",
                meta.nbytes
            );
        }
        parts.push((ptr, nbytes));
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: row overflow"))?;
        total_bytes = total_bytes
            .checked_add(nbytes)
            .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: total byte overflow"))?;
    }
    let cols = expected_cols.unwrap_or(0);
    let align = pad_rows_to.max(1);
    let padded_rows = total_rows.next_multiple_of(align);
    let alloc_bytes = padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 {label}: padded byte overflow"))?;
    let dst = if alloc_bytes > total_bytes {
        sess.alloc_zeroed(alloc_bytes, stream)?
    } else {
        sess.alloc_buffer(total_bytes)?
    };
    let mut off = 0usize;
    for (src, nbytes) in parts {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&dst, off),
            src,
            nbytes,
            stream,
        )?;
        off += nbytes;
    }
    Ok(dst)
}

/// Concatenates FP16 matrices `[R_i, C]` along the row dimension on GPU once at load.
fn gpu_concat_fp16_rows(
    sess: &Session,
    arena: &WeightArena,
    keys: &[String],
    label: &str,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    gpu_concat_fp16_rows_padded(sess, arena, keys, 1, label, stream)
}

fn load_wide_res_logits(
    arena: &WeightArena,
    prefix: &str,
    conn: &str,
    wide_streams: usize,
    read_fallback: Option<&str>,
) -> Result<WideResLogits> {
    let read_k = format!("{prefix}.{conn}.reader.read_logit");
    let write_k = format!("{prefix}.{conn}.writer.write_logit");
    let ret_k = format!("{prefix}.{conn}.writer.discount.retention_logit");
    if wide_streams <= 1 && !arena.has(&write_k) && !arena.has(&ret_k) {
        return Ok(WideResLogits {
            read: DevicePtr::null(),
            write: DevicePtr::null(),
            retention: DevicePtr::null(),
        });
    }
    let read = if arena.has(&read_k) {
        req_fp32_ptr(arena, &read_k)?
    } else if let Some(fb) = read_fallback
        && arena.has(fb)
    {
        req_fp32_ptr(arena, fb)?
    } else {
        req_fp32_ptr(arena, &read_k)?
    };
    Ok(WideResLogits {
        read,
        write: req_fp32_ptr(arena, &write_k)?,
        retention: req_fp32_ptr(arena, &ret_k)?,
    })
}

fn load_gdp_conv1d(
    sess: &Session,
    arena: &WeightArena,
    ap: &str,
    stream: OnecatStream,
) -> Result<(DeviceBuffer, DevicePtr)> {
    let w_keys = [
        format!("{ap}.q_conv1d.weight"),
        format!("{ap}.k_conv1d.weight"),
        format!("{ap}.v_conv1d.weight"),
    ];
    let b_keys = [
        format!("{ap}.q_conv1d.bias"),
        format!("{ap}.k_conv1d.bias"),
        format!("{ap}.v_conv1d.bias"),
    ];
    if !b_keys.iter().any(|k| arena.has(k)) {
        let w = gpu_concat_fp16_rows(sess, arena, &w_keys, "GDP conv1d_weight", stream)?;
        return Ok((w, DevicePtr::null()));
    }
    let mut parts = Vec::with_capacity(3);
    let mut kcols: Option<usize> = None;
    let (mut w_total, mut conv_dim) = (0usize, 0usize);
    for key in &w_keys {
        let (meta, ptr) = req_ptr(arena, key)?;
        let (rows, cols) = fp16_rows_cols(meta, key)?;
        if let Some(kc) = kcols
            && cols != kc
        {
            bail!("Mistral5 GDP conv1d '{key}' kernel={cols} != expected {kc}");
        }
        kcols = Some(cols);
        let nbytes = rows * cols * 2;
        parts.push((ptr, nbytes, rows));
        w_total += nbytes;
        conv_dim += rows;
    }
    // Pack optional fused FP16 bias in a 256B-aligned tail owned by `conv1d_weight`.
    let bias_off = w_total.next_multiple_of(256);
    let buf = sess.alloc_zeroed(bias_off + conv_dim * 2, stream)?;
    let (mut w_off, mut ch_off) = (0usize, 0usize);
    for (idx, (w_ptr, w_bytes, rows)) in parts.into_iter().enumerate() {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&buf, w_off),
            w_ptr,
            w_bytes,
            stream,
        )?;
        w_off += w_bytes;
        if let Some((bm, raw_b)) = arena.get_opt(&b_keys[idx]) {
            if bm.dtype != OnecatDtype::ONECAT_DTYPE_FP16 || (bm.nbytes as usize) < rows * 2 {
                bail!("Mistral5 invalid GDP conv1d bias '{}'", b_keys[idx]);
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&buf, bias_off + ch_off * 2),
                DevicePtr::from_raw(raw_b),
                rows * 2,
                stream,
            )?;
        }
        ch_off += rows;
    }
    let bias_ptr = DevicePtr::from_buf_offset(&buf, bias_off);
    Ok((buf, bias_ptr))
}

fn load_gdp_weights(
    sess: &Session,
    arena: &WeightArena,
    mp: &str,
    stream: OnecatStream,
) -> Result<Mistral5GdpWeights> {
    let ap = format!("{mp}.attention");
    let wqkv_gate = gpu_concat_fp16_rows_padded(
        sess,
        arena,
        &[
            format!("{ap}.wq.weight"),
            format!("{ap}.wk.weight"),
            format!("{ap}.wv.weight"),
            format!("{ap}.wo_gate.weight"),
            format!("{ap}.w_decay.weight"),
            format!("{ap}.w_beta.weight"),
        ],
        32,
        "GDP wqkv_gate_db",
        stream,
    )?;
    let (conv1d_weight, conv1d_bias) = load_gdp_conv1d(sess, arena, &ap, stream)?;
    Ok(Mistral5GdpWeights {
        wqkv_gate,
        wqkv_gate_m8: None,
        conv1d_weight,
        conv1d_bias,
        a_log: req_fp32_ptr(arena, &format!("{ap}.decay.A_log"))?,
        dt_bias: opt_fp32_ptr(arena, &format!("{ap}.decay.dt_bias"))?,
        o_norm: req_ptr(arena, &format!("{ap}.o_norm.weight"))?.1,
        o_proj: LinearWeight::resolve(arena, &format!("{ap}.wo"))?,
        o_proj_m8: None,
    })
}

fn load_dsa_weights(
    sess: &Session,
    arena: &WeightArena,
    ap: &str,
    stream: OnecatStream,
) -> Result<Mistral5DsaWeights> {
    let wqkv = gpu_concat_fp16_rows(
        sess,
        arena,
        &[
            format!("{ap}.wq.weight"),
            format!("{ap}.wk.weight"),
            format!("{ap}.wv.weight"),
        ],
        "DSA wqkv",
        stream,
    )?;
    let ip = format!("{ap}.indexer");
    let wk_weights_proj = gpu_concat_fp16_rows(
        sess,
        arena,
        &[
            format!("{ip}.wk.weight"),
            format!("{ip}.weights_proj.weight"),
        ],
        "DSA indexer wk_weights_proj",
        stream,
    )?;
    Ok(Mistral5DsaWeights {
        wqkv,
        wqkv_idx_m8: None,
        o_proj: LinearWeight::resolve(arena, &format!("{ap}.wo"))?,
        o_proj_m8: None,
        indexer: Mistral5DsaIndexerWeights {
            q_input_norm_w: req_ptr(arena, &format!("{ip}.q_input_norm.weight"))?.1,
            q_input_norm_b: opt_ptr(arena, &format!("{ip}.q_input_norm.bias")),
            wq_b: LinearWeight::resolve(arena, &format!("{ip}.wq_b"))?,
            wq_b_m8: None,
            wk_weights_proj,
            k_norm_w: req_ptr(arena, &format!("{ip}.k_norm.weight"))?.1,
            k_norm_b: opt_ptr(arena, &format!("{ip}.k_norm.bias")),
        },
    })
}

fn prepack_mxfp4_in_place(
    sess: &Session,
    codes: DevicePtr,
    scales: DevicePtr,
    dims: (i32, i32, i32),
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let (num_experts, n_rows, k_cols) = dims;
    let gbytes = (num_experts as usize) * 4;
    let gscales_buf = sess.alloc_zeroed(gbytes, stream)?;
    let min_ws = ((n_rows as usize) * (k_cols as usize))
        .div_ceil(2)
        .next_multiple_of(256)
        + ((n_rows as usize) * (k_cols as usize))
            .div_ceil(32)
            .next_multiple_of(256)
        + gbytes.next_multiple_of(256);
    let ws = scratch.ensure(sess, min_ws.max(MXFP4_PREPACK_WS_MIN_BYTES), stream)?;
    ops_moe::moe_mxfp4_qpn_prepack(
        sess,
        &OnecatMoeMxfp4PrepackDesc {
            codes_inout: DeviceMutPtr::from_raw_u64(codes.as_u64()).as_mut_ptr(),
            scales_inout: DeviceMutPtr::from_raw_u64(scales.as_u64()).as_mut_ptr(),
            gscales_out: DeviceMutPtr::from_buf(&gscales_buf).as_typed_mut_ptr::<f32>(),
            workspace: ws.as_mut_ptr(),
            workspace_bytes: ws.len(),
            num_experts,
            n_rows,
            k_cols,
        },
        stream,
    )?;
    Ok(gscales_buf)
}

fn prepack_nvfp4_in_place(
    sess: &Session,
    codes: DevicePtr,
    scales: DevicePtr,
    bytes: (usize, usize),
    dims: (i32, i32, i32),
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<()> {
    let ((code_bytes, scale_bytes), (num_experts, n_rows, k_cols)) = (bytes, dims);
    let scale_off = code_bytes.next_multiple_of(256);
    let need_ws = scale_off
        .checked_add(scale_bytes)
        .ok_or_else(|| anyhow::anyhow!("Mistral5 NVFP4 prepack workspace overflow"))?;
    let ws = scratch.ensure(sess, need_ws, stream)?;
    ops_moe::moe_nvfp4_qpn_prepack(
        &OnecatMoeNvfp4PrepackDesc {
            raw_codes: codes.as_ptr(),
            raw_scales: scales.as_ptr(),
            dst_qcodes: ws.as_mut_ptr(),
            dst_qscales: DeviceMutPtr::from_buf_offset(ws, scale_off).as_mut_ptr(),
            num_experts,
            n_rows,
            k_cols,
            vec4_interleaved: false,
            is_w13: false,
        },
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(codes.as_u64()),
        DevicePtr::from_buf(ws),
        code_bytes,
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(scales.as_u64()),
        DevicePtr::from_buf_offset(ws, scale_off),
        scale_bytes,
        stream,
    )
}

fn load_latent_moe_weights(
    sess: &Session,
    arena: &WeightArena,
    prefix: &str,
    is_mtp: bool,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<Mistral5LatentMoEWeights> {
    let shortcut_read_logit = if is_mtp {
        DevicePtr::null()
    } else {
        opt_fp32_ptr(arena, &format!("{prefix}.shortcut_moe_reader.read_logit"))?
    };
    let (_, shortcut_norm) = req_first_ptr(
        arena,
        &[
            &format!("{prefix}.shortcut_moe_pre_norm.weight"),
            &format!("{prefix}.ffn_norm.weight"),
        ],
        &format!("{prefix} shortcut_norm"),
    )?;
    let (w1_m, w1_p) = req_ptr(arena, &format!("{prefix}.experts.w1.weight"))?;
    let (s1_m, s1_p) = req_ptr(arena, &format!("{prefix}.experts.w1.weight_scale"))?;
    let (w2_m, w2_p) = req_ptr(arena, &format!("{prefix}.experts.w2.weight"))?;
    let (s2_m, s2_p) = req_ptr(arena, &format!("{prefix}.experts.w2.weight_scale"))?;
    if w1_m.shape.len() != 3 || w2_m.shape.len() != 3 {
        bail!(
            "Mistral5 '{prefix}' routed experts expected 3D shapes, got w1={:?} w2={:?}",
            w1_m.shape,
            w2_m.shape
        );
    }
    let (e_cnt, inter_loc, latent) = (
        w1_m.shape[0] as i32,
        w1_m.shape[1] as i32,
        (w1_m.shape[2] * 2) as i32,
    );
    if e_cnt <= 0
        || inter_loc <= 0
        || latent <= 0
        || w2_m.shape[0] as i32 != e_cnt
        || w2_m.shape[1] as i32 != latent
        || (w2_m.shape[2] * 2) as i32 != inter_loc
    {
        bail!(
            "Mistral5 '{prefix}' expert shape mismatch: w1={:?} w2={:?}",
            w1_m.shape,
            w2_m.shape
        );
    }

    let gs1_k = format!("{prefix}.experts.w1.weight_scale_2");
    let gs2_k = format!("{prefix}.experts.w2.weight_scale_2");
    let is_nvfp4 = w1_m.dtype == OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1
        || s1_m.dtype == OnecatDtype::ONECAT_DTYPE_FP8_E4M3
        || arena.has(&gs1_k);

    let (w1_gscales, w2_gscales, scale_mode, owned_bufs) = if !is_nvfp4 {
        let (g1_b, g2_b) = (
            prepack_mxfp4_in_place(
                sess,
                w1_p,
                s1_p,
                (e_cnt, inter_loc, latent),
                scratch,
                stream,
            )?,
            prepack_mxfp4_in_place(
                sess,
                w2_p,
                s2_p,
                (e_cnt, latent, inter_loc),
                scratch,
                stream,
            )?,
        );
        let (g1, g2) = (DevicePtr::from_buf(&g1_b), DevicePtr::from_buf(&g2_b));
        (g1, g2, 0i32, vec![g1_b, g2_b])
    } else {
        if w1_m.layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 {
            let b1 = (w1_m.nbytes as usize, s1_m.nbytes as usize);
            let b2 = (w2_m.nbytes as usize, s2_m.nbytes as usize);
            for (cp, sp, bytes, dims) in [
                (w1_p, s1_p, b1, (e_cnt, inter_loc, latent)),
                (w2_p, s2_p, b2, (e_cnt, latent, inter_loc)),
            ] {
                prepack_nvfp4_in_place(sess, cp, sp, bytes, dims, scratch, stream)?;
            }
        }
        (
            opt_fp32_ptr(arena, &gs1_k)?,
            opt_fp32_ptr(arena, &gs2_k)?,
            1i32,
            Vec::new(),
        )
    };

    Ok(Mistral5LatentMoEWeights {
        shortcut_read_logit,
        shortcut_norm,
        gate_weight: req_ptr(arena, &format!("{prefix}.gate.weight"))?.1,
        gate_m8: None,
        router_biases: opt_fp32_ptr(arena, &format!("{prefix}.router_biases"))?,
        down_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_down_proj"))?,
        down_rep_cache: OnceLock::new(),
        routed_norm: req_ptr(arena, &format!("{prefix}.routed_expert_norm.weight"))?.1,
        up_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_up_proj"))?,
        up_proj_m8: None,
        shared_w1: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w1"))?,
        shared_w1_m8: None,
        shared_w2: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w2"))?,
        shared_w2_m8: None,
        shared_up_m8: None,
        w1_qcodes: w1_p,
        w1_qscales: s1_p,
        w1_gscales,
        w2_qcodes: w2_p,
        w2_qscales: s2_p,
        w2_gscales,
        scale_mode,
        _owned_bufs: owned_bufs,
    })
}

fn load_mtp_weights(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<Option<Mistral5MtpWeights>> {
    let enabled = plan.mtp_steps > 0 && plan.accel.spec.policy != SpecAccelPolicy::DFlash2Parallel;
    if !enabled
        || !arena.has("mtp.eh_proj.weight")
        || !arena.has("mtp.layers.0.attention.wq.weight")
    {
        return Ok(None);
    }
    let (_, ffn_norm) = req_first_ptr(
        arena,
        &[
            "mtp.layers.0.ffn_norm.weight",
            "mtp.layers.0.shortcut_moe_pre_norm.weight",
        ],
        "mtp.layers.0 ffn_norm",
    )?;
    Ok(Some(Mistral5MtpWeights {
        norm_e: req_ptr(arena, "mtp.norm_e.weight")?.1,
        norm_h: req_ptr(arena, "mtp.norm_h.weight")?.1,
        norm: req_ptr(arena, "mtp.norm.weight")?.1,
        eh_proj: LinearWeight::resolve(arena, "mtp.eh_proj")?,
        eh_proj_m8: None,
        attn_norm: req_ptr(arena, "mtp.layers.0.attention_norm.weight")?.1,
        dsa: load_dsa_weights(sess, arena, "mtp.layers.0.attention", stream)?,
        ffn_norm,
        moe: load_latent_moe_weights(sess, arena, "mtp.layers.0", true, scratch, stream)?,
    }))
}

pub(super) fn load_mistral5_weights(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    blocks: &[Mistral5BlockSpec],
    rank: usize,
    stream: OnecatStream,
) -> Result<Mistral5Weights> {
    let tp_size = plan.tp_size.max(1);
    let (vocab_size, hidden_size) = (model_cfg.vocab_size as i32, model_cfg.hidden_size as i32);
    let wide_streams = model_cfg.wide_residual_streams.max(1);

    let embed_key = [
        "embed_tokens.weight",
        "tok_embeddings.weight",
        "model.embed_tokens.weight",
    ]
    .into_iter()
    .find(|k| arena.has(k))
    .ok_or_else(|| anyhow::anyhow!("Mistral5 missing embedding table in WeightArena"))?;
    let mut embed = VocabParallelEmbed::resolve_from_arena(
        &arena,
        embed_key,
        vocab_size,
        hidden_size,
        rank,
        tp_size,
    )?;
    let mtp_cap = if plan.mtp_steps > 0 {
        plan.mtp_steps.clamp(1, 3)
    } else {
        0
    };
    let max_step_tokens = plan
        .prefill_chunk
        .max(resolve_max_batch(plan).saturating_mul(mtp_cap + 1))
        .max(512);
    embed.alloc_scratch(sess, max_step_tokens, stream)?;

    let wide_readout_logit = if wide_streams > 1 {
        req_fp32_ptr(&arena, "wide_residual_readout.read_logit")?
    } else {
        opt_fp32_ptr(&arena, "wide_residual_readout.read_logit")?
    };
    let (_, final_norm) =
        req_first_ptr(&arena, &["norm.weight", "model.norm.weight"], "final norm")?;

    let lm_linear = LinearWeight::resolve_opt(&arena, "lm_head")
        .or_else(|| LinearWeight::resolve_opt(&arena, "output"));
    let (lm_head_weight, vocab_local, vocab_offset, lm_head_sharded) = if let Some(lw) = lm_linear {
        let (vl, vo, sh) = VocabParallelEmbed::classify_shape(
            i64::from(lw.out_features()),
            vocab_size,
            rank,
            tp_size,
        )?;
        let w = match lw {
            LinearWeight::Fp16 { weight, .. } => LmHeadWeight::RawFp16(weight),
            other => LmHeadWeight::Linear(other),
        };
        (w, vl, vo, sh)
    } else if model_cfg.tie_word_embeddings {
        (
            LmHeadWeight::RawFp16(embed.weight_ptr()),
            embed.vocab_local(),
            embed.vocab_offset(),
            embed.is_sharded(),
        )
    } else {
        bail!("Mistral5 missing lm_head.weight / output.weight and tie_word_embeddings=false");
    };

    let mut scratch = PrepackScratch { buf: None };
    let mut loaded_blocks = Vec::with_capacity(blocks.len());
    let (mut gdp_n, mut dsa_n, mut dense_n, mut moe_n) = (0usize, 0usize, 0usize, 0usize);
    let mut scale_mode = -1i32;

    for &spec in blocks {
        let mp = format!("layers.{}", spec.mixer_sublayer);
        let attn_conn =
            load_wide_res_logits(&arena, &mp, "attention_connection", wide_streams, None)?;
        let (_, attn_norm) = req_ptr(&arena, &format!("{mp}.attention_norm.weight"))?;
        let mixer = if spec.is_gdp {
            gdp_n += 1;
            Mistral5MixerWeights::Gdp(load_gdp_weights(sess, &arena, &mp, stream)?)
        } else {
            dsa_n += 1;
            Mistral5MixerWeights::Dsa(load_dsa_weights(
                sess,
                &arena,
                &format!("{mp}.attention"),
                stream,
            )?)
        };

        let (ffn_conn, ffn_norm, ffn) = if let Some(ffn_sl) = spec.ffn_sublayer {
            let fp = format!("layers.{ffn_sl}");
            let sc_fb = format!("{fp}.shortcut_moe_reader.read_logit");
            let conn = load_wide_res_logits(
                &arena,
                &fp,
                "ffn_connection",
                wide_streams,
                spec.is_moe.then_some(sc_fb.as_str()),
            )?;
            if spec.is_moe {
                moe_n += 1;
                let (_, norm) = req_first_ptr(
                    &arena,
                    &[
                        &format!("{fp}.ffn_norm.weight"),
                        &format!("{fp}.shortcut_moe_pre_norm.weight"),
                    ],
                    &format!("{fp} ffn_norm"),
                )?;
                let moe = load_latent_moe_weights(sess, &arena, &fp, false, &mut scratch, stream)?;
                scale_mode = moe.scale_mode;
                (
                    Some(conn),
                    norm,
                    Mistral5FfnWeights::LatentMoE(Box::new(moe)),
                )
            } else {
                dense_n += 1;
                let (_, norm) = req_ptr(&arena, &format!("{fp}.ffn_norm.weight"))?;
                let w1 = LinearWeight::resolve(&arena, &format!("{fp}.ffn.ffn.w1"))
                    .or_else(|_| LinearWeight::resolve(&arena, &format!("{fp}.ffn.w1")))?;
                let w2 = LinearWeight::resolve(&arena, &format!("{fp}.ffn.ffn.w2"))
                    .or_else(|_| LinearWeight::resolve(&arena, &format!("{fp}.ffn.w2")))?;
                (
                    Some(conn),
                    norm,
                    Mistral5FfnWeights::Dense(Mistral5DenseFfnWeights {
                        w1,
                        w1_m8: None,
                        w2,
                        w2_m8: None,
                    }),
                )
            }
        } else {
            (None, DevicePtr::null(), Mistral5FfnWeights::None)
        };

        loaded_blocks.push(Mistral5BlockWeights {
            spec,
            attn_conn,
            attn_norm,
            mixer,
            ffn_conn,
            ffn_norm,
            ffn,
        });
    }

    let mtp = load_mtp_weights(sess, &arena, plan, &mut scratch, stream)?;
    ops_mem::stream_sync(stream)?;
    drop(scratch);

    if rank == 0 {
        let quant = match scale_mode {
            0 => "mxfp4_qpn",
            1 => "nvfp4_qpn2",
            _ => "none",
        };
        info!(
            blocks = loaded_blocks.len(),
            gdp = gdp_n,
            dsa = dsa_n,
            dense = dense_n,
            moe = moe_n,
            expert_quant = quant,
            embed_sharded = embed.is_sharded(),
            lm_head_sharded,
            has_mtp = mtp.is_some(),
            "loaded Mistral 5 (NemoChonk) GPU weights"
        );
    }

    let mut weights = Mistral5Weights {
        _arena: arena,
        embed,
        wide_readout_logit,
        final_norm,
        lm_head_weight,
        lm_head_m8: None,
        lm_head_sharded,
        vocab_local,
        vocab_offset,
        blocks: loaded_blocks,
        mtp,
    };
    pack_mistral5_static_m8(sess, &mut weights, model_cfg, tp_size, rank, stream)?;
    Ok(weights)
}
