// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust HuggingFace Safetensors GDN & Full-Attention QKV fusion
// matching `pack_1cw.py` and `onecat-models::qwen35_dense::weights` bit-for-bit.

use anyhow::{Context, Result, bail};

use crate::hf_fp8::{emit_fp8_gated_q, emit_fp8_gdn_qkv};
use crate::hf_linear::{
    LinearFmt, RankCtx, ShardMode, detect_linear_fmt, emit_fp16_tensor, emit_nvfp4_pair,
    emit_sharded_bias, emit_sharded_linear, load_rank_col_fp16, resolve_nvfp4_keys,
    slice_1d_bias_fp16, slice_2d_for_rank, slice_gdn_qkv_rows, slice_q_and_gate_2d,
};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{
    bytes_to_fp16, concat_rows, deinterleave_q_and_gate, rescale_fp8_e4m3_inplace,
};
use crate::source::WeightSource;

pub(crate) fn emit_gdn_qkv_sharded(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canonical_prefix: &str,
    key_dim: usize,
    val_dim: usize,
    ctx: RankCtx,
) -> Result<()> {
    let fmt = detect_linear_fmt(src, hf_prefix)?;
    match fmt {
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
            let k = resolve_nvfp4_keys(src, hf_prefix, fmt)?;
            let k_half = src
                .meta(&k.codes_key)
                .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{}'", k.codes_key))?
                .shape[1];
            let (c_r, n_loc, _) = slice_gdn_qkv_rows(src, &k.codes_key, key_dim, val_dim, ctx)?;
            let (s_r, _, _) = slice_gdn_qkv_rows(src, &k.scales_key, key_dim, val_dim, ctx)?;
            emit_nvfp4_pair(
                writer,
                canonical_prefix,
                c_r,
                s_r,
                [n_loc, k_half],
                k.eff_scale,
                ctx.prepack_qpn2,
            )
        }
        LinearFmt::Fp8Block => emit_fp8_gdn_qkv(
            writer,
            src,
            hf_prefix,
            canonical_prefix,
            key_dim,
            val_dim,
            ctx,
        ),
        LinearFmt::Dense => {
            let w_key = format!("{hf_prefix}.weight");
            let cols = src
                .meta(&w_key)
                .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{w_key}'"))?
                .shape[1];
            let (raw, n_loc, dt) = slice_gdn_qkv_rows(src, &w_key, key_dim, val_dim, ctx)?;
            let fp16 = bytes_to_fp16(dt, &raw).with_context(|| {
                format!("failed to convert dense GDN weight '{w_key}' (dtype={dt:?}, shape=[{n_loc}, {cols}]) to FP16")
            })?;
            emit_fp16_tensor(
                writer,
                format!("{canonical_prefix}.weight"),
                &fp16,
                vec![n_loc as i64, cols as i64],
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fused_gdn_qkvz(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_qkv_prefix: &str,
    hf_z_prefix: &str,
    canonical_prefix: &str,
    key_dim: usize,
    val_dim: usize,
    ctx: RankCtx,
) -> Result<bool> {
    let qkv_fmt = detect_linear_fmt(src, hf_qkv_prefix)?;
    let z_fmt = detect_linear_fmt(src, hf_z_prefix)?;
    match (qkv_fmt, z_fmt) {
        (
            LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt,
            LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt,
        ) => {
            let qk = resolve_nvfp4_keys(src, hf_qkv_prefix, qkv_fmt)?;
            let zk = resolve_nvfp4_keys(src, hf_z_prefix, z_fmt)?;
            let common_eff = qk.eff_scale.max(zk.eff_scale);
            let min_eff = qk.eff_scale.min(zk.eff_scale);
            if common_eff <= 0.0 || (min_eff / common_eff) < 0.125 {
                return Ok(false);
            }
            let k_half = src
                .meta(&qk.codes_key)
                .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{}'", qk.codes_key))?
                .shape[1];
            let (qc, q_rows, _) = slice_gdn_qkv_rows(src, &qk.codes_key, key_dim, val_dim, ctx)?;
            let (mut qs, _, _) = slice_gdn_qkv_rows(src, &qk.scales_key, key_dim, val_dim, ctx)?;
            let (zc, z_sh, _) = slice_2d_for_rank(src, &zk.codes_key, ShardMode::Col, ctx, None)?;
            let (mut zs, _, _) = slice_2d_for_rank(src, &zk.scales_key, ShardMode::Col, ctx, None)?;
            if (qk.eff_scale - zk.eff_scale).abs() / common_eff > 1e-6 {
                if qk.eff_scale < common_eff {
                    rescale_fp8_e4m3_inplace(&mut qs, qk.eff_scale / common_eff);
                }
                if zk.eff_scale < common_eff {
                    rescale_fp8_e4m3_inplace(&mut zs, zk.eff_scale / common_eff);
                }
            }
            emit_nvfp4_pair(
                writer,
                canonical_prefix,
                concat_rows(&[&qc, &zc]),
                concat_rows(&[&qs, &zs]),
                [q_rows + z_sh[0], k_half],
                common_eff,
                ctx.prepack_qpn2,
            )?;
            Ok(true)
        }
        (LinearFmt::Dense, LinearFmt::Dense) => {
            let q_key = format!("{hf_qkv_prefix}.weight");
            let z_key = format!("{hf_z_prefix}.weight");
            let cols = src
                .meta(&q_key)
                .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{q_key}'"))?
                .shape[1];
            let (qr, q_rows, q_dt) = slice_gdn_qkv_rows(src, &q_key, key_dim, val_dim, ctx)?;
            let (zr, z_sh, z_dt) = slice_2d_for_rank(src, &z_key, ShardMode::Col, ctx, None)?;
            let q_f16 = bytes_to_fp16(q_dt, &qr)?;
            let z_f16 = bytes_to_fp16(z_dt, &zr)?;
            let fused = concat_rows(&[&q_f16, &z_f16]);
            emit_fp16_tensor(
                writer,
                format!("{canonical_prefix}.weight"),
                &fused,
                vec![(q_rows + z_sh[0]) as i64, cols as i64],
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) fn emit_fused_gdn_ba(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_b_prefix: &str,
    hf_a_prefix: &str,
    canonical_prefix: &str,
    ctx: RankCtx,
) -> Result<()> {
    let b_fmt = detect_linear_fmt(src, hf_b_prefix)?;
    let a_fmt = detect_linear_fmt(src, hf_a_prefix)?;
    if matches!(b_fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt)
        && matches!(a_fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt)
    {
        let bk = resolve_nvfp4_keys(src, hf_b_prefix, b_fmt)?;
        let ak = resolve_nvfp4_keys(src, hf_a_prefix, a_fmt)?;
        let b_rows = src
            .meta(&bk.codes_key)
            .ok_or_else(|| anyhow::anyhow!("missing tensor metadata '{}'", bk.codes_key))?
            .shape[0];
        if !b_rows.is_multiple_of(ctx.tp_size) {
            bail!(
                "GDN '{}' rows={b_rows} not divisible by tp={}",
                bk.codes_key,
                ctx.tp_size
            );
        }
        let nv_local = b_rows / ctx.tp_size;
        let common_eff = bk.eff_scale.max(ak.eff_scale);
        let min_eff = bk.eff_scale.min(ak.eff_scale);
        if (2 * nv_local) >= 32
            && (2 * nv_local).is_multiple_of(32)
            && common_eff > 0.0
            && (min_eff / common_eff) >= 0.125
        {
            let (bc, b_sh, _) = slice_2d_for_rank(src, &bk.codes_key, ShardMode::Col, ctx, None)?;
            let (mut bs, _, _) = slice_2d_for_rank(src, &bk.scales_key, ShardMode::Col, ctx, None)?;
            let (ac, _, _) = slice_2d_for_rank(src, &ak.codes_key, ShardMode::Col, ctx, None)?;
            let (mut as_, _, _) =
                slice_2d_for_rank(src, &ak.scales_key, ShardMode::Col, ctx, None)?;
            if (bk.eff_scale - ak.eff_scale).abs() / common_eff > 1e-6 {
                if bk.eff_scale < common_eff {
                    rescale_fp8_e4m3_inplace(&mut bs, bk.eff_scale / common_eff);
                }
                if ak.eff_scale < common_eff {
                    rescale_fp8_e4m3_inplace(&mut as_, ak.eff_scale / common_eff);
                }
            }
            return emit_nvfp4_pair(
                writer,
                canonical_prefix,
                concat_rows(&[&bc, &ac]),
                concat_rows(&[&bs, &as_]),
                [2 * nv_local, b_sh[1]],
                common_eff,
                ctx.prepack_qpn2,
            );
        }
    }

    let (bw, b_sh) = load_rank_col_fp16(src, hf_b_prefix, b_fmt, ctx)?;
    let (aw, a_sh) = load_rank_col_fp16(src, hf_a_prefix, a_fmt, ctx)?;
    let fused = concat_rows(&[&bw, &aw]);
    emit_fp16_tensor(
        writer,
        format!("{canonical_prefix}.weight"),
        &fused,
        vec![(b_sh[0] + a_sh[0]) as i64, b_sh[1] as i64],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fused_full_attn_qkv(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_q_prefix: &str,
    hf_k_prefix: &str,
    hf_v_prefix: &str,
    canonical_attn_prefix: &str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    ctx: RankCtx,
) -> Result<&'static str> {
    let q_fmt = detect_linear_fmt(src, hf_q_prefix)?;
    let k_fmt = detect_linear_fmt(src, hf_k_prefix)?;
    let v_fmt = detect_linear_fmt(src, hf_v_prefix)?;

    if q_fmt == LinearFmt::Dense && k_fmt == LinearFmt::Dense && v_fmt == LinearFmt::Dense {
        let (qr, gr, q_sh, q_dt) = slice_q_and_gate_2d(
            src,
            &format!("{hf_q_prefix}.weight"),
            num_heads,
            head_dim,
            attn_output_gate,
            ctx,
        )?;
        let (kr, k_sh, k_dt) = slice_2d_for_rank(
            src,
            &format!("{hf_k_prefix}.weight"),
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        let (vr, v_sh, v_dt) = slice_2d_for_rank(
            src,
            &format!("{hf_v_prefix}.weight"),
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        let q_f16 = bytes_to_fp16(q_dt, &qr)?;
        let k_f16 = bytes_to_fp16(k_dt, &kr)?;
        let v_f16 = bytes_to_fp16(v_dt, &vr)?;
        let (fused, total_rows) = if let Some(g_raw) = gr {
            let g_f16 = bytes_to_fp16(q_dt, &g_raw)?;
            (
                concat_rows(&[&q_f16, &g_f16, &k_f16, &v_f16]),
                2 * q_sh[0] + k_sh[0] + v_sh[0],
            )
        } else {
            (
                concat_rows(&[&q_f16, &k_f16, &v_f16]),
                q_sh[0] + k_sh[0] + v_sh[0],
            )
        };
        emit_fp16_tensor(
            writer,
            format!("{canonical_attn_prefix}.qkv_gate_proj.weight"),
            &fused,
            vec![total_rows as i64, q_sh[1] as i64],
        )?;
        emit_fused_qkv_bias(
            writer,
            src,
            hf_q_prefix,
            hf_k_prefix,
            hf_v_prefix,
            &format!("{canonical_attn_prefix}.qkv_gate_proj.bias"),
            q_sh[0],
            k_sh[0],
            v_sh[0],
            num_heads,
            head_dim,
            attn_output_gate,
            num_kv_heads,
            ctx,
        )?;
        return Ok("qkv_gate_fp16");
    }

    if matches!(q_fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt)
        && matches!(k_fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt)
        && matches!(v_fmt, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt)
    {
        let qk = resolve_nvfp4_keys(src, hf_q_prefix, q_fmt)?;
        let kk = resolve_nvfp4_keys(src, hf_k_prefix, k_fmt)?;
        let vk = resolve_nvfp4_keys(src, hf_v_prefix, v_fmt)?;

        let (qc, gc, q_sh, _) = slice_q_and_gate_2d(
            src,
            &qk.codes_key,
            num_heads,
            head_dim,
            attn_output_gate,
            ctx,
        )?;
        let (qs, gs, _, _) = slice_q_and_gate_2d(
            src,
            &qk.scales_key,
            num_heads,
            head_dim,
            attn_output_gate,
            ctx,
        )?;
        let (kc, k_sh, _) = slice_2d_for_rank(
            src,
            &kk.codes_key,
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        let (ks, _, _) = slice_2d_for_rank(
            src,
            &kk.scales_key,
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        let (vc, v_sh, _) = slice_2d_for_rank(
            src,
            &vk.codes_key,
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        let (vs, _, _) = slice_2d_for_rank(
            src,
            &vk.scales_key,
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;

        let max_eff = qk.eff_scale.max(kk.eff_scale).max(vk.eff_scale);
        let min_eff = qk.eff_scale.min(kk.eff_scale).min(vk.eff_scale);
        if max_eff > 0.0 && (max_eff - min_eff) / max_eff <= 1e-4 {
            let (c_fused, s_fused, n_tot) = match (gc, gs) {
                (Some(g_c), Some(g_s)) => (
                    concat_rows(&[&qc, &g_c, &kc, &vc]),
                    concat_rows(&[&qs, &g_s, &ks, &vs]),
                    2 * q_sh[0] + k_sh[0] + v_sh[0],
                ),
                _ => (
                    concat_rows(&[&qc, &kc, &vc]),
                    concat_rows(&[&qs, &ks, &vs]),
                    q_sh[0] + k_sh[0] + v_sh[0],
                ),
            };
            emit_nvfp4_pair(
                writer,
                &format!("{canonical_attn_prefix}.qkv_gate_proj"),
                c_fused,
                s_fused,
                [n_tot, q_sh[1]],
                qk.eff_scale,
                ctx.prepack_qpn2,
            )?;
            emit_fused_qkv_bias(
                writer,
                src,
                hf_q_prefix,
                hf_k_prefix,
                hf_v_prefix,
                &format!("{canonical_attn_prefix}.qkv_gate_proj.bias"),
                q_sh[0],
                k_sh[0],
                v_sh[0],
                num_heads,
                head_dim,
                attn_output_gate,
                num_kv_heads,
                ctx,
            )?;
            return Ok("qkv_gate_nvfp4");
        }

        match (gc, gs) {
            (Some(g_c), Some(g_s)) => emit_nvfp4_pair(
                writer,
                &format!("{canonical_attn_prefix}.q_qgate_proj"),
                concat_rows(&[&qc, &g_c]),
                concat_rows(&[&qs, &g_s]),
                [2 * q_sh[0], q_sh[1]],
                qk.eff_scale,
                ctx.prepack_qpn2,
            )?,
            _ => {
                emit_nvfp4_pair(
                    writer,
                    &format!("{canonical_attn_prefix}.q_proj"),
                    qc,
                    qs,
                    q_sh,
                    qk.eff_scale,
                    ctx.prepack_qpn2,
                )?;
                emit_sharded_bias(
                    writer,
                    src,
                    hf_q_prefix,
                    &format!("{canonical_attn_prefix}.q_proj"),
                    ShardMode::Col,
                    ctx,
                    None,
                )?;
            }
        }
        let kv_max = kk.eff_scale.max(vk.eff_scale);
        let kv_min = kk.eff_scale.min(vk.eff_scale);
        if kv_max > 0.0 && (kv_max - kv_min) / kv_max <= 1e-4 {
            emit_nvfp4_pair(
                writer,
                &format!("{canonical_attn_prefix}.kv_proj"),
                concat_rows(&[&kc, &vc]),
                concat_rows(&[&ks, &vs]),
                [k_sh[0] + v_sh[0], k_sh[1]],
                kk.eff_scale,
                ctx.prepack_qpn2,
            )?;
            emit_fused_kv_bias(
                writer,
                src,
                hf_k_prefix,
                hf_v_prefix,
                &format!("{canonical_attn_prefix}.kv_proj.bias"),
                k_sh[0],
                v_sh[0],
                num_kv_heads,
                ctx,
            )?;
            return Ok("q_qgate+kv");
        }
        emit_nvfp4_pair(
            writer,
            &format!("{canonical_attn_prefix}.k_proj"),
            kc,
            ks,
            k_sh,
            kk.eff_scale,
            ctx.prepack_qpn2,
        )?;
        emit_sharded_bias(
            writer,
            src,
            hf_k_prefix,
            &format!("{canonical_attn_prefix}.k_proj"),
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        emit_nvfp4_pair(
            writer,
            &format!("{canonical_attn_prefix}.v_proj"),
            vc,
            vs,
            v_sh,
            vk.eff_scale,
            ctx.prepack_qpn2,
        )?;
        emit_sharded_bias(
            writer,
            src,
            hf_v_prefix,
            &format!("{canonical_attn_prefix}.v_proj"),
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )?;
        return Ok("q_qgate+k+v");
    }

    emit_gated_q_separate(
        writer,
        src,
        hf_q_prefix,
        &format!("{canonical_attn_prefix}.q_proj"),
        &format!("{canonical_attn_prefix}.q_gate_proj"),
        num_heads,
        head_dim,
        attn_output_gate,
        ctx,
    )?;
    emit_sharded_linear(
        writer,
        src,
        hf_k_prefix,
        &format!("{canonical_attn_prefix}.k_proj"),
        ShardMode::KvCol,
        ctx,
        Some(num_kv_heads),
    )?;
    emit_sharded_linear(
        writer,
        src,
        hf_v_prefix,
        &format!("{canonical_attn_prefix}.v_proj"),
        ShardMode::KvCol,
        ctx,
        Some(num_kv_heads),
    )?;
    Ok("separate")
}

#[allow(clippy::too_many_arguments)]
fn emit_gated_q_separate(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canon_q: &str,
    canon_gate: &str,
    num_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    ctx: RankCtx,
) -> Result<()> {
    if !attn_output_gate {
        return emit_sharded_linear(writer, src, hf_prefix, canon_q, ShardMode::Col, ctx, None);
    }
    let fmt = detect_linear_fmt(src, hf_prefix)?;
    match fmt {
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
            let k = resolve_nvfp4_keys(src, hf_prefix, fmt)?;
            let (qc, gc, q_sh, _) =
                slice_q_and_gate_2d(src, &k.codes_key, num_heads, head_dim, true, ctx)?;
            let (qs, gs, _, _) =
                slice_q_and_gate_2d(src, &k.scales_key, num_heads, head_dim, true, ctx)?;
            let gc = gc.ok_or_else(|| anyhow::anyhow!("missing NVFP4 gate codes '{hf_prefix}'"))?;
            let gs =
                gs.ok_or_else(|| anyhow::anyhow!("missing NVFP4 gate scales '{hf_prefix}'"))?;
            emit_nvfp4_pair(writer, canon_q, qc, qs, q_sh, k.eff_scale, ctx.prepack_qpn2)?;
            emit_nvfp4_pair(
                writer,
                canon_gate,
                gc,
                gs,
                q_sh,
                k.eff_scale,
                ctx.prepack_qpn2,
            )
        }
        LinearFmt::Fp8Block => emit_fp8_gated_q(
            writer, src, hf_prefix, canon_q, canon_gate, num_heads, head_dim, ctx,
        ),
        LinearFmt::Dense => {
            let w_key = format!("{hf_prefix}.weight");
            let (qr, gr, sh, dt) =
                slice_q_and_gate_2d(src, &w_key, num_heads, head_dim, true, ctx)?;
            let gr = gr.ok_or_else(|| anyhow::anyhow!("missing dense gate weights '{w_key}'"))?;
            let q_f16 = bytes_to_fp16(dt, &qr).with_context(|| {
                format!(
                    "failed to convert dense q_proj '{w_key}' (dtype={dt:?}, shape={sh:?}) to FP16"
                )
            })?;
            let g_f16 = bytes_to_fp16(dt, &gr).with_context(|| {
                format!(
                    "failed to convert dense q_gate '{w_key}' (dtype={dt:?}, shape={sh:?}) to FP16"
                )
            })?;
            emit_fp16_tensor(
                writer,
                format!("{canon_q}.weight"),
                &q_f16,
                vec![sh[0] as i64, sh[1] as i64],
            )?;
            emit_fp16_tensor(
                writer,
                format!("{canon_gate}.weight"),
                &g_f16,
                vec![sh[0] as i64, sh[1] as i64],
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_qkv_bias(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_q_prefix: &str,
    hf_k_prefix: &str,
    hf_v_prefix: &str,
    canonical_bias_name: &str,
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    num_heads: usize,
    head_dim: usize,
    has_gate: bool,
    num_kv_heads: usize,
    ctx: RankCtx,
) -> Result<()> {
    let q_b = slice_1d_bias_fp16(
        src,
        &format!("{hf_q_prefix}.bias"),
        ShardMode::Col,
        ctx,
        None,
    )?;
    let kv_b = |p: &str| {
        slice_1d_bias_fp16(
            src,
            &format!("{p}.bias"),
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )
    };
    let (k_b, v_b) = (kv_b(hf_k_prefix)?, kv_b(hf_v_prefix)?);
    if q_b.is_none() && k_b.is_none() && v_b.is_none() {
        return Ok(());
    }
    let k_bytes = k_b.map(|(b, _)| b).unwrap_or_else(|| vec![0u8; k_rows * 2]);
    let v_bytes = v_b.map(|(b, _)| b).unwrap_or_else(|| vec![0u8; v_rows * 2]);
    let (fused, total_rows) = if has_gate {
        let (q_bytes, g_bytes) = match q_b {
            Some((b, b_len)) if b_len == 2 * q_rows => {
                deinterleave_q_and_gate(&b, num_heads / ctx.tp_size, head_dim, 2)?
            }
            Some((b, b_len)) if b_len == q_rows => (b, vec![0u8; q_rows * 2]),
            Some((_, b_len)) => bail!(
                "unexpected gated q_proj bias len {b_len} (expected {} or {q_rows})",
                2 * q_rows
            ),
            None => (vec![0u8; q_rows * 2], vec![0u8; q_rows * 2]),
        };
        (
            concat_rows(&[&q_bytes, &g_bytes, &k_bytes, &v_bytes]),
            2 * q_rows + k_rows + v_rows,
        )
    } else {
        let q_bytes = q_b.map(|(b, _)| b).unwrap_or_else(|| vec![0u8; q_rows * 2]);
        (
            concat_rows(&[&q_bytes, &k_bytes, &v_bytes]),
            q_rows + k_rows + v_rows,
        )
    };
    emit_fp16_tensor(
        writer,
        canonical_bias_name.to_string(),
        &fused,
        vec![total_rows as i64],
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_kv_bias(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_k_prefix: &str,
    hf_v_prefix: &str,
    canonical_bias_name: &str,
    k_rows: usize,
    v_rows: usize,
    num_kv_heads: usize,
    ctx: RankCtx,
) -> Result<()> {
    let kv_b = |p: &str| {
        slice_1d_bias_fp16(
            src,
            &format!("{p}.bias"),
            ShardMode::KvCol,
            ctx,
            Some(num_kv_heads),
        )
    };
    let (k_b, v_b) = (kv_b(hf_k_prefix)?, kv_b(hf_v_prefix)?);
    if k_b.is_none() && v_b.is_none() {
        return Ok(());
    }
    let k_bytes = k_b.map(|(b, _)| b).unwrap_or_else(|| vec![0u8; k_rows * 2]);
    let v_bytes = v_b.map(|(b, _)| b).unwrap_or_else(|| vec![0u8; v_rows * 2]);
    emit_fp16_tensor(
        writer,
        canonical_bias_name.to_string(),
        &concat_rows(&[&k_bytes, &v_bytes]),
        vec![(k_rows + v_rows) as i64],
    )
}
