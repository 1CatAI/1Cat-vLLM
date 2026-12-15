// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 3D/2D MoE expert emitters (FP16/BF16/FP8/NVFP4/WNA16)
// with optional `per_expert_scale` folding into expert `w2`.

use anyhow::{Result, bail};

use super::layers::has_gemma4_linear;
use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::hf_linear::{
    LinearFmt, RankCtx, ShardMode, detect_linear_fmt, emit_fp16_tensor, resolve_nvfp4_keys,
    slice_2d_for_rank,
};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{
    bytes_to_f32, bytes_to_fp16, concat_rows, dequant_fp8_block_to_fp16, infer_fp8_block_size,
    qpn2_prepack_nvfp4, rescale_fp8_e4m3_inplace,
};
use crate::pack_wna16::{Wna16Config, concat_wna16, extract_wna16_linear};
use crate::source::{SourceDtype, WeightSource};

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gemma4_moe_experts(
    src: &dyn WeightSource,
    lp: &str,
    layer_idx: usize,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    pes: &[f32],
    fold_pes: bool,
    tp: usize,
    prepack_qpn2: bool,
    wna16_cfg: Option<&Wna16Config>,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    for (gu, dn) in [
        (
            format!("{lp}.experts.gate_up_proj"),
            format!("{lp}.experts.down_proj"),
        ),
        (
            format!("{lp}.moe.gate_up_proj"),
            format!("{lp}.moe.down_proj"),
        ),
    ] {
        if src.meta(&gu).is_some() && src.meta(&dn).is_some() {
            return emit_moe_3d_stacked(
                src,
                &gu,
                &dn,
                layer_idx,
                num_experts,
                hidden_size,
                moe_inter,
                pes,
                fold_pes,
                tp,
                writers,
            );
        }
    }
    let exp_base = if has_gemma4_linear(src, &format!("{lp}.experts.0.gate_proj"), wna16_cfg) {
        format!("{lp}.experts")
    } else if has_gemma4_linear(src, &format!("{lp}.moe.experts.0.gate_proj"), wna16_cfg) {
        format!("{lp}.moe.experts")
    } else {
        bail!("cannot locate Gemma 4 MoE experts under '{lp}'");
    };
    emit_moe_2d_per_expert(
        src,
        &exp_base,
        layer_idx,
        num_experts,
        hidden_size,
        moe_inter,
        pes,
        fold_pes,
        tp,
        prepack_qpn2,
        wna16_cfg,
        writers,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_moe_3d_stacked(
    src: &dyn WeightSource,
    gu_key: &str,
    dn_key: &str,
    layer_idx: usize,
    e_cnt: usize,
    h: usize,
    inter: usize,
    pes: &[f32],
    fold_pes: bool,
    tp: usize,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    let gu_m = src
        .meta(gu_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{gu_key}'"))?;
    let dn_m = src
        .meta(dn_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{dn_key}'"))?;
    if gu_m.shape != [e_cnt, 2 * inter, h] || dn_m.shape != [e_cnt, h, inter] {
        bail!(
            "unexpected 3D MoE shapes: gu={:?}, dn={:?}",
            gu_m.shape,
            dn_m.shape
        );
    }
    let il = inter / tp;
    let (gu_sk, dn_sk) = (format!("{gu_key}_scale_inv"), format!("{dn_key}_scale_inv"));
    let gu_all = src.read_tensor_vec(gu_key)?;
    let dn_all = src.read_tensor_vec(dn_key)?;

    if gu_m.dtype == SourceDtype::Fp8E4m3 && src.meta(&gu_sk).is_some() {
        let gu_sm = src
            .meta(&gu_sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{gu_sk}'"))?;
        let dn_sm = src
            .meta(&dn_sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{dn_sk}'"))?;
        if gu_sm.shape.len() != 3 || dn_sm.shape.len() != 3 {
            bail!(
                "expected 3D FP8 MoE scale shapes, got gu={:?}, dn={:?}",
                gu_sm.shape,
                dn_sm.shape
            );
        }
        let gu_s = bytes_to_f32(gu_sm.dtype, &src.read_tensor_vec(&gu_sk)?)?;
        let dn_s = bytes_to_f32(dn_sm.dtype, &src.read_tensor_vec(&dn_sk)?)?;
        let (gsr, gsc, dsr, dsc) = (
            gu_sm.shape[1],
            gu_sm.shape[2],
            dn_sm.shape[1],
            dn_sm.shape[2],
        );
        let gu_bn = infer_fp8_block_size(2 * inter, gsr);
        let gu_bk = infer_fp8_block_size(h, gsc);
        let dn_bn = infer_fp8_block_size(h, dsr);
        let dn_bk = infer_fp8_block_size(inter, dsc);
        let fp8_sliceable = (2 * inter) == gsr * gu_bn
            && h == gsc * gu_bk
            && h == dsr * dn_bn
            && inter == dsc * dn_bk
            && gsr.is_multiple_of(2 * tp)
            && dsc.is_multiple_of(tp)
            && il.is_multiple_of(gu_bn)
            && il.is_multiple_of(dn_bk);
        if fp8_sliceable {
            let (gsr_h, gsr_l, dsc_l) = (gsr / 2, (gsr / 2) / tp, dsc / tp);
            for (rank, writer) in writers.iter_mut().enumerate() {
                let (mut w13_w, mut w13_s, mut w2_w, mut w2_s) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
                    let gb = e * 2 * inter * h + rank * il * h;
                    let ub = e * 2 * inter * h + (inter + rank * il) * h;
                    w13_w.extend_from_slice(&gu_all[gb..gb + il * h]);
                    w13_w.extend_from_slice(&gu_all[ub..ub + il * h]);
                    let gsb = (e * gsr + rank * gsr_l) * gsc * 4;
                    let usb = (e * gsr + gsr_h + rank * gsr_l) * gsc * 4;
                    w13_s.extend_from_slice(&gu_s[gsb..gsb + gsr_l * gsc * 4]);
                    w13_s.extend_from_slice(&gu_s[usb..usb + gsr_l * gsc * 4]);
                    let de = &dn_all[e * h * inter..(e + 1) * h * inter];
                    for r in 0..h {
                        w2_w.extend_from_slice(
                            &de[r * inter + rank * il..r * inter + (rank + 1) * il],
                        );
                    }
                    let sc = if fold_pes { pe_scale } else { 1.0 };
                    let dse = &dn_s[e * dsr * dsc * 4..(e + 1) * dsr * dsc * 4];
                    for r in 0..dsr {
                        let ro = (r * dsc + rank * dsc_l) * 4;
                        for c in dse[ro..ro + dsc_l * 4].as_chunks::<4>().0 {
                            w2_s.extend_from_slice(&(f32::from_le_bytes(*c) * sc).to_le_bytes());
                        }
                    }
                }
                emit_moe_fp8(
                    writer,
                    layer_idx,
                    &w13_w,
                    &w13_s,
                    &w2_w,
                    &w2_s,
                    [e_cnt, il, h, 2 * gsr_l, gsc, dsr, dsc_l],
                )?;
            }
        } else {
            let mut w13_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(e_cnt * 2 * il * h * 2))
                .collect();
            let mut w2_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(e_cnt * h * il * 2))
                .collect();
            for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
                let gu_f16 = dequant_fp8_block_to_fp16(
                    &gu_all[e * 2 * inter * h..(e + 1) * 2 * inter * h],
                    &gu_s[e * gsr * gsc * 4..(e + 1) * gsr * gsc * 4],
                    2 * inter,
                    h,
                    gsr,
                    gsc,
                )?;
                let mut dn_f16 = dequant_fp8_block_to_fp16(
                    &dn_all[e * h * inter..(e + 1) * h * inter],
                    &dn_s[e * dsr * dsc * 4..(e + 1) * dsr * dsc * 4],
                    h,
                    inter,
                    dsr,
                    dsc,
                )?;
                if fold_pes && (pe_scale - 1.0).abs() > 1e-7 {
                    scale_fp16_bytes_inplace(&mut dn_f16, pe_scale);
                }
                let cb = il * h * 2;
                let half_b = inter * h * 2;
                for rank in 0..tp {
                    w13_ranks[rank].extend_from_slice(&gu_f16[rank * cb..(rank + 1) * cb]);
                    w13_ranks[rank]
                        .extend_from_slice(&gu_f16[half_b + rank * cb..half_b + (rank + 1) * cb]);
                    for r in 0..h {
                        let off = (r * inter + rank * il) * 2;
                        w2_ranks[rank].extend_from_slice(&dn_f16[off..off + il * 2]);
                    }
                }
            }
            for (rank, writer) in writers.iter_mut().enumerate() {
                emit_fp16_tensor(
                    writer,
                    format!("layers.{layer_idx}.moe.experts.w13.weight"),
                    &w13_ranks[rank],
                    vec![e_cnt as i64, (2 * il) as i64, h as i64],
                )?;
                emit_fp16_tensor(
                    writer,
                    format!("layers.{layer_idx}.moe.experts.w2.weight"),
                    &w2_ranks[rank],
                    vec![e_cnt as i64, h as i64, il as i64],
                )?;
            }
        }
        return Ok(());
    }

    let gu_eb = gu_m
        .dtype
        .element_bytes()
        .ok_or_else(|| anyhow::anyhow!("unsupported 3D MoE dtype {:?}", gu_m.dtype))?;
    let dn_eb = dn_m
        .dtype
        .element_bytes()
        .ok_or_else(|| anyhow::anyhow!("unsupported 3D MoE dtype {:?}", dn_m.dtype))?;
    let (exp_gu, exp_dn) = (2 * inter * h * gu_eb, h * inter * dn_eb);
    for (rank, writer) in writers.iter_mut().enumerate() {
        let mut w13 = Vec::with_capacity(e_cnt * 2 * il * h * 2);
        let mut w2 = Vec::with_capacity(e_cnt * h * il * 2);
        for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
            let cb = il * h * gu_eb;
            let gb = e * exp_gu + rank * cb;
            let ub = e * exp_gu + inter * h * gu_eb + rank * cb;
            w13.extend_from_slice(&bytes_to_fp16(gu_m.dtype, &gu_all[gb..gb + cb])?);
            w13.extend_from_slice(&bytes_to_fp16(gu_m.dtype, &gu_all[ub..ub + cb])?);
            let de = &dn_all[e * exp_dn..(e + 1) * exp_dn];
            let mut dr = Vec::with_capacity(h * il * dn_eb);
            for r in 0..h {
                let off = (r * inter + rank * il) * dn_eb;
                dr.extend_from_slice(&de[off..off + il * dn_eb]);
            }
            let mut df16 = bytes_to_fp16(dn_m.dtype, &dr)?;
            if fold_pes && (pe_scale - 1.0).abs() > 1e-7 {
                scale_fp16_bytes_inplace(&mut df16, pe_scale);
            }
            w2.extend_from_slice(&df16);
        }
        emit_fp16_tensor(
            writer,
            format!("layers.{layer_idx}.moe.experts.w13.weight"),
            &w13,
            vec![e_cnt as i64, (2 * il) as i64, h as i64],
        )?;
        emit_fp16_tensor(
            writer,
            format!("layers.{layer_idx}.moe.experts.w2.weight"),
            &w2,
            vec![e_cnt as i64, h as i64, il as i64],
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_moe_2d_per_expert(
    src: &dyn WeightSource,
    exp_base: &str,
    layer_idx: usize,
    e_cnt: usize,
    h: usize,
    inter: usize,
    pes: &[f32],
    fold_pes: bool,
    tp: usize,
    prepack_qpn2: bool,
    wna16_cfg: Option<&Wna16Config>,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    let il = inter / tp;
    let probe = format!("{exp_base}.0.gate_proj");
    if let Some(wcfg) = wna16_cfg
        && extract_wna16_linear(src, &probe, wcfg)?.is_some()
    {
        return emit_moe_2d_wna16(
            src, exp_base, layer_idx, e_cnt, h, il, pes, fold_pes, wcfg, writers,
        );
    }
    let fmt = detect_linear_fmt(src, &probe)?;
    for (rank, writer) in writers.iter_mut().enumerate() {
        let ctx = RankCtx {
            rank,
            tp_size: tp,
            prepack_qpn2,
        };
        match fmt {
            LinearFmt::Dense => {
                let (mut w13, mut w2) = (
                    Vec::with_capacity(e_cnt * 2 * il * h * 2),
                    Vec::with_capacity(e_cnt * h * il * 2),
                );
                for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
                    let (gr, _, gdt) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.gate_proj.weight"),
                        ShardMode::Col,
                        ctx,
                        None,
                    )?;
                    let (ur, _, udt) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.up_proj.weight"),
                        ShardMode::Col,
                        ctx,
                        None,
                    )?;
                    let (dr, _, ddt) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.down_proj.weight"),
                        ShardMode::Row,
                        ctx,
                        None,
                    )?;
                    w13.extend_from_slice(&bytes_to_fp16(gdt, &gr)?);
                    w13.extend_from_slice(&bytes_to_fp16(udt, &ur)?);
                    let mut df = bytes_to_fp16(ddt, &dr)?;
                    if fold_pes && (pe_scale - 1.0).abs() > 1e-7 {
                        scale_fp16_bytes_inplace(&mut df, pe_scale);
                    }
                    w2.extend_from_slice(&df);
                }
                emit_fp16_tensor(
                    writer,
                    format!("layers.{layer_idx}.moe.experts.w13.weight"),
                    &w13,
                    vec![e_cnt as i64, (2 * il) as i64, h as i64],
                )?;
                emit_fp16_tensor(
                    writer,
                    format!("layers.{layer_idx}.moe.experts.w2.weight"),
                    &w2,
                    vec![e_cnt as i64, h as i64, il as i64],
                )?;
            }
            LinearFmt::Fp8Block => {
                let (mut w13_w, mut w13_s, mut w2_w, mut w2_s) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut dims = [e_cnt, il, h, 0, 0, 0, 0];
                for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
                    let (gw, _, _) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.gate_proj.weight"),
                        ShardMode::Col,
                        ctx,
                        None,
                    )?;
                    let (uw, _, _) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.up_proj.weight"),
                        ShardMode::Col,
                        ctx,
                        None,
                    )?;
                    let (gs, gsh, gdt) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.gate_proj.weight_scale_inv"),
                        ShardMode::Col,
                        ctx,
                        None,
                    )?;
                    let (us, ush, udt) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.up_proj.weight_scale_inv"),
                        ShardMode::Col,
                        ctx,
                        None,
                    )?;
                    let (dw, _, _) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.down_proj.weight"),
                        ShardMode::Row,
                        ctx,
                        None,
                    )?;
                    let (ds, dsh, ddt) = slice_2d_for_rank(
                        src,
                        &format!("{exp_base}.{e}.down_proj.weight_scale_inv"),
                        ShardMode::Row,
                        ctx,
                        None,
                    )?;
                    dims[3] = gsh[0] + ush[0];
                    dims[4] = gsh[1];
                    dims[5] = dsh[0];
                    dims[6] = dsh[1];
                    w13_w.extend_from_slice(&gw);
                    w13_w.extend_from_slice(&uw);
                    w13_s.extend_from_slice(&bytes_to_f32(gdt, &gs)?);
                    w13_s.extend_from_slice(&bytes_to_f32(udt, &us)?);
                    w2_w.extend_from_slice(&dw);
                    let sc = if fold_pes { pe_scale } else { 1.0 };
                    for c in bytes_to_f32(ddt, &ds)?.as_chunks::<4>().0 {
                        w2_s.extend_from_slice(&(f32::from_le_bytes(*c) * sc).to_le_bytes());
                    }
                }
                emit_moe_fp8(writer, layer_idx, &w13_w, &w13_s, &w2_w, &w2_s, dims)?;
            }
            LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
                emit_moe_2d_nvfp4_rank(
                    writer, src, exp_base, layer_idx, e_cnt, h, il, pes, fold_pes, fmt, ctx,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_moe_2d_nvfp4_rank(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    exp_base: &str,
    layer_idx: usize,
    e_cnt: usize,
    h: usize,
    il: usize,
    pes: &[f32],
    fold_pes: bool,
    fmt: LinearFmt,
    ctx: RankCtx,
) -> Result<()> {
    let (mut w13_max, mut w2_max) = (0.0f32, 0.0f32);
    let mut keys = Vec::with_capacity(e_cnt);
    for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
        let gk = resolve_nvfp4_keys(src, &format!("{exp_base}.{e}.gate_proj"), fmt)?;
        let uk = resolve_nvfp4_keys(src, &format!("{exp_base}.{e}.up_proj"), fmt)?;
        let dk = resolve_nvfp4_keys(src, &format!("{exp_base}.{e}.down_proj"), fmt)?;
        w13_max = w13_max.max(gk.eff_scale).max(uk.eff_scale);
        let sc = if fold_pes {
            pe_scale.abs().max(1e-6)
        } else {
            1.0
        };
        w2_max = w2_max.max(dk.eff_scale * sc);
        keys.push((gk, uk, dk));
    }
    if w13_max == 0.0 {
        w13_max = 1.0;
    }
    if w2_max == 0.0 {
        w2_max = 1.0;
    }
    let q_both = ctx.prepack_qpn2
        && (2 * il).is_multiple_of(32)
        && h.is_multiple_of(32)
        && il.is_multiple_of(16);
    let (mut w13_c, mut w13_s, mut w2_c, mut w2_s) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (e, (gk, uk, dk)) in keys.iter().enumerate() {
        let (gc, _, _) = slice_2d_for_rank(src, &gk.codes_key, ShardMode::Col, ctx, None)?;
        let (mut gs, _, _) = slice_2d_for_rank(src, &gk.scales_key, ShardMode::Col, ctx, None)?;
        let (uc, _, _) = slice_2d_for_rank(src, &uk.codes_key, ShardMode::Col, ctx, None)?;
        let (mut us, _, _) = slice_2d_for_rank(src, &uk.scales_key, ShardMode::Col, ctx, None)?;
        if (gk.eff_scale - w13_max).abs() / w13_max > 1e-6 {
            rescale_fp8_e4m3_inplace(&mut gs, gk.eff_scale / w13_max);
        }
        if (uk.eff_scale - w13_max).abs() / w13_max > 1e-6 {
            rescale_fp8_e4m3_inplace(&mut us, uk.eff_scale / w13_max);
        }
        let (c13, s13) = (concat_rows(&[&gc, &uc]), concat_rows(&[&gs, &us]));
        let (c13, s13) = if q_both {
            qpn2_prepack_nvfp4(&c13, &s13, 2 * il, h)?
        } else {
            (c13, s13)
        };
        w13_c.extend_from_slice(&c13);
        w13_s.extend_from_slice(&s13);

        let (dc, _, _) = slice_2d_for_rank(src, &dk.codes_key, ShardMode::Row, ctx, None)?;
        let (mut ds, _, _) = slice_2d_for_rank(src, &dk.scales_key, ShardMode::Row, ctx, None)?;
        let ratio = (dk.eff_scale * if fold_pes { pes[e] } else { 1.0 }) / w2_max;
        if (ratio - 1.0).abs() > 1e-6 {
            rescale_fp8_e4m3_inplace(&mut ds, ratio);
        }
        let (dc, ds) = if q_both {
            qpn2_prepack_nvfp4(&dc, &ds, h, il)?
        } else {
            (dc, ds)
        };
        w2_c.extend_from_slice(&dc);
        w2_s.extend_from_slice(&ds);
    }

    let (p, layout) = (
        format!("layers.{layer_idx}.moe.experts"),
        if q_both { "nvfp4_qpn2" } else { "nvfp4_raw" },
    );
    add_sharded(
        writer,
        format!("{p}.w13.weight_packed"),
        &w13_c,
        "nvfp4_e2m1",
        layout,
        vec![e_cnt as i64, (2 * il) as i64, (h / 2) as i64],
        w13_max,
    )?;
    add_sharded(
        writer,
        format!("{p}.w13.weight_scale"),
        &w13_s,
        "fp8_e4m3",
        layout,
        vec![e_cnt as i64, (2 * il) as i64, (h / 16) as i64],
        w13_max,
    )?;
    add_sharded(
        writer,
        format!("{p}.w2.weight_packed"),
        &w2_c,
        "nvfp4_e2m1",
        layout,
        vec![e_cnt as i64, h as i64, (il / 2) as i64],
        w2_max,
    )?;
    add_sharded(
        writer,
        format!("{p}.w2.weight_scale"),
        &w2_s,
        "fp8_e4m3",
        layout,
        vec![e_cnt as i64, h as i64, (il / 16) as i64],
        w2_max,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_moe_2d_wna16(
    src: &dyn WeightSource,
    exp_base: &str,
    layer_idx: usize,
    e_cnt: usize,
    h: usize,
    il: usize,
    pes: &[f32],
    fold_pes: bool,
    wcfg: &Wna16Config,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    let (mut dt, mut ng_h, mut ng_i, mut has_zp) = ("int4_awq", 1usize, 1usize, false);
    for (rank, writer) in writers.iter_mut().enumerate() {
        let (mut q13, mut s13, mut z13) = (Vec::new(), Vec::new(), Vec::new());
        let (mut q2, mut s2, mut z2) = (Vec::new(), Vec::new(), Vec::new());
        for (e, &pe_scale) in pes.iter().enumerate().take(e_cnt) {
            let gw = extract_wna16_linear(src, &format!("{exp_base}.{e}.gate_proj"), wcfg)?
                .ok_or_else(|| anyhow::anyhow!("missing WNA16 gate_proj {e}"))?;
            let uw = extract_wna16_linear(src, &format!("{exp_base}.{e}.up_proj"), wcfg)?
                .ok_or_else(|| anyhow::anyhow!("missing WNA16 up_proj {e}"))?;
            let dw = extract_wna16_linear(src, &format!("{exp_base}.{e}.down_proj"), wcfg)?
                .ok_or_else(|| anyhow::anyhow!("missing WNA16 down_proj {e}"))?;
            let w13_e = concat_wna16(&[
                &gw.slice_rows(rank * il, il)?,
                &uw.slice_rows(rank * il, il)?,
            ])?;
            let mut w2_e = dw
                .slice_cols(rank * il, il)?
                .ok_or_else(|| anyhow::anyhow!("WNA16 MoE down_proj not group-aligned"))?;
            if fold_pes && (pe_scale - 1.0).abs() > 1e-7 {
                for sc in &mut w2_e.scales {
                    *sc = f32_to_f16(f16_to_f32(*sc) * pe_scale);
                }
            }
            (dt, ng_h, ng_i, has_zp) = (
                w13_e.dtype_str,
                w13_e.num_groups(),
                w2_e.num_groups(),
                w13_e.qzeros.is_some(),
            );
            q13.extend_from_slice(&w13_e.qweight);
            append_u16_le(&mut s13, &w13_e.scales);
            if let Some(ref z) = w13_e.qzeros {
                append_u16_le(&mut z13, z);
            }
            q2.extend_from_slice(&w2_e.qweight);
            append_u16_le(&mut s2, &w2_e.scales);
            if let Some(ref z) = w2_e.qzeros {
                append_u16_le(&mut z2, z);
            }
        }
        let p = format!("layers.{layer_idx}.moe.experts");
        add_sharded(
            writer,
            format!("{p}.w13.qweight"),
            &q13,
            dt,
            "row_major",
            vec![e_cnt as i64, (2 * il) as i64, h as i64],
            1.0,
        )?;
        add_sharded(
            writer,
            format!("{p}.w13.scales"),
            &s13,
            "fp16",
            "row_major",
            vec![e_cnt as i64, (2 * il) as i64, ng_h as i64],
            1.0,
        )?;
        if has_zp {
            add_sharded(
                writer,
                format!("{p}.w13.qzeros"),
                &z13,
                "fp16",
                "row_major",
                vec![e_cnt as i64, (2 * il) as i64, ng_h as i64],
                1.0,
            )?;
        }
        add_sharded(
            writer,
            format!("{p}.w2.qweight"),
            &q2,
            dt,
            "row_major",
            vec![e_cnt as i64, h as i64, il as i64],
            1.0,
        )?;
        add_sharded(
            writer,
            format!("{p}.w2.scales"),
            &s2,
            "fp16",
            "row_major",
            vec![e_cnt as i64, h as i64, ng_i as i64],
            1.0,
        )?;
        if has_zp {
            add_sharded(
                writer,
                format!("{p}.w2.qzeros"),
                &z2,
                "fp16",
                "row_major",
                vec![e_cnt as i64, h as i64, ng_i as i64],
                1.0,
            )?;
        }
    }
    Ok(())
}

fn emit_moe_fp8(
    writer: &mut OnecwWriter,
    layer_idx: usize,
    w13_w: &[u8],
    w13_s: &[u8],
    w2_w: &[u8],
    w2_s: &[u8],
    d: [usize; 7],
) -> Result<()> {
    let [e, il, h, s13_r, s13_c, s2_r, s2_c] = d;
    let p = format!("layers.{layer_idx}.moe.experts");
    add_sharded(
        writer,
        format!("{p}.w13.weight"),
        w13_w,
        "fp8_e4m3",
        "fp8_block32",
        vec![e as i64, (2 * il) as i64, h as i64],
        1.0,
    )?;
    add_sharded(
        writer,
        format!("{p}.w13.weight_scale_inv"),
        w13_s,
        "fp32",
        "fp8_block32",
        vec![e as i64, s13_r as i64, s13_c as i64],
        1.0,
    )?;
    add_sharded(
        writer,
        format!("{p}.w2.weight"),
        w2_w,
        "fp8_e4m3",
        "fp8_block32",
        vec![e as i64, h as i64, il as i64],
        1.0,
    )?;
    add_sharded(
        writer,
        format!("{p}.w2.weight_scale_inv"),
        w2_s,
        "fp32",
        "fp8_block32",
        vec![e as i64, s2_r as i64, s2_c as i64],
        1.0,
    )
}

fn add_sharded(
    writer: &mut OnecwWriter,
    name: String,
    bytes: &[u8],
    dtype: &str,
    layout: &str,
    shape: Vec<i64>,
    global_scale: f32,
) -> Result<()> {
    writer.add_tensor(
        name,
        Some(bytes),
        dtype,
        layout,
        shape,
        bytes.len() as u64,
        false,
        global_scale,
        false,
    )
}

fn scale_fp16_bytes_inplace(bytes: &mut [u8], scale: f32) {
    for chunk in bytes.as_chunks_mut::<2>().0 {
        let scaled = f32_to_f16(f16_to_f32(u16::from_le_bytes(*chunk)) * scale);
        *chunk = scaled.to_le_bytes();
    }
}

fn append_u16_le(dst: &mut Vec<u8>, src: &[u16]) {
    dst.reserve(src.len() * 2);
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}
