// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — 3D-packed & Dense MoE / MLP preparation helpers for Qwen3.5/3.6-MoE & Qwen4.

use anyhow::{Result, bail};

use crate::pack_ops::{dequant_fp8_block_to_fp16, infer_fp8_block_size};
use crate::pack_qwen4::pack_qwen4_moe::{
    DenseMoeData, Fp8MoeChunk, Fp8MoeDims, Nvfp4MoeChunk, Nvfp4MoeDims, PreparedMoePayload,
};
use crate::pack_qwen4_aux::{append_col_split_tp, row_slice_bytes};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{bytes_to_f32_raw, bytes_to_fp16_raw};

pub(crate) fn prepare_per_expert_dense(
    store: &RawSafetensorsStore,
    base: &str,
    canon_mlp_prefix: &str,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    tp: usize,
) -> Result<PreparedMoePayload> {
    let inter_local = moe_inter / tp;
    let mut w13_per_rank: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * 2 * inter_local * hidden_size * 2))
        .collect();
    let mut w2_per_rank: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * hidden_size * inter_local * 2))
        .collect();
    for e in 0..num_experts {
        let gwk = format!("{base}.{e}.gate_proj.weight");
        let uwk = format!("{base}.{e}.up_proj.weight");
        let dwk = format!("{base}.{e}.down_proj.weight");
        let gm = store
            .meta(&gwk)
            .ok_or_else(|| anyhow::anyhow!("missing '{gwk}'"))?;
        let um = store
            .meta(&uwk)
            .ok_or_else(|| anyhow::anyhow!("missing '{uwk}'"))?;
        let dm = store
            .meta(&dwk)
            .ok_or_else(|| anyhow::anyhow!("missing '{dwk}'"))?;
        let gw = bytes_to_fp16_raw(gm.dtype, &store.read_tensor(&gwk)?)?;
        let uw = bytes_to_fp16_raw(um.dtype, &store.read_tensor(&uwk)?)?;
        let dw = bytes_to_fp16_raw(dm.dtype, &store.read_tensor(&dwk)?)?;
        for (r, slot) in w13_per_rank.iter_mut().enumerate().take(tp) {
            let r_inter = r * inter_local;
            slot.extend_from_slice(row_slice_bytes(&gw, &gm.shape, 2, r_inter, inter_local)?);
            slot.extend_from_slice(row_slice_bytes(&uw, &um.shape, 2, r_inter, inter_local)?);
        }
        append_col_split_tp(&dw, hidden_size, moe_inter, 2, &mut w2_per_rank)?;
    }
    Ok(PreparedMoePayload::DenseExperts {
        canon_prefix: canon_mlp_prefix.to_string(),
        data: DenseMoeData {
            num_experts,
            hidden_size,
            inter_local,
            w13_per_rank,
            w2_per_rank,
        },
    })
}

pub(crate) fn prepare_packed3d_dense(
    store: &RawSafetensorsStore,
    base: &str,
    canon_mlp_prefix: &str,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    tp: usize,
) -> Result<PreparedMoePayload> {
    let inter_local = moe_inter / tp;
    let guk = if store.has(&format!("{base}.gate_up_proj")) {
        format!("{base}.gate_up_proj")
    } else {
        format!("{base}.gate_up_proj.weight")
    };
    let dk = if store.has(&format!("{base}.down_proj")) {
        format!("{base}.down_proj")
    } else {
        format!("{base}.down_proj.weight")
    };
    let gum = store
        .meta(&guk)
        .ok_or_else(|| anyhow::anyhow!("missing '{guk}'"))?;
    let dm = store
        .meta(&dk)
        .ok_or_else(|| anyhow::anyhow!("missing '{dk}'"))?;
    if gum.shape.len() != 3 || dm.shape.len() != 3 {
        bail!(
            "3D packed experts expected 3D shapes, got {:?} / {:?}",
            gum.shape,
            dm.shape
        );
    }
    let gu_raw = bytes_to_fp16_raw(gum.dtype, &store.read_tensor(&guk)?)?;
    let d_raw = bytes_to_fp16_raw(dm.dtype, &store.read_tensor(&dk)?)?;
    let gu_exp_bytes = 2 * moe_inter * hidden_size * 2;
    let d_exp_bytes = hidden_size * moe_inter * 2;
    let mut w13_per_rank: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * 2 * inter_local * hidden_size * 2))
        .collect();
    let mut w2_per_rank: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * hidden_size * inter_local * 2))
        .collect();
    for e in 0..num_experts {
        let gu_e = &gu_raw[e * gu_exp_bytes..(e + 1) * gu_exp_bytes];
        let gate_half = &gu_e[..moe_inter * hidden_size * 2];
        let up_half = &gu_e[moe_inter * hidden_size * 2..];
        let half_shape = [moe_inter, hidden_size];
        for (r, slot) in w13_per_rank.iter_mut().enumerate().take(tp) {
            let off = r * inter_local;
            slot.extend_from_slice(row_slice_bytes(
                gate_half,
                &half_shape,
                2,
                off,
                inter_local,
            )?);
            slot.extend_from_slice(row_slice_bytes(up_half, &half_shape, 2, off, inter_local)?);
        }
        let d_e = &d_raw[e * d_exp_bytes..(e + 1) * d_exp_bytes];
        append_col_split_tp(d_e, hidden_size, moe_inter, 2, &mut w2_per_rank)?;
    }
    Ok(PreparedMoePayload::DenseExperts {
        canon_prefix: canon_mlp_prefix.to_string(),
        data: DenseMoeData {
            num_experts,
            hidden_size,
            inter_local,
            w13_per_rank,
            w2_per_rank,
        },
    })
}

pub(crate) fn prepare_packed3d_fp8(
    store: &RawSafetensorsStore,
    base: &str,
    canon_mlp_prefix: &str,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    tp: usize,
) -> Result<PreparedMoePayload> {
    let inter_local = moe_inter / tp;
    let (guk, gusk) = if store.has(&format!("{base}.gate_up_proj_scale_inv")) {
        (
            format!("{base}.gate_up_proj"),
            format!("{base}.gate_up_proj_scale_inv"),
        )
    } else {
        (
            format!("{base}.gate_up_proj.weight"),
            format!("{base}.gate_up_proj.weight_scale_inv"),
        )
    };
    let (dk, dsk) = if store.has(&format!("{base}.down_proj_scale_inv")) {
        (
            format!("{base}.down_proj"),
            format!("{base}.down_proj_scale_inv"),
        )
    } else {
        (
            format!("{base}.down_proj.weight"),
            format!("{base}.down_proj.weight_scale_inv"),
        )
    };
    if !moe_inter.is_multiple_of(tp) {
        bail!("3D FP8 MoE moe_inter={moe_inter} not divisible by tp={tp}");
    }
    let gusm = store
        .meta(&gusk)
        .ok_or_else(|| anyhow::anyhow!("missing '{gusk}'"))?;
    let dsm = store
        .meta(&dsk)
        .ok_or_else(|| anyhow::anyhow!("missing '{dsk}'"))?;
    if gusm.shape.len() != 3 || dsm.shape.len() != 3 {
        bail!(
            "expected 3D FP8 MoE scale shapes, got gu={:?}, dn={:?}",
            gusm.shape,
            dsm.shape
        );
    }
    if gusm.shape[0] != num_experts || dsm.shape[0] != num_experts {
        bail!(
            "3D FP8 MoE scale expert count mismatch: gu={:?}, dn={:?}, expected {num_experts}",
            gusm.shape,
            dsm.shape
        );
    }
    let (gsr, gsc) = (gusm.shape[1], gusm.shape[2]);
    let (dsr, dsc) = (dsm.shape[1], dsm.shape[2]);
    let block_n = infer_fp8_block_size(2 * moe_inter, gsr);
    let block_k = infer_fp8_block_size(hidden_size, gsc);
    let dn_block_n = infer_fp8_block_size(hidden_size, dsr);
    let dn_block_k = infer_fp8_block_size(moe_inter, dsc);
    let gu_raw = store.read_tensor(&guk)?;
    let gus_f32 = bytes_to_f32_raw(gusm.dtype, &store.read_tensor(&gusk)?)?;
    let d_raw = store.read_tensor(&dk)?;
    let ds_f32 = bytes_to_f32_raw(dsm.dtype, &store.read_tensor(&dsk)?)?;
    let (gu_eb, gus_eb) = (2 * moe_inter * hidden_size, gsr * gsc * 4);
    let (d_eb, ds_eb) = (hidden_size * moe_inter, dsr * dsc * 4);

    let fp8_sliceable = (2 * moe_inter) == gsr * block_n
        && hidden_size == gsc * block_k
        && hidden_size == dsr * dn_block_n
        && moe_inter == dsc * dn_block_k
        && dn_block_n == block_n
        && dn_block_k == block_k
        && gsr.is_multiple_of(2 * tp)
        && dsc.is_multiple_of(tp)
        && inter_local.is_multiple_of(block_n)
        && inter_local.is_multiple_of(block_k)
        && hidden_size.is_multiple_of(block_n)
        && hidden_size.is_multiple_of(block_k);

    if !fp8_sliceable {
        let mut w13_per_rank: Vec<Vec<u8>> = (0..tp)
            .map(|_| Vec::with_capacity(num_experts * 2 * inter_local * hidden_size * 2))
            .collect();
        let mut w2_per_rank: Vec<Vec<u8>> = (0..tp)
            .map(|_| Vec::with_capacity(num_experts * hidden_size * inter_local * 2))
            .collect();
        let half_f16 = moe_inter * hidden_size * 2;
        for e in 0..num_experts {
            let gu_f16 = dequant_fp8_block_to_fp16(
                &gu_raw[e * gu_eb..(e + 1) * gu_eb],
                &gus_f32[e * gus_eb..(e + 1) * gus_eb],
                2 * moe_inter,
                hidden_size,
                gsr,
                gsc,
            )?;
            for (r, slot) in w13_per_rank.iter_mut().enumerate().take(tp) {
                slot.extend_from_slice(row_slice_bytes(
                    &gu_f16[..half_f16],
                    &[moe_inter, hidden_size],
                    2,
                    r * inter_local,
                    inter_local,
                )?);
                slot.extend_from_slice(row_slice_bytes(
                    &gu_f16[half_f16..],
                    &[moe_inter, hidden_size],
                    2,
                    r * inter_local,
                    inter_local,
                )?);
            }
            let d_f16 = dequant_fp8_block_to_fp16(
                &d_raw[e * d_eb..(e + 1) * d_eb],
                &ds_f32[e * ds_eb..(e + 1) * ds_eb],
                hidden_size,
                moe_inter,
                dsr,
                dsc,
            )?;
            append_col_split_tp(&d_f16, hidden_size, moe_inter, 2, &mut w2_per_rank)?;
        }
        return Ok(PreparedMoePayload::DenseExperts {
            canon_prefix: canon_mlp_prefix.to_string(),
            data: DenseMoeData {
                num_experts,
                hidden_size,
                inter_local,
                w13_per_rank,
                w2_per_rank,
            },
        });
    }

    let (nb_local, kb_h, nb_h, kb_local) = (
        inter_local / block_n,
        hidden_size / block_k,
        hidden_size / block_n,
        inter_local / block_k,
    );
    let mut w13_w: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let mut w13_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let mut w2_w: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let mut w2_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let (half_w, half_s) = (moe_inter * hidden_size, (nb_local * tp) * kb_h * 4);
    for e in 0..num_experts {
        let gu_e = &gu_raw[e * gu_eb..(e + 1) * gu_eb];
        let gus_e = &gus_f32[e * gus_eb..(e + 1) * gus_eb];
        for r in 0..tp {
            w13_w[r].extend_from_slice(row_slice_bytes(
                &gu_e[..half_w],
                &[moe_inter, hidden_size],
                1,
                r * inter_local,
                inter_local,
            )?);
            w13_w[r].extend_from_slice(row_slice_bytes(
                &gu_e[half_w..],
                &[moe_inter, hidden_size],
                1,
                r * inter_local,
                inter_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &gus_e[..half_s],
                &[nb_local * tp, kb_h],
                4,
                r * nb_local,
                nb_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &gus_e[half_s..],
                &[nb_local * tp, kb_h],
                4,
                r * nb_local,
                nb_local,
            )?);
        }
        append_col_split_tp(
            &d_raw[e * d_eb..(e + 1) * d_eb],
            hidden_size,
            moe_inter,
            1,
            &mut w2_w,
        )?;
        append_col_split_tp(
            &ds_f32[e * ds_eb..(e + 1) * ds_eb],
            nb_h,
            kb_local * tp,
            4,
            &mut w2_s,
        )?;
    }
    let dims = Fp8MoeDims {
        num_experts,
        tp,
        hidden_size,
        moe_inter,
        inter_local,
        nb_local,
        kb_h,
        nb_h,
        kb_local,
        w13_nbytes: (num_experts * 2 * inter_local * hidden_size) as u64,
        w2_nbytes: (num_experts * hidden_size * inter_local) as u64,
    };
    Ok(PreparedMoePayload::Fp8Block {
        canon_prefix: canon_mlp_prefix.to_string(),
        dims,
        chunks: vec![Fp8MoeChunk {
            w13_w,
            w13_s,
            w2_w,
            w2_s,
        }],
    })
}

pub(crate) fn prepare_packed3d_nvfp4(
    store: &RawSafetensorsStore,
    base: &str,
    canon_mlp_prefix: &str,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    tp: usize,
) -> Result<PreparedMoePayload> {
    let inter_local = moe_inter / tp;
    let (guck, gusk) = if store.has(&format!("{base}.gate_up_proj_packed")) {
        (
            format!("{base}.gate_up_proj_packed"),
            format!("{base}.gate_up_proj_scale"),
        )
    } else {
        (
            format!("{base}.gate_up_proj.weight_packed"),
            format!("{base}.gate_up_proj.weight_scale"),
        )
    };
    let (dck, dsk) = if store.has(&format!("{base}.down_proj_packed")) {
        (
            format!("{base}.down_proj_packed"),
            format!("{base}.down_proj_scale"),
        )
    } else {
        (
            format!("{base}.down_proj.weight_packed"),
            format!("{base}.down_proj.weight_scale"),
        )
    };
    let (guc, gus, dc, ds) = (
        store.read_tensor(&guck)?,
        store.read_tensor(&gusk)?,
        store.read_tensor(&dck)?,
        store.read_tensor(&dsk)?,
    );
    let mut w13_c: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let mut w13_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let mut w2_c: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let mut w2_s: Vec<Vec<u8>> = (0..tp).map(|_| Vec::new()).collect();
    let (guc_eb, gus_eb) = (
        2 * moe_inter * (hidden_size / 2),
        2 * moe_inter * (hidden_size / 16),
    );
    let (dc_eb, ds_eb) = (
        hidden_size * (moe_inter / 2),
        hidden_size * (moe_inter / 16),
    );
    let (hc, hs) = (
        moe_inter * (hidden_size / 2),
        moe_inter * (hidden_size / 16),
    );
    for e in 0..num_experts {
        let c_e = &guc[e * guc_eb..(e + 1) * guc_eb];
        let s_e = &gus[e * gus_eb..(e + 1) * gus_eb];
        for r in 0..tp {
            w13_c[r].extend_from_slice(row_slice_bytes(
                &c_e[..hc],
                &[moe_inter, hidden_size / 2],
                1,
                r * inter_local,
                inter_local,
            )?);
            w13_c[r].extend_from_slice(row_slice_bytes(
                &c_e[hc..],
                &[moe_inter, hidden_size / 2],
                1,
                r * inter_local,
                inter_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &s_e[..hs],
                &[moe_inter, hidden_size / 16],
                1,
                r * inter_local,
                inter_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &s_e[hs..],
                &[moe_inter, hidden_size / 16],
                1,
                r * inter_local,
                inter_local,
            )?);
        }
        append_col_split_tp(
            &dc[e * dc_eb..(e + 1) * dc_eb],
            hidden_size,
            moe_inter / 2,
            1,
            &mut w2_c,
        )?;
        append_col_split_tp(
            &ds[e * ds_eb..(e + 1) * ds_eb],
            hidden_size,
            moe_inter / 16,
            1,
            &mut w2_s,
        )?;
    }
    let read_vec_scale = |k_s2: &str, k_gs: &str| -> Result<Vec<f32>> {
        if let Some(m) = store.meta(k_s2) {
            let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(k_s2)?)?;
            let vals: Vec<f32> = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(if vals.len() == num_experts {
                vals
            } else {
                vec![vals.first().copied().unwrap_or(1.0); num_experts]
            })
        } else if let Some(m) = store.meta(k_gs) {
            let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(k_gs)?)?;
            let vals: Vec<f32> = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| {
                    let v = f32::from_le_bytes(*c);
                    if v != 0.0 { 1.0 / v } else { 1.0 }
                })
                .collect();
            Ok(if vals.len() == num_experts {
                vals
            } else {
                vec![vals.first().copied().unwrap_or(1.0); num_experts]
            })
        } else {
            Ok(vec![1.0f32; num_experts])
        }
    };
    let w13_g = read_vec_scale(
        &format!("{base}.gate_up_proj.weight_scale_2"),
        &format!("{base}.gate_up_proj.weight_global_scale"),
    )?;
    let w2_g = read_vec_scale(
        &format!("{base}.down_proj.weight_scale_2"),
        &format!("{base}.down_proj.weight_global_scale"),
    )?;
    let dims = Nvfp4MoeDims {
        num_experts,
        tp,
        hidden_size,
        moe_inter,
        inter_local,
        w13_c_nbytes: (num_experts * 2 * inter_local * (hidden_size / 2)) as u64,
        w13_s_nbytes: (num_experts * 2 * inter_local * (hidden_size / 16)) as u64,
        w2_c_nbytes: (num_experts * hidden_size * (inter_local / 2)) as u64,
        w2_s_nbytes: (num_experts * hidden_size * (inter_local / 16)) as u64,
    };
    Ok(PreparedMoePayload::Nvfp4 {
        canon_prefix: canon_mlp_prefix.to_string(),
        dims,
        chunks: vec![Nvfp4MoeChunk {
            w13_c,
            w13_s,
            w13_g,
            w2_c,
            w2_s,
            w2_g,
        }],
    })
}

pub(crate) fn prepare_dense_mlp_only(
    store: &RawSafetensorsStore,
    src_mlp_prefix: &str,
    canon_mlp_prefix: &str,
    hidden_size: usize,
    tp: usize,
) -> Result<PreparedMoePayload> {
    let gk = format!("{src_mlp_prefix}.gate_proj.weight");
    let uk = format!("{src_mlp_prefix}.up_proj.weight");
    let dk = format!("{src_mlp_prefix}.down_proj.weight");
    let gm = store
        .meta(&gk)
        .ok_or_else(|| anyhow::anyhow!("missing '{gk}'"))?;
    let um = store
        .meta(&uk)
        .ok_or_else(|| anyhow::anyhow!("missing '{uk}'"))?;
    let dm = store
        .meta(&dk)
        .ok_or_else(|| anyhow::anyhow!("missing '{dk}'"))?;
    let dense_inter = gm.shape[0];
    if !dense_inter.is_multiple_of(tp) {
        bail!("dense MLP inter {dense_inter} not divisible by tp={tp}");
    }
    let d_local = dense_inter / tp;
    let gw = bytes_to_fp16_raw(gm.dtype, &store.read_tensor(&gk)?)?;
    let uw = bytes_to_fp16_raw(um.dtype, &store.read_tensor(&uk)?)?;
    let dw = bytes_to_fp16_raw(dm.dtype, &store.read_tensor(&dk)?)?;
    let mut gate_up_per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let mut buf = Vec::with_capacity(2 * d_local * hidden_size * 2);
        buf.extend_from_slice(row_slice_bytes(&gw, &gm.shape, 2, r * d_local, d_local)?);
        buf.extend_from_slice(row_slice_bytes(&uw, &um.shape, 2, r * d_local, d_local)?);
        gate_up_per_rank.push(buf);
    }
    let mut down_per_rank: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(hidden_size * d_local * 2))
        .collect();
    append_col_split_tp(&dw, hidden_size, dense_inter, 2, &mut down_per_rank)?;
    Ok(PreparedMoePayload::DenseMlp {
        canon_prefix: canon_mlp_prefix.to_string(),
        inter_local: d_local,
        hidden_size,
        gate_up_per_rank,
        down_per_rank,
    })
}
