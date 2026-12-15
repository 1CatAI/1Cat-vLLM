// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Per-rank GGUF hybrid layer emitters: replicated norms/HC/QSA indexers,
// GDN linear attention, 3D MoE experts, and shared expert projections.

use anyhow::{Result, bail};

use crate::gguf::{dequant_to_f16, f16_to_f32};
use crate::pack_ops::concat_rows;
use crate::source::{SourceDtype, WeightSource};

use super::can_pack_native_gguf;
use super::writer::{RankCtx, dequant_row_slice_fp16, emit_gguf_mlp_gate_up, u16_to_le_bytes};

pub(super) fn emit_layer_replicated(ctx: &mut RankCtx<'_>, i: usize) -> Result<()> {
    let gn = ctx.spec.gemma_rms_norm;
    if ctx.src.meta(&format!("blk.{i}.attn_norm.weight")).is_some() {
        ctx.emit_rep_fp16(
            &format!("blk.{i}.attn_norm.weight"),
            &format!("layers.{i}.input_layernorm.weight"),
            gn,
        )?;
    }
    if let Some(fk) = [
        format!("blk.{i}.ffn_norm.weight"),
        format!("blk.{i}.post_attention_norm.weight"),
    ]
    .into_iter()
    .find(|k| ctx.src.meta(k).is_some())
    {
        ctx.emit_rep_fp16(
            &fk,
            &format!("layers.{i}.post_attention_layernorm.weight"),
            gn,
        )?;
    }
    for (gg, canon, sub_one) in [
        (
            format!("blk.{i}.attn_q_norm.weight"),
            format!("layers.{i}.self_attn.q_norm.weight"),
            gn,
        ),
        (
            format!("blk.{i}.attn_k_norm.weight"),
            format!("layers.{i}.self_attn.k_norm.weight"),
            gn,
        ),
        // GDN `ssm_norm.weight` is NOT Gemma 1+w in llama.cpp (`qwen35.py:251`).
        (
            format!("blk.{i}.ssm_norm.weight"),
            format!("layers.{i}.linear_attn.norm.weight"),
            false,
        ),
        (
            format!("blk.{i}.attn_output.bias"),
            format!("layers.{i}.self_attn.o_proj.bias"),
            false,
        ),
        (
            format!("blk.{i}.ffn_down.bias"),
            format!("layers.{i}.mlp.down_proj.bias"),
            false,
        ),
        (
            format!("blk.{i}.ffn_gate_inp.weight"),
            format!("layers.{i}.mlp.gate.weight"),
            false,
        ),
        (
            format!("blk.{i}.indexer.q_norm.weight"),
            format!("layers.{i}.self_attn.indexer.q_layernorm.weight"),
            gn,
        ),
        (
            format!("blk.{i}.indexer.k_norm.weight"),
            format!("layers.{i}.self_attn.indexer.k_layernorm.weight"),
            gn,
        ),
    ] {
        if ctx.src.meta(&gg).is_some() {
            ctx.emit_rep_fp16(&gg, &canon, sub_one)?;
        }
    }
    // Shared-expert gate (normalize 1D [H] -> 2D [1, H] for LinearWeight).
    let sh_gate = format!("blk.{i}.ffn_gate_inp_shexp.weight");
    if let Some(m) = ctx.src.meta(&sh_gate) {
        let shape = if m.shape.len() == 1 {
            vec![1, m.shape[0] as i64]
        } else {
            m.shape.iter().map(|&d| d as i64).collect()
        };
        ctx.emit_rep_fp16_shaped(
            &sh_gate,
            &format!("layers.{i}.mlp.shared_expert_gate.weight"),
            shape,
            false,
        )?;
    }
    // Optional QSA indexer Q/K projection pair (concatenated into FP16 index_qk_proj).
    let (iq, ik) = (
        format!("blk.{i}.indexer.q_proj.weight"),
        format!("blk.{i}.indexer.k_proj.weight"),
    );
    if let (Some(qm), Some(km)) = (ctx.src.meta(&iq), ctx.src.meta(&ik)) {
        let (rows, cols) = (qm.shape[0] + km.shape[0], qm.shape[1]);
        let nbytes = (rows * cols * 2) as u64;
        let shape = vec![rows as i64, cols as i64];
        let canon = format!("layers.{i}.self_attn.indexer.index_qk_proj.weight");
        if ctx.writer.omits_replicated_bytes() {
            ctx.add_rep(canon, None, "fp16", "row_major", shape, nbytes)?;
        } else {
            let mut merged = u16_to_le_bytes(&ctx.src.read_tensor_f16(&iq)?);
            merged.extend_from_slice(&u16_to_le_bytes(&ctx.src.read_tensor_f16(&ik)?));
            ctx.add_rep(canon, Some(&merged), "fp16", "row_major", shape, nbytes)?;
        }
    }
    // Per-layer Hyper-Connections (unmerged or merged `hc_{attn,ffn}_down_inject.weight`).
    for (branch, module) in [
        ("attn", "attn_hyper_connection"),
        ("ffn", "mlp_hyper_connection"),
    ] {
        for (raw, target, is_norm) in [
            ("norm", "hc_norm", true),
            ("down", "input_mix_weight_down", false),
            ("up", "input_mix_weight_up", false),
            ("inject", "block_inject_weight", false),
        ] {
            let gk = format!("blk.{i}.hc_{branch}_{raw}.weight");
            if ctx.src.meta(&gk).is_some() {
                ctx.emit_rep_fp16(
                    &gk,
                    &format!("layers.{i}.{module}.{target}.weight"),
                    is_norm && gn,
                )?;
            }
        }
        let merged = format!("blk.{i}.hc_{branch}_down_inject.weight");
        let (lr, hc) = (ctx.spec.hc_lowrank, ctx.spec.hc_count);
        if let Some(mm) = ctx.src.meta(&merged)
            && mm.shape.len() == 2
            && mm.shape[0] == lr + hc
        {
            ctx.emit_rep_row_slice_fp16(
                &merged,
                0,
                lr,
                &format!("layers.{i}.{module}.input_mix_weight_down.weight"),
            )?;
            ctx.emit_rep_row_slice_fp16(
                &merged,
                lr,
                hc,
                &format!("layers.{i}.{module}.block_inject_weight.weight"),
            )?;
        }
    }
    Ok(())
}

pub(super) fn emit_gguf_gdn_layer(ctx: &mut RankCtx<'_>, layer: usize) -> Result<()> {
    let s = ctx.spec;
    let k_heads = s.linear_num_key_heads;
    let v_heads = s.linear_num_value_heads;
    let k_dim = s.linear_key_head_dim;
    let v_dim = s.linear_value_head_dim;
    if k_heads == 0 || !v_heads.is_multiple_of(k_heads) {
        bail!("GGUF GDN layer {layer} invalid head ratio: v_heads={v_heads}, k_heads={k_heads}");
    }
    let repeat = v_heads / k_heads;
    let q_tot = k_heads * k_dim;
    let v_tot = v_heads * v_dim;
    let k_loc = q_tot / ctx.tp;
    let v_loc = v_tot / ctx.tp;
    let r = ctx.rank;

    let merged_qkvz = format!("blk.{layer}.attn_qkv_gate.weight");
    let (qkv_k, z_k) = (
        format!("blk.{layer}.attn_qkv.weight"),
        format!("blk.{layer}.attn_gate.weight"),
    );
    let (src_qkv, src_z, z_base) = if ctx.src.meta(&merged_qkvz).is_some() {
        (
            merged_qkvz.as_str(),
            merged_qkvz.as_str(),
            2 * q_tot + v_tot,
        )
    } else {
        (qkv_k.as_str(), z_k.as_str(), 0)
    };
    let mut qkv_slices = Vec::with_capacity(2 + (v_heads / ctx.tp));
    qkv_slices.push((src_qkv, r * k_loc, k_loc));
    qkv_slices.push((src_qkv, q_tot + r * k_loc, k_loc));
    qkv_slices.extend(untiled_gdn_row_slices(
        src_qkv,
        2 * q_tot,
        k_heads,
        repeat,
        v_dim,
        r,
        ctx.tp,
    ));
    ctx.emit_row_concat(
        &format!("layers.{layer}.linear_attn.in_proj_qkv.weight"),
        &qkv_slices,
    )?;
    let z_slices = untiled_gdn_row_slices(src_z, z_base, k_heads, repeat, v_dim, r, ctx.tp);
    ctx.emit_row_concat(
        &format!("layers.{layer}.linear_attn.in_proj_z.weight"),
        &z_slices,
    )?;

    let merged_ba = format!("blk.{layer}.ssm_beta_alpha.weight");
    let (b_k, a_k, a_base) = if ctx.src.meta(&merged_ba).is_some() {
        (merged_ba.clone(), merged_ba, v_heads)
    } else {
        (
            format!("blk.{layer}.ssm_beta.weight"),
            format!("blk.{layer}.ssm_alpha.weight"),
            0,
        )
    };
    let b_slices = untiled_gdn_row_slices(&b_k, 0, k_heads, repeat, 1, r, ctx.tp);
    let a_slices = untiled_gdn_row_slices(&a_k, a_base, k_heads, repeat, 1, r, ctx.tp);
    ctx.emit_row_concat(
        &format!("layers.{layer}.linear_attn.in_proj_b.weight"),
        &b_slices,
    )?;
    ctx.emit_row_concat(
        &format!("layers.{layer}.linear_attn.in_proj_a.weight"),
        &a_slices,
    )?;

    // `conv1d.weight`: [2*k_loc + v_loc, kernel] FP16 (V-part untiled from [repeat, k_heads, v_dim])
    let ck = format!("blk.{layer}.ssm_conv1d.weight");
    let ccols = *ctx.req_meta(&ck)?.shape.last().unwrap_or(&4);
    let mut conv_parts = Vec::with_capacity(2 + (v_heads / ctx.tp));
    conv_parts.push(dequant_row_slice_fp16(ctx.src, &ck, r * k_loc, k_loc)?);
    conv_parts.push(dequant_row_slice_fp16(
        ctx.src,
        &ck,
        q_tot + r * k_loc,
        k_loc,
    )?);
    for &(_, start, count) in
        &untiled_gdn_row_slices(&ck, 2 * q_tot, k_heads, repeat, v_dim, r, ctx.tp)
    {
        conv_parts.push(dequant_row_slice_fp16(ctx.src, &ck, start, count)?);
    }
    let conv_refs: Vec<&[u8]> = conv_parts.iter().map(Vec::as_slice).collect();
    let c_merged = concat_rows(&conv_refs);
    ctx.add_sharded(
        format!("layers.{layer}.linear_attn.conv1d.weight"),
        &c_merged,
        "fp16",
        "row_major",
        vec![(2 * k_loc + v_loc) as i64, ccols as i64],
    )?;

    // `A_log` & `dt_bias`: [nv_loc] FP32 (`ssm_a` stores `-exp(A_log)` in llama.cpp GGUFs,
    // and both vectors use head-major `[repeat, k_heads]` tiling when `repeat > 1`).
    let a_key = if ctx.src.meta(&format!("blk.{layer}.ssm_a")).is_some() {
        format!("blk.{layer}.ssm_a")
    } else {
        format!("blk.{layer}.ssm_a.weight")
    };
    emit_gdn_vec_f32(
        ctx,
        &a_key,
        &format!("layers.{layer}.linear_attn.A_log"),
        k_heads,
        repeat,
        true,
    )?;
    emit_gdn_vec_f32(
        ctx,
        &format!("blk.{layer}.ssm_dt.bias"),
        &format!("layers.{layer}.linear_attn.dt_bias"),
        k_heads,
        repeat,
        false,
    )?;
    let out_key = format!("blk.{layer}.ssm_out.weight");
    let out_canon = format!("layers.{layer}.linear_attn.out_proj.weight");
    if repeat <= 1 {
        ctx.emit_col_slice(&out_key, &out_canon)
    } else {
        emit_gdn_untiled_out_proj(ctx, &out_key, &out_canon, k_heads, repeat, v_dim)
    }
}

/// Maps `llama.cpp` GDN head-major tiled order `[repeat, k_heads, head_rows]` back to
/// HuggingFace / 1Cat group-major order `[k_heads, repeat, head_rows]` for rank `rank`.
fn untiled_gdn_row_slices(
    src_key: &str,
    base: usize,
    k_heads: usize,
    repeat: usize,
    head_rows: usize,
    rank: usize,
    tp: usize,
) -> Vec<(&str, usize, usize)> {
    let k_loc_heads = k_heads / tp;
    if repeat <= 1 {
        let count = k_loc_heads * head_rows;
        return vec![(src_key, base + rank * count, count)];
    }
    let mut slices = Vec::with_capacity(k_loc_heads * repeat);
    for g in (rank * k_loc_heads)..((rank + 1) * k_loc_heads) {
        for h in 0..repeat {
            slices.push((src_key, base + (h * k_heads + g) * head_rows, head_rows));
        }
    }
    slices
}

fn emit_gdn_untiled_out_proj(
    ctx: &mut RankCtx<'_>,
    gguf_key: &str,
    canon: &str,
    k_heads: usize,
    repeat: usize,
    v_dim: usize,
) -> Result<()> {
    let meta = ctx.req_meta(gguf_key)?.clone();
    let expected_cols = k_heads * repeat * v_dim;
    if meta.shape.len() != 2 || meta.shape[1] != expected_cols {
        bail!(
            "GGUF GDN '{gguf_key}' expected 2D shape [hidden, {expected_cols}], got {:?}",
            meta.shape
        );
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1]);
    let k_loc_heads = k_heads / ctx.tp;
    let v_loc = k_loc_heads * repeat * v_dim;
    let mut col_starts = Vec::with_capacity(k_loc_heads * repeat);
    for g in (ctx.rank * k_loc_heads)..((ctx.rank + 1) * k_loc_heads) {
        for h in 0..repeat {
            col_starts.push((h * k_heads + g) * v_dim);
        }
    }
    let strip_rows = 64usize.min(rows.max(1));

    // Preserve native GGML blocks when `v_dim` is a multiple of the format's block size
    // (e.g., Q8_0/Q4_0/IQ4_NL with blk=32 and v_dim=128).
    if let Some(tag) = can_pack_native_gguf(meta.dtype, 0, v_dim) {
        let blk = meta.dtype.block_elements();
        let blk_bytes = meta.dtype.block_bytes();
        let src_row_bytes = meta.dtype.row_bytes(cols)?;
        let seg_bytes = meta.dtype.row_bytes(v_dim)?;
        let dst_row_bytes = meta.dtype.row_bytes(v_loc)?;
        let mut out = vec![0u8; rows * dst_row_bytes];
        let mut row = 0usize;
        while row < rows {
            let n = (rows - row).min(strip_rows);
            let raw = ctx.src.read_row_slice(gguf_key, row, n)?;
            for i in 0..n {
                let src_row = &raw[i * src_row_bytes..(i + 1) * src_row_bytes];
                let dst_row = &mut out[(row + i) * dst_row_bytes..(row + i + 1) * dst_row_bytes];
                for (seg_idx, &col_start) in col_starts.iter().enumerate() {
                    let src_off = (col_start / blk) * blk_bytes;
                    let dst_off = seg_idx * seg_bytes;
                    dst_row[dst_off..dst_off + seg_bytes]
                        .copy_from_slice(&src_row[src_off..src_off + seg_bytes]);
                }
            }
            row += n;
        }
        return ctx.add_sharded(
            canon,
            &out,
            tag,
            "gguf_native",
            vec![rows as i64, v_loc as i64],
        );
    }

    // Superblock formats with blk > v_dim (e.g., IQ4_XS/IQ3_S/Q4_K blk=256, v_dim=128)
    // cross head boundaries inside one block -> dequantize strips to FP16 and untile columns.
    let mut out = vec![0u8; rows * v_loc * 2];
    let mut strip_f16 = vec![0u16; strip_rows * cols];
    let mut row = 0usize;
    while row < rows {
        let n = (rows - row).min(strip_rows);
        let raw = ctx.src.read_row_slice(gguf_key, row, n)?;
        let f16_slice = &mut strip_f16[..n * cols];
        dequant_to_f16(meta.dtype, &raw, f16_slice)?;
        for i in 0..n {
            let src_row = &f16_slice[i * cols..(i + 1) * cols];
            let dst_base = (row + i) * v_loc * 2;
            for (seg_idx, &col_start) in col_starts.iter().enumerate() {
                let dst_off = dst_base + seg_idx * v_dim * 2;
                for (j, &h) in src_row[col_start..col_start + v_dim].iter().enumerate() {
                    out[dst_off + j * 2..dst_off + j * 2 + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        row += n;
    }
    ctx.add_sharded(
        canon,
        &out,
        "fp16",
        "row_major",
        vec![rows as i64, v_loc as i64],
    )
}

fn emit_gdn_vec_f32(
    ctx: &mut RankCtx<'_>,
    gguf_key: &str,
    canon: &str,
    k_heads: usize,
    repeat: usize,
    restore_a_log: bool,
) -> Result<()> {
    let meta = ctx.req_meta(gguf_key)?;
    let all_f32: Vec<f32> = if meta.dtype == SourceDtype::F32 {
        ctx.src
            .read_tensor_vec(gguf_key)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    } else {
        ctx.src
            .read_tensor_f16(gguf_key)?
            .iter()
            .map(|&h| f16_to_f32(h))
            .collect()
    };
    let total = k_heads * repeat;
    if total > all_f32.len() {
        bail!(
            "GDN vector '{gguf_key}' expected at least {total} elems (k={k_heads}, r={repeat}), got {}",
            all_f32.len()
        );
    }
    let k_loc_heads = k_heads / ctx.tp;
    let count = k_loc_heads * repeat;
    let all_neg = restore_a_log && !all_f32.is_empty() && all_f32.iter().all(|&v| v < 0.0);
    let mut bytes = Vec::with_capacity(count * 4);
    for g in (ctx.rank * k_loc_heads)..((ctx.rank + 1) * k_loc_heads) {
        for h in 0..repeat {
            let v = all_f32[h * k_heads + g];
            bytes.extend_from_slice(&(if all_neg { (-v).ln() } else { v }).to_le_bytes());
        }
    }
    ctx.add_sharded(canon, &bytes, "fp32", "row_major", vec![count as i64])
}

pub(super) fn emit_gguf_moe_experts(ctx: &mut RankCtx<'_>, layer: usize) -> Result<()> {
    let (gk, uk, dk) = (
        format!("blk.{layer}.ffn_gate_exps.weight"),
        format!("blk.{layer}.ffn_up_exps.weight"),
        format!("blk.{layer}.ffn_down_exps.weight"),
    );
    let (gm, um, dm) = (
        ctx.req_meta(&gk)?.clone(),
        ctx.req_meta(&uk)?.clone(),
        ctx.req_meta(&dk)?.clone(),
    );
    if gm.shape.len() != 3 || um.shape.len() != 3 || dm.shape.len() != 3 {
        bail!("GGUF MoE experts in layer {layer} must be 3D tensors");
    }
    let (e_cnt, inter, hidden) = (gm.shape[0], gm.shape[1], gm.shape[2]);
    if um.shape != [e_cnt, inter, hidden] || dm.shape != [e_cnt, hidden, inter] {
        bail!(
            "GGUF MoE shape mismatch in layer {layer}: gate={:?} up={:?} down={:?}",
            gm.shape,
            um.shape,
            dm.shape
        );
    }
    if !inter.is_multiple_of(ctx.tp) {
        bail!("GGUF MoE inter={inter} not divisible by tp={}", ctx.tp);
    }
    let inter_loc = inter / ctx.tp;
    let start = ctx.rank * inter_loc;
    let w13_tag = (gm.dtype == um.dtype)
        .then(|| can_pack_native_gguf(gm.dtype, 0, hidden))
        .flatten();
    let w2_tag = can_pack_native_gguf(dm.dtype, start, inter_loc);
    let (w13_shape, w2_shape) = (
        vec![e_cnt as i64, (2 * inter_loc) as i64, hidden as i64],
        vec![e_cnt as i64, hidden as i64, inter_loc as i64],
    );

    if let (Some(t13), Some(t2)) = (w13_tag, w2_tag) {
        let mut w13_buf = Vec::with_capacity(e_cnt * 2 * inter_loc * gm.dtype.row_bytes(hidden)?);
        let mut w2_buf = Vec::with_capacity(e_cnt * hidden * dm.dtype.row_bytes(inter_loc)?);
        for e in 0..e_cnt {
            w13_buf.extend_from_slice(&ctx.src.read_expert_row_slice(&gk, e, start, inter_loc)?);
            w13_buf.extend_from_slice(&ctx.src.read_expert_row_slice(&uk, e, start, inter_loc)?);
            w2_buf.extend_from_slice(&ctx.src.read_expert_col_slice(&dk, e, start, inter_loc)?);
        }
        ctx.add_sharded(
            format!("layers.{layer}.mlp.experts.w13.weight"),
            &w13_buf,
            t13,
            "gguf_native",
            w13_shape,
        )?;
        return ctx.add_sharded(
            format!("layers.{layer}.mlp.experts.w2.weight"),
            &w2_buf,
            t2,
            "gguf_native",
            w2_shape,
        );
    }

    // Fallback: dequant both W13 and W2 to FP16 when K_local breaks GGML block alignment.
    let mut w13_fp16 = Vec::with_capacity(e_cnt * 2 * inter_loc * hidden * 2);
    let mut tmp = vec![0u16; inter_loc * hidden];
    for e in 0..e_cnt {
        dequant_to_f16(
            gm.dtype,
            &ctx.src.read_expert_row_slice(&gk, e, start, inter_loc)?,
            &mut tmp,
        )?;
        w13_fp16.extend_from_slice(&u16_to_le_bytes(&tmp));
        dequant_to_f16(
            um.dtype,
            &ctx.src.read_expert_row_slice(&uk, e, start, inter_loc)?,
            &mut tmp,
        )?;
        w13_fp16.extend_from_slice(&u16_to_le_bytes(&tmp));
    }
    ctx.add_sharded(
        format!("layers.{layer}.mlp.experts.w13.weight"),
        &w13_fp16,
        "fp16",
        "row_major",
        w13_shape,
    )?;

    let mut w2_fp16 = Vec::with_capacity(e_cnt * hidden * inter_loc * 2);
    let mut exp_f16 = vec![0u16; hidden * inter];
    for e in 0..e_cnt {
        dequant_to_f16(
            dm.dtype,
            &ctx.src.read_expert_row_slice(&dk, e, 0, hidden)?,
            &mut exp_f16,
        )?;
        for r in 0..hidden {
            for &h in &exp_f16[r * inter + start..r * inter + start + inter_loc] {
                w2_fp16.extend_from_slice(&h.to_le_bytes());
            }
        }
    }
    ctx.add_sharded(
        format!("layers.{layer}.mlp.experts.w2.weight"),
        &w2_fp16,
        "fp16",
        "row_major",
        w2_shape,
    )
}

pub(super) fn emit_gguf_shared_expert(ctx: &mut RankCtx<'_>, layer: usize) -> Result<()> {
    let (gk, uk, dk) = (
        format!("blk.{layer}.ffn_gate_shexp.weight"),
        format!("blk.{layer}.ffn_up_shexp.weight"),
        format!("blk.{layer}.ffn_down_shexp.weight"),
    );
    if ctx.src.meta(&gk).is_none() || ctx.src.meta(&uk).is_none() || ctx.src.meta(&dk).is_none() {
        return Ok(());
    }
    emit_gguf_mlp_gate_up(ctx, &gk, &uk, &format!("layers.{layer}.mlp.shared_expert"))?;
    ctx.emit_col_slice(
        &dk,
        &format!("layers.{layer}.mlp.shared_expert.down_proj.weight"),
    )
}
