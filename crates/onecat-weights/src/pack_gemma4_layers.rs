// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 TP-sharded layer, heterogeneous attention (sliding/full, K=V,
// YOCO KV sharing), double-wide GeGLU MLP, 3D/2D MoE experts (FP16/BF16/FP8/NVFP4/WNA16),
// and Q-only MTP emission helpers.

use anyhow::{Result, bail};

use super::moe::emit_gemma4_moe_experts;
use crate::gguf_dequant::f32_to_f16;
use crate::hf_linear::{
    LinearFmt, RankCtx, ShardMode, detect_linear_fmt, emit_fp16_tensor, emit_fused_gate_up,
    emit_sharded_linear, has_linear,
};
use crate::onecw_writer::OnecwWriter;
use crate::pack_gemma4::{Gemma4PackOptions, Gemma4ResolvedSpec};
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16, concat_rows};
use crate::pack_wna16::{
    Wna16Config, Wna16Linear, concat_wna16, dequant_wna16_to_f32, emit_wna16, extract_wna16_linear,
};
use crate::source::WeightSource;

/// Reads `per_expert_scale` (`.router.per_expert_scale` or `.moe.per_expert_scale`), default 1.0.
pub(super) fn read_per_expert_scale_f32(
    src: &dyn WeightSource,
    layer_prefix: &str,
    num_experts: usize,
) -> Result<Vec<f32>> {
    for suf in ["router.per_expert_scale", "moe.per_expert_scale"] {
        let key = format!("{layer_prefix}.{suf}");
        if let Some(meta) = src.meta(&key) {
            let f32_b = bytes_to_f32(meta.dtype, &src.read_tensor_vec(&key)?)?;
            let vals: Vec<f32> = f32_b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            if vals.len() != num_experts {
                bail!("'{key}' len {} != num_experts {num_experts}", vals.len());
            }
            return Ok(vals);
        }
    }
    Ok(vec![1.0f32; num_experts])
}

/// Executes Phase 2 (TP-sharded tensors) across all rank writers.
pub(super) fn emit_sharded_phase(
    src: &dyn WeightSource,
    spec: &Gemma4ResolvedSpec,
    opts: &Gemma4PackOptions,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    let tp = opts.tp_size;
    let wna16 = spec.wna16_cfg.as_ref();

    if spec.lm_head_sharded
        && let Some(ref lp) = spec.lm_head_prefix
    {
        for (rank, w) in writers.iter_mut().enumerate() {
            let ctx = RankCtx {
                rank,
                tp_size: tp,
                prepack_qpn2: opts.prepack_qpn2,
            };
            emit_gemma4_linear(w, src, lp, "lm_head", ShardMode::Col, ctx, None, wna16)?;
        }
    }

    let first_shared = spec
        .meta
        .num_hidden_layers
        .saturating_sub(spec.meta.num_kv_shared_layers);
    for i in 0..spec.meta.num_hidden_layers {
        let lp = format!("{}.layers.{i}", spec.prefix);
        let is_full = spec
            .meta
            .layer_types
            .get(i)
            .is_some_and(|s| s == "full_attention");
        let is_kv_shared = spec.meta.num_kv_shared_layers > 0 && i >= first_shared;
        let is_k_eq_v = is_full && spec.meta.attention_k_eq_v;
        let kv_heads = if is_full {
            spec.meta.num_global_key_value_heads
        } else {
            spec.meta.num_key_value_heads
        };
        let has_v = has_gemma4_linear(src, &format!("{lp}.self_attn.v_proj"), wna16);

        for (rank, w) in writers.iter_mut().enumerate() {
            let ctx = RankCtx {
                rank,
                tp_size: tp,
                prepack_qpn2: opts.prepack_qpn2,
            };
            emit_gemma4_linear(
                w,
                src,
                &format!("{lp}.self_attn.q_proj"),
                &format!("layers.{i}.self_attn.q_proj"),
                ShardMode::Col,
                ctx,
                None,
                wna16,
            )?;
            if !is_kv_shared {
                emit_gemma4_linear(
                    w,
                    src,
                    &format!("{lp}.self_attn.k_proj"),
                    &format!("layers.{i}.self_attn.k_proj"),
                    ShardMode::KvCol,
                    ctx,
                    Some(kv_heads),
                    wna16,
                )?;
                if !is_k_eq_v || has_v {
                    emit_gemma4_linear(
                        w,
                        src,
                        &format!("{lp}.self_attn.v_proj"),
                        &format!("layers.{i}.self_attn.v_proj"),
                        ShardMode::KvCol,
                        ctx,
                        Some(kv_heads),
                        wna16,
                    )?;
                }
            }
            emit_gemma4_linear(
                w,
                src,
                &format!("{lp}.self_attn.o_proj"),
                &format!("layers.{i}.self_attn.o_proj"),
                ShardMode::Row,
                ctx,
                None,
                wna16,
            )?;
            emit_gemma4_gate_up(
                w,
                src,
                &format!("{lp}.mlp"),
                &format!("layers.{i}.mlp.gate_up_proj"),
                ctx,
                wna16,
            )?;
            emit_gemma4_linear(
                w,
                src,
                &format!("{lp}.mlp.down_proj"),
                &format!("layers.{i}.mlp.down_proj"),
                ShardMode::Row,
                ctx,
                None,
                wna16,
            )?;
        }

        if spec.meta.enable_moe_block {
            let pes = read_per_expert_scale_f32(src, &lp, spec.meta.num_experts)?;
            emit_gemma4_moe_experts(
                src,
                &lp,
                i,
                spec.meta.num_experts,
                spec.meta.hidden_size,
                spec.meta.moe_intermediate_size,
                &pes,
                spec.meta.moe_per_expert_scale_folded_in_w2,
                tp,
                opts.prepack_qpn2,
                wna16,
                writers,
            )?;
        }
    }

    if let Some(ref mp) = spec.mtp_prefix {
        for (rank, w) in writers.iter_mut().enumerate() {
            let ctx = RankCtx {
                rank,
                tp_size: tp,
                prepack_qpn2: opts.prepack_qpn2,
            };
            for j in 0..spec.meta.mtp_num_layers {
                let lp = format!("{mp}.layers.{j}");
                emit_gemma4_linear(
                    w,
                    src,
                    &format!("{lp}.self_attn.q_proj"),
                    &format!("mtp.layers.{j}.self_attn.q_proj"),
                    ShardMode::Col,
                    ctx,
                    None,
                    wna16,
                )?;
                emit_gemma4_linear(
                    w,
                    src,
                    &format!("{lp}.self_attn.o_proj"),
                    &format!("mtp.layers.{j}.self_attn.o_proj"),
                    ShardMode::Row,
                    ctx,
                    None,
                    wna16,
                )?;
                emit_gemma4_gate_up(
                    w,
                    src,
                    &format!("{lp}.mlp"),
                    &format!("mtp.layers.{j}.mlp.gate_up_proj"),
                    ctx,
                    wna16,
                )?;
                emit_gemma4_linear(
                    w,
                    src,
                    &format!("{lp}.mlp.down_proj"),
                    &format!("mtp.layers.{j}.mlp.down_proj"),
                    ShardMode::Row,
                    ctx,
                    None,
                    wna16,
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn has_gemma4_linear(
    src: &dyn WeightSource,
    hf: &str,
    wna16: Option<&Wna16Config>,
) -> bool {
    has_linear(src, hf) || (wna16.is_some() && src.meta(&format!("{hf}.qweight")).is_some())
}

#[allow(clippy::too_many_arguments)]
fn emit_gemma4_linear(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canon_prefix: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
    wna16_cfg: Option<&Wna16Config>,
) -> Result<()> {
    if let Some(wcfg) = wna16_cfg
        && let Some(w) = extract_wna16_linear(src, hf_prefix, wcfg)?
    {
        return emit_sharded_wna16(writer, &w, canon_prefix, mode, ctx, kv_heads);
    }
    emit_sharded_linear(writer, src, hf_prefix, canon_prefix, mode, ctx, kv_heads)
}

fn emit_sharded_wna16(
    writer: &mut OnecwWriter,
    w: &Wna16Linear,
    canon: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<()> {
    let tp = ctx.tp_size;
    match mode {
        ShardMode::Col => {
            if !w.n.is_multiple_of(tp) {
                bail!("WNA16 '{canon}' rows {} not divisible by tp={tp}", w.n);
            }
            let c = w.n / tp;
            emit_wna16(
                writer,
                canon,
                &w.slice_rows(ctx.rank * c, c)?,
                ctx.prepack_qpn2,
            )
        }
        ShardMode::KvCol => {
            let (st, c) = if let Some(kvh) = kv_heads
                && kvh > 0
                && kvh < tp
            {
                ((ctx.rank / (tp / kvh)) * (w.n / kvh), w.n / kvh)
            } else {
                (ctx.rank * (w.n / tp), w.n / tp)
            };
            emit_wna16(writer, canon, &w.slice_rows(st, c)?, ctx.prepack_qpn2)
        }
        ShardMode::Row => {
            if !w.k.is_multiple_of(tp) {
                bail!("WNA16 '{canon}' cols {} not divisible by tp={tp}", w.k);
            }
            let c = w.k / tp;
            if let Some(sh) = w.slice_cols(ctx.rank * c, c)? {
                emit_wna16(writer, canon, &sh, ctx.prepack_qpn2)
            } else {
                let full = dequant_wna16_to_f32(w);
                let mut fp16 = Vec::with_capacity(w.n * c * 2);
                for r in 0..w.n {
                    for j in 0..c {
                        fp16.extend_from_slice(
                            &f32_to_f16(full[r * w.k + ctx.rank * c + j]).to_le_bytes(),
                        );
                    }
                }
                emit_fp16_tensor(
                    writer,
                    format!("{canon}.weight"),
                    &fp16,
                    vec![w.n as i64, c as i64],
                )
            }
        }
    }
}

fn emit_gemma4_gate_up(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    mlp_prefix: &str,
    canon: &str,
    ctx: RankCtx,
    wna16_cfg: Option<&Wna16Config>,
) -> Result<()> {
    let (gp, up) = (
        format!("{mlp_prefix}.gate_proj"),
        format!("{mlp_prefix}.up_proj"),
    );
    if let Some(wcfg) = wna16_cfg
        && let (Some(gw), Some(uw)) = (
            extract_wna16_linear(src, &gp, wcfg)?,
            extract_wna16_linear(src, &up, wcfg)?,
        )
    {
        let (gc, uc) = (gw.n / ctx.tp_size, uw.n / ctx.tp_size);
        let fused = concat_wna16(&[
            &gw.slice_rows(ctx.rank * gc, gc)?,
            &uw.slice_rows(ctx.rank * uc, uc)?,
        ])?;
        return emit_wna16(writer, canon, &fused, ctx.prepack_qpn2);
    }
    if has_linear(src, &gp) && has_linear(src, &up) {
        return emit_fused_gate_up(writer, src, &gp, &up, canon, ctx);
    }
    let fused_p = format!("{mlp_prefix}.gate_up_proj");
    if has_linear(src, &fused_p) && detect_linear_fmt(src, &fused_p)? == LinearFmt::Dense {
        let key = format!("{fused_p}.weight");
        let meta = src
            .meta(&key)
            .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
        let (inter, h, il) = (
            meta.shape[0] / 2,
            meta.shape[1],
            (meta.shape[0] / 2) / ctx.tp_size,
        );
        let g = bytes_to_fp16(meta.dtype, &src.read_row_slice(&key, ctx.rank * il, il)?)?;
        let u = bytes_to_fp16(
            meta.dtype,
            &src.read_row_slice(&key, inter + ctx.rank * il, il)?,
        )?;
        return emit_fp16_tensor(
            writer,
            format!("{canon}.weight"),
            &concat_rows(&[&g, &u]),
            vec![(2 * il) as i64, h as i64],
        );
    }
    bail!("missing Gemma 4 MLP projections under '{mlp_prefix}'")
}
