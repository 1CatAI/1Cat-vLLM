// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Pure-Rust MoE WNA16 (AWQ / GPTQ / Compressed-Tensors W4A16 & W8A16)
// 3D stacked expert `.1cw` packer matching `csrc/sm70/kernels/moe/moe_wna16.cu` and
// `crates/onecat-models/src/blocks/moe_dispatch.rs`.

use anyhow::{Result, bail};

use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_fp16, concat_rows};
use crate::pack_wna16::{
    PreparedWna16, Wna16Config, Wna16Linear, concat_wna16, dequant_wna16_to_f32, emit_wna16,
    extract_wna16_linear,
};
use crate::pack_wna16_pack::{
    add_fp16_sharded, emit_rep_fp16_all, for_each_rank_parallel, pack_wna16_col_sharded,
    read_fp16_row_slice,
};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

pub(crate) struct MoeLayerLayout {
    pub num_experts: usize,
    pub gate_key: String,
    pub experts_prefix: String,
    pub gate_name: &'static str,
    pub up_name: &'static str,
    pub down_name: &'static str,
    pub fused_gate_up: bool,
    pub shared_prefix: Option<String>,
    pub shared_gate_key: Option<String>,
}

fn has_linear_prefix(src: &SafetensorsSource, prefix: &str) -> bool {
    src.meta(&format!("{prefix}.qweight")).is_some()
        || src.meta(&format!("{prefix}.weight_packed")).is_some()
        || src.meta(&format!("{prefix}.weight")).is_some()
}

pub(crate) fn detect_moe_layer(
    src: &SafetensorsSource,
    lp: &str,
    cfg_num_experts: usize,
) -> Option<MoeLayerLayout> {
    let qwen_exp = format!("{lp}.mlp.experts");
    let mixtral_exp = format!("{lp}.block_sparse_moe.experts");

    let (experts_prefix, gate_key, gate_name, up_name, down_name, fused_gate_up) =
        if has_linear_prefix(src, &format!("{qwen_exp}.0.gate_proj"))
            && has_linear_prefix(src, &format!("{qwen_exp}.0.up_proj"))
            && has_linear_prefix(src, &format!("{qwen_exp}.0.down_proj"))
        {
            (
                qwen_exp,
                format!("{lp}.mlp.gate.weight"),
                "gate_proj",
                "up_proj",
                "down_proj",
                false,
            )
        } else if has_linear_prefix(src, &format!("{qwen_exp}.0.gate_up_proj"))
            && has_linear_prefix(src, &format!("{qwen_exp}.0.down_proj"))
        {
            (
                qwen_exp,
                format!("{lp}.mlp.gate.weight"),
                "gate_up_proj",
                "gate_up_proj",
                "down_proj",
                true,
            )
        } else if has_linear_prefix(src, &format!("{mixtral_exp}.0.w1"))
            && has_linear_prefix(src, &format!("{mixtral_exp}.0.w3"))
            && has_linear_prefix(src, &format!("{mixtral_exp}.0.w2"))
        {
            (
                mixtral_exp,
                format!("{lp}.block_sparse_moe.gate.weight"),
                "w1",
                "w3",
                "w2",
                false,
            )
        } else {
            return None;
        };

    let num_experts = if cfg_num_experts > 0 {
        cfg_num_experts
    } else {
        (0..)
            .take_while(|e| has_linear_prefix(src, &format!("{experts_prefix}.{e}.{down_name}")))
            .count()
    };
    if num_experts == 0 {
        return None;
    }

    let shared_prefix = [
        format!("{lp}.mlp.shared_expert"),
        format!("{lp}.mlp.shared_experts"),
    ]
    .into_iter()
    .find(|p| has_linear_prefix(src, &format!("{p}.down_proj")));

    let sh_gate = format!("{lp}.mlp.shared_expert_gate.weight");
    let shared_gate_key = src.meta(&sh_gate).is_some().then_some(sh_gate);

    Some(MoeLayerLayout {
        num_experts,
        gate_key,
        experts_prefix,
        gate_name,
        up_name,
        down_name,
        fused_gate_up,
        shared_prefix,
        shared_gate_key,
    })
}

pub(crate) fn emit_moe_replicated_layer(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    lp: &str,
    layer: usize,
    layout: &MoeLayerLayout,
) -> Result<()> {
    if src.meta(&layout.gate_key).is_some() {
        emit_rep_fp16_all(
            writers,
            src,
            &layout.gate_key,
            &format!("layers.{layer}.mlp.gate.weight"),
        )?;
    }
    for (src_suf, dst_suf) in [
        ("mlp.gate.bias", "mlp.gate.bias"),
        (
            "mlp.gate.e_score_correction_bias",
            "mlp.gate.e_score_correction_bias",
        ),
        (
            "mlp.shared_expert.down_proj.bias",
            "mlp.shared_expert.down_proj.bias",
        ),
        (
            "mlp.shared_experts.down_proj.bias",
            "mlp.shared_expert.down_proj.bias",
        ),
    ] {
        let sk = format!("{lp}.{src_suf}");
        if src.meta(&sk).is_some() {
            emit_rep_fp16_all(writers, src, &sk, &format!("layers.{layer}.{dst_suf}"))?;
        }
    }
    if let Some(ref sh_gate) = layout.shared_gate_key {
        emit_rep_fp16_2d_row(
            writers,
            src,
            sh_gate,
            &format!("layers.{layer}.mlp.shared_expert_gate.weight"),
        )?;
    }
    Ok(())
}

fn emit_rep_fp16_2d_row(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_k: &str,
    dst_k: &str,
) -> Result<()> {
    let m = src
        .meta(src_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_k}'"))?;
    let shape: Vec<i64> = if m.shape.len() == 1 {
        vec![1, m.shape[0] as i64]
    } else {
        m.shape.iter().map(|&d| d as i64).collect()
    };
    let nbytes = (m.num_elements() * 2) as u64;
    let fp16 = if writers.iter().any(|w| !w.omits_replicated_bytes()) {
        Some(bytes_to_fp16(m.dtype, &src.read_tensor_vec(src_k)?)?)
    } else {
        None
    };
    for writer in writers.iter_mut() {
        let data = (!writer.omits_replicated_bytes())
            .then_some(fp16.as_deref())
            .flatten();
        writer.add_tensor(
            dst_k,
            data,
            "fp16",
            "row_major",
            shape.clone(),
            nbytes,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

pub(crate) fn pack_wna16_moe_layer(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    layer: usize,
    layout: &MoeLayerLayout,
    prepack_qpn: bool,
) -> Result<()> {
    let e0_gate_p = format!("{}.0.{}", layout.experts_prefix, layout.gate_name);
    let e0_down_p = format!("{}.0.{}", layout.experts_prefix, layout.down_name);
    let is_wna16 = extract_wna16_linear(src, &e0_gate_p, cfg)?.is_some()
        && extract_wna16_linear(src, &e0_down_p, cfg)?.is_some();

    if is_wna16 {
        pack_wna16_moe_experts_quant(writers, src, cfg, layer, layout, prepack_qpn)?;
    } else {
        pack_wna16_moe_experts_dense_fp16(writers, src, layer, layout)?;
    }

    if let Some(ref sh_prefix) = layout.shared_prefix {
        pack_wna16_shared_expert(writers, src, cfg, sh_prefix, layer, prepack_qpn)?;
    }
    Ok(())
}

struct Rank3dWna16Buf {
    w13_qw: Vec<u8>,
    w13_sc: Vec<u8>,
    w13_qz: Option<Vec<u8>>,
    w2_qw: Vec<u8>,
    w2_sc: Vec<u8>,
    w2_qz: Option<Vec<u8>>,
}

fn extract_expert_w13_and_w2(
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    layout: &MoeLayerLayout,
    e: usize,
) -> Result<(Wna16Linear, Option<Wna16Linear>, Wna16Linear)> {
    let gp = format!("{}.{e}.{}", layout.experts_prefix, layout.gate_name);
    let dp = format!("{}.{e}.{}", layout.experts_prefix, layout.down_name);
    let g = extract_wna16_linear(src, &gp, cfg)?
        .ok_or_else(|| anyhow::anyhow!("missing WNA16 expert gate '{gp}'"))?;
    let u = if layout.fused_gate_up {
        None
    } else {
        let up = format!("{}.{e}.{}", layout.experts_prefix, layout.up_name);
        Some(
            extract_wna16_linear(src, &up, cfg)?
                .ok_or_else(|| anyhow::anyhow!("missing WNA16 expert up '{up}'"))?,
        )
    };
    let d = extract_wna16_linear(src, &dp, cfg)?
        .ok_or_else(|| anyhow::anyhow!("missing WNA16 expert down '{dp}'"))?;
    Ok((g, u, d))
}

fn slice_expert_w13(
    g: &Wna16Linear,
    u: Option<&Wna16Linear>,
    inter: usize,
    row_start: usize,
    inter_loc: usize,
) -> Result<Wna16Linear> {
    match u {
        Some(up) => concat_wna16(&[
            &g.slice_rows(row_start, inter_loc)?,
            &up.slice_rows(row_start, inter_loc)?,
        ]),
        None => concat_wna16(&[
            &g.slice_rows(row_start, inter_loc)?,
            &g.slice_rows(inter + row_start, inter_loc)?,
        ]),
    }
}

fn pack_wna16_moe_experts_quant(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    layer: usize,
    layout: &MoeLayerLayout,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    let e_cnt = layout.num_experts;
    let (g0, u0, d0) = extract_expert_w13_and_w2(src, cfg, layout, 0)?;
    let inter = if layout.fused_gate_up {
        if !g0.n.is_multiple_of(2) {
            bail!("WNA16 MoE fused gate_up N={} must be even", g0.n);
        }
        g0.n / 2
    } else {
        g0.n
    };
    let hidden = g0.k;
    if d0.n != hidden || d0.k != inter {
        bail!(
            "WNA16 MoE layer {layer} expert dim mismatch: gate=[{inter},{hidden}] down=[{},{}]",
            d0.n,
            d0.k
        );
    }
    if !inter.is_multiple_of(tp_size) {
        bail!("WNA16 MoE layer {layer} inter={inter} not divisible by tp={tp_size}");
    }
    let inter_loc = inter / tp_size;

    let can_slice_w2 = (d0.bits != 4 || inter_loc.is_multiple_of(2))
        && (d0.group_size <= 0 || inter_loc.is_multiple_of(d0.group_size as usize));
    if !can_slice_w2 {
        return pack_wna16_moe_dequant_fp16_fallback(
            writers, src, cfg, layer, layout, inter, inter_loc, hidden,
        );
    }

    // Both W13 and W2 share a single `OnecatQuantLayout` in `OnecatMoeWna16Desc`.
    let w2_eff_gs = if d0.group_size <= 0 {
        inter_loc
    } else {
        d0.group_size as usize
    };
    let use_qpn = prepack_qpn
        && hidden.is_multiple_of(8)
        && g0.eff_group_size().is_multiple_of(8)
        && inter_loc.is_multiple_of(8)
        && w2_eff_gs.is_multiple_of(8);

    let has_zp = g0.qzeros.is_some();
    let dtype_str = g0.dtype_str;
    let ng13 = g0.num_groups();
    let ng2 = inter_loc / w2_eff_gs;
    let w13_qw_per_e = 2 * inter_loc * g0.row_qbytes();
    let w2_qw_per_e = hidden
        * if d0.bits == 4 {
            inter_loc / 2
        } else {
            inter_loc
        };

    let mut bufs: Vec<Rank3dWna16Buf> = (0..tp_size)
        .map(|_| Rank3dWna16Buf {
            w13_qw: Vec::with_capacity(e_cnt * w13_qw_per_e),
            w13_sc: Vec::with_capacity(e_cnt * 2 * inter_loc * ng13 * 2),
            w13_qz: has_zp.then(|| Vec::with_capacity(e_cnt * 2 * inter_loc * ng13 * 2)),
            w2_qw: Vec::with_capacity(e_cnt * w2_qw_per_e),
            w2_sc: Vec::with_capacity(e_cnt * hidden * ng2 * 2),
            w2_qz: has_zp.then(|| Vec::with_capacity(e_cnt * hidden * ng2 * 2)),
        })
        .collect();

    let mut lay_str = if use_qpn { "awq_qpn" } else { "row_major" };
    for e in 0..e_cnt {
        let (ge, ue, de) = if e == 0 {
            (g0.clone(), u0.clone(), d0.clone())
        } else {
            extract_expert_w13_and_w2(src, cfg, layout, e)?
        };
        for (rank, buf) in bufs.iter_mut().enumerate() {
            let w13_r = slice_expert_w13(&ge, ue.as_ref(), inter, rank * inter_loc, inter_loc)?;
            let w2_r = de
                .slice_cols(rank * inter_loc, inter_loc)?
                .ok_or_else(|| anyhow::anyhow!("unexpected unaligned MoE W2 col slice"))?;
            let p13 = PreparedWna16::build(&w13_r, use_qpn)?;
            let p2 = PreparedWna16::build(&w2_r, use_qpn)?;
            lay_str = p13.layout;
            buf.w13_qw.extend_from_slice(&p13.qw);
            buf.w13_sc.extend_from_slice(&p13.sc);
            if let (Some(dst), Some(src_qz)) = (buf.w13_qz.as_mut(), p13.qz.as_ref()) {
                dst.extend_from_slice(src_qz);
            }
            buf.w2_qw.extend_from_slice(&p2.qw);
            buf.w2_sc.extend_from_slice(&p2.sc);
            if let (Some(dst), Some(src_qz)) = (buf.w2_qz.as_mut(), p2.qz.as_ref()) {
                dst.extend_from_slice(src_qz);
            }
        }
    }

    let w13_qw_shape = vec![e_cnt as i64, (2 * inter_loc) as i64, hidden as i64];
    let w2_qw_shape = vec![e_cnt as i64, hidden as i64, inter_loc as i64];
    let (w13_sc_shape, w2_sc_shape) = if lay_str == "awq_qpn" {
        (
            vec![e_cnt as i64, ng13 as i64, (2 * inter_loc) as i64],
            vec![e_cnt as i64, ng2 as i64, hidden as i64],
        )
    } else {
        (
            vec![e_cnt as i64, (2 * inter_loc) as i64, ng13 as i64],
            vec![e_cnt as i64, hidden as i64, ng2 as i64],
        )
    };

    for_each_rank_parallel(writers, |rank, writer| {
        let b = &bufs[rank];
        let mut emit = |name: String, bytes: &[u8], dt: &str, shape: Vec<i64>| -> Result<()> {
            writer.add_tensor(
                name,
                Some(bytes),
                dt,
                lay_str,
                shape,
                bytes.len() as u64,
                false,
                1.0,
                false,
            )
        };
        let p = format!("layers.{layer}.mlp.experts");
        emit(
            format!("{p}.w13.qweight"),
            &b.w13_qw,
            dtype_str,
            w13_qw_shape.clone(),
        )?;
        emit(
            format!("{p}.w13.scales"),
            &b.w13_sc,
            "fp16",
            w13_sc_shape.clone(),
        )?;
        if let Some(ref qz) = b.w13_qz {
            emit(format!("{p}.w13.qzeros"), qz, "fp16", w13_sc_shape.clone())?;
        }
        emit(
            format!("{p}.w2.qweight"),
            &b.w2_qw,
            dtype_str,
            w2_qw_shape.clone(),
        )?;
        emit(
            format!("{p}.w2.scales"),
            &b.w2_sc,
            "fp16",
            w2_sc_shape.clone(),
        )?;
        if let Some(ref qz) = b.w2_qz {
            emit(format!("{p}.w2.qzeros"), qz, "fp16", w2_sc_shape.clone())?;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_wna16_moe_dequant_fp16_fallback(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    layer: usize,
    layout: &MoeLayerLayout,
    inter: usize,
    inter_loc: usize,
    hidden: usize,
) -> Result<()> {
    let tp_size = writers.len();
    let e_cnt = layout.num_experts;
    let mut w13_ranks: Vec<Vec<u8>> = (0..tp_size)
        .map(|_| Vec::with_capacity(e_cnt * 2 * inter_loc * hidden * 2))
        .collect();
    let mut w2_ranks: Vec<Vec<u8>> = (0..tp_size)
        .map(|_| Vec::with_capacity(e_cnt * hidden * inter_loc * 2))
        .collect();

    for e in 0..e_cnt {
        let (ge, ue, de) = extract_expert_w13_and_w2(src, cfg, layout, e)?;
        let g_f32 = dequant_wna16_to_f32(&ge);
        let u_f32 = ue.as_ref().map(dequant_wna16_to_f32);
        let d_f32 = dequant_wna16_to_f32(&de);
        for rank in 0..tp_size {
            let rs = rank * inter_loc;
            for r in rs..(rs + inter_loc) {
                for &v in &g_f32[r * hidden..(r + 1) * hidden] {
                    w13_ranks[rank].extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            let (u_src, u_off) = match u_f32.as_ref() {
                Some(uv) => (uv.as_slice(), rs),
                None => (g_f32.as_slice(), inter + rs),
            };
            for r in u_off..(u_off + inter_loc) {
                for &v in &u_src[r * hidden..(r + 1) * hidden] {
                    w13_ranks[rank].extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            for r in 0..hidden {
                for &v in &d_f32[r * inter + rs..r * inter + rs + inter_loc] {
                    w2_ranks[rank].extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
        }
    }

    let w13_shape = vec![e_cnt as i64, (2 * inter_loc) as i64, hidden as i64];
    let w2_shape = vec![e_cnt as i64, hidden as i64, inter_loc as i64];
    for_each_rank_parallel(writers, |rank, writer| {
        add_fp16_sharded(
            writer,
            format!("layers.{layer}.mlp.experts.w13.weight"),
            &w13_ranks[rank],
            w13_shape.clone(),
        )?;
        add_fp16_sharded(
            writer,
            format!("layers.{layer}.mlp.experts.w2.weight"),
            &w2_ranks[rank],
            w2_shape.clone(),
        )
    })
}

fn pack_wna16_moe_experts_dense_fp16(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    layer: usize,
    layout: &MoeLayerLayout,
) -> Result<()> {
    let tp_size = writers.len();
    let e_cnt = layout.num_experts;
    let g0_key = format!("{}.0.{}.weight", layout.experts_prefix, layout.gate_name);
    let gm = src
        .meta(&g0_key)
        .ok_or_else(|| anyhow::anyhow!("missing dense MoE expert '{g0_key}'"))?;
    let inter = if layout.fused_gate_up {
        gm.shape[0] / 2
    } else {
        gm.shape[0]
    };
    let hidden = gm.shape[1];
    if !inter.is_multiple_of(tp_size) {
        bail!("dense MoE inter={inter} not divisible by tp={tp_size}");
    }
    let inter_loc = inter / tp_size;

    let mut w13_ranks: Vec<Vec<u8>> = (0..tp_size)
        .map(|_| Vec::with_capacity(e_cnt * 2 * inter_loc * hidden * 2))
        .collect();
    let mut w2_ranks: Vec<Vec<u8>> = (0..tp_size)
        .map(|_| Vec::with_capacity(e_cnt * hidden * inter_loc * 2))
        .collect();

    for e in 0..e_cnt {
        let gk = format!("{}.{e}.{}.weight", layout.experts_prefix, layout.gate_name);
        let uk = format!("{}.{e}.{}.weight", layout.experts_prefix, layout.up_name);
        let dk = format!("{}.{e}.{}.weight", layout.experts_prefix, layout.down_name);
        let dm = src
            .meta(&dk)
            .ok_or_else(|| anyhow::anyhow!("missing dense MoE expert '{dk}'"))?;
        for rank in 0..tp_size {
            let rs = rank * inter_loc;
            w13_ranks[rank].extend_from_slice(&read_fp16_row_slice(src, &gk, rs, inter_loc)?);
            let u_start = if layout.fused_gate_up { inter + rs } else { rs };
            w13_ranks[rank].extend_from_slice(&read_fp16_row_slice(src, &uk, u_start, inter_loc)?);
            let d_slice = bytes_to_fp16(dm.dtype, &src.read_col_slice(&dk, rs, inter_loc)?)?;
            w2_ranks[rank].extend_from_slice(&d_slice);
        }
    }

    let w13_shape = vec![e_cnt as i64, (2 * inter_loc) as i64, hidden as i64];
    let w2_shape = vec![e_cnt as i64, hidden as i64, inter_loc as i64];
    for_each_rank_parallel(writers, |rank, writer| {
        add_fp16_sharded(
            writer,
            format!("layers.{layer}.mlp.experts.w13.weight"),
            &w13_ranks[rank],
            w13_shape.clone(),
        )?;
        add_fp16_sharded(
            writer,
            format!("layers.{layer}.mlp.experts.w2.weight"),
            &w2_ranks[rank],
            w2_shape.clone(),
        )
    })
}

fn pack_wna16_shared_expert(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    sh_prefix: &str,
    layer: usize,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    let (gp, up, dp) = (
        format!("{sh_prefix}.gate_proj"),
        format!("{sh_prefix}.up_proj"),
        format!("{sh_prefix}.down_proj"),
    );
    let dst_base = format!("layers.{layer}.mlp.shared_expert");
    if let (Some(gw), Some(uw)) = (
        extract_wna16_linear(src, &gp, cfg)?,
        extract_wna16_linear(src, &up, cfg)?,
    ) {
        if !gw.n.is_multiple_of(tp_size) {
            bail!(
                "WNA16 shared_expert '{gp}' N={} not divisible by tp={tp_size}",
                gw.n
            );
        }
        let il = gw.n / tp_size;
        for_each_rank_parallel(writers, |rank, writer| {
            let fused = concat_wna16(&[
                &gw.slice_rows(rank * il, il)?,
                &uw.slice_rows(rank * il, il)?,
            ])?;
            emit_wna16(
                writer,
                &format!("{dst_base}.gate_up_proj"),
                &fused,
                prepack_qpn,
            )
        })?;
    } else {
        let (gk, uk) = (format!("{gp}.weight"), format!("{up}.weight"));
        let gm = src
            .meta(&gk)
            .ok_or_else(|| anyhow::anyhow!("missing '{gk}'"))?;
        if !gm.shape[0].is_multiple_of(tp_size) {
            bail!(
                "dense shared_expert '{gk}' rows={} not divisible by tp={tp_size}",
                gm.shape[0]
            );
        }
        let (il, hidden) = (gm.shape[0] / tp_size, gm.shape[1]);
        for_each_rank_parallel(writers, |rank, writer| {
            let fused = concat_rows(&[
                &read_fp16_row_slice(src, &gk, rank * il, il)?,
                &read_fp16_row_slice(src, &uk, rank * il, il)?,
            ]);
            add_fp16_sharded(
                writer,
                format!("{dst_base}.gate_up_proj.weight"),
                &fused,
                vec![(2 * il) as i64, hidden as i64],
            )
        })?;
    }
    pack_wna16_col_sharded(
        writers,
        src,
        cfg,
        &dp,
        &format!("{dst_base}.down_proj"),
        prepack_qpn,
    )
}
