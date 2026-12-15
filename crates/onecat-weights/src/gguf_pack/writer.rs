// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Per-rank GGUF tensor sharding & native GGML block `.1cw` emission
// (Dense + MoE 3D experts + GDN linear attention + Hyper-Connections + QSA indexer).

use anyhow::{Result, bail};

use crate::gguf::{GgufSource, dequant_to_f16, f16_to_f32, f32_to_f16};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{concat_rows, deinterleave_q_and_gate};
use crate::source::WeightSource;

use super::writer_hybrid::{
    emit_gguf_gdn_layer, emit_gguf_moe_experts, emit_gguf_shared_expert, emit_layer_replicated,
};
use super::{GgufModelSpec, can_pack_native_gguf};

pub(super) struct RankCtx<'a> {
    pub(super) writer: &'a mut OnecwWriter,
    pub(super) src: &'a GgufSource,
    pub(super) spec: &'a GgufModelSpec,
    pub(super) rank: usize,
    pub(super) tp: usize,
}

impl<'a> RankCtx<'a> {
    pub(super) fn add_sharded(
        &mut self,
        name: impl Into<String>,
        bytes: &[u8],
        dtype: &str,
        layout: &str,
        shape: Vec<i64>,
    ) -> Result<()> {
        self.writer.add_tensor(
            name,
            Some(bytes),
            dtype,
            layout,
            shape,
            bytes.len() as u64,
            false,
            1.0,
            false,
        )
    }

    pub(super) fn add_rep(
        &mut self,
        name: impl Into<String>,
        bytes: Option<&[u8]>,
        dtype: &str,
        layout: &str,
        shape: Vec<i64>,
        nbytes: u64,
    ) -> Result<()> {
        self.writer
            .add_tensor(name, bytes, dtype, layout, shape, nbytes, true, 1.0, false)
    }

    pub(super) fn emit_rep_fp16(
        &mut self,
        gguf_name: &str,
        canon_name: &str,
        sub_one: bool,
    ) -> Result<()> {
        let meta = self.req_meta(gguf_name)?;
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        self.emit_rep_fp16_shaped(gguf_name, canon_name, shape, sub_one)
    }

    pub(super) fn emit_rep_fp16_shaped(
        &mut self,
        gguf_name: &str,
        canon_name: &str,
        shape: Vec<i64>,
        sub_one: bool,
    ) -> Result<()> {
        let meta = self.req_meta(gguf_name)?;
        let nbytes = (meta.num_elements() * 2) as u64;
        if self.writer.omits_replicated_bytes() {
            return self.add_rep(canon_name, None, "fp16", "row_major", shape, nbytes);
        }
        let mut f16 = self.src.read_tensor_f16(gguf_name)?;
        if sub_one {
            for h in &mut f16 {
                *h = f32_to_f16(f16_to_f32(*h) - 1.0);
            }
        }
        let bytes = u16_to_le_bytes(&f16);
        self.add_rep(canon_name, Some(&bytes), "fp16", "row_major", shape, nbytes)
    }

    pub(super) fn emit_rep_row_slice_fp16(
        &mut self,
        gguf_name: &str,
        row_start: usize,
        row_count: usize,
        canon_name: &str,
    ) -> Result<()> {
        let cols = self.req_meta(gguf_name)?.shape[1];
        let nbytes = (row_count * cols * 2) as u64;
        let shape = vec![row_count as i64, cols as i64];
        if self.writer.omits_replicated_bytes() {
            return self.add_rep(canon_name, None, "fp16", "row_major", shape, nbytes);
        }
        let bytes = dequant_row_slice_fp16(self.src, gguf_name, row_start, row_count)?;
        self.add_rep(canon_name, Some(&bytes), "fp16", "row_major", shape, nbytes)
    }

    fn emit_rep_linear(&mut self, gguf_name: &str, canon_name: &str) -> Result<()> {
        let meta = self.req_meta(gguf_name)?;
        if meta.shape.len() == 2
            && let Some(tag) = can_pack_native_gguf(meta.dtype, 0, meta.shape[1])
        {
            let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
            let nbytes = meta.byte_len as u64;
            if self.writer.omits_replicated_bytes() {
                return self.add_rep(canon_name, None, tag, "gguf_native", shape, nbytes);
            }
            let raw = self.src.read_tensor_vec(gguf_name)?;
            return self.add_rep(canon_name, Some(&raw), tag, "gguf_native", shape, nbytes);
        }
        self.emit_rep_fp16(gguf_name, canon_name, false)
    }

    pub(super) fn emit_row_concat(
        &mut self,
        canon_name: &str,
        slices: &[(&str, usize, usize)],
    ) -> Result<()> {
        let first = self.req_meta(slices[0].0)?;
        let cols = first.shape[1];
        let total_rows: usize = slices.iter().map(|s| s.2).sum();
        let (merged, dt, lay) = if let Some(tag) = can_pack_native_gguf(first.dtype, 0, cols) {
            let mut parts = Vec::with_capacity(slices.len());
            for &(k, start, count) in slices {
                parts.push(self.src.read_row_slice(k, start, count)?);
            }
            let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            (concat_rows(&refs), tag, "gguf_native")
        } else {
            let mut parts = Vec::with_capacity(slices.len());
            for &(k, start, count) in slices {
                parts.push(dequant_row_slice_fp16(self.src, k, start, count)?);
            }
            let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
            (concat_rows(&refs), "fp16", "row_major")
        };
        self.add_sharded(
            canon_name,
            &merged,
            dt,
            lay,
            vec![total_rows as i64, cols as i64],
        )
    }

    fn emit_bias_opt(&mut self, canon_name: &str, slices: &[(&str, usize, usize)]) -> Result<()> {
        if !slices.iter().all(|&(k, _, _)| self.src.meta(k).is_some()) {
            return Ok(());
        }
        let total_rows: usize = slices.iter().map(|s| s.2).sum();
        let mut parts = Vec::with_capacity(slices.len());
        for &(k, start, count) in slices {
            parts.push(dequant_row_slice_fp16(self.src, k, start, count)?);
        }
        let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        self.add_sharded(
            canon_name,
            &concat_rows(&refs),
            "fp16",
            "row_major",
            vec![total_rows as i64],
        )
    }

    pub(super) fn emit_col_slice(&mut self, gguf_key: &str, canon_name: &str) -> Result<()> {
        let meta = self.req_meta(gguf_key)?;
        if !meta.shape[1].is_multiple_of(self.tp) {
            bail!(
                "GGUF '{gguf_key}' cols {} not divisible by tp={}",
                meta.shape[1],
                self.tp
            );
        }
        let cols_local = meta.shape[1] / self.tp;
        let col_start = self.rank * cols_local;
        let (bytes, dt, lay) =
            if let Some(tag) = can_pack_native_gguf(meta.dtype, col_start, cols_local) {
                (
                    self.src.read_col_slice(gguf_key, col_start, cols_local)?,
                    tag,
                    "gguf_native",
                )
            } else {
                (
                    dequant_col_slice_fp16(self.src, gguf_key, col_start, cols_local)?,
                    "fp16",
                    "row_major",
                )
            };
        self.add_sharded(
            canon_name,
            &bytes,
            dt,
            lay,
            vec![meta.shape[0] as i64, cols_local as i64],
        )
    }

    pub(super) fn req_meta(&self, key: &str) -> Result<&crate::source::SourceTensorMeta> {
        self.src
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))
    }
}

pub(super) fn pack_gguf_replicated_phase(
    src: &GgufSource,
    spec: &GgufModelSpec,
    writer: &mut OnecwWriter,
    rank: usize,
    tp_size: usize,
) -> Result<()> {
    let mut ctx = RankCtx {
        writer,
        src,
        spec,
        rank,
        tp: tp_size,
    };

    // Phase 1: Replicated embeddings, norms, HC weights, QSA indexers, MoE routers, biases.
    ctx.emit_rep_fp16("token_embd.weight", "embed_tokens.weight", false)?;
    if spec.has_output_weight && !spec.lm_head_sharded {
        ctx.emit_rep_linear("output.weight", "lm_head.weight")?;
    }
    if src.meta("output_norm.weight").is_some() {
        ctx.emit_rep_fp16("output_norm.weight", "norm.weight", spec.gemma_rms_norm)?;
    }
    for (raw, target, is_norm) in [
        (
            "output_hc_norm.weight",
            "hyper_connection_mixer.hc_norm.weight",
            true,
        ),
        (
            "output_hc_down.weight",
            "hyper_connection_mixer.input_mix_weight_down.weight",
            false,
        ),
        (
            "output_hc_up.weight",
            "hyper_connection_mixer.input_mix_weight_up.weight",
            false,
        ),
    ] {
        if src.meta(raw).is_some() {
            ctx.emit_rep_fp16(raw, target, is_norm && spec.gemma_rms_norm)?;
        }
    }
    for i in 0..spec.num_layers {
        emit_layer_replicated(&mut ctx, i)?;
    }
    Ok(())
}

pub(super) fn pack_gguf_sharded_phase(
    src: &GgufSource,
    spec: &GgufModelSpec,
    writer: &mut OnecwWriter,
    rank: usize,
    tp_size: usize,
) -> Result<()> {
    let mut ctx = RankCtx {
        writer,
        src,
        spec,
        rank,
        tp: tp_size,
    };

    // Phase 2: TP-sharded projections (native raw GGML blocks whenever K_local is block-aligned).
    if spec.lm_head_sharded {
        let v_loc = spec.vocab_size / tp_size;
        ctx.emit_row_concat("lm_head.weight", &[("output.weight", rank * v_loc, v_loc)])?;
    }
    for i in 0..spec.num_layers {
        if spec
            .layer_types
            .get(i)
            .is_some_and(|t| t == "linear_attention")
        {
            emit_gguf_gdn_layer(&mut ctx, i)?;
        } else {
            emit_gguf_attn_qkv(&mut ctx, i)?;
            ctx.emit_col_slice(
                &format!("blk.{i}.attn_output.weight"),
                &format!("layers.{i}.self_attn.o_proj.weight"),
            )?;
        }
        if src.meta(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() {
            emit_gguf_moe_experts(&mut ctx, i)?;
            emit_gguf_shared_expert(&mut ctx, i)?;
        } else {
            emit_gguf_mlp_gate_up(
                &mut ctx,
                &format!("blk.{i}.ffn_gate.weight"),
                &format!("blk.{i}.ffn_up.weight"),
                &format!("layers.{i}.mlp"),
            )?;
            ctx.emit_col_slice(
                &format!("blk.{i}.ffn_down.weight"),
                &format!("layers.{i}.mlp.down_proj.weight"),
            )?;
        }
    }
    Ok(())
}

fn emit_gguf_attn_qkv(ctx: &mut RankCtx<'_>, layer: usize) -> Result<()> {
    let (q_key, k_key, v_key, fused_key) = (
        format!("blk.{layer}.attn_q.weight"),
        format!("blk.{layer}.attn_k.weight"),
        format!("blk.{layer}.attn_v.weight"),
        format!("blk.{layer}.attn_qkv.weight"),
    );
    let (spec, rank, tp) = (ctx.spec, ctx.rank, ctx.tp);

    if let Some(qm) = ctx.src.meta(&q_key).cloned() {
        let (km, vm) = (ctx.req_meta(&k_key)?.clone(), ctx.req_meta(&v_key)?.clone());
        if !qm.shape[0].is_multiple_of(tp) {
            bail!(
                "GGUF '{q_key}' rows {} not divisible by tp={tp}",
                qm.shape[0]
            );
        }
        let q_loc = qm.shape[0] / tp;
        let (kv_start, kv_loc) = kv_slice_bounds(km.shape[0], spec.num_kv_heads, rank, tp)?;
        if vm.shape[0] != km.shape[0] {
            bail!(
                "GGUF K/V row mismatch in layer {layer}: {} vs {}",
                km.shape[0],
                vm.shape[0]
            );
        }
        if spec.attn_output_gate && qm.shape[0] == 2 * spec.num_heads * spec.head_dim {
            let (local_heads, cols) = (spec.num_heads / tp, qm.shape[1]);
            let (qb, gb, dt, lay) = if let Some(tag) = can_pack_native_gguf(qm.dtype, 0, cols) {
                let raw = ctx.src.read_row_slice(&q_key, rank * q_loc, q_loc)?;
                let (q, g) = deinterleave_q_and_gate(
                    &raw,
                    local_heads,
                    spec.head_dim,
                    qm.dtype.row_bytes(cols)?,
                )?;
                (q, g, tag, "gguf_native")
            } else {
                let fp16 = dequant_row_slice_fp16(ctx.src, &q_key, rank * q_loc, q_loc)?;
                let (q, g) = deinterleave_q_and_gate(&fp16, local_heads, spec.head_dim, cols * 2)?;
                (q, g, "fp16", "row_major")
            };
            let qshape = vec![(local_heads * spec.head_dim) as i64, cols as i64];
            ctx.add_sharded(
                format!("layers.{layer}.self_attn.q_proj.weight"),
                &qb,
                dt,
                lay,
                qshape.clone(),
            )?;
            ctx.add_sharded(
                format!("layers.{layer}.self_attn.q_gate_proj.weight"),
                &gb,
                dt,
                lay,
                qshape,
            )?;
            ctx.emit_row_concat(
                &format!("layers.{layer}.self_attn.k_proj.weight"),
                &[(&k_key, kv_start, kv_loc)],
            )?;
            return ctx.emit_row_concat(
                &format!("layers.{layer}.self_attn.v_proj.weight"),
                &[(&v_key, kv_start, kv_loc)],
            );
        }
        let (qb, kb, vb) = (
            format!("blk.{layer}.attn_q.bias"),
            format!("blk.{layer}.attn_k.bias"),
            format!("blk.{layer}.attn_v.bias"),
        );
        if qm.dtype == km.dtype && km.dtype == vm.dtype {
            ctx.emit_row_concat(
                &format!("layers.{layer}.self_attn.qkv_gate_proj.weight"),
                &[
                    (&q_key, rank * q_loc, q_loc),
                    (&k_key, kv_start, kv_loc),
                    (&v_key, kv_start, kv_loc),
                ],
            )?;
            return ctx.emit_bias_opt(
                &format!("layers.{layer}.self_attn.qkv_gate_proj.bias"),
                &[
                    (&qb, rank * q_loc, q_loc),
                    (&kb, kv_start, kv_loc),
                    (&vb, kv_start, kv_loc),
                ],
            );
        }
        ctx.emit_row_concat(
            &format!("layers.{layer}.self_attn.q_proj.weight"),
            &[(&q_key, rank * q_loc, q_loc)],
        )?;
        ctx.emit_bias_opt(
            &format!("layers.{layer}.self_attn.q_proj.bias"),
            &[(&qb, rank * q_loc, q_loc)],
        )?;
        if km.dtype == vm.dtype {
            ctx.emit_row_concat(
                &format!("layers.{layer}.self_attn.kv_proj.weight"),
                &[(&k_key, kv_start, kv_loc), (&v_key, kv_start, kv_loc)],
            )?;
            return ctx.emit_bias_opt(
                &format!("layers.{layer}.self_attn.kv_proj.bias"),
                &[(&kb, kv_start, kv_loc), (&vb, kv_start, kv_loc)],
            );
        }
        ctx.emit_row_concat(
            &format!("layers.{layer}.self_attn.k_proj.weight"),
            &[(&k_key, kv_start, kv_loc)],
        )?;
        ctx.emit_row_concat(
            &format!("layers.{layer}.self_attn.v_proj.weight"),
            &[(&v_key, kv_start, kv_loc)],
        )?;
        ctx.emit_bias_opt(
            &format!("layers.{layer}.self_attn.k_proj.bias"),
            &[(&kb, kv_start, kv_loc)],
        )?;
        return ctx.emit_bias_opt(
            &format!("layers.{layer}.self_attn.v_proj.bias"),
            &[(&vb, kv_start, kv_loc)],
        );
    }

    if ctx.src.meta(&fused_key).is_some() {
        let (q_tot, kv_tot) = (
            spec.num_heads * spec.head_dim,
            spec.num_kv_heads * spec.head_dim,
        );
        if !q_tot.is_multiple_of(tp) {
            bail!("GGUF '{fused_key}' q_tot={q_tot} not divisible by tp={tp}");
        }
        let q_loc = q_tot / tp;
        let (kv_start, kv_loc) = kv_slice_bounds(kv_tot, spec.num_kv_heads, rank, tp)?;
        ctx.emit_row_concat(
            &format!("layers.{layer}.self_attn.qkv_gate_proj.weight"),
            &[
                (&fused_key, rank * q_loc, q_loc),
                (&fused_key, q_tot + kv_start, kv_loc),
                (&fused_key, q_tot + kv_tot + kv_start, kv_loc),
            ],
        )
    } else {
        bail!("GGUF layer {layer} missing both '{q_key}' and '{fused_key}'")
    }
}

pub(super) fn emit_gguf_mlp_gate_up(
    ctx: &mut RankCtx<'_>,
    g_key: &str,
    u_key: &str,
    dst: &str,
) -> Result<()> {
    let (gm, um) = (ctx.req_meta(g_key)?.clone(), ctx.req_meta(u_key)?.clone());
    if !gm.shape[0].is_multiple_of(ctx.tp) || !um.shape[0].is_multiple_of(ctx.tp) {
        bail!("GGUF MLP gate/up rows not divisible by tp={}", ctx.tp);
    }
    let (gl, ul, r) = (gm.shape[0] / ctx.tp, um.shape[0] / ctx.tp, ctx.rank);
    if gm.dtype == um.dtype && gm.shape == um.shape {
        ctx.emit_row_concat(
            &format!("{dst}.gate_up_proj.weight"),
            &[(g_key, r * gl, gl), (u_key, r * gl, gl)],
        )
    } else {
        ctx.emit_row_concat(&format!("{dst}.gate_proj.weight"), &[(g_key, r * gl, gl)])?;
        ctx.emit_row_concat(&format!("{dst}.up_proj.weight"), &[(u_key, r * ul, ul)])
    }
}

fn kv_slice_bounds(
    kv_rows: usize,
    kv_heads: usize,
    rank: usize,
    tp: usize,
) -> Result<(usize, usize)> {
    if kv_heads > 0 && kv_heads < tp {
        if !tp.is_multiple_of(kv_heads) || !kv_rows.is_multiple_of(kv_heads) {
            bail!("GGUF KV replication mismatch: rows={kv_rows}, kv_heads={kv_heads}, tp={tp}");
        }
        let chunk = kv_rows / kv_heads;
        return Ok(((rank / (tp / kv_heads)) * chunk, chunk));
    }
    if !kv_rows.is_multiple_of(tp) {
        bail!("GGUF KV rows {kv_rows} not divisible by tp={tp}");
    }
    let chunk = kv_rows / tp;
    Ok((rank * chunk, chunk))
}

pub(super) fn dequant_row_slice_fp16(
    src: &GgufSource,
    name: &str,
    row_start: usize,
    row_count: usize,
) -> Result<Vec<u8>> {
    let meta = src
        .meta(name)
        .ok_or_else(|| anyhow::anyhow!("missing '{name}'"))?;
    let raw = src.read_row_slice(name, row_start, row_count)?;
    let inner_elems: usize = meta.shape[1..].iter().copied().product();
    let mut f16 = vec![0u16; row_count * inner_elems];
    dequant_to_f16(meta.dtype, &raw, &mut f16)?;
    Ok(u16_to_le_bytes(&f16))
}

fn dequant_col_slice_fp16(
    src: &GgufSource,
    name: &str,
    col_start: usize,
    col_count: usize,
) -> Result<Vec<u8>> {
    let meta = src
        .meta(name)
        .ok_or_else(|| anyhow::anyhow!("missing '{name}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D GGUF tensor '{name}', got {:?}", meta.shape);
    }
    let (rows, cols, blk) = (meta.shape[0], meta.shape[1], meta.dtype.block_elements());
    if col_start.is_multiple_of(blk) && col_count.is_multiple_of(blk) {
        let raw = src.read_col_slice(name, col_start, col_count)?;
        let mut f16 = vec![0u16; rows * col_count];
        dequant_to_f16(meta.dtype, &raw, &mut f16)?;
        return Ok(u16_to_le_bytes(&f16));
    }
    let strip_rows = 64usize.min(rows.max(1));
    let mut out = vec![0u8; rows * col_count * 2];
    let mut strip_f16 = vec![0u16; strip_rows * cols];
    let mut r = 0usize;
    while r < rows {
        let n = (rows - r).min(strip_rows);
        let raw = src.read_row_slice(name, r, n)?;
        let f16_slice = &mut strip_f16[..n * cols];
        dequant_to_f16(meta.dtype, &raw, f16_slice)?;
        for i in 0..n {
            let src_row = &f16_slice[i * cols + col_start..i * cols + col_start + col_count];
            let dst_off = (r + i) * col_count * 2;
            for (j, &h) in src_row.iter().enumerate() {
                out[dst_off + j * 2..dst_off + j * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        r += n;
    }
    Ok(out)
}

pub(super) fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
