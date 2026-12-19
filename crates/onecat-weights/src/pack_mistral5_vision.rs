// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Pixtral Vision Tower & Spatial Merger streaming packer.
//
// Phase 1 (replicated, deduped on ranks 1..TP-1):
//   - `vision_encoder.patch_conv.weight` flattened 4D [H, 3, P, P] -> 2D [H, 3*P*P] FP16
//   - `vision_encoder.ln_pre.weight`, `pre_mm_projector_norm.weight` FP16
//   - `vision_encoder.transformer.layers.{l}.{attention_norm,ffn_norm}.weight` FP16
//   - `patch_merger.merging_layer.weight` FP16 with exact `[c, m2] -> [m2, c]` column permutation
//     so `onecat_vision_spatial_merge_fp16` (`[m2, c]`) matches PyTorch `F.unfold` (`[c, m2]`) 0-ULP
//   - `vision_language_adapter.{w_in,w_out}.weight` FP16
//
// Phase 2 (TP-sharded across 0..TP when divisible, reducing per-GPU VRAM ~4x & speeding up ViT ~3.5x):
//   - `vision_encoder.transformer.layers.{l}.attention.wqkv.weight` [3*(H/tp), H] FP16
//   - `vision_encoder.transformer.layers.{l}.attention.wo.weight`   [H, H/tp]     FP16
//   - `vision_encoder.transformer.layers.{l}.feed_forward.w13.weight` [2*(I/tp), H] FP16
//   - `vision_encoder.transformer.layers.{l}.feed_forward.w2.weight`  [H, I/tp]     FP16

use anyhow::{Result, bail};

use crate::pack_dsv41_layers::{
    PreparedShardedEntry, emit_rep_bytes, write_sharded_entries_parallel,
};
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes, split_cols_tp,
};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::StreamingOnecwWriter;

/// Summary of Mistral 5 vision weights found in a raw Safetensors store.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Mistral5VisionPlan {
    pub(crate) num_layers: usize,
    pub(crate) source_tensors: usize,
}

impl Mistral5VisionPlan {
    #[inline]
    pub(crate) fn has_vision(&self) -> bool {
        self.source_tensors > 0 && self.num_layers > 0
    }
}

fn resolve_vis_key(store: &RawSafetensorsStore, suffix: &str) -> Option<String> {
    let prefixed = format!("mm_embeddings.{suffix}");
    store.resolve_key(&[suffix, prefixed.as_str()])
}

/// Detects Pixtral vision encoder layers in a Mistral 5 Safetensors store.
pub(crate) fn detect_mistral5_vision(store: &RawSafetensorsStore) -> Mistral5VisionPlan {
    const PREFIXES: &[&str] = &[
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
        "mm_embeddings.vision_encoder.",
        "mm_embeddings.patch_merger.",
        "mm_embeddings.pre_mm_projector_norm.",
        "mm_embeddings.vision_language_projection.",
    ];
    let source_tensors = store
        .keys()
        .iter()
        .filter(|k| PREFIXES.iter().any(|p| k.starts_with(p)))
        .count();
    if resolve_vis_key(store, "vision_encoder.patch_conv.weight").is_none() {
        return Mistral5VisionPlan::default();
    }
    let num_layers = (0usize..)
        .take_while(|l| {
            resolve_vis_key(
                store,
                &format!("vision_encoder.transformer.layers.{l}.attention.wq.weight"),
            )
            .is_some()
        })
        .count();
    Mistral5VisionPlan {
        num_layers,
        source_tensors,
    }
}

fn load_fp16_matrix(store: &RawSafetensorsStore, key: &str) -> Result<(Vec<u8>, Vec<i64>)> {
    let meta = store
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing Mistral 5 vision tensor '{key}'"))?;
    let raw = store.read_tensor(key)?;
    let fp16 = match meta.dtype {
        RawStDtype::F16 => raw,
        RawStDtype::Bf16 | RawStDtype::F32 => {
            parallel_bytes_to_fp16_with_threads(meta.dtype, &raw, packer_threads())?
        }
        other => bail!("unsupported Mistral 5 vision tensor dtype {other:?} for '{key}'"),
    };
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    Ok((fp16, shape))
}

/// Permutes `patch_merger.merging_layer.weight` `[out_h, in_dim]` (FP16 bytes) from PyTorch
/// `F.unfold` column order `[c, sub]` (`c in 0..hidden`, `sub in 0..m2`) to `onecat_vision_spatial_merge_fp16`
/// column order `[sub, c]`, giving a 0-ULP algebraic identity.
pub(crate) fn permute_patch_merger_cols_fp16(
    src_fp16: &[u8],
    out_h: usize,
    in_dim: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    if hidden == 0 || !in_dim.is_multiple_of(hidden) {
        bail!("patch_merger in_dim={in_dim} not divisible by hidden={hidden}");
    }
    let m2 = in_dim / hidden;
    let expected = out_h
        .checked_mul(in_dim)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("patch_merger byte size overflow"))?;
    if src_fp16.len() != expected {
        bail!(
            "patch_merger byte len {} != expected {expected}",
            src_fp16.len()
        );
    }
    let mut dst = vec![0u8; expected];
    for r in 0..out_h {
        let row_src = &src_fp16[r * in_dim * 2..(r + 1) * in_dim * 2];
        let row_dst = &mut dst[r * in_dim * 2..(r + 1) * in_dim * 2];
        for c in 0..hidden {
            for sub in 0..m2 {
                let s_idx = (c * m2 + sub) * 2;
                let d_idx = (sub * hidden + c) * 2;
                row_dst[d_idx] = row_src[s_idx];
                row_dst[d_idx + 1] = row_src[s_idx + 1];
            }
        }
    }
    Ok(dst)
}

/// Emits Phase-1 replicated Mistral 5 vision weights (patch_conv, norms, column-permuted
/// `patch_merger`, and `vision_language_adapter`).
pub(crate) fn emit_mistral5_vision_replicated(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    plan: Mistral5VisionPlan,
    checksum: bool,
) -> Result<()> {
    if !plan.has_vision() {
        return Ok(());
    }
    let patch_key = resolve_vis_key(store, "vision_encoder.patch_conv.weight")
        .ok_or_else(|| anyhow::anyhow!("missing vision_encoder.patch_conv.weight"))?;
    let (patch_bytes, patch_shape) = load_fp16_matrix(store, &patch_key)?;
    if patch_shape.len() < 2 {
        bail!("vision_encoder.patch_conv.weight has invalid shape {patch_shape:?}");
    }
    let vis_hidden = patch_shape[0] as usize;
    let patch_in: i64 = patch_shape[1..].iter().product();
    emit_rep_bytes(
        writers,
        "vision_encoder.patch_conv.weight",
        &patch_bytes,
        "fp16",
        "row_major",
        vec![patch_shape[0], patch_in],
        checksum,
    )?;

    for canon in [
        "vision_encoder.ln_pre.weight",
        "pre_mm_projector_norm.weight",
    ] {
        if let Some(src) = resolve_vis_key(store, canon) {
            let (bytes, shape) = load_fp16_matrix(store, &src)?;
            emit_rep_bytes(writers, canon, &bytes, "fp16", "row_major", shape, checksum)?;
        }
    }

    for l in 0..plan.num_layers {
        for suffix in ["attention_norm.weight", "ffn_norm.weight"] {
            let canon = format!("vision_encoder.transformer.layers.{l}.{suffix}");
            if let Some(src) = resolve_vis_key(store, &canon) {
                let (bytes, shape) = load_fp16_matrix(store, &src)?;
                emit_rep_bytes(
                    writers,
                    &canon,
                    &bytes,
                    "fp16",
                    "row_major",
                    shape,
                    checksum,
                )?;
            }
        }
    }

    if let Some(pm_key) = resolve_vis_key(store, "patch_merger.merging_layer.weight") {
        let (raw_fp16, shape) = load_fp16_matrix(store, &pm_key)?;
        if shape.len() != 2 {
            bail!("patch_merger.merging_layer.weight must be 2D, got {shape:?}");
        }
        let (out_h, in_dim) = (shape[0] as usize, shape[1] as usize);
        let perm = permute_patch_merger_cols_fp16(&raw_fp16, out_h, in_dim, vis_hidden)?;
        emit_rep_bytes(
            writers,
            "patch_merger.merging_layer.weight",
            &perm,
            "fp16",
            "row_major",
            shape,
            checksum,
        )?;
    }

    for (cands, canon) in [
        (
            &[
                "vision_language_adapter.w_in.weight",
                "mm_embeddings.vision_language_projection.0.weight",
            ][..],
            "vision_language_adapter.w_in.weight",
        ),
        (
            &[
                "vision_language_adapter.w_out.weight",
                "mm_embeddings.vision_language_projection.2.weight",
            ][..],
            "vision_language_adapter.w_out.weight",
        ),
    ] {
        if let Some(src) = store.resolve_key(cands) {
            let (bytes, shape) = load_fp16_matrix(store, &src)?;
            emit_rep_bytes(writers, canon, &bytes, "fp16", "row_major", shape, checksum)?;
        }
    }
    Ok(())
}

/// Emits Phase-2 TP-sharded Mistral 5 vision transformer weights (`wqkv`, `wo`, `w13`, `w2`).
pub(crate) fn emit_mistral5_vision_sharded(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    plan: Mistral5VisionPlan,
    checksum: bool,
) -> Result<()> {
    if !plan.has_vision() {
        return Ok(());
    }
    let tp = writers.len();
    for l in 0..plan.num_layers {
        let base = format!("vision_encoder.transformer.layers.{l}");
        let wq_k = resolve_vis_key(store, &format!("{base}.attention.wq.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.attention.wq.weight"))?;
        let wk_k = resolve_vis_key(store, &format!("{base}.attention.wk.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.attention.wk.weight"))?;
        let wv_k = resolve_vis_key(store, &format!("{base}.attention.wv.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.attention.wv.weight"))?;
        let wo_k = resolve_vis_key(store, &format!("{base}.attention.wo.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.attention.wo.weight"))?;

        let (wq, sq) = load_fp16_matrix(store, &wq_k)?;
        let (wk, sk) = load_fp16_matrix(store, &wk_k)?;
        let (wv, sv) = load_fp16_matrix(store, &wv_k)?;
        if sq.len() != 2 || sq != sk || sq != sv {
            bail!("{base} attention wq/wk/wv shape mismatch: {sq:?} / {sk:?} / {sv:?}");
        }
        let (q_rows, h_in) = (sq[0] as usize, sq[1] as usize);
        if !q_rows.is_multiple_of(tp) {
            bail!("{base}.attention.wq rows={q_rows} not divisible by tp={tp}");
        }
        let local_q = q_rows / tp;
        let q_shape = [q_rows, h_in];
        let mut qkv_shards = Vec::with_capacity(tp);
        for r in 0..tp {
            let mut buf = Vec::with_capacity(3 * local_q * h_in * 2);
            buf.extend_from_slice(row_slice_bytes(&wq, &q_shape, 2, r * local_q, local_q)?);
            buf.extend_from_slice(row_slice_bytes(&wk, &q_shape, 2, r * local_q, local_q)?);
            buf.extend_from_slice(row_slice_bytes(&wv, &q_shape, 2, r * local_q, local_q)?);
            qkv_shards.push(buf);
        }

        let (wo, so) = load_fp16_matrix(store, &wo_k)?;
        if so.len() != 2 || !(so[1] as usize).is_multiple_of(tp) {
            bail!("{base}.attention.wo shape {so:?} not col-shardable by tp={tp}");
        }
        let (wo_rows, wo_cols) = (so[0] as usize, so[1] as usize);
        let wo_shards = split_cols_tp(&wo, wo_rows, wo_cols, 2, tp)?;

        let w1_k = resolve_vis_key(store, &format!("{base}.feed_forward.w1.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.feed_forward.w1.weight"))?;
        let w3_k = resolve_vis_key(store, &format!("{base}.feed_forward.w3.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.feed_forward.w3.weight"))?;
        let w2_k = resolve_vis_key(store, &format!("{base}.feed_forward.w2.weight"))
            .ok_or_else(|| anyhow::anyhow!("missing {base}.feed_forward.w2.weight"))?;

        let (w1, s1) = load_fp16_matrix(store, &w1_k)?;
        let (w3, s3) = load_fp16_matrix(store, &w3_k)?;
        if s1.len() != 2 || s1 != s3 {
            bail!("{base} feed_forward w1/w3 shape mismatch: {s1:?} / {s3:?}");
        }
        let (inter, ffn_in) = (s1[0] as usize, s1[1] as usize);
        if !inter.is_multiple_of(tp) {
            bail!("{base}.feed_forward.w1 rows={inter} not divisible by tp={tp}");
        }
        let local_inter = inter / tp;
        let ffn_shape = [inter, ffn_in];
        let mut w13_shards = Vec::with_capacity(tp);
        for r in 0..tp {
            let mut buf = Vec::with_capacity(2 * local_inter * ffn_in * 2);
            buf.extend_from_slice(row_slice_bytes(
                &w1,
                &ffn_shape,
                2,
                r * local_inter,
                local_inter,
            )?);
            buf.extend_from_slice(row_slice_bytes(
                &w3,
                &ffn_shape,
                2,
                r * local_inter,
                local_inter,
            )?);
            w13_shards.push(buf);
        }

        let (w2, s2) = load_fp16_matrix(store, &w2_k)?;
        if s2.len() != 2 || !(s2[1] as usize).is_multiple_of(tp) {
            bail!("{base}.feed_forward.w2 shape {s2:?} not col-shardable by tp={tp}");
        }
        let (w2_rows, w2_cols) = (s2[0] as usize, s2[1] as usize);
        let w2_shards = split_cols_tp(&w2, w2_rows, w2_cols, 2, tp)?;

        let entries = vec![
            PreparedShardedEntry {
                name: format!("{base}.attention.wqkv.weight"),
                dtype: "fp16",
                layout: "row_major",
                shape: vec![(3 * local_q) as i64, h_in as i64],
                per_rank: qkv_shards,
            },
            PreparedShardedEntry {
                name: format!("{base}.attention.wo.weight"),
                dtype: "fp16",
                layout: "row_major",
                shape: vec![wo_rows as i64, (wo_cols / tp) as i64],
                per_rank: wo_shards,
            },
            PreparedShardedEntry {
                name: format!("{base}.feed_forward.w13.weight"),
                dtype: "fp16",
                layout: "row_major",
                shape: vec![(2 * local_inter) as i64, ffn_in as i64],
                per_rank: w13_shards,
            },
            PreparedShardedEntry {
                name: format!("{base}.feed_forward.w2.weight"),
                dtype: "fp16",
                layout: "row_major",
                shape: vec![w2_rows as i64, (w2_cols / tp) as i64],
                per_rank: w2_shards,
            },
        ];
        write_sharded_entries_parallel(writers, &entries, checksum)?;
    }
    Ok(())
}
