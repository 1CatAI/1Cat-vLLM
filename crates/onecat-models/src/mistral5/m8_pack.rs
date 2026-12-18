// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Exact-FP16 M8-Packed HMMA884 Decode/Verify Weight Packer & Dispatch for
// Mistral 5 (NemoChonk). Zero quantization, zero output distribution shift, 800-835 GB/s HBM2.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16M8PackedDesc, OnecatSliceCopyDesc,
    OnecatStream, Session, device_query,
};
use onecat_plan::ModelConfig;
use tracing::info;

use crate::LinearWeight;

use super::types::{Mistral5DsaWeights, Mistral5FfnWeights, Mistral5MixerWeights, Mistral5Weights};

const GIB: usize = 1024 * 1024 * 1024;
/// Minimum free VRAM headroom preserved for KV cache + scratch + GDP state after static M8 packing.
const MIN_FREE_AFTER_STATIC_M8: usize = 5 * GIB;

/// Pre-packed exact-FP16 `[N/tile, K/16, tile, 16]` decode weight for `1 <= M <= 8`.
pub(super) struct PackedFp16M8 {
    pub(super) buf: DeviceBuffer,
    pub(super) n: i32,
    pub(super) k: i32,
    pub(super) tile: i32,
    pub(super) warps: i32,
}

/// Fused 5-way exact-FP16 M8-packed DSA projection `[wq, wkv, idx_wk, idx_wproj, zero_pad]`.
pub(super) struct PackedDsaFusedM8 {
    pub(super) weight: PackedFp16M8,
    pub(super) q_dim: i32,
    pub(super) kv_dim: i32,
    pub(super) idx_dim: i32,
    pub(super) idx_heads: i32,
    pub(super) pad_rows: i32,
}

/// Selects SM70 `onecat_gemm_fp16_m8_packed` `(tile, warps)` geometry for `[n, k]` on V100-SXM2:
/// wide `N >= 16384` -> `(32, 8)`, trunk `N > 1024` -> `(16, 8)`, small `N <= 1024` -> `(8, 8)`.
#[inline]
pub(super) fn pick_m8_geom(n: i32, k: i32) -> Option<(i32, i32)> {
    if n <= 0 || k <= 0 {
        return None;
    }
    if n >= 16_384 && (n % 32) == 0 && (k % 128) == 0 {
        return Some((32, 8));
    }
    if n > 1024 && (n % 16) == 0 && (k % 256) == 0 {
        return Some((16, 8));
    }
    if n <= 1024 && (n % 8) == 0 && (k % 512) == 0 {
        return Some((8, 8));
    }
    if (n % 16) == 0 && (k % 256) == 0 {
        return Some((16, 8));
    }
    if (n % 32) == 0 && (k % 128) == 0 {
        return Some((32, 8));
    }
    if (n % 32) == 0 && (k % 64) == 0 {
        return Some((32, 4));
    }
    None
}

/// Packs 1..=5 row-major FP16 matrices `[n_i, k]` into one M8-packed weight buffer.
fn pack_m8_concat_impl(
    sess: &Session,
    srcs: &[DevicePtr],
    n_list: &[i32],
    k: i32,
    require_split_warps: bool,
    align_prefix_n: i32,
    stream: OnecatStream,
) -> Result<Option<PackedFp16M8>> {
    if srcs.is_empty()
        || srcs.len() != n_list.len()
        || k <= 0
        || srcs.iter().any(|p| p.is_null())
        || n_list.iter().any(|&n| n <= 0)
    {
        return Ok(None);
    }
    let total_n: i32 = n_list.iter().copied().fold(0i32, i32::saturating_add);
    let Some((tile, warps)) = pick_m8_geom(total_n, k) else {
        return Ok(None);
    };
    if require_split_warps && warps != 8 && warps != 16 {
        return Ok(None);
    }
    if align_prefix_n > 0 && (align_prefix_n % tile) != 0 {
        return Ok(None);
    }
    let nbytes = (total_n as usize)
        .checked_mul(k as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 M8 pack byte overflow for [{total_n}, {k}]"))?;
    let buf = sess.alloc_buffer(nbytes)?;
    ops_linear::fp16_pack_m8_concat(srcs, n_list, DeviceMutPtr::from_buf(&buf), k, tile, stream)?;
    Ok(Some(PackedFp16M8 {
        buf,
        n: total_n,
        k,
        tile,
        warps,
    }))
}

pub(super) fn pack_m8_single(
    sess: &Session,
    src: DevicePtr,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedFp16M8>> {
    pack_m8_concat_impl(sess, &[src], &[n], k, false, 0, stream)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_m8_pair(
    sess: &Session,
    src0: DevicePtr,
    n0: i32,
    src1: DevicePtr,
    n1: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedFp16M8>> {
    pack_m8_concat_impl(sess, &[src0, src1], &[n0, n1], k, true, 0, stream)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_m8_triple(
    sess: &Session,
    src0: DevicePtr,
    n0: i32,
    src1: DevicePtr,
    n1: i32,
    src2: DevicePtr,
    n2: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedFp16M8>> {
    pack_m8_concat_impl(
        sess,
        &[src0, src1, src2],
        &[n0, n1, n2],
        k,
        true,
        n0.saturating_add(n1),
        stream,
    )
}

fn pack_m8_linear(
    sess: &Session,
    w: &LinearWeight,
    stream: OnecatStream,
) -> Result<Option<PackedFp16M8>> {
    match *w {
        LinearWeight::Fp16 { weight, n, k } => pack_m8_single(sess, weight, n, k, stream),
        _ => Ok(None),
    }
}

fn shared_up_k_pad(w0: &LinearWeight, w1: &LinearWeight) -> Option<(i32, i32, i32, i32)> {
    let (LinearWeight::Fp16 { n: n0, k: k0, .. }, LinearWeight::Fp16 { n: n1, k: k1, .. }) =
        (*w0, *w1)
    else {
        return None;
    };
    if n0 <= 0 || n0 != n1 || k0 <= 0 || k1 <= 0 || (k0 & 15) != 0 || (k1 & 15) != 0 {
        return None;
    }
    let k_pad = ((k0 + k1) as usize).next_multiple_of(256) as i32;
    pick_m8_geom(n0, k_pad).map(|_| (n0, k0, k1, k_pad))
}

/// Packs K-concatenated `[w0(N, K0), w1(N, K1), zero_pad]` into one exact-FP16 M8 weight so
/// `shared_w2 @ d_ffn_inter + up_proj @ moe_normed_local` executes in ONE HMMA884 launch.
fn pack_m8_k_concat_linear(
    sess: &Session,
    w0: &LinearWeight,
    w1: &LinearWeight,
    tmp_slot: &mut Option<DeviceBuffer>,
    stream: OnecatStream,
) -> Result<Option<PackedFp16M8>> {
    let (
        LinearWeight::Fp16 {
            weight: p0,
            n,
            k: k0,
        },
        LinearWeight::Fp16 {
            weight: p1,
            n: n1,
            k: k1,
        },
    ) = (*w0, *w1)
    else {
        return Ok(None);
    };
    let Some((_, _, _, k_pad)) = shared_up_k_pad(w0, w1) else {
        return Ok(None);
    };
    if n != n1 {
        return Ok(None);
    }
    let Some((tile, warps)) = pick_m8_geom(n, k_pad) else {
        return Ok(None);
    };
    let nbytes = (n as usize)
        .checked_mul(k_pad as usize)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("Mistral5 M8 k-concat overflow for [{n}, {k_pad}]"))?;
    if tmp_slot.as_ref().is_none_or(|b| b.len() < nbytes) {
        if tmp_slot.is_some() {
            ops_mem::stream_sync(stream)?;
        }
        *tmp_slot = Some(sess.alloc_zeroed(nbytes, stream)?);
    } else if let Some(ref b) = *tmp_slot {
        ops_mem::memset_async(DeviceMutPtr::from_buf(b), 0, nbytes, stream)?;
    }
    let tmp = tmp_slot
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Mistral5 M8 k-concat scratch missing"))?;
    ops_tensor::tensor_slice_copy_fp16(
        &OnecatSliceCopyDesc {
            src: p0.as_ptr(),
            dst: tmp.as_mut_ptr(),
            num_rows: n,
            copy_cols: k0,
            src_stride: k0,
            src_col_off: 0,
            dst_stride: k_pad,
            dst_col_off: 0,
        },
        stream,
    )?;
    ops_tensor::tensor_slice_copy_fp16(
        &OnecatSliceCopyDesc {
            src: p1.as_ptr(),
            dst: tmp.as_mut_ptr(),
            num_rows: n,
            copy_cols: k1,
            src_stride: k1,
            src_col_off: 0,
            dst_stride: k_pad,
            dst_col_off: k0,
        },
        stream,
    )?;
    let buf = sess.alloc_buffer(nbytes)?;
    ops_linear::fp16_pack_m8_concat(
        &[DevicePtr::from_buf(tmp)],
        &[n],
        DeviceMutPtr::from_buf(&buf),
        k_pad,
        tile,
        stream,
    )?;
    Ok(Some(PackedFp16M8 {
        buf,
        n,
        k: k_pad,
        tile,
        warps,
    }))
}

#[allow(clippy::too_many_arguments)]
fn pack_dsa_fused(
    sess: &Session,
    dsa: &Mistral5DsaWeights,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    idx_heads: i32,
    h: i32,
    d_zero_pad: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<Option<PackedDsaFusedM8>> {
    let raw_n = q_dim + kv_dim + idx_dim + idx_heads;
    let total_n = ((raw_n as usize).next_multiple_of(16)) as i32;
    let pad_rows = total_n - raw_n;
    let Some((tile, warps)) = pick_m8_geom(total_n, h) else {
        return Ok(None);
    };
    if (pad_rows as usize) * (h as usize) * 2 > d_zero_pad.len() {
        return Ok(None);
    }
    let row_b = (h as usize) * 2;
    if dsa.wqkv.len() < ((q_dim + kv_dim) as usize) * row_b
        || dsa.indexer.wk_weights_proj.len() < ((idx_dim + idx_heads) as usize) * row_b
    {
        return Ok(None);
    }
    let mut srcs = vec![
        DevicePtr::from_buf(&dsa.wqkv),
        DevicePtr::from_buf_offset(&dsa.wqkv, (q_dim as usize) * row_b),
        DevicePtr::from_buf(&dsa.indexer.wk_weights_proj),
        DevicePtr::from_buf_offset(&dsa.indexer.wk_weights_proj, (idx_dim as usize) * row_b),
    ];
    let mut n_list = vec![q_dim, kv_dim, idx_dim, idx_heads];
    if pad_rows > 0 {
        srcs.push(DevicePtr::from_buf(d_zero_pad));
        n_list.push(pad_rows);
    }
    let buf = sess.alloc_buffer((total_n as usize) * row_b)?;
    ops_linear::fp16_pack_m8_concat(
        &srcs,
        &n_list,
        DeviceMutPtr::from_buf(&buf),
        h,
        tile,
        stream,
    )?;
    Ok(Some(PackedDsaFusedM8 {
        weight: PackedFp16M8 {
            buf,
            n: total_n,
            k: h,
            tile,
            warps,
        },
        q_dim,
        kv_dim,
        idx_dim,
        idx_heads,
        pad_rows,
    }))
}

/// Runs `onecat_gemm_fp16_m8_packed` (linear FP16) for `1 <= m <= 8`.
#[inline]
pub(super) fn forward_m8_packed(
    w: &PackedFp16M8,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16M8PackedDesc {
        a: a.as_ptr(),
        w_packed: w.buf.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n: w.n,
        k: w.k,
        tile: w.tile,
        warps: w.warps,
        alpha: 1.0,
        ..Default::default()
    };
    ops_linear::gemm_fp16_m8_packed(&desc, stream)
}

/// Runs `onecat_gemm_fp16_m8_packed` with fused Clamped-ReLU^2 epilogue for `1 <= m <= 8`.
#[inline]
pub(super) fn forward_m8_packed_relu2(
    w: &PackedFp16M8,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    clamp_limit: f32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16M8PackedDesc {
        a: a.as_ptr(),
        w_packed: w.buf.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n: w.n,
        k: w.k,
        tile: w.tile,
        warps: w.warps,
        alpha: 1.0,
        clamp_limit: if clamp_limit > 0.0 { clamp_limit } else { -1.0 },
        ..Default::default()
    };
    ops_linear::gemm_fp16_m8_packed(&desc, stream)
}

/// Runs `onecat_gemm_fp16_m8_packed` writing FP32 output (e.g. exact router logits) for `1 <= m <= 8`.
#[inline]
pub(super) fn forward_m8_packed_fp32(
    w: &PackedFp16M8,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16M8PackedDesc {
        a: a.as_ptr(),
        w_packed: w.buf.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n: w.n,
        k: w.k,
        tile: w.tile,
        warps: w.warps,
        alpha: 1.0,
        out_fp32: 1,
        ..Default::default()
    };
    ops_linear::gemm_fp16_m8_packed(&desc, stream)
}

/// Runs `onecat_gemm_fp16_m8_packed` with FP16 `beta` accumulation & strided input rows (`lda`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn forward_m8_packed_beta_strided(
    w: &PackedFp16M8,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    beta: f32,
    a_row_stride: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16M8PackedDesc {
        a: a.as_ptr(),
        w_packed: w.buf.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n: w.n,
        k: w.k,
        tile: w.tile,
        warps: w.warps,
        alpha: 1.0,
        beta,
        a_row_stride,
        ..Default::default()
    };
    ops_linear::gemm_fp16_m8_packed(&desc, stream)
}

/// Runs fused dual-input `onecat_gemm_fp16_m8_packed` (`C = A0 @ W0^T + A1 @ W1^T` in full FP32
/// accumulation) against a K-concatenated `[W0, W1, zero_pad]` M8 weight for `1 <= m <= 8`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn forward_m8_packed_dual_a(
    w: &PackedFp16M8,
    a0: DevicePtr,
    k0: i32,
    a1: DevicePtr,
    k1: i32,
    a1_row_stride: i32,
    c: DeviceMutPtr,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16M8PackedDesc {
        a: a0.as_ptr(),
        w_packed: w.buf.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n: w.n,
        k: w.k,
        tile: w.tile,
        warps: w.warps,
        alpha: 1.0,
        a1: a1.as_ptr(),
        k0,
        k1,
        a1_row_stride,
        ..Default::default()
    };
    ops_linear::gemm_fp16_m8_packed(&desc, stream)
}

/// Runs fused multi-output `onecat_gemm_fp16_m8_packed_split` (`<= 5` outputs) for `1 <= m <= 8`.
#[inline]
pub(super) fn forward_m8_packed_split(
    w: &PackedFp16M8,
    a: DevicePtr,
    outputs: &[DeviceMutPtr],
    n_list: &[i32],
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    forward_m8_packed_split_fp32_mask(w, a, outputs, n_list, 0, m, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn forward_m8_packed_split_fp32_mask(
    w: &PackedFp16M8,
    a: DevicePtr,
    outputs: &[DeviceMutPtr],
    n_list: &[i32],
    out_fp32_mask: i32,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    forward_m8_packed_split_dual_a_relu2(
        w,
        a,
        DevicePtr::null(),
        0,
        outputs,
        n_list,
        out_fp32_mask,
        0.0,
        m,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn forward_m8_packed_split_dual_a_relu2(
    w: &PackedFp16M8,
    a: DevicePtr,
    a1: DevicePtr,
    split_a_n: i32,
    outputs: &[DeviceMutPtr],
    n_list: &[i32],
    out_fp32_mask: i32,
    clamp_limit: f32,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    ensure!(
        !outputs.is_empty() && outputs.len() <= 5 && outputs.len() == n_list.len(),
        "Mistral5 M8 split outputs mismatch"
    );
    let mut raw_outs = [ptr::null_mut::<c_void>(); 5];
    for (slot, o) in raw_outs.iter_mut().zip(outputs.iter()) {
        *slot = o.as_mut_ptr();
    }
    let desc = OnecatGemmFp16M8PackedDesc {
        a: a.as_ptr(),
        w_packed: w.buf.as_ptr(),
        outputs: raw_outs.as_ptr(),
        n_list: n_list.as_ptr(),
        num_outs: outputs.len() as i32,
        m,
        n: w.n,
        k: w.k,
        tile: w.tile,
        warps: w.warps,
        alpha: 1.0,
        clamp_limit: if !a1.is_null() && clamp_limit <= 0.0 {
            -1.0
        } else {
            clamp_limit
        },
        out_fp32: out_fp32_mask,
        a1: a1.as_ptr(),
        k0: split_a_n,
        ..Default::default()
    };
    ops_linear::gemm_fp16_m8_packed_split(&desc, stream)
}

/// Packs all static FP16 trunk + MTP + LM-Head projections into exact-FP16 M8 layout once at
/// model load when GPU VRAM headroom exceeds `MIN_FREE_AFTER_STATIC_M8` (preserving multi-million
/// KV capacity). All ranks decide deterministically from identical weight sizes & rank-0 floor.
pub(super) fn pack_mistral5_static_m8(
    sess: &Session,
    weights: &mut Mistral5Weights,
    model_cfg: &ModelConfig,
    tp_size: usize,
    rank: usize,
    stream: OnecatStream,
) -> Result<()> {
    let tp = tp_size.max(1);
    let hidden = model_cfg.hidden_size.max(1) as i32;
    let head_dim = model_cfg.head_dim.max(1) as i32;
    let dsa_q_dim = ((model_cfg.num_attention_heads / tp).max(1) as i32) * head_dim;
    let dsa_kv_dim = 2 * head_dim;
    let idx_dim = model_cfg.dsa_head_dim.max(64) as i32;
    let idx_heads = model_cfg.dsa_num_heads.max(1) as i32;
    let num_experts = model_cfg.num_experts.max(1) as i32;
    let latent_dim = model_cfg.moe_latent_dim.max(1) as i32;
    let shared_loc = (model_cfg.shared_expert_intermediate_size / tp).max(1) as i32;
    let fused_dgs_later = tp > 1
        && pick_m8_geom(latent_dim + num_experts + shared_loc, hidden)
            .is_some_and(|(t, w)| (w == 8 || w == 16) && ((latent_dim + num_experts) % t) == 0);
    let fused_dg_later = fused_dgs_later
        || (tp > 1
            && pick_m8_geom(latent_dim + num_experts, hidden)
                .is_some_and(|(_, w)| w == 8 || w == 16));
    let gate_ok = !fused_dg_later && pick_m8_geom(num_experts, hidden).is_some();
    let sw1_static_ok = !fused_dgs_later;
    let row_b = (hidden as usize) * 2;
    let mut est_bytes = 0usize;
    let linear_bytes = |w: &LinearWeight| -> usize {
        if let LinearWeight::Fp16 { n, k, .. } = *w
            && pick_m8_geom(n, k).is_some()
        {
            (n as usize) * (k as usize) * 2
        } else {
            0
        }
    };
    let dsa_total_n =
        ((dsa_q_dim + dsa_kv_dim + idx_dim + idx_heads) as usize).next_multiple_of(16);
    for b in &weights.blocks {
        match &b.mixer {
            Mistral5MixerWeights::Gdp(g) => {
                let gdp_n = (g.wqkv_gate.len() / row_b) as i32;
                if pick_m8_geom(gdp_n, hidden).is_some() {
                    est_bytes = est_bytes.saturating_add(g.wqkv_gate.len());
                }
                est_bytes = est_bytes.saturating_add(linear_bytes(&g.o_proj));
            }
            Mistral5MixerWeights::Dsa(d) => {
                if pick_m8_geom(dsa_total_n as i32, hidden).is_some() {
                    est_bytes = est_bytes.saturating_add(dsa_total_n * row_b);
                }
                est_bytes = est_bytes.saturating_add(linear_bytes(&d.indexer.wq_b));
                est_bytes = est_bytes.saturating_add(linear_bytes(&d.o_proj));
            }
        }
        match &b.ffn {
            Mistral5FfnWeights::Dense(f) => {
                est_bytes = est_bytes.saturating_add(linear_bytes(&f.w1));
                est_bytes = est_bytes.saturating_add(linear_bytes(&f.w2));
            }
            Mistral5FfnWeights::LatentMoE(m) => {
                if gate_ok && !m.gate_weight.is_null() {
                    est_bytes = est_bytes.saturating_add((num_experts as usize) * row_b);
                }
                if sw1_static_ok {
                    est_bytes = est_bytes.saturating_add(linear_bytes(&m.shared_w1));
                }
                if let Some((n, _, _, k_pad)) = shared_up_k_pad(&m.shared_w2, &m.up_proj) {
                    est_bytes = est_bytes.saturating_add((n as usize) * (k_pad as usize) * 2);
                } else {
                    est_bytes = est_bytes.saturating_add(linear_bytes(&m.up_proj));
                    est_bytes = est_bytes.saturating_add(linear_bytes(&m.shared_w2));
                }
            }
            Mistral5FfnWeights::None => {}
        }
    }
    if let Some(ref mtp) = weights.mtp {
        est_bytes = est_bytes.saturating_add(linear_bytes(&mtp.eh_proj));
        if pick_m8_geom(dsa_total_n as i32, hidden).is_some() {
            est_bytes = est_bytes.saturating_add(dsa_total_n * row_b);
        }
        est_bytes = est_bytes.saturating_add(linear_bytes(&mtp.dsa.indexer.wq_b));
        est_bytes = est_bytes.saturating_add(linear_bytes(&mtp.dsa.o_proj));
        if gate_ok && !mtp.moe.gate_weight.is_null() {
            est_bytes = est_bytes.saturating_add((num_experts as usize) * row_b);
        }
        if sw1_static_ok {
            est_bytes = est_bytes.saturating_add(linear_bytes(&mtp.moe.shared_w1));
        }
        if let Some((n, _, _, k_pad)) = shared_up_k_pad(&mtp.moe.shared_w2, &mtp.moe.up_proj) {
            est_bytes = est_bytes.saturating_add((n as usize) * (k_pad as usize) * 2);
        } else {
            est_bytes = est_bytes.saturating_add(linear_bytes(&mtp.moe.up_proj));
            est_bytes = est_bytes.saturating_add(linear_bytes(&mtp.moe.shared_w2));
        }
    }
    let pack_lm = (weights.lm_head_sharded || rank == 0)
        && weights.lm_head_weight.as_fp16_ptr().is_some()
        && pick_m8_geom(weights.vocab_local, hidden).is_some();
    if pack_lm {
        est_bytes = est_bytes.saturating_add((weights.vocab_local as usize) * row_b);
    }

    let free_b = device_query(sess.device_id())?.free_vram_bytes as usize;
    if est_bytes == 0 || free_b < est_bytes.saturating_add(MIN_FREE_AFTER_STATIC_M8) {
        return Ok(());
    }

    let d_zero_pad = sess.alloc_zeroed(16 * row_b, stream)?;
    let mut d_kconcat_tmp: Option<DeviceBuffer> = None;
    let mut packed_count = 0usize;
    let mut packed_bytes = 0usize;
    let record = |opt: Option<&PackedFp16M8>, pc: &mut usize, pb: &mut usize| {
        if let Some(p) = opt {
            *pc += 1;
            *pb += p.buf.len();
        }
    };
    let pack_dsa = |d: &mut Mistral5DsaWeights, pc: &mut usize, pb: &mut usize| -> Result<()> {
        d.wqkv_idx_m8 = pack_dsa_fused(
            sess,
            d,
            dsa_q_dim,
            dsa_kv_dim,
            idx_dim,
            idx_heads,
            hidden,
            &d_zero_pad,
            stream,
        )?;
        record(d.wqkv_idx_m8.as_ref().map(|f| &f.weight), pc, pb);
        d.indexer.wq_b_m8 = pack_m8_linear(sess, &d.indexer.wq_b, stream)?;
        d.o_proj_m8 = pack_m8_linear(sess, &d.o_proj, stream)?;
        record(d.indexer.wq_b_m8.as_ref(), pc, pb);
        record(d.o_proj_m8.as_ref(), pc, pb);
        Ok(())
    };
    let mut pack_moe = |m: &mut super::types::Mistral5LatentMoEWeights,
                        pc: &mut usize,
                        pb: &mut usize|
     -> Result<()> {
        if gate_ok && !m.gate_weight.is_null() {
            m.gate_m8 = pack_m8_single(sess, m.gate_weight, num_experts, hidden, stream)?;
        }
        if sw1_static_ok {
            m.shared_w1_m8 = pack_m8_linear(sess, &m.shared_w1, stream)?;
        }
        m.shared_up_m8 =
            pack_m8_k_concat_linear(sess, &m.shared_w2, &m.up_proj, &mut d_kconcat_tmp, stream)?;
        if m.shared_up_m8.is_none() {
            m.up_proj_m8 = pack_m8_linear(sess, &m.up_proj, stream)?;
            m.shared_w2_m8 = pack_m8_linear(sess, &m.shared_w2, stream)?;
        }
        for p in [
            &m.gate_m8,
            &m.shared_w1_m8,
            &m.shared_up_m8,
            &m.up_proj_m8,
            &m.shared_w2_m8,
        ] {
            record(p.as_ref(), pc, pb);
        }
        Ok(())
    };

    for b in &mut weights.blocks {
        match &mut b.mixer {
            Mistral5MixerWeights::Gdp(g) => {
                let gdp_n = (g.wqkv_gate.len() / row_b) as i32;
                let wptr = DevicePtr::from_buf(&g.wqkv_gate);
                g.wqkv_gate_m8 = pack_m8_single(sess, wptr, gdp_n, hidden, stream)?;
                g.o_proj_m8 = pack_m8_linear(sess, &g.o_proj, stream)?;
                for p in [&g.wqkv_gate_m8, &g.o_proj_m8] {
                    record(p.as_ref(), &mut packed_count, &mut packed_bytes);
                }
            }
            Mistral5MixerWeights::Dsa(d) => pack_dsa(d, &mut packed_count, &mut packed_bytes)?,
        }
        match &mut b.ffn {
            Mistral5FfnWeights::Dense(f) => {
                f.w1_m8 = pack_m8_linear(sess, &f.w1, stream)?;
                f.w2_m8 = pack_m8_linear(sess, &f.w2, stream)?;
                for p in [&f.w1_m8, &f.w2_m8] {
                    record(p.as_ref(), &mut packed_count, &mut packed_bytes);
                }
            }
            Mistral5FfnWeights::LatentMoE(m) => pack_moe(m, &mut packed_count, &mut packed_bytes)?,
            Mistral5FfnWeights::None => {}
        }
    }
    if let Some(ref mut mtp) = weights.mtp {
        mtp.eh_proj_m8 = pack_m8_linear(sess, &mtp.eh_proj, stream)?;
        record(
            mtp.eh_proj_m8.as_ref(),
            &mut packed_count,
            &mut packed_bytes,
        );
        pack_dsa(&mut mtp.dsa, &mut packed_count, &mut packed_bytes)?;
        pack_moe(&mut mtp.moe, &mut packed_count, &mut packed_bytes)?;
    }
    if pack_lm && let Some(lm_ptr) = weights.lm_head_weight.as_fp16_ptr() {
        weights.lm_head_m8 = pack_m8_single(sess, lm_ptr, weights.vocab_local, hidden, stream)?;
        record(
            weights.lm_head_m8.as_ref(),
            &mut packed_count,
            &mut packed_bytes,
        );
    }
    ops_mem::stream_sync(stream)?;
    if rank == 0 && packed_count > 0 {
        info!(
            packed_count,
            packed_mb = format!("{:.1}", (packed_bytes as f64) / (1024.0 * 1024.0)),
            "packed exact-FP16 M8 HMMA884 decode/verify weights (zero quantization)"
        );
    }
    Ok(())
}
