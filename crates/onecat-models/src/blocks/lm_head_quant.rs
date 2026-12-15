// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Quantized LM-Head builders (Bounded W8A8, HotVocab NVFP4 QPN2, QPN8/QPN4).

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQuantLayout,
    OnecatQuantizeNvfp4Desc, OnecatStream, Session,
};
use tracing::{info, warn};

use crate::LinearWeight;

use super::require_comm;

/// Mathematically bit-exact W8A8 `__dp4a` bounded Target Verify LM-head state.
pub struct BoundedW8A8State {
    pub w_i8: DeviceBuffer,
    pub s_g128: DeviceBuffer,
    pub e_row_l2: DeviceBuffer,
}

/// Evenly-sharded hot-vocabulary NVFP4 QPN2 draft LM head (Qwen3.5/3.8 MTP draft).
pub struct HotNvfp4DraftHead {
    pub _codes: DeviceBuffer,
    pub _scales: DeviceBuffer,
    pub d_vocab_ids: DeviceBuffer,
    pub vocab_local: i32,
    pub weight: LinearWeight,
}

/// Packed INT8-QPN8 or INT4-QPN4 LM-head weight slice (Qwen4 DFlash2 & Target QPN8-certify).
pub struct PackedQpnWeight {
    pub codes: DeviceBuffer,
    pub scales_f16: DeviceBuffer,
    pub n: i32,
    pub k: i32,
}

/// Hot-vocabulary QPN4 + QPN8 draft LM head (Qwen4 DFlash2 FR-Spec).
pub struct HotQpnDraftHead {
    pub hot_n: i32,
    pub d_hot_ids: DeviceBuffer,
    pub qpn4: PackedQpnWeight,
    pub qpn8: PackedQpnWeight,
}

/// Builds the mathematically bit-exact W8A8 `__dp4a` bounded Target Verify `lm_head`
/// when MTP is enabled and `lm_head` owns a disjoint vocabulary slice (sharded on TP>1 or full on TP=1)
/// with `hidden_size % 512 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn init_bounded_w8a8(
    sess: &Session,
    lm_head_fp16: DevicePtr,
    vocab_local: i32,
    hidden_size: i32,
    vocab_owned: bool,
    rank: usize,
    stream: OnecatStream,
) -> Result<Option<BoundedW8A8State>> {
    if !vocab_owned || lm_head_fp16.is_null() || vocab_local <= 0 || hidden_size % 512 != 0 {
        return Ok(None);
    }
    let n_loc = vocab_local as usize;
    let k_sz = hidden_size as usize;
    let w_i8_res = sess.alloc_buffer(n_loc * k_sz);
    let s_g128_res = sess.alloc_buffer(n_loc * (k_sz / 128) * 2);
    let e_row_res = sess.alloc_buffer(n_loc * 8);
    match (w_i8_res, s_g128_res, e_row_res) {
        (Ok(w_i8), Ok(s_g128), Ok(e_row_l2)) => {
            ops_lm_head::quantize_fp16_to_int8_g128_bounded(
                lm_head_fp16,
                DeviceMutPtr::from_buf(&w_i8),
                DeviceMutPtr::from_buf(&s_g128),
                DeviceMutPtr::from_buf(&e_row_l2),
                vocab_local,
                hidden_size,
                stream,
            )?;
            if rank == 0 {
                let mb = (n_loc * k_sz + n_loc * (k_sz / 128) * 2 + n_loc * 8) as f64
                    / (1024.0 * 1024.0);
                info!(
                    rows_per_rank = vocab_local,
                    vram_mb = format!("{mb:.1}"),
                    "initialized mathematically bit-exact W8A8 __dp4a bounded Target Verify lm_head"
                );
            }
            Ok(Some(BoundedW8A8State {
                w_i8,
                s_g128,
                e_row_l2,
            }))
        }
        _ => {
            if rank == 0 {
                warn!(
                    "insufficient VRAM headroom for bounded INT8-G128 Target Verify lm_head; keeping exact FP16 GEMV"
                );
            }
            Ok(None)
        }
    }
}

/// Packs a vocab-owned (sharded on TP>1 or full on TP=1) FP16 LM head into INT8-QPN8 and
/// optional INT4-QPN4 copies (Qwen4).
#[allow(clippy::too_many_arguments)]
pub fn pack_qpn8_qpn4_lm_heads(
    sess: &Session,
    lm_head_fp16: DevicePtr,
    vocab_owned: bool,
    vocab_local: i32,
    hidden_size: i32,
    enable_qpn4: bool,
    stream: OnecatStream,
) -> Result<(Option<PackedQpnWeight>, Option<PackedQpnWeight>)> {
    if !vocab_owned
        || lm_head_fp16.is_null()
        || vocab_local <= 0
        || (vocab_local % 32) != 0
        || !matches!(hidden_size, 2048 | 2560)
    {
        return Ok((None, None));
    }

    // For H=2560 (e.g. Flash-Next 48L, 248K vocab) when INT4-QPN4 is enabled, QPN4 covers both
    // lossless FP16-certified target verify (1<=M<=64) and draft fallback while saving ~161 MiB/GPU
    // of redundant INT8-QPN8 weight storage for KV cache.
    let skip_qpn8 = enable_qpn4 && hidden_size == 2560;
    let qpn8 = if skip_qpn8 {
        None
    } else {
        match (
            sess.alloc_buffer((vocab_local as usize) * (hidden_size as usize)),
            sess.alloc_buffer(((hidden_size / 128) as usize) * (vocab_local as usize) * 2),
        ) {
            (Ok(qpn8_codes), Ok(qpn8_scales)) => {
                ops_linear::int8_qpn8_quant_pack_fp16(
                    &[lm_head_fp16],
                    &[vocab_local],
                    DeviceMutPtr::from_buf(&qpn8_codes),
                    DeviceMutPtr::from_buf(&qpn8_scales),
                    hidden_size,
                    stream,
                )?;
                Some(PackedQpnWeight {
                    codes: qpn8_codes,
                    scales_f16: qpn8_scales,
                    n: vocab_local,
                    k: hidden_size,
                })
            }
            _ => {
                warn!(
                    vocab_local,
                    "insufficient VRAM headroom for INT8-QPN8 LM head; keeping exact FP16 LM head"
                );
                return Ok((None, None));
            }
        }
    };

    let qpn4 = if enable_qpn4 {
        match (
            sess.alloc_buffer(((vocab_local as usize) * (hidden_size as usize)) / 2),
            sess.alloc_buffer(((hidden_size as usize) / 64) * (vocab_local as usize) * 2),
        ) {
            (Ok(codes), Ok(scales_f16)) => {
                ops_linear::int4_qpn4_quant_pack_fp16(
                    lm_head_fp16,
                    DeviceMutPtr::from_buf(&codes),
                    DeviceMutPtr::from_buf(&scales_f16),
                    vocab_local,
                    hidden_size,
                    stream,
                )?;
                Some(PackedQpnWeight {
                    codes,
                    scales_f16,
                    n: vocab_local,
                    k: hidden_size,
                })
            }
            _ => {
                warn!(
                    vocab_local,
                    "insufficient VRAM headroom for INT4-QPN4 LM head; using INT8-QPN8 certify"
                );
                None
            }
        }
    } else {
        None
    };

    Ok((qpn8, qpn4))
}

/// Packs a vocab-owned FP16 LM head into INT4-QPN4 (`N % 32 == 0, K % 64 == 0`) in TP lockstep
/// for exact-FP16 Stage-2 certified greedy Target Verify (`1 <= M <= 8`), halving HBM traffic vs
/// W8A8 while preserving exact FP16 dot-product argmax and gracefully falling back on tight VRAM.
#[allow(clippy::too_many_arguments)]
pub fn pack_qpn4_lm_head(
    sess: &Session,
    comm: Option<&Comm>,
    rank: usize,
    tp_size: usize,
    lm_head_fp16: DevicePtr,
    vocab_owned: bool,
    vocab_local: i32,
    hidden_size: i32,
    d_local_flag: &DeviceBuffer,
    d_gather_flags: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<Option<PackedQpnWeight>> {
    if !vocab_owned
        || lm_head_fp16.is_null()
        || vocab_local <= 0
        || (vocab_local % 32) != 0
        || hidden_size <= 0
        || (hidden_size % 64) != 0
        || (tp_size > 1
            && (comm.is_none() || d_local_flag.len() < 4 || d_gather_flags.len() < tp_size * 4))
    {
        return Ok(None);
    }

    let n_loc = vocab_local as usize;
    let k_sz = hidden_size as usize;
    let codes_bytes = (n_loc * k_sz) / 2;
    let scales_bytes = (k_sz / 64) * n_loc * 2;
    let alloc = match (
        sess.alloc_buffer(codes_bytes),
        sess.alloc_buffer(scales_bytes),
    ) {
        (Ok(codes), Ok(scales_f16)) => Some((codes, scales_f16)),
        _ => None,
    };

    let all_ok = if tp_size > 1 {
        let comm_ref = require_comm(comm, "INT4-QPN4 verify lm_head lockstep")?;
        let local_ok = [i32::from(alloc.is_some())];
        d_local_flag.copy_from_host_slice(&local_ok, stream)?;
        ops_comm::all_gather(
            comm_ref,
            DevicePtr::from_buf(d_local_flag),
            DeviceMutPtr::from_buf(d_gather_flags),
            1,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        let mut flags = vec![0i32; tp_size];
        d_gather_flags.copy_to_host_slice(&mut flags, stream)?;
        ops_mem::stream_sync(stream)?;
        flags.into_iter().all(|v| v != 0)
    } else {
        alloc.is_some()
    };

    let Some((codes, scales_f16)) = (if all_ok { alloc } else { None }) else {
        if rank == 0 {
            warn!(
                vocab_local,
                hidden_size,
                "insufficient VRAM headroom for INT4-QPN4 Target Verify lm_head; keeping BoundedW8A8"
            );
        }
        return Ok(None);
    };

    ops_linear::int4_qpn4_quant_pack_fp16(
        lm_head_fp16,
        DeviceMutPtr::from_buf(&codes),
        DeviceMutPtr::from_buf(&scales_f16),
        vocab_local,
        hidden_size,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    if rank == 0 {
        let mb = (codes_bytes + scales_bytes) as f64 / (1024.0 * 1024.0);
        info!(
            rows_per_rank = vocab_local,
            hidden_size,
            vram_mb = format!("{mb:.1}"),
            "initialized INT4-QPN4 coarse + exact FP16 Stage-2 certified Target Verify lm_head"
        );
    }
    Ok(Some(PackedQpnWeight {
        codes,
        scales_f16,
        n: vocab_local,
        k: hidden_size,
    }))
}

/// Builds the evenly-sharded hot-vocabulary NVFP4 QPN2 draft `lm_head` across all TP ranks in lockstep.
#[allow(clippy::too_many_arguments)]
pub fn build_hot_nvfp4_draft_head(
    sess: &Session,
    comm: Option<&Comm>,
    rank: usize,
    tp_size: usize,
    vocab_size: i32,
    hidden_size: i32,
    vocab_local: i32,
    vocab_owned: bool,
    lm_head_fp16: DevicePtr,
    d_local_max_vals: &DeviceBuffer,
    d_gather_max_vals: &DeviceBuffer,
    d_workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<Option<HotNvfp4DraftHead>> {
    if lm_head_fp16.is_null()
        || hidden_size % 16 != 0
        || (!vocab_owned && tp_size > 1)
        || (tp_size > 1 && comm.is_none())
    {
        return Ok(None);
    }

    let vocab = vocab_size as usize;
    let align = 32 * tp_size;
    if vocab < align {
        return Ok(None);
    }

    // For large-vocab models (>= 163,840, e.g. Qwen3.5/3.8 248,320), keep 81,920 split-range
    // hot IDs: [0..61,000) (EN/Math/Code/ASCII) U [95,700..116,340) (dense CJK band, ~90% ZH)
    // U [vocab-280..vocab) (special tokens). Target Verify stays 100% exact full-vocabulary.
    let mut hot_ids: Vec<i32> = if vocab >= 163_840 {
        let hot_total = (81_920 / align) * align;
        let tail = 280usize.min(vocab);
        let cjk_lo = 95_700usize;
        let cjk_len = 20_640usize;
        let prefix = hot_total.saturating_sub(tail + cjk_len);
        let mut ids = Vec::with_capacity(hot_total);
        if cjk_lo >= prefix && cjk_lo + cjk_len <= vocab - tail {
            for t in 0..prefix {
                ids.push(t as i32);
            }
            for t in cjk_lo..(cjk_lo + cjk_len) {
                ids.push(t as i32);
            }
            for t in (vocab - tail)..vocab {
                ids.push(t as i32);
            }
        } else {
            let prefix_all = hot_total.saturating_sub(tail);
            for t in 0..prefix_all {
                ids.push(t as i32);
            }
            for t in (vocab - tail)..vocab {
                ids.push(t as i32);
            }
        }
        ids
    } else {
        let max_total = (vocab_local as usize) * tp_size;
        let padded = vocab.div_ceil(align) * align;
        let hot_total = if padded <= max_total {
            padded
        } else {
            (vocab / align) * align
        };
        let mut ids = Vec::with_capacity(hot_total);
        for t in 0..hot_total {
            ids.push(t.min(vocab - 1) as i32);
        }
        ids
    };

    let per_rank = hot_ids.len() / tp_size;
    if per_rank == 0 || per_rank > vocab_local as usize {
        return Ok(None);
    }

    // 1. Compute exact shared global_scale = max(|lm_head|) / 2688.0 across all ranks.
    let shard_elems = (vocab_local as i64) * (hidden_size as i64);
    ops_tensor::fp16_absmax(
        lm_head_fp16,
        shard_elems,
        DeviceMutPtr::from_buf(d_local_max_vals),
        stream,
    )?;
    let global_max = if tp_size > 1 {
        let comm_ref = require_comm(comm, "hot NVFP4 draft head absmax")?;
        ops_comm::all_gather(
            comm_ref,
            DevicePtr::from_buf(d_local_max_vals),
            DeviceMutPtr::from_buf(d_gather_max_vals),
            1,
            OnecatDtype::ONECAT_DTYPE_FP32,
            stream,
        )?;
        let mut gathered = vec![0.0f32; tp_size];
        d_gather_max_vals.copy_to_host_slice(&mut gathered, stream)?;
        ops_mem::stream_sync(stream)?;
        gathered.into_iter().fold(0.0f32, f32::max)
    } else {
        let mut val = [0.0f32; 1];
        d_local_max_vals.copy_to_host_slice(&mut val, stream)?;
        ops_mem::stream_sync(stream)?;
        val[0]
    };
    let global_scale = global_max.max(1e-12) / 2688.0f32;

    // 2. Quantize & redistribute hot rows evenly across all TP ranks via NVLink broadcast.
    let k = hidden_size as usize;
    let row_codes_bytes = k / 2;
    let row_scales_bytes = k / 16;
    let row_raw_bytes = row_codes_bytes + row_scales_bytes;
    let max_chunk_rows = (d_workspace.len() / row_raw_bytes).min(16_384);
    if max_chunk_rows == 0 {
        return Ok(None);
    }

    let my_start = rank * per_rank;
    let my_end = my_start + per_rank;
    let draft_raw_codes = sess.alloc_buffer(per_rank * row_codes_bytes)?;
    let draft_raw_scales = sess.alloc_buffer(per_rank * row_scales_bytes)?;
    let d_row_idx = sess.alloc_buffer(max_chunk_rows * 4)?;
    let shard_len = vocab_local as usize;

    for src_rank in 0..tp_size {
        let shard_lo = (src_rank * shard_len) as i32;
        let shard_hi = ((src_rank + 1) * shard_len) as i32;
        let owned: Vec<(usize, i32)> = hot_ids
            .iter()
            .enumerate()
            .filter_map(|(gpos, &tid)| {
                if tid >= shard_lo && tid < shard_hi {
                    Some((gpos, tid - shard_lo))
                } else {
                    None
                }
            })
            .collect();

        for chunk in owned.chunks(max_chunk_rows) {
            let c_len = chunk.len();
            let c_codes_bytes = c_len * row_codes_bytes;
            let c_scales_bytes = c_len * row_scales_bytes;
            let ws_codes = DeviceMutPtr::from_buf_offset(d_workspace, 0);
            let ws_scales = DeviceMutPtr::from_buf_offset(d_workspace, c_codes_bytes);

            let local_rows: Vec<i32> = if rank == src_rank {
                let rows: Vec<i32> = chunk.iter().map(|&(_, r)| r).collect();
                d_row_idx.copy_from_host_slice(&rows, stream)?;
                ops_tensor::quantize_fp16_to_nvfp4_raw(
                    &OnecatQuantizeNvfp4Desc {
                        src_fp16: lm_head_fp16.as_ptr(),
                        row_indices: DevicePtr::from_buf(&d_row_idx).as_typed_ptr::<i32>(),
                        out_codes: ws_codes.as_mut_ptr(),
                        out_scales: ws_scales.as_mut_ptr(),
                        num_rows: c_len as i32,
                        k: hidden_size,
                        global_scale,
                    },
                    stream,
                )?;
                rows
            } else {
                Vec::new()
            };

            if tp_size > 1 {
                let comm_ref = require_comm(comm, "hot NVFP4 draft head broadcast")?;
                ops_comm::broadcast(
                    comm_ref,
                    DeviceMutPtr::from_buf(d_workspace),
                    c_codes_bytes + c_scales_bytes,
                    src_rank as i32,
                    stream,
                )?;
            }

            let mut i = 0usize;
            while i < c_len {
                let gpos = chunk[i].0;
                if gpos >= my_start && gpos < my_end {
                    let run_start = i;
                    let mut run_len = 1usize;
                    while run_start + run_len < c_len
                        && chunk[run_start + run_len].0 == gpos + run_len
                        && gpos + run_len < my_end
                    {
                        run_len += 1;
                    }
                    let dst_off = gpos - my_start;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&draft_raw_codes, dst_off * row_codes_bytes),
                        DevicePtr::from_buf_offset(d_workspace, run_start * row_codes_bytes),
                        run_len * row_codes_bytes,
                        stream,
                    )?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(
                            &draft_raw_scales,
                            dst_off * row_scales_bytes,
                        ),
                        DevicePtr::from_buf_offset(
                            d_workspace,
                            c_codes_bytes + run_start * row_scales_bytes,
                        ),
                        run_len * row_scales_bytes,
                        stream,
                    )?;
                    i += run_len;
                } else {
                    i += 1;
                }
            }
            ops_mem::stream_sync(stream)?;
            drop(local_rows);
        }
    }

    // 3. Repack local slice into SM70 QPN2 layout and upload local->global vocab ID map.
    let qpn2_codes = sess.alloc_buffer(per_rank * row_codes_bytes)?;
    let qpn2_scales = sess.alloc_buffer(per_rank * row_scales_bytes)?;
    ops_linear::repack_nvfp4_to_qpn2(
        sess,
        DevicePtr::from_buf(&draft_raw_codes),
        DevicePtr::from_buf(&draft_raw_scales),
        DeviceMutPtr::from_buf(&qpn2_codes),
        DeviceMutPtr::from_buf(&qpn2_scales),
        (per_rank as i32, hidden_size),
        stream,
    )?;

    let my_ids: Vec<i32> = hot_ids.drain(my_start..my_end).collect();
    let d_vocab_ids = sess.alloc_buffer(per_rank * 4)?;
    d_vocab_ids.copy_from_host_slice(&my_ids, stream)?;
    ops_mem::stream_sync(stream)?;

    let weight = LinearWeight::Nvfp4 {
        codes: DevicePtr::from_buf(&qpn2_codes),
        scales: DevicePtr::from_buf(&qpn2_scales),
        global_scale,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        n: per_rank as i32,
        k: hidden_size,
    };
    let mb = (per_rank * row_raw_bytes) as f64 / (1024.0 * 1024.0);
    if rank == 0 {
        info!(
            hot_total = per_rank * tp_size,
            rows_per_rank = per_rank,
            vram_mb = format!("{mb:.1}"),
            "initialized NVFP4 QPN2 hot-vocabulary MTP draft lm_head (target verify stays exact FP16)"
        );
    }
    Ok(Some(HotNvfp4DraftHead {
        _codes: qpn2_codes,
        _scales: qpn2_scales,
        d_vocab_ids,
        vocab_local: per_rank as i32,
        weight,
    }))
}
