// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GPU Engram weights loader, decode, FP8 / GGUF wkv, TP4 AllGather, & FP32 gate.

use std::path::Path;
use std::ptr;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp8Desc,
    OnecatNgramGateDesc, OnecatQuantLayout, OnecatStream, Session,
};

use crate::blocks::require_comm;
use crate::{LinearWeight, StepInput};

use super::DeepseekV41Rank;
use super::engram_host::wait_engram_ticket_and_upload;
use super::types::{DSV41_ENGRAM_HEADS, DSV41_RMS_EPS, EngramRowCodec};
use onecat_weights::{SafetensorsSource, SourceDtype, WeightSource};

/// The Engram key/value projection `[5*H out, 6144 in]`, row-split over TP.
pub(super) enum EngramWkv {
    /// `engram_small.safetensors` FP8 block-32 codes (prepacked to QPN8 when they fit) and
    /// their scales, re-biased by the rows' `row_bias`.
    Fp8 {
        codes: DeviceBuffer,  // [local_cols, 6144] FP8 E4M3 (prepacked to QPN8)
        scales: DeviceBuffer, // [local_cols/32, 192] FP32
        qpn8: bool,
    },
    /// GGUF-native rows from the rank's `.1cw` (`layers.L.engram.wkv.weight`).
    Gguf(LinearWeight),
}

pub(super) struct EngramGpuWeights {
    pub(super) channel: usize,
    pub(super) codec: EngramRowCodec,
    pub(super) row_bias: i32,
    pub(super) q_weight_fp32: DeviceBuffer, // [4, H] FP32
    pub(super) k_weight_fp32: DeviceBuffer, // [4, H] FP32
    pub(super) wkv: EngramWkv,
    pub(super) local_cols: i32, // 5*H / tp_size = 6400
}

/// Loads one Engram layer's gate weights (F32 or BF16 `q_weight` / `k_weight` from
/// `small_path`) and its wkv: `gguf_wkv` when the pack carries it GGUF-native, else the FP8
/// `wkv.weight` / `wkv.scale` of `small_path`.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_engram_gpu_weights(
    sess: &Session,
    small_path: &Path,
    layer_id: usize,
    channel: usize,
    codec: EngramRowCodec,
    row_bias: i32,
    gguf_wkv: Option<LinearWeight>,
    rank: usize,
    tp_size: usize,
    hidden_size: usize,
    stream: OnecatStream,
) -> Result<EngramGpuWeights> {
    let sf = SafetensorsSource::open(small_path)?;
    let prefix = format!("layers.{layer_id}.engram");

    let read_f32 = |name: &str| -> Result<Vec<f32>> {
        let raw = sf.read_tensor_vec(name)?;
        Ok(match sf.meta(name).map(|m| m.dtype) {
            Some(SourceDtype::F32) => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            _ => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                    f32::from_bits(bits << 16)
                })
                .collect(),
        })
    };

    let q_f32 = read_f32(&format!("{prefix}.q_weight"))?;
    let k_f32 = read_f32(&format!("{prefix}.k_weight"))?;
    anyhow::ensure!(
        q_f32.len() == 4 * hidden_size && k_f32.len() == q_f32.len(),
        "invalid {prefix} gate shape"
    );
    let q_weight_fp32 = sess.alloc_buffer(q_f32.len() * 4)?;
    let k_weight_fp32 = sess.alloc_buffer(k_f32.len() * 4)?;
    q_weight_fp32.copy_from_host_slice(&q_f32, stream)?;
    k_weight_fp32.copy_from_host_slice(&k_f32, stream)?;

    let total_cols = 5 * hidden_size; // 25600
    let local_cols = total_cols / tp_size; // 6400
    if let Some(wkv) = gguf_wkv {
        ensure!(
            matches!(wkv, LinearWeight::GgufNative { .. })
                && wkv.out_features() as usize == local_cols
                && wkv.in_features() == 6144,
            "{prefix}.wkv.weight in the pack must be GGUF-native [{local_cols}, 6144]"
        );
        // FP8 rows carry 2^row_bias, which only the FP8 wkv scales take back out.
        ensure!(
            codec == EngramRowCodec::Iq4Nl144 || row_bias == 0,
            "{prefix}: a GGUF-native wkv needs unbiased rows, got FP8 rows with row_bias {row_bias}"
        );
        return Ok(EngramGpuWeights {
            channel,
            codec,
            row_bias,
            q_weight_fp32,
            k_weight_fp32,
            wkv: EngramWkv::Gguf(wkv),
            local_cols: local_cols as i32,
        });
    }
    let w_bytes = sf.read_row_slice(
        &format!("{prefix}.wkv.weight"),
        rank * local_cols,
        local_cols,
    )?;
    anyhow::ensure!(
        w_bytes.len() == local_cols * 6144,
        "invalid {prefix} wkv weight shape"
    );
    let wkv_codes_fp8 = sess.alloc_buffer(w_bytes.len())?;
    wkv_codes_fp8.copy_from_host_slice(&w_bytes, stream)?;

    let total_sn = total_cols / 32; // 800
    let local_sn = total_sn / tp_size; // 200
    let s_u8 = sf.read_row_slice(&format!("{prefix}.wkv.scale"), rank * local_sn, local_sn)?;
    anyhow::ensure!(
        s_u8.len() == local_sn * 192,
        "invalid {prefix} wkv scale shape"
    );
    let s_f32: Vec<f32> = s_u8
        .into_iter()
        .map(|b| {
            if b == 255 {
                f32::NAN
            } else {
                let shifted = (b as i32) - row_bias;
                if shifted <= 0 {
                    f32::from_bits(0x0040_0000) * 2.0f32.powi(shifted)
                } else {
                    f32::from_bits((shifted as u32) << 23)
                }
            }
        })
        .collect();
    let wkv_scales_fp32 = sess.alloc_buffer(s_f32.len() * 4)?;
    wkv_scales_fp32.copy_from_host_slice(&s_f32, stream)?;

    Ok(EngramGpuWeights {
        channel,
        codec,
        row_bias,
        q_weight_fp32,
        k_weight_fp32,
        wkv: EngramWkv::Fp8 {
            codes: wkv_codes_fp8,
            scales: wkv_scales_fp32,
            qpn8: false,
        },
        local_cols: local_cols as i32,
    })
}

impl DeepseekV41Rank {
    pub(super) fn prepare_engram_rows(
        &self,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        for channel in &self.engram_channels {
            // Reclaim finished pinned DMA buffers before acquiring the next step's pinned slot.
            channel.dma_ring.drain_ready()?;
            let ticket = channel.host.start_fetch_for_step(
                self.rank,
                self.tp_size,
                input,
                padded_tokens,
                async_bg,
            )?;
            let mut pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?;
            if async_bg {
                *pending = Some(ticket);
            } else {
                wait_engram_ticket_and_upload(&ticket, &channel.raw, &channel.dma_ring, stream)?;
                *pending = None;
            }
        }
        Ok(())
    }

    /// Completes any background Engram fetch queued by `prepare_*_async_engram` and enqueues
    /// the pinned H2D upload into `channel.raw` on `stream` (must run before `graph_cache.launch`).
    pub fn finish_engram_upload(&self, stream: OnecatStream) -> Result<()> {
        for channel in &self.engram_channels {
            let pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
                .take();
            if let Some(ticket) = pending {
                wait_engram_ticket_and_upload(&ticket, &channel.raw, &channel.dma_ring, stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn run_engram(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let channel = &self.engram_channels[engram.channel];
        let pending = channel
            .pending
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
            .take();
        if let Some(ticket) = pending {
            wait_engram_ticket_and_upload(&ticket, &channel.raw, &channel.dma_ring, stream)?;
        }
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        match engram.codec {
            EngramRowCodec::Fp8Rows264 => ops_mhc::ngram_embed_decode_rows_fp16(
                DevicePtr::from_buf(&channel.raw),
                DeviceMutPtr::from_buf(&self.d_engram_emb),
                num_rows,
                engram.row_bias,
                stream,
            )?,
            EngramRowCodec::Iq4Nl144 => ops_mhc::ngram_embed_decode_rows_iq4nl_fp16(
                DevicePtr::from_buf(&channel.raw),
                DeviceMutPtr::from_buf(&self.d_engram_emb),
                num_rows,
                stream,
            )?,
        }

        match &engram.wkv {
            EngramWkv::Fp8 {
                codes,
                scales,
                qpn8,
            } => {
                let wkv_layout = if *qpn8 {
                    OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8
                } else {
                    OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
                };
                let wkv_desc = OnecatGemmFp8Desc {
                    input: self.d_engram_emb.as_ptr(),
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    bias: ptr::null(),
                    output: self.d_engram_local.as_mut_ptr(),
                    workspace: self.d_workspace.as_mut_ptr(),
                    workspace_bytes: self.d_workspace.len(),
                    m: num_tokens,
                    n: engram.local_cols,
                    k: 6144,
                    block_n: 32,
                    block_k: 32,
                    layout: wkv_layout,
                };
                ops_linear::gemm_fp8(sess, &wkv_desc, stream)?;
            }
            EngramWkv::Gguf(wkv) => wkv.forward(
                sess,
                self.d_engram_emb.as_ptr(),
                self.d_engram_local.as_mut_ptr(),
                num_tokens,
                self.d_workspace.as_mut_ptr(),
                self.d_workspace.len(),
                stream,
            )?,
        }

        let total = num_tokens as usize;
        let local_cols = engram.local_cols as usize;
        let hidden_stride_bytes = (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let gathered_bytes_per_row = self.tp_size * local_cols * 2;
        // Borrow `d_workspace` when prefilling, capped to a single 4 MiB/rank NVLink
        // push-write slot (16 MiB total for TP4 -> <= 320 rows) for 1-barrier AllGather!
        let max_ws_bytes = if self.tp_size > 1 {
            self.d_workspace.len().min(16 * 1024 * 1024)
        } else {
            self.d_workspace.len()
        };
        let (use_ws_gather, chunk) =
            if total > self.engram_gather_chunk_rows && max_ws_bytes >= gathered_bytes_per_row {
                let max_rows = (max_ws_bytes / gathered_bytes_per_row).max(1);
                let chunk_rows = if self.tp_size > 1 {
                    max_rows.min(320)
                } else {
                    max_rows
                };
                (true, chunk_rows)
            } else {
                (false, self.engram_gather_chunk_rows.max(1))
            };

        let run_gate_span = |range_start: usize, range_end: usize| -> Result<()> {
            let mut start = range_start;
            while start < range_end {
                let rows = (range_end - start).min(chunk);
                let local_ptr =
                    DevicePtr::from_buf_offset(&self.d_engram_local, start * local_cols * 2);
                let gathered_ptr = if self.tp_size > 1 {
                    let dst_buf = if use_ws_gather {
                        &self.d_workspace
                    } else {
                        &self.d_engram_gathered
                    };
                    ops_comm::all_gather(
                        require_comm(comm, "DeepSeek-V4.1 Engram all_gather")?,
                        local_ptr,
                        DeviceMutPtr::from_buf(dst_buf),
                        rows * local_cols,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    DevicePtr::from_buf(dst_buf)
                } else {
                    local_ptr
                };

                let hidden_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_hidden_fp32, start * hidden_stride_bytes);
                ops_mhc::ngram_embed_gate_fp32(
                    &OnecatNgramGateDesc {
                        key: gathered_ptr.as_ptr(),
                        q_weight_fp32: DevicePtr::from_buf(&engram.q_weight_fp32)
                            .as_typed_ptr::<f32>(),
                        k_weight_fp32: DevicePtr::from_buf(&engram.k_weight_fp32)
                            .as_typed_ptr::<f32>(),
                        hidden_inout_fp32: hidden_ptr.as_typed_mut_ptr::<f32>(),
                        num_tokens: rows as i32,
                        hidden_size: self.hidden_size,
                        tp_size: self.tp_size as i32,
                        local_cols: engram.local_cols,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
                    stream,
                )?;
                start += rows;
            }
            Ok(())
        };

        if self.step_image_runs.is_empty() {
            run_gate_span(0, total)?;
        } else {
            // DeepSeek-V4.1 vision contract: image token spans receive gate = 0 (skip gate completely).
            for &(run_start, run_len, is_img) in &self.step_image_runs {
                if is_img || run_len <= 0 || run_start >= num_tokens {
                    continue;
                }
                let rs = run_start as usize;
                let re = ((run_start + run_len).min(num_tokens)) as usize;
                run_gate_span(rs, re)?;
            }
        }
        Ok(())
    }
}
