// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Dense GQA Attention & SwiGLU MLP Execution Helpers (`llama_qwen`, `inkling2`).

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::linear::{self as ops_linear, OnecatDenseLinearExDesc};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatDtype, OnecatGgmlType,
    OnecatPagedAttnDesc, OnecatQkNormMropeKvDesc, OnecatQkNormRopeKvDesc, OnecatQuantLayout,
    OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::LinearWeight;

use super::kv_arena::PagedKvArena;
use super::step_io::StepDeviceStaging;
use super::{DenseKvProj, DenseMlpWeights, DenseQkvProj, forward_linear_opt_bias, is_unsupported};

/// Shared activation buffers & static model dims for one dense GQA attention block.
pub struct DenseGqaBuffers<'a> {
    pub d_hidden: &'a DeviceBuffer,
    pub d_fused_proj: &'a DeviceBuffer,
    pub d_q: &'a DeviceBuffer,
    pub d_gate: &'a DeviceBuffer,
    pub d_k: &'a DeviceBuffer,
    pub d_v: &'a DeviceBuffer,
    pub d_attn_out: &'a DeviceBuffer,
    pub cos_sin_cache: &'a DeviceBuffer,
    pub step_io: &'a StepDeviceStaging,
    pub kv_arena: &'a PagedKvArena,
}

/// Shared static dimensions for dense GQA attention.
#[derive(Clone, Copy)]
pub struct DenseGqaDims {
    pub rank: usize,
    pub local_q_heads: i32,
    pub local_kv_heads: i32,
    pub head_dim: i32,
    pub rotary_dim: i32,
    pub rope_theta: f32,
    pub mrope_section: [i32; 3],
    pub mrope_interleaved: bool,
    pub rms_eps: f32,
    pub gemma_rms_norm: bool,
}

/// Runs QKV projection (fused or separate, optional gate & bias) -> QK-Norm + RoPE + KV write
/// -> PagedAttention (gated or ungated) -> `o_proj` into `d_hidden`.
#[allow(clippy::too_many_arguments)]
pub fn forward_dense_gqa_attn(
    sess: &Session,
    lora: super::lora::LayerLora<'_>,
    bufs: &DenseGqaBuffers<'_>,
    dims: DenseGqaDims,
    qkv: &DenseQkvProj,
    q_norm_w: DevicePtr,
    k_norm_w: DevicePtr,
    o_proj: &LinearWeight,
    o_bias: DevicePtr,
    kv_layer_idx: usize,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    softmax_scale: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let q_dim = dims.local_q_heads * dims.head_dim;
    let kv_dim = dims.local_kv_heads * dims.head_dim;
    let hidden_in = DevicePtr::from_buf(bufs.d_hidden);

    match qkv {
        DenseQkvProj::FusedAll {
            qkv_proj,
            bias,
            has_gate,
        } => {
            forward_linear_opt_bias(
                sess,
                qkv_proj,
                *bias,
                hidden_in,
                DeviceMutPtr::from_buf(bufs.d_fused_proj),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            let fused = DevicePtr::from_buf(bufs.d_fused_proj);
            let (o1, o2, o3, d1, d2, d3) = if *has_gate {
                (
                    bufs.d_gate.as_mut_ptr(),
                    bufs.d_k.as_mut_ptr(),
                    bufs.d_v.as_mut_ptr(),
                    q_dim,
                    kv_dim,
                    kv_dim,
                )
            } else {
                (
                    bufs.d_k.as_mut_ptr(),
                    bufs.d_v.as_mut_ptr(),
                    DeviceMutPtr::null().as_mut_ptr(),
                    kv_dim,
                    kv_dim,
                    0,
                )
            };
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: fused.as_ptr(),
                    out0: bufs.d_q.as_mut_ptr(),
                    out1: o1,
                    out2: o2,
                    out3: o3,
                    num_tokens,
                    d0: q_dim,
                    d1,
                    d2,
                    d3,
                },
                stream,
            )?;
        }
        DenseQkvProj::Separate {
            q_proj,
            q_bias,
            q_gate_proj,
            kv,
        } => {
            forward_linear_opt_bias(
                sess,
                q_proj,
                *q_bias,
                hidden_in,
                DeviceMutPtr::from_buf(bufs.d_q),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            if let Some(q_gate) = q_gate_proj {
                q_gate.forward(
                    sess,
                    hidden_in.as_ptr(),
                    bufs.d_gate.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
            }
            match kv {
                DenseKvProj::Fused { kv_proj, bias } => {
                    forward_linear_opt_bias(
                        sess,
                        kv_proj,
                        *bias,
                        hidden_in,
                        DeviceMutPtr::from_buf(bufs.d_fused_proj),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    ops_tensor::split_4way_fp16(
                        &OnecatSplit4WayDesc {
                            src: bufs.d_fused_proj.as_ptr(),
                            out0: bufs.d_k.as_mut_ptr(),
                            out1: bufs.d_v.as_mut_ptr(),
                            out2: DeviceMutPtr::null().as_mut_ptr(),
                            out3: DeviceMutPtr::null().as_mut_ptr(),
                            num_tokens,
                            d0: kv_dim,
                            d1: kv_dim,
                            d2: 0,
                            d3: 0,
                        },
                        stream,
                    )?;
                }
                DenseKvProj::Separate {
                    k_proj,
                    k_bias,
                    v_proj,
                    v_bias,
                } => {
                    forward_linear_opt_bias(
                        sess,
                        k_proj,
                        *k_bias,
                        hidden_in,
                        DeviceMutPtr::from_buf(bufs.d_k),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    forward_linear_opt_bias(
                        sess,
                        v_proj,
                        *v_bias,
                        hidden_in,
                        DeviceMutPtr::from_buf(bufs.d_v),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
        }
    }

    lora.qkv(
        bufs.d_hidden,
        bufs.d_q,
        bufs.d_gate,
        bufs.d_k,
        bufs.d_v,
        stream,
    )?;
    let kv = bufs.kv_arena.layer(kv_layer_idx);
    if bufs.step_io.has_active_mrope {
        ops_attention::qk_norm_mrope_kv_write(
            &OnecatQkNormMropeKvDesc {
                q: bufs.d_q.as_mut_ptr(),
                k: bufs.d_k.as_mut_ptr(),
                v: bufs.d_v.as_ptr(),
                q_norm_w: q_norm_w.as_ptr(),
                k_norm_w: k_norm_w.as_ptr(),
                cos_sin_cache: bufs.cos_sin_cache.as_ptr(),
                mrope_positions: bufs.step_io.mrope_positions_ptr().as_typed_ptr::<i32>(),
                slot_mapping: bufs.step_io.d_slot_mapping.as_ptr() as *const i32,
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                rope_theta: f64::from(dims.rope_theta),
                mrope_section: dims.mrope_section,
                num_tokens,
                num_q_heads: dims.local_q_heads,
                num_kv_heads: dims.local_kv_heads,
                head_dim: dims.head_dim,
                rotary_dim: dims.rotary_dim,
                qkv_stride: 0,
                kv_block_size: bufs.kv_arena.block_size,
                eps: dims.rms_eps,
                kv_codec: bufs.kv_arena.kv_codec,
                gemma_norm: dims.gemma_rms_norm,
                neox_style: true,
                interleaved_mrope: dims.mrope_interleaved,
            },
            stream,
        )?;
    } else {
        ops_attention::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: bufs.d_q.as_mut_ptr(),
                k: bufs.d_k.as_mut_ptr(),
                v: bufs.d_v.as_ptr(),
                q_norm_w: q_norm_w.as_ptr(),
                k_norm_w: k_norm_w.as_ptr(),
                cos_sin_cache: bufs.cos_sin_cache.as_ptr(),
                positions: bufs.step_io.d_positions.as_ptr() as *const i32,
                slot_mapping: bufs.step_io.d_slot_mapping.as_ptr() as *const i32,
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                num_tokens,
                num_q_heads: dims.local_q_heads,
                num_kv_heads: dims.local_kv_heads,
                head_dim: dims.head_dim,
                rotary_dim: dims.rotary_dim,
                block_size: bufs.kv_arena.block_size,
                rms_eps: dims.rms_eps,
                gemma_norm: dims.gemma_rms_norm,
                neox_style: true,
                kv_codec: bufs.kv_arena.kv_codec,
            },
            stream,
        )?;
    }

    let pa_desc = OnecatPagedAttnDesc {
        q: bufs.d_q.as_ptr(),
        k_cache: kv.k_cache.as_ptr(),
        v_cache: kv.v_cache.as_ptr(),
        k_scales: kv.k_scales_ptr(),
        v_scales: kv.v_scales_ptr(),
        block_table: bufs.step_io.d_block_table.as_ptr() as *const i32,
        seq_lens: bufs.step_io.d_seq_lens.as_ptr() as *const i32,
        query_start_loc: bufs.step_io.d_query_start_loc.as_ptr() as *const i32,
        output: bufs.d_attn_out.as_mut_ptr(),
        workspace: ws_ptr.as_mut_ptr(),
        workspace_bytes: ws_bytes,
        num_seqs,
        num_tokens,
        max_q_len,
        max_kv_len,
        max_blocks_per_seq,
        num_q_heads: dims.local_q_heads,
        num_kv_heads: dims.local_kv_heads,
        head_dim: dims.head_dim,
        block_size: bufs.kv_arena.block_size,
        sliding_window: 0,
        softmax_scale,
        kv_codec: bufs.kv_arena.kv_codec,
        is_causal: true,
    };
    if qkv.has_output_gate() {
        ops_attention::paged_attention_gated_fp16(
            sess,
            &pa_desc,
            DevicePtr::from_buf(bufs.d_gate),
            stream,
        )?;
    } else {
        ops_attention::paged_attention(sess, &pa_desc, stream)?;
    }

    let eff_bias = if dims.rank == 0 {
        o_bias
    } else {
        DevicePtr::null()
    };
    forward_linear_opt_bias(
        sess,
        o_proj,
        eff_bias,
        DevicePtr::from_buf(bufs.d_attn_out),
        DeviceMutPtr::from_buf(bufs.d_hidden),
        num_tokens,
        ws_ptr,
        ws_bytes,
        stream,
    )?;
    lora.apply(
        onecat_weights::lora::PeftLoraTarget::OProj,
        bufs.d_attn_out,
        bufs.d_hidden,
        stream,
    )
}

/// Runs a dense SwiGLU MLP (fused `gate_up_proj` with optional fused SiLU-mul, or separate)
/// followed by `down_proj` into `d_hidden`.
#[allow(clippy::too_many_arguments)]
pub fn forward_dense_mlp(
    sess: &Session,
    lora: super::lora::LayerLora<'_>,
    mlp: &DenseMlpWeights,
    rank: usize,
    inter_local: i32,
    d_hidden: &DeviceBuffer,
    d_gate_up: &DeviceBuffer,
    d_mlp_mid: &DeviceBuffer,
    d_mlp_aux: &DeviceBuffer,
    num_tokens: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let (down_proj, down_bias) = match mlp {
        DenseMlpWeights::FusedGateUp {
            gate_up_proj,
            down_proj,
            down_bias,
        } => {
            let fused = !lora.gate_up_active()
                && gate_up_proj.try_forward_fused_silu_mul(
                    sess,
                    d_hidden.as_ptr(),
                    d_mlp_mid.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
            if !fused {
                gate_up_proj.forward(
                    sess,
                    d_hidden.as_ptr(),
                    d_gate_up.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                lora.gate_up(d_hidden, d_gate_up, stream)?;
                ops_norm::silu_and_mul_fp16(
                    DevicePtr::from_buf(d_gate_up),
                    DeviceMutPtr::from_buf(d_mlp_mid),
                    num_tokens,
                    inter_local,
                    0.0,
                    stream,
                )?;
            }
            (down_proj, *down_bias)
        }
        DenseMlpWeights::Separate {
            gate_proj,
            up_proj,
            down_proj,
            down_bias,
        } => {
            gate_proj.forward(
                sess,
                d_hidden.as_ptr(),
                d_mlp_mid.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            up_proj.forward(
                sess,
                d_hidden.as_ptr(),
                d_mlp_aux.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            ops_tensor::concat_2way_fp16(
                DevicePtr::from_buf(d_mlp_mid),
                DevicePtr::from_buf(d_mlp_aux),
                DeviceMutPtr::from_buf(d_gate_up),
                num_tokens,
                inter_local,
                inter_local,
                stream,
            )?;
            lora.gate_up(d_hidden, d_gate_up, stream)?;
            ops_norm::silu_and_mul_fp16(
                DevicePtr::from_buf(d_gate_up),
                DeviceMutPtr::from_buf(d_mlp_mid),
                num_tokens,
                inter_local,
                0.0,
                stream,
            )?;
            (down_proj, *down_bias)
        }
    };
    let eff_bias = if rank == 0 {
        down_bias
    } else {
        DevicePtr::null()
    };
    forward_linear_opt_bias(
        sess,
        down_proj,
        eff_bias,
        DevicePtr::from_buf(d_mlp_mid),
        DeviceMutPtr::from_buf(d_hidden),
        num_tokens,
        ws_ptr,
        ws_bytes,
        stream,
    )?;
    lora.apply(
        onecat_weights::lora::PeftLoraTarget::DownProj,
        d_mlp_mid,
        d_hidden,
        stream,
    )
}

/// In-place converts an FP8 blockwise linear weight (`block_n % 32 == 0, block_k % 16 == 0,
/// N % 32 == 0, K % 128 == 0`) to SM70 QPN8 TensorCore fragment order (`ONECAT_LAYOUT_FP8_QPN8`)
/// using `ws` as scratch (zero extra persistent VRAM).
pub fn prepack_fp8_qpn8_in_place(
    w: &mut LinearWeight,
    ws: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<bool> {
    let LinearWeight::Fp8 {
        codes,
        layout,
        block_n,
        block_k,
        n,
        k,
        ..
    } = w
    else {
        return Ok(false);
    };
    if !matches!(
        *layout,
        OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR | OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
    ) || *block_n <= 0
        || (*block_n % 32) != 0
        || *block_k <= 0
        || (*block_k % 16) != 0
        || (*n % 32) != 0
        || (*k % 128) != 0
    {
        return Ok(false);
    }
    let nbytes = (*n as usize) * (*k as usize);
    if nbytes == 0 || nbytes > ws.len() {
        return Ok(false);
    }
    ops_moe::moe_fp8_qpn8_prepack(*codes, DeviceMutPtr::from_buf(ws), 1, *n, *k, stream)?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(codes.as_u64()),
        DevicePtr::from_buf(ws),
        nbytes,
        stream,
    )?;
    *layout = OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8;
    Ok(true)
}

/// Returns `true` when `w` consumes K16-packed activations on the SM70 `M = 9..=40` SOTA path.
#[inline]
pub fn supports_k16_activation(w: &LinearWeight) -> bool {
    matches!(
        w,
        LinearWeight::Nvfp4 {
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
            ..
        } | LinearWeight::Fp8 {
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            ..
        }
    )
}

/// Unified multi-quantization dense linear call parameters covering all 6 quantizations
/// (`NVFP4`, `FP8`, `W4A16`, `W8A16`, `BF16/FP16`, `GGUF`).
pub struct DenseLinearExCall<'a> {
    pub a_fp16: DevicePtr,
    pub a_k16: DevicePtr,
    pub weights: &'a [&'a LinearWeight],
    pub outputs: &'a [(DeviceMutPtr, i32)],
    pub out_k16: DeviceMutPtr,
    pub ba_tail: Option<(DevicePtr, DeviceMutPtr, i32)>,
    pub dp: Option<&'a DirectPushMailbox>,
    pub num_tokens: i32,
    pub fuse_silu_mul: bool,
    pub ws_ptr: DeviceMutPtr,
    pub ws_bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct WeightMetaKey {
    dtype: OnecatDtype,
    layout: OnecatQuantLayout,
    ggml_type: OnecatGgmlType,
    k: i32,
    block_n: i32,
    block_k: i32,
    has_zero_point: bool,
    zeros_are_fp16: bool,
}

#[inline]
fn extract_weight_slot(
    w: &LinearWeight,
) -> (WeightMetaKey, DevicePtr, DevicePtr, DevicePtr, f32, i32) {
    let mut m = WeightMetaKey {
        dtype: OnecatDtype::ONECAT_DTYPE_FP16,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        ggml_type: OnecatGgmlType::ONECAT_GGML_Q4_0,
        k: 0,
        block_n: 0,
        block_k: 0,
        has_zero_point: false,
        zeros_are_fp16: false,
    };
    let null = DevicePtr::null();
    match *w {
        LinearWeight::Nvfp4 {
            codes,
            scales,
            global_scale,
            layout,
            n,
            k,
        } => {
            (m.dtype, m.layout, m.k) = (OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1, layout, k);
            (m, codes, scales, null, global_scale, n)
        }
        LinearWeight::Fp8 {
            codes,
            scales,
            layout,
            block_n,
            block_k,
            n,
            k,
        } => {
            (m.dtype, m.layout, m.k, m.block_n, m.block_k) = (
                OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
                layout,
                k,
                block_n,
                block_k,
            );
            (m, codes, scales, null, 1.0, n)
        }
        LinearWeight::Wna16 {
            qweight,
            scales,
            qzeros,
            bits,
            group_size,
            has_zero_point,
            zeros_are_fp16,
            layout,
            n,
            k,
        } => {
            m.dtype = if bits == 8 {
                OnecatDtype::ONECAT_DTYPE_W8A16
            } else {
                OnecatDtype::ONECAT_DTYPE_INT4_AWQ
            };
            (m.layout, m.k, m.block_n, m.block_k) = (layout, k, bits, group_size);
            (m.has_zero_point, m.zeros_are_fp16) = (has_zero_point, zeros_are_fp16);
            (m, qweight, scales, qzeros, 1.0, n)
        }
        LinearWeight::Fp16 { weight, n, k } => {
            m.k = k;
            (m, weight, null, null, 1.0, n)
        }
        LinearWeight::Bf16 { weight, n, k } => {
            (m.dtype, m.k) = (OnecatDtype::ONECAT_DTYPE_BF16, k);
            (m, weight, null, null, 1.0, n)
        }
        LinearWeight::GgufNative {
            weight,
            ggml_type,
            n,
            k,
        } => {
            (m.dtype, m.layout, m.ggml_type, m.k) = (
                OnecatDtype::ONECAT_DTYPE_GGUF_RAW,
                OnecatQuantLayout::ONECAT_LAYOUT_GGUF_NATIVE,
                ggml_type,
                k,
            );
            (m, weight, null, null, 1.0, n)
        }
    }
}

/// Dispatches a dense linear op through the unified `onecat_dense_linear_ex` C ABI.
/// Returns `(handled, wrote_k16)` where `handled == false` signals clean caller fallback.
pub fn try_forward_dense_linear_ex(
    sess: &Session,
    call: &DenseLinearExCall<'_>,
    stream: OnecatStream,
) -> Result<(bool, bool)> {
    let (nw, no) = (call.weights.len(), call.outputs.len());
    if nw == 0 || nw > 4 || no == 0 || no > 4 || call.num_tokens <= 0 {
        return Ok((false, false));
    }
    let [mut w_codes, mut w_scales, mut w_zeros] = [[std::ptr::null(); 4]; 3];
    let (mut global_scales, mut w_n_list) = ([1.0f32; 4], [0i32; 4]);
    let mut meta0 = None;
    for (i, w) in call.weights.iter().enumerate() {
        let (mi, ci, si, zi, gsi, ni) = extract_weight_slot(w);
        if *meta0.get_or_insert(mi) != mi {
            return Ok((false, false));
        }
        (w_codes[i], w_scales[i], w_zeros[i]) = (ci.as_ptr(), si.as_ptr(), zi.as_ptr());
        (global_scales[i], w_n_list[i]) = (gsi, ni);
    }
    let Some(meta0) = meta0 else {
        return Ok((false, false));
    };

    let (mut out_ptrs, mut out_n_list, mut total_out_n) = ([std::ptr::null_mut(); 4], [0i32; 4], 0);
    for (i, &(op, on)) in call.outputs.iter().enumerate() {
        (out_ptrs[i], out_n_list[i]) = (op.as_mut_ptr(), on);
        total_out_n += on;
    }

    let use_k16 = (9..=40).contains(&call.num_tokens) && supports_k16_activation(call.weights[0]);
    let can_write_out_k16 = call.fuse_silu_mul
        && use_k16
        && (meta0.k % 128) == 0
        && (total_out_n % 32) == 0
        && w_n_list.iter().take(nw).all(|&wn| wn % 32 == 0)
        && !call.out_k16.is_null();
    let out_k16_ptr = if can_write_out_k16 {
        call.out_k16.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };
    let mut desc = OnecatDenseLinearExDesc {
        a_fp16: call.a_fp16.as_ptr(),
        a_k16: if use_k16 {
            call.a_k16.as_ptr()
        } else {
            std::ptr::null()
        },
        w_codes: w_codes.as_ptr(),
        w_scales: w_scales.as_ptr(),
        w_zeros: w_zeros.as_ptr(),
        global_scales: global_scales.as_ptr(),
        outputs: out_ptrs.as_ptr(),
        out_k16: out_k16_ptr,
        w_n_list: w_n_list.as_ptr(),
        out_n_list: out_n_list.as_ptr(),
        workspace: call.ws_ptr.as_mut_ptr(),
        workspace_bytes: call.ws_bytes,
        num_weights: nw as i32,
        num_outs: no as i32,
        m: call.num_tokens,
        k: meta0.k,
        block_n: meta0.block_n,
        block_k: meta0.block_k,
        weight_dtype: meta0.dtype,
        layout: meta0.layout,
        ggml_type: meta0.ggml_type,
        fuse_silu_mul: call.fuse_silu_mul,
        has_zero_point: meta0.has_zero_point,
        zeros_are_fp16: meta0.zeros_are_fp16,
        ..Default::default()
    };
    if let Some((w, o, n)) = call.ba_tail
        && n > 0
    {
        (desc.ba_fp16_weight, desc.out_ba, desc.n_ba) = (w.as_ptr(), o.as_mut_ptr(), n);
    }
    if let Some(mb) = call.dp
        && !call.fuse_silu_mul
        && no == 1
        && desc.n_ba == 0
        && call.num_tokens <= 256
        && (call.num_tokens as i64) * (total_out_n as i64) <= mb.max_elems
    {
        desc.slot0_peer0 = mb.slot0[0].as_mut_ptr();
        desc.slot0_peer1 = mb.slot0[1].as_mut_ptr();
        desc.slot0_peer2 = mb.slot0[2].as_mut_ptr();
        desc.slot1_peer0 = mb.slot1[0].as_mut_ptr();
        desc.slot1_peer1 = mb.slot1[1].as_mut_ptr();
        desc.slot1_peer2 = mb.slot1[2].as_mut_ptr();
        desc.push_gen = mb.push_gen.as_typed_ptr::<u32>();
        desc.push_world_size = mb.world_size;
    }

    match ops_linear::dense_linear_ex(sess, &desc, stream) {
        Ok(()) => Ok((true, !out_k16_ptr.is_null())),
        Err(err) if is_unsupported(&err) => Ok((false, false)),
        Err(err) => Err(err),
    }
}
