// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE INT8-QPN8 packing and fast linear dispatch helpers (safe Rust).

use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc, OnecatGemmInt8Qpn8Desc,
    OnecatStream, Session,
};

use crate::LinearWeight;

use super::types::PackedM8Weight;

pub(super) fn pack_m8_concat(
    sess: &Session,
    slices: &[(DevicePtr, i32)],
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if slices.is_empty() || slices.len() > 5 || k <= 0 || (k % 128) != 0 {
        return Ok(None);
    }
    let total_n: i32 = slices.iter().map(|&(_, n)| n).sum();
    if total_n <= 0 || (total_n % 32) != 0 {
        return Ok(None);
    }
    let count = slices.len();
    let mut srcs = [DevicePtr::null(); 5];
    let mut ns = [0i32; 5];
    for (i, &(p, n)) in slices.iter().enumerate() {
        srcs[i] = p;
        ns[i] = n;
    }
    let codes = sess.alloc_buffer((total_n as usize) * (k as usize))?;
    let scales_f16 = sess.alloc_buffer(((k / 128) as usize) * (total_n as usize) * 2)?;
    ops_linear::int8_qpn8_quant_pack_fp16(
        &srcs[..count],
        &ns[..count],
        DeviceMutPtr::from_buf(&codes),
        DeviceMutPtr::from_buf(&scales_f16),
        k,
        stream,
    )?;
    Ok(Some(PackedM8Weight {
        codes,
        scales_f16,
        n: total_n,
        k,
    }))
}

pub(super) fn pack_m8_single(
    sess: &Session,
    w: &LinearWeight,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        pack_m8_concat(sess, &[(weight, n)], k, stream)
    } else {
        Ok(None)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_m8_or_fast(
    w: &LinearWeight,
    packed: Option<&PackedM8Weight>,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if m > 0
        && m <= 16
        && let Some(pw) = packed
    {
        let outs = [c];
        let ns = [pw.n];
        ops_linear::gemm_int8_qpn8_sm70(
            &OnecatGemmInt8Qpn8Desc {
                a: a.as_ptr(),
                codes: pw.codes.as_ptr(),
                scales_f16: pw.scales_f16.as_ptr(),
                outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
                n_list: ns.as_ptr(),
                num_outs: ns.len() as i32,
                ba_weight: ptr::null(),
                b_out: ptr::null_mut(),
                a_out: ptr::null_mut(),
                ba_n: 0,
                m,
                k: pw.k,
                alpha,
            },
            stream,
        )?;
        return Ok(());
    }
    linear_forward_fast(w, sess, a, c, m, alpha, ws_ptr, ws_bytes, stream)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_fast(
    w: &LinearWeight,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        // Coalesced BK=64/128 HMMA884 kernels strictly for 1 <= M <= 8;
        // for M >= 9, onecat_gemm_fp16 uses cuBLAS Volta HMMA884 SASS (2-3.5x faster!).
        if m > 0 && m <= 8 && (n % 8) == 0 && (k % 64) == 0 {
            ops_linear::gemm_fp16_hmma_sm70(
                sess,
                &OnecatGemmFp16HmmaDesc {
                    a: a.as_ptr(),
                    b: weight.as_ptr(),
                    c: c.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    m,
                    n,
                    k,
                    alpha,
                },
                stream,
            )?;
            return Ok(());
        }
        if alpha != 1.0 {
            let desc = OnecatGemmFp16Desc {
                a: a.as_ptr(),
                b: weight.as_ptr(),
                bias: ptr::null(),
                c: c.as_mut_ptr(),
                m,
                n,
                k,
                alpha,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &desc, stream)?;
            return Ok(());
        }
    }
    w.forward(
        sess,
        a.as_ptr(),
        c.as_mut_ptr(),
        m,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )
}
