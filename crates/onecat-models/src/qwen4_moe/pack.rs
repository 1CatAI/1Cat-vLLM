// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Load-time GPU weight packing for LM head, FP8 MoE QPN8, mHC, GDN, and QSA (safe Rust).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatHcPack1HopDesc, OnecatMoeNvfp4PrepackDesc,
    OnecatQuantLayout, OnecatStream, Session,
};
use onecat_plan::ModelConfig;

use crate::LinearWeight;

use super::linear::{pack_m8_concat, pack_m8_single};
use super::types::{
    HcWeights, MoeExpertFormat, MoeOrDenseMlp, Qwen4AttnBlock, Qwen4GdnBa, Qwen4Layer,
};

/// Packs FP16 router `[256, 2048]` and shared gate+up `[2 * shared_inter, 2048]` weights into
/// flagship HMMA tile order (`shared_inter in {128, 256, 512}` via 1/2/4 256-row chunks).
fn pack_router_and_shared_up_fp16(
    sess: &Session,
    rw: DevicePtr,
    sw: DevicePtr,
    shared_inter_local: i32,
    stream: OnecatStream,
) -> Result<(DeviceBuffer, DeviceBuffer)> {
    const CHUNK_BYTES: usize = 256 * 2048 * 2;
    let chunks = ((2 * shared_inter_local) / 256) as usize;
    let rw_buf = sess.alloc_buffer(CHUNK_BYTES)?;
    let sw_buf = sess.alloc_buffer(chunks * CHUNK_BYTES)?;
    for c in 0..chunks {
        let off = c * CHUNK_BYTES;
        ops_moe::router_pack_fp16_weights(
            rw,
            DeviceMutPtr::from_buf(&rw_buf),
            sw.byte_add(off),
            DeviceMutPtr::from_buf_offset(&sw_buf, off),
            stream,
        )?;
    }
    Ok((rw_buf, sw_buf))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepack_moe_qpn8(
    sess: &Session,
    layers: &mut [Qwen4Layer],
    d_workspace: &DeviceBuffer,
    model_cfg: &ModelConfig,
    hidden_size: i32,
    moe_inter_local: i32,
    shared_inter_local: i32,
    num_experts: i32,
    top_k: i32,
    stream: OnecatStream,
) -> Result<usize> {
    // In-place load-time QPN8 FP8 MoE prepack (reuses d_workspace -> 0 extra VRAM,
    // ~20 ms total across all 40 layers) + FP16 prescaled scales + packed router/shared_up.
    let mut qpn8_moe_layers = 0usize;
    let w13_bytes =
        (num_experts as usize) * (2 * moe_inter_local as usize) * (hidden_size as usize);
    let w2_bytes = (num_experts as usize) * (hidden_size as usize) * (moe_inter_local as usize);
    if !(hidden_size > 0
        && moe_inter_local > 0
        && num_experts > 0
        && top_k > 0
        && (hidden_size % 128) == 0
        && (moe_inter_local % 32) == 0)
    {
        return Ok(0);
    }
    let needs_qpn8 = layers.iter().any(|layer| {
        matches!(
            &layer.mlp,
            MoeOrDenseMlp::Moe(moe)
                if matches!(
                    moe.format,
                    MoeExpertFormat::Fp8Block {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                        block_n: 128,
                        block_k: 128,
                        w13_scales,
                        w2_scales,
                        ..
                    } if !w13_scales.is_null() && !w2_scales.is_null()
                )
        )
    });
    if !needs_qpn8 {
        return Ok(0);
    }
    let need_ws = w13_bytes.max(w2_bytes);
    let tmp_ws = if d_workspace.len() < need_ws {
        Some(sess.alloc_buffer(need_ws)?)
    } else {
        None
    };
    let ws_buf = tmp_ws.as_ref().unwrap_or(d_workspace);

    for layer in layers {
        if let MoeOrDenseMlp::Moe(ref mut moe) = layer.mlp
            && let MoeExpertFormat::Fp8Block {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                layout,
                block_n,
                block_k,
                ref mut qpn8_prepacked,
                ref mut w13_scales_f16,
                ref mut w2_scales_f16,
                ref mut rw_packed,
                ref mut sw_packed,
            } = moe.format
            && layout == OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
            && block_n == 128
            && block_k == 128
            && !w13_scales.is_null()
            && !w2_scales.is_null()
        {
            ops_moe::moe_fp8_qpn8_prepack(
                w13_codes,
                DeviceMutPtr::from_buf(ws_buf),
                num_experts,
                2 * moe_inter_local,
                hidden_size,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_raw_u64(w13_codes.as_u64()),
                DevicePtr::from_buf(ws_buf),
                w13_bytes,
                stream,
            )?;
            ops_moe::moe_fp8_qpn8_prepack(
                w2_codes,
                DeviceMutPtr::from_buf(ws_buf),
                num_experts,
                hidden_size,
                moe_inter_local,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_raw_u64(w2_codes.as_u64()),
                DevicePtr::from_buf(ws_buf),
                w2_bytes,
                stream,
            )?;

            let w13_sc_count =
                num_experts * ((2 * moe_inter_local + 127) / 128) * (hidden_size / 128);
            let w2_sc_count =
                num_experts * ((hidden_size + 127) / 128) * ((moe_inter_local + 127) / 128);
            let w13_sc_f16 = sess.alloc_buffer((w13_sc_count as usize) * 2)?;
            let w2_sc_f16 = sess.alloc_buffer((w2_sc_count as usize) * 2)?;
            ops_moe::moe_fp8_prescale_f32_to_f16(
                w13_scales,
                DeviceMutPtr::from_buf(&w13_sc_f16),
                w13_sc_count,
                stream,
            )?;
            ops_moe::moe_fp8_prescale_f32_to_f16(
                w2_scales,
                DeviceMutPtr::from_buf(&w2_sc_f16),
                w2_sc_count,
                stream,
            )?;
            *w13_scales_f16 = Some(w13_sc_f16);
            *w2_scales_f16 = Some(w2_sc_f16);

            if model_cfg.norm_topk_prob
                && hidden_size == 2048
                && num_experts == 256
                && top_k == 8
                && matches!(shared_inter_local, 128 | 256 | 512)
                && let (
                    LinearWeight::Fp16 {
                        weight: rw,
                        n: 256,
                        k: 2048,
                    },
                    Some(LinearWeight::Fp16 {
                        weight: sw,
                        n: sw_n,
                        k: 2048,
                    }),
                    Some(LinearWeight::Fp16 {
                        n: 2048, k: sd_k, ..
                    }),
                    Some(LinearWeight::Fp16 { n: 1, k: 2048, .. }),
                ) = (
                    &moe.gate,
                    &moe.shared_gate_up,
                    &moe.shared_down,
                    &moe.shared_gate,
                )
                && *sw_n == 2 * shared_inter_local
                && *sd_k == shared_inter_local
            {
                let (rw_buf, sw_buf) =
                    pack_router_and_shared_up_fp16(sess, *rw, *sw, shared_inter_local, stream)?;
                *rw_packed = Some(rw_buf);
                *sw_packed = Some(sw_buf);
            }
            *qpn8_prepacked = true;
            qpn8_moe_layers += 1;
        }
    }
    if tmp_ws.is_some() {
        ops_mem::stream_sync(stream)?;
    }
    Ok(qpn8_moe_layers)
}

/// Load-time NVFP4 MoE QPN2 / vec4-interleaved prepack + router/shared_up pack
/// for `Qwen4-35B-A3B-NVFP4` & `Flash-Next-NVFP4`. Always prepacks in-place via
/// `d_workspace` (or one temporary reusable scratch buffer synced and dropped on exit)
/// so there is ZERO permanent per-layer VRAM leak.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepack_moe_nvfp4(
    sess: &Session,
    layers: &mut [Qwen4Layer],
    d_workspace: &DeviceBuffer,
    model_cfg: &ModelConfig,
    hidden_size: i32,
    moe_inter_local: i32,
    shared_inter_local: i32,
    num_experts: i32,
    top_k: i32,
    stream: OnecatStream,
) -> Result<usize> {
    if hidden_size <= 0
        || moe_inter_local <= 0
        || num_experts <= 0
        || (hidden_size % 32) != 0
        || (moe_inter_local % 32) != 0
    {
        return Ok(0);
    }
    let use_vec4 = (moe_inter_local % 32) == 0;
    let e = num_experts as usize;
    let h = hidden_size as usize;
    let inter = moe_inter_local as usize;
    let w13_code_bytes = e * (2 * inter) * (h / 2);
    let w13_scale_bytes = e * (2 * inter) * (h / 16);
    let w2_code_bytes = e * h * (inter / 2);
    let w2_scale_bytes = e * h * (inter / 16);
    let align256 = |n: usize| (n + 255) & !255;
    let need_ws =
        (align256(w13_code_bytes) + w13_scale_bytes).max(align256(w2_code_bytes) + w2_scale_bytes);
    let needs_raw_prepack = layers.iter().any(|layer| {
        matches!(
            &layer.mlp,
            MoeOrDenseMlp::Moe(moe)
                if matches!(
                    moe.format,
                    MoeExpertFormat::Nvfp4 {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
                        ..
                    }
                )
        )
    });
    let tmp_ws = if needs_raw_prepack && d_workspace.len() < need_ws {
        Some(sess.alloc_buffer(need_ws)?)
    } else {
        None
    };
    let ws_buf = tmp_ws.as_ref().unwrap_or(d_workspace);
    let mut packed_layers = 0usize;

    for layer in layers {
        if let MoeOrDenseMlp::Moe(ref mut moe) = layer.mlp
            && let MoeExpertFormat::Nvfp4 {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                ref mut layout,
                ref mut vec4_interleaved,
                ref qpn_w13_codes,
                ref mut rw_packed,
                ref mut sw_packed,
                ..
            } = moe.format
        {
            if *layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW {
                let ws_c = DeviceMutPtr::from_buf(ws_buf);
                let ws_s13 = DeviceMutPtr::from_buf_offset(ws_buf, align256(w13_code_bytes));
                ops_moe::moe_nvfp4_qpn_prepack(
                    &OnecatMoeNvfp4PrepackDesc {
                        raw_codes: w13_codes.as_ptr(),
                        raw_scales: w13_scales.as_ptr(),
                        dst_qcodes: ws_c.as_mut_ptr(),
                        dst_qscales: ws_s13.as_mut_ptr(),
                        num_experts,
                        n_rows: 2 * moe_inter_local,
                        k_cols: hidden_size,
                        vec4_interleaved: use_vec4,
                        is_w13: true,
                    },
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_raw_u64(w13_codes.as_u64()),
                    DevicePtr::from_buf(ws_buf),
                    w13_code_bytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_raw_u64(w13_scales.as_u64()),
                    DevicePtr::from_buf_offset(ws_buf, align256(w13_code_bytes)),
                    w13_scale_bytes,
                    stream,
                )?;

                let ws_s2 = DeviceMutPtr::from_buf_offset(ws_buf, align256(w2_code_bytes));
                ops_moe::moe_nvfp4_qpn_prepack(
                    &OnecatMoeNvfp4PrepackDesc {
                        raw_codes: w2_codes.as_ptr(),
                        raw_scales: w2_scales.as_ptr(),
                        dst_qcodes: ws_c.as_mut_ptr(),
                        dst_qscales: ws_s2.as_mut_ptr(),
                        num_experts,
                        n_rows: hidden_size,
                        k_cols: moe_inter_local,
                        vec4_interleaved: use_vec4,
                        is_w13: false,
                    },
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_raw_u64(w2_codes.as_u64()),
                    DevicePtr::from_buf(ws_buf),
                    w2_code_bytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_raw_u64(w2_scales.as_u64()),
                    DevicePtr::from_buf_offset(ws_buf, align256(w2_code_bytes)),
                    w2_scale_bytes,
                    stream,
                )?;
                *layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
                *vec4_interleaved = use_vec4;
            }

            if (*layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 || qpn_w13_codes.is_some())
                && hidden_size == 2048
                && matches!(moe_inter_local, 128 | 256 | 512)
                && num_experts == 256
                && top_k == 8
                && model_cfg.norm_topk_prob
                && matches!(shared_inter_local, 128 | 256 | 512)
                && let (
                    LinearWeight::Fp16 {
                        weight: rw,
                        n: 256,
                        k: 2048,
                    },
                    Some(LinearWeight::Fp16 {
                        weight: sw,
                        n: sw_n,
                        k: 2048,
                    }),
                    Some(LinearWeight::Fp16 {
                        n: 2048, k: sd_k, ..
                    }),
                    Some(LinearWeight::Fp16 { n: 1, k: 2048, .. }),
                ) = (
                    &moe.gate,
                    &moe.shared_gate_up,
                    &moe.shared_down,
                    &moe.shared_gate,
                )
                && *sw_n == 2 * shared_inter_local
                && *sd_k == shared_inter_local
            {
                let (rw_buf, sw_buf) =
                    pack_router_and_shared_up_fp16(sess, *rw, *sw, shared_inter_local, stream)?;
                *rw_packed = Some(rw_buf);
                *sw_packed = Some(sw_buf);
            }
            packed_layers += 1;
        }
    }
    if tmp_ws.is_some() {
        ops_mem::stream_sync(stream)?;
    }
    Ok(packed_layers)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_hc_and_attn_weights(
    sess: &Session,
    layers: &mut [Qwen4Layer],
    final_hc: &mut Option<HcWeights>,
    use_hc: bool,
    tp_size: usize,
    nvlink_full_mesh: bool,
    total_vram_bytes: u64,
    rank: usize,
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    stream: OnecatStream,
) -> Result<()> {
    // Pack HC weights only when `use_hc` is enabled; still pack GDN & Attention INT8-QPN8
    // decode weights for non-HC models (Qwen3.5/3.6-MoE).
    // On tight <24 GiB PCIe cards without TP4 NVLink full mesh (#1930), skip the ~658 MiB
    // optional `pack_hc_m8` copy (`hc.rs` falls back cleanly to cuBLAS `hc_mix_fast`) and guard
    // optional INT8-QPN8 decode packs against live free VRAM headroom so startup never OOMs.
    let use_hc_1hop = tp_size == 4 && nvlink_full_mesh;
    let tight_vram_non_1hop =
        !use_hc_1hop && total_vram_bytes > 0 && total_vram_bytes < 24 * 1024 * 1024 * 1024;
    let has_opt_m8_headroom = |needed_bytes: usize| -> bool {
        if !tight_vram_non_1hop {
            return true;
        }
        onecat_ops::runtime::device_query(sess.device_id())
            .ok()
            .is_none_or(|info| {
                (info.free_vram_bytes as usize) >= needed_bytes.saturating_add(384 * 1024 * 1024)
            })
    };

    let pack_hc_m8 = |hc: &mut HcWeights| -> Result<()> {
        if hidden_size == 2048
            && hc_count == 4
            && hc_lowrank == 256
            && let (
                LinearWeight::Fp16 {
                    weight: w_down,
                    n: 256,
                    k: 8192,
                },
                LinearWeight::Fp16 {
                    weight: w_up,
                    n: 8192,
                    k: 256,
                },
            ) = (&hc.down, &hc.up)
        {
            let (w_inj, has_inj) = match &hc.inject {
                Some(LinearWeight::Fp16 {
                    weight,
                    n: 4,
                    k: 8192,
                }) => (*weight, true),
                _ => (DevicePtr::null(), false),
            };
            let down_tiles = if has_inj { 33usize } else { 32usize };
            let down_buf = sess.alloc_buffer(down_tiles * 512 * 8 * 16 * 2)?;
            let up_buf = sess.alloc_buffer(128 * 4 * 16 * 16 * 16 * 2)?;
            ops_hc::hc_pack_m8_weights(
                *w_down,
                w_inj,
                DeviceMutPtr::from_buf(&down_buf),
                *w_up,
                DeviceMutPtr::from_buf(&up_buf),
                stream,
            )?;
            hc.m8_down_packed = Some(down_buf);
            hc.m8_down_has_inj = has_inj;
            hc.m8_up_packed = Some(up_buf);
        }
        Ok(())
    };

    let pack_hc_1hop = |hc: &mut HcWeights| -> Result<()> {
        let is_h2048 = hidden_size == 2048 && hc_lowrank == 256;
        let is_h2560 = hidden_size == 2560 && hc_lowrank == 320;
        let hyper_dim = hidden_size * hc_count;
        if tp_size == 4
            && hc_count == 4
            && (is_h2048 || is_h2560)
            && let (
                LinearWeight::Fp16 {
                    weight: w_down,
                    n: dn,
                    k: dk,
                },
                LinearWeight::Fp16 {
                    weight: w_up,
                    n: un,
                    k: uk,
                },
            ) = (&hc.down, &hc.up)
            && *dn == hc_lowrank
            && *dk == hyper_dim
            && *un == hyper_dim
            && *uk == hc_lowrank
        {
            let w_inj = match &hc.inject {
                Some(LinearWeight::Fp16 { weight, n: 4, k }) if *k == hyper_dim => *weight,
                _ => DevicePtr::null(),
            };
            let (wd_bytes, inj_bytes, wu_bytes) = if is_h2560 {
                (80 * 10 * 4 * 32 * 16, 80 * 4 * 32 * 2, 80 * 8 * 5 * 32 * 16)
            } else {
                (64 * 8 * 4 * 32 * 16, 64 * 4 * 32 * 2, 64 * 8 * 4 * 32 * 16)
            };
            let wd_buf = sess.alloc_buffer(wd_bytes)?;
            let inj_buf = sess.alloc_buffer(inj_bytes)?;
            let wu_buf = sess.alloc_buffer(wu_bytes)?;
            ops_hc::hc_pack_1hop_fp16_weights(
                &OnecatHcPack1HopDesc {
                    w_down: w_down.as_ptr(),
                    w_inj: w_inj.as_ptr(),
                    w_up: w_up.as_ptr(),
                    dst_wd_fp16: wd_buf.as_mut_ptr(),
                    dst_inj_w: inj_buf.as_mut_ptr(),
                    dst_wu_fp16: wu_buf.as_mut_ptr(),
                    rank: rank as i32,
                    world_size: tp_size as i32,
                    hidden_size,
                    lora_dim: hc_lowrank,
                    hc_count,
                },
                stream,
            )?;
            hc.hcx1_down_packed = Some(wd_buf);
            hc.hcx1_inj_packed = Some(inj_buf);
            hc.hcx1_up_packed = Some(wu_buf);
        }
        Ok(())
    };

    if use_hc && let Some(ref mut fhc) = *final_hc {
        if use_hc_1hop {
            pack_hc_1hop(fhc)?;
        } else if !tight_vram_non_1hop {
            pack_hc_m8(fhc)?;
        }
    }

    for layer in layers {
        if use_hc {
            if let Some(ref mut ahc) = layer.attn_hc {
                if use_hc_1hop {
                    pack_hc_1hop(ahc)?;
                } else if !tight_vram_non_1hop {
                    pack_hc_m8(ahc)?;
                }
            }
            if let Some(ref mut mhc) = layer.mlp_hc {
                if use_hc_1hop {
                    pack_hc_1hop(mhc)?;
                } else if !tight_vram_non_1hop {
                    pack_hc_m8(mhc)?;
                }
            }
        }
        match &mut layer.attn {
            Qwen4AttnBlock::Gdn(gdn) => {
                if let (
                    LinearWeight::Fp16 {
                        weight: qw,
                        n: qn,
                        k: qk,
                    },
                    LinearWeight::Fp16 {
                        weight: zw,
                        n: zn,
                        k: zk,
                    },
                ) = (&gdn.in_proj_qkv, &gdn.in_proj_z)
                    && *qk == *zk
                {
                    let est_bytes = ((*qn + *zn) as usize) * (*qk as usize) + 64 * 1024;
                    // Quantize qkv + z to K=128 signed-INT8 QPN8 while keeping
                    // GDN b/a projections in exact FP16 (fused in the same launch!).
                    if has_opt_m8_headroom(est_bytes)
                        && let Some(pw) =
                            pack_m8_concat(sess, &[(*qw, *qn), (*zw, *zn)], *qk, stream)?
                    {
                        gdn.m8_in_proj = Some(pw);
                        gdn.m8_in_ns = [*qn, *zn];
                        match &gdn.in_proj_ba {
                            Qwen4GdnBa::Fused(LinearWeight::Fp16 { n: ban, k: bak, .. })
                                if *bak == *qk && matches!(*qk, 2048 | 2560) =>
                            {
                                gdn.m8_in_ba_fused = true;
                                gdn.m8_ba_n = *ban;
                            }
                            Qwen4GdnBa::Separate {
                                in_proj_a:
                                    LinearWeight::Fp16 {
                                        weight: aw,
                                        n: an,
                                        k: ak,
                                    },
                                in_proj_b:
                                    LinearWeight::Fp16 {
                                        weight: bw,
                                        n: bn,
                                        k: bk,
                                    },
                            } if *ak == *qk
                                && *bk == *qk
                                && matches!(*qk, 2048 | 2560)
                                && *an == *bn =>
                            {
                                let b_bytes = (*bn as usize) * (*bk as usize) * 2;
                                let a_bytes = (*an as usize) * (*ak as usize) * 2;
                                let ba_buf = sess.alloc_buffer(b_bytes + a_bytes)?;
                                ops_mem::memcpy_d2d_async(
                                    DeviceMutPtr::from_buf(&ba_buf),
                                    *bw,
                                    b_bytes,
                                    stream,
                                )?;
                                ops_mem::memcpy_d2d_async(
                                    DeviceMutPtr::from_buf_offset(&ba_buf, b_bytes),
                                    *aw,
                                    a_bytes,
                                    stream,
                                )?;
                                gdn.m8_ba_fp16 = Some(ba_buf);
                                gdn.m8_ba_n = *bn + *an;
                                gdn.m8_in_ba_fused = true;
                            }
                            _ => {
                                gdn.m8_in_ba_fused = false;
                            }
                        }
                    }
                }
                if has_opt_m8_headroom((hidden_size as usize) * (hidden_size as usize)) {
                    gdn.m8_out_proj = pack_m8_single(sess, &gdn.out_proj, stream)?;
                }
            }
            Qwen4AttnBlock::FullOrQsa(attn) => {
                if let (
                    LinearWeight::Fp16 {
                        weight: qw,
                        n: qn,
                        k: qk,
                    },
                    LinearWeight::Fp16 {
                        weight: kw,
                        n: kn,
                        k: kk,
                    },
                    LinearWeight::Fp16 {
                        weight: vw,
                        n: vn,
                        k: vk,
                    },
                ) = (&attn.q_proj, &attn.k_proj, &attn.v_proj)
                    && *qk == *kk
                    && *qk == *vk
                {
                    let mut slices = vec![(*qw, *qn), (*kw, *kn), (*vw, *vn)];
                    let mut ns = [*qn, *kn, *vn, 0, 0];
                    let mut cnt = 3usize;
                    let mut has_gate = false;
                    let mut has_idx = false;
                    let mut ok = true;
                    if let Some(ref qg) = attn.q_gate_proj {
                        if let LinearWeight::Fp16 {
                            weight: qgw,
                            n: qgn,
                            k: qgk,
                        } = *qg
                        {
                            if qgk == *qk {
                                slices.push((qgw, qgn));
                                ns[cnt] = qgn;
                                cnt += 1;
                                has_gate = true;
                            } else {
                                ok = false;
                            }
                        } else {
                            ok = false;
                        }
                    }
                    if ok {
                        if let Some(ref idx) = attn.indexer
                            && let LinearWeight::Fp16 {
                                weight: iw,
                                n: in_,
                                k: ik,
                            } = idx.qk_proj
                            && ik == *qk
                            && cnt < 5
                        {
                            slices.push((iw, in_));
                            ns[cnt] = in_;
                            cnt += 1;
                            has_idx = true;
                        }
                        let est_bytes = slices.iter().map(|&(_, n)| n as usize).sum::<usize>()
                            * (*qk as usize)
                            + 64 * 1024;
                        if has_opt_m8_headroom(est_bytes)
                            && let Some(pw) = pack_m8_concat(sess, &slices, *qk, stream)?
                        {
                            attn.m8_in_proj = Some(pw);
                            attn.m8_in_ns = ns;
                            attn.m8_in_count = cnt;
                            attn.m8_in_has_gate = has_gate;
                            attn.m8_in_has_idx = has_idx;
                        }
                    }
                }
                if has_opt_m8_headroom((hidden_size as usize) * (hidden_size as usize)) {
                    attn.m8_o_proj = pack_m8_single(sess, &attn.o_proj, stream)?;
                }
            }
        }
    }
    Ok(())
}
