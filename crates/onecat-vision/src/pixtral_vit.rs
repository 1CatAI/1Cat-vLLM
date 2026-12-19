// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure-SM70 Mistral 5 / Pixtral Vision Transformer + Spatial Merger + Adapter.
//
// Exact BF16-range-preserving SM70 execution matching `MistralLarge5ForConditionalGeneration`:
//   - Conv2d patch_conv [2048, 3*14*14] -> ln_pre RMSNorm (eps=1e-5)
//   - 30 transformer layers with true FP32 residual stream (`spec_rmsnorm_f32_res`, H=2048 vec8)
//     and dynamic power-of-2 row-scaled SwiGLU (`spec_silu_mul_sm70` + `spec_scale_rows_fp16`)
//     so BF16-trained sink-patch outliers (> 65504 in deep layers) never overflow FP16
//   - pre_mm_projector_norm RMSNorm -> 2x2 spatial_merge_fp16 -> patch_merger [2048, 8192]
//   - vision_language_adapter: w_in [3072, 2048] -> exact tanh-approx GELU -> w_out [3072, 3072]
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatRmsNormDesc,
    OnecatSpecRmsNormResDesc, OnecatSplit4WayDesc, OnecatStream, OnecatVisionPatchifyDesc,
    OnecatVisionRope2dDesc, OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, Session,
};
use onecat_weights::WeightArena;
use tracing::info;

pub use crate::pixtral_preprocess::{
    PIXTRAL_CLIP_MEAN, PIXTRAL_CLIP_STD, PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID,
    PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID, PIXTRAL_DEFAULT_IMAGE_TOKEN_ID,
    PIXTRAL_DEFAULT_MAX_IMAGE_EDGE, PIXTRAL_DEFAULT_MERGE_SIZE, PIXTRAL_DEFAULT_NORM_EPS,
    PIXTRAL_DEFAULT_PATCH_SIZE, PIXTRAL_DEFAULT_ROPE_THETA, PixtralGrid, PixtralVisionConfig,
    build_pixtral_rope_2d, plan_pixtral_grid, resize_rgb_bicubic,
};
use crate::preprocess::{RgbImage, pack_rgb_patches};
use crate::tower_types::VisionLinear;

/// Exact power-of-2 transport scale (`2^4`) for `wo` FP16 buffer before TP AllReduce & FP32 add.
const PIXTRAL_WO_RES_SCALE: f32 = 16.0;
/// Exact power-of-2 transport scale (`2^2`) for `w13` gate/up FP16 buffer into `spec_silu_mul_sm70`.
const PIXTRAL_GATE_UP_SCALE: f32 = 4.0;
/// Exact power-of-2 transport scale (`2^4`) on `w2` GEMM + extra `2^1` in `spec_scale_rows_fp16`
/// -> total `2^5 = 32.0` transport scale before TP AllReduce & FP32 residual accumulation.
const PIXTRAL_W2_GEMM_SCALE: f32 = 16.0;
const PIXTRAL_W2_ROW_DIV: f32 = 2.0;
const PIXTRAL_W2_RES_SCALE: f32 = PIXTRAL_W2_GEMM_SCALE * PIXTRAL_W2_ROW_DIV;

struct PixtralBlockWeights {
    attention_norm: DevicePtr,
    wqkv: VisionLinear,
    wo: VisionLinear,
    ffn_norm: DevicePtr,
    w13: VisionLinear,
    w2: VisionLinear,
}

/// Reusable GPU scratch workspace for `PixtralVisionTower` (grows lazily, bounded by sub-batching).
#[derive(Default)]
pub struct PixtralWorkspace {
    cap_patches: usize,
    cap_merged: usize,
    cap_images: usize,
    d_raw_rgb: Option<DeviceBuffer>,
    d_patch_fp16: Option<DeviceBuffer>,
    d_hidden: Option<DeviceBuffer>,
    d_res_f32: Option<DeviceBuffer>,
    d_row_scales: Option<DeviceBuffer>,
    d_normed: Option<DeviceBuffer>,
    d_qkv: Option<DeviceBuffer>,
    d_q: Option<DeviceBuffer>,
    d_k: Option<DeviceBuffer>,
    d_v: Option<DeviceBuffer>,
    d_attn_out: Option<DeviceBuffer>,
    d_ffn_gate_up: Option<DeviceBuffer>,
    d_ffn_act: Option<DeviceBuffer>,
    d_rope_cos: Option<DeviceBuffer>,
    d_rope_sin: Option<DeviceBuffer>,
    d_cu_seqlens: Option<DeviceBuffer>,
    d_grid_hw: Option<DeviceBuffer>,
    d_merged: Option<DeviceBuffer>,
    d_pm_out: Option<DeviceBuffer>,
    d_proj_mid: Option<DeviceBuffer>,
    d_proj_out: Option<DeviceBuffer>,
}

impl PixtralWorkspace {
    pub fn ensure_capacity(
        &mut self,
        sess: &Session,
        tower: &PixtralVisionTower,
        num_patches: usize,
        num_merged: usize,
        num_images: usize,
    ) -> Result<()> {
        let p = num_patches.max(1);
        let m = num_merged.max(1);
        let imgs = num_images.max(1);
        if p <= self.cap_patches && m <= self.cap_merged && imgs <= self.cap_images {
            return Ok(());
        }
        let h = tower.hidden_size;
        let local_h = tower.local_hidden_size;
        let local_inter = tower.local_intermediate_size;
        let patch_dim = 3 * tower.patch_size * tower.patch_size;
        let half_hd = tower.head_dim / 2;
        let m2 = tower.merge_size * tower.merge_size;
        let text_h = tower.text_hidden_size;

        if p > self.cap_patches {
            self.d_raw_rgb = Some(sess.alloc_buffer(p * patch_dim)?);
            self.d_patch_fp16 = Some(sess.alloc_buffer(p * patch_dim * 2)?);
            self.d_hidden = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_res_f32 = Some(sess.alloc_buffer(p * h * 4)?);
            self.d_row_scales = Some(sess.alloc_buffer(p * 4)?);
            self.d_normed = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_qkv = Some(sess.alloc_buffer(p * 3 * local_h * 2)?);
            self.d_q = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_k = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_v = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_attn_out = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_ffn_gate_up = Some(sess.alloc_buffer(p * 2 * local_inter * 2)?);
            self.d_ffn_act = Some(sess.alloc_buffer(p * local_inter * 2)?);
            self.d_rope_cos = Some(sess.alloc_buffer(p * half_hd * 4)?);
            self.d_rope_sin = Some(sess.alloc_buffer(p * half_hd * 4)?);
            self.cap_patches = p;
        }
        if m > self.cap_merged {
            self.d_merged = Some(sess.alloc_buffer(m * m2 * h * 2)?);
            self.d_pm_out = Some(sess.alloc_buffer(m * h * 2)?);
            self.d_proj_mid = Some(sess.alloc_buffer(m * text_h * 2)?);
            self.d_proj_out = Some(sess.alloc_buffer(m * text_h * 2)?);
            self.cap_merged = m;
        }
        if imgs > self.cap_images {
            self.d_cu_seqlens = Some(sess.alloc_buffer((imgs + 1) * 4)?);
            self.d_grid_hw = Some(sess.alloc_buffer(imgs * 2 * 4)?);
            self.cap_images = imgs;
        }
        Ok(())
    }

    #[inline]
    pub fn proj_out_ptr(&self) -> Result<DevicePtr> {
        self.d_proj_out
            .as_ref()
            .map(DevicePtr::from_buf)
            .ok_or_else(|| anyhow::anyhow!("PixtralWorkspace d_proj_out uninitialized"))
    }
}

/// Pure-SM70 TP-sharded Mistral 5 Pixtral Vision Tower + Spatial Merger + GELU Adapter.
pub struct PixtralVisionTower {
    pub hidden_size: usize,
    pub local_hidden_size: usize,
    pub intermediate_size: usize,
    pub local_intermediate_size: usize,
    pub num_heads: usize,
    pub local_num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub max_image_edge: usize,
    pub text_hidden_size: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub tp_size: usize,
    patch_conv: VisionLinear,
    ln_pre: DevicePtr,
    blocks: Vec<PixtralBlockWeights>,
    pre_mm_projector_norm: DevicePtr,
    patch_merger: VisionLinear,
    adapter_w_in: VisionLinear,
    adapter_w_out: VisionLinear,
}

fn require_linear(arena: &WeightArena, name: &str) -> Result<VisionLinear> {
    let (meta, ptr) = arena.get(name)?;
    if meta.shape.len() != 2 {
        bail!(
            "Pixtral vision tensor '{name}' expected 2D, got {:?}",
            meta.shape
        );
    }
    Ok(VisionLinear {
        weight: DevicePtr::from_raw(ptr),
        bias: None,
        out_features: meta.shape[0] as i32,
        in_features: meta.shape[1] as i32,
    })
}

fn require_norm_ptr(arena: &WeightArena, name: &str) -> Result<DevicePtr> {
    let (_, ptr) = arena.get(name)?;
    Ok(DevicePtr::from_raw(ptr))
}

fn req_buf<'a>(slot: &'a Option<DeviceBuffer>, name: &str) -> Result<&'a DeviceBuffer> {
    slot.as_ref()
        .ok_or_else(|| anyhow::anyhow!("PixtralWorkspace {name} missing"))
}

impl PixtralVisionTower {
    /// Auto-loads Mistral 5 Pixtral vision weights from `arena` if present; returns `Ok(None)`
    /// for text-only packs.
    pub fn from_arena(
        arena: &WeightArena,
        tp_size: usize,
        cfg: &PixtralVisionConfig,
    ) -> Result<Option<Self>> {
        if !arena.has("vision_encoder.patch_conv.weight") {
            return Ok(None);
        }
        let tp = tp_size.max(1);
        let patch_conv = require_linear(arena, "vision_encoder.patch_conv.weight")?;
        let hidden_size = patch_conv.out_features as usize;
        let expected_patch_in = 3 * cfg.patch_size * cfg.patch_size;
        if patch_conv.in_features as usize != expected_patch_in {
            bail!(
                "Pixtral patch_conv in_features={} != expected {expected_patch_in}",
                patch_conv.in_features
            );
        }
        let ln_pre = require_norm_ptr(arena, "vision_encoder.ln_pre.weight")?;
        let pre_mm_projector_norm = require_norm_ptr(arena, "pre_mm_projector_norm.weight")?;
        let patch_merger = require_linear(arena, "patch_merger.merging_layer.weight")?;
        let adapter_w_in = require_linear(arena, "vision_language_adapter.w_in.weight")?;
        let adapter_w_out = require_linear(arena, "vision_language_adapter.w_out.weight")?;
        let text_hidden_size = adapter_w_out.out_features as usize;

        let num_layers = (0usize..)
            .take_while(|l| {
                arena.has(&format!(
                    "vision_encoder.transformer.layers.{l}.attention.wqkv.weight"
                ))
            })
            .count();
        if num_layers == 0 {
            bail!("Pixtral vision pack has patch_conv.weight but zero transformer layers");
        }

        let mut blocks = Vec::with_capacity(num_layers);
        let mut local_hidden_size = 0usize;
        let mut local_intermediate_size = 0usize;
        for l in 0..num_layers {
            let base = format!("vision_encoder.transformer.layers.{l}");
            let attention_norm = require_norm_ptr(arena, &format!("{base}.attention_norm.weight"))?;
            let wqkv = require_linear(arena, &format!("{base}.attention.wqkv.weight"))?;
            let wo = require_linear(arena, &format!("{base}.attention.wo.weight"))?;
            let ffn_norm = require_norm_ptr(arena, &format!("{base}.ffn_norm.weight"))?;
            let w13 = require_linear(arena, &format!("{base}.feed_forward.w13.weight"))?;
            let w2 = require_linear(arena, &format!("{base}.feed_forward.w2.weight"))?;
            if l == 0 {
                local_hidden_size = wo.in_features as usize;
                local_intermediate_size = w2.in_features as usize;
            }
            blocks.push(PixtralBlockWeights {
                attention_norm,
                wqkv,
                wo,
                ffn_norm,
                w13,
                w2,
            });
        }

        let effective_tp = hidden_size
            .checked_div(local_hidden_size)
            .unwrap_or(1)
            .max(1);
        if effective_tp != tp && effective_tp != 1 {
            bail!(
                "Pixtral ViT shard mismatch: hidden={hidden_size}, local_hidden={local_hidden_size}, tp={tp}"
            );
        }
        let num_heads = cfg.num_attention_heads.max(1);
        if !num_heads.is_multiple_of(effective_tp) || !hidden_size.is_multiple_of(num_heads) {
            bail!(
                "Pixtral ViT heads={num_heads} incompatible with hidden={hidden_size}, tp={effective_tp}"
            );
        }
        let local_num_heads = num_heads / effective_tp;
        let head_dim = hidden_size / num_heads;
        let intermediate_size = local_intermediate_size * effective_tp;

        info!(
            layers = num_layers,
            hidden_size,
            local_hidden_size,
            intermediate_size,
            local_intermediate_size,
            num_heads,
            local_num_heads,
            head_dim,
            patch_size = cfg.patch_size,
            merge_size = cfg.merge_size,
            max_image_edge = cfg.max_image_edge,
            text_hidden_size,
            tp = effective_tp,
            "loaded pure-SM70 Mistral 5 Pixtral VisionTower"
        );

        Ok(Some(Self {
            hidden_size,
            local_hidden_size,
            intermediate_size,
            local_intermediate_size,
            num_heads,
            local_num_heads,
            head_dim,
            patch_size: cfg.patch_size,
            merge_size: cfg.merge_size,
            max_image_edge: cfg.max_image_edge,
            text_hidden_size,
            rope_theta: cfg.rope_theta,
            norm_eps: cfg.norm_eps,
            tp_size: effective_tp,
            patch_conv,
            ln_pre,
            blocks,
            pre_mm_projector_norm,
            patch_merger,
            adapter_w_in,
            adapter_w_out,
        }))
    }

    /// Encodes a batch of pre-resized Pixtral RGB images (dimensions already multiples of
    /// `patch_size * merge_size`) and returns device pointer `[total_merged, text_hidden_size]` FP16.
    pub fn encode_batch(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        ws: &mut PixtralWorkspace,
        images: &[&RgbImage],
        stream: OnecatStream,
    ) -> Result<(DevicePtr, usize)> {
        if images.is_empty() {
            bail!("PixtralVisionTower::encode_batch called with zero images");
        }
        let ps = self.patch_size;
        let ms = self.merge_size;
        let patch_dim = 3 * ps * ps;
        let mut grids_hw = Vec::with_capacity(images.len());
        let mut cu_seqlens = Vec::with_capacity(images.len() + 1);
        let mut grid_hw_i32 = Vec::with_capacity(images.len() * 2);
        let mut total_patches = 0usize;
        let mut total_merged = 0usize;
        cu_seqlens.push(0i32);

        let mut raw_patches = Vec::new();
        for img in images {
            if !img.height.is_multiple_of(ps * ms) || !img.width.is_multiple_of(ps * ms) {
                bail!(
                    "Pixtral image {}x{} not divisible by {}",
                    img.height,
                    img.width,
                    ps * ms
                );
            }
            let gh = img.height / ps;
            let gw = img.width / ps;
            grids_hw.push((gh, gw));
            grid_hw_i32.push(gh as i32);
            grid_hw_i32.push(gw as i32);
            total_patches += gh * gw;
            total_merged += (gh / ms) * (gw / ms);
            cu_seqlens.push(total_patches as i32);
            let _ = pack_rgb_patches(img, ps, 1, ms, false, &mut raw_patches)?;
        }

        let (rope_cos, rope_sin) =
            build_pixtral_rope_2d(&grids_hw, self.head_dim, self.rope_theta)?;
        ws.ensure_capacity(sess, self, total_patches, total_merged, images.len())?;

        let d_raw = req_buf(&ws.d_raw_rgb, "d_raw_rgb")?;
        let d_patch = req_buf(&ws.d_patch_fp16, "d_patch_fp16")?;
        let d_hidden = req_buf(&ws.d_hidden, "d_hidden")?;
        let d_res_f32 = req_buf(&ws.d_res_f32, "d_res_f32")?;
        let d_row_scales = req_buf(&ws.d_row_scales, "d_row_scales")?;
        let d_normed = req_buf(&ws.d_normed, "d_normed")?;
        let d_qkv = req_buf(&ws.d_qkv, "d_qkv")?;
        let d_q = req_buf(&ws.d_q, "d_q")?;
        let d_k = req_buf(&ws.d_k, "d_k")?;
        let d_v = req_buf(&ws.d_v, "d_v")?;
        let d_attn = req_buf(&ws.d_attn_out, "d_attn_out")?;
        let d_ffn_gu = req_buf(&ws.d_ffn_gate_up, "d_ffn_gate_up")?;
        let d_ffn_act = req_buf(&ws.d_ffn_act, "d_ffn_act")?;
        let d_rcos = req_buf(&ws.d_rope_cos, "d_rope_cos")?;
        let d_rsin = req_buf(&ws.d_rope_sin, "d_rope_sin")?;
        let d_cu = req_buf(&ws.d_cu_seqlens, "d_cu_seqlens")?;
        let d_ghw = req_buf(&ws.d_grid_hw, "d_grid_hw")?;
        let d_merged = req_buf(&ws.d_merged, "d_merged")?;
        let d_pm = req_buf(&ws.d_pm_out, "d_pm_out")?;
        let d_pmid = req_buf(&ws.d_proj_mid, "d_proj_mid")?;
        let d_pout = req_buf(&ws.d_proj_out, "d_proj_out")?;

        d_raw.copy_from_host_slice(&raw_patches, stream)?;
        d_rcos.copy_from_host_slice(&rope_cos, stream)?;
        d_rsin.copy_from_host_slice(&rope_sin, stream)?;
        d_cu.copy_from_host_slice(&cu_seqlens, stream)?;
        d_ghw.copy_from_host_slice(&grid_hw_i32, stream)?;

        let n_i32 = total_patches as i32;
        let h_i32 = self.hidden_size as i32;
        let local_h_i32 = self.local_hidden_size as i32;
        let local_inter_i32 = self.local_intermediate_size as i32;
        let local_heads_i32 = self.local_num_heads as i32;
        let hd_i32 = self.head_dim as i32;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let tp_comm = (self.tp_size > 1).then_some(comm).flatten();

        // 1. CLIP Normalize + Patchify -> PatchConv GEMM -> ln_pre RMSNorm -> init FP32 residual + blk[0] norm.
        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: d_raw.as_ptr() as *const u8,
                dst_fp16: d_patch.as_mut_ptr(),
                num_patches: n_i32,
                patch_dim: patch_dim as i32,
                mean_r: PIXTRAL_CLIP_MEAN[0],
                mean_g: PIXTRAL_CLIP_MEAN[1],
                mean_b: PIXTRAL_CLIP_MEAN[2],
                std_r: PIXTRAL_CLIP_STD[0],
                std_g: PIXTRAL_CLIP_STD[1],
                std_b: PIXTRAL_CLIP_STD[2],
                dst_channel_first: true,
            },
            stream,
        )?;
        self.patch_conv.forward(
            sess,
            DevicePtr::from_buf(d_patch),
            DeviceMutPtr::from_buf(d_normed),
            n_i32,
            0.0,
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: d_normed.as_ptr(),
                weight: self.ln_pre.as_ptr(),
                output: d_hidden.as_mut_ptr(),
                num_tokens: n_i32,
                hidden_size: h_i32,
                eps: self.norm_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        ops_spec::spec_rmsnorm_f32_res(
            &OnecatSpecRmsNormResDesc {
                x: d_hidden.as_ptr(),
                residual_f32: d_res_f32.as_mut_ptr(),
                weight: self.blocks[0].attention_norm.as_ptr(),
                out: d_normed.as_mut_ptr(),
                num_tokens: n_i32,
                hidden_size: h_i32,
                eps: self.norm_eps,
                residual_scale: 1.0,
                has_residual: false,
            },
            stream,
        )?;

        // 2. 30 Pixtral Transformer Layers with BF16-range-preserving FP32 residual stream &
        //    dynamic power-of-2 row-scaled SwiGLU (zero FP16 overflow on deep sink patches).
        let num_blocks = self.blocks.len();
        for (l, blk) in self.blocks.iter().enumerate() {
            blk.wqkv.forward(
                sess,
                DevicePtr::from_buf(d_normed),
                DeviceMutPtr::from_buf(d_qkv),
                n_i32,
                0.0,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: d_qkv.as_ptr(),
                    out0: d_q.as_mut_ptr(),
                    out1: d_k.as_mut_ptr(),
                    out2: d_v.as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: n_i32,
                    d0: local_h_i32,
                    d1: local_h_i32,
                    d2: local_h_i32,
                    d3: 0,
                },
                stream,
            )?;
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: d_q.as_mut_ptr(),
                    k_inout: d_k.as_mut_ptr(),
                    rotary_pos_cos: DevicePtr::from_buf(d_rcos).as_typed_ptr::<f32>(),
                    rotary_pos_sin: DevicePtr::from_buf(d_rsin).as_typed_ptr::<f32>(),
                    total_tokens: n_i32,
                    num_heads: local_heads_i32,
                    head_dim: hd_i32,
                    neox_style: false,
                },
                stream,
            )?;
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: d_q.as_ptr(),
                    k: d_k.as_ptr(),
                    v: d_v.as_ptr(),
                    cu_seqlens: DevicePtr::from_buf(d_cu).as_typed_ptr::<i32>(),
                    output: d_attn.as_mut_ptr(),
                    total_tokens: n_i32,
                    num_images: images.len() as i32,
                    num_heads: local_heads_i32,
                    head_dim: hd_i32,
                    softmax_scale: scale,
                },
                stream,
            )?;
            blk.wo.forward_alpha(
                sess,
                DevicePtr::from_buf(d_attn),
                DeviceMutPtr::from_buf(d_hidden),
                n_i32,
                1.0 / PIXTRAL_WO_RES_SCALE,
                0.0,
                stream,
            )?;
            if let Some(c) = tp_comm {
                ops_comm::all_reduce(
                    c,
                    DevicePtr::from_buf(d_hidden),
                    DeviceMutPtr::from_buf(d_hidden),
                    total_patches * self.hidden_size,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            ops_spec::spec_rmsnorm_f32_res(
                &OnecatSpecRmsNormResDesc {
                    x: d_hidden.as_ptr(),
                    residual_f32: d_res_f32.as_mut_ptr(),
                    weight: blk.ffn_norm.as_ptr(),
                    out: d_normed.as_mut_ptr(),
                    num_tokens: n_i32,
                    hidden_size: h_i32,
                    eps: self.norm_eps,
                    residual_scale: PIXTRAL_WO_RES_SCALE,
                    has_residual: true,
                },
                stream,
            )?;

            blk.w13.forward_alpha(
                sess,
                DevicePtr::from_buf(d_normed),
                DeviceMutPtr::from_buf(d_ffn_gu),
                n_i32,
                1.0 / PIXTRAL_GATE_UP_SCALE,
                0.0,
                stream,
            )?;
            ops_spec::spec_silu_mul_sm70(
                DevicePtr::from_buf(d_ffn_gu),
                DeviceMutPtr::from_buf(d_ffn_act),
                DeviceMutPtr::from_buf(d_row_scales),
                n_i32,
                local_inter_i32,
                PIXTRAL_GATE_UP_SCALE,
                stream,
            )?;
            blk.w2.forward_alpha(
                sess,
                DevicePtr::from_buf(d_ffn_act),
                DeviceMutPtr::from_buf(d_hidden),
                n_i32,
                1.0 / PIXTRAL_W2_GEMM_SCALE,
                0.0,
                stream,
            )?;
            ops_spec::spec_scale_rows_fp16(
                DeviceMutPtr::from_buf(d_hidden),
                DevicePtr::from_buf(d_row_scales),
                n_i32,
                h_i32,
                PIXTRAL_W2_ROW_DIV,
                stream,
            )?;
            if let Some(c) = tp_comm {
                ops_comm::all_reduce(
                    c,
                    DevicePtr::from_buf(d_hidden),
                    DeviceMutPtr::from_buf(d_hidden),
                    total_patches * self.hidden_size,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            let next_norm = if l + 1 < num_blocks {
                self.blocks[l + 1].attention_norm
            } else {
                self.pre_mm_projector_norm
            };
            ops_spec::spec_rmsnorm_f32_res(
                &OnecatSpecRmsNormResDesc {
                    x: d_hidden.as_ptr(),
                    residual_f32: d_res_f32.as_mut_ptr(),
                    weight: next_norm.as_ptr(),
                    out: d_normed.as_mut_ptr(),
                    num_tokens: n_i32,
                    hidden_size: h_i32,
                    eps: self.norm_eps,
                    residual_scale: PIXTRAL_W2_RES_SCALE,
                    has_residual: true,
                },
                stream,
            )?;
        }

        // 3. `d_normed` already holds `pre_mm_projector_norm(d_res_f32)`.
        //    Run 2x2 SpatialMerge -> PatchMerger -> Adapter (GELU tanh).
        ops_vision::spatial_merge_fp16(
            &OnecatVisionSpatialMergeDesc {
                input: d_normed.as_ptr(),
                output: d_merged.as_mut_ptr(),
                grid_hw: DevicePtr::from_buf(d_ghw).as_typed_ptr::<i32>(),
                cu_seqlens: DevicePtr::from_buf(d_cu).as_typed_ptr::<i32>(),
                num_images: images.len() as i32,
                num_patches: n_i32,
                hidden_size: h_i32,
                merge_size: ms as i32,
            },
            stream,
        )?;
        let m_i32 = total_merged as i32;
        self.patch_merger.forward(
            sess,
            DevicePtr::from_buf(d_merged),
            DeviceMutPtr::from_buf(d_pm),
            m_i32,
            0.0,
            stream,
        )?;
        self.adapter_w_in.forward(
            sess,
            DevicePtr::from_buf(d_pm),
            DeviceMutPtr::from_buf(d_pmid),
            m_i32,
            0.0,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(d_pmid),
            DeviceMutPtr::from_buf(d_pmid),
            (total_merged * self.text_hidden_size) as i64,
            stream,
        )?;
        self.adapter_w_out.forward(
            sess,
            DevicePtr::from_buf(d_pmid),
            DeviceMutPtr::from_buf(d_pout),
            m_i32,
            0.0,
            stream,
        )?;
        Ok((DevicePtr::from_buf(d_pout), total_merged))
    }
}
