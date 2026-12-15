// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-SM70 Vision Tower Execution (memory-safe, zero raw FFI).
//
// Full multi-layer ViT pipeline for unlimited multi-image batches:
//   NormalizePatchify -> PatchEmbed -> N x (LayerNorm -> QKV -> 2D-RoPE ->
//   VarlenSDPA -> OutProj -> FusedResidual+LayerNorm -> MLP-fc1 -> GELU ->
//   MLP-fc2) -> PostLayerNorm -> SpatialMerge -> Projector -> ScatterEmbed

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, Session,
};

use crate::load::interpolate_pos_embed_fp16;
use crate::preprocess::{
    MediaStepItem, PreparedVisionBatch, RgbImage, prepare_media_step_batch,
    prepare_step_vision_batch, prepare_video_batch, prepare_vision_batch,
};

pub use crate::tower_types::{
    VisionBlockWeights, VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionTowerConfig,
    VisionTowerWeights, VisionWorkspace,
};

/// Pure-SM70 Vision Tower executor (zero raw FFI).
pub struct VisionTower {
    config: VisionTowerConfig,
    weights: VisionTowerWeights,
}

impl VisionTower {
    pub fn new(config: VisionTowerConfig, weights: VisionTowerWeights) -> Result<Self> {
        config.validate()?;
        if weights.blocks.len() != config.num_layers {
            bail!(
                "VisionTowerWeights has {} blocks, expected {}",
                weights.blocks.len(),
                config.num_layers
            );
        }
        weights
            .patch_embed
            .check_dims("patch_embed", config.hidden_size, config.patch_dim())?;
        for (i, blk) in weights.blocks.iter().enumerate() {
            if blk.norm1.gamma.is_null() || blk.norm2.gamma.is_null() {
                bail!("VisionBlock {i} has null LayerNorm gamma pointer");
            }
            blk.qkv.check_dims(
                &format!("blocks.{i}.qkv"),
                config.hidden_size * 3,
                config.hidden_size,
            )?;
            blk.out_proj.check_dims(
                &format!("blocks.{i}.out_proj"),
                config.hidden_size,
                config.hidden_size,
            )?;
            match &blk.mlp {
                VisionMlpWeights::Gelu { fc1, fc2 } => {
                    fc1.check_dims(
                        &format!("blocks.{i}.mlp_fc1"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    fc2.check_dims(
                        &format!("blocks.{i}.mlp_fc2"),
                        config.hidden_size,
                        config.intermediate_size,
                    )?;
                }
                VisionMlpWeights::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    gate_proj.check_dims(
                        &format!("blocks.{i}.mlp.gate_proj"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    up_proj.check_dims(
                        &format!("blocks.{i}.mlp.up_proj"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    down_proj.check_dims(
                        &format!("blocks.{i}.mlp.down_proj"),
                        config.hidden_size,
                        config.intermediate_size,
                    )?;
                }
            }
        }
        if let Some(pn) = &weights.post_norm
            && pn.gamma.is_null()
        {
            bail!("VisionTowerWeights post_norm has null gamma pointer");
        }
        if let Some(pe) = &weights.pos_embed
            && pe.hidden_size != config.hidden_size
        {
            bail!(
                "VisionTowerWeights pos_embed hidden_size ({}) != config ({})",
                pe.hidden_size,
                config.hidden_size
            );
        }
        weights.projector_fc1.check_dims(
            "projector_fc1",
            config.projector_hidden_size,
            config.merged_dim(),
        )?;
        weights.projector_fc2.check_dims(
            "projector_fc2",
            config.text_hidden_size,
            config.projector_hidden_size,
        )?;
        Ok(Self { config, weights })
    }

    #[inline]
    pub fn config(&self) -> &VisionTowerConfig {
        &self.config
    }

    #[inline]
    pub fn has_pos_embed(&self) -> bool {
        self.weights.pos_embed.is_some()
    }

    /// Packs pre-resized (or raw) step images paired with their expected merged token counts.
    pub fn prepare_step_batch(&self, images: &[(&RgbImage, usize)]) -> Result<PreparedVisionBatch> {
        prepare_step_vision_batch(images, &self.config.preprocess_config())
    }

    /// Packs pre-resized (or raw) step images with optional per-request pixel bounds override.
    pub fn prepare_step_batch_with_bounds(
        &self,
        images: &[(&RgbImage, usize)],
        min_pixels: Option<usize>,
        max_pixels: Option<usize>,
    ) -> Result<PreparedVisionBatch> {
        let cfg = self
            .config
            .preprocess_config()
            .with_pixel_bounds(min_pixels, max_pixels)?;
        prepare_step_vision_batch(images, &cfg)
    }

    /// Packs an ordered multi-frame video clip into `grid_t = frames.len().div_ceil(temporal_patch_size)`
    /// temporal slices paired across adjacent frames.
    pub fn prepare_video_batch(&self, frames: &[&RgbImage]) -> Result<PreparedVisionBatch> {
        prepare_video_batch(frames, &self.config.preprocess_config())
    }

    /// Packs a mixed list of static images and multi-frame video clips into one GPU batch.
    pub fn prepare_step_media_batch(
        &self,
        items: &[MediaStepItem<'_>],
    ) -> Result<PreparedVisionBatch> {
        prepare_media_step_batch(items, &self.config.preprocess_config())
    }

    /// Runs the full Vision Tower on a prepared multi-image batch and returns a `DevicePtr`
    /// to projected FP16 embeddings `[total_merged_tokens, text_hidden_size]`.
    pub fn encode_prepared(
        &self,
        sess: &Session,
        ws: &mut VisionWorkspace,
        batch: &PreparedVisionBatch,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if batch.total_patches == 0 || batch.num_images == 0 {
            return Ok(ws.vision_embeds_ptr());
        }
        if batch.patch_dim != self.config.patch_dim() {
            bail!(
                "batch patch_dim ({}) != config ({})",
                batch.patch_dim,
                self.config.patch_dim()
            );
        }
        ws.ensure_capacity(sess, &self.config, batch.total_patches, batch.num_images)?;

        // 1. Async H2D upload of packed RGB pixels, varlen boundaries, grids, 2D RoPE, and pos_embed.
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&ws.d_rgb_u8),
            &batch.packed_rgb_u8,
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&ws.d_cu_seqlens),
            &batch.cu_seqlens,
            stream,
        )?;
        if !batch.merge_grouped {
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&ws.d_grid_hw),
                &batch.grid_hw,
                stream,
            )?;
        }
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&ws.d_rope_cos),
            &batch.rope_cos,
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&ws.d_rope_sin),
            &batch.rope_sin,
            stream,
        )?;

        let mut pos_embed_pending = false;
        if let Some(ref pe) = self.weights.pos_embed {
            let pos_f16 = interpolate_pos_embed_fp16(
                pe,
                &batch.grid_hw,
                self.config.merge_size,
                batch.merge_grouped,
            )?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&ws.d_pos_embed),
                &pos_f16,
                stream,
            )?;
            pos_embed_pending = true;
        }

        let total_patches = i32::try_from(batch.total_patches).context("total_patches > i32")?;
        let num_images = i32::try_from(batch.num_images).context("num_images > i32")?;
        let total_merged = i32::try_from(batch.total_merged_tokens).context("merged > i32")?;
        let hidden = self.config.hidden_size as i32;
        let num_heads = self.config.num_heads as i32;
        let head_dim = self.config.head_dim as i32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let eps = self.config.layer_norm_eps;

        // 2. Normalize & patchify uint8 RGB -> FP16 patch vectors + PatchEmbed GEMM (with bias).
        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: DevicePtr::from_buf(&ws.d_rgb_u8).as_typed_ptr::<u8>(),
                dst_fp16: ws.d_patches_fp16.as_mut_ptr(),
                num_patches: total_patches,
                patch_dim: batch.patch_dim as i32,
                mean_r: self.config.image_mean[0],
                mean_g: self.config.image_mean[1],
                mean_b: self.config.image_mean[2],
                std_r: self.config.image_std[0],
                std_g: self.config.image_std[1],
                std_b: self.config.image_std[2],
                dst_channel_first: self.config.dst_channel_first_patches,
            },
            stream,
        )?;
        self.weights.patch_embed.forward(
            sess,
            DevicePtr::from_buf(&ws.d_patches_fp16),
            DeviceMutPtr::from_buf(&ws.d_hidden),
            total_patches,
            0.0,
            stream,
        )?;

        // 3. N x Vision Transformer encoder blocks.
        //    Block 0 fuses `d_hidden = patch_embed + pos_embed` directly into `norm1`!
        let mlp_numel = (batch.total_patches * self.config.intermediate_size) as i64;
        let inter_i32 = self.config.intermediate_size as i32;
        for blk in &self.weights.blocks {
            let (res_in, res_out) = if pos_embed_pending {
                pos_embed_pending = false;
                (
                    Some(DevicePtr::from_buf(&ws.d_pos_embed)),
                    Some(DeviceMutPtr::from_buf(&ws.d_hidden)),
                )
            } else {
                (None, None)
            };
            apply_vision_norm(
                &blk.norm1,
                DevicePtr::from_buf(&ws.d_hidden),
                res_in,
                DeviceMutPtr::from_buf(&ws.d_normed),
                res_out,
                total_patches,
                hidden,
                eps,
                stream,
            )?;
            blk.qkv.forward(
                sess,
                DevicePtr::from_buf(&ws.d_normed),
                DeviceMutPtr::from_buf(&ws.d_qkv),
                total_patches,
                0.0,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: ws.d_qkv.as_ptr(),
                    out0: ws.d_q.as_mut_ptr(),
                    out1: ws.d_k.as_mut_ptr(),
                    out2: ws.d_v.as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: total_patches,
                    d0: hidden,
                    d1: hidden,
                    d2: hidden,
                    d3: 0,
                },
                stream,
            )?;
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: ws.d_q.as_mut_ptr(),
                    k_inout: ws.d_k.as_mut_ptr(),
                    rotary_pos_cos: DevicePtr::from_buf(&ws.d_rope_cos).as_typed_ptr::<f32>(),
                    rotary_pos_sin: DevicePtr::from_buf(&ws.d_rope_sin).as_typed_ptr::<f32>(),
                    total_tokens: total_patches,
                    num_heads,
                    head_dim,
                    neox_style: self.config.neox_rope,
                },
                stream,
            )?;
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: ws.d_q.as_ptr(),
                    k: ws.d_k.as_ptr(),
                    v: ws.d_v.as_ptr(),
                    cu_seqlens: DevicePtr::from_buf(&ws.d_cu_seqlens).as_typed_ptr::<i32>(),
                    output: ws.d_attn_out.as_mut_ptr(),
                    total_tokens: total_patches,
                    num_images,
                    num_heads,
                    head_dim,
                    softmax_scale: scale,
                },
                stream,
            )?;
            blk.out_proj.forward(
                sess,
                DevicePtr::from_buf(&ws.d_attn_out),
                DeviceMutPtr::from_buf(&ws.d_normed),
                total_patches,
                0.0,
                stream,
            )?;
            apply_vision_norm(
                &blk.norm2,
                DevicePtr::from_buf(&ws.d_normed),
                Some(DevicePtr::from_buf(&ws.d_hidden)),
                DeviceMutPtr::from_buf(&ws.d_attn_out),
                Some(DeviceMutPtr::from_buf(&ws.d_hidden)),
                total_patches,
                hidden,
                eps,
                stream,
            )?;
            match &blk.mlp {
                VisionMlpWeights::Gelu { fc1, fc2 } => {
                    fc1.forward(
                        sess,
                        DevicePtr::from_buf(&ws.d_attn_out),
                        DeviceMutPtr::from_buf(&ws.d_mlp_mid),
                        total_patches,
                        0.0,
                        stream,
                    )?;
                    ops_vision::gelu_fp16(
                        DevicePtr::from_buf(&ws.d_mlp_mid),
                        DeviceMutPtr::from_buf(&ws.d_mlp_mid),
                        mlp_numel,
                        stream,
                    )?;
                    fc2.forward(
                        sess,
                        DevicePtr::from_buf(&ws.d_mlp_mid),
                        DeviceMutPtr::from_buf(&ws.d_hidden),
                        total_patches,
                        1.0,
                        stream,
                    )?;
                }
                VisionMlpWeights::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    gate_proj.forward(
                        sess,
                        DevicePtr::from_buf(&ws.d_attn_out),
                        DeviceMutPtr::from_buf(&ws.d_mlp_mid),
                        total_patches,
                        0.0,
                        stream,
                    )?;
                    up_proj.forward(
                        sess,
                        DevicePtr::from_buf(&ws.d_attn_out),
                        DeviceMutPtr::from_buf(&ws.d_mlp_aux),
                        total_patches,
                        0.0,
                        stream,
                    )?;
                    ops_tensor::concat_2way_fp16(
                        DevicePtr::from_buf(&ws.d_mlp_mid),
                        DevicePtr::from_buf(&ws.d_mlp_aux),
                        DeviceMutPtr::from_buf(&ws.d_mlp_gate_up),
                        total_patches,
                        inter_i32,
                        inter_i32,
                        stream,
                    )?;
                    ops_norm::silu_and_mul_fp16(
                        DevicePtr::from_buf(&ws.d_mlp_gate_up),
                        DeviceMutPtr::from_buf(&ws.d_mlp_mid),
                        total_patches,
                        inter_i32,
                        0.0,
                        stream,
                    )?;
                    down_proj.forward(
                        sess,
                        DevicePtr::from_buf(&ws.d_mlp_mid),
                        DeviceMutPtr::from_buf(&ws.d_hidden),
                        total_patches,
                        1.0,
                        stream,
                    )?;
                }
            }
        }

        // 4. Optional Post-LayerNorm / Post-RMSNorm (pre-merge, matching Qwen2.5/3.5/4 merger norm)
        //    + Spatial Patch Merge + 2-Layer GELU Projector.
        let merge_src = if let Some(pn) = &self.weights.post_norm {
            let res_in = if pos_embed_pending {
                Some(DevicePtr::from_buf(&ws.d_pos_embed))
            } else {
                None
            };
            apply_vision_norm(
                pn,
                DevicePtr::from_buf(&ws.d_hidden),
                res_in,
                DeviceMutPtr::from_buf(&ws.d_normed),
                None,
                total_patches,
                hidden,
                eps,
                stream,
            )?;
            DevicePtr::from_buf(&ws.d_normed)
        } else {
            DevicePtr::from_buf(&ws.d_hidden)
        };
        let (grid_hw_opt, cu_opt) = if batch.merge_grouped {
            (None, None)
        } else {
            (
                Some(DevicePtr::from_buf(&ws.d_grid_hw)),
                Some(DevicePtr::from_buf(&ws.d_cu_seqlens)),
            )
        };
        ops_vision::spatial_merge_fp16(
            &OnecatVisionSpatialMergeDesc {
                input: merge_src.as_ptr(),
                output: ws.d_merged.as_mut_ptr(),
                grid_hw: DevicePtr::from_opt(grid_hw_opt).as_typed_ptr::<i32>(),
                cu_seqlens: DevicePtr::from_opt(cu_opt).as_typed_ptr::<i32>(),
                num_images,
                num_patches: total_patches,
                hidden_size: hidden,
                merge_size: self.config.merge_size as i32,
            },
            stream,
        )?;
        self.weights.projector_fc1.forward(
            sess,
            DevicePtr::from_buf(&ws.d_merged),
            DeviceMutPtr::from_buf(&ws.d_proj_mid),
            total_merged,
            0.0,
            stream,
        )?;
        let proj_numel = (batch.total_merged_tokens * self.config.projector_hidden_size) as i64;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(&ws.d_proj_mid),
            DeviceMutPtr::from_buf(&ws.d_proj_mid),
            proj_numel,
            stream,
        )?;
        self.weights.projector_fc2.forward(
            sess,
            DevicePtr::from_buf(&ws.d_proj_mid),
            DeviceMutPtr::from_buf(&ws.d_vision_embeds),
            total_merged,
            0.0,
            stream,
        )?;
        Ok(ws.vision_embeds_ptr())
    }

    /// Preprocesses raw RGB images on host and encodes them on GPU in one call.
    pub fn encode_images(
        &self,
        sess: &Session,
        ws: &mut VisionWorkspace,
        images: &[RgbImage],
        stream: OnecatStream,
    ) -> Result<(DevicePtr, PreparedVisionBatch)> {
        let batch = prepare_vision_batch(images, &self.config.preprocess_config())?;
        let ptr = self.encode_prepared(sess, ws, &batch, stream)?;
        Ok((ptr, batch))
    }

    /// Runs `encode_prepared` and scatters projected vision embeddings directly into
    /// `target.text_embeds_inout` `[target.num_text_tokens, text_hidden_size]` at `target.vision_positions`.
    pub fn encode_and_scatter(
        &self,
        sess: &Session,
        ws: &mut VisionWorkspace,
        batch: &PreparedVisionBatch,
        target: VisionScatterTarget<'_>,
        stream: OnecatStream,
    ) -> Result<usize> {
        if target.vision_positions.len() != batch.total_merged_tokens {
            bail!(
                "vision_positions len ({}) != total_merged_tokens ({})",
                target.vision_positions.len(),
                batch.total_merged_tokens
            );
        }
        if batch.total_merged_tokens == 0 {
            return Ok(0);
        }
        let vis_embeds = self.encode_prepared(sess, ws, batch, stream)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&ws.d_vision_positions),
            target.vision_positions,
            stream,
        )?;
        ops_vision::scatter_embed_fp16(
            vis_embeds,
            DevicePtr::from_buf(&ws.d_vision_positions),
            target.text_embeds_inout,
            i32::try_from(batch.total_merged_tokens).context("merged tokens > i32")?,
            target.num_text_tokens,
            self.config.text_hidden_size as i32,
            stream,
        )?;
        Ok(batch.total_merged_tokens)
    }
}

/// Applies LayerNorm (when `norm.beta.is_some()`, Qwen3.5/Qwen4 ViT) or RMSNorm (when
/// `norm.beta.is_none()`, Qwen2.5-VL ViT) with optional fused residual addition.
#[allow(clippy::too_many_arguments)]
fn apply_vision_norm(
    norm: &VisionLayerNormWeights,
    input: DevicePtr,
    residual_in: Option<DevicePtr>,
    output: DeviceMutPtr,
    residual_out: Option<DeviceMutPtr>,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    if norm.beta.is_some() {
        return ops_vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: input.as_ptr(),
                residual_in: DevicePtr::from_opt(residual_in).as_ptr(),
                gamma: norm.gamma.as_ptr(),
                beta: DevicePtr::from_opt(norm.beta).as_ptr(),
                output: output.as_mut_ptr(),
                residual_out: DeviceMutPtr::from_opt(residual_out).as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps,
            },
            stream,
        );
    }
    if let (Some(res_in), Some(res_out)) = (residual_in, residual_out) {
        ops_norm::add_fp16(
            res_in,
            input,
            res_out,
            (num_tokens as i64) * (hidden_size as i64),
            stream,
        )?;
        return ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: res_out.as_const().as_ptr(),
                weight: norm.gamma.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        );
    }
    if let Some(res_in) = residual_in {
        ops_norm::add_fp16(
            res_in,
            input,
            output,
            (num_tokens as i64) * (hidden_size as i64),
            stream,
        )?;
        return ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: output.as_const().as_ptr(),
                weight: norm.gamma.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                hidden_size,
                eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        );
    }
    ops_norm::rms_norm_fp16(
        &OnecatRmsNormDesc {
            input: input.as_ptr(),
            weight: norm.gamma.as_ptr(),
            output: output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps,
            gemma_style: false,
            ..Default::default()
        },
        stream,
    )
}

/// Destination text embedding buffer and token positions for `VisionTower::encode_and_scatter`.
pub struct VisionScatterTarget<'a> {
    pub vision_positions: &'a [i32],
    pub text_embeds_inout: DeviceMutPtr,
    pub num_text_tokens: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation_and_vram_estimate() {
        let cfg = VisionTowerConfig {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            projector_hidden_size: 4608,
            text_hidden_size: 5120,
            layer_norm_eps: 1e-6,
            rope_theta: 10000.0,
            neox_rope: true,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            min_pixels: 256 * 1024,
            max_pixels: 1280 * 1024,
        };
        cfg.validate().unwrap();
        assert_eq!((cfg.patch_dim(), cfg.merged_dim()), (1536, 4608));
        let est = VisionWorkspace::estimated_vram_bytes(&cfg, 2304, 4);
        assert!(est > 40 * 1024 * 1024 && est < 256 * 1024 * 1024);

        let mut bad = cfg.clone();
        bad.head_dim = 64;
        assert!(bad.validate().is_err());
    }
}
