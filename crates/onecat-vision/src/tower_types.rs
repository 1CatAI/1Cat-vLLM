// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — VisionTower configuration, weight descriptors & reusable GPU workspace.

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatStream, Session,
};
use onecat_plan::{ModelConfig, ModelFamily};

use crate::load::VisionPosEmbed;
use crate::preprocess::PreprocessConfig;

/// Configuration for a pure-SM70 Vision Transformer + spatial merger + MLP projector.
#[derive(Debug, Clone)]
pub struct VisionTowerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub projector_hidden_size: usize,
    pub text_hidden_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub neox_rope: bool,
    pub merge_grouped_patches: bool,
    pub dst_channel_first_patches: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl VisionTowerConfig {
    /// Derives default ViT architecture settings matched to a `onecat-plan::ModelConfig`.
    pub fn from_model_config(model_cfg: &ModelConfig) -> Self {
        match model_cfg.family {
            ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe => Self {
                hidden_size: 1152,
                intermediate_size: 4304,
                num_layers: 27,
                num_heads: 16,
                head_dim: 72,
                patch_size: 16,
                temporal_patch_size: 2,
                merge_size: 2,
                projector_hidden_size: 1152 * 4,
                text_hidden_size: model_cfg.hidden_size,
                layer_norm_eps: 1e-6,
                rope_theta: 10000.0,
                neox_rope: true,
                merge_grouped_patches: true,
                dst_channel_first_patches: true,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                min_pixels: 256 * 32 * 32,
                max_pixels: 1280 * 32 * 32,
            },
            ModelFamily::DeepseekV41 => Self {
                hidden_size: 1152,
                intermediate_size: 4304,
                num_layers: 27,
                num_heads: 16,
                head_dim: 72,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                projector_hidden_size: 1152 * 4,
                text_hidden_size: model_cfg.hidden_size,
                layer_norm_eps: 1e-6,
                rope_theta: 10000.0,
                neox_rope: true,
                merge_grouped_patches: false,
                dst_channel_first_patches: true,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                min_pixels: 256 * 28 * 28,
                max_pixels: 1280 * 28 * 28,
            },
            _ => Self {
                hidden_size: 1024,
                intermediate_size: 4096,
                num_layers: 24,
                num_heads: 16,
                head_dim: 64,
                patch_size: 14,
                temporal_patch_size: 1,
                merge_size: 2,
                projector_hidden_size: 1024 * 4,
                text_hidden_size: model_cfg.hidden_size,
                layer_norm_eps: 1e-6,
                rope_theta: 10000.0,
                neox_rope: true,
                merge_grouped_patches: false,
                dst_channel_first_patches: true,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.261_302_6, 0.275_777_1],
                min_pixels: 256 * 28 * 28,
                max_pixels: 1024 * 28 * 28,
            },
        }
    }

    #[inline]
    pub fn patch_dim(&self) -> usize {
        self.temporal_patch_size * self.patch_size * self.patch_size * 3
    }

    #[inline]
    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.merge_size * self.merge_size
    }

    #[inline]
    pub fn preprocess_config(&self) -> PreprocessConfig {
        PreprocessConfig {
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            merge_size: self.merge_size,
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            head_dim: self.head_dim,
            rope_theta: self.rope_theta,
            merge_grouped: self.merge_grouped_patches,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.text_hidden_size == 0
            || self.projector_hidden_size == 0
        {
            bail!("VisionTowerConfig dimensions must be > 0");
        }
        if self.num_heads == 0
            || self.head_dim == 0
            || self.num_heads * self.head_dim != self.hidden_size
        {
            bail!(
                "VisionTowerConfig num_heads ({}) * head_dim ({}) != hidden_size ({})",
                self.num_heads,
                self.head_dim,
                self.hidden_size
            );
        }
        if self.head_dim < 4 || !self.head_dim.is_multiple_of(4) || self.head_dim > 256 {
            bail!(
                "VisionTowerConfig head_dim ({}) must be in [4, 256] and divisible by 4",
                self.head_dim
            );
        }
        if self.patch_size == 0 || self.temporal_patch_size == 0 || self.merge_size == 0 {
            bail!("VisionTowerConfig patch_size, temporal_patch_size, merge_size must be > 0");
        }
        if !(self.layer_norm_eps >= 0.0 && self.layer_norm_eps.is_finite()) {
            bail!("VisionTowerConfig layer_norm_eps must be finite >= 0");
        }
        if !self.image_std.iter().all(|&s| s > 0.0 && s.is_finite()) {
            bail!("VisionTowerConfig image_std entries must be > 0");
        }
        Ok(())
    }
}

/// FP16 linear layer weight (`[out_features, in_features]`) with optional bias (`[out_features]`).
#[derive(Debug, Clone, Copy)]
pub struct VisionLinear {
    pub weight: DevicePtr,
    pub bias: Option<DevicePtr>,
    pub out_features: i32,
    pub in_features: i32,
}

impl VisionLinear {
    pub fn forward(
        &self,
        sess: &Session,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: i32,
        beta: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_alpha(sess, input, output, m, 1.0, beta, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_alpha(
        &self,
        sess: &Session,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: i32,
        alpha: f32,
        beta: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = OnecatGemmFp16Desc {
            a: input.as_ptr(),
            b: self.weight.as_ptr(),
            bias: DevicePtr::from_opt(self.bias).as_ptr(),
            c: output.as_mut_ptr(),
            m,
            n: self.out_features,
            k: self.in_features,
            alpha,
            beta,
            out_fp32: false,
            accumulate_fp32: true,
        };
        ops_linear::gemm_fp16(sess, &desc, stream)
    }

    pub(crate) fn check_dims(
        &self,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<()> {
        if self.weight.is_null() {
            bail!("VisionLinear '{name}' has null weight pointer");
        }
        if self.out_features as usize != expected_out || self.in_features as usize != expected_in {
            bail!(
                "VisionLinear '{name}' [{}x{}] != expected [{expected_out}x{expected_in}]",
                self.out_features,
                self.in_features
            );
        }
        Ok(())
    }
}

/// FP16 LayerNorm (when `beta.is_some()`) or RMSNorm (when `beta.is_none()`) parameters.
#[derive(Debug, Clone, Copy)]
pub struct VisionLayerNormWeights {
    pub gamma: DevicePtr,
    pub beta: Option<DevicePtr>,
}

/// Vision Transformer FFN weight layout (standard GELU 2-layer MLP or Qwen2.5-VL SwiGLU 3-layer MLP).
#[derive(Debug, Clone, Copy)]
pub enum VisionMlpWeights {
    Gelu {
        fc1: VisionLinear,
        fc2: VisionLinear,
    },
    SwiGlu {
        gate_proj: VisionLinear,
        up_proj: VisionLinear,
        down_proj: VisionLinear,
    },
}

/// Weights for one Vision Transformer encoder block.
#[derive(Debug, Clone, Copy)]
pub struct VisionBlockWeights {
    pub norm1: VisionLayerNormWeights,
    pub qkv: VisionLinear,
    pub out_proj: VisionLinear,
    pub norm2: VisionLayerNormWeights,
    pub mlp: VisionMlpWeights,
}

/// Full weight set for a Vision Transformer tower + 2-layer GELU projector.
#[derive(Debug, Clone)]
pub struct VisionTowerWeights {
    pub patch_embed: VisionLinear,
    pub pos_embed: Option<VisionPosEmbed>,
    pub blocks: Vec<VisionBlockWeights>,
    pub post_norm: Option<VisionLayerNormWeights>,
    pub projector_fc1: VisionLinear,
    pub projector_fc2: VisionLinear,
}

/// Reusable GPU scratch workspace for `VisionTower` execution.
pub struct VisionWorkspace {
    pub(crate) d_rgb_u8: DeviceBuffer,
    pub(crate) d_cu_seqlens: DeviceBuffer,
    pub(crate) d_grid_hw: DeviceBuffer,
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,
    pub(crate) d_patches_fp16: DeviceBuffer,
    pub(crate) d_pos_embed: DeviceBuffer,
    pub(crate) d_hidden: DeviceBuffer,
    pub(crate) d_normed: DeviceBuffer,
    pub(crate) d_qkv: DeviceBuffer,
    pub(crate) d_q: DeviceBuffer,
    pub(crate) d_k: DeviceBuffer,
    pub(crate) d_v: DeviceBuffer,
    pub(crate) d_attn_out: DeviceBuffer,
    pub(crate) d_mlp_mid: DeviceBuffer,
    pub(crate) d_mlp_aux: DeviceBuffer,
    pub(crate) d_mlp_gate_up: DeviceBuffer,
    pub(crate) d_merged: DeviceBuffer,
    pub(crate) d_proj_mid: DeviceBuffer,
    pub(crate) d_vision_embeds: DeviceBuffer,
    pub(crate) d_vision_positions: DeviceBuffer,
}

impl VisionWorkspace {
    pub fn empty(sess: &Session) -> Result<Self> {
        Ok(Self {
            d_rgb_u8: sess.alloc_buffer(0)?,
            d_cu_seqlens: sess.alloc_buffer(0)?,
            d_grid_hw: sess.alloc_buffer(0)?,
            d_rope_cos: sess.alloc_buffer(0)?,
            d_rope_sin: sess.alloc_buffer(0)?,
            d_patches_fp16: sess.alloc_buffer(0)?,
            d_pos_embed: sess.alloc_buffer(0)?,
            d_hidden: sess.alloc_buffer(0)?,
            d_normed: sess.alloc_buffer(0)?,
            d_qkv: sess.alloc_buffer(0)?,
            d_q: sess.alloc_buffer(0)?,
            d_k: sess.alloc_buffer(0)?,
            d_v: sess.alloc_buffer(0)?,
            d_attn_out: sess.alloc_buffer(0)?,
            d_mlp_mid: sess.alloc_buffer(0)?,
            d_mlp_aux: sess.alloc_buffer(0)?,
            d_mlp_gate_up: sess.alloc_buffer(0)?,
            d_merged: sess.alloc_buffer(0)?,
            d_proj_mid: sess.alloc_buffer(0)?,
            d_vision_embeds: sess.alloc_buffer(0)?,
            d_vision_positions: sess.alloc_buffer(0)?,
        })
    }

    pub fn new(
        sess: &Session,
        cfg: &VisionTowerConfig,
        max_patches: usize,
        max_images: usize,
    ) -> Result<Self> {
        let mut ws = Self::empty(sess)?;
        ws.ensure_capacity(sess, cfg, max_patches, max_images)?;
        Ok(ws)
    }

    pub fn estimated_vram_bytes(
        cfg: &VisionTowerConfig,
        max_patches: usize,
        max_images: usize,
    ) -> usize {
        let patch_dim = cfg.patch_dim();
        let m2 = (cfg.merge_size * cfg.merge_size).max(1);
        let max_merged = max_patches.div_ceil(m2);
        let half_dim = cfg.head_dim / 2;
        max_patches * patch_dim
            + (max_images + 1) * 4
            + max_images * 8
            + max_patches * half_dim * 8
            + max_patches * patch_dim * 2
            + max_patches * cfg.hidden_size * 20
            + max_patches * cfg.intermediate_size * 2
            + max_merged * (cfg.merged_dim() + cfg.projector_hidden_size + cfg.text_hidden_size) * 2
            + max_merged * 4
    }

    pub fn ensure_capacity(
        &mut self,
        sess: &Session,
        cfg: &VisionTowerConfig,
        num_patches: usize,
        num_images: usize,
    ) -> Result<()> {
        let patch_dim = cfg.patch_dim();
        let m2 = cfg.merge_size * cfg.merge_size;
        let num_merged = num_patches.div_ceil(m2);
        let half_dim = cfg.head_dim / 2;
        let hidden_bytes = num_patches * cfg.hidden_size * 2;

        ensure_buf(sess, &mut self.d_rgb_u8, num_patches * patch_dim)?;
        ensure_buf(sess, &mut self.d_cu_seqlens, (num_images + 1) * 4)?;
        ensure_buf(sess, &mut self.d_grid_hw, num_images * 8)?;
        ensure_buf(sess, &mut self.d_rope_cos, num_patches * half_dim * 4)?;
        ensure_buf(sess, &mut self.d_rope_sin, num_patches * half_dim * 4)?;
        ensure_buf(sess, &mut self.d_patches_fp16, num_patches * patch_dim * 2)?;
        ensure_buf(sess, &mut self.d_pos_embed, hidden_bytes)?;
        ensure_buf(sess, &mut self.d_hidden, hidden_bytes)?;
        ensure_buf(sess, &mut self.d_normed, hidden_bytes)?;
        ensure_buf(sess, &mut self.d_qkv, hidden_bytes * 3)?;
        ensure_buf(sess, &mut self.d_q, hidden_bytes)?;
        ensure_buf(sess, &mut self.d_k, hidden_bytes)?;
        ensure_buf(sess, &mut self.d_v, hidden_bytes)?;
        ensure_buf(sess, &mut self.d_attn_out, hidden_bytes)?;
        ensure_buf(
            sess,
            &mut self.d_mlp_mid,
            num_patches * cfg.intermediate_size * 2,
        )?;
        ensure_buf(
            sess,
            &mut self.d_mlp_aux,
            num_patches * cfg.intermediate_size * 2,
        )?;
        ensure_buf(
            sess,
            &mut self.d_mlp_gate_up,
            num_patches * cfg.intermediate_size * 4,
        )?;
        ensure_buf(sess, &mut self.d_merged, num_merged * cfg.merged_dim() * 2)?;
        ensure_buf(
            sess,
            &mut self.d_proj_mid,
            num_merged * cfg.projector_hidden_size * 2,
        )?;
        ensure_buf(
            sess,
            &mut self.d_vision_embeds,
            num_merged * cfg.text_hidden_size * 2,
        )?;
        ensure_buf(sess, &mut self.d_vision_positions, num_merged * 4)?;
        Ok(())
    }

    #[inline]
    pub fn vision_embeds_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_vision_embeds)
    }

    #[inline]
    pub fn vision_embeds_mut_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(&self.d_vision_embeds)
    }

    #[inline]
    pub fn vision_positions_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_vision_positions)
    }

    /// Ensures `d_vision_embeds` holds at least `num_merged * text_hidden * 2` bytes.
    pub fn ensure_vision_embeds_capacity(
        &mut self,
        sess: &Session,
        num_merged: usize,
        text_hidden: usize,
    ) -> Result<()> {
        let needed = num_merged
            .checked_mul(text_hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("vision embed byte size overflow"))?;
        ensure_buf(sess, &mut self.d_vision_embeds, needed)
    }

    /// Uploads host-cached FP16 vision embeddings (`[num_merged * text_hidden]` u16) to GPU.
    pub fn upload_vision_embeds(
        &mut self,
        sess: &Session,
        embeds_fp16: &[u16],
        stream: OnecatStream,
    ) -> Result<()> {
        let needed = embeds_fp16
            .len()
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("vision embed upload byte size overflow"))?;
        ensure_buf(sess, &mut self.d_vision_embeds, needed)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.d_vision_embeds),
            embeds_fp16,
            stream,
        )
    }

    pub fn upload_vision_positions(
        &mut self,
        sess: &Session,
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        ensure_buf(sess, &mut self.d_vision_positions, positions.len() * 4)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.d_vision_positions),
            positions,
            stream,
        )
    }
}

fn ensure_buf(sess: &Session, slot: &mut DeviceBuffer, needed_bytes: usize) -> Result<()> {
    if slot.len() < needed_bytes {
        *slot = sess.alloc_buffer(needed_bytes)?;
    }
    Ok(())
}
