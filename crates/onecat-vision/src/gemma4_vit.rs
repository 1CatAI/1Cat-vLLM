// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 SigLIP & Unified Encoder-Free Vision Preprocessing,
// Aspect-Preserving Soft-Token Resizing, Token Layout, Bidirectional Span Tracking,
// and Pure-SM70 GPU Multimodal Embedder (ZERO unsafe).
//
// Ported from `v1.6.1:vllm/model_executor/models/{gemma4_mm.py,gemma4_unified.py}`.

use anyhow::{Context, Result, bail};
use onecat_weights::{f16_to_f32, f32_to_f16};
use serde_json::Value;

use crate::preprocess::{RgbImage, resize_rgb_bilinear};

#[path = "gemma4_vit_gpu.rs"]
mod gpu;
pub use gpu::*;

pub const GEMMA4_SUPPORTED_SOFT_TOKENS: [usize; 5] = [70, 140, 280, 560, 1120];
pub const GEMMA4_DEFAULT_SOFT_TOKENS: usize = 280;
pub const GEMMA4_VIDEO_SOFT_TOKENS: usize = 70;
pub const GEMMA4_MAX_VIDEO_FRAMES: usize = 32;

pub const GEMMA4_DEFAULT_BOI_TOKEN_ID: i32 = 255_999;
pub const GEMMA4_DEFAULT_EOI_TOKEN_ID: i32 = 258_882;
pub const GEMMA4_DEFAULT_IMAGE_TOKEN_ID: i32 = 258_880;
pub const GEMMA4_DEFAULT_VIDEO_TOKEN_ID: i32 = 258_884;

/// Gemma 4 multimodal vision architecture variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gemma4VisionMode {
    #[default]
    SiglipTower,
    UnifiedEncoderFree,
}

/// Complete Gemma 4 multimodal vision configuration parsed from HuggingFace `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4VisionConfig {
    pub mode: Gemma4VisionMode,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub default_output_length: usize,
    pub position_embedding_size: usize,
    pub hidden_size: usize,
    pub text_hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub standardize: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub boi_token_id: i32,
    pub eoi_token_id: i32,
    pub image_token_id: i32,
    pub video_token_id: i32,
    /// True when `use_bidirectional_attention == "vision"` or `"all"` (sliding layers only).
    pub use_bidirectional_vision_attention: bool,
}

impl Default for Gemma4VisionConfig {
    fn default() -> Self {
        Self {
            mode: Gemma4VisionMode::SiglipTower,
            patch_size: 16,
            pooling_kernel_size: 3,
            default_output_length: GEMMA4_DEFAULT_SOFT_TOKENS,
            position_embedding_size: 10_240,
            hidden_size: 1152,
            text_hidden_size: 2560,
            num_layers: 27,
            num_heads: 16,
            head_dim: 72,
            intermediate_size: 4304,
            rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-6,
            standardize: false,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            boi_token_id: GEMMA4_DEFAULT_BOI_TOKEN_ID,
            eoi_token_id: GEMMA4_DEFAULT_EOI_TOKEN_ID,
            image_token_id: GEMMA4_DEFAULT_IMAGE_TOKEN_ID,
            video_token_id: GEMMA4_DEFAULT_VIDEO_TOKEN_ID,
            use_bidirectional_vision_attention: true,
        }
    }
}

impl Gemma4VisionConfig {
    pub fn from_config_json(root: &Value) -> Self {
        let mut cfg = Self::default();
        let text = root.get("text_config").unwrap_or(root);
        let vis = root.get("vision_config");
        let arch = root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        let mt = root.get("model_type").and_then(Value::as_str).unwrap_or("");
        let unified = arch.to_ascii_lowercase().contains("unified")
            || mt.to_ascii_lowercase().contains("unified")
            || root.get("mm_embed_dim").is_some()
            || text.get("mm_embed_dim").is_some()
            || vis.is_some_and(|v| v.get("mm_embed_dim").is_some());

        cfg.mode = if unified {
            Gemma4VisionMode::UnifiedEncoderFree
        } else {
            Gemma4VisionMode::SiglipTower
        };
        cfg.text_hidden_size = opt_u(text, "hidden_size")
            .or_else(|| opt_u(root, "hidden_size"))
            .unwrap_or(cfg.text_hidden_size);
        cfg.rms_norm_eps = opt_f(text, "rms_norm_eps")
            .or_else(|| opt_f(root, "rms_norm_eps"))
            .unwrap_or(cfg.rms_norm_eps);

        if unified {
            cfg.pooling_kernel_size = 1;
            cfg.num_layers = 0;
            cfg.position_embedding_size = opt_u(root, "mm_posemb_size")
                .or_else(|| vis.and_then(|v| opt_u(v, "mm_posemb_size")))
                .unwrap_or(64);
            cfg.hidden_size = opt_u(root, "mm_embed_dim")
                .or_else(|| vis.and_then(|v| opt_u(v, "mm_embed_dim")))
                .or_else(|| vis.and_then(|v| opt_u(v, "hidden_size")))
                .unwrap_or(cfg.text_hidden_size);
            cfg.patch_size = opt_u(root, "mm_patch_size")
                .or_else(|| vis.and_then(|v| opt_u(v, "patch_size")))
                .unwrap_or(16);
        }
        if let Some(v) = vis {
            cfg.patch_size = opt_u(v, "patch_size").unwrap_or(cfg.patch_size);
            cfg.pooling_kernel_size = opt_u(v, "pooling_kernel_size")
                .map(|x| x.max(1))
                .unwrap_or(cfg.pooling_kernel_size);
            cfg.default_output_length = opt_u(v, "default_output_length")
                .or_else(|| opt_u(root, "vision_soft_tokens_per_image"))
                .unwrap_or(cfg.default_output_length);
            cfg.position_embedding_size =
                opt_u(v, "position_embedding_size").unwrap_or(cfg.position_embedding_size);
            cfg.hidden_size = opt_u(v, "hidden_size").unwrap_or(cfg.hidden_size);
            cfg.num_layers = opt_u(v, "num_hidden_layers").unwrap_or(cfg.num_layers);
            cfg.num_heads = opt_u(v, "num_attention_heads")
                .map(|x| x.max(1))
                .unwrap_or(cfg.num_heads);
            cfg.head_dim =
                opt_u(v, "head_dim").unwrap_or_else(|| cfg.hidden_size / cfg.num_heads.max(1));
            cfg.intermediate_size = opt_u(v, "intermediate_size").unwrap_or(cfg.intermediate_size);
            cfg.rms_norm_eps = opt_f(v, "rms_norm_eps").unwrap_or(cfg.rms_norm_eps);
            cfg.layer_norm_eps = opt_f(v, "layer_norm_eps").unwrap_or(cfg.layer_norm_eps);
            cfg.standardize = v
                .get("standardize")
                .and_then(Value::as_bool)
                .unwrap_or(cfg.standardize);
        }
        for (slot, key) in [
            (&mut cfg.boi_token_id, "boi_token_id"),
            (&mut cfg.eoi_token_id, "eoi_token_id"),
            (&mut cfg.image_token_id, "image_token_id"),
            (&mut cfg.video_token_id, "video_token_id"),
        ] {
            if let Some(id) = opt_i(root, key).or_else(|| opt_i(text, key)) {
                *slot = id;
            }
        }
        if let Some(b) = text
            .get("use_bidirectional_attention")
            .or_else(|| root.get("use_bidirectional_attention"))
            .and_then(Value::as_str)
        {
            cfg.use_bidirectional_vision_attention =
                b.eq_ignore_ascii_case("vision") || b.eq_ignore_ascii_case("all");
        }
        cfg
    }

    #[inline]
    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * 3
    }

    #[inline]
    pub fn max_patches(&self, soft_token_budget: Option<usize>) -> usize {
        soft_token_budget.unwrap_or(self.default_output_length)
            * self.pooling_kernel_size
            * self.pooling_kernel_size
    }
}

/// Aspect-preserving resized grid and soft-token counts for one Gemma 4 image or video frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4ImageGrid {
    pub target_h: usize,
    pub target_w: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub num_patches: usize,
    pub max_patches: usize,
    pub num_soft_tokens: usize,
    pub pooling_kernel_size: usize,
}

/// Exact Gemma 4 aspect-preserving resize & soft-token count (`v1.6.1:gemma4_mm.py:301-322`).
pub fn compute_gemma4_grid(
    height: usize,
    width: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
) -> Result<Gemma4ImageGrid> {
    if height == 0
        || width == 0
        || patch_size == 0
        || pooling_kernel_size == 0
        || max_soft_tokens == 0
    {
        bail!(
            "compute_gemma4_grid: invalid dims ({height}x{width}, p={patch_size}, k={pooling_kernel_size}, budget={max_soft_tokens})"
        );
    }
    let pool2 = pooling_kernel_size
        .checked_mul(pooling_kernel_size)
        .context("pool^2 overflow")?;
    let max_patches = max_soft_tokens
        .checked_mul(pool2)
        .context("max_patches overflow")?;
    let unit = patch_size
        .checked_mul(pooling_kernel_size)
        .context("unit overflow")?;
    let max_side = (max_patches / pooling_kernel_size) * patch_size;

    let factor = (((max_patches as f64) * ((patch_size * patch_size) as f64))
        / ((height as f64) * (width as f64)))
        .sqrt();
    let mut target_h = (((height as f64) * factor / (unit as f64)).floor() as usize) * unit;
    let mut target_w = (((width as f64) * factor / (unit as f64)).floor() as usize) * unit;
    if target_h == 0 && target_w == 0 {
        bail!("image ({height}x{width}) cannot fit in max_patches={max_patches}, unit={unit}");
    }
    if target_h == 0 {
        target_h = unit;
        target_w = ((((width as f64) / (height as f64)).floor() as usize).max(1) * unit)
            .min(max_side)
            .max(unit);
    } else if target_w == 0 {
        target_w = unit;
        target_h = ((((height as f64) / (width as f64)).floor() as usize).max(1) * unit)
            .min(max_side)
            .max(unit);
    }
    while (target_h / patch_size) * (target_w / patch_size) > max_patches {
        if target_h >= target_w && target_h > unit {
            target_h -= unit;
        } else if target_w > unit {
            target_w -= unit;
        } else {
            break;
        }
    }
    let (grid_h, grid_w) = (target_h / patch_size, target_w / patch_size);
    let num_patches = grid_h * grid_w;
    let num_soft_tokens = (num_patches / pool2).min(max_soft_tokens).max(1);
    Ok(Gemma4ImageGrid {
        target_h,
        target_w,
        grid_h,
        grid_w,
        num_patches,
        max_patches,
        num_soft_tokens,
        pooling_kernel_size,
    })
}

pub fn compute_gemma4_num_soft_tokens(
    height: usize,
    width: usize,
    cfg: &Gemma4VisionConfig,
    budget: Option<usize>,
) -> Result<usize> {
    Ok(compute_gemma4_grid(
        height,
        width,
        cfg.patch_size,
        cfg.pooling_kernel_size,
        budget.unwrap_or(cfg.default_output_length),
    )?
    .num_soft_tokens)
}

pub fn normalize_gemma4_soft_token_budget(requested: usize) -> usize {
    GEMMA4_SUPPORTED_SOFT_TOKENS
        .into_iter()
        .find(|&b| b >= requested)
        .unwrap_or(1120)
}

/// Pre-patchified Gemma 4 image ready for SigLIP ViT or Unified Vision Embedder execution.
#[derive(Debug, Clone)]
pub struct Gemma4PreparedPatches {
    pub grid: Gemma4ImageGrid,
    pub pixel_values_fp16: Vec<u16>,
    pub pixel_position_ids: Vec<[i32; 2]>,
    pub padding_mask: Vec<bool>,
}

/// Resizes and pre-patchifies one RGB image into `(pixel_values, pixel_position_ids)`.
pub fn prepare_gemma4_image_patches(
    image: &RgbImage,
    cfg: &Gemma4VisionConfig,
    max_soft_tokens: Option<usize>,
) -> Result<Gemma4PreparedPatches> {
    let grid = compute_gemma4_grid(
        image.height,
        image.width,
        cfg.patch_size,
        cfg.pooling_kernel_size,
        max_soft_tokens.unwrap_or(cfg.default_output_length),
    )?;
    let resized = resize_rgb_bilinear(image, grid.target_h, grid.target_w)?;
    let (p, patch_dim) = (cfg.patch_size, cfg.patch_size * cfg.patch_size * 3);
    let mut pixel_values_fp16 = vec![0u16; grid.max_patches * patch_dim];
    let mut pixel_position_ids = vec![[-1i32, -1i32]; grid.max_patches];
    let mut padding_mask = vec![true; grid.max_patches];
    let scale: [f32; 3] = std::array::from_fn(|c| 1.0 / (255.0 * cfg.image_std[c].max(1e-6)));
    let shift: [f32; 3] = std::array::from_fn(|c| -cfg.image_mean[c] / cfg.image_std[c].max(1e-6));

    let mut pidx = 0usize;
    for py in 0..grid.grid_h {
        for px in 0..grid.grid_w {
            pixel_position_ids[pidx] = [px as i32, py as i32];
            padding_mask[pidx] = false;
            let dst = pidx * patch_dim;
            let mut k = 0usize;
            for dy in 0..p {
                let row = (py * p + dy) * grid.target_w * 3;
                for dx in 0..p {
                    let src = row + (px * p + dx) * 3;
                    for c in 0..3 {
                        pixel_values_fp16[dst + k] =
                            f32_to_f16((resized.data[src + c] as f32) * scale[c] + shift[c]);
                        k += 1;
                    }
                }
            }
            pidx += 1;
        }
    }
    Ok(Gemma4PreparedPatches {
        grid,
        pixel_values_fp16,
        pixel_position_ids,
        padding_mask,
    })
}

/// Prepares up to `GEMMA4_MAX_VIDEO_FRAMES` frames at fixed 70 soft tokens per frame.
pub fn prepare_gemma4_video_patches(
    frames: &[RgbImage],
    cfg: &Gemma4VisionConfig,
) -> Result<Vec<Gemma4PreparedPatches>> {
    let count = frames.len().min(GEMMA4_MAX_VIDEO_FRAMES);
    (0..count)
        .map(|i| {
            let si = if frames.len() <= GEMMA4_MAX_VIDEO_FRAMES {
                i
            } else {
                (i * (frames.len() - 1)) / (count - 1).max(1)
            };
            prepare_gemma4_image_patches(&frames[si], cfg, Some(GEMMA4_VIDEO_SOFT_TOKENS))
        })
        .collect()
}

/// Exact Gemma 4 image placeholder layout: `[boi] + [image_tok] * N + [eoi]` (no `\n\n`).
pub fn build_gemma4_image_tokens(cfg: &Gemma4VisionConfig, num_soft_tokens: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(num_soft_tokens + 2);
    out.push(cfg.boi_token_id);
    out.resize(num_soft_tokens + 1, cfg.image_token_id);
    out.push(cfg.eoi_token_id);
    out
}

pub fn build_gemma4_video_tokens(
    cfg: &Gemma4VisionConfig,
    num_frames: usize,
    tokens_per_frame: usize,
) -> Vec<i32> {
    let mut out = Vec::with_capacity(num_frames * (tokens_per_frame + 2));
    for _ in 0..num_frames {
        out.push(cfg.boi_token_id);
        out.extend(std::iter::repeat_n(cfg.video_token_id, tokens_per_frame));
        out.push(cfg.eoi_token_id);
    }
    out
}

/// Half-open token range `[start_tok, end_tok)` belonging to one contiguous vision span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BidirectionalVisionSpan {
    pub start_tok: i32,
    pub end_tok: i32,
}

/// Extracts contiguous vision token spans (`image_token_id` / `video_token_id`) for sliding layers.
pub fn extract_gemma4_vision_spans(
    token_ids: &[i32],
    cfg: &Gemma4VisionConfig,
) -> Vec<BidirectionalVisionSpan> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, &tok) in token_ids.iter().enumerate() {
        let is_vis = tok == cfg.image_token_id || tok == cfg.video_token_id;
        match (start, is_vis) {
            (None, true) => start = Some(idx),
            (Some(s), false) => {
                spans.push(BidirectionalVisionSpan {
                    start_tok: s as i32,
                    end_tok: idx as i32,
                });
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        spans.push(BidirectionalVisionSpan {
            start_tok: s as i32,
            end_tok: token_ids.len() as i32,
        });
    }
    spans
}

/// Returns `true` iff a layer enables bidirectional vision attention (sliding layers ONLY).
#[inline]
pub const fn gemma4_layer_uses_bidirectional_vision(
    is_sliding: bool,
    cfg: &Gemma4VisionConfig,
) -> bool {
    is_sliding && cfg.use_bidirectional_vision_attention
}

/// 2D average spatial pooler (`v1.6.1:gemma4_mm.py::Gemma4VisionPooler`), scaled by `sqrt(hidden)`.
pub fn spatial_pool_2d_fp16(
    patch_fp16: &[u16],
    grid: &Gemma4ImageGrid,
    hidden: usize,
) -> Result<Vec<u16>> {
    let expected = grid
        .num_patches
        .checked_mul(hidden)
        .context("pool overflow")?;
    if patch_fp16.len() < expected {
        bail!(
            "spatial_pool_2d_fp16: len {} < {expected}",
            patch_fp16.len()
        );
    }
    let k = grid.pooling_kernel_size.max(1);
    let (oh_n, ow_n) = (grid.grid_h / k, grid.grid_w / k);
    let out_toks = (oh_n * ow_n).min(grid.num_soft_tokens);
    let scale = (hidden as f32).sqrt() / ((k * k) as f32);
    let mut out = vec![0u16; out_toks * hidden];
    let mut acc = vec![0.0f32; hidden];
    let mut tok = 0usize;
    for oh in 0..oh_n {
        for ow in 0..ow_n {
            if tok >= out_toks {
                break;
            }
            acc.fill(0.0);
            for dy in 0..k {
                for dx in 0..k {
                    let src = ((oh * k + dy) * grid.grid_w + (ow * k + dx)) * hidden;
                    for d in 0..hidden {
                        acc[d] += f16_to_f32(patch_fp16[src + d]);
                    }
                }
            }
            let dst = tok * hidden;
            for d in 0..hidden {
                out[dst + d] = f32_to_f16(acc[d] * scale);
            }
            tok += 1;
        }
    }
    Ok(out)
}

/// Evaluates factorized 2D `pos_embedding [posemb_size, 2, embed_dim]` at `(x, y)` coords.
pub fn lookup_factorized_posemb_fp16(
    table: &[u16],
    posemb_size: usize,
    embed_dim: usize,
    positions: &[[i32; 2]],
) -> Result<Vec<u16>> {
    let expected = posemb_size
        .checked_mul(2)
        .and_then(|n| n.checked_mul(embed_dim))
        .context("posemb overflow")?;
    if table.len() != expected {
        bail!("factorized posemb len {} != {expected}", table.len());
    }
    let mut out = vec![0u16; positions.len() * embed_dim];
    for (idx, &[x, y]) in positions.iter().enumerate() {
        if x < 0 || y < 0 {
            continue;
        }
        let xu = (x as usize).min(posemb_size.saturating_sub(1));
        let yu = (y as usize).min(posemb_size.saturating_sub(1));
        let (xo, yo, dst) = (
            xu * 2 * embed_dim,
            (yu * 2 + 1) * embed_dim,
            idx * embed_dim,
        );
        for d in 0..embed_dim {
            out[dst + d] = f32_to_f16(f16_to_f32(table[xo + d]) + f16_to_f32(table[yo + d]));
        }
    }
    Ok(out)
}

fn opt_u(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}

fn opt_i(v: &Value, k: &str) -> Option<i32> {
    v.get(k).and_then(Value::as_i64).map(|x| x as i32)
}

fn opt_f(v: &Value, k: &str) -> Option<f32> {
    v.get(k).and_then(Value::as_f64).map(|x| x as f32)
}
