// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pixtral / Mistral 5 Vision Geometry, Bicubic Resize & 2D RoPE Helpers.
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Context, Result, bail};

use crate::preprocess::RgbImage;

/// Canonical Mistral 5 Tekken multimodal special token IDs (`tekken.json` v15).
pub const PIXTRAL_DEFAULT_IMAGE_TOKEN_ID: i32 = 10;
pub const PIXTRAL_DEFAULT_IMAGE_BREAK_TOKEN_ID: i32 = 12;
pub const PIXTRAL_DEFAULT_IMAGE_END_TOKEN_ID: i32 = 13;
pub const PIXTRAL_DEFAULT_PATCH_SIZE: usize = 14;
pub const PIXTRAL_DEFAULT_MERGE_SIZE: usize = 2;
pub const PIXTRAL_DEFAULT_MAX_IMAGE_EDGE: usize = 1540;
pub const PIXTRAL_DEFAULT_ROPE_THETA: f64 = 10_000.0;
pub const PIXTRAL_DEFAULT_NORM_EPS: f32 = 1e-5;
pub const PIXTRAL_CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const PIXTRAL_CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Configuration for loading and running `PixtralVisionTower`.
#[derive(Debug, Clone, Copy)]
pub struct PixtralVisionConfig {
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub max_image_edge: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
}

impl Default for PixtralVisionConfig {
    fn default() -> Self {
        Self {
            num_attention_heads: 16,
            patch_size: PIXTRAL_DEFAULT_PATCH_SIZE,
            merge_size: PIXTRAL_DEFAULT_MERGE_SIZE,
            max_image_edge: PIXTRAL_DEFAULT_MAX_IMAGE_EDGE,
            rope_theta: PIXTRAL_DEFAULT_ROPE_THETA,
            norm_eps: PIXTRAL_DEFAULT_NORM_EPS,
        }
    }
}

/// Planned resized Pixtral image geometry aligned to `patch_size * merge_size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixtralGrid {
    pub width: usize,
    pub height: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl PixtralGrid {
    /// Number of `[IMG]` visual patch embeddings emitted by the spatial merger.
    #[inline]
    pub fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }

    /// Total prompt tokens including `[IMG_BREAK]` after each row and `[IMG_END]` on the last row.
    #[inline]
    pub fn num_prompt_tokens(self) -> usize {
        self.merged_h * (self.merged_w + 1)
    }
}

/// Computes exact Pixtral / Mistral 5 resized dimensions matching `PixtralImageProcessor`:
/// scales longest edge down to `max_edge` (floor) preserving aspect ratio, then rounds up
/// to a multiple of `patch_size * merge_size`. Respects optional `max_pixels_override`.
pub fn plan_pixtral_grid(
    orig_h: usize,
    orig_w: usize,
    patch_size: usize,
    merge_size: usize,
    max_edge: usize,
    max_pixels_override: Option<usize>,
) -> Result<PixtralGrid> {
    if orig_h == 0 || orig_w == 0 {
        bail!("Pixtral image dimensions must be positive (got {orig_h}x{orig_w})");
    }
    let ps = patch_size.max(1);
    let ms = merge_size.max(1);
    let multiple = ps * ms;
    let edge = max_edge.max(multiple);

    let ratio = (orig_h as f64 / edge as f64).max(orig_w as f64 / edge as f64);
    let (h, w) = if ratio > 1.0 {
        (
            (orig_h as f64 / ratio).floor().max(1.0) as usize,
            (orig_w as f64 / ratio).floor().max(1.0) as usize,
        )
    } else {
        (orig_h, orig_w)
    };
    let mut merged_h = h.div_ceil(multiple).max(1);
    let mut merged_w = w.div_ceil(multiple).max(1);

    if let Some(cap_px) = max_pixels_override
        && cap_px > 0
    {
        let cell_px = multiple * multiple;
        let max_cells = (cap_px / cell_px).max(1);
        if merged_h.saturating_mul(merged_w) > max_cells {
            let scale = (max_cells as f64 / (merged_h * merged_w) as f64).sqrt();
            merged_h = ((merged_h as f64) * scale).floor().max(1.0) as usize;
            merged_w = ((merged_w as f64) * scale).floor().max(1.0) as usize;
            while merged_h.saturating_mul(merged_w) > max_cells && (merged_h > 1 || merged_w > 1) {
                if merged_h >= merged_w && merged_h > 1 {
                    merged_h -= 1;
                } else if merged_w > 1 {
                    merged_w -= 1;
                }
            }
        }
    }

    Ok(PixtralGrid {
        width: merged_w * multiple,
        height: merged_h * multiple,
        grid_h: merged_h * ms,
        grid_w: merged_w * ms,
        merged_h,
        merged_w,
    })
}

/// Resizes an `RgbImage` with bicubic (Catmull-Rom) interpolation matching PIL/Pixtral.
pub fn resize_rgb_bicubic(img: &RgbImage, target_h: usize, target_w: usize) -> Result<RgbImage> {
    if target_h == 0 || target_w == 0 {
        bail!("resize_rgb_bicubic: target dims must be positive");
    }
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let src = image::RgbImage::from_raw(img.width as u32, img.height as u32, img.data.clone())
        .context("resize_rgb_bicubic: invalid RGB buffer length")?;
    let resized = image::imageops::resize(
        &src,
        target_w as u32,
        target_h as u32,
        image::imageops::FilterType::CatmullRom,
    );
    RgbImage::new(target_w, target_h, resized.into_raw())
}

/// Builds Pixtral 2D RoPE `(cos, sin)` tables `[total_patches, head_dim / 2]` matching
/// `precompute_freqs_cis_2d` (`freqs_h = outer(h, freqs[0::2])`, `freqs_w = outer(w, freqs[1::2])`).
pub fn build_pixtral_rope_2d(
    grids_hw: &[(usize, usize)],
    head_dim: usize,
    theta: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if head_dim == 0 || !head_dim.is_multiple_of(4) {
        bail!("Pixtral 2D RoPE requires head_dim divisible by 4 (got {head_dim})");
    }
    let half_dim = head_dim / 2;
    let quarter = half_dim / 2;
    let inv_freqs: Vec<f64> = (0..half_dim)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / head_dim as f64))
        .collect();

    let total_patches: usize = grids_hw.iter().map(|&(h, w)| h * w).sum();
    let mut cos = Vec::with_capacity(total_patches * half_dim);
    let mut sin = Vec::with_capacity(total_patches * half_dim);
    for &(gh, gw) in grids_hw {
        for r in 0..gh {
            let rf = r as f64;
            for c in 0..gw {
                let cf = c as f64;
                for j in 0..quarter {
                    let ang = rf * inv_freqs[2 * j];
                    cos.push(ang.cos() as f32);
                    sin.push(ang.sin() as f32);
                }
                for j in 0..quarter {
                    let ang = cf * inv_freqs[2 * j + 1];
                    cos.push(ang.cos() as f32);
                    sin.push(ang.sin() as f32);
                }
            }
        }
    }
    Ok((cos, sin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixtral_grid_alignment_and_longest_edge() {
        let g = plan_pixtral_grid(2000, 1000, 14, 2, 1540, None).unwrap();
        assert_eq!(g.height, 1540);
        assert_eq!(g.width, 784);
        assert_eq!(g.merged_h, 55);
        assert_eq!(g.merged_w, 28);
        assert_eq!(g.num_merged_tokens(), 55 * 28);
        assert_eq!(g.num_prompt_tokens(), 55 * 29);

        let small = plan_pixtral_grid(10, 10, 14, 2, 1540, None).unwrap();
        assert_eq!((small.height, small.width), (28, 28));
        assert_eq!(small.num_merged_tokens(), 1);
        assert_eq!(small.num_prompt_tokens(), 2);
    }

    #[test]
    fn pixtral_rope_2d_exact_even_odd_freq_split() {
        let (cos, sin) = build_pixtral_rope_2d(&[(2, 3)], 128, 10_000.0).unwrap();
        assert_eq!(cos.len(), 6 * 64);
        assert_eq!(sin.len(), 6 * 64);
        for i in 0..64 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }
        let base = 3 * 64;
        assert!((cos[base] - 1.0f64.cos() as f32).abs() < 1e-6);
        assert!((sin[base] - 1.0f64.sin() as f32).abs() < 1e-6);
        assert!((cos[base + 32] - 1.0).abs() < 1e-6);
        assert!(sin[base + 32].abs() < 1e-6);
    }
}
