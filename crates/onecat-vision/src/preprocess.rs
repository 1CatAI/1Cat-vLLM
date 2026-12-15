// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust Vision Preprocessing: Dynamic Smart-Resize Grid,
// Bilinear RGB Resizer, 2D RoPE Frequency Tables & Patch Packer.

use anyhow::{Context, Result, bail};

use crate::preprocess_decode::validate_image_dims;
pub use crate::preprocess_decode::{
    MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, decode_base64_data_url, decode_image_bytes,
    decode_image_data_url, decode_ppm, decode_raw_rgb, fnv1a_64_bytes, fnv1a_64_image,
};
pub use crate::preprocess_video::{
    MediaStepItem, pack_rgb_video_slice, prepare_media_step_batch, prepare_video_batch,
};

/// Raw interleaved 8-bit RGB image (`[height, width, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("RgbImage dimensions must be non-zero (got {width}x{height})");
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .context("RgbImage byte size overflow")?;
        if data.len() != expected {
            bail!(
                "RgbImage len {} != {}x{}x3 ({expected})",
                data.len(),
                width,
                height
            );
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn solid(width: usize, height: usize, rgb: [u8; 3]) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("RgbImage dimensions must be non-zero (got {width}x{height})");
        }
        let pixels = width.checked_mul(height).context("pixel count overflow")?;
        let mut data = Vec::with_capacity(pixels * 3);
        for _ in 0..pixels {
            data.extend_from_slice(&rgb);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn pixel_count(&self) -> usize {
        self.width * self.height
    }
}

/// Target resized dimensions and ViT patch grid geometry for one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizedGrid {
    pub height: usize,
    pub width: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl ResizedGrid {
    #[inline]
    pub fn num_patches(self) -> usize {
        self.grid_h * self.grid_w
    }

    #[inline]
    pub fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }
}

/// Dynamic-resolution smart resize matching Qwen2.5/3/4-VL & DeepSeek-VL ViTs.
pub fn smart_resize_grid(
    h: usize,
    w: usize,
    patch_size: usize,
    merge_size: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<ResizedGrid> {
    if h == 0 || w == 0 || patch_size == 0 || merge_size == 0 {
        bail!("smart_resize_grid: dims, patch_size, merge_size must be > 0");
    }
    if min_pixels == 0 || max_pixels < min_pixels {
        bail!("smart_resize_grid: invalid pixel bounds [{min_pixels}, {max_pixels}]");
    }
    let aspect = (h.max(w) as f64) / (h.min(w) as f64);
    if aspect > 200.0 {
        bail!("smart_resize_grid: aspect ratio {aspect:.1} exceeds 200:1 limit");
    }

    let factor = patch_size
        .checked_mul(merge_size)
        .context("factor overflow")?;
    let (f, hf, wf) = (factor as f64, h as f64, w as f64);
    let mut h_bar = ((hf / f).round() as usize).max(1) * factor;
    let mut w_bar = ((wf / f).round() as usize).max(1) * factor;

    let area = (h_bar as u128) * (w_bar as u128);
    if area > max_pixels as u128 {
        let beta = ((hf * wf) / (max_pixels as f64)).sqrt();
        h_bar = (((hf / beta) / f).floor() as usize).max(1) * factor;
        w_bar = (((wf / beta) / f).floor() as usize).max(1) * factor;
    } else if area < min_pixels as u128 {
        let beta = ((min_pixels as f64) / (hf * wf)).sqrt();
        h_bar = (((hf * beta) / f).ceil() as usize).max(1) * factor;
        w_bar = (((wf * beta) / f).ceil() as usize).max(1) * factor;
    }

    validate_image_dims(w_bar, h_bar)?;

    Ok(ResizedGrid {
        height: h_bar,
        width: w_bar,
        grid_h: h_bar / patch_size,
        grid_w: w_bar / patch_size,
        merged_h: h_bar / factor,
        merged_w: w_bar / factor,
    })
}

/// Bilinear resize on raw interleaved RGB buffers `[H, W, 3]` with pixel-center alignment.
pub fn resize_rgb_bilinear(src: &RgbImage, dst_h: usize, dst_w: usize) -> Result<RgbImage> {
    validate_image_dims(dst_w, dst_h)?;
    if src.height == dst_h && src.width == dst_w {
        return Ok(src.clone());
    }

    let (src_h, src_w) = (src.height, src.width);
    let scale_y = (src_h as f64) / (dst_h as f64);
    let scale_x = (src_w as f64) / (dst_w as f64);
    let (max_y, max_x) = ((src_h - 1) as f64, (src_w - 1) as f64);

    let x_map: Vec<(usize, usize, f64)> = (0..dst_w)
        .map(|dx| {
            let sx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            (x0, (x0 + 1).min(src_w - 1), sx - (x0 as f64))
        })
        .collect();

    let mut dst = vec![0u8; dst_h * dst_w * 3];
    for dy in 0..dst_h {
        let sy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let (wy, wy0) = (sy - (y0 as f64), 1.0 - (sy - (y0 as f64)));
        let (row0, row1, dst_row) = (y0 * src_w * 3, y1 * src_w * 3, dy * dst_w * 3);

        for (dx, &(x0, x1, wx)) in x_map.iter().enumerate() {
            let wx0 = 1.0 - wx;
            let (p00, p01) = (row0 + x0 * 3, row0 + x1 * 3);
            let (p10, p11) = (row1 + x0 * 3, row1 + x1 * 3);
            let out = dst_row + dx * 3;
            for c in 0..3 {
                let top = (src.data[p00 + c] as f64) * wx0 + (src.data[p01 + c] as f64) * wx;
                let bot = (src.data[p10 + c] as f64) * wx0 + (src.data[p11 + c] as f64) * wx;
                dst[out + c] = (top * wy0 + bot * wy).clamp(0.0, 255.0).round() as u8;
            }
        }
    }
    Ok(RgbImage {
        width: dst_w,
        height: dst_h,
        data: dst,
    })
}

/// Precomputed FP32 2D RoPE frequency tables and cumulative sequence boundaries.
#[derive(Debug, Clone)]
pub struct Rope2DTables {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub cu_seqlens: Vec<i32>,
    pub total_tokens: usize,
    pub half_dim: usize,
}

/// Builds exact FP64-evaluated 2D `(h_idx, w_idx)` RoPE `(cos, sin)` tables `[total_tokens, D/2]`
/// for an arbitrary multi-image list of `(grid_h, grid_w)`.
pub fn build_rope_2d_tables(
    grids: &[(usize, usize)],
    head_dim: usize,
    merge_size: usize,
    rope_theta: f64,
    merge_grouped: bool,
) -> Result<Rope2DTables> {
    if head_dim < 4
        || !head_dim.is_multiple_of(4)
        || merge_size == 0
        || !(rope_theta > 0.0 && rope_theta.is_finite())
    {
        bail!(
            "build_rope_2d_tables: invalid head_dim={head_dim}, merge_size={merge_size}, theta={rope_theta}"
        );
    }
    let half_dim = head_dim / 2;
    let quarter_dim = half_dim / 2;
    let inv_freq: Vec<f64> = (0..quarter_dim)
        .map(|j| 1.0 / rope_theta.powf((2 * j) as f64 / (half_dim as f64)))
        .collect();

    let mut cu_seqlens = Vec::with_capacity(grids.len() + 1);
    cu_seqlens.push(0i32);
    let mut total_tokens: usize = 0;
    for &(gh, gw) in grids {
        if merge_grouped && (gh % merge_size != 0 || gw % merge_size != 0) {
            bail!("build_rope_2d_tables: grid {gh}x{gw} not divisible by merge_size {merge_size}");
        }
        let n = gh.checked_mul(gw).context("grid token count overflow")?;
        total_tokens = total_tokens
            .checked_add(n)
            .context("total_tokens overflow")?;
        cu_seqlens.push(i32::try_from(total_tokens).context("total_tokens exceeds i32")?);
    }

    let mut cos = Vec::with_capacity(total_tokens * half_dim);
    let mut sin = Vec::with_capacity(total_tokens * half_dim);
    let push_coord = |h_idx: usize, w_idx: usize, cos: &mut Vec<f32>, sin: &mut Vec<f32>| {
        for &freq in &inv_freq {
            let (s, c) = ((h_idx as f64) * freq).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
        for &freq in &inv_freq {
            let (s, c) = ((w_idx as f64) * freq).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    };

    for &(gh, gw) in grids {
        if merge_grouped {
            for bh in 0..(gh / merge_size) {
                for bw in 0..(gw / merge_size) {
                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            push_coord(
                                bh * merge_size + mh,
                                bw * merge_size + mw,
                                &mut cos,
                                &mut sin,
                            );
                        }
                    }
                }
            }
        } else {
            for h_idx in 0..gh {
                for w_idx in 0..gw {
                    push_coord(h_idx, w_idx, &mut cos, &mut sin);
                }
            }
        }
    }
    Ok(Rope2DTables {
        cos,
        sin,
        cu_seqlens,
        total_tokens,
        half_dim,
    })
}

/// Extracts uint8 RGB patches from one resized image and appends them to `out`.
pub fn pack_rgb_patches(
    img: &RgbImage,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    merge_grouped: bool,
    out: &mut Vec<u8>,
) -> Result<(usize, usize)> {
    if patch_size == 0 || temporal_patch_size == 0 || merge_size == 0 {
        bail!("pack_rgb_patches: patch_size, temporal_patch_size, merge_size must be > 0");
    }
    if !img.height.is_multiple_of(patch_size) || !img.width.is_multiple_of(patch_size) {
        bail!(
            "pack_rgb_patches: image {}x{} not divisible by patch_size {patch_size}",
            img.height,
            img.width
        );
    }
    let (gh, gw) = (img.height / patch_size, img.width / patch_size);
    if gh % merge_size != 0 || gw % merge_size != 0 {
        bail!("pack_rgb_patches: grid {gh}x{gw} not divisible by merge_size {merge_size}");
    }

    out.reserve(gh * gw * temporal_patch_size * patch_size * patch_size * 3);
    let emit_patch = |py: usize, px: usize, out: &mut Vec<u8>| {
        let (y0, x0) = (py * patch_size, px * patch_size);
        for _ in 0..temporal_patch_size {
            for dy in 0..patch_size {
                let row_off = ((y0 + dy) * img.width + x0) * 3;
                out.extend_from_slice(&img.data[row_off..row_off + patch_size * 3]);
            }
        }
    };

    if merge_grouped {
        for bh in 0..(gh / merge_size) {
            for bw in 0..(gw / merge_size) {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        emit_patch(bh * merge_size + mh, bw * merge_size + mw, out);
                    }
                }
            }
        }
    } else {
        for py in 0..gh {
            for px in 0..gw {
                emit_patch(py, px, out);
            }
        }
    }
    Ok((gh, gw))
}

/// Preprocessing hyperparameters matching a `VisionTowerConfig`.
#[derive(Debug, Clone, Copy)]
pub struct PreprocessConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub merge_grouped: bool,
}

impl PreprocessConfig {
    /// Returns a copy with optional request-level `min_pixels` / `max_pixels` bounds applied.
    pub fn with_pixel_bounds(
        mut self,
        min_pixels: Option<usize>,
        max_pixels: Option<usize>,
    ) -> Result<Self> {
        let factor = self
            .patch_size
            .checked_mul(self.merge_size)
            .context("factor overflow")?;
        let floor_px = factor.checked_mul(factor).context("floor_px overflow")?;
        let ceil_px = self
            .max_pixels
            .max(16_777_216)
            .min(MAX_IMAGE_PIXELS as usize);
        if let (Some(lo), Some(hi)) = (min_pixels, max_pixels)
            && lo > hi
        {
            bail!("min_pixels ({lo}) must be <= max_pixels ({hi})");
        }
        if let Some(lo) = min_pixels {
            if lo < floor_px {
                bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
            }
            self.min_pixels = lo.min(ceil_px);
        }
        if let Some(hi) = max_pixels {
            self.max_pixels = hi.min(ceil_px);
        }
        if self.min_pixels > self.max_pixels {
            bail!(
                "min_pixels ({}) must be <= max_pixels ({})",
                self.min_pixels,
                self.max_pixels
            );
        }
        Ok(self)
    }
}

/// Host-packed multi-image batch ready for single-launch GPU `VisionTower` execution.
#[derive(Debug, Clone)]
pub struct PreparedVisionBatch {
    pub packed_rgb_u8: Vec<u8>,
    pub cu_seqlens: Vec<i32>,
    pub grid_hw: Vec<i32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub num_images: usize,
    pub total_patches: usize,
    pub total_merged_tokens: usize,
    pub patch_dim: usize,
    pub merge_grouped: bool,
}

/// Preprocesses an arbitrary list of RGB images into one contiguous multi-image GPU batch.
pub fn prepare_vision_batch(
    images: &[RgbImage],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    let patch_dim = cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * 3;
    let m2 = cfg.merge_size * cfg.merge_size;
    if m2 == 0 || patch_dim == 0 {
        bail!("prepare_vision_batch: invalid PreprocessConfig");
    }

    let mut packed_rgb_u8 = Vec::new();
    let mut grids = Vec::with_capacity(images.len());
    let mut grid_hw = Vec::with_capacity(images.len() * 2);

    for img in images {
        let g = smart_resize_grid(
            img.height,
            img.width,
            cfg.patch_size,
            cfg.merge_size,
            cfg.min_pixels,
            cfg.max_pixels,
        )?;
        let resized = resize_rgb_bilinear(img, g.height, g.width)?;
        let (gh, gw) = pack_rgb_patches(
            &resized,
            cfg.patch_size,
            cfg.temporal_patch_size,
            cfg.merge_size,
            cfg.merge_grouped,
            &mut packed_rgb_u8,
        )?;
        grids.push((gh, gw));
        grid_hw.push(i32::try_from(gh).context("grid_h exceeds i32")?);
        grid_hw.push(i32::try_from(gw).context("grid_w exceeds i32")?);
    }

    let rope = build_rope_2d_tables(
        &grids,
        cfg.head_dim,
        cfg.merge_size,
        cfg.rope_theta,
        cfg.merge_grouped,
    )?;
    Ok(PreparedVisionBatch {
        packed_rgb_u8,
        cu_seqlens: rope.cu_seqlens,
        grid_hw,
        rope_cos: rope.cos,
        rope_sin: rope.sin,
        num_images: images.len(),
        total_patches: rope.total_tokens,
        total_merged_tokens: rope.total_tokens / m2,
        patch_dim,
        merge_grouped: cfg.merge_grouped,
    })
}

/// Packs pre-resized (or raw) images paired with their expected merged token counts into one
/// contiguous GPU batch, avoiding redundant host resizes when already aligned to `patch*merge`.
pub fn prepare_step_vision_batch(
    images: &[(&RgbImage, usize)],
    cfg: &PreprocessConfig,
) -> Result<PreparedVisionBatch> {
    let patch_dim = cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * 3;
    let m2 = cfg.merge_size * cfg.merge_size;
    let factor = cfg
        .patch_size
        .checked_mul(cfg.merge_size)
        .context("factor overflow")?;
    if m2 == 0 || patch_dim == 0 || factor == 0 {
        bail!("prepare_step_vision_batch: invalid PreprocessConfig");
    }

    let mut packed_rgb_u8 = Vec::new();
    let mut grids = Vec::with_capacity(images.len());
    let mut grid_hw = Vec::with_capacity(images.len() * 2);

    for &(img, expected_merged) in images {
        let already_exact = img.height % factor == 0
            && img.width % factor == 0
            && (img.height / factor) * (img.width / factor) == expected_merged;
        let (gh, gw) = if already_exact {
            pack_rgb_patches(
                img,
                cfg.patch_size,
                cfg.temporal_patch_size,
                cfg.merge_size,
                cfg.merge_grouped,
                &mut packed_rgb_u8,
            )?
        } else {
            let g = smart_resize_grid(
                img.height,
                img.width,
                cfg.patch_size,
                cfg.merge_size,
                cfg.min_pixels,
                cfg.max_pixels,
            )?;
            if expected_merged > 0 && g.num_merged_tokens() != expected_merged {
                bail!(
                    "vision image {}x{} resized to {} merged tokens, expected {}",
                    img.width,
                    img.height,
                    g.num_merged_tokens(),
                    expected_merged
                );
            }
            let resized = resize_rgb_bilinear(img, g.height, g.width)?;
            pack_rgb_patches(
                &resized,
                cfg.patch_size,
                cfg.temporal_patch_size,
                cfg.merge_size,
                cfg.merge_grouped,
                &mut packed_rgb_u8,
            )?
        };
        grids.push((gh, gw));
        grid_hw.push(i32::try_from(gh).context("grid_h exceeds i32")?);
        grid_hw.push(i32::try_from(gw).context("grid_w exceeds i32")?);
    }

    let rope = build_rope_2d_tables(
        &grids,
        cfg.head_dim,
        cfg.merge_size,
        cfg.rope_theta,
        cfg.merge_grouped,
    )?;
    Ok(PreparedVisionBatch {
        packed_rgb_u8,
        cu_seqlens: rope.cu_seqlens,
        grid_hw,
        rope_cos: rope.cos,
        rope_sin: rope.sin,
        num_images: images.len(),
        total_patches: rope.total_tokens,
        total_merged_tokens: rope.total_tokens / m2,
        patch_dim,
        merge_grouped: cfg.merge_grouped,
    })
}

#[cfg(test)]
#[path = "preprocess_tests.rs"]
mod tests;
