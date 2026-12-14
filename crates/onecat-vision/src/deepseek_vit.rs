// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 Native Vision Geometry, ImageOps.pad Patchification,
// 2D Split-Half RoPE Tables, Channel-Major 3x3 Unfold, and Pure-SM70 GPU ViT Tower (ZERO unsafe).

use anyhow::{Result, bail};
use onecat_weights::f32_to_f16;
use serde_json::Value;

use crate::preprocess::{RgbImage, resize_rgb_bilinear};

#[path = "deepseek_vit_gpu.rs"]
mod gpu;
pub use gpu::{DeepseekV41VisionTower, DeepseekV41VisionWork};

pub const DSV41_DEFAULT_IMAGE_TOKEN_ID: i32 = 129_264;
pub const DSV41_DEFAULT_MIN_PIXELS: usize = 544 * 544; // 295,936
pub const DSV41_DEFAULT_MAX_IMAGE_TOKENS: usize = 1024;

/// DeepSeek-V4.1 Vision Transformer + 3x3 Aligner configuration parsed from `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepseekV41VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<usize>,
    pub text_hidden_size: usize,
    pub image_token_id: i32,
    pub rms_norm_eps: f32,
}

impl Default for DeepseekV41VisionConfig {
    fn default() -> Self {
        Self {
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            head_dim: 64,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10_000.0,
            downsample_ratio: 3,
            max_image_tokens: DSV41_DEFAULT_MAX_IMAGE_TOKENS,
            min_pixels: DSV41_DEFAULT_MIN_PIXELS,
            max_wh_ratio: None,
            text_hidden_size: 5120,
            image_token_id: DSV41_DEFAULT_IMAGE_TOKEN_ID,
            rms_norm_eps: 1e-6,
        }
    }
}

impl DeepseekV41VisionConfig {
    pub fn from_config_json(root: &Value) -> Option<Self> {
        let vc = root.get("vision_config")?;
        let mt = vc
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        let root_mt = root
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !mt.contains("deepseek") && !root_mt.contains("deepseek_v41") {
            return None;
        }
        let mut cfg = Self::default();
        let text = root.get("text_config").unwrap_or(root);
        let opt_u = |obj: &Value, key: &str| {
            obj.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| (v > 0).then_some(v as usize))
        };
        cfg.num_hidden_layers = opt_u(vc, "num_hidden_layers").unwrap_or(cfg.num_hidden_layers);
        cfg.hidden_size = opt_u(vc, "hidden_size").unwrap_or(cfg.hidden_size);
        cfg.num_attention_heads =
            opt_u(vc, "num_attention_heads").unwrap_or(cfg.num_attention_heads);
        cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads.max(1);
        cfg.intermediate_size = opt_u(vc, "intermediate_size").unwrap_or(cfg.intermediate_size);
        cfg.patch_size = opt_u(vc, "patch_size").unwrap_or(cfg.patch_size);
        cfg.rope_theta = vc
            .get("rope_theta")
            .and_then(Value::as_f64)
            .map_or(cfg.rope_theta, |v| v as f32);
        cfg.downsample_ratio = opt_u(vc, "downsample_ratio").unwrap_or(cfg.downsample_ratio);
        cfg.max_image_tokens = opt_u(vc, "max_image_tokens").unwrap_or(cfg.max_image_tokens);
        cfg.min_pixels = opt_u(vc, "min_pixels").unwrap_or(cfg.min_pixels);
        cfg.max_wh_ratio = opt_u(vc, "max_wh_ratio");
        cfg.text_hidden_size = opt_u(text, "hidden_size")
            .or_else(|| opt_u(root, "hidden_size"))
            .unwrap_or(cfg.text_hidden_size);
        cfg.image_token_id = root
            .get("image_token_id")
            .or_else(|| text.get("image_token_id"))
            .and_then(Value::as_i64)
            .map_or(cfg.image_token_id, |v| v as i32);
        Some(cfg)
    }
}

/// Planned ViT patch grid and LLM token span dimensions for a single DeepSeek-V4.1 image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepseekV41Grid {
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub best_height: usize,
    pub best_width: usize,
    pub num_tokens: usize,
}

#[inline]
pub const fn dsv41_num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = (height as f64) / (width.max(1) as f64);
    let cap = max_n_token.saturating_sub(2) as f64;
    let max_w_float = (cap / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token.saturating_sub(2)) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, (max_n_token.saturating_sub(3)).max(1) * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let p = patch_size as f64;
    let bh = (((height as f64) * beta / p).floor() as usize).max(1) * patch_size;
    let bw = (((width as f64) * beta / p).floor() as usize).max(1) * patch_size;
    (bh, bw)
}

/// Exact DeepSeek-V4.1 `plan_image_grid` implementation matching the checkpoint reference.
pub fn plan_deepseek_v41_grid(
    width: usize,
    height: usize,
    patch_size: usize,
    downsample_ratio: usize,
    min_pixels: usize,
    max_image_tokens: usize,
    max_wh_ratio: Option<usize>,
) -> Result<DeepseekV41Grid> {
    if width == 0 || height == 0 || patch_size == 0 || downsample_ratio == 0 || max_image_tokens < 4
    {
        bail!(
            "invalid DeepSeek-V4.1 vision grid params: {width}x{height} p={patch_size} r={downsample_ratio} max_tok={max_image_tokens}"
        );
    }
    let mut w = width;
    let mut h = height;
    if let Some(mwr) = max_wh_ratio
        && w > h.saturating_mul(mwr)
    {
        w = h.saturating_mul(mwr);
    }
    let area = w.saturating_mul(h);
    if area > 0 && area < min_pixels {
        let ratio = ((min_pixels as f64) / (area as f64)).sqrt();
        w = ((w as f64) * ratio).floor().max(1.0) as usize;
        h = ((h as f64) * ratio).floor().max(1.0) as usize;
    }
    let mut best_w = w.div_ceil(patch_size) * patch_size;
    let mut best_h = h.div_ceil(patch_size) * patch_size;
    let mut n_vit_h = best_h / patch_size;
    let mut n_vit_w = best_w / patch_size;
    let mut n_llm_h = n_vit_h.div_ceil(downsample_ratio);
    let mut n_llm_w = n_vit_w.div_ceil(downsample_ratio);
    if dsv41_num_image_tokens(n_llm_h, n_llm_w) > max_image_tokens {
        let (sh, sw) = solve_resize_ratio(h, w, patch_size, downsample_ratio, max_image_tokens);
        best_h = sh;
        best_w = sw;
        n_vit_h = best_h / patch_size;
        n_vit_w = best_w / patch_size;
        n_llm_h = n_vit_h.div_ceil(downsample_ratio);
        n_llm_w = n_vit_w.div_ceil(downsample_ratio);
    }
    let num_tokens = dsv41_num_image_tokens(n_llm_h, n_llm_w);
    Ok(DeepseekV41Grid {
        n_llm_h,
        n_llm_w,
        n_vit_h,
        n_vit_w,
        best_height: best_h,
        best_width: best_w,
        num_tokens,
    })
}

/// CPU-prepared DeepSeek-V4.1 image patches and 2D split-half RoPE tables ready for GPU ViT.
#[derive(Debug, Clone)]
pub struct DeepseekV41PreparedImage {
    pub grid: DeepseekV41Grid,
    /// `[n_vit_h * n_vit_w, 3 * patch_size * patch_size]` FP16 (raw `u16` bits), CHW patch order.
    pub patches_fp16: Vec<u16>,
    /// `[n_vit_h * n_vit_w, head_dim / 2]` FP32 cosines (`[hpos * inv_freq, wpos * inv_freq]`).
    pub cos_f32: Vec<f32>,
    /// `[n_vit_h * n_vit_w, head_dim / 2]` FP32 sines.
    pub sin_f32: Vec<f32>,
}

/// Equivalent of `PIL.ImageOps.pad(img, (target_w, target_h), color=(127, 127, 127))`.
fn pad_rgb_preserve_aspect(
    img: &RgbImage,
    target_h: usize,
    target_w: usize,
    pad_rgb: [u8; 3],
) -> Result<RgbImage> {
    if img.height == target_h && img.width == target_w {
        return Ok(img.clone());
    }
    let scale = ((target_w as f64) / (img.width.max(1) as f64))
        .min((target_h as f64) / (img.height.max(1) as f64));
    let rw = (((img.width as f64) * scale).round() as usize).clamp(1, target_w);
    let rh = (((img.height as f64) * scale).round() as usize).clamp(1, target_h);
    let resized = if rw == img.width && rh == img.height {
        img.clone()
    } else {
        resize_rgb_bilinear(img, rh, rw)?
    };
    let mut canvas = vec![0u8; target_h * target_w * 3];
    for px in canvas.as_chunks_mut::<3>().0 {
        *px = pad_rgb;
    }
    let y0 = (target_h - rh) / 2;
    let x0 = (target_w - rw) / 2;
    for y in 0..rh {
        let src_row = &resized.data[y * rw * 3..(y + 1) * rw * 3];
        let dst_off = ((y0 + y) * target_w + x0) * 3;
        canvas[dst_off..dst_off + rw * 3].copy_from_slice(src_row);
    }
    RgbImage::new(target_w, target_h, canvas)
}

#[inline]
fn round_f32_to_bf16_f32(v: f32) -> f32 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// Prepares CHW FP16 patches (BF16-quantized in `[-1, 1]`) and 2D split-half RoPE tables.
pub fn prepare_deepseek_v41_patches(
    img: &RgbImage,
    cfg: &DeepseekV41VisionConfig,
) -> Result<DeepseekV41PreparedImage> {
    let grid = plan_deepseek_v41_grid(
        img.width,
        img.height,
        cfg.patch_size,
        cfg.downsample_ratio,
        cfg.min_pixels,
        cfg.max_image_tokens,
        cfg.max_wh_ratio,
    )?;
    let p = cfg.patch_size;
    let canvas = if let Some(mwr) = cfg.max_wh_ratio
        && img.width >= mwr.saturating_mul(img.height)
    {
        resize_rgb_bilinear(img, grid.best_height, grid.best_width)?
    } else {
        pad_rgb_preserve_aspect(img, grid.best_height, grid.best_width, [127, 127, 127])?
    };

    let n_patches = grid.n_vit_h * grid.n_vit_w;
    let patch_dim = 3 * p * p;
    let mut patches_fp16 = vec![0u16; n_patches * patch_dim];
    for ph in 0..grid.n_vit_h {
        for pw in 0..grid.n_vit_w {
            let patch_base = (ph * grid.n_vit_w + pw) * patch_dim;
            for c in 0..3 {
                let c_base = patch_base + c * p * p;
                for dy in 0..p {
                    let y = ph * p + dy;
                    for dx in 0..p {
                        let x = pw * p + dx;
                        let pix = canvas.data[(y * grid.best_width + x) * 3 + c] as f32;
                        let norm = (pix / 255.0 - 0.5) / 0.5;
                        patches_fp16[c_base + dy * p + dx] =
                            f32_to_f16(round_f32_to_bf16_f32(norm));
                    }
                }
            }
        }
    }

    // 2D RoPE: `dim = head_dim / 2`, `half = dim / 2` frequencies for H and W each.
    let half_hd = cfg.head_dim / 2;
    let quarter = half_hd / 2;
    let mut inv_freq = Vec::with_capacity(quarter);
    for k in 0..quarter {
        let exp = (2.0 * (k as f64)) / (half_hd as f64);
        inv_freq.push(1.0f32 / (cfg.rope_theta as f64).powf(exp) as f32);
    }
    let mut cos_f32 = Vec::with_capacity(n_patches * half_hd);
    let mut sin_f32 = Vec::with_capacity(n_patches * half_hd);
    for hpos in 0..grid.n_vit_h {
        let hf = hpos as f32;
        for wpos in 0..grid.n_vit_w {
            let wf = wpos as f32;
            for &inv in &inv_freq {
                let ang = hf * inv;
                cos_f32.push(ang.cos());
                sin_f32.push(ang.sin());
            }
            for &inv in &inv_freq {
                let ang = wf * inv;
                cos_f32.push(ang.cos());
                sin_f32.push(ang.sin());
            }
        }
    }

    Ok(DeepseekV41PreparedImage {
        grid,
        patches_fp16,
        cos_f32,
        sin_f32,
    })
}

/// Exact DeepSeek-V4.1 3x3 aligner spatial unfold: right/bottom zero-pad `[n_h, n_w, c]` to a
/// multiple of `r`, then pack `[n_llm_h * n_llm_w, c * r * r]` in channel-major `[c, ry, rx]` order.
pub fn unfold_channel_major_fp16(
    src_fp16: &[u16],
    n_h: usize,
    n_w: usize,
    c: usize,
    r: usize,
) -> Result<Vec<u16>> {
    if src_fp16.len() != n_h * n_w * c || r == 0 {
        bail!(
            "unfold_channel_major_fp16: len {} != {}x{}x{} (r={})",
            src_fp16.len(),
            n_h,
            n_w,
            c,
            r
        );
    }
    let n_llm_h = n_h.div_ceil(r);
    let n_llm_w = n_w.div_ceil(r);
    let out_dim = c * r * r;
    let mut out = vec![0u16; n_llm_h * n_llm_w * out_dim];
    for lh in 0..n_llm_h {
        for lw in 0..n_llm_w {
            let dst_base = (lh * n_llm_w + lw) * out_dim;
            for ry in 0..r {
                let y = lh * r + ry;
                if y >= n_h {
                    continue;
                }
                for rx in 0..r {
                    let x = lw * r + rx;
                    if x >= n_w {
                        continue;
                    }
                    let src_row = &src_fp16[(y * n_w + x) * c..(y * n_w + x + 1) * c];
                    let k_off = ry * r + rx;
                    for (ch, &val) in src_row.iter().enumerate() {
                        out[dst_base + ch * (r * r) + k_off] = val;
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_grid_respects_min_pixels_and_token_cap() -> Result<()> {
        let cfg = DeepseekV41VisionConfig::default();
        // Tiny 64x64 upscaled to >= min_pixels (544*544).
        let small = plan_deepseek_v41_grid(
            64,
            64,
            cfg.patch_size,
            cfg.downsample_ratio,
            cfg.min_pixels,
            cfg.max_image_tokens,
            cfg.max_wh_ratio,
        )?;
        assert!(small.best_width * small.best_height >= cfg.min_pixels);
        assert!(small.num_tokens <= cfg.max_image_tokens);
        assert_eq!(
            small.num_tokens,
            dsv41_num_image_tokens(small.n_llm_h, small.n_llm_w)
        );

        // Huge 4096x4096 capped cleanly to <= 1024 tokens (31x31 -> 31*32+2 = 994 <= 1024).
        let big = plan_deepseek_v41_grid(
            4096,
            4096,
            cfg.patch_size,
            cfg.downsample_ratio,
            cfg.min_pixels,
            cfg.max_image_tokens,
            cfg.max_wh_ratio,
        )?;
        assert!(big.num_tokens <= cfg.max_image_tokens);
        assert_eq!((big.n_llm_h, big.n_llm_w, big.num_tokens), (31, 31, 994));

        // Extreme aspect ratios never overflow token cap.
        let wide = plan_deepseek_v41_grid(5000, 100, 14, 3, 295_936, 1024, None)?;
        assert!(wide.num_tokens <= 1024);
        let tall = plan_deepseek_v41_grid(100, 5000, 14, 3, 295_936, 1024, None)?;
        assert!(tall.num_tokens <= 1024);
        Ok(())
    }

    #[test]
    fn unfold_channel_major_pads_right_and_bottom_with_zero() -> Result<()> {
        // 2x2 grid with c=2, r=3 -> 1x1 output, padded with zeros at ry=2 or rx=2.
        let src: Vec<u16> = vec![
            10, 100, // (0,0)
            20, 200, // (0,1)
            30, 300, // (1,0)
            40, 400, // (1,1)
        ];
        let out = unfold_channel_major_fp16(&src, 2, 2, 2, 3)?;
        assert_eq!(out.len(), 18);
        // Channel 0: [10, 20, 0, 30, 40, 0, 0, 0, 0]
        assert_eq!(&out[0..9], &[10, 20, 0, 30, 40, 0, 0, 0, 0]);
        // Channel 1: [100, 200, 0, 300, 400, 0, 0, 0, 0]
        assert_eq!(&out[9..18], &[100, 200, 0, 300, 400, 0, 0, 0, 0]);
        Ok(())
    }

    #[test]
    fn pad_and_prepare_preserves_nonsquare_width_height_and_pixel_coords() -> Result<()> {
        // 600x300 non-square image: left half bright red, right half bright blue.
        let (w, h) = (600usize, 300usize);
        let mut data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                if x < w / 2 {
                    data[off] = 255;
                    data[off + 1] = 0;
                    data[off + 2] = 0;
                } else {
                    data[off] = 0;
                    data[off + 1] = 0;
                    data[off + 2] = 255;
                }
            }
        }
        let img = RgbImage::new(w, h, data)?;
        let cfg = DeepseekV41VisionConfig::default();
        let prep = prepare_deepseek_v41_patches(&img, &cfg)?;
        assert!(prep.grid.best_width > prep.grid.best_height);
        let p = cfg.patch_size;
        let patch_dim = 3 * p * p;
        // Center row, near left edge -> must be red (R == +1.0 = 0x3C00, B == -1.0 = 0xBC00).
        let mid_ph = prep.grid.n_vit_h / 2;
        let left_pw = 2;
        let right_pw = prep.grid.n_vit_w - 3;
        let left_base = (mid_ph * prep.grid.n_vit_w + left_pw) * patch_dim;
        let right_base = (mid_ph * prep.grid.n_vit_w + right_pw) * patch_dim;
        assert_eq!(prep.patches_fp16[left_base], 0x3C00); // R = +1.0
        assert_eq!(prep.patches_fp16[left_base + 2 * p * p], 0xBC00); // B = -1.0
        assert_eq!(prep.patches_fp16[right_base], 0xBC00); // R = -1.0
        assert_eq!(prep.patches_fp16[right_base + 2 * p * p], 0x3C00); // B = +1.0
        Ok(())
    }
}
