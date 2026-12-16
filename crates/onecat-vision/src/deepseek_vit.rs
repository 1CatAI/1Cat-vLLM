// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 Native Vision Geometry, ImageOps.pad Patchification,
// 2D Split-Half RoPE Tables, Channel-Major 3x3 Unfold, and Pure-SM70 GPU ViT Tower (ZERO unsafe).

use anyhow::{Context, Result, bail};
use onecat_weights::WeightSource;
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

    /// Discovers the tower configuration from checkpoint tensor shapes when `config.json` has no
    /// usable `vision_config` section (e.g. the public DeepSeek-V4.1-Flash checkpoints ship
    /// `vision.*` + `aligner.*` tensors without one).
    ///
    /// Returns `Ok(None)` when the checkpoint carries no `vision.patch_embed.proj.weight` (a
    /// text-only model). When vision tensors ARE present, every geometry field is derived from
    /// the tensor shapes and a mismatch or missing tensor is an error instead of a silent
    /// text-only fallback that only fails later on the first image request.
    pub fn from_checkpoint_shapes(
        src: &dyn WeightSource,
        root: &Value,
        expected_text_hidden: usize,
    ) -> Result<Option<Self>> {
        let patch_meta = match src.meta("vision.patch_embed.proj.weight") {
            Some(m) => m,
            None => {
                // No patch projection: a text-only model stays silent, but a checkpoint that
                // carries other vision/aligner tensors without it is a broken tower and must
                // fail here rather than silently serving text-only.
                if src
                    .tensor_names()
                    .into_iter()
                    .any(|n| n.starts_with("vision.") || n.starts_with("aligner."))
                {
                    bail!(
                        "checkpoint carries vision.*/aligner.* tensors but no \
                         vision.patch_embed.proj.weight; the DeepSeek-V4.1 vision tower is \
                         incomplete and cannot be loaded"
                    );
                }
                return Ok(None);
            }
        };
        let patch_shape = patch_meta.shape.as_slice();
        let (hidden_size, patch_size) = match patch_shape {
            [dim, c, p, q] if *c == 3 && p == q => (*dim, *p),
            [dim, flat] => {
                let patch = ((flat / 3) as f64).sqrt();
                if flat % 3 != 0 || patch.fract() != 0.0 {
                    bail!(
                        "vision.patch_embed.proj.weight shape {patch_shape:?} is neither \
                         [dim, 3, p, p] nor [dim, 3*patch*patch]"
                    );
                }
                (*dim, patch as usize)
            }
            _ => bail!("vision.patch_embed.proj.weight shape {patch_shape:?} is not 2D/4D"),
        };
        if hidden_size == 0 || patch_size == 0 {
            bail!("degenerate vision patch geometry {patch_shape:?}");
        }

        let shape_of = |name: &str| -> Result<Vec<usize>> {
            let meta = src
                .meta(name)
                .with_context(|| format!("missing DeepSeek-V4.1 vision tensor '{name}'"))?;
            Ok(meta.shape.clone())
        };
        // Depth comes from the highest block index present, and the index set must cover
        // 0..=max contiguously with a norm1 in every block: counting norm1 tensors alone
        // would let an orphaned higher-index block (present, minus its norm1) silently
        // truncate the tower instead of failing the load.
        let block_index = |n: &str| -> Option<usize> {
            n.strip_prefix("vision.blocks.")?
                .split('.')
                .next()?
                .parse()
                .ok()
        };
        let mut block_ids = std::collections::BTreeSet::new();
        let mut norm1_ids = std::collections::BTreeSet::new();
        for n in src.tensor_names() {
            if let Some(i) = block_index(n) {
                block_ids.insert(i);
                if n.ends_with(".norm1.weight") {
                    norm1_ids.insert(i);
                }
            }
        }
        let Some(&max_block) = block_ids.last() else {
            bail!("checkpoint has vision.patch_embed but no vision.blocks.<i> tensors");
        };
        let num_hidden_layers = max_block + 1;
        let contiguous: std::collections::BTreeSet<usize> = (0..num_hidden_layers).collect();
        let gaps: Vec<usize> = contiguous.difference(&block_ids).copied().collect();
        if !gaps.is_empty() {
            bail!(
                "vision.blocks indices must cover 0..={max_block} contiguously; blocks {gaps:?} \
                 are missing while higher-index blocks exist"
            );
        }
        let no_norm1: Vec<usize> = contiguous.difference(&norm1_ids).copied().collect();
        if !no_norm1.is_empty() {
            bail!(
                "vision.blocks {no_norm1:?} have tensors but no norm1.weight; the tower is \
                 incomplete"
            );
        }

        // The aligner projects downsampled patches straight into the text hidden size.
        let align_w1 = shape_of("aligner.w1.weight")?;
        if align_w1.len() != 2 || align_w1[0] != expected_text_hidden {
            bail!(
                "aligner.w1.weight shape {align_w1:?} does not output the text hidden size \
                 {expected_text_hidden}"
            );
        }
        let align_in = align_w1[1];
        let ratio_sq = align_in / hidden_size;
        let ratio = (ratio_sq as f64).sqrt();
        if ratio.fract() != 0.0 || ratio < 1.0 || align_in % hidden_size != 0 {
            bail!(
                "aligner input {align_in} is not hidden_size {hidden_size} times a square \
                 downsample ratio"
            );
        }

        // DeepSeek-V4.1 ViT uses 64-dim heads (1024/16 by default). The 2D RoPE kernel indexes
        // `head_dim/2` values per token, so only head counts yielding a multiple-of-four
        // head_dim are safe; geometries without one are rejected instead of risking an
        // out-of-bounds read past the rope tables.
        let num_attention_heads = if hidden_size % 64 == 0 {
            hidden_size / 64
        } else {
            match [16usize, 8, 4, 2, 1]
                .into_iter()
                .find(|&h| hidden_size % h == 0 && (hidden_size / h) % 4 == 0)
            {
                Some(h) => h,
                None => bail!(
                    "hidden_size {hidden_size} admits no head count with a multiple-of-four \
                     head_dim (required by the 2D RoPE tables)"
                ),
            }
        };

        // Validate EVERY discovered tensor against the inferred geometry before anything is
        // uploaded: a malformed tower must be rejected here, not surface later as an
        // out-of-bounds device read sized to the inferred hidden width.
        // Rank-check before indexing: safetensors permits scalar shapes, and `[0]` on an empty
        // shape would panic (zero-panic bound). The per-tensor loop re-validates the width.
        let mlp_w1 = shape_of("vision.blocks.0.mlp.w1.weight")?;
        if mlp_w1.len() != 2 || mlp_w1[0] < 2 || mlp_w1[0] % 2 != 0 {
            bail!(
                "vision.blocks.0.mlp.w1.weight shape {mlp_w1:?} is not a 2D [2*intermediate, \
                 hidden] matrix with a positive even intermediate width"
            );
        }
        let inter = mlp_w1[0] / 2;
        for i in 0..num_hidden_layers {
            let bp = format!("vision.blocks.{i}");
            for (suffix, expected) in [
                ("norm1.weight", vec![hidden_size]),
                ("norm2.weight", vec![hidden_size]),
                ("attn.wqkv.weight", vec![3 * hidden_size, hidden_size]),
                ("attn.wqkv.bias", vec![3 * hidden_size]),
                ("attn.wo.weight", vec![hidden_size, hidden_size]),
                ("attn.wo.bias", vec![hidden_size]),
                ("mlp.w1.weight", vec![2 * inter, hidden_size]),
                ("mlp.w2.weight", vec![hidden_size, inter]),
            ] {
                let name = format!("{bp}.{suffix}");
                let shape = shape_of(&name)?;
                if shape != expected {
                    bail!(
                        "{name} shape {shape:?} != {expected:?} inferred from the checkpoint's \
                         vision geometry (hidden_size {hidden_size}, intermediate {inter})"
                    );
                }
            }
        }
        for (name, expected) in [
            ("vision.norm.weight", vec![hidden_size]),
            ("vision.patch_embed.proj.bias", vec![hidden_size]),
            ("aligner.w1.bias", vec![expected_text_hidden]),
            (
                "aligner.w2.weight",
                vec![expected_text_hidden, expected_text_hidden],
            ),
            ("aligner.w2.bias", vec![expected_text_hidden]),
            ("image_start", vec![expected_text_hidden]),
            ("image_end", vec![expected_text_hidden]),
            ("image_newline", vec![expected_text_hidden]),
        ] {
            let shape = shape_of(name)?;
            if shape != expected {
                bail!(
                    "{name} shape {shape:?} != {expected:?} for the discovered DeepSeek-V4.1 \
                     vision tower (hidden_size {hidden_size}, text hidden \
                     {expected_text_hidden})"
                );
            }
        }

        let text = root.get("text_config").unwrap_or(root);
        let image_token_id = root
            .get("image_token_id")
            .or_else(|| text.get("image_token_id"))
            .and_then(Value::as_i64)
            .map_or(Self::default().image_token_id, |v| v as i32);
        let cfg = Self {
            num_hidden_layers,
            hidden_size,
            num_attention_heads,
            head_dim: hidden_size / num_attention_heads.max(1),
            intermediate_size: inter,
            patch_size,
            downsample_ratio: ratio as usize,
            text_hidden_size: expected_text_hidden,
            image_token_id,
            ..Self::default()
        };
        Ok(Some(cfg))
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
#[path = "deepseek_vit_tests.rs"]
mod tests;
