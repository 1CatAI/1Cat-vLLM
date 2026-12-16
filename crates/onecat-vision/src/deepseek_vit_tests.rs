// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for DeepSeek-V4.1 vision geometry, patchification,
// checkpoint-shape tower discovery and malformed-tower rejection.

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

/// In-memory metadata-only `WeightSource`: discovery reads shapes, never payload bytes.
struct MetaSource {
    metas: std::collections::HashMap<String, onecat_weights::SourceTensorMeta>,
}

impl MetaSource {
    fn new() -> Self {
        Self {
            metas: std::collections::HashMap::new(),
        }
    }

    fn with(mut self, name: &str, shape: Vec<usize>) -> Self {
        let elems: usize = shape.iter().product();
        self.metas.insert(
            name.to_string(),
            onecat_weights::SourceTensorMeta {
                name: name.to_string(),
                dtype: onecat_weights::SourceDtype::Bf16,
                shape,
                byte_len: elems * 2,
            },
        );
        self
    }

    fn without(mut self, name: &str) -> Self {
        self.metas.remove(name);
        self
    }

    fn with_override(self, name: &str, shape: Vec<usize>) -> Self {
        self.without(name).with(name, shape)
    }
}

impl WeightSource for MetaSource {
    fn format(&self) -> onecat_weights::SourceFormat {
        onecat_weights::SourceFormat::Safetensors
    }
    fn tensor_names(&self) -> Vec<&str> {
        self.metas.keys().map(String::as_str).collect()
    }
    fn meta(&self, name: &str) -> Option<&onecat_weights::SourceTensorMeta> {
        self.metas.get(name)
    }
    fn read_tensor_bytes(&self, _name: &str, _dst: &mut [u8]) -> Result<()> {
        bail!("discovery reads shapes only")
    }
    fn read_row_slice(&self, _n: &str, _r: usize, _c: usize) -> Result<Vec<u8>> {
        bail!("unused")
    }
    fn read_col_slice(&self, _n: &str, _c: usize, _k: usize) -> Result<Vec<u8>> {
        bail!("unused")
    }
}

/// Public DeepSeek-V4.1-Flash tower layout scaled down to `blocks` layers (1024-dim ViT,
/// 14x14 patches, 3x3 aligner into text hidden 5120). Includes every tensor (and shape)
/// the loader and the discovery validator expect.
fn flash_vision_shapes(blocks: usize) -> MetaSource {
    let mut src = MetaSource::new()
        .with("vision.patch_embed.proj.weight", vec![1024, 3, 14, 14])
        .with("vision.patch_embed.proj.bias", vec![1024])
        .with("vision.norm.weight", vec![1024])
        .with("vision.blocks.0.norm1.weight", vec![1024])
        .with("vision.blocks.0.norm2.weight", vec![1024])
        .with("vision.blocks.0.attn.wqkv.weight", vec![3 * 1024, 1024])
        .with("vision.blocks.0.attn.wqkv.bias", vec![3 * 1024])
        .with("vision.blocks.0.attn.wo.weight", vec![1024, 1024])
        .with("vision.blocks.0.attn.wo.bias", vec![1024])
        .with("vision.blocks.0.mlp.w1.weight", vec![2 * 2816, 1024])
        .with("vision.blocks.0.mlp.w2.weight", vec![1024, 2816])
        .with("aligner.w1.weight", vec![5120, 1024 * 9])
        .with("aligner.w1.bias", vec![5120])
        .with("aligner.w2.weight", vec![5120, 5120])
        .with("aligner.w2.bias", vec![5120])
        .with("image_start", vec![5120])
        .with("image_end", vec![5120])
        .with("image_newline", vec![5120]);
    for i in 1..blocks {
        src = src
            .with(&format!("vision.blocks.{i}.norm1.weight"), vec![1024])
            .with(&format!("vision.blocks.{i}.norm2.weight"), vec![1024])
            .with(
                &format!("vision.blocks.{i}.attn.wqkv.weight"),
                vec![3 * 1024, 1024],
            )
            .with(&format!("vision.blocks.{i}.attn.wqkv.bias"), vec![3 * 1024])
            .with(
                &format!("vision.blocks.{i}.attn.wo.weight"),
                vec![1024, 1024],
            )
            .with(&format!("vision.blocks.{i}.attn.wo.bias"), vec![1024])
            .with(
                &format!("vision.blocks.{i}.mlp.w1.weight"),
                vec![2 * 2816, 1024],
            )
            .with(
                &format!("vision.blocks.{i}.mlp.w2.weight"),
                vec![1024, 2816],
            );
    }
    src
}

#[test]
fn discovery_infers_full_geometry_from_flash_tensor_shapes() {
    let root = serde_json::json!({"model_type": "deepseek_v4_1_flash"});
    let cfg = DeepseekV41VisionConfig::from_checkpoint_shapes(&flash_vision_shapes(2), &root, 5120)
        .expect("discovery must succeed")
        .expect("vision tensors are present");
    assert_eq!(cfg.num_hidden_layers, 2);
    assert_eq!(cfg.hidden_size, 1024);
    assert_eq!(cfg.patch_size, 14);
    assert_eq!(cfg.intermediate_size, 2816);
    assert_eq!(cfg.downsample_ratio, 3);
    assert_eq!(cfg.text_hidden_size, 5120);
    assert_eq!(cfg.num_attention_heads, 16);
    assert_eq!(cfg.head_dim, 64);
    assert_eq!(cfg.image_token_id, DSV41_DEFAULT_IMAGE_TOKEN_ID);

    // An explicit image_token_id in config.json is honored.
    let root = serde_json::json!({"image_token_id": 129_999});
    let cfg = DeepseekV41VisionConfig::from_checkpoint_shapes(&flash_vision_shapes(2), &root, 5120)
        .expect("discovery must succeed")
        .expect("vision tensors are present");
    assert_eq!(cfg.image_token_id, 129_999);
}

#[test]
fn discovery_accepts_preflattened_patch_projection() {
    let src = flash_vision_shapes(1).with("vision.patch_embed.proj.weight", vec![1024, 588]);
    let cfg = DeepseekV41VisionConfig::from_checkpoint_shapes(&src, &serde_json::json!({}), 5120)
        .expect("discovery must succeed")
        .expect("vision tensors are present");
    assert_eq!(cfg.patch_size, 14);
    assert_eq!(cfg.hidden_size, 1024);
}

#[test]
fn discovery_returns_none_for_text_only_and_rejects_broken_towers() {
    let root = serde_json::json!({});
    // No vision tensors at all -> text-only model, no error.
    assert!(
        DeepseekV41VisionConfig::from_checkpoint_shapes(&MetaSource::new(), &root, 5120)
            .unwrap()
            .is_none()
    );

    // Aligner targeting a different text hidden size is a hard error, not a silent skip.
    let mismatched = flash_vision_shapes(1).with("aligner.w1.weight", vec![4096, 1024 * 9]);
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&mismatched, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("aligner.w1.weight"), "got: {err}");
    assert!(err.contains("5120"), "got: {err}");

    // A patch projection that is not 3*p*p flat is a hard error.
    let bad_patch = flash_vision_shapes(1).with("vision.patch_embed.proj.weight", vec![1024, 500]);
    assert!(DeepseekV41VisionConfig::from_checkpoint_shapes(&bad_patch, &root, 5120).is_err());

    // Other vision/aligner tensors without the patch projection are a broken tower, not a
    // text-only model (Codex review case).
    let partial_tower = flash_vision_shapes(1).without("vision.patch_embed.proj.weight");
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&partial_tower, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no vision.patch_embed.proj.weight"),
        "got: {err}"
    );

    // A scalar-shaped mlp.w1 must be a named error, not a panic on `[0]` (zero-panic bound).
    let scalar_mlp = flash_vision_shapes(1).with("vision.blocks.0.mlp.w1.weight", vec![]);
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&scalar_mlp, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("mlp.w1.weight"), "got: {err}");
    assert!(err.contains("2D"), "got: {err}");

    // A zero-width (or odd-width) MLP is rejected: an inter of 0 would silently strip every
    // block's MLP instead of failing at load (Codex review case).
    for bad_width in [0usize, 1, 3] {
        let zero_mlp = flash_vision_shapes(1)
            .with_override("vision.blocks.0.mlp.w1.weight", vec![bad_width, 1024]);
        let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&zero_mlp, &root, 5120)
            .unwrap_err()
            .to_string();
        assert!(err.contains("positive even intermediate"), "got: {err}");
    }

    // An orphaned higher-index block (present minus its norm1) must not silently truncate
    // the tower: depth is derived from the highest index and every block needs its norm1
    // (Codex review case).
    let orphan_block =
        flash_vision_shapes(1).with("vision.blocks.1.mlp.w1.weight", vec![2 * 2816, 1024]);
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&orphan_block, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no norm1.weight"), "got: {err}");

    // A gap in the block indices while a higher-index block exists is a hard error.
    let gapped = flash_vision_shapes(1)
        .with("vision.blocks.2.norm1.weight", vec![1024])
        .with("vision.blocks.2.mlp.w1.weight", vec![2 * 2816, 1024]);
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&gapped, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("contiguously"), "got: {err}");

    // A hidden size admitting no multiple-of-four head_dim is rejected: the 2D RoPE tables
    // would be read out of bounds by the rope kernel (Codex review case).
    let rope_unsafe = MetaSource::new()
        .with("vision.patch_embed.proj.weight", vec![2, 3, 14, 14])
        .with("vision.patch_embed.proj.bias", vec![2])
        .with("vision.norm.weight", vec![2])
        .with("vision.blocks.0.norm1.weight", vec![2])
        .with("vision.blocks.0.norm2.weight", vec![2])
        .with("vision.blocks.0.attn.wqkv.weight", vec![6, 2])
        .with("vision.blocks.0.attn.wqkv.bias", vec![6])
        .with("vision.blocks.0.attn.wo.weight", vec![2, 2])
        .with("vision.blocks.0.attn.wo.bias", vec![2])
        .with("vision.blocks.0.mlp.w1.weight", vec![4, 2])
        .with("vision.blocks.0.mlp.w2.weight", vec![2, 2])
        .with("aligner.w1.weight", vec![5120, 2 * 9])
        .with("aligner.w1.bias", vec![5120])
        .with("aligner.w2.weight", vec![5120, 5120])
        .with("aligner.w2.bias", vec![5120])
        .with("image_start", vec![5120])
        .with("image_end", vec![5120])
        .with("image_newline", vec![5120]);
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&rope_unsafe, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("multiple-of-four head_dim"), "got: {err}");

    // Delimiters (image_start/end/newline) are required once vision weights are present:
    // a fully-shaped tower without them is still rejected.
    let no_delims = flash_vision_shapes(1)
        .without("image_start")
        .without("image_end")
        .without("image_newline");
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&no_delims, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("image_start"), "got: {err}");

    // A malformed per-layer tensor (norm1 with the wrong width) is rejected before any
    // buffer is uploaded, naming the offending tensor (Codex review case).
    let bad_norm = flash_vision_shapes(1).with_override("vision.blocks.0.norm1.weight", vec![1]);
    let err = DeepseekV41VisionConfig::from_checkpoint_shapes(&bad_norm, &root, 5120)
        .unwrap_err()
        .to_string();
    assert!(err.contains("vision.blocks.0.norm1.weight"), "got: {err}");
    assert!(err.contains("[1024]"), "got: {err}");
}
