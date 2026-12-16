// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for VisionTower loader, pos_embed interpolation & image decoding.

use std::io::Cursor;

use base64::Engine as _;

use crate::preprocess::{RgbImage, decode_image_bytes, decode_image_data_url};

use super::*;

#[test]
fn test_real_png_jpeg_bmp_decode_roundtrip() {
    let mut img_buf = image::RgbImage::new(8, 6);
    for y in 0..6u32 {
        for x in 0..8u32 {
            img_buf.put_pixel(x, y, image::Rgb([(x * 30) as u8, (y * 40) as u8, 200]));
        }
    }
    let dyn_img = image::DynamicImage::ImageRgb8(img_buf);

    // PNG roundtrip (exact lossless)
    let mut png_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();
    let data_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png_bytes)
    );
    let decoded_png = decode_image_data_url(&data_url, None).unwrap();
    assert_eq!((decoded_png.width, decoded_png.height), (8, 6));
    assert_eq!(&decoded_png.data[0..3], &[0, 0, 200]);
    assert_eq!(
        &decoded_png.data[(5 * 8 + 7) * 3..(5 * 8 + 7) * 3 + 3],
        &[210, 200, 200]
    );

    // JPEG roundtrip (lossy, check dims & approximate color)
    let mut jpg_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut jpg_bytes), image::ImageFormat::Jpeg)
        .unwrap();
    let decoded_jpg = decode_image_bytes(&jpg_bytes, None).unwrap();
    assert_eq!((decoded_jpg.width, decoded_jpg.height), (8, 6));

    // BMP roundtrip (exact lossless)
    let mut bmp_bytes = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut bmp_bytes), image::ImageFormat::Bmp)
        .unwrap();
    let decoded_bmp = decode_image_bytes(&bmp_bytes, None).unwrap();
    assert_eq!(decoded_bmp, decoded_png);

    let _ = RgbImage::solid(4, 4, [1, 2, 3]).unwrap();
}

#[test]
fn test_pos_embed_bilinear_interpolation_merge_order() {
    // 2x2 learned pos_embed grid with 2 channels: channel 0 = y, channel 1 = x.
    // Bilinear interpolation of a linear field MUST be exact at every (y, x)!
    let mut raw_f16 = Vec::new();
    for y in 0..2 {
        for x in 0..2 {
            raw_f16.push(f32_to_f16(y as f32));
            raw_f16.push(f32_to_f16(x as f32));
        }
    }
    let pe = VisionPosEmbed::from_fp16_u16(&raw_f16, 4, 2).unwrap();
    // Interpolate to a 4x4 grid in 2x2 spatial-merge order (bh, bw, mh, mw).
    let out = interpolate_pos_embed_fp16(&pe, &[4, 4], 2, true).unwrap();
    assert_eq!(out.len(), 16 * 2);

    let mut expected_coords = Vec::new();
    for bh in 0..2 {
        for bw in 0..2 {
            for mh in 0..2 {
                for mw in 0..2 {
                    let y = (bh * 2 + mh) as f32 / 3.0;
                    let x = (bw * 2 + mw) as f32 / 3.0;
                    expected_coords.push((y, x));
                }
            }
        }
    }
    for (i, &(ey, ex)) in expected_coords.iter().enumerate() {
        let gy = f16_to_f32(out[i * 2]);
        let gx = f16_to_f32(out[i * 2 + 1]);
        assert!((gy - ey).abs() < 2e-3, "patch {i} y: got {gy} != {ey}");
        assert!((gx - ex).abs() < 2e-3, "patch {i} x: got {gx} != {ex}");
    }
}

#[test]
fn test_infer_patch_embed_dims() {
    assert_eq!(
        infer_patch_embed_dims(&[1152, 3, 2, 16, 16]).unwrap(),
        (1152, 16, 2, 1536)
    );
    assert_eq!(
        infer_patch_embed_dims(&[1152, 1536]).unwrap(),
        (1152, 16, 2, 1536)
    );
    assert_eq!(
        infer_patch_embed_dims(&[1152, 588]).unwrap(),
        (1152, 14, 1, 588)
    );
    assert_eq!(infer_vision_heads(1152).unwrap(), (16, 72));
}

/// Writes a minimal single-tensor HuggingFace safetensors file into `dir`.
fn write_min_safetensors(dir: &std::path::Path, tensor: &str) {
    use std::fs;
    let body = vec![0u8; 4];
    let header = format!(r#"{{"{tensor}":{{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}}}"#);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&body);
    fs::write(dir.join("model.safetensors"), bytes).unwrap();
}

fn temp_model_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "onecat_vision_meta_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn vision_weight_detection_across_config_declarations_and_checkpoint_tensors() {
    use std::fs;

    // 1. config.json with a vision_config section and no readable safetensors checkpoint
    //    (e.g. a `.1cw`-only pack): the declaration stays authoritative.
    let d1 = temp_model_dir("vc");
    fs::write(
        d1.join("config.json"),
        r#"{"model_type":"qwen3_5","vision_config":{"model_type":"qwen3_5_vision","patch_size":16}}"#,
    )
    .unwrap();
    assert!(VisionModelMetadata::from_model_dirs(&d1, &d1).has_vision_weights);

    // 2. Text-only config (no vision_config, no safetensors) stays text-only.
    let d2 = temp_model_dir("text");
    fs::write(d2.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
    assert!(!VisionModelMetadata::from_model_dirs(&d2, &d2).has_vision_weights);

    // 3. DeepSeek-V4.1-Flash layout: no vision_config, but the checkpoint carries
    //    vision.patch_embed tensors -> vision-capable.
    let d3 = temp_model_dir("flash");
    fs::write(
        d3.join("config.json"),
        r#"{"model_type":"deepseek_v4_1_flash"}"#,
    )
    .unwrap();
    write_min_safetensors(&d3, "vision.patch_embed.proj.weight");
    assert!(VisionModelMetadata::from_model_dirs(&d3, &d3).has_vision_weights);

    // 4. Qwen-style prefix in the model dir is detected with a text-only pack config.
    let d4 = temp_model_dir("qwen");
    fs::write(d4.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
    write_min_safetensors(&d4, "model.visual.patch_embed.proj.weight");
    assert!(VisionModelMetadata::from_model_dirs(&d4, &d4).has_vision_weights);

    // 5. A checkpoint without any vision tensor stays text-only — even when config.json
    //    still declares a vision_config section (text-only checkpoint retaining a VL config).
    let d5 = temp_model_dir("plain");
    fs::write(
        d5.join("config.json"),
        r#"{"model_type":"qwen3_5","vision_config":{"model_type":"qwen3_5_vision"}}"#,
    )
    .unwrap();
    write_min_safetensors(&d5, "model.layers.0.self_attn.q_proj.weight");
    assert!(!VisionModelMetadata::from_model_dirs(&d5, &d5).has_vision_weights);

    // 6. No config.json at all (GGUF-only directory) -> default metadata, text-only.
    let d6 = temp_model_dir("noconfig");
    assert!(!VisionModelMetadata::from_model_dirs(&d6, &d6).has_vision_weights);

    // 7. Vision tensors in the pack dir are detected through a text-only model dir config.
    let d7_model = temp_model_dir("pack_m");
    let d7_pack = temp_model_dir("pack_p");
    fs::write(d7_model.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
    write_min_safetensors(&d7_pack, "visual.patch_embed.proj.weight");
    assert!(VisionModelMetadata::from_model_dirs(&d7_model, &d7_pack).has_vision_weights);

    // 8. A VL deployment serving only its generated `.1cw` pack (source safetensors gone,
    //    config.json without vision_config) still reports vision-capable via rank0.1cw's
    //    manifest; a text-only `.1cw` pack reports text-only (Codex review case).
    let d8_model = temp_model_dir("cw_m");
    let d8_vl = temp_model_dir("cw_vl");
    let d8_text = temp_model_dir("cw_text");
    fs::write(d8_model.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
    let mut w = onecat_weights::OnecwWriter::create(
        d8_vl.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "Qwen2",
        true,
        false,
    )
    .unwrap();
    w.add_tensor(
        "visual.patch_embed.proj.weight",
        Some(&[0u8; 32]),
        "fp16",
        "row_major",
        vec![4, 4],
        32,
        true,
        1.0,
        false,
    )
    .unwrap();
    w.finish().unwrap();
    assert!(
        VisionModelMetadata::from_model_dirs(&d8_model, &d8_vl).has_vision_weights,
        "a .1cw pack carrying the tower must keep vision enabled"
    );

    let mut w = onecat_weights::OnecwWriter::create(
        d8_text.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "Qwen2",
        true,
        false,
    )
    .unwrap();
    w.add_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        Some(&[0u8; 32]),
        "fp16",
        "row_major",
        vec![4, 4],
        32,
        false,
        1.0,
        false,
    )
    .unwrap();
    w.finish().unwrap();
    assert!(
        !VisionModelMetadata::from_model_dirs(&d8_model, &d8_text).has_vision_weights,
        "a .1cw pack without vision tensors must report text-only"
    );

    // 9. A text-only `.1cw` pack overrides a model dir that still carries the full VL
    //    checkpoint (config vision_config + tower safetensors): the pack is the weights
    //    the engine actually loads, so positive evidence from the unpacked source must
    //    not re-enable vision (Codex re-review case).
    let d9_model = temp_model_dir("cw_override_m");
    let d9_pack = temp_model_dir("cw_override_p");
    fs::write(
        d9_model.join("config.json"),
        r#"{"model_type":"qwen3_5","vision_config":{"model_type":"qwen3_5_vision"}}"#,
    )
    .unwrap();
    write_min_safetensors(&d9_model, "vision.patch_embed.proj.weight");
    let mut w = onecat_weights::OnecwWriter::create(
        d9_pack.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "Qwen2",
        true,
        false,
    )
    .unwrap();
    w.add_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        Some(&[0u8; 32]),
        "fp16",
        "row_major",
        vec![4, 4],
        32,
        false,
        1.0,
        false,
    )
    .unwrap();
    w.finish().unwrap();
    assert!(
        !VisionModelMetadata::from_model_dirs(&d9_model, &d9_pack).has_vision_weights,
        "the active text-only pack must override the VL model dir checkpoint"
    );

    // 10. The DeepSeek-V4.1 tower is loaded straight from the model dir (its `vision.*`
    //     tensors never enter the `.1cw` pack), so a text-only pack must NOT disable
    //     vision for it: the model-dir source is probed first (Codex re-review case).
    let d10_model = temp_model_dir("dsv41_m");
    let d10_pack = temp_model_dir("dsv41_p");
    fs::write(
        d10_model.join("config.json"),
        r#"{"model_type":"deepseek_v4_1_flash"}"#,
    )
    .unwrap();
    write_min_safetensors(&d10_model, "vision.patch_embed.proj.weight");
    let mut w = onecat_weights::OnecwWriter::create(
        d10_pack.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "Qwen2",
        true,
        false,
    )
    .unwrap();
    w.add_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        Some(&[0u8; 32]),
        "fp16",
        "row_major",
        vec![4, 4],
        32,
        false,
        1.0,
        false,
    )
    .unwrap();
    w.finish().unwrap();
    assert!(
        VisionModelMetadata::from_model_dirs(&d10_model, &d10_pack).has_vision_weights,
        "the DeepSeek tower loads from the model dir, so its vision tensors win over the text-only pack"
    );

    // 11. Gemma 4 Unified vision weights are detected through their own tensor names.
    let d11 = temp_model_dir("gemma4");
    fs::write(d11.join("config.json"), r#"{"model_type":"gemma4"}"#).unwrap();
    write_min_safetensors(&d11, "vision_embedder.patch_dense.weight");
    assert!(VisionModelMetadata::from_model_dirs(&d11, &d11).has_vision_weights);

    // 12. A directory holding both a `.1cw` rank pack and the source safetensors follows
    //     the loader: `WeightArena::load_rank` consumes rank0.1cw, so a text-only pack
    //     beside a stale VL checkpoint still reports text-only.
    let d12 = temp_model_dir("mixed");
    fs::write(d12.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
    write_min_safetensors(&d12, "visual.patch_embed.proj.weight");
    let mut w = onecat_weights::OnecwWriter::create(
        d12.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "Qwen2",
        true,
        false,
    )
    .unwrap();
    w.add_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        Some(&[0u8; 32]),
        "fp16",
        "row_major",
        vec![4, 4],
        32,
        false,
        1.0,
        false,
    )
    .unwrap();
    w.finish().unwrap();
    assert!(
        !VisionModelMetadata::from_model_dirs(&d12, &d12).has_vision_weights,
        "the rank pack is the container the loader actually reads"
    );

    for d in [
        &d1, &d2, &d3, &d4, &d5, &d6, &d7_model, &d7_pack, &d8_model, &d8_vl, &d8_text, &d9_model,
        &d9_pack, &d10_model, &d10_pack, &d11, &d12,
    ] {
        let _ = fs::remove_dir_all(d);
    }
}
