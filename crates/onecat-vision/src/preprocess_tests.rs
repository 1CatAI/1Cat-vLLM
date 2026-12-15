// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for vision preprocessing, 2D RoPE & batch packing.

use base64::Engine as _;

use super::*;

#[test]
fn test_smart_resize_bounds_and_divisibility() {
    let g_small = smart_resize_grid(20, 30, 14, 2, 28 * 28 * 4, 28 * 28 * 256).unwrap();
    assert_eq!(g_small.height % 28, 0);
    assert_eq!(g_small.width % 28, 0);
    assert!(g_small.height * g_small.width >= 28 * 28 * 4);

    let g_large = smart_resize_grid(4000, 3000, 16, 2, 32 * 32 * 4, 32 * 32 * 64).unwrap();
    assert_eq!(g_large.height % 32, 0);
    assert_eq!(g_large.width % 32, 0);
    assert!(g_large.height * g_large.width <= 32 * 32 * 64);
    assert!(smart_resize_grid(10, 5000, 14, 2, 784, 100000).is_err());
}

#[test]
fn test_bilinear_resize_solid_and_identity() {
    let img = RgbImage::solid(17, 13, [42, 128, 250]).unwrap();
    assert_eq!(resize_rgb_bilinear(&img, 13, 17).unwrap(), img);
    let scaled = resize_rgb_bilinear(&img, 28, 56).unwrap();
    assert_eq!((scaled.height, scaled.width), (28, 56));
    assert!(
        scaled
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .all(|p| *p == [42, 128, 250])
    );
}

#[test]
fn test_rope_2d_multi_image_exact() {
    let rope = build_rope_2d_tables(&[(4, 4), (6, 8), (2, 6)], 72, 2, 10000.0, true).unwrap();
    assert_eq!(rope.cu_seqlens, vec![0, 16, 64, 76]);
    assert_eq!((rope.total_tokens, rope.half_dim), (76, 36));
    for &start in &rope.cu_seqlens[..3] {
        let off = (start as usize) * 36;
        for i in 0..36 {
            assert!((rope.cos[off + i] - 1.0).abs() < 1e-6);
            assert!(rope.sin[off + i].abs() < 1e-6);
        }
    }
    for (&c, &s) in rope.cos.iter().zip(rope.sin.iter()) {
        assert!((c * c + s * s - 1.0).abs() < 1e-5);
    }
}

#[test]
fn test_ppm_and_base64_data_url_decode() {
    let mut p6 = b"P6\n# comment\n2 2\n255\n".to_vec();
    p6.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
    let url = format!(
        "data:image/x-portable-pixmap;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&p6)
    );
    let img = decode_image_data_url(&url, None).unwrap();
    assert_eq!((img.width, img.height), (2, 2));
    assert_eq!(img.data[9..12], [100, 110, 120]);
    assert_eq!(
        decode_ppm(b"P3 1 2 255\n255 0 128\n1 2 3\n").unwrap().data,
        vec![255, 0, 128, 1, 2, 3]
    );
}

#[test]
fn test_prepare_vision_batch_multi_image() {
    let imgs = vec![
        RgbImage::solid(32, 32, [10, 20, 30]).unwrap(),
        RgbImage::solid(64, 32, [40, 50, 60]).unwrap(),
        RgbImage::solid(96, 64, [70, 80, 90]).unwrap(),
        RgbImage::solid(32, 96, [100, 110, 120]).unwrap(),
    ];
    let cfg = PreprocessConfig {
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 32 * 32,
        max_pixels: 128 * 128,
        head_dim: 72,
        rope_theta: 10000.0,
        merge_grouped: true,
    };
    let batch = prepare_vision_batch(&imgs, &cfg).unwrap();
    assert_eq!(batch.cu_seqlens, vec![0, 4, 12, 36, 48]);
    assert_eq!((batch.total_patches, batch.total_merged_tokens), (48, 12));
    assert_eq!(batch.packed_rgb_u8.len(), 48 * 2 * 16 * 16 * 3);
}

#[test]
fn test_prepare_video_batch_temporal_patch_size_2_even_and_odd() {
    let f0 = RgbImage::solid(32, 32, [10, 0, 0]).unwrap();
    let f1 = RgbImage::solid(32, 32, [0, 20, 0]).unwrap();
    let f2 = RgbImage::solid(32, 32, [0, 0, 30]).unwrap();
    let f3 = RgbImage::solid(32, 32, [40, 40, 40]).unwrap();
    let cfg = PreprocessConfig {
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 32 * 32,
        max_pixels: 128 * 128,
        head_dim: 72,
        rope_theta: 10000.0,
        merge_grouped: true,
    };

    // 4 frames -> grid_t = 2, each 32x32 frame has 4 patches (1 merged token).
    let even = prepare_video_batch(&[&f0, &f1, &f2, &f3], &cfg).unwrap();
    assert_eq!(even.num_images, 2);
    assert_eq!(even.cu_seqlens, vec![0, 4, 8]);
    assert_eq!(even.grid_hw, vec![2, 2, 2, 2]);
    assert_eq!((even.total_patches, even.total_merged_tokens), (8, 2));
    let sub_patch_bytes = 16 * 16 * 3;
    let patch_bytes = 2 * sub_patch_bytes;
    assert_eq!(even.packed_rgb_u8.len(), 8 * patch_bytes);
    // Temporal group 0, patch 0: first half = f0 ([10,0,0]), second half = f1 ([0,20,0]).
    assert_eq!(&even.packed_rgb_u8[0..3], &[10, 0, 0]);
    assert_eq!(
        &even.packed_rgb_u8[sub_patch_bytes..sub_patch_bytes + 3],
        &[0, 20, 0]
    );
    // Temporal group 1 (patch index 4): first half = f2 ([0,0,30]), second half = f3 ([40,40,40]).
    let t1_off = 4 * patch_bytes;
    assert_eq!(&even.packed_rgb_u8[t1_off..t1_off + 3], &[0, 0, 30]);
    assert_eq!(
        &even.packed_rgb_u8[t1_off + sub_patch_bytes..t1_off + sub_patch_bytes + 3],
        &[40, 40, 40]
    );

    // 3 frames (odd count) -> grid_t = 2, second temporal slice duplicates f2!
    let odd = prepare_video_batch(&[&f0, &f1, &f2], &cfg).unwrap();
    assert_eq!(odd.num_images, 2);
    assert_eq!(odd.total_merged_tokens, 2);
    assert_eq!(&odd.packed_rgb_u8[t1_off..t1_off + 3], &[0, 0, 30]);
    assert_eq!(
        &odd.packed_rgb_u8[t1_off + sub_patch_bytes..t1_off + sub_patch_bytes + 3],
        &[0, 0, 30]
    );

    // Pixel bounds override + mixed media step batch (1 image + 1 video).
    let hi_cfg = cfg.with_pixel_bounds(Some(32 * 32), Some(64 * 64)).unwrap();
    let img = RgbImage::solid(64, 32, [9, 8, 7]).unwrap(); // 2 merged tokens
    let vid_frames = [&f0, &f1, &f2];
    let mixed = prepare_media_step_batch(
        &[
            MediaStepItem::Image {
                image: &img,
                expected_merged: 2,
            },
            MediaStepItem::Video {
                frames: &vid_frames,
                expected_merged: 2,
            },
        ],
        &hi_cfg,
    )
    .unwrap();
    assert_eq!(mixed.num_images, 3); // 1 image slice + 2 video temporal slices
    assert_eq!(mixed.cu_seqlens, vec![0, 8, 12, 16]);
    assert_eq!(mixed.total_merged_tokens, 4);
}

#[test]
fn test_decode_rejects_ppm_and_png_dimension_bombs_before_allocation() {
    // 1. P3 dimension bomb: > MAX_IMAGE_DIM must fail immediately without OOM.
    let p3_huge_dim = b"P3 100000 100000 255\n0 0 0\n";
    let err = decode_ppm(p3_huge_dim).unwrap_err();
    assert!(err.to_string().contains("exceed"));

    // 2. P3 total pixel bomb: both dims <= 16384 but 16384 * 8192 > 67_108_864.
    let p3_huge_px = b"P3 16384 8192 255\n0 0 0\n";
    let err = decode_ppm(p3_huge_px).unwrap_err();
    assert!(err.to_string().contains("pixel count"));

    // 3. Truncated P3 payload within pixel cap must fail before Vec::with_capacity OOM.
    let p3_trunc = b"P3 4096 4096 255\n0 0 0\n";
    let err = decode_ppm(p3_trunc).unwrap_err();
    assert!(err.to_string().contains("truncated P3"));

    // 4. Crafted PNG header declaring 16384x8192 (> MAX_IMAGE_PIXELS) must be rejected by
    //    into_dimensions() before allocating any pixel buffer!
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&16384u32.to_be_bytes());
    ihdr.extend_from_slice(&8192u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&(ihdr.len() as u32).to_be_bytes());
    let crc_start = png.len();
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&ihdr);
    let crc32 = |data: &[u8]| {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    };
    png.extend_from_slice(&crc32(&png[crc_start..]).to_be_bytes());
    // Minimal IDAT chunk header so PNG metadata parser finishes IHDR and reaches into_dimensions().
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"IDAT");
    png.extend_from_slice(&crc32(b"IDAT").to_be_bytes());
    let err = decode_image_bytes(&png, None).unwrap_err();
    assert!(
        err.to_string().contains("pixel count") || err.to_string().contains("limits"),
        "unexpected error: {err}"
    );

    // 5. PreprocessConfig::with_pixel_bounds caps huge client max_pixels and rejects min > max.
    let cfg = PreprocessConfig {
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 32 * 32,
        max_pixels: 1280 * 32 * 32,
        head_dim: 72,
        rope_theta: 10000.0,
        merge_grouped: true,
    };
    let capped = cfg.with_pixel_bounds(None, Some(usize::MAX)).unwrap();
    assert!(capped.max_pixels <= MAX_IMAGE_PIXELS as usize);
    assert!(cfg.with_pixel_bounds(Some(64 * 64), Some(32 * 32)).is_err());
    assert!(cfg.with_pixel_bounds(Some(10_000_000), None).is_err());
}
