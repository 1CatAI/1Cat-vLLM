// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for multimodal vision decode, SSRF/OOM hardening & hash salting.

use std::sync::atomic::{AtomicUsize, Ordering};

use onecat_vision::decode_image_data_url;
use serde_json::json;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;

use super::*;
use crate::chat_template::{extract_content_and_images, parse_anthropic_image_source};

fn encode_solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        let mut c = 0xFFFF_FFFFu32;
        for &b in &out[start..] {
            c ^= b as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    (c >> 1) ^ 0xEDB8_8320
                } else {
                    c >> 1
                };
            }
        }
        out.extend_from_slice(&(!c).to_be_bytes());
    }
    let mut row = Vec::with_capacity(1 + (width as usize) * 3);
    row.push(0);
    for _ in 0..width {
        row.extend_from_slice(&rgb);
    }
    let raw = row.repeat(height as usize);
    let len = raw.len() as u16;
    let mut zlib = vec![0x78, 0x01, 0x01];
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in &raw {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

fn test_vision_meta() -> VisionModelMetadata {
    VisionModelMetadata {
        arch: onecat_vision::VisionArch::QwenVl,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 32 * 32,
        max_pixels: 1280 * 32 * 32,
        max_image_tokens: 0,
        max_image_edge: 0,
        vision_start_token_id: 248053,
        vision_end_token_id: 248054,
        image_token_id: 248056,
        image_break_token_id: -1,
    }
}

#[tokio::test]
async fn test_base64_png_decode_and_content_hash_isolation() {
    let red_b64 =
        base64::engine::general_purpose::STANDARD.encode(encode_solid_png(32, 32, [220, 20, 20]));
    let blue_b64 =
        base64::engine::general_purpose::STANDARD.encode(encode_solid_png(32, 32, [20, 40, 220]));

    let openai_val = json!([
        {"type": "text", "text": "What color?"},
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{red_b64}")}}
    ]);
    let (text, parts) = extract_content_and_images(Some(&openai_val));
    assert!(text.contains(VISION_PLACEHOLDER) && parts.len() == 1);

    let anth_part = parse_anthropic_image_source(&json!({
        "type": "base64", "media_type": "image/png", "data": blue_b64
    }))
    .expect("anthropic base64 image");
    let resp_val = json!([
        {"type": "input_text", "text": "Inspect"},
        {"type": "input_image", "image_url": format!("data:image/png;base64,{red_b64}")}
    ]);
    let (resp_text, resp_parts) = extract_content_and_images(Some(&resp_val));
    assert!(resp_text.contains(VISION_PLACEHOLDER) && resp_parts.len() == 1);

    let client = reqwest::Client::new();
    let img_red = decode_image_part(&parts[0], &client).await.unwrap();
    let img_resp = decode_image_part(&resp_parts[0], &client).await.unwrap();
    let img_red_dup =
        decode_image_data_url(&format!("data:image/png;base64,{red_b64}"), None).unwrap();
    let img_blue = decode_image_part(&anth_part, &client).await.unwrap();
    assert_eq!((img_red.width, img_red.height), (32, 32));
    assert_eq!(&img_red.data[0..3], &[220, 20, 20]);
    assert_eq!(&img_blue.data[0..3], &[20, 40, 220]);
    assert_eq!(fnv1a_64_image(&img_red), fnv1a_64_image(&img_resp));
    assert_eq!(fnv1a_64_image(&img_red), fnv1a_64_image(&img_red_dup));
    assert_ne!(fnv1a_64_image(&img_red), fnv1a_64_image(&img_blue));
}

#[test]
fn test_multimodal_image_pad_expansion_and_offsets() {
    let img1 = RgbImage::solid(64, 64, [255, 0, 0]).unwrap();
    let img2 = RgbImage::solid(96, 64, [0, 255, 0]).unwrap();
    let rendered = format!("A{VISION_PLACEHOLDER}BC{VISION_PLACEHOLDER}D");
    let (tokens, inputs) =
        expand_multimodal_prompt_with(&rendered, vec![img1, img2], &test_vision_meta(), |s| {
            Ok(s.bytes().map(|b| b as i32).collect())
        })
        .unwrap();
    assert_eq!((inputs.len(), tokens.len()), (2, 18));
    assert_eq!(
        (inputs[0].token_offset, inputs[0].num_vision_tokens),
        (2, 4)
    );
    assert_eq!(inputs[0].grid_thw, Some([1, 2, 2]));
    assert_eq!(
        (inputs[1].token_offset, inputs[1].num_vision_tokens),
        (10, 6)
    );
    assert_eq!(inputs[1].grid_thw, Some([1, 2, 3]));
    assert_ne!(inputs[0].content_hash, inputs[1].content_hash);
}

#[test]
fn test_content_hash_salts_resized_dimensions_and_grid() {
    let img = RgbImage::solid(128, 128, [10, 20, 30]).unwrap();
    let rendered = format!("X{VISION_PLACEHOLDER}Y");
    let meta = test_vision_meta();

    let small = expand_media_prompt_with(
        &rendered,
        vec![DecodedMedia::Image {
            image: img.clone(),
            bounds: VisionPixelBounds {
                min_pixels: Some(32 * 32),
                max_pixels: Some(32 * 32),
            },
        }],
        &meta,
        VisionPixelBounds::default(),
        |s| Ok(s.bytes().map(i32::from).collect()),
    )
    .unwrap();
    let large = expand_media_prompt_with(
        &rendered,
        vec![DecodedMedia::Image {
            image: img.clone(),
            bounds: VisionPixelBounds {
                min_pixels: Some(64 * 64),
                max_pixels: Some(64 * 64),
            },
        }],
        &meta,
        VisionPixelBounds::default(),
        |s| Ok(s.bytes().map(i32::from).collect()),
    )
    .unwrap();
    let small_again = expand_media_prompt_with(
        &rendered,
        vec![DecodedMedia::Image {
            image: img,
            bounds: VisionPixelBounds {
                min_pixels: Some(32 * 32),
                max_pixels: Some(32 * 32),
            },
        }],
        &meta,
        VisionPixelBounds::default(),
        |s| Ok(s.bytes().map(i32::from).collect()),
    )
    .unwrap();

    assert_eq!(
        small.vision_images[0].content_hash,
        small_again.vision_images[0].content_hash
    );
    assert_ne!(
        small.vision_images[0].content_hash,
        large.vision_images[0].content_hash
    );
    assert_eq!(small.vision_images[0].grid_thw, Some([1, 1, 1]));
    assert_eq!(large.vision_images[0].grid_thw, Some([1, 2, 2]));
}

#[test]
fn test_pixel_bounds_cap_and_inversion_rejection() {
    let meta = test_vision_meta();
    let capped = VisionPixelBounds {
        min_pixels: None,
        max_pixels: Some(usize::MAX),
    }
    .apply_to(&meta)
    .unwrap();
    assert_eq!(capped.max_pixels, MAX_CLIENT_PIXELS_CEILING);

    assert!(
        VisionPixelBounds {
            min_pixels: Some(64 * 64),
            max_pixels: Some(32 * 32),
        }
        .apply_to(&meta)
        .is_err()
    );
    assert!(
        VisionPixelBounds {
            min_pixels: Some(meta.max_pixels + 1024),
            max_pixels: None,
        }
        .apply_to(&meta)
        .is_err()
    );
}

#[tokio::test]
async fn test_video_url_multiframe_expansion_bounds_and_3d_mrope() {
    let png_url = |rgb| {
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(encode_solid_png(64, 64, rgb))
        )
    };
    let content = json!([
        {"type": "text", "text": "A"},
        {"type": "video_url", "video_url": {
            "frames": [png_url([255, 0, 0]), png_url([0, 255, 0]), png_url([0, 0, 255])],
            "min_pixels": 32 * 32, "max_pixels": 64 * 64
        }},
        {"type": "text", "text": "Z"}
    ]);
    let (text, parts) = extract_content_and_media(Some(&content));
    assert!(parts.len() == 1 && text.contains(VIDEO_PLACEHOLDER));

    let decoded = decode_media_part(&parts[0], &reqwest::Client::new())
        .await
        .unwrap();
    let prep = expand_media_prompt_with(
        &text,
        vec![decoded],
        &test_vision_meta(),
        VisionPixelBounds::default(),
        |seg| Ok(seg.bytes().map(i32::from).collect()),
    )
    .unwrap();
    assert_eq!(
        (prep.prompt_tokens.len(), prep.vision_images.len()),
        (12, 1)
    );
    assert_eq!(prep.vision_images[0].video_frames.len(), 3);
    assert_eq!(prep.vision_images[0].grid_thw, Some([2, 2, 2]));
    assert_eq!(
        (
            prep.mrope_positions[0],
            prep.mrope_positions[2],
            prep.mrope_positions[6]
        ),
        ([0, 0, 0], [2, 2, 2], [3, 2, 2])
    );
    assert_eq!(
        (
            prep.mrope_positions[9],
            prep.mrope_positions[10],
            prep.mrope_positions[11]
        ),
        ([3, 3, 3], [4, 4, 4], [5, 5, 5])
    );
    assert_eq!(prep.mrope_position_delta, -6);
}

#[tokio::test]
async fn test_bounded_async_decode_pool_concurrency() {
    let (active, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut handles = Vec::new();
    for i in 0..16u8 {
        let png = encode_solid_png(32, 32, [i, 10, 20]);
        let (a, p) = (Arc::clone(&active), Arc::clone(&peak));
        handles.push(tokio::spawn(async move {
            run_bounded_blocking(move || {
                p.fetch_max(a.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                let img = decode_image_bytes(&png, None)?;
                a.fetch_sub(1, Ordering::SeqCst);
                Ok(img)
            })
            .await
        }));
    }
    for h in handles {
        let img = h.await.unwrap().unwrap();
        assert_eq!((img.width, img.height), (32, 32));
    }
    let seen_peak = peak.load(Ordering::SeqCst);
    assert!((1..=VISION_DECODE_MAX_CONCURRENCY).contains(&seen_peak));
    assert_eq!(active.load(Ordering::SeqCst), 0);
    assert!(vision_decode_semaphore().available_permits() <= VISION_DECODE_MAX_CONCURRENCY);
}

#[tokio::test]
async fn test_unlimited_images_20_concurrent_and_deferred_base64_decode() {
    let mut content_parts = Vec::with_capacity(21);
    content_parts.push(json!({"type": "text", "text": "Compare all 20 images:"}));
    for i in 0..20u8 {
        let b64 = base64::engine::general_purpose::STANDARD.encode(encode_solid_png(
            32,
            32,
            [i * 10, 50, 200 - i * 5],
        ));
        content_parts.push(json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:image/png;base64,{b64}"),
                "min_pixels": 32 * 32,
                "max_pixels": 32 * 32
            }
        }));
    }
    let val = serde_json::Value::Array(content_parts);
    let (text, media) = extract_content_and_media(Some(&val));
    assert_eq!(media.len(), 20);
    for m in &media {
        match m {
            MediaPart::Image { part, bounds } => {
                assert!(part.raw_bytes.is_none());
                assert!(part.base64_data.is_some());
                assert_eq!(bounds.min_pixels, Some(32 * 32));
                assert_eq!(bounds.max_pixels, Some(32 * 32));
            }
            MediaPart::Video { .. } | MediaPart::Audio(_) => panic!("expected image part"),
        }
    }

    let client = reqwest::Client::new();
    let decoded = decode_media_parts_with_budget(
        &media,
        &client,
        &MediaSecurityPolicy::default(),
        MAX_REQUEST_DECODED_BYTES,
    )
    .await
    .unwrap();
    assert_eq!(decoded.len(), 20);

    let prep = expand_media_prompt_with(
        &text,
        decoded,
        &test_vision_meta(),
        VisionPixelBounds::default(),
        |seg| Ok(seg.bytes().map(i32::from).collect()),
    )
    .unwrap();
    assert_eq!(prep.vision_images.len(), 20);
    let unique_hashes: std::collections::HashSet<u64> =
        prep.vision_images.iter().map(|v| v.content_hash).collect();
    assert_eq!(unique_hashes.len(), 20);
    assert_eq!(prep.mrope_positions.len(), prep.prompt_tokens.len());
}

#[tokio::test]
async fn test_per_request_decoded_bytes_cap_rejects_excess_media() {
    let png = encode_solid_png(32, 32, [10, 20, 30]); // 32*32*3 = 3072 decoded bytes each
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
    let parts: Vec<MediaPart> = (0..5)
        .map(|_| MediaPart::Image {
            part: ImagePart {
                url: None,
                media_type: Some("image/png".to_string()),
                decoded_bytes: Some(png.len()),
                raw_bytes: None,
                base64_data: Some(b64.clone()),
            },
            bounds: VisionPixelBounds::default(),
        })
        .collect();
    let client = reqwest::Client::new();
    let err = decode_media_parts_with_budget(
        &parts,
        &client,
        &MediaSecurityPolicy::default(),
        10_000, // 5 * 3072 = 15360 > 10_000
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("per-request limit"));
}

#[tokio::test]
async fn test_remote_fetch_blocks_redirects_and_aborts_oversized_chunked_stream() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut req_buf = [0u8; 1024];
                let n = tokio::io::AsyncReadExt::read(&mut sock, &mut req_buf)
                    .await
                    .unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                if req_str.contains("/redirect") {
                    let _ = sock
                        .write_all(
                            b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest\r\nContent-Length: 0\r\n\r\n",
                        )
                        .await;
                } else {
                    // Chunked response without Content-Length exceeding MAX_IMAGE_PAYLOAD_BYTES.
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        .await;
                    let chunk = vec![b'A'; 1024 * 1024];
                    let hdr = format!("{:x}\r\n", chunk.len());
                    for _ in 0..35 {
                        if sock.write_all(hdr.as_bytes()).await.is_err()
                            || sock.write_all(&chunk).await.is_err()
                            || sock.write_all(b"\r\n").await.is_err()
                        {
                            break;
                        }
                    }
                    let _ = sock.write_all(b"0\r\n\r\n").await;
                }
            });
        }
    });

    let no_redir_client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let allow_local = MediaSecurityPolicy {
        allowed_local_dirs: Vec::new(),
        allow_private_urls: true,
    };

    let redir_part = ImagePart {
        url: Some(format!("http://{addr}/redirect")),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    };
    let err = decode_image_part_with_policy(&redir_part, &no_redir_client, &allow_local)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("redirect"));

    let bomb_part = ImagePart {
        url: Some(format!("http://{addr}/chunked-bomb")),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    };
    let err = decode_image_part_with_policy(&bomb_part, &no_redir_client, &allow_local)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("exceeds"));

    server.abort();
}

fn encode_test_wav_pcm16_sine(sample_rate: u32, num_samples: usize, freq_hz: f64) -> Vec<u8> {
    let data_len = (num_samples * 2) as u32;
    let riff_size = 36 + data_len;
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + num_samples * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block_align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..num_samples {
        let s = (2.0 * std::f64::consts::PI * freq_hz * (i as f64) / f64::from(sample_rate)).sin();
        let q = (s * 30_000.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

#[tokio::test]
async fn test_input_audio_base64_wav_extraction_and_text_only_diagnostic() {
    use crate::openai_types::ChatMessage;

    let wav = encode_test_wav_pcm16_sine(16_000, 4_000, 440.0);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);

    let input_audio_val = json!([
        {"type": "text", "text": "Transcribe:"},
        {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
    ]);
    let (text_a, media_a) = extract_content_and_media(Some(&input_audio_val));
    assert!(text_a.contains(AUDIO_PLACEHOLDER));
    assert_eq!(media_a.len(), 1);
    assert!(crate::chat_template::media_to_images(&media_a).is_empty());

    // Verify OpenAI ChatMessage::into_template_message preserves MediaPart::Audio.
    let msg: ChatMessage = serde_json::from_value(json!({
        "role": "user",
        "content": [
            {"type": "text", "text": "Listen:"},
            {"type": "audio_url", "audio_url": {"url": format!("data:audio/wav;base64,{b64}")}}
        ]
    }))
    .unwrap();
    let tm = msg.into_template_message();
    assert!(tm.content.contains(AUDIO_PLACEHOLDER));
    assert!(tm.images.is_empty());
    assert_eq!(tm.media.len(), 1);

    let client = reqwest::Client::new();
    let dec_a = decode_media_parts_with_budget(
        &media_a,
        &client,
        &MediaSecurityPolicy::default(),
        MAX_REQUEST_DECODED_BYTES,
    )
    .await
    .unwrap();
    let dec_b = decode_media_parts_with_budget(
        &tm.media,
        &client,
        &MediaSecurityPolicy::default(),
        MAX_REQUEST_DECODED_BYTES,
    )
    .await
    .unwrap();
    let (feat_a, feat_b) = match (&dec_a[0], &dec_b[0]) {
        (DecodedMedia::Audio(a), DecodedMedia::Audio(b)) => (a, b),
        other => panic!("expected two DecodedMedia::Audio entries, got {other:?}"),
    };
    assert_eq!(feat_a.num_mel_bins, 80);
    assert_eq!(feat_a.num_frames, 25);
    assert_eq!(feat_a.audio_token_count, 13);
    assert_eq!(feat_a.content_hash, feat_b.content_hash);

    // Expanding into a text/vision-only model yields a clear diagnostic with decoded metadata.
    let err = expand_media_prompt_with(
        &text_a,
        dec_a,
        &test_vision_meta(),
        VisionPixelBounds::default(),
        |seg| Ok(seg.bytes().map(i32::from).collect()),
    )
    .unwrap_err();
    let msg_str = err.to_string();
    assert!(
        msg_str.contains("no audio encoder"),
        "unexpected audio diagnostic: {msg_str}"
    );
    assert!(msg_str.contains("25 mel frames"));
}

#[tokio::test]
async fn test_audio_url_ssrf_rejection_and_oversized_wav_rejection() {
    let client = reqwest::Client::new();
    let strict_policy = MediaSecurityPolicy::default();

    // 1. SSRF and local file:// paths must be blocked by MediaSecurityPolicy.
    for blocked_url in [
        "http://127.0.0.1:8080/secret.wav",
        "http://169.254.169.254/latest.wav",
        "http://localhost/internal.wav",
        "file:///etc/passwd",
    ] {
        let val = json!([
            {"type": "audio_url", "audio_url": {"url": blocked_url}}
        ]);
        let (text, media) = extract_content_and_media(Some(&val));
        assert!(text.contains(AUDIO_PLACEHOLDER));
        assert_eq!(media.len(), 1);
        let err = decode_media_part_with_policy(&media[0], &client, &strict_policy)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("blocked") || err.to_string().contains("disabled"),
            "expected SSRF/file rejection for {blocked_url}, got: {err}"
        );
    }

    // 2. Oversized base64 input_audio rejected before decoding (> MAX_AUDIO_BYTES).
    let oversized_part = AudioPart {
        url: None,
        format: Some("wav".to_string()),
        media_type: Some("audio/wav".to_string()),
        decoded_bytes: Some(MAX_AUDIO_BYTES + 1),
        raw_bytes: None,
        base64_data: Some("AAAA".to_string()),
    };
    let err = decode_audio_part(&oversized_part, &client)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("exceeds"));

    // 3. Oversized raw WAV buffer rejected against MAX_AUDIO_BYTES.
    let huge_raw = AudioPart {
        url: None,
        format: Some("wav".to_string()),
        media_type: Some("audio/wav".to_string()),
        decoded_bytes: None,
        raw_bytes: Some(vec![0u8; MAX_AUDIO_BYTES + 1]),
        base64_data: None,
    };
    let err = decode_audio_part(&huge_raw, &client).await.unwrap_err();
    assert!(err.to_string().contains("exceeds"));

    // 4. Unsupported audio codec format returns clear error.
    let mp3_part = AudioPart {
        url: None,
        format: Some("mp3".to_string()),
        media_type: Some("audio/mpeg".to_string()),
        decoded_bytes: Some(4),
        raw_bytes: None,
        base64_data: Some("AAAA".to_string()),
    };
    let err = decode_audio_part(&mp3_part, &client).await.unwrap_err();
    assert!(err.to_string().contains("unsupported audio format"));

    // 5. Streaming remote chunked bomb exceeding MAX_AUDIO_BYTES is aborted mid-stream.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut req_buf = [0u8; 512];
            let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut req_buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await;
            let chunk = vec![0u8; 1024 * 1024];
            let hdr = format!("{:x}\r\n", chunk.len());
            for _ in 0..35 {
                if sock.write_all(hdr.as_bytes()).await.is_err()
                    || sock.write_all(&chunk).await.is_err()
                    || sock.write_all(b"\r\n").await.is_err()
                {
                    break;
                }
            }
            let _ = sock.write_all(b"0\r\n\r\n").await;
        }
    });
    let allow_local = MediaSecurityPolicy {
        allowed_local_dirs: Vec::new(),
        allow_private_urls: true,
    };
    let remote_bomb = parse_audio_url(&format!("http://{addr}/huge.wav"), Some("wav"));
    let err = decode_audio_part_with_policy(
        &remote_bomb,
        &client,
        &allow_local,
        &AudioMelConfig::default(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("exceeds"));
    server.abort();
}

#[test]
fn test_deepseek_vl_uses_1d_rope_with_zero_mrope_delta() {
    let meta = VisionModelMetadata {
        arch: onecat_vision::VisionArch::DeepSeekVl,
        patch_size: 14,
        temporal_patch_size: 1,
        merge_size: 3,
        min_pixels: 544 * 544,
        max_pixels: 1024 * 42 * 42,
        max_image_tokens: 1024,
        max_image_edge: 0,
        vision_start_token_id: -1,
        vision_end_token_id: -1,
        image_token_id: 129_264,
        image_break_token_id: -1,
    };
    let text = format!("Describe:{VISION_PLACEHOLDER}Left or right?");
    let img_wide = RgbImage::solid(840, 420, [255, 0, 0]).unwrap();
    let prep = expand_media_prompt_with(
        &text,
        vec![DecodedMedia::Image {
            image: img_wide,
            bounds: VisionPixelBounds::default(),
        }],
        &meta,
        VisionPixelBounds::default(),
        |seg| Ok(seg.bytes().map(i32::from).collect()),
    )
    .unwrap();
    assert!(
        prep.mrope_positions.is_empty(),
        "DeepSeek-V4.1 uses pure 1D RoPE and must not attach 3D M-RoPE coordinates"
    );
    assert_eq!(prep.mrope_position_delta, 0);
    assert_eq!(prep.vision_images.len(), 1);
    // 840x420 -> 60x30 ViT patches -> 20x10 LLM grid -> 10*(20+1)+2 = 212 image tokens.
    assert_eq!(prep.vision_images[0].num_vision_tokens, 212);
    assert_eq!(
        prep.prompt_tokens.iter().filter(|&&t| t == 129_264).count(),
        212
    );
}

#[test]
fn validate_media_support_rejects_image_and_video_when_no_vision_tower_loaded() {
    let mk_img = |u: &str| ImagePart {
        url: Some(u.to_string()),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    };
    let img = MediaPart::Image {
        part: mk_img("https://example.com/a.png"),
        bounds: VisionPixelBounds::default(),
    };
    let vid = MediaPart::Video {
        frames: vec![mk_img("https://example.com/f0.png")],
        bounds: VisionPixelBounds::default(),
    };
    assert!(validate_media_support(&[], false, "text-only-model").is_ok());
    assert!(validate_media_support(std::slice::from_ref(&img), true, "vlm-model").is_ok());
    let err_img = validate_media_support(&[img], false, "text-only-model").unwrap_err();
    assert!(err_img.to_string().contains("vision_unsupported"));
    let err_vid = validate_media_support(&[vid], false, "text-only-model").unwrap_err();
    assert!(err_vid.to_string().contains("vision_unsupported"));
}

#[test]
fn test_mistral5_pixtral_2d_grid_and_unlimited_images() {
    let meta = VisionModelMetadata {
        arch: onecat_vision::VisionArch::MistralPixtral,
        patch_size: 14,
        temporal_patch_size: 1,
        merge_size: 2,
        min_pixels: 28 * 28,
        max_pixels: 1540 * 1540,
        max_image_tokens: 0,
        max_image_edge: 1540,
        vision_start_token_id: -1,
        vision_end_token_id: 13,
        image_token_id: 10,
        image_break_token_id: 12,
    };
    let bounds = VisionPixelBounds::default();
    let tok = |seg: &str| Ok(seg.bytes().map(i32::from).collect());
    // 56x84 image -> 2x3 merged grid -> [10,10,10,12, 10,10,10,13] (8 prompt tokens, 0 vision_start).
    let text = format!("Hi{VISION_PLACEHOLDER}!");
    let img = DecodedMedia::Image {
        image: RgbImage::solid(84, 56, [12, 34, 56]).unwrap(),
        bounds,
    };
    let prep = expand_media_prompt_with(&text, vec![img], &meta, bounds, tok).unwrap();
    assert_eq!(prep.mrope_position_delta, 0);
    assert_eq!(prep.vision_images[0].grid_thw, Some([1, 2, 3]));
    assert_eq!(prep.vision_images[0].num_vision_tokens, 8);
    assert_eq!(
        &prep.prompt_tokens[2..10],
        &[10, 10, 10, 12, 10, 10, 10, 13]
    );
    // 20 images in one request: zero image count cap.
    let text20 = (0..20).map(|_| VISION_PLACEHOLDER).collect::<String>();
    let imgs20 = (0..20)
        .map(|i| DecodedMedia::Image {
            image: RgbImage::solid(28, 28, [i as u8, 0, 0]).unwrap(),
            bounds,
        })
        .collect();
    let prep20 = expand_media_prompt_with(&text20, imgs20, &meta, bounds, tok).unwrap();
    assert_eq!(prep20.vision_images.len(), 20);
    assert_eq!(prep20.prompt_tokens.len(), 40);
}
