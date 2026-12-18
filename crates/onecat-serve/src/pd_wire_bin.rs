// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Zero-Bloat Binary Wire Codec for `/v1/internal/pd/prefill`.
//
// Avoids `serde_json`'s ~3.8x ASCII integer-array expansion on decoded RGB pixel payloads
// (`Vec<u8>`) and 2x expansion on long `prompt_tokens` / `mrope_positions` arrays while
// staying 100% pure safe Rust with zero additional crate dependencies.

use anyhow::{Context, Result, bail};
use onecat_engine::PdPrefillRequest;
use onecat_engine::pd_wire::{PdRgbImageWire, PdSamplingWire, PdVisionImageWire};
use serde::{Deserialize, Serialize};

/// Content-Type for binary-framed `/v1/internal/pd/prefill` payloads.
pub(crate) const PD_PREFILL_BIN_CONTENT_TYPE: &str = "application/vnd.1cat.pd-prefill+bin";
/// 4-byte framing magic identifying a binary `PdPrefillRequest` payload.
pub(crate) const PD_PREFILL_BIN_MAGIC: &[u8; 4] = b"1CPD";
const PD_PREFILL_BIN_VERSION: u8 = 1;
const PD_PREFILL_BIN_HEADER_LEN: usize = 12;

/// Minimum internal body ceiling for `/v1/internal/pd/prefill` (512 MiB).
/// Covers the full `MAX_REQUEST_DECODED_BYTES` (256 MiB RGB) + 1M prompt tokens + M-RoPE
/// positions with generous headroom even when the public `--max-body-mb` is smaller.
pub(crate) const PD_INTERNAL_MIN_MAX_BODY_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
struct PdRgbImageBinMeta {
    width: usize,
    height: usize,
    rgb_len: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct PdVisionImageBinMeta {
    image: PdRgbImageBinMeta,
    video_frames: Vec<PdRgbImageBinMeta>,
    grid_thw: Option<[i32; 3]>,
    content_hash: u64,
    token_offset: usize,
    num_vision_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct PdPrefillBinMeta {
    decode_instance_id: u64,
    prompt_tokens_len: usize,
    vision_images: Vec<PdVisionImageBinMeta>,
    mrope_positions_len: Option<usize>,
    mrope_position_delta: i32,
    sampling: PdSamplingWire,
    first_token_bitmask_len: Option<usize>,
    decode_cached_blocks: usize,
}

/// Encodes `PdPrefillRequest` into a compact binary frame (`1CPD` v1):
/// `[4B magic][1B ver][3B reserved][4B meta_len LE][meta JSON][prompt_tokens LE][mrope LE][bitmask LE][raw RGB bytes]`.
pub(crate) fn encode_pd_prefill_bin(req: &PdPrefillRequest) -> Result<Vec<u8>> {
    let mut rgb_total_bytes = 0usize;
    let mut vision_meta = Vec::with_capacity(req.vision_images.len());
    for img in &req.vision_images {
        rgb_total_bytes = rgb_total_bytes
            .checked_add(img.image.rgb_bytes.len())
            .context("PD binary frame RGB byte count overflow")?;
        let mut frames = Vec::with_capacity(img.video_frames.len());
        for f in &img.video_frames {
            rgb_total_bytes = rgb_total_bytes
                .checked_add(f.rgb_bytes.len())
                .context("PD binary frame video RGB byte count overflow")?;
            frames.push(PdRgbImageBinMeta {
                width: f.width,
                height: f.height,
                rgb_len: f.rgb_bytes.len(),
            });
        }
        vision_meta.push(PdVisionImageBinMeta {
            image: PdRgbImageBinMeta {
                width: img.image.width,
                height: img.image.height,
                rgb_len: img.image.rgb_bytes.len(),
            },
            video_frames: frames,
            grid_thw: img.grid_thw,
            content_hash: img.content_hash,
            token_offset: img.token_offset,
            num_vision_tokens: img.num_vision_tokens,
        });
    }

    let meta = PdPrefillBinMeta {
        decode_instance_id: req.decode_instance_id,
        prompt_tokens_len: req.prompt_tokens.len(),
        vision_images: vision_meta,
        mrope_positions_len: req.mrope_positions.as_ref().map(Vec::len),
        mrope_position_delta: req.mrope_position_delta,
        sampling: req.sampling.clone(),
        first_token_bitmask_len: req.first_token_bitmask.as_ref().map(Vec::len),
        decode_cached_blocks: req.decode_cached_blocks,
    };
    let meta_bytes =
        serde_json::to_vec(&meta).context("failed serializing PD prefill binary metadata")?;
    let meta_len = u32::try_from(meta_bytes.len())
        .context("PD prefill binary metadata exceeds u32::MAX bytes")?;

    let prompt_bytes = req
        .prompt_tokens
        .len()
        .checked_mul(4)
        .context("PD binary frame prompt_tokens byte count overflow")?;
    let mrope_bytes = req
        .mrope_positions
        .as_ref()
        .map_or(0, Vec::len)
        .checked_mul(12)
        .context("PD binary frame mrope_positions byte count overflow")?;
    let bitmask_bytes = req
        .first_token_bitmask
        .as_ref()
        .map_or(0, Vec::len)
        .checked_mul(4)
        .context("PD binary frame bitmask byte count overflow")?;
    let total_len = PD_PREFILL_BIN_HEADER_LEN
        .checked_add(meta_bytes.len())
        .and_then(|v| v.checked_add(prompt_bytes))
        .and_then(|v| v.checked_add(mrope_bytes))
        .and_then(|v| v.checked_add(bitmask_bytes))
        .and_then(|v| v.checked_add(rgb_total_bytes))
        .context("PD binary frame total size overflow")?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(PD_PREFILL_BIN_MAGIC);
    out.push(PD_PREFILL_BIN_VERSION);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&meta_len.to_le_bytes());
    out.extend_from_slice(&meta_bytes);
    for &tok in &req.prompt_tokens {
        out.extend_from_slice(&tok.to_le_bytes());
    }
    if let Some(ref mrope) = req.mrope_positions {
        for pos in mrope {
            out.extend_from_slice(&pos[0].to_le_bytes());
            out.extend_from_slice(&pos[1].to_le_bytes());
            out.extend_from_slice(&pos[2].to_le_bytes());
        }
    }
    if let Some(ref mask) = req.first_token_bitmask {
        for &word in mask {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    for img in &req.vision_images {
        out.extend_from_slice(&img.image.rgb_bytes);
        for f in &img.video_frames {
            out.extend_from_slice(&f.rgb_bytes);
        }
    }
    Ok(out)
}

fn take_slice<'a>(buf: &'a [u8], cursor: &mut usize, len: usize, field: &str) -> Result<&'a [u8]> {
    let end = cursor
        .checked_add(len)
        .with_context(|| format!("PD binary frame offset overflow while reading {field}"))?;
    let slice = buf.get(*cursor..end).with_context(|| {
        format!(
            "PD binary frame truncated while reading {field}: need {len} bytes at offset {}, total {}",
            *cursor,
            buf.len()
        )
    })?;
    *cursor = end;
    Ok(slice)
}

/// Decodes a `1CPD` v1 binary frame back into `PdPrefillRequest`.
pub(crate) fn decode_pd_prefill_bin(bytes: &[u8]) -> Result<PdPrefillRequest> {
    if bytes.len() < PD_PREFILL_BIN_HEADER_LEN {
        bail!(
            "PD binary frame too short: {} bytes (need at least {PD_PREFILL_BIN_HEADER_LEN})",
            bytes.len()
        );
    }
    if &bytes[..4] != PD_PREFILL_BIN_MAGIC {
        bail!("invalid PD binary frame magic");
    }
    let version = bytes[4];
    if version != PD_PREFILL_BIN_VERSION {
        bail!("unsupported PD binary frame version {version} (expected {PD_PREFILL_BIN_VERSION})");
    }
    let meta_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let mut cursor = PD_PREFILL_BIN_HEADER_LEN;
    let meta_slice = take_slice(bytes, &mut cursor, meta_len, "meta_json")?;
    let meta: PdPrefillBinMeta =
        serde_json::from_slice(meta_slice).context("invalid PD binary frame metadata JSON")?;

    let prompt_bytes = meta
        .prompt_tokens_len
        .checked_mul(4)
        .context("prompt_tokens byte length overflow")?;
    let prompt_raw = take_slice(bytes, &mut cursor, prompt_bytes, "prompt_tokens")?;
    let mut prompt_tokens = Vec::with_capacity(meta.prompt_tokens_len);
    for chunk in prompt_raw.chunks_exact(4) {
        prompt_tokens.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let mrope_positions = match meta.mrope_positions_len {
        Some(n) => {
            let mrope_bytes = n
                .checked_mul(12)
                .context("mrope_positions length overflow")?;
            let raw = take_slice(bytes, &mut cursor, mrope_bytes, "mrope_positions")?;
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(12) {
                out.push([
                    i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    i32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                ]);
            }
            Some(out)
        }
        None => None,
    };

    let first_token_bitmask = match meta.first_token_bitmask_len {
        Some(n) => {
            let mask_bytes = n.checked_mul(4).context("first_token_bitmask overflow")?;
            let raw = take_slice(bytes, &mut cursor, mask_bytes, "first_token_bitmask")?;
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(4) {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Some(out)
        }
        None => None,
    };

    let mut vision_images = Vec::with_capacity(meta.vision_images.len());
    for img_meta in meta.vision_images {
        let rgb = take_slice(
            bytes,
            &mut cursor,
            img_meta.image.rgb_len,
            "image.rgb_bytes",
        )?;
        let mut video_frames = Vec::with_capacity(img_meta.video_frames.len());
        for f_meta in img_meta.video_frames {
            let f_rgb = take_slice(bytes, &mut cursor, f_meta.rgb_len, "video_frame.rgb_bytes")?;
            video_frames.push(PdRgbImageWire {
                width: f_meta.width,
                height: f_meta.height,
                rgb_bytes: f_rgb.to_vec(),
            });
        }
        vision_images.push(PdVisionImageWire {
            image: PdRgbImageWire {
                width: img_meta.image.width,
                height: img_meta.image.height,
                rgb_bytes: rgb.to_vec(),
            },
            video_frames,
            grid_thw: img_meta.grid_thw,
            content_hash: img_meta.content_hash,
            token_offset: img_meta.token_offset,
            num_vision_tokens: img_meta.num_vision_tokens,
        });
    }

    if cursor != bytes.len() {
        bail!(
            "PD binary frame has {} trailing unconsumed bytes",
            bytes.len().saturating_sub(cursor)
        );
    }

    Ok(PdPrefillRequest {
        decode_instance_id: meta.decode_instance_id,
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta: meta.mrope_position_delta,
        sampling: meta.sampling,
        first_token_bitmask,
        decode_cached_blocks: meta.decode_cached_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_engine::SamplingParams;

    fn sample_multimodal_req() -> PdPrefillRequest {
        let rgb_main: Vec<u8> = (0..(64 * 64 * 3)).map(|i| (i % 251) as u8).collect();
        let rgb_frame: Vec<u8> = (0..(16 * 16 * 3)).map(|i| ((i * 7) % 256) as u8).collect();
        PdPrefillRequest {
            decode_instance_id: 0xABCD_1234_5678_90EF,
            prompt_tokens: (1000..1512).collect(),
            vision_images: vec![PdVisionImageWire {
                image: PdRgbImageWire {
                    width: 64,
                    height: 64,
                    rgb_bytes: rgb_main,
                },
                video_frames: vec![PdRgbImageWire {
                    width: 16,
                    height: 16,
                    rgb_bytes: rgb_frame,
                }],
                grid_thw: Some([1, 4, 4]),
                content_hash: 0xCAFE_BABE_1234_5678,
                token_offset: 12,
                num_vision_tokens: 16,
            }],
            mrope_positions: Some(vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]]),
            mrope_position_delta: -7,
            sampling: PdSamplingWire::from_params(&SamplingParams {
                temperature: 0.8,
                top_p: 0.95,
                repetition_penalty: 1.05,
                logit_bias: vec![(17, -1.5)],
                ..SamplingParams::default()
            }),
            first_token_bitmask: Some(vec![0xFFFF_0001, 0x0000_00F0]),
            decode_cached_blocks: 32,
        }
    }

    #[test]
    fn binary_frame_roundtrip_is_bit_exact_and_much_smaller_than_json() {
        let req = sample_multimodal_req();
        let bin = encode_pd_prefill_bin(&req).expect("encode binary");
        let json = serde_json::to_vec(&req).expect("encode json");
        // JSON expands Vec<u8> to ~3.7x ASCII integers; binary keeps raw RGB at 1.0x.
        assert!(
            bin.len() * 3 < json.len(),
            "expected binary ({}) to be <1/3 of JSON ({})",
            bin.len(),
            json.len()
        );

        let decoded = decode_pd_prefill_bin(&bin).expect("decode binary");
        assert_eq!(decoded.decode_instance_id, req.decode_instance_id);
        assert_eq!(decoded.prompt_tokens, req.prompt_tokens);
        assert_eq!(decoded.mrope_positions, req.mrope_positions);
        assert_eq!(decoded.mrope_position_delta, req.mrope_position_delta);
        assert_eq!(decoded.first_token_bitmask, req.first_token_bitmask);
        assert_eq!(decoded.decode_cached_blocks, req.decode_cached_blocks);
        assert_eq!(decoded.vision_images.len(), 1);
        assert_eq!(
            decoded.vision_images[0].image.rgb_bytes,
            req.vision_images[0].image.rgb_bytes
        );
        assert_eq!(
            decoded.vision_images[0].video_frames[0].rgb_bytes,
            req.vision_images[0].video_frames[0].rgb_bytes
        );
        assert_eq!(decoded.vision_images[0].grid_thw, Some([1, 4, 4]));
        assert_eq!(
            decoded.vision_images[0].content_hash,
            req.vision_images[0].content_hash
        );
    }

    #[test]
    fn binary_frame_rejects_bad_magic_version_truncation_and_trailing_bytes() {
        let req = sample_multimodal_req();
        let bin = encode_pd_prefill_bin(&req).expect("encode");

        assert!(decode_pd_prefill_bin(&bin[..8]).is_err());

        let mut bad_magic = bin.clone();
        bad_magic[0] = b'X';
        assert!(decode_pd_prefill_bin(&bad_magic).is_err());

        let mut bad_ver = bin.clone();
        bad_ver[4] = 99;
        assert!(decode_pd_prefill_bin(&bad_ver).is_err());

        assert!(decode_pd_prefill_bin(&bin[..bin.len() - 1]).is_err());

        let mut trailing = bin.clone();
        trailing.push(0);
        assert!(decode_pd_prefill_bin(&trailing).is_err());
    }
}
