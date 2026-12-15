// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust Image Decoders (PPM, Raw RGB, Base64 Data URL, Auto-Detect) & FNV-1a Hashing.

use std::io::Cursor;

use anyhow::{Context, Result, bail};
use base64::Engine as _;

use crate::preprocess::RgbImage;

/// Hard per-axis image dimension cap enforced prior to allocating pixel buffers.
pub const MAX_IMAGE_DIM: u32 = 16_384;
/// Hard total pixel cap (`width * height <= 64M` pixels) enforced prior to decoding/resizing.
pub const MAX_IMAGE_PIXELS: u64 = 67_108_864;
const MAX_DECODE_ALLOC_BYTES: u64 = MAX_IMAGE_PIXELS * 4;

/// Validates image width/height against `MAX_IMAGE_DIM` and `MAX_IMAGE_PIXELS` before allocation.
pub(crate) fn validate_image_dims(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 {
        bail!("image dimensions must be non-zero (got {width}x{height})");
    }
    if width > MAX_IMAGE_DIM as usize || height > MAX_IMAGE_DIM as usize {
        bail!("image dimensions {width}x{height} exceed maximum allowed dimension {MAX_IMAGE_DIM}");
    }
    let pixels = (width as u64)
        .checked_mul(height as u64)
        .context("image pixel count overflow")?;
    if pixels > MAX_IMAGE_PIXELS {
        bail!(
            "image pixel count {pixels} ({width}x{height}) exceeds maximum allowed {MAX_IMAGE_PIXELS}"
        );
    }
    Ok(())
}

/// Decodes a `data:<mime>;base64,<payload>` URL or plain base64 string into raw bytes.
pub fn decode_base64_data_url(input: &str) -> Result<(Option<String>, Vec<u8>)> {
    let trimmed = input.trim();
    let (mime, b64_payload) = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest
            .split_once(";base64,")
            .context("data URL missing ';base64,' marker")?;
        (
            if meta.is_empty() {
                None
            } else {
                Some(meta.to_string())
            },
            payload,
        )
    } else {
        (None, trimmed)
    };
    let cleaned: String = b64_payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_bytes())
        .context("failed to decode base64 image payload")?;
    Ok((mime, bytes))
}

fn next_ppm_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    while *pos < bytes.len() {
        if bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        } else if bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if start == *pos {
        bail!("unexpected EOF while parsing PPM header");
    }
    Ok(&bytes[start..*pos])
}

fn parse_ppm_usize(bytes: &[u8], pos: &mut usize, field: &str) -> Result<usize> {
    let tok = next_ppm_token(bytes, pos)?;
    let s = std::str::from_utf8(tok).with_context(|| format!("invalid UTF-8 in PPM {field}"))?;
    s.parse::<usize>()
        .with_context(|| format!("invalid integer '{s}' in PPM {field}"))
}

/// Decodes a binary (`P6`) or ASCII (`P3`) Netpbm PPM image into `RgbImage`.
pub fn decode_ppm(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 0usize;
    let magic = next_ppm_token(bytes, &mut pos)?;
    let width = parse_ppm_usize(bytes, &mut pos, "width")?;
    let height = parse_ppm_usize(bytes, &mut pos, "height")?;
    let maxval = parse_ppm_usize(bytes, &mut pos, "maxval")?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 65535 {
        bail!("invalid PPM header: {width}x{height} maxval={maxval}");
    }
    validate_image_dims(width, height)?;
    let num_samples = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .context("PPM sample count overflow")?;

    match magic {
        b"P6" => {
            if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
                bail!("missing single whitespace delimiter after P6 maxval");
            }
            pos += 1;
            let payload = &bytes[pos..];
            if maxval <= 255 {
                if payload.len() < num_samples {
                    bail!(
                        "truncated P6 payload: got {}, need {num_samples}",
                        payload.len()
                    );
                }
                let data = if maxval == 255 {
                    payload[..num_samples].to_vec()
                } else {
                    payload[..num_samples]
                        .iter()
                        .map(|&v| (((v as usize) * 255 + maxval / 2) / maxval).min(255) as u8)
                        .collect()
                };
                RgbImage::new(width, height, data)
            } else {
                let need = num_samples * 2;
                if payload.len() < need {
                    bail!(
                        "truncated 16-bit P6 payload: got {}, need {need}",
                        payload.len()
                    );
                }
                let data = payload[..need]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| {
                        let v = u16::from_be_bytes([c[0], c[1]]) as usize;
                        ((v * 255 + maxval / 2) / maxval).min(255) as u8
                    })
                    .collect();
                RgbImage::new(width, height, data)
            }
        }
        b"P3" => {
            let remaining = bytes.len().saturating_sub(pos);
            if remaining < num_samples {
                bail!("truncated P3 payload: got {remaining} bytes, need at least {num_samples}");
            }
            let mut data = Vec::with_capacity(num_samples);
            for _ in 0..num_samples {
                let v = parse_ppm_usize(bytes, &mut pos, "sample")?;
                let scaled = if maxval == 255 {
                    v.min(255) as u8
                } else {
                    ((v * 255 + maxval / 2) / maxval).min(255) as u8
                };
                data.push(scaled);
            }
            RgbImage::new(width, height, data)
        }
        other => bail!(
            "unsupported PPM magic '{}' (expected P6 or P3)",
            String::from_utf8_lossy(other)
        ),
    }
}

/// Wraps raw interleaved RGB bytes (`[height, width, 3]`) into `RgbImage`.
pub fn decode_raw_rgb(bytes: &[u8], width: usize, height: usize) -> Result<RgbImage> {
    validate_image_dims(width, height)?;
    RgbImage::new(width, height, bytes.to_vec())
}

/// FNV-1a 64-bit hash over an arbitrary byte slice.
#[inline]
pub fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 14695981039346656037;
    const PRIME: u64 = 1099511628211;
    let mut h = OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// FNV-1a 64-bit content hash for an `RgbImage` (dimensions + RGB payload).
pub fn fnv1a_64_image(img: &RgbImage) -> u64 {
    const OFFSET: u64 = 14695981039346656037;
    const PRIME: u64 = 1099511628211;
    let mut h = OFFSET;
    for b in (img.width as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    for b in (img.height as u64).to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    for &b in &img.data {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

enum ImageDecodeFailure {
    Limit(String),
    Other(String),
}

fn default_image_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    limits
}

fn decode_via_image_crate(bytes: &[u8]) -> std::result::Result<RgbImage, ImageDecodeFailure> {
    let mut probe = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ImageDecodeFailure::Other(e.to_string()))?;
    probe.limits(default_image_limits());
    let (w, h) = match probe.into_dimensions() {
        Ok(dims) => dims,
        Err(image::ImageError::Limits(e)) => {
            return Err(ImageDecodeFailure::Limit(format!(
                "image exceeds decode limits: {e}"
            )));
        }
        Err(e) => return Err(ImageDecodeFailure::Other(e.to_string())),
    };
    validate_image_dims(w as usize, h as usize)
        .map_err(|e| ImageDecodeFailure::Limit(e.to_string()))?;

    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ImageDecodeFailure::Other(e.to_string()))?;
    reader.limits(default_image_limits());
    let dyn_img = match reader.decode() {
        Ok(img) => img,
        Err(image::ImageError::Limits(e)) => {
            return Err(ImageDecodeFailure::Limit(format!(
                "image exceeds decode limits: {e}"
            )));
        }
        Err(e) => return Err(ImageDecodeFailure::Other(e.to_string())),
    };
    let rgb = dyn_img.to_rgb8();
    let (rw, rh) = (rgb.width() as usize, rgb.height() as usize);
    validate_image_dims(rw, rh).map_err(|e| ImageDecodeFailure::Limit(e.to_string()))?;
    RgbImage::new(rw, rh, rgb.into_raw()).map_err(|e| ImageDecodeFailure::Other(e.to_string()))
}

/// Auto-detects PPM (`P6`/`P3`), PNG, JPEG, WebP, BMP, or GIF via `image`, or decodes
/// raw interleaved RGB when `raw_dims` is supplied.
pub fn decode_image_bytes(bytes: &[u8], raw_dims: Option<(usize, usize)>) -> Result<RgbImage> {
    if bytes.len() >= 2 && bytes[0] == b'P' && (bytes[1] == b'6' || bytes[1] == b'3') {
        return decode_ppm(bytes);
    }
    let img_err = match decode_via_image_crate(bytes) {
        Ok(rgb) => return Ok(rgb),
        Err(ImageDecodeFailure::Limit(msg)) => bail!("{msg}"),
        Err(ImageDecodeFailure::Other(msg)) => msg,
    };
    if let Some((w, h)) = raw_dims {
        return decode_raw_rgb(bytes, w, h);
    }
    bail!(
        "unrecognized or corrupt image bytes (len={}): {img_err}",
        bytes.len()
    )
}

/// Decodes a base64 data URL (or plain base64) carrying PNG/JPEG/WebP/BMP/GIF/PPM or raw RGB.
pub fn decode_image_data_url(
    url_or_b64: &str,
    raw_dims: Option<(usize, usize)>,
) -> Result<RgbImage> {
    let (_mime, bytes) = decode_base64_data_url(url_or_b64)?;
    decode_image_bytes(&bytes, raw_dims)
}
