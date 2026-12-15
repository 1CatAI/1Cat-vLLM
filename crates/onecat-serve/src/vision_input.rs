// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Multimodal image/video extraction, bounded async decode pool,
// SSRF-pinned streaming HTTP fetch, FNV-1a content hashing, smart-resize token budgeting,
// and 3D M-RoPE prompt expansion (0 unsafe).

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use futures::future::try_join_all;
use onecat_engine::VisionImageInput;
use onecat_vision::{
    MAX_IMAGE_PIXELS, RgbImage, VisionModelMetadata, build_mrope_3d_positions,
    decode_base64_data_url, decode_image_bytes, fnv1a_64_image, resize_rgb_bilinear,
    smart_resize_grid,
};
use tokio::sync::Semaphore;

use crate::ServeState;
use crate::chat_template::{ImagePart, TemplateMessage};
use crate::media_policy::{
    MediaSecurityPolicy, parse_and_validate_remote_media_url, validate_local_media_path,
    validate_resolved_addrs,
};

#[path = "audio_input.rs"]
mod audio_input;

pub use crate::chat_template::{
    MediaPart, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER, VisionPixelBounds, extract_content_and_media,
    parse_video_part,
};
pub use audio_input::{
    AUDIO_PLACEHOLDER, AudioPart, decode_audio_part, decode_audio_part_with_policy,
    parse_audio_part, parse_audio_url, unsupported_audio_encoder_error,
};
pub use onecat_vision::{AudioFeatures, AudioMelConfig, MAX_AUDIO_BYTES};

/// Safety cap on fetched/decoded single media frame payloads & max concurrent CPU decode tasks.
/// Note: there is intentionally NO cap on the number of images or frames per prompt.
const MAX_IMAGE_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Hard per-request cap on total decoded RGB pixel bytes (256 MiB) preventing decompression-bomb OOM.
pub const MAX_REQUEST_DECODED_BYTES: usize = 256 * 1024 * 1024;
/// Maximum concurrent remote media fetches/decodes per request.
const MEDIA_FETCH_CONCURRENCY: usize = 4;
/// Maximum client-supplied `max_pixels` ceiling (16M pixels = 4096x4096) unless model default exceeds it.
const MAX_CLIENT_PIXELS_CEILING: usize = 16_777_216;
pub const VISION_DECODE_MAX_CONCURRENCY: usize = 8;

static VISION_DECODE_SEMAPHORE: OnceLock<Arc<Semaphore>> = OnceLock::new();

#[inline]
pub fn vision_decode_semaphore() -> Arc<Semaphore> {
    Arc::clone(
        VISION_DECODE_SEMAPHORE
            .get_or_init(|| Arc::new(Semaphore::new(VISION_DECODE_MAX_CONCURRENCY))),
    )
}

pub(super) async fn run_bounded_blocking<F, T>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    let _permit = vision_decode_semaphore()
        .acquire_owned()
        .await
        .map_err(|_| anyhow::anyhow!("vision decode semaphore closed"))?;
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| anyhow::anyhow!("vision decode blocking task failed: {e}"))?
}

pub(super) fn check_payload_size_capped(label: &str, len: usize, max_bytes: usize) -> Result<()> {
    if len > max_bytes {
        bail!("{label} ({len} bytes) exceeds {max_bytes}-byte limit");
    }
    Ok(())
}

fn check_payload_size(label: &str, len: usize) -> Result<()> {
    check_payload_size_capped(label, len, MAX_IMAGE_PAYLOAD_BYTES)
}

pub(super) fn reserve_decoded_bytes(budget: &AtomicUsize, add: usize, cap: usize) -> Result<()> {
    let mut cur = budget.load(Ordering::Acquire);
    loop {
        let next = cur
            .checked_add(add)
            .ok_or_else(|| anyhow::anyhow!("decoded media byte count overflow"))?;
        if next > cap {
            bail!("total decoded media bytes ({next}) exceeds {cap}-byte per-request limit");
        }
        match budget.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(()),
            Err(observed) => cur = observed,
        }
    }
}

impl VisionPixelBounds {
    pub fn apply_to(self, meta: &VisionModelMetadata) -> Result<VisionModelMetadata> {
        let mut out = *meta;
        let factor = out
            .patch_size
            .checked_mul(out.merge_size)
            .context("factor overflow")?;
        let floor_px = factor.checked_mul(factor).context("floor_px overflow")?;
        let ceil_px = meta
            .max_pixels
            .max(MAX_CLIENT_PIXELS_CEILING)
            .min(MAX_IMAGE_PIXELS as usize);
        if let (Some(lo), Some(hi)) = (self.min_pixels, self.max_pixels)
            && lo > hi
        {
            bail!("min_pixels ({lo}) must be <= max_pixels ({hi})");
        }
        if let Some(lo) = self.min_pixels {
            if lo < floor_px {
                bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
            }
            out.min_pixels = lo.min(ceil_px);
        }
        if let Some(hi) = self.max_pixels {
            out.max_pixels = hi.min(ceil_px);
        }
        if out.min_pixels > out.max_pixels {
            bail!(
                "min_pixels ({}) must be <= max_pixels ({})",
                out.min_pixels,
                out.max_pixels
            );
        }
        Ok(out)
    }
}

/// Decoded multimodal media item ready for smart-resize, hashing, token expansion, and 3D M-RoPE.
#[derive(Debug, Clone)]
pub enum DecodedMedia {
    Image {
        image: RgbImage,
        bounds: VisionPixelBounds,
    },
    Video {
        frames: Vec<RgbImage>,
        bounds: VisionPixelBounds,
    },
    Audio(AudioFeatures),
}

/// Fully expanded multimodal prompt ready for `OnecatEngine::submit_multimodal_mrope_with_delta`.
#[derive(Debug, Clone)]
pub struct PreparedMultimodalPrompt {
    pub prompt_tokens: Vec<i32>,
    pub vision_images: Vec<VisionImageInput>,
    pub mrope_positions: Vec<[i32; 3]>,
    pub mrope_position_delta: i32,
}

#[inline]
pub fn has_images(msgs: &[TemplateMessage]) -> bool {
    msgs.iter().any(|m| !m.images.is_empty())
}

#[inline]
pub fn has_media(msgs: &[TemplateMessage]) -> bool {
    msgs.iter()
        .any(|m| !m.media.is_empty() || !m.images.is_empty())
}

pub fn collect_message_images(msgs: &[TemplateMessage]) -> Vec<&ImagePart> {
    msgs.iter().flat_map(|m| m.images.iter()).collect()
}

fn push_message_media(m: &TemplateMessage, out: &mut Vec<MediaPart>) {
    if !m.media.is_empty() {
        out.extend(m.media.iter().cloned());
    } else {
        for img in &m.images {
            out.push(MediaPart::Image {
                part: img.clone(),
                bounds: VisionPixelBounds::default(),
            });
        }
    }
}

/// Collects all ordered `MediaPart`s across messages (images + videos + per-part pixel bounds),
/// falling back to `m.images` for messages constructed directly without populating `m.media`.
pub fn collect_message_media(msgs: &[TemplateMessage]) -> Vec<MediaPart> {
    let mut out = Vec::new();
    for m in msgs {
        push_message_media(m, &mut out);
    }
    out
}

/// Collects `MediaPart`s following an optional rendered message index order (e.g., Qwen4's
/// reordered `tool` messages) so placeholder positions match extracted media 1:1.
pub fn collect_message_media_ordered(
    msgs: &[TemplateMessage],
    order: Option<&[usize]>,
) -> Vec<MediaPart> {
    let Some(indices) = order else {
        return collect_message_media(msgs);
    };
    let mut out = Vec::new();
    for &idx in indices {
        if let Some(m) = msgs.get(idx) {
            push_message_media(m, &mut out);
        }
    }
    out
}

async fn decode_bytes_blocking(bytes: Vec<u8>, label: String) -> Result<RgbImage> {
    run_bounded_blocking(move || {
        decode_image_bytes(&bytes, None).with_context(|| format!("failed to decode {label}"))
    })
    .await
}

async fn decode_base64_blocking(b64: String) -> Result<RgbImage> {
    run_bounded_blocking(move || {
        let bytes = if b64.bytes().any(|b| b.is_ascii_whitespace()) {
            let cleaned: Vec<u8> = b64.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
            base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .context("failed to decode base64 image payload")?
        } else {
            base64::engine::general_purpose::STANDARD
                .decode(&b64)
                .context("failed to decode base64 image payload")?
        };
        check_payload_size("base64 image payload", bytes.len())?;
        decode_image_bytes(&bytes, None).context("failed to decode base64 image payload")
    })
    .await
}

pub(super) fn is_http_scheme(url: &str) -> bool {
    url.as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"))
        || url
            .as_bytes()
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"https://"))
}

/// Fetches a remote `http(s)://` media payload with DNS-rebinding pinning, no HTTP redirects,
/// and streaming byte-cap enforcement (`max_bytes`, even for chunked bodies).
pub(super) async fn fetch_remote_media_bytes_capped(
    url: &str,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    max_bytes: usize,
    kind: &str,
) -> Result<Vec<u8>> {
    let validated = parse_and_validate_remote_media_url(url, policy)?;
    let mut resp = if !policy.allow_private_urls {
        let mut builder = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none());
        if validated.literal_ip.is_none() {
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((validated.host.as_str(), validated.port))
                    .await
                    .with_context(|| {
                        format!(
                            "failed to resolve remote media host '{}:{}'",
                            validated.host, validated.port
                        )
                    })?
                    .collect();
            validate_resolved_addrs(&validated.host, &addrs, policy)?;
            builder = builder.resolve_to_addrs(&validated.host, &addrs);
        }
        let pinned = builder
            .build()
            .context("failed to build pinned HTTP client for remote media fetch")?;
        pinned
            .get(validated.url.clone())
            .send()
            .await
            .with_context(|| format!("failed to fetch remote {kind} URL '{url}'"))?
    } else {
        http.get(validated.url.clone())
            .send()
            .await
            .with_context(|| format!("failed to fetch remote {kind} URL '{url}'"))?
    };

    if resp.status().is_redirection() {
        bail!(
            "remote {kind} URL '{url}' returned HTTP {} redirect (automatic redirects are disabled)",
            resp.status().as_u16()
        );
    }
    if !resp.status().is_success() {
        bail!(
            "remote {kind} URL '{url}' returned HTTP {}",
            resp.status().as_u16()
        );
    }
    let label = format!("remote {kind} '{url}'");
    if let Some(len) = resp.content_length() {
        let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
        check_payload_size_capped(&label, len_usize, max_bytes)?;
    }

    let init_cap = resp
        .content_length()
        .and_then(|n| usize::try_from(n).ok())
        .map_or(0, |n| n.min(max_bytes));
    let mut bytes = Vec::with_capacity(init_cap);
    while let Some(chunk) = resp
        .chunk()
        .await
        .with_context(|| format!("failed to read remote {kind} body '{url}'"))?
    {
        let next_len = bytes.len().saturating_add(chunk.len());
        check_payload_size_capped(&label, next_len, max_bytes)?;
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn fetch_remote_media_bytes(
    url: &str,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
) -> Result<Vec<u8>> {
    fetch_remote_media_bytes_capped(url, http, policy, MAX_IMAGE_PAYLOAD_BYTES, "image").await
}

/// Decodes one `ImagePart` off the Tokio worker pool using the default strict security policy.
pub async fn decode_image_part(part: &ImagePart, http: &reqwest::Client) -> Result<RgbImage> {
    decode_image_part_with_policy(part, http, &MediaSecurityPolicy::default()).await
}

/// Decodes one `ImagePart` enforcing `policy` for remote `http(s)://` SSRF and `file://` allowlist.
pub async fn decode_image_part_with_policy(
    part: &ImagePart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
) -> Result<RgbImage> {
    if let Some(ref raw) = part.raw_bytes {
        check_payload_size("base64 image payload", raw.len())?;
        return decode_bytes_blocking(raw.clone(), "base64 image payload".into()).await;
    }
    if let Some(ref b64) = part.base64_data {
        let est = part
            .decoded_bytes
            .unwrap_or_else(|| (b64.len() / 4).saturating_mul(3).saturating_add(3));
        check_payload_size("base64 image payload", est)?;
        return decode_base64_blocking(b64.clone()).await;
    }
    let Some(ref url) = part.url else {
        bail!("image block has neither valid base64 image data nor an image URL");
    };
    if url.starts_with("data:") {
        if let Some((_, payload)) = url.split_once(";base64,") {
            let est = (payload.len() / 4).saturating_mul(3).saturating_add(3);
            check_payload_size("data URL image payload", est)?;
        }
        let owned_url = url.clone();
        return run_bounded_blocking(move || {
            let (_mime, bytes) =
                decode_base64_data_url(&owned_url).context("failed to decode image data URL")?;
            check_payload_size("data URL image payload", bytes.len())?;
            decode_image_bytes(&bytes, None).context("failed to decode image data URL")
        })
        .await;
    }
    if is_http_scheme(url) {
        let bytes = fetch_remote_media_bytes(url, http, policy).await?;
        return decode_bytes_blocking(bytes, format!("remote image '{url}'")).await;
    }
    if let Some(path) = url.strip_prefix("file://") {
        let safe_path = validate_local_media_path(path, policy)?;
        let meta = tokio::fs::metadata(&safe_path)
            .await
            .with_context(|| format!("failed to stat local image '{path}'"))?;
        let file_len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
        check_payload_size(&format!("local image '{path}'"), file_len)?;
        let bytes = tokio::fs::read(&safe_path)
            .await
            .with_context(|| format!("failed to read local image '{path}'"))?;
        check_payload_size(&format!("local image '{path}'"), bytes.len())?;
        return decode_bytes_blocking(bytes, format!("local image '{path}'")).await;
    }
    bail!("unsupported image URL scheme '{url}' (expected data:, http://, https://, or file://)")
}

async fn decode_image_part_bounded(
    part: &ImagePart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    fetch_sem: &Semaphore,
    decoded_budget: &AtomicUsize,
    max_decoded_bytes: usize,
) -> Result<RgbImage> {
    if decoded_budget.load(Ordering::Acquire) >= max_decoded_bytes {
        bail!("total decoded media bytes exceeds {max_decoded_bytes}-byte per-request limit");
    }
    let _permit = fetch_sem
        .acquire()
        .await
        .map_err(|_| anyhow::anyhow!("media fetch semaphore closed"))?;
    if decoded_budget.load(Ordering::Acquire) >= max_decoded_bytes {
        bail!("total decoded media bytes exceeds {max_decoded_bytes}-byte per-request limit");
    }
    let img = decode_image_part_with_policy(part, http, policy).await?;
    reserve_decoded_bytes(decoded_budget, img.data.len(), max_decoded_bytes)?;
    Ok(img)
}

async fn decode_media_part_bounded(
    part: &MediaPart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    fetch_sem: &Semaphore,
    decoded_budget: &AtomicUsize,
    max_decoded_bytes: usize,
) -> Result<DecodedMedia> {
    match part {
        MediaPart::Image { part, bounds } => Ok(DecodedMedia::Image {
            image: decode_image_part_bounded(
                part,
                http,
                policy,
                fetch_sem,
                decoded_budget,
                max_decoded_bytes,
            )
            .await?,
            bounds: *bounds,
        }),
        MediaPart::Video { frames, bounds } => {
            if frames.is_empty() {
                bail!("video content part contains zero frames");
            }
            let decoded = try_join_all(frames.iter().map(|f| {
                decode_image_part_bounded(
                    f,
                    http,
                    policy,
                    fetch_sem,
                    decoded_budget,
                    max_decoded_bytes,
                )
            }))
            .await?;
            Ok(DecodedMedia::Video {
                frames: decoded,
                bounds: *bounds,
            })
        }
        MediaPart::Audio(audio) => Ok(DecodedMedia::Audio(
            audio_input::decode_audio_part_bounded(
                audio,
                http,
                policy,
                fetch_sem,
                decoded_budget,
                max_decoded_bytes,
            )
            .await?,
        )),
    }
}

/// Decodes a batch of `MediaPart`s with bounded concurrency (`MEDIA_FETCH_CONCURRENCY`) and a
/// strict total decoded-RGB-bytes ceiling (`max_decoded_bytes`).
pub async fn decode_media_parts_with_budget(
    media_parts: &[MediaPart],
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    max_decoded_bytes: usize,
) -> Result<Vec<DecodedMedia>> {
    let fetch_sem = Semaphore::new(MEDIA_FETCH_CONCURRENCY);
    let decoded_budget = AtomicUsize::new(0);
    try_join_all(media_parts.iter().map(|p| {
        decode_media_part_bounded(
            p,
            http,
            policy,
            &fetch_sem,
            &decoded_budget,
            max_decoded_bytes,
        )
    }))
    .await
}

/// Decodes one `MediaPart` (static image or multi-frame video clip) using default security policy.
pub async fn decode_media_part(part: &MediaPart, http: &reqwest::Client) -> Result<DecodedMedia> {
    decode_media_part_with_policy(part, http, &MediaSecurityPolicy::default()).await
}

/// Decodes one `MediaPart` enforcing `policy` on all image/video frame URLs and local paths.
pub async fn decode_media_part_with_policy(
    part: &MediaPart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
) -> Result<DecodedMedia> {
    let fetch_sem = Semaphore::new(MEDIA_FETCH_CONCURRENCY);
    let decoded_budget = AtomicUsize::new(0);
    decode_media_part_bounded(
        part,
        http,
        policy,
        &fetch_sem,
        &decoded_budget,
        MAX_REQUEST_DECODED_BYTES,
    )
    .await
}

fn split_media_placeholders(text: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut rest = text;
    loop {
        let next = [VISION_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER]
            .into_iter()
            .filter_map(|ph| rest.find(ph).map(|pos| (pos, ph.len())))
            .min_by_key(|&(pos, _)| pos);
        match next {
            Some((pos, len)) => {
                segments.push(&rest[..pos]);
                rest = &rest[pos + len..];
            }
            None => {
                segments.push(rest);
                return segments;
            }
        }
    }
}

fn hash_video_frames(frames: &[RgbImage]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64 ^ (frames.len() as u64);
    for frame in frames {
        acc ^= fnv1a_64_image(frame);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    acc
}

/// Salts a media content hash with the target resized `(width, height)` and `grid_thw`
/// so identical images requested at different pixel bounds never collide in vision/KV caches.
fn salt_content_hash(base_hash: u64, width: usize, height: usize, grid_thw: [i32; 3]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = base_hash;
    for v in [
        width as u64,
        height as u64,
        grid_thw[0] as u64,
        grid_thw[1] as u64,
        grid_thw[2] as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
    }
    h
}

fn resize_if_needed(img: RgbImage, h: usize, w: usize) -> Result<RgbImage> {
    if img.height == h && img.width == w {
        Ok(img)
    } else {
        resize_rgb_bilinear(&img, h, w)
    }
}

fn push_vision_span(tokens: &mut Vec<i32>, meta: &VisionModelMetadata, count: usize) -> usize {
    tokens.push(meta.vision_start_token_id);
    let offset = tokens.len();
    tokens.resize(offset + count, meta.image_token_id);
    tokens.push(meta.vision_end_token_id);
    offset
}

/// Pure prompt expansion core for mixed images and multi-frame videos: replaces each vision/video
/// placeholder, smart-resizes frames with optional pixel-bound overrides, builds exact 3D M-RoPE
/// `[T, H, W]` coordinates, and records exact spans for `RadixCache` + `VisionTower`.
pub fn expand_media_prompt_with<F>(
    rendered_text: &str,
    decoded_media: Vec<DecodedMedia>,
    meta: &VisionModelMetadata,
    request_bounds: VisionPixelBounds,
    mut encode_segment: F,
) -> Result<PreparedMultimodalPrompt>
where
    F: FnMut(&str) -> Result<Vec<i32>>,
{
    let mut prompt_tokens = Vec::new();
    let mut vision_images = Vec::with_capacity(decoded_media.len());
    let mut media_spans: Vec<(usize, [i32; 3])> = Vec::with_capacity(decoded_media.len());

    if decoded_media.is_empty() {
        prompt_tokens.extend(encode_segment(rendered_text)?);
    } else {
        let segments = split_media_placeholders(rendered_text);
        let placeholder_count = segments.len().saturating_sub(1);
        if placeholder_count != decoded_media.len() {
            bail!(
                "multimodal prompt mismatch: template has {placeholder_count} media placeholder(s) for {} item(s)",
                decoded_media.len()
            );
        }
        for (idx, item) in decoded_media.into_iter().enumerate() {
            if !segments[idx].is_empty() {
                prompt_tokens.extend(encode_segment(segments[idx])?);
            }
            let (is_video, mut frames, bounds) = match item {
                DecodedMedia::Image { image, bounds } => (false, vec![image], bounds),
                DecodedMedia::Video { frames, bounds } => (true, frames, bounds),
                DecodedMedia::Audio(feat) => {
                    return Err(unsupported_audio_encoder_error(None, &feat));
                }
            };
            let Some(first) = frames.first() else {
                bail!("video media item contains zero frames");
            };
            let eff = bounds.or(request_bounds).apply_to(meta)?;
            let base_hash = if is_video {
                hash_video_frames(&frames)
            } else {
                fnv1a_64_image(first)
            };
            let g = smart_resize_grid(
                first.height,
                first.width,
                eff.patch_size,
                eff.merge_size,
                eff.min_pixels,
                eff.max_pixels,
            )?;
            let grid_t = if is_video {
                frames.len().div_ceil(eff.temporal_patch_size.max(1))
            } else {
                1
            };
            let n_tok = grid_t
                .checked_mul(g.num_merged_tokens())
                .context("vision token count overflow")?;
            let grid_thw = [grid_t as i32, g.merged_h as i32, g.merged_w as i32];
            let content_hash = salt_content_hash(base_hash, g.width, g.height, grid_thw);
            let token_offset = push_vision_span(&mut prompt_tokens, &eff, n_tok);
            let entry = if is_video {
                let mut resized = Vec::with_capacity(frames.len());
                for frame in frames {
                    resized.push(Arc::new(resize_if_needed(frame, g.height, g.width)?));
                }
                VisionImageInput::new_video(resized, grid_thw, content_hash, token_offset, n_tok)?
            } else {
                let resized = resize_if_needed(frames.remove(0), g.height, g.width)?;
                let mut v = VisionImageInput::new(resized, content_hash, token_offset, n_tok);
                v.grid_thw = Some(grid_thw);
                v
            };
            vision_images.push(entry);
            media_spans.push((token_offset, grid_thw));
        }
        if let Some(tail) = segments.last()
            && !tail.is_empty()
        {
            prompt_tokens.extend(encode_segment(tail)?);
        }
    }
    let (mrope_positions, mrope_position_delta) =
        build_mrope_3d_positions(prompt_tokens.len(), &media_spans);
    Ok(PreparedMultimodalPrompt {
        prompt_tokens,
        vision_images,
        mrope_positions,
        mrope_position_delta,
    })
}

/// Backward-compatible image-only prompt expansion core returning `(prompt_tokens, vision_images)`.
pub fn expand_multimodal_prompt_with<F>(
    rendered_text: &str,
    decoded_images: Vec<RgbImage>,
    meta: &VisionModelMetadata,
    encode_segment: F,
) -> Result<(Vec<i32>, Vec<VisionImageInput>)>
where
    F: FnMut(&str) -> Result<Vec<i32>>,
{
    let b = VisionPixelBounds::default();
    let media = decoded_images
        .into_iter()
        .map(|image| DecodedMedia::Image { image, bounds: b })
        .collect();
    let prep = expand_media_prompt_with(rendered_text, media, meta, b, encode_segment)?;
    Ok((prep.prompt_tokens, prep.vision_images))
}

async fn expand_decoded_media_async(
    state: &ServeState,
    decoded_media: Vec<DecodedMedia>,
    rendered_text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<PreparedMultimodalPrompt> {
    if let Some(feat) = decoded_media.iter().find_map(|item| match item {
        DecodedMedia::Audio(f) => Some(f),
        DecodedMedia::Image { .. } | DecodedMedia::Video { .. } => None,
    }) {
        return Err(unsupported_audio_encoder_error(
            Some(&state.served_name),
            feat,
        ));
    }
    let engine = Arc::clone(&state.engine);
    let meta = state.vision_meta;
    let text = rendered_text.to_owned();
    run_bounded_blocking(move || {
        expand_media_prompt_with(&text, decoded_media, &meta, request_bounds, |seg| {
            engine.encode_raw(seg)
        })
    })
    .await
}

pub async fn prepare_multimodal_prompt_async(
    state: &ServeState,
    msgs: &[TemplateMessage],
    rendered_text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<PreparedMultimodalPrompt> {
    let media_parts = collect_message_media(msgs);
    prepare_media_prompt_async(state, &media_parts, rendered_text, request_bounds).await
}

/// Non-blocking async preparation for mixed `MediaPart` lists (static images + multi-frame videos)
/// with bounded fetch concurrency, `MAX_REQUEST_DECODED_BYTES` OOM protection, and zero hardcoded
/// cap on image/frame count.
pub async fn prepare_media_prompt_async(
    state: &ServeState,
    media_parts: &[MediaPart],
    rendered_text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<PreparedMultimodalPrompt> {
    let policy = &state.ops.config.media_policy;
    let decoded_media = decode_media_parts_with_budget(
        media_parts,
        &state.http_client,
        policy,
        MAX_REQUEST_DECODED_BYTES,
    )
    .await?;
    expand_decoded_media_async(state, decoded_media, rendered_text, request_bounds).await
}

/// Backward-compatible wrapper returning `(prompt_tokens, Vec<VisionImageInput>)`, backed by
/// the bounded async decode/resize pool (`prepare_multimodal_prompt_async`).
pub async fn prepare_multimodal_prompt(
    state: &ServeState,
    msgs: &[TemplateMessage],
    rendered_text: &str,
) -> Result<(Vec<i32>, Vec<VisionImageInput>)> {
    let p =
        prepare_multimodal_prompt_async(state, msgs, rendered_text, VisionPixelBounds::default())
            .await?;
    Ok((p.prompt_tokens, p.vision_images))
}

#[cfg(test)]
#[path = "vision_input_tests.rs"]
mod tests;
