// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Strict multimodal content-block parsing & validation for OpenAI Chat,
// OpenAI Responses, and Anthropic Messages (fail-closed on missing or wrong-type media fields).

use base64::Engine as _;
use serde_json::Value;

/// Maximum decoded byte size for inline UTF-8 text attachments (`file` / `input_file`).
const MAX_INLINE_TEXT_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Single-image, video & audio placeholders emitted before token-level media pad expansion.
pub const VISION_PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
pub const VIDEO_PLACEHOLDER: &str = "<|vision_start|><|video_pad|><|vision_end|>";
pub const AUDIO_PLACEHOLDER: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// Optional per-request or per-content-part pixel bounds override for dynamic resolution resizing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionPixelBounds {
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
}

impl VisionPixelBounds {
    pub fn from_json(obj: &Value) -> Self {
        let get = |k| {
            obj.get(k)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        Self {
            min_pixels: get("min_pixels"),
            max_pixels: get("max_pixels"),
        }
    }

    #[inline]
    pub fn or(self, fallback: Self) -> Self {
        Self {
            min_pixels: self.min_pixels.or(fallback.min_pixels),
            max_pixels: self.max_pixels.or(fallback.max_pixels),
        }
    }
}

/// Extracted multimodal image descriptor from OpenAI `image_url`, Responses `input_image`,
/// or Anthropic `image` blocks. Base64 payloads are stored raw and decoded off the async runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImagePart {
    pub url: Option<String>,
    pub media_type: Option<String>,
    pub decoded_bytes: Option<usize>,
    pub raw_bytes: Option<Vec<u8>>,
    pub base64_data: Option<String>,
}

/// Extracted multimodal audio descriptor from OpenAI `input_audio` or `audio_url` blocks.
/// Base64 payloads are stored raw and decoded off the async runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioPart {
    pub url: Option<String>,
    pub format: Option<String>,
    pub media_type: Option<String>,
    pub decoded_bytes: Option<usize>,
    pub raw_bytes: Option<Vec<u8>>,
    pub base64_data: Option<String>,
}

/// Extracted multimodal content item (static image, multi-frame video clip, or audio clip).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaPart {
    Image {
        part: ImagePart,
        bounds: VisionPixelBounds,
    },
    Video {
        frames: Vec<ImagePart>,
        bounds: VisionPixelBounds,
    },
    Audio(AudioPart),
}

/// Collects static `ImagePart`s from a `MediaPart` slice for backwards-compatible metadata fields.
pub fn media_to_images(media: &[MediaPart]) -> Vec<ImagePart> {
    media
        .iter()
        .filter_map(|m| match m {
            MediaPart::Image { part, .. } => Some(part.clone()),
            MediaPart::Video { .. } | MediaPart::Audio(_) => None,
        })
        .collect()
}

/// Extracts text content and multimodal `ImagePart` metadata (infallible test helper).
pub fn extract_content_and_images(raw: Option<&Value>) -> (String, Vec<ImagePart>) {
    let (text, media) = extract_content_and_media(raw);
    (text, media_to_images(&media))
}

/// Extracts text content and multimodal `MediaPart` items (infallible test helper).
pub fn extract_content_and_media(raw: Option<&Value>) -> (String, Vec<MediaPart>) {
    try_extract_content_and_media(raw).unwrap_or_default()
}

/// Strictly extracts text content and multimodal `MediaPart` items from an OpenAI, Responses, or
/// Anthropic JSON `content` value. Explicitly declared media blocks (`image_url`, `input_image`,
/// `image`, `video_url`, `input_video`, `video`, `input_audio`, `audio_url`, `audio`) MUST carry
/// valid string/object payloads and are NEVER silently dropped when missing or wrong-typed.
pub fn try_extract_content_and_media(
    raw: Option<&Value>,
) -> Result<(String, Vec<MediaPart>), String> {
    let Some(val) = raw else {
        return Ok((String::new(), Vec::new()));
    };
    match val {
        Value::Null => Ok((String::new(), Vec::new())),
        Value::String(s) => Ok((s.clone(), Vec::new())),
        Value::Array(parts) => {
            let (mut text, mut media) = (String::new(), Vec::new());
            for (idx, part) in parts.iter().enumerate() {
                if let Some(s) = part.as_str() {
                    text.push_str(s);
                    continue;
                }
                let Some(part_obj) = part.as_object() else {
                    return Err(format!(
                        "invalid content[{idx}]: expected a string or content block object"
                    ));
                };
                let kind = match part_obj.get("type") {
                    Some(Value::String(s)) if !s.trim().is_empty() => s.as_str(),
                    Some(Value::String(_)) | None => {
                        return Err(format!(
                            "invalid content[{idx}]: missing required non-empty string field 'type'"
                        ));
                    }
                    Some(_) => {
                        return Err(format!("invalid content[{idx}]: 'type' must be a string"));
                    }
                };
                match kind {
                    "text" | "input_text" | "output_text" => {
                        let t = require_text_str(part.get("text"), idx, kind)?;
                        text.push_str(t);
                    }
                    "refusal" => {
                        let r = match part.get("refusal") {
                            Some(Value::String(s)) => s.as_str(),
                            None => {
                                return Err(format!(
                                    "invalid content[{idx}] 'refusal': missing required string field 'refusal'"
                                ));
                            }
                            Some(_) => {
                                return Err(format!(
                                    "invalid content[{idx}] 'refusal': 'refusal' must be a string"
                                ));
                            }
                        };
                        text.push_str(r);
                    }
                    "image_url" | "input_image" => {
                        let inner = part.get("image_url");
                        let bounds = inner
                            .map(VisionPixelBounds::from_json)
                            .unwrap_or_default()
                            .or(VisionPixelBounds::from_json(part));
                        let img = parse_image_url_block(part, kind, idx)?;
                        media.push(MediaPart::Image { part: img, bounds });
                        text.push_str(VISION_PLACEHOLDER);
                    }
                    "image" => {
                        let img = parse_generic_image_block(part, idx)?;
                        let bounds = part
                            .get("image")
                            .map(VisionPixelBounds::from_json)
                            .unwrap_or_default()
                            .or(VisionPixelBounds::from_json(part));
                        media.push(MediaPart::Image { part: img, bounds });
                        text.push_str(VISION_PLACEHOLDER);
                    }
                    "video_url" | "input_video" | "video" => {
                        let (frames, bounds) = try_parse_video_part(part, idx)?;
                        media.push(MediaPart::Video { frames, bounds });
                        text.push_str(VIDEO_PLACEHOLDER);
                    }
                    "input_audio" | "audio_url" | "audio" => {
                        let audio = try_parse_audio_part(part, idx)?;
                        media.push(MediaPart::Audio(audio));
                        text.push_str(AUDIO_PLACEHOLDER);
                    }
                    "file" | "input_file" => {
                        let file_text = try_parse_inline_text_file(part, kind, idx)?;
                        if !text.is_empty() && !text.ends_with('\n') && !file_text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&file_text);
                    }
                    "document" => {
                        let doc_text = crate::sampling_defaults::extract_anthropic_document_text(
                            part.get("source"),
                            part.get("title").and_then(Value::as_str),
                        )
                        .map_err(|e| format!("content[{idx}]: {e}"))?;
                        if !text.is_empty() && !text.ends_with('\n') && !doc_text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(&doc_text);
                    }
                    other => {
                        return Err(format!("unsupported content[{idx}] type '{other}'"));
                    }
                }
            }
            Ok((text, media))
        }
        other => Ok((other.to_string(), Vec::new())),
    }
}

fn require_text_str<'a>(val: Option<&'a Value>, idx: usize, kind: &str) -> Result<&'a str, String> {
    match val {
        Some(Value::String(s)) => Ok(s.as_str()),
        None => Err(format!(
            "invalid content[{idx}] '{kind}': missing required string field 'text'"
        )),
        Some(_) => Err(format!(
            "invalid content[{idx}] '{kind}': 'text' must be a string"
        )),
    }
}

fn require_non_empty_str<'a>(val: &'a Value, ctx: &str) -> Result<&'a str, String> {
    let Some(s) = val.as_str() else {
        return Err(format!("invalid {ctx}: expected a string"));
    };
    if s.trim().is_empty() {
        return Err(format!("invalid {ctx}: string must not be empty"));
    }
    Ok(s)
}

fn extract_nested_url<'a>(inner: &'a Value, ctx: &str) -> Result<&'a str, String> {
    match inner {
        Value::String(s) if !s.trim().is_empty() => Ok(s.as_str()),
        Value::String(_) => Err(format!("invalid {ctx}: URL must not be empty")),
        Value::Object(obj) => match obj.get("url") {
            Some(v) => require_non_empty_str(v, &format!("{ctx}.url")),
            None => Err(format!(
                "invalid {ctx}: missing required string field 'url'"
            )),
        },
        _ => Err(format!(
            "invalid {ctx}: expected a URL string or an object with a 'url' string"
        )),
    }
}

fn parse_image_url_block(part: &Value, kind: &str, idx: usize) -> Result<ImagePart, String> {
    if let Some(inner) = part.get("image_url") {
        let url = extract_nested_url(inner, &format!("content[{idx}] '{kind}' image_url"))?;
        return try_parse_image_url(url);
    }
    if let Some(url_val) = part.get("url") {
        let url = require_non_empty_str(url_val, &format!("content[{idx}] '{kind}' url"))?;
        return try_parse_image_url(url);
    }
    Err(format!(
        "invalid content[{idx}] '{kind}': missing required 'image_url' field"
    ))
}

fn parse_generic_image_block(part: &Value, idx: usize) -> Result<ImagePart, String> {
    if let Some(src) = part.get("source") {
        return try_parse_anthropic_image_source(src).map_err(|e| format!("content[{idx}]: {e}"));
    }
    if let Some(inner) = part.get("image") {
        let url = extract_nested_url(inner, &format!("content[{idx}] 'image' image"))?;
        return try_parse_image_url(url);
    }
    if let Some(url_val) = part.get("url") {
        let url = require_non_empty_str(url_val, &format!("content[{idx}] 'image' url"))?;
        return try_parse_image_url(url);
    }
    Err(format!(
        "invalid content[{idx}] 'image': missing required 'source' object or 'url' string"
    ))
}

fn try_parse_frame_entry(val: &Value, frame_idx: usize) -> Result<ImagePart, String> {
    if let Some(url) = val.as_str() {
        return try_parse_image_url(url).map_err(|e| format!("video frame[{frame_idx}]: {e}"));
    }
    if let Some(src) = val.get("source") {
        return try_parse_anthropic_image_source(src)
            .map_err(|e| format!("video frame[{frame_idx}]: {e}"));
    }
    if let Some(inner) = val.get("image_url") {
        let url = extract_nested_url(inner, &format!("video frame[{frame_idx}] image_url"))?;
        return try_parse_image_url(url);
    }
    if let Some(url_val) = val.get("url") {
        let url = require_non_empty_str(url_val, &format!("video frame[{frame_idx}] url"))?;
        return try_parse_image_url(url);
    }
    Err(format!(
        "invalid video frame[{frame_idx}]: expected URL string, 'image_url', or 'source'"
    ))
}

/// Parses a `video_url`, `input_video`, or `video` JSON content block into frame `ImagePart`s
/// and optional per-part pixel bounds (infallible test wrapper).
pub fn parse_video_part(part: &Value) -> Option<(Vec<ImagePart>, VisionPixelBounds)> {
    try_parse_video_part(part, 0).ok()
}

/// Strictly parses a `video_url`, `input_video`, or `video` JSON content block.
pub fn try_parse_video_part(
    part: &Value,
    idx: usize,
) -> Result<(Vec<ImagePart>, VisionPixelBounds), String> {
    let part_b = VisionPixelBounds::from_json(part);
    let cont = part
        .get("video_url")
        .or_else(|| part.get("video"))
        .or_else(|| part.get("frames"))
        .or_else(|| part.get("source"));
    let bounds = cont
        .map(VisionPixelBounds::from_json)
        .map_or(part_b, |b| b.or(part_b));
    let arr = cont
        .and_then(|c| {
            c.as_array()
                .or_else(|| c.get("frames").and_then(Value::as_array))
                .or_else(|| c.get("urls").and_then(Value::as_array))
        })
        .or_else(|| part.get("frames").and_then(Value::as_array));
    if let Some(items) = arr {
        if items.is_empty() {
            return Err(format!(
                "invalid content[{idx}] video block: 'frames' array must not be empty"
            ));
        }
        let mut frames = Vec::with_capacity(items.len());
        for (fi, item) in items.iter().enumerate() {
            frames.push(try_parse_frame_entry(item, fi)?);
        }
        return Ok((frames, bounds));
    }
    if let Some(src) = part.get("source") {
        let frame = try_parse_anthropic_image_source(src)
            .map_err(|e| format!("content[{idx}] video block: {e}"))?;
        return Ok((vec![frame], bounds));
    }
    if let Some(c) = cont {
        let url = match c {
            Value::String(s) => s.as_str(),
            Value::Object(obj) => match obj.get("url") {
                Some(v) => require_non_empty_str(v, &format!("content[{idx}] video url"))?,
                None => {
                    return Err(format!(
                        "invalid content[{idx}] video block: missing required 'url' or 'frames'"
                    ));
                }
            },
            _ => {
                return Err(format!(
                    "invalid content[{idx}] video block: video payload must be a string, array, or object"
                ));
            }
        };
        if url.trim().is_empty() {
            return Err(format!(
                "invalid content[{idx}] video block: URL must not be empty"
            ));
        }
        return Ok((vec![try_parse_image_url(url)?], bounds));
    }
    if let Some(url_val) = part.get("url") {
        let url = require_non_empty_str(url_val, &format!("content[{idx}] video url"))?;
        return Ok((vec![try_parse_image_url(url)?], bounds));
    }
    Err(format!(
        "invalid content[{idx}] video block: missing required video URL, 'frames', or 'source'"
    ))
}

/// Computes exact decoded byte length of a standard base64 string without allocating or decoding.
pub(crate) fn estimate_base64_decoded_len(data: &str) -> Option<usize> {
    let mut non_ws = 0usize;
    let mut last1 = 0u8;
    let mut last2 = 0u8;
    for b in data.bytes() {
        if !b.is_ascii_whitespace() {
            non_ws += 1;
            last2 = last1;
            last1 = b;
        }
    }
    if non_ws == 0 {
        return Some(0);
    }
    let rem = non_ws % 4;
    if rem == 1 {
        return None;
    }
    let pad = if rem == 0 {
        usize::from(last1 == b'=') + usize::from(last1 == b'=' && last2 == b'=')
    } else {
        0
    };
    let groups = (non_ws / 4).checked_mul(3)?;
    let tail = if rem == 0 { 0 } else { rem - 1 };
    groups.checked_add(tail)?.checked_sub(pad)
}

pub fn parse_audio_url(url: &str, format_hint: Option<&str>) -> AudioPart {
    let norm_fmt = format_hint
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((meta, data)) = rest.split_once(";base64,")
    {
        let decoded_bytes = estimate_base64_decoded_len(data);
        let media_type = meta.split(';').next().unwrap_or(meta).trim().to_string();
        let format = norm_fmt.or_else(|| {
            media_type
                .split_once('/')
                .map(|(_, sub)| sub.trim_start_matches("x-").to_ascii_lowercase())
                .filter(|s| !s.is_empty())
        });
        return AudioPart {
            url: None,
            format,
            media_type: (!media_type.is_empty()).then_some(media_type),
            decoded_bytes,
            raw_bytes: None,
            base64_data: Some(data.to_string()),
        };
    }
    AudioPart {
        url: Some(url.to_string()),
        format: norm_fmt,
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    }
}

fn parse_audio_data_or_url(data: &str, format_hint: Option<&str>) -> AudioPart {
    if data.starts_with("data:") {
        return parse_audio_url(data, format_hint);
    }
    let format = format_hint
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let media_type = format.as_ref().map(|f| format!("audio/{f}"));
    AudioPart {
        url: None,
        format,
        media_type,
        decoded_bytes: estimate_base64_decoded_len(data),
        raw_bytes: None,
        base64_data: Some(data.to_string()),
    }
}

/// Parses an OpenAI `input_audio`, `audio_url`, or `audio` content block (infallible wrapper).
pub fn parse_audio_part(part: &Value) -> Option<AudioPart> {
    try_parse_audio_part(part, 0).ok()
}

/// Strictly parses an OpenAI `input_audio`, `audio_url`, or `audio` content block.
pub fn try_parse_audio_part(part: &Value, idx: usize) -> Result<AudioPart, String> {
    if let Some(ia) = part.get("input_audio") {
        let fmt = ia
            .get("format")
            .or_else(|| part.get("format"))
            .and_then(Value::as_str);
        if let Some(data_val) = ia.get("data") {
            let data =
                require_non_empty_str(data_val, &format!("content[{idx}] input_audio.data"))?;
            return Ok(parse_audio_data_or_url(data, fmt));
        }
        if let Some(url) = ia.as_str() {
            if url.trim().is_empty() {
                return Err(format!(
                    "invalid content[{idx}] input_audio: URL must not be empty"
                ));
            }
            return Ok(parse_audio_url(url, fmt));
        }
        if let Some(url_val) = ia.get("url") {
            let url = require_non_empty_str(url_val, &format!("content[{idx}] input_audio.url"))?;
            return Ok(parse_audio_url(url, fmt));
        }
        return Err(format!(
            "invalid content[{idx}] input_audio: missing required string field 'data' or 'url'"
        ));
    }
    let fmt = part
        .get("audio_url")
        .and_then(|u| u.get("format"))
        .or_else(|| part.get("format"))
        .and_then(Value::as_str);
    for key in ["audio_url", "audio"] {
        if let Some(inner) = part.get(key) {
            let url = extract_nested_url(inner, &format!("content[{idx}] '{key}'"))?;
            return Ok(parse_audio_url(url, fmt));
        }
    }
    if let Some(url_val) = part.get("url") {
        let url = require_non_empty_str(url_val, &format!("content[{idx}] audio url"))?;
        return Ok(parse_audio_url(url, fmt));
    }
    if let Some(data_val) = part.get("data") {
        let data = require_non_empty_str(data_val, &format!("content[{idx}] audio data"))?;
        return Ok(parse_audio_data_or_url(data, fmt));
    }
    Err(format!(
        "invalid content[{idx}] audio block: missing required 'input_audio', 'audio_url', or 'data' field"
    ))
}

/// Strictly parses an image URL or `data:...;base64,...` URI into an `ImagePart`.
pub fn try_parse_image_url(url: &str) -> Result<ImagePart, String> {
    if url.trim().is_empty() {
        return Err("invalid image URL: must not be empty".to_string());
    }
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((meta, data)) = rest.split_once(";base64,")
    {
        if data.trim().is_empty() {
            return Err("invalid image data URI: empty base64 payload".to_string());
        }
        let decoded_bytes = estimate_base64_decoded_len(data);
        let media_type = meta.split(';').next().unwrap_or(meta).to_string();
        return Ok(ImagePart {
            url: None,
            media_type: Some(media_type),
            decoded_bytes,
            raw_bytes: None,
            base64_data: Some(data.to_string()),
        });
    }
    Ok(ImagePart {
        url: Some(url.to_string()),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    })
}

pub fn parse_image_url(url: &str) -> ImagePart {
    try_parse_image_url(url).unwrap_or(ImagePart {
        url: Some(url.to_string()),
        media_type: None,
        decoded_bytes: None,
        raw_bytes: None,
        base64_data: None,
    })
}

/// Strictly validates an Anthropic `image.source` object (`type: "base64"` or `type: "url"`).
pub fn try_parse_anthropic_image_source(src: &Value) -> Result<ImagePart, String> {
    let Some(obj) = src.as_object() else {
        return Err("invalid image block: 'source' must be a JSON object".to_string());
    };
    let kind = match obj.get("type") {
        None => "base64",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err("invalid image block: 'source.type' must be a string".to_string());
        }
    };
    match kind {
        "base64" => {
            let media_type = match obj.get("media_type") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(
                        "invalid image block: 'source.media_type' must be a string".to_string()
                    );
                }
            };
            let data = match obj.get("data") {
                Some(v) => require_non_empty_str(v, "image 'source.data'")?,
                None => {
                    return Err(
                        "invalid image block: missing required string field 'source.data'"
                            .to_string(),
                    );
                }
            };
            let decoded_bytes = estimate_base64_decoded_len(data);
            Ok(ImagePart {
                url: None,
                media_type,
                decoded_bytes,
                raw_bytes: None,
                base64_data: Some(data.to_string()),
            })
        }
        "url" => {
            let url = match obj.get("url") {
                Some(v) => require_non_empty_str(v, "image 'source.url'")?,
                None => {
                    return Err(
                        "invalid image block: missing required string field 'source.url'"
                            .to_string(),
                    );
                }
            };
            try_parse_image_url(url)
        }
        other => Err(format!(
            "invalid image block: unsupported source.type '{other}' (expected 'base64' or 'url')"
        )),
    }
}

pub fn parse_anthropic_image_source(src: &Value) -> Option<ImagePart> {
    try_parse_anthropic_image_source(src).ok()
}

fn split_data_uri_base64(rest: &str) -> Option<(&str, &str)> {
    let (header, payload) = rest.split_once(',')?;
    let (meta, enc) = header.rsplit_once(';')?;
    if enc.trim().eq_ignore_ascii_case("base64") {
        Some((meta, payload))
    } else {
        None
    }
}

fn decode_inline_text_file_data(raw: &str, kind: &str, idx: usize) -> Result<String, String> {
    let trimmed = raw.trim();
    let rest = match trimmed.get(..5) {
        Some(p) if p.eq_ignore_ascii_case("data:") => &trimmed[5..],
        _ => {
            return Err(format!(
                "unsupported content[{idx}] '{kind}': 'file_data' must be a base64 data URI (e.g. 'data:text/plain;base64,...')"
            ));
        }
    };
    let Some((meta, b64_raw)) = split_data_uri_base64(rest) else {
        return Err(format!(
            "unsupported content[{idx}] '{kind}': 'file_data' must use ';base64,' encoding"
        ));
    };
    let mut meta_parts = meta.split(';');
    let media_type = meta_parts.next().unwrap_or("").trim().to_ascii_lowercase();
    for param in meta_parts {
        let p = param.trim();
        if let Some((k, v)) = p.split_once('=')
            && k.trim().eq_ignore_ascii_case("charset")
        {
            let cs = v.trim().trim_matches('"').to_ascii_lowercase();
            if !matches!(cs.as_str(), "utf-8" | "utf8" | "us-ascii" | "ascii") {
                return Err(format!(
                    "unsupported content[{idx}] '{kind}': charset '{cs}' is not supported (expected UTF-8)"
                ));
            }
        }
    }
    if !(media_type.starts_with("text/")
        || media_type == "application/json"
        || media_type == "application/xml")
    {
        return Err(format!(
            "unsupported content[{idx}] '{kind}' media_type '{media_type}': only inline UTF-8 text files are supported"
        ));
    }
    let b64 = b64_raw.trim();
    if b64.is_empty() {
        return Err(format!(
            "invalid content[{idx}] '{kind}': empty base64 payload in 'file_data'"
        ));
    }
    let est_len = estimate_base64_decoded_len(b64).ok_or_else(|| {
        format!("invalid content[{idx}] '{kind}': malformed base64 payload in 'file_data'")
    })?;
    if est_len > MAX_INLINE_TEXT_FILE_BYTES {
        return Err(format!(
            "invalid content[{idx}] '{kind}': decoded file size ({est_len} bytes) exceeds limit ({MAX_INLINE_TEXT_FILE_BYTES} bytes)"
        ));
    }
    let compact: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .map_err(|e| {
            format!("invalid content[{idx}] '{kind}': invalid base64 in 'file_data': {e}")
        })?;
    String::from_utf8(bytes).map_err(|_| {
        format!("invalid content[{idx}] '{kind}' ({media_type}): file content is not valid UTF-8")
    })
}

/// Strictly parses an OpenAI Chat `file` block or OpenAI Responses `input_file` block/item.
/// Decodes inline UTF-8 text `data:<text-mime>;base64,...` attachments and fails closed (400)
/// on missing/empty fields, binary MIME types, external URLs, `file_id` references, or bad UTF-8.
pub fn try_parse_inline_text_file(part: &Value, kind: &str, idx: usize) -> Result<String, String> {
    let obj = if kind == "file" {
        match part.get("file") {
            Some(Value::Object(m)) => m,
            None => {
                return Err(format!(
                    "invalid content[{idx}] 'file': missing required 'file' object"
                ));
            }
            Some(_) => {
                return Err(format!(
                    "invalid content[{idx}] 'file': 'file' must be a JSON object"
                ));
            }
        }
    } else {
        part.as_object()
            .ok_or_else(|| format!("invalid content[{idx}] '{kind}': expected a JSON object"))?
    };
    let filename = match obj.get("filename") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let t = s.trim();
            (!t.is_empty()).then_some(t)
        }
        Some(_) => {
            return Err(format!(
                "invalid content[{idx}] '{kind}': 'filename' must be a string"
            ));
        }
    };
    let file_data_val = match obj.get("file_data") {
        Some(v) if !v.is_null() => v,
        _ => {
            if obj.get("file_id").is_some_and(|v| !v.is_null()) {
                return Err(format!(
                    "unsupported content[{idx}] '{kind}': 'file_id' references are not supported; pass inline UTF-8 text via 'file_data'"
                ));
            }
            if obj.get("file_url").is_some_and(|v| !v.is_null()) {
                return Err(format!(
                    "unsupported content[{idx}] '{kind}': 'file_url' references are not supported; pass inline UTF-8 text via 'file_data'"
                ));
            }
            return Err(format!(
                "invalid content[{idx}] '{kind}': missing required string field 'file_data'"
            ));
        }
    };
    let raw_data =
        require_non_empty_str(file_data_val, &format!("content[{idx}] '{kind}' file_data"))?;
    let body = decode_inline_text_file_data(raw_data, kind, idx)?;
    if let Some(name) = filename {
        let safe_name = name.replace(['"', '\n', '\r'], "_");
        Ok(format!("<file name=\"{safe_name}\">\n{body}\n</file>"))
    } else {
        Ok(body)
    }
}
