// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Multimodal audio fetch, SSRF/OOM hardening & Log-Mel Spectrogram frontend.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use onecat_vision::{
    AudioFeatures, AudioMelConfig, MAX_AUDIO_BYTES, decode_base64_data_url,
    decode_wav_mono_f32_to_rate, extract_log_mel_spectrogram,
};
use tokio::sync::Semaphore;

use crate::media_policy::{MediaSecurityPolicy, validate_local_media_path};

pub use crate::chat_templates_builtin::{
    AUDIO_PLACEHOLDER, AudioPart, parse_audio_part, parse_audio_url,
};

fn validate_audio_format(part: &AudioPart) -> Result<()> {
    if let Some(ref fmt) = part.format {
        let lower = fmt.trim().to_ascii_lowercase();
        let supported = matches!(
            lower.as_str(),
            "" | "wav" | "wave" | "x-wav" | "pcm" | "audio/wav" | "audio/x-wav" | "audio/wave"
        );
        if !supported {
            bail!("unsupported audio format '{fmt}' (currently supported: wav)");
        }
    } else if let Some(ref mt) = part.media_type {
        let lower = mt.trim().to_ascii_lowercase();
        let supported = lower.is_empty()
            || lower.contains("wav")
            || lower.contains("pcm")
            || lower == "application/octet-stream";
        if !supported {
            bail!("unsupported audio media type '{mt}' (currently supported: audio/wav)");
        }
    }
    Ok(())
}

async fn decode_wav_features_blocking(
    bytes: Vec<u8>,
    mel_cfg: AudioMelConfig,
    label: String,
) -> Result<AudioFeatures> {
    super::run_bounded_blocking(move || {
        super::check_payload_size_capped(&label, bytes.len(), MAX_AUDIO_BYTES)?;
        let decoded = decode_wav_mono_f32_to_rate(&bytes, mel_cfg.sample_rate)
            .with_context(|| format!("failed to decode {label}"))?;
        extract_log_mel_spectrogram(&decoded, &mel_cfg)
            .with_context(|| format!("failed to extract log-mel spectrogram for {label}"))
    })
    .await
}

async fn decode_base64_audio_blocking(
    b64: String,
    mel_cfg: AudioMelConfig,
) -> Result<AudioFeatures> {
    super::run_bounded_blocking(move || {
        let bytes = if b64.bytes().any(|b| b.is_ascii_whitespace()) {
            let cleaned: Vec<u8> = b64.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
            base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .context("failed to decode base64 audio payload")?
        } else {
            base64::engine::general_purpose::STANDARD
                .decode(&b64)
                .context("failed to decode base64 audio payload")?
        };
        super::check_payload_size_capped("base64 audio payload", bytes.len(), MAX_AUDIO_BYTES)?;
        let decoded = decode_wav_mono_f32_to_rate(&bytes, mel_cfg.sample_rate)
            .context("failed to decode base64 WAV audio payload")?;
        extract_log_mel_spectrogram(&decoded, &mel_cfg)
            .context("failed to extract log-mel spectrogram for base64 audio payload")
    })
    .await
}

/// Decodes one `AudioPart` into log-mel `AudioFeatures` using the default strict security policy
/// and default 80-bin 16 kHz Whisper/Qwen-Omni mel configuration.
pub async fn decode_audio_part(part: &AudioPart, http: &reqwest::Client) -> Result<AudioFeatures> {
    decode_audio_part_with_policy(
        part,
        http,
        &MediaSecurityPolicy::default(),
        &AudioMelConfig::default(),
    )
    .await
}

/// Decodes one `AudioPart` into log-mel `AudioFeatures`, enforcing `policy` (SSRF + `file://`
/// allowlist) and hard `MAX_AUDIO_BYTES` streaming/base64 caps off the async worker pool.
pub async fn decode_audio_part_with_policy(
    part: &AudioPart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    mel_cfg: &AudioMelConfig,
) -> Result<AudioFeatures> {
    validate_audio_format(part)?;
    let cfg = *mel_cfg;

    if let Some(ref raw) = part.raw_bytes {
        super::check_payload_size_capped("raw audio payload", raw.len(), MAX_AUDIO_BYTES)?;
        return decode_wav_features_blocking(raw.clone(), cfg, "raw audio payload".into()).await;
    }
    if let Some(ref b64) = part.base64_data {
        let est = part
            .decoded_bytes
            .unwrap_or_else(|| (b64.len() / 4).saturating_mul(3).saturating_add(3));
        super::check_payload_size_capped("base64 audio payload", est, MAX_AUDIO_BYTES)?;
        return decode_base64_audio_blocking(b64.clone(), cfg).await;
    }

    let Some(ref url) = part.url else {
        bail!("audio block has neither valid base64 audio data nor an audio URL");
    };
    if url.starts_with("data:") {
        if let Some((_, payload)) = url.split_once(";base64,") {
            let est = (payload.len() / 4).saturating_mul(3).saturating_add(3);
            super::check_payload_size_capped("data URL audio payload", est, MAX_AUDIO_BYTES)?;
        }
        let owned_url = url.clone();
        return super::run_bounded_blocking(move || {
            let (_mime, bytes) =
                decode_base64_data_url(&owned_url).context("failed to decode audio data URL")?;
            super::check_payload_size_capped(
                "data URL audio payload",
                bytes.len(),
                MAX_AUDIO_BYTES,
            )?;
            let decoded = decode_wav_mono_f32_to_rate(&bytes, cfg.sample_rate)
                .context("failed to decode audio data URL WAV payload")?;
            extract_log_mel_spectrogram(&decoded, &cfg)
                .context("failed to extract log-mel spectrogram for audio data URL")
        })
        .await;
    }
    if super::is_http_scheme(url) {
        let bytes =
            super::fetch_remote_media_bytes_capped(url, http, policy, MAX_AUDIO_BYTES, "audio")
                .await?;
        return decode_wav_features_blocking(bytes, cfg, format!("remote audio '{url}'")).await;
    }
    if let Some(path) = url.strip_prefix("file://") {
        let safe_path = validate_local_media_path(path, policy)?;
        let meta = tokio::fs::metadata(&safe_path)
            .await
            .with_context(|| format!("failed to stat local audio '{path}'"))?;
        let file_len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
        super::check_payload_size_capped(
            &format!("local audio '{path}'"),
            file_len,
            MAX_AUDIO_BYTES,
        )?;
        let bytes = tokio::fs::read(&safe_path)
            .await
            .with_context(|| format!("failed to read local audio '{path}'"))?;
        super::check_payload_size_capped(
            &format!("local audio '{path}'"),
            bytes.len(),
            MAX_AUDIO_BYTES,
        )?;
        return decode_wav_features_blocking(bytes, cfg, format!("local audio '{path}'")).await;
    }
    bail!("unsupported audio URL scheme '{url}' (expected data:, http://, https://, or file://)")
}

pub(super) async fn decode_audio_part_bounded(
    part: &AudioPart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    fetch_sem: &Semaphore,
    decoded_budget: &AtomicUsize,
    max_decoded_bytes: usize,
) -> Result<AudioFeatures> {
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
    let features =
        decode_audio_part_with_policy(part, http, policy, &AudioMelConfig::default()).await?;
    let mel_bytes = features
        .log_mel
        .len()
        .saturating_mul(std::mem::size_of::<f32>());
    super::reserve_decoded_bytes(decoded_budget, mel_bytes, max_decoded_bytes)?;
    Ok(features)
}

/// Builds a clear diagnostic when audio inputs are supplied to a text/vision-only model without
/// an audio encoder attached.
pub fn unsupported_audio_encoder_error(
    model_name: Option<&str>,
    feat: &AudioFeatures,
) -> anyhow::Error {
    let model_label = model_name.unwrap_or("loaded model");
    anyhow::anyhow!(
        "audio input decoded ({:.2}s @ {}Hz, {} mel frames -> {} audio tokens, hash={:#018x}), \
         but {model_label} has no audio encoder loaded (text/vision-only model)",
        feat.duration_secs,
        feat.sample_rate,
        feat.num_frames,
        feat.audio_token_count,
        feat.content_hash,
    )
}
