// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure-Rust Multimodal Audio Frontend (WAV RIFF Decoder + Log-Mel Spectrogram).
//
// Strictly memory-safe (0 unsafe, 0 production unwrap/expect), enforcing hard byte/duration/sample
// caps before buffer allocation. Compatible with Whisper / Qwen-Omni / Gemma 4 audio pipelines.

use anyhow::{Context, Result, bail};

#[path = "audio_mel.rs"]
mod audio_mel;

pub use audio_mel::extract_log_mel_spectrogram;
#[cfg(test)]
use audio_mel::{FftPlan, hz_to_mel};

/// Hard maximum encoded audio payload size accepted for decode (32 MiB).
pub const MAX_AUDIO_BYTES: usize = 32 * 1024 * 1024;
/// Hard maximum audio duration accepted for decode (10 minutes).
pub const MAX_AUDIO_SECS: usize = 600;
/// Hard maximum decoded mono PCM samples (`16_000 Hz * 600 s`).
pub const MAX_AUDIO_SAMPLES: usize = 16_000 * MAX_AUDIO_SECS;
/// Default target sample rate for Whisper / Qwen-Omni / Gemma 4 audio encoders (16 kHz).
pub const DEFAULT_AUDIO_SAMPLE_RATE: u32 = 16_000;

const MIN_SOURCE_SAMPLE_RATE: u32 = 1_000;
const MAX_SOURCE_SAMPLE_RATE: u32 = 384_000;
const MAX_WAV_CHANNELS: u16 = 32;
const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const EXTENSIBLE_GUID_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Mel filterbank frequency warping convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelScale {
    /// Auditory Toolbox / librosa / Whisper Slaney scale with area normalization (`norm="slaney"`).
    Slaney,
    /// Classic HTK logarithmic scale (`2595 * log10(1 + f / 700)`).
    Htk,
}

/// Decoded mono floating-point audio waveform in `[-1.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub source_sample_rate: u32,
    pub source_channels: u16,
    pub duration_secs: f64,
}

/// Configuration for Log-Mel Spectrogram extraction (Whisper / Qwen-Omni / Gemma 4 compatible).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioMelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub num_mel_bins: usize,
    pub f_min: f64,
    pub f_max: f64,
    pub mel_scale: MelScale,
    /// Downsampling stride from spectrogram frames to LLM audio tokens (`ceil(frames / stride)`).
    pub frame_stride: usize,
}

impl Default for AudioMelConfig {
    fn default() -> Self {
        Self::whisper_80()
    }
}

impl AudioMelConfig {
    /// Standard 80-bin 16 kHz Whisper / Qwen-Audio frontend (`n_fft=400`, `hop=160`).
    pub fn whisper_80() -> Self {
        Self {
            sample_rate: DEFAULT_AUDIO_SAMPLE_RATE,
            n_fft: 400,
            hop_length: 160,
            num_mel_bins: 80,
            f_min: 0.0,
            f_max: 8_000.0,
            mel_scale: MelScale::Slaney,
            frame_stride: 2,
        }
    }

    /// Standard 128-bin 16 kHz Whisper-v3 / Qwen-Omni / Gemma 4 frontend (`n_fft=400`, `hop=160`).
    pub fn whisper_128() -> Self {
        Self {
            num_mel_bins: 128,
            ..Self::whisper_80()
        }
    }
}

/// Extracted log-mel spectrogram features and cache/token accounting metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFeatures {
    /// Row-major `[num_mel_bins, num_frames]` normalized log-mel spectrogram.
    pub log_mel: Vec<f32>,
    pub num_mel_bins: usize,
    pub num_frames: usize,
    /// Estimated LLM audio token count (`ceil(num_frames / frame_stride)`).
    pub audio_token_count: usize,
    pub sample_rate: u32,
    pub duration_secs: f64,
    /// Deterministic FNV-1a 64-bit hash over decoded PCM samples and Mel extraction config.
    pub content_hash: u64,
}

#[derive(Debug, Clone, Copy)]
enum SampleFormat {
    PcmU8,
    PcmI16,
    PcmI24,
    PcmI32,
    Float32,
}

#[derive(Debug, Clone, Copy)]
struct WavFormat {
    sample_format: SampleFormat,
    channels: u16,
    sample_rate: u32,
    bytes_per_sample: usize,
    frame_stride: usize,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let slice = bytes
        .get(off..off + 2)
        .context("unexpected EOF reading WAV u16")?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .context("unexpected EOF reading WAV u32")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_fmt_chunk(chunk: &[u8]) -> Result<WavFormat> {
    if chunk.len() < 16 {
        bail!(
            "WAV fmt chunk too short ({} bytes, need >= 16)",
            chunk.len()
        );
    }
    let raw_tag = read_u16_le(chunk, 0)?;
    let channels = read_u16_le(chunk, 2)?;
    let sample_rate = read_u32_le(chunk, 4)?;
    let block_align = read_u16_le(chunk, 12)?;
    let bits_per_sample = read_u16_le(chunk, 14)?;

    if channels == 0 || channels > MAX_WAV_CHANNELS {
        bail!("invalid WAV channel count {channels} (expected 1..={MAX_WAV_CHANNELS})");
    }
    if !(MIN_SOURCE_SAMPLE_RATE..=MAX_SOURCE_SAMPLE_RATE).contains(&sample_rate) {
        bail!(
            "invalid WAV sample rate {sample_rate} Hz (expected {MIN_SOURCE_SAMPLE_RATE}..={MAX_SOURCE_SAMPLE_RATE})"
        );
    }

    let effective_tag = if raw_tag == WAVE_FORMAT_EXTENSIBLE {
        if chunk.len() < 40 {
            bail!(
                "WAV WAVE_FORMAT_EXTENSIBLE fmt chunk too short ({} bytes, need >= 40)",
                chunk.len()
            );
        }
        if chunk.get(26..40) != Some(&EXTENSIBLE_GUID_TAIL[..]) {
            bail!("unsupported WAV extensible subformat GUID");
        }
        read_u16_le(chunk, 24)?
    } else {
        raw_tag
    };

    let sample_format = match (effective_tag, bits_per_sample) {
        (WAVE_FORMAT_PCM, 8) => SampleFormat::PcmU8,
        (WAVE_FORMAT_PCM, 16) => SampleFormat::PcmI16,
        (WAVE_FORMAT_PCM, 24) => SampleFormat::PcmI24,
        (WAVE_FORMAT_PCM, 32) => SampleFormat::PcmI32,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => SampleFormat::Float32,
        _ => bail!(
            "unsupported WAV format tag {effective_tag} with {bits_per_sample}-bit samples (expected PCM 8/16/24/32 or IEEE float 32)"
        ),
    };

    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let min_frame_bytes = (channels as usize)
        .checked_mul(bytes_per_sample)
        .context("WAV frame byte size overflow")?;
    let block_align_usize = block_align as usize;
    if block_align_usize != 0 && block_align_usize < min_frame_bytes {
        bail!("invalid WAV block_align {block_align_usize} < frame size {min_frame_bytes}");
    }
    let frame_stride = if block_align_usize >= min_frame_bytes {
        block_align_usize
    } else {
        min_frame_bytes
    };

    Ok(WavFormat {
        sample_format,
        channels,
        sample_rate,
        bytes_per_sample,
        frame_stride,
    })
}

#[inline]
fn decode_sample(bytes: &[u8], fmt: SampleFormat) -> f32 {
    match fmt {
        SampleFormat::PcmU8 => (f32::from(bytes[0]) - 128.0) / 128.0,
        SampleFormat::PcmI16 => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32_768.0,
        SampleFormat::PcmI24 => {
            let raw =
                i32::from(bytes[0]) | (i32::from(bytes[1]) << 8) | (i32::from(bytes[2]) << 16);
            let signed = (raw << 8) >> 8;
            (signed as f32) / 8_388_608.0
        }
        SampleFormat::PcmI32 => {
            let v = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            (f64::from(v) / 2_147_483_648.0) as f32
        }
        SampleFormat::Float32 => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }
    }
}

#[inline]
fn read_mono_frame(data: &[u8], fmt: &WavFormat, frame_idx: usize) -> f32 {
    let base = frame_idx * fmt.frame_stride;
    let ch = fmt.channels as usize;
    if ch == 1 {
        return decode_sample(&data[base..base + fmt.bytes_per_sample], fmt.sample_format);
    }
    let mut sum = 0.0f32;
    for c in 0..ch {
        let off = base + c * fmt.bytes_per_sample;
        sum += decode_sample(&data[off..off + fmt.bytes_per_sample], fmt.sample_format);
    }
    sum / (ch as f32)
}

fn resampled_len(src_len: usize, src_rate: u32, dst_rate: u32) -> Result<usize> {
    if src_len == 0 || src_rate == 0 || dst_rate == 0 {
        bail!("invalid resampling parameters: len={src_len}, {src_rate}Hz -> {dst_rate}Hz");
    }
    if src_rate == dst_rate {
        return Ok(src_len);
    }
    let num = (src_len as u128)
        .checked_mul(u128::from(dst_rate))
        .and_then(|v| v.checked_add(u128::from(src_rate) / 2))
        .context("resampled audio length overflow")?;
    let out = num / u128::from(src_rate);
    let out_usize = usize::try_from(out.max(1)).context("resampled audio length exceeds usize")?;
    Ok(out_usize)
}

/// Decodes a RIFF WAV byte buffer to mono `f32` PCM resampled to `16_000 Hz`.
///
/// Enforces `MAX_AUDIO_BYTES`, `MAX_AUDIO_SECS`, and `MAX_AUDIO_SAMPLES` prior to allocation.
pub fn decode_wav_mono_f32(bytes: &[u8]) -> Result<DecodedAudio> {
    decode_wav_mono_f32_to_rate(bytes, DEFAULT_AUDIO_SAMPLE_RATE)
}

/// Decodes a RIFF WAV byte buffer to mono `f32` PCM resampled linearly to `target_sample_rate`.
///
/// Supports PCM 8-bit unsigned, PCM 16/24/32-bit signed LE, IEEE 32-bit float (tags 1 & 3,
/// including `WAVE_FORMAT_EXTENSIBLE`), with strict pre-allocation OOM & corruption guards.
pub fn decode_wav_mono_f32_to_rate(bytes: &[u8], target_sample_rate: u32) -> Result<DecodedAudio> {
    if bytes.len() > MAX_AUDIO_BYTES {
        bail!(
            "audio payload ({} bytes) exceeds MAX_AUDIO_BYTES ({MAX_AUDIO_BYTES})",
            bytes.len()
        );
    }
    if !(MIN_SOURCE_SAMPLE_RATE..=MAX_SOURCE_SAMPLE_RATE).contains(&target_sample_rate) {
        bail!("invalid target sample rate {target_sample_rate} Hz");
    }
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header: expected RIFF/WAVE magic");
    }

    let mut fmt_opt: Option<WavFormat> = None;
    let mut data_range: Option<(usize, usize)> = None;
    let mut offset = 12usize;

    while offset < bytes.len() {
        if offset + 8 > bytes.len() {
            bail!("truncated WAV chunk header at byte offset {offset}");
        }
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = read_u32_le(bytes, offset + 4)? as usize;
        let data_start = offset + 8;
        let data_end = data_start
            .checked_add(chunk_size)
            .context("WAV chunk size overflow")?;
        if data_end > bytes.len() {
            bail!(
                "truncated WAV '{}' chunk: header claims {chunk_size} bytes, only {} remain",
                String::from_utf8_lossy(chunk_id),
                bytes.len().saturating_sub(data_start)
            );
        }
        match chunk_id {
            b"fmt " => fmt_opt = Some(parse_fmt_chunk(&bytes[data_start..data_end])?),
            b"data" => data_range = Some((data_start, data_end)),
            _ => {}
        }
        let padded_end = if chunk_size.is_multiple_of(2) {
            data_end
        } else {
            data_end.saturating_add(1).min(bytes.len())
        };
        offset = padded_end;
    }

    let fmt = fmt_opt.context("WAV missing required 'fmt ' chunk")?;
    let (data_start, data_end) = data_range.context("WAV missing required 'data' chunk")?;
    let data = &bytes[data_start..data_end];
    let num_src_frames = data.len() / fmt.frame_stride;
    if num_src_frames == 0 {
        bail!("WAV 'data' chunk contains zero audio frames");
    }

    let max_src_frames = u64::from(fmt.sample_rate)
        .checked_mul(MAX_AUDIO_SECS as u64)
        .context("max audio frame count overflow")?;
    if (num_src_frames as u64) > max_src_frames {
        let secs = (num_src_frames as f64) / f64::from(fmt.sample_rate);
        bail!("audio duration ({secs:.2}s) exceeds MAX_AUDIO_SECS ({MAX_AUDIO_SECS}s)");
    }

    let out_len = resampled_len(num_src_frames, fmt.sample_rate, target_sample_rate)?;
    if out_len > MAX_AUDIO_SAMPLES {
        bail!(
            "decoded audio length ({out_len} samples) exceeds MAX_AUDIO_SAMPLES ({MAX_AUDIO_SAMPLES})"
        );
    }

    let mut samples = Vec::with_capacity(out_len);
    if fmt.sample_rate == target_sample_rate {
        for frame_idx in 0..num_src_frames {
            samples.push(read_mono_frame(data, &fmt, frame_idx));
        }
    } else {
        let ratio = f64::from(fmt.sample_rate) / f64::from(target_sample_rate);
        let last_idx = num_src_frames - 1;
        for i in 0..out_len {
            let pos = (i as f64) * ratio;
            let idx0 = (pos.floor() as usize).min(last_idx);
            let idx1 = (idx0 + 1).min(last_idx);
            let frac = (pos - (idx0 as f64)).clamp(0.0, 1.0) as f32;
            let s0 = read_mono_frame(data, &fmt, idx0);
            let s1 = read_mono_frame(data, &fmt, idx1);
            samples.push(s0 * (1.0 - frac) + s1 * frac);
        }
    }

    let duration_secs = (samples.len() as f64) / f64::from(target_sample_rate);
    Ok(DecodedAudio {
        samples,
        sample_rate: target_sample_rate,
        source_sample_rate: fmt.sample_rate,
        source_channels: fmt.channels,
        duration_secs,
    })
}

#[cfg(test)]
#[path = "audio_tests.rs"]
mod tests;
