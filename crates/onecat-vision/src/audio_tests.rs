// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for pure-Rust WAV RIFF decoding & Log-Mel Spectrogram extraction.

use std::f64::consts::PI;

use super::*;

fn build_wav(
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_data: &[u8],
) -> Vec<u8> {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_len = pcm_data.len() as u32;
    let pad = usize::from(!pcm_data.len().is_multiple_of(2));
    let riff_size = 4 + (8 + 16) + (8 + data_len + pad as u32);

    let mut out = Vec::with_capacity(12 + 24 + 8 + pcm_data.len() + pad);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm_data);
    if pad == 1 {
        out.push(0);
    }
    out
}

fn encode_pcm16_samples(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn encode_f32_samples(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn test_wav_pcm16_and_ieee_float32_parsing() {
    let input = [0.0f32, 0.5, -0.5, 0.25, -0.75];
    let wav16 = build_wav(1, 1, 16_000, 16, &encode_pcm16_samples(&input));
    let dec16 = decode_wav_mono_f32(&wav16).unwrap();
    assert_eq!(dec16.sample_rate, 16_000);
    assert_eq!(dec16.source_sample_rate, 16_000);
    assert_eq!(dec16.source_channels, 1);
    assert_eq!(dec16.samples.len(), input.len());
    for (a, b) in dec16.samples.iter().zip(input.iter()) {
        assert!((a - b).abs() < 1e-3, "pcm16 mismatch: {a} vs {b}");
    }

    let float_in = [0.0f32, 0.75, -0.25, 1.5, f32::NAN];
    let wav32f = build_wav(3, 1, 16_000, 32, &encode_f32_samples(&float_in));
    let dec32f = decode_wav_mono_f32(&wav32f).unwrap();
    assert_eq!(dec32f.samples.len(), float_in.len());
    assert!((dec32f.samples[1] - 0.75).abs() < 1e-6);
    assert!((dec32f.samples[2] + 0.25).abs() < 1e-6);
    assert!((dec32f.samples[3] - 1.0).abs() < 1e-6); // clamped to 1.0
    assert_eq!(dec32f.samples[4], 0.0); // NaN sanitized to 0.0
}

#[test]
fn test_wav_pcm8_pcm24_pcm32_formats() {
    // PCM 8-bit unsigned: 128 -> 0.0, 255 -> ~0.992, 0 -> -1.0
    let wav8 = build_wav(1, 1, 16_000, 8, &[128, 255, 0]);
    let dec8 = decode_wav_mono_f32(&wav8).unwrap();
    assert!(dec8.samples[0].abs() < 1e-6);
    assert!(dec8.samples[1] > 0.99);
    assert!((dec8.samples[2] + 1.0).abs() < 1e-6);

    // PCM 24-bit signed LE: +0x400000 -> +0.5, -0x400000 -> -0.5
    let pos24: i32 = 0x0040_0000;
    let neg24: i32 = -0x0040_0000;
    let mut pcm24 = Vec::new();
    pcm24.extend_from_slice(&pos24.to_le_bytes()[..3]);
    pcm24.extend_from_slice(&neg24.to_le_bytes()[..3]);
    let wav24 = build_wav(1, 1, 16_000, 24, &pcm24);
    let dec24 = decode_wav_mono_f32(&wav24).unwrap();
    assert!((dec24.samples[0] - 0.5).abs() < 1e-6);
    assert!((dec24.samples[1] + 0.5).abs() < 1e-6);

    // PCM 32-bit signed LE: +2^30 -> +0.5, -2^30 -> -0.5
    let mut pcm32 = Vec::new();
    pcm32.extend_from_slice(&(1i32 << 30).to_le_bytes());
    pcm32.extend_from_slice(&(-(1i32 << 30)).to_le_bytes());
    let wav32 = build_wav(1, 1, 16_000, 32, &pcm32);
    let dec32 = decode_wav_mono_f32(&wav32).unwrap();
    assert!((dec32.samples[0] - 0.5).abs() < 1e-6);
    assert!((dec32.samples[1] + 0.5).abs() < 1e-6);
}

#[test]
fn test_wav_stereo_downmix_and_48khz_to_16khz_resampling() {
    // Stereo 16 kHz: L = +0.8, R = -0.2 -> mono average = +0.3
    let stereo = [0.8f32, -0.2, -0.6, 0.6, 0.4, 0.4];
    let wav_stereo = build_wav(3, 2, 16_000, 32, &encode_f32_samples(&stereo));
    let dec_stereo = decode_wav_mono_f32(&wav_stereo).unwrap();
    assert_eq!(dec_stereo.source_channels, 2);
    assert_eq!(dec_stereo.samples.len(), 3);
    assert!((dec_stereo.samples[0] - 0.3).abs() < 1e-5);
    assert!(dec_stereo.samples[1].abs() < 1e-5);
    assert!((dec_stereo.samples[2] - 0.4).abs() < 1e-5);

    // 48 kHz -> 16 kHz linear resampling of a 1.0s 1000 Hz stereo sine wave
    let src_rate = 48_000u32;
    let n_src = src_rate as usize;
    let freq = 1_000.0f64;
    let mut stereo_48k = Vec::with_capacity(n_src * 2);
    for i in 0..n_src {
        let s = (2.0 * PI * freq * (i as f64) / f64::from(src_rate)).sin() as f32;
        stereo_48k.push(s);
        stereo_48k.push(s);
    }
    let wav48 = build_wav(1, 2, src_rate, 16, &encode_pcm16_samples(&stereo_48k));
    let dec16 = decode_wav_mono_f32(&wav48).unwrap();
    assert_eq!(dec16.sample_rate, 16_000);
    assert_eq!(dec16.source_sample_rate, 48_000);
    assert_eq!(dec16.source_channels, 2);
    assert_eq!(dec16.samples.len(), 16_000);
    assert!((dec16.duration_secs - 1.0).abs() < 1e-4);

    // Verify resampled waveform still tracks 1000 Hz sine wave accurately.
    for (i, &s) in dec16.samples.iter().enumerate().take(200).skip(16) {
        let expected = (2.0 * PI * freq * (i as f64) / 16_000.0).sin() as f32;
        assert!(
            (s - expected).abs() < 0.02,
            "resampled 1kHz sine mismatch at {i}: got {s}, expected {expected}"
        );
    }
}

#[test]
fn test_bluestein_fft_matches_direct_dft_for_nfft_400() {
    let n = 400usize;
    let frame: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / 16_000.0;
            0.7 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 2_400.0 * t).cos()
        })
        .collect();
    let n_freqs = n / 2 + 1;
    let mut fft_power = vec![0.0f64; n_freqs];
    let mut plan = FftPlan::new(n);
    plan.real_power_spectrum(&frame, &mut fft_power);

    for (k, &got) in fft_power.iter().enumerate() {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &x) in frame.iter().enumerate() {
            let ang = -2.0 * PI * ((i * k) as f64) / (n as f64);
            let (s, c) = ang.sin_cos();
            re += x * c;
            im += x * s;
        }
        let ref_pow = re * re + im * im;
        assert!(
            (got - ref_pow).abs() < 1e-6 * (1.0 + ref_pow),
            "Bluestein power mismatch at bin {k}: got {got}, ref {ref_pow}"
        );
    }
}

#[test]
fn test_log_mel_pure_sine_peak_localization_and_hash() {
    let sr = 16_000u32;
    let make_sine = |freq_hz: f64| -> DecodedAudio {
        let samples: Vec<f32> = (0..sr as usize)
            .map(|i| (2.0 * PI * freq_hz * (i as f64) / f64::from(sr)).sin() as f32)
            .collect();
        DecodedAudio {
            samples,
            sample_rate: sr,
            source_sample_rate: sr,
            source_channels: 1,
            duration_secs: 1.0,
        }
    };

    let peak_mel_bin = |feat: &AudioFeatures| -> usize {
        // Inspect middle frame (away from boundary reflection transients).
        let mid_t = feat.num_frames / 2;
        (0..feat.num_mel_bins)
            .max_by(|&a, &b| {
                let va = feat.log_mel[a * feat.num_frames + mid_t];
                let vb = feat.log_mel[b * feat.num_frames + mid_t];
                va.total_cmp(&vb)
            })
            .unwrap()
    };

    let expected_bin = |freq_hz: f64, cfg: &AudioMelConfig| -> usize {
        let m_min = hz_to_mel(cfg.f_min, cfg.mel_scale);
        let m_max = hz_to_mel(cfg.f_max, cfg.mel_scale);
        let m_f = hz_to_mel(freq_hz, cfg.mel_scale);
        let frac = (m_f - m_min) / (m_max - m_min);
        let center_idx = frac * ((cfg.num_mel_bins + 1) as f64);
        (center_idx - 1.0)
            .round()
            .clamp(0.0, (cfg.num_mel_bins - 1) as f64) as usize
    };

    for cfg in [
        AudioMelConfig::whisper_80(),
        AudioMelConfig::whisper_128(),
        AudioMelConfig {
            mel_scale: MelScale::Htk,
            ..AudioMelConfig::whisper_80()
        },
    ] {
        for freq in [440.0, 1_000.0, 4_000.0] {
            let audio = make_sine(freq);
            let feat = extract_log_mel_spectrogram(&audio, &cfg).unwrap();
            assert_eq!(feat.num_mel_bins, cfg.num_mel_bins);
            assert_eq!(feat.num_frames, 100);
            assert_eq!(feat.audio_token_count, 50);
            assert_eq!(feat.log_mel.len(), feat.num_mel_bins * feat.num_frames);

            let got_bin = peak_mel_bin(&feat);
            let exp_bin = expected_bin(freq, &cfg);
            assert!(
                got_bin.abs_diff(exp_bin) <= 1,
                "sine {freq}Hz ({:?}, {} bins): peak mel bin {got_bin} not within +-1 of expected {exp_bin}",
                cfg.mel_scale,
                cfg.num_mel_bins
            );
        }
    }

    // Deterministic content hash: same input/config matches; different tone or config differs.
    let a1 = make_sine(440.0);
    let a2 = make_sine(880.0);
    let f1 = extract_log_mel_spectrogram(&a1, &AudioMelConfig::whisper_80()).unwrap();
    let f1_dup = extract_log_mel_spectrogram(&a1, &AudioMelConfig::whisper_80()).unwrap();
    let f1_128 = extract_log_mel_spectrogram(&a1, &AudioMelConfig::whisper_128()).unwrap();
    let f2 = extract_log_mel_spectrogram(&a2, &AudioMelConfig::whisper_80()).unwrap();
    assert_eq!(f1.content_hash, f1_dup.content_hash);
    assert_ne!(f1.content_hash, f1_128.content_hash);
    assert_ne!(f1.content_hash, f2.content_hash);
}

#[test]
fn test_wav_oom_and_corrupt_rejection() {
    // 1. Oversized byte buffer rejected before header/chunk allocation.
    let oversized = vec![0u8; MAX_AUDIO_BYTES + 1];
    let err = decode_wav_mono_f32(&oversized).unwrap_err();
    assert!(err.to_string().contains("MAX_AUDIO_BYTES"));

    // 2. Duration exceeding MAX_AUDIO_SECS (600s) rejected before sample allocation!
    // 1000 Hz 8-bit mono -> 601 seconds = 601_000 bytes (well under 32 MiB byte cap, over 600s cap).
    let long_pcm = vec![128u8; 601_000];
    let long_wav = build_wav(1, 1, 1_000, 8, &long_pcm);
    let err = decode_wav_mono_f32(&long_wav).unwrap_err();
    assert!(err.to_string().contains("MAX_AUDIO_SECS"));

    // 3. Invalid magic / non-WAV payload.
    assert!(decode_wav_mono_f32(b"NOT_A_WAV_FILE").is_err());

    // 4. Truncated data chunk claiming more bytes than present.
    let mut trunc = build_wav(1, 1, 16_000, 16, &[0u8; 32]);
    trunc.truncate(trunc.len() - 10);
    assert!(decode_wav_mono_f32(&trunc).is_err());

    // 5. Unsupported WAV codec tag (tag 6 = A-law).
    let alaw = build_wav(6, 1, 16_000, 8, &[0u8; 16]);
    assert!(decode_wav_mono_f32(&alaw).is_err());

    // 6. Zero channels / zero sample rate / zero frames rejected.
    let zero_ch = build_wav(1, 0, 16_000, 16, &[0u8; 16]);
    assert!(decode_wav_mono_f32(&zero_ch).is_err());
    let zero_sr = build_wav(1, 1, 0, 16, &[0u8; 16]);
    assert!(decode_wav_mono_f32(&zero_sr).is_err());
    let empty_data = build_wav(1, 1, 16_000, 16, &[]);
    assert!(decode_wav_mono_f32(&empty_data).is_err());
}
