// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure-Rust O(N log N) STFT (Radix-2/Bluestein) & Slaney/HTK Log-Mel Spectrogram.

use std::f64::consts::PI;

use anyhow::{Context, Result, bail};

use super::{
    AudioFeatures, AudioMelConfig, DecodedAudio, MAX_AUDIO_SAMPLES, MAX_SOURCE_SAMPLE_RATE,
    MIN_SOURCE_SAMPLE_RATE, MelScale, resampled_len,
};

fn resample_mono_linear(src: &[f32], src_rate: u32, dst_rate: u32) -> Result<Vec<f32>> {
    let out_len = resampled_len(src.len(), src_rate, dst_rate)?;
    if out_len > MAX_AUDIO_SAMPLES {
        bail!(
            "resampled audio ({out_len} samples) exceeds MAX_AUDIO_SAMPLES ({MAX_AUDIO_SAMPLES})"
        );
    }
    if src_rate == dst_rate {
        return Ok(src.to_vec());
    }
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let last = src.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(last);
        let idx1 = (idx0 + 1).min(last);
        let frac = (pos - (idx0 as f64)).clamp(0.0, 1.0) as f32;
        out.push(src[idx0] * (1.0 - frac) + src[idx1] * frac);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

fn fft_radix2(buf: &mut [C64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = sign * 2.0 * PI / (len as f64);
        let (wlen_im, wlen_re) = ang.sin_cos();
        let wlen = C64 {
            re: wlen_re,
            im: wlen_im,
        };
        let mut start = 0usize;
        while start < n {
            let mut w = C64 { re: 1.0, im: 0.0 };
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half].mul(w);
                buf[start + k] = u.add(v);
                buf[start + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Reusable O(N log N) FFT plan supporting both power-of-2 and arbitrary `n_fft` (via Bluestein).
pub(super) struct FftPlan {
    n: usize,
    m: usize,
    chirp: Vec<C64>,
    b_fft: Vec<C64>,
    work: Vec<C64>,
}

impl FftPlan {
    pub(super) fn new(n: usize) -> Self {
        if n.is_power_of_two() {
            return Self {
                n,
                m: n,
                chirp: Vec::new(),
                b_fft: Vec::new(),
                work: vec![C64::default(); n],
            };
        }
        let m = (2 * n - 1).next_power_of_two();
        let two_n = (2 * n) as u64;
        let chirp: Vec<C64> = (0..n)
            .map(|k| {
                let k2 = ((k as u64) * (k as u64)) % two_n;
                let angle = -PI * (k2 as f64) / (n as f64);
                let (im, re) = angle.sin_cos();
                C64 { re, im }
            })
            .collect();
        let mut b_fft = vec![C64::default(); m];
        b_fft[0] = C64 { re: 1.0, im: 0.0 };
        for k in 1..n {
            let c = chirp[k].conj();
            b_fft[k] = c;
            b_fft[m - k] = c;
        }
        fft_radix2(&mut b_fft, false);
        Self {
            n,
            m,
            chirp,
            b_fft,
            work: vec![C64::default(); m],
        }
    }

    pub(super) fn real_power_spectrum(&mut self, frame: &[f64], power_out: &mut [f64]) {
        if self.chirp.is_empty() {
            for (dst, &x) in self.work.iter_mut().zip(frame.iter()) {
                *dst = C64 { re: x, im: 0.0 };
            }
            fft_radix2(&mut self.work, false);
            for (dst, &c) in power_out.iter_mut().zip(self.work.iter()) {
                *dst = c.norm_sq();
            }
            return;
        }
        for ((dst, &x), &ch) in self
            .work
            .iter_mut()
            .zip(frame.iter())
            .zip(self.chirp.iter())
        {
            *dst = C64 {
                re: x * ch.re,
                im: x * ch.im,
            };
        }
        for c in &mut self.work[self.n..self.m] {
            *c = C64::default();
        }
        fft_radix2(&mut self.work, false);
        for (w, &b) in self.work.iter_mut().zip(self.b_fft.iter()) {
            *w = w.mul(b);
        }
        fft_radix2(&mut self.work, true);
        for (k, dst) in power_out.iter_mut().enumerate() {
            *dst = self.work[k].mul(self.chirp[k]).norm_sq();
        }
    }
}

#[inline]
pub(super) fn hz_to_mel(hz: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Slaney => {
            const F_SP: f64 = 200.0 / 3.0;
            const MIN_LOG_HZ: f64 = 1_000.0;
            const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
            let logstep = 6.4_f64.ln() / 27.0;
            if hz < MIN_LOG_HZ {
                hz / F_SP
            } else {
                MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
            }
        }
        MelScale::Htk => 2_595.0 * (1.0 + hz / 700.0).log10(),
    }
}

#[inline]
fn mel_to_hz(mel: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Slaney => {
            const F_SP: f64 = 200.0 / 3.0;
            const MIN_LOG_HZ: f64 = 1_000.0;
            const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
            let logstep = 6.4_f64.ln() / 27.0;
            if mel < MIN_LOG_MEL {
                mel * F_SP
            } else {
                MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
            }
        }
        MelScale::Htk => 700.0 * (10.0_f64.powf(mel / 2_595.0) - 1.0),
    }
}

struct SparseMelBin {
    start_k: usize,
    weights: Vec<f64>,
}

fn build_mel_filterbank(cfg: &AudioMelConfig) -> Vec<SparseMelBin> {
    let n_freqs = cfg.n_fft / 2 + 1;
    let nyquist = f64::from(cfg.sample_rate) * 0.5;
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| nyquist * (k as f64) / ((n_freqs - 1) as f64))
        .collect();

    let mel_min = hz_to_mel(cfg.f_min, cfg.mel_scale);
    let mel_max = hz_to_mel(cfg.f_max, cfg.mel_scale);
    let num_pts = cfg.num_mel_bins + 2;
    let filter_freqs: Vec<f64> = (0..num_pts)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((num_pts - 1) as f64);
            mel_to_hz(mel, cfg.mel_scale)
        })
        .collect();

    let mut bins = Vec::with_capacity(cfg.num_mel_bins);
    for tri in filter_freqs.windows(3) {
        let (f_left, f_center, f_right) = (tri[0], tri[1], tri[2]);
        let enorm = match cfg.mel_scale {
            MelScale::Slaney => 2.0 / (f_right - f_left).max(1e-12),
            MelScale::Htk => 1.0,
        };
        let mut start_k = n_freqs;
        let mut weights = Vec::new();
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / (f_center - f_left).max(1e-12);
            let up = (f_right - f) / (f_right - f_center).max(1e-12);
            let w = down.min(up).max(0.0) * enorm;
            if w > 0.0 {
                if start_k == n_freqs {
                    start_k = k;
                }
                while start_k + weights.len() < k {
                    weights.push(0.0);
                }
                weights.push(w);
            }
        }
        if start_k == n_freqs {
            start_k = 0;
        }
        bins.push(SparseMelBin { start_k, weights });
    }
    bins
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let m = idx.rem_euclid(period);
    if m < len as isize {
        m as usize
    } else {
        (period - m) as usize
    }
}

fn fnv1a_64_audio(samples: &[f32], cfg: &AudioMelConfig) -> u64 {
    const OFFSET: u64 = 14_695_981_039_346_656_037;
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(PRIME);
        }
    };
    feed(&cfg.sample_rate.to_le_bytes());
    feed(&(cfg.n_fft as u64).to_le_bytes());
    feed(&(cfg.hop_length as u64).to_le_bytes());
    feed(&(cfg.num_mel_bins as u64).to_le_bytes());
    feed(&cfg.f_min.to_bits().to_le_bytes());
    feed(&cfg.f_max.to_bits().to_le_bytes());
    feed(&[match cfg.mel_scale {
        MelScale::Slaney => 1,
        MelScale::Htk => 2,
    }]);
    feed(&(cfg.frame_stride as u64).to_le_bytes());
    feed(&(samples.len() as u64).to_le_bytes());
    for &s in samples {
        let canon = if s == 0.0 { 0.0f32 } else { s };
        feed(&canon.to_bits().to_le_bytes());
    }
    h
}

fn validate_mel_config(cfg: &AudioMelConfig) -> Result<()> {
    if !(MIN_SOURCE_SAMPLE_RATE..=MAX_SOURCE_SAMPLE_RATE).contains(&cfg.sample_rate) {
        bail!("invalid AudioMelConfig sample_rate {}", cfg.sample_rate);
    }
    if cfg.n_fft < 16 || cfg.n_fft > 4096 || !cfg.n_fft.is_multiple_of(2) {
        bail!(
            "invalid AudioMelConfig n_fft {} (must be even in 16..=4096)",
            cfg.n_fft
        );
    }
    if cfg.hop_length == 0 || cfg.hop_length > cfg.n_fft {
        bail!(
            "invalid AudioMelConfig hop_length {} (must be in 1..={})",
            cfg.hop_length,
            cfg.n_fft
        );
    }
    if cfg.num_mel_bins == 0 || cfg.num_mel_bins > 512 {
        bail!(
            "invalid AudioMelConfig num_mel_bins {} (must be in 1..=512)",
            cfg.num_mel_bins
        );
    }
    let nyquist = f64::from(cfg.sample_rate) * 0.5;
    if !cfg.f_min.is_finite()
        || !cfg.f_max.is_finite()
        || cfg.f_min < 0.0
        || cfg.f_max <= cfg.f_min
        || cfg.f_max > nyquist + 1e-6
    {
        bail!(
            "invalid AudioMelConfig frequency range [{}, {}] for {} Hz",
            cfg.f_min,
            cfg.f_max,
            cfg.sample_rate
        );
    }
    if cfg.frame_stride == 0 {
        bail!("invalid AudioMelConfig frame_stride 0 (must be >= 1)");
    }
    Ok(())
}

/// Extracts a Whisper / Qwen-Omni / Gemma 4 compatible log-mel spectrogram from decoded mono audio.
///
/// Uses periodic Hann windowing, centered reflect-padded STFT power spectrum, Slaney or HTK
/// triangular mel filterbank, `log10(max(e, 1e-10))` clamped to `[max - 8.0, max]`, and
/// `(x + 4.0) / 4.0` Whisper normalization.
pub fn extract_log_mel_spectrogram(
    audio: &DecodedAudio,
    cfg: &AudioMelConfig,
) -> Result<AudioFeatures> {
    validate_mel_config(cfg)?;
    if audio.samples.is_empty() {
        bail!("cannot extract log-mel spectrogram from empty audio");
    }
    if audio.sample_rate == 0 {
        bail!("decoded audio sample_rate must be non-zero");
    }
    if audio.samples.len() > MAX_AUDIO_SAMPLES {
        bail!(
            "decoded audio ({} samples) exceeds MAX_AUDIO_SAMPLES ({MAX_AUDIO_SAMPLES})",
            audio.samples.len()
        );
    }

    let resampled_owned;
    let samples: &[f32] = if audio.sample_rate == cfg.sample_rate {
        &audio.samples
    } else {
        resampled_owned = resample_mono_linear(&audio.samples, audio.sample_rate, cfg.sample_rate)?;
        &resampled_owned
    };

    let content_hash = fnv1a_64_audio(samples, cfg);
    let num_frames = if samples.len() >= cfg.hop_length {
        samples.len() / cfg.hop_length
    } else {
        1
    };
    let n_freqs = cfg.n_fft / 2 + 1;
    let pad = (cfg.n_fft / 2) as isize;
    let window: Vec<f64> = (0..cfg.n_fft)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / (cfg.n_fft as f64)).cos()))
        .collect();
    let filterbank = build_mel_filterbank(cfg);
    let mut fft = FftPlan::new(cfg.n_fft);

    let total_bins = cfg
        .num_mel_bins
        .checked_mul(num_frames)
        .context("log-mel spectrogram element count overflow")?;
    let mut log_vals = vec![0.0f64; total_bins];
    let mut frame_buf = vec![0.0f64; cfg.n_fft];
    let mut power = vec![0.0f64; n_freqs];
    let mut max_log = f64::NEG_INFINITY;

    for t in 0..num_frames {
        let center = (t * cfg.hop_length) as isize;
        for (j, (dst, &win)) in frame_buf.iter_mut().zip(window.iter()).enumerate() {
            let src_idx = reflect_index(center + (j as isize) - pad, samples.len());
            *dst = f64::from(samples[src_idx]) * win;
        }
        fft.real_power_spectrum(&frame_buf, &mut power);
        for (m, bin) in filterbank.iter().enumerate() {
            let mut energy = 0.0f64;
            for (off, &w) in bin.weights.iter().enumerate() {
                energy += w * power[bin.start_k + off];
            }
            let lg = energy.max(1e-10).log10();
            if lg > max_log {
                max_log = lg;
            }
            log_vals[m * num_frames + t] = lg;
        }
    }

    let floor_log = if max_log.is_finite() {
        max_log - 8.0
    } else {
        -10.0
    };
    let log_mel: Vec<f32> = log_vals
        .into_iter()
        .map(|v| ((v.max(floor_log) + 4.0) / 4.0) as f32)
        .collect();
    let audio_token_count = num_frames.div_ceil(cfg.frame_stride);
    let duration_secs = (samples.len() as f64) / f64::from(cfg.sample_rate);

    Ok(AudioFeatures {
        log_mel,
        num_mel_bins: cfg.num_mel_bins,
        num_frames,
        audio_token_count,
        sample_rate: cfg.sample_rate,
        duration_secs,
        content_hash,
    })
}
