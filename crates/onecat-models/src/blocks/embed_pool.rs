// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Embedding Pooling, Matryoshka Truncation, Exact L2 Normalization
// and IEEE-754 Little-Endian Base64 Codec (Zero Unsafe, Zero Production Panics).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream};

use crate::StepInput;

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Sequence pooling strategy for turning `[seq_len, hidden_size]` hidden states into a single vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PoolingStrategy {
    /// Uniform average across all token positions in the sequence.
    #[default]
    Mean,
    /// Last token hidden state (standard for decoder-only causal embedding models).
    LastToken,
    /// First token (`[CLS]` / BOS) hidden state (standard for encoder models).
    Cls,
}

/// Exact FP64-accumulated L2 unit normalization in place (leaves near-zero vectors finite).
pub fn l2_normalize_in_place(values: &mut [f32]) {
    let norm_sq: f64 = values
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            x * x
        })
        .sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for v in values.iter_mut() {
            *v = (f64::from(*v) * inv) as f32;
        }
    }
}

/// Pools a row-major `[seq_len, hidden_size]` hidden-state buffer according to `strategy`.
pub fn pool_hidden(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    strategy: PoolingStrategy,
) -> Vec<f32> {
    if seq_len == 0 || hidden_size == 0 || hidden.is_empty() {
        return Vec::new();
    }
    let avail_rows = hidden.len() / hidden_size;
    let eff_seq = seq_len.min(avail_rows);
    if eff_seq == 0 {
        return Vec::new();
    }
    match strategy {
        PoolingStrategy::Cls => hidden[..hidden_size].to_vec(),
        PoolingStrategy::LastToken => {
            let start = (eff_seq - 1) * hidden_size;
            hidden[start..start + hidden_size].to_vec()
        }
        PoolingStrategy::Mean => {
            let mut accum = vec![0.0_f64; hidden_size];
            for row in hidden[..eff_seq * hidden_size].chunks_exact(hidden_size) {
                for (dst, &src) in accum.iter_mut().zip(row.iter()) {
                    *dst += f64::from(src);
                }
            }
            let inv_len = 1.0 / (eff_seq as f64);
            accum.into_iter().map(|s| (s * inv_len) as f32).collect()
        }
    }
}

/// Pools hidden states, applies optional Matryoshka `target_dim` truncation, and L2-normalizes.
pub fn pool_and_normalize(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    strategy: PoolingStrategy,
    target_dim: Option<usize>,
) -> Vec<f32> {
    let mut pooled = pool_hidden(hidden, seq_len, hidden_size, strategy);
    if let Some(dim) = target_dim {
        pooled.truncate(dim);
    }
    l2_normalize_in_place(&mut pooled);
    pooled
}

/// Encodes `values` as IEEE-754 little-endian `f32` bytes in standard RFC 4648 base64.
pub fn encode_f32_base64(values: &[f32]) -> String {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let out_len = raw.len().div_ceil(3) * 4;
    let mut out = String::with_capacity(out_len);
    let (chunks, rem) = raw.as_chunks::<3>();
    for &[b0, b1, b2] in chunks {
        out.push(B64_ALPHABET[(b0 >> 2) as usize] as char);
        out.push(B64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(B64_ALPHABET[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        out.push(B64_ALPHABET[(b2 & 0x3F) as usize] as char);
    }
    match rem {
        [b0] => {
            out.push(B64_ALPHABET[(b0 >> 2) as usize] as char);
            out.push(B64_ALPHABET[((b0 & 0x03) << 4) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [b0, b1] => {
            out.push(B64_ALPHABET[(b0 >> 2) as usize] as char);
            out.push(B64_ALPHABET[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            out.push(B64_ALPHABET[((b1 & 0x0F) << 2) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn decode_b64_char(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decodes a standard RFC 4648 base64 string of IEEE-754 little-endian `f32` values.
pub fn decode_f32_base64(encoded: &str) -> Result<Vec<f32>> {
    let bytes = encoded.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        bail!(
            "invalid base64 length: {} (not a multiple of 4)",
            bytes.len()
        );
    }
    let mut raw = Vec::with_capacity((bytes.len() / 4) * 3);
    let num_quads = bytes.len() / 4;
    for (qi, quad) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = qi + 1 == num_quads;
        let Some(v0) = decode_b64_char(quad[0]) else {
            bail!("invalid base64 byte at offset {}", qi * 4);
        };
        let Some(v1) = decode_b64_char(quad[1]) else {
            bail!("invalid base64 byte at offset {}", qi * 4 + 1);
        };
        raw.push((v0 << 2) | (v1 >> 4));
        if quad[2] == b'=' {
            if !is_last || quad[3] != b'=' {
                bail!("malformed base64 padding at offset {}", qi * 4 + 2);
            }
            break;
        }
        let Some(v2) = decode_b64_char(quad[2]) else {
            bail!("invalid base64 byte at offset {}", qi * 4 + 2);
        };
        raw.push((v1 << 4) | (v2 >> 2));
        if quad[3] == b'=' {
            if !is_last {
                bail!("malformed base64 padding at offset {}", qi * 4 + 3);
            }
            break;
        }
        let Some(v3) = decode_b64_char(quad[3]) else {
            bail!("invalid base64 byte at offset {}", qi * 4 + 3);
        };
        raw.push((v2 << 6) | v3);
    }
    if !raw.len().is_multiple_of(4) {
        bail!(
            "decoded base64 byte length {} is not a multiple of 4 (f32)",
            raw.len()
        );
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// Exact IEEE-754 binary16 (`u16`) to binary32 (`f32`) conversion (zero unsafe).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let exp32 = ((e + 127) as u32) << 23;
        let frac32 = (m & 0x03FF) << 13;
        return f32::from_bits(sign | exp32 | frac32);
    }
    if exp == 0x1F {
        return f32::from_bits(sign | (0xFFu32 << 23) | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Copies `[num_tokens, hidden_size]` FP16 final hidden states from `d_hidden` to host FP32 on
/// rank 0 (on non-zero TP ranks, synchronizes `stream` and returns an empty vector).
pub fn read_fp16_hidden_f32(
    d_hidden: &DeviceBuffer,
    num_tokens: usize,
    hidden_size: usize,
    rank: usize,
    stream: OnecatStream,
) -> Result<Vec<f32>> {
    if num_tokens == 0 || hidden_size == 0 {
        return Ok(Vec::new());
    }
    if rank != 0 {
        ops_mem::stream_sync(stream)?;
        return Ok(Vec::new());
    }
    let elems = num_tokens.saturating_mul(hidden_size);
    let fp16 = ops_mem::read_device_vec::<u16>(DevicePtr::from_buf(d_hidden), elems, stream)?;
    Ok(fp16.into_iter().map(f16_to_f32).collect())
}

/// Builds a self-contained single-block `StepInput` targeting the reserved dummy KV/state slot
/// for direct `ModelRunner::embed_tokens` calls (`token_ids.len() <= block_size`).
pub fn build_dummy_embed_step(
    token_ids: &[i32],
    dummy_block: i32,
    block_size: i32,
    dummy_state_slot: i32,
) -> Result<StepInput> {
    let n = token_ids.len();
    let bs = block_size.max(1) as usize;
    if n == 0 {
        bail!("build_dummy_embed_step: empty token_ids");
    }
    if n > bs {
        bail!(
            "direct embed_tokens supports at most {bs} tokens in dummy slot (got {n}); use embed_step with temporary KV blocks"
        );
    }
    let dummy_base = dummy_block * block_size;
    let slot_mapping: Vec<i32> = (0..n).map(|i| dummy_base + i as i32).collect();
    let positions: Vec<i32> = (0..n).map(|i| i as i32).collect();
    Ok(StepInput {
        token_ids: token_ids.to_vec(),
        positions,
        slot_mapping,
        block_table: vec![dummy_block],
        max_blocks_per_seq: 1,
        seq_lens: vec![n as i32],
        query_start_loc: vec![0, n as i32],
        state_slots: vec![dummy_state_slot],
        reset_state_slots: vec![dummy_state_slot],
        logit_token_indices: vec![(n - 1) as i32],
        num_seqs: 1,
        num_tokens: n as i32,
        max_q_len: n as i32,
        max_kv_len: n as i32,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_norm(v: &[f32]) -> f64 {
        v.iter()
            .map(|&x| {
                let f = f64::from(x);
                f * f
            })
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn test_pool_mean_last_cls_and_l2_norm() {
        let hidden = vec![
            1.0_f32, 0.0, 0.0, 0.0, // token 0 (CLS)
            0.0, 3.0, 4.0, 0.0, // token 1
            0.0, 0.0, 0.0, 2.0, // token 2 (LastToken)
        ];

        let cls = pool_and_normalize(&hidden, 3, 4, PoolingStrategy::Cls, None);
        assert_eq!(cls.len(), 4);
        assert!((cls[0] - 1.0).abs() < 1e-6);
        assert!((l2_norm(&cls) - 1.0).abs() < 1e-6);

        let last = pool_and_normalize(&hidden, 3, 4, PoolingStrategy::LastToken, None);
        assert_eq!(last.len(), 4);
        assert!((last[3] - 1.0).abs() < 1e-6);
        assert!((l2_norm(&last) - 1.0).abs() < 1e-6);

        let mean = pool_and_normalize(&hidden, 3, 4, PoolingStrategy::Mean, None);
        assert_eq!(mean.len(), 4);
        assert!((l2_norm(&mean) - 1.0).abs() < 1e-6);
        // Raw mean is [1/3, 1, 4/3, 2/3] -> ratio mean[2]/mean[0] == 4.0
        assert!((mean[2] / mean[0] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_matryoshka_dimensions_truncation_and_renorm() {
        let hidden = vec![3.0_f32, 4.0, 12.0, 84.0];
        let full = pool_and_normalize(&hidden, 1, 4, PoolingStrategy::Mean, None);
        let trunc = pool_and_normalize(&hidden, 1, 4, PoolingStrategy::Mean, Some(2));
        assert_eq!(full.len(), 4);
        assert_eq!(trunc.len(), 2);
        // Truncated to [3, 4] and re-normalized -> [0.6, 0.8] with unit norm 1.0!
        assert!((trunc[0] - 0.6).abs() < 1e-6);
        assert!((trunc[1] - 0.8).abs() < 1e-6);
        assert!((l2_norm(&trunc) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_edge_cases_empty_and_zero_vectors() {
        assert!(pool_and_normalize(&[], 0, 8, PoolingStrategy::Mean, None).is_empty());
        assert!(pool_and_normalize(&[1.0, 2.0], 1, 2, PoolingStrategy::Mean, Some(0)).is_empty());
        let zeros = pool_and_normalize(&[0.0, 0.0, 0.0, 0.0], 1, 4, PoolingStrategy::Mean, None);
        assert_eq!(zeros, vec![0.0; 4]);
        assert!(zeros.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_ieee754_base64_roundtrip_and_validation() {
        assert_eq!(encode_f32_base64(&[1.0_f32]), "AACAPw==");
        for len in [0usize, 1, 2, 3, 4, 7, 16, 63] {
            let vals: Vec<f32> = (0..len).map(|i| ((i as f32) - 5.25) * 0.125).collect();
            let b64 = encode_f32_base64(&vals);
            let decoded = decode_f32_base64(&b64).unwrap();
            assert_eq!(decoded.len(), vals.len());
            for (a, b) in vals.iter().zip(decoded.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert!(decode_f32_base64("abc").is_err());
        assert!(decode_f32_base64("!!!!").is_err());
        assert!(decode_f32_base64("QQ==").is_err()); // 1 byte, not multiple of 4
    }

    #[test]
    fn test_f16_to_f32_ieee754_exact() {
        assert_eq!(f16_to_f32(0x0000), 0.0_f32);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3C00), 1.0_f32);
        assert_eq!(f16_to_f32(0xBC00), -1.0_f32);
        assert_eq!(f16_to_f32(0x3800), 0.5_f32);
        assert!((f16_to_f32(0x0001) - 2.0_f32.powi(-24)).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }
}
