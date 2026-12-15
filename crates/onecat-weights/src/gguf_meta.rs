// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GGUF v2/v3 typed metadata values and model/tokenizer accessors.

use std::collections::HashMap;

pub(crate) const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Typed value stored in a GGUF v2/v3 metadata key-value entry.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(v as i64),
            Self::I16(v) => Some(v as i64),
            Self::I32(v) => Some(v as i64),
            Self::I64(v) => Some(v),
            Self::U8(v) => Some(v as i64),
            Self::U16(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            Self::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

/// Parsed GGUF metadata map with typed model/tokenizer accessors.
#[derive(Debug, Clone, Default)]
pub struct GgufMetadata {
    pub(crate) entries: HashMap<String, GgufValue>,
}

impl GgufMetadata {
    pub fn from_map(entries: HashMap<String, GgufValue>) -> Self {
        Self { entries }
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.entries.get(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn arch(&self) -> Option<&str> {
        self.entries
            .get("general.architecture")
            .and_then(GgufValue::as_str)
    }

    pub fn alignment(&self) -> u64 {
        self.entries
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .filter(|&a| a >= 1 && a.is_power_of_two())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT)
    }

    fn arch_get(&self, suffix: &str) -> Option<&GgufValue> {
        let arch = self.arch()?;
        self.entries.get(&format!("{arch}.{suffix}"))
    }

    pub fn hidden_size(&self) -> Option<usize> {
        self.arch_get("embedding_length")
            .and_then(GgufValue::as_usize)
    }

    pub fn num_layers(&self) -> Option<usize> {
        self.arch_get("block_count").and_then(GgufValue::as_usize)
    }

    pub fn num_heads(&self) -> Option<usize> {
        self.arch_get("attention.head_count")
            .and_then(GgufValue::as_usize)
    }

    pub fn num_kv_heads(&self) -> Option<usize> {
        self.arch_get("attention.head_count_kv")
            .and_then(GgufValue::as_usize)
            .or_else(|| self.num_heads())
    }

    pub fn head_dim(&self) -> Option<usize> {
        self.arch_get("attention.key_length")
            .and_then(GgufValue::as_usize)
            .or_else(|| {
                let h = self.hidden_size()?;
                let n = self.num_heads()?;
                if n > 0 && h % n == 0 {
                    Some(h / n)
                } else {
                    None
                }
            })
    }

    pub fn intermediate_size(&self) -> Option<usize> {
        self.arch_get("feed_forward_length")
            .and_then(GgufValue::as_usize)
    }

    pub fn rope_theta(&self) -> Option<f64> {
        self.arch_get("rope.freq_base").and_then(GgufValue::as_f64)
    }

    pub fn rms_norm_eps(&self) -> Option<f32> {
        self.arch_get("attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f32)
    }

    pub fn vocab_size(&self) -> Option<usize> {
        self.arch_get("vocab_size")
            .and_then(GgufValue::as_usize)
            .or_else(|| {
                self.entries
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_array)
                    .map(|a| a.len())
            })
    }

    pub fn tokenizer_tokens(&self) -> Option<Vec<&str>> {
        let arr = self.entries.get("tokenizer.ggml.tokens")?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?);
        }
        Some(out)
    }

    pub fn tokenizer_merges(&self) -> Option<Vec<&str>> {
        let arr = self.entries.get("tokenizer.ggml.merges")?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?);
        }
        Some(out)
    }
}
