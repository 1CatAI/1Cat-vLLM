// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Prefix-Aware Router canonical prompt extraction & chained token/byte hashing.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use onecat_kv::PrefixKey;
use serde_json::Value;
use tokenizers::Tokenizer;

/// Hash domain identifier when the router hashes 16-byte canonical prompt chunks (no tokenizer).
pub const HASH_KIND_BYTE_CHUNK: &str = "byte_chunk_v1";
/// Hash domain identifier matching `onecat_kv::RadixCache` chained FNV-1a token block hashes.
pub const HASH_KIND_TOKEN_CHAIN: &str = "token_chain_v1";
/// Default KV block size (in tokens) used when tokenizing prompts before receiving worker digests.
pub const DEFAULT_TOKEN_BLOCK_SIZE: usize = 16;

const PREFIX_CHUNK_BYTES: usize = 16;
const MAX_PREFIX_CHUNKS: usize = 256;
const MAX_TOKEN_PREFIX_BYTES: usize = 64 * 1024;
const MAX_TOKEN_BLOCKS: usize = 4096;

/// Loads a HuggingFace `tokenizer.json` from either a direct file path or a model directory.
pub fn load_router_tokenizer(path: &Path) -> Result<Arc<Tokenizer>> {
    let resolved = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    };
    let tok = Tokenizer::from_file(&resolved).map_err(|e| {
        anyhow::anyhow!(
            "failed to load router tokenizer {}: {e}",
            resolved.display()
        )
    })?;
    Ok(Arc::new(tok))
}

/// Computes chained 64-bit FNV-1a token block hashes identical to `onecat_kv::RadixCache`.
pub fn hash_token_blocks_chain(tokens: &[i32], block_size: usize) -> Vec<u64> {
    let mut hashes = PrefixKey::from_tokens(tokens, block_size).block_hashes;
    hashes.truncate(MAX_TOKEN_BLOCKS);
    hashes
}

/// Extracts canonical prompt text from OpenAI / Anthropic / Responses JSON request payloads.
pub fn extract_canonical_prompt_text(body: &[u8]) -> String {
    let bytes = extract_canonical_bytes(body, MAX_TOKEN_PREFIX_BYTES);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Encodes canonical prompt text with `tokenizer` and hashes full `block_size`-token blocks using
/// the exact chained FNV-1a domain (`token_chain_v1`) reported by workers on `/v1/radix_digest`.
pub fn extract_token_prefix_hashes(
    tokenizer: &Tokenizer,
    body: &[u8],
    block_size: usize,
) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let text = extract_canonical_prompt_text(body);
    if text.is_empty() {
        return Vec::new();
    }
    let Ok(enc) = tokenizer.encode(text.as_str(), false) else {
        return Vec::new();
    };
    let tokens: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    hash_token_blocks_chain(&tokens, block_size)
}

/// Extracts canonical 16-byte chunk hashes (`byte_chunk_v1`) from JSON inference payloads.
pub fn extract_prefix_chunks(body: &[u8]) -> Vec<u64> {
    let bytes = extract_canonical_bytes(body, PREFIX_CHUNK_BYTES * MAX_PREFIX_CHUNKS);
    chunk_hash_bytes(&bytes)
}

fn extract_canonical_bytes(body: &[u8], max_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(body.len().min(max_bytes.min(4096)));
    if let Ok(val) = serde_json::from_slice::<Value>(body) {
        if let Some(sys) = val.get("system") {
            append_text_value(sys, &mut buf, max_bytes);
            buf.push(b'\n');
        }
        if let Some(inst) = val.get("instructions").and_then(Value::as_str) {
            buf.extend_from_slice(inst.as_bytes());
            buf.push(b'\n');
        }
        if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
            for m in msgs {
                if let Some(role) = m.get("role").and_then(Value::as_str) {
                    buf.extend_from_slice(role.as_bytes());
                    buf.push(b':');
                }
                if let Some(content) = m.get("content") {
                    append_text_value(content, &mut buf, max_bytes);
                }
                buf.push(b'\n');
                if buf.len() >= max_bytes {
                    break;
                }
            }
        } else if let Some(prompt) = val.get("prompt") {
            append_text_value(prompt, &mut buf, max_bytes);
        } else if let Some(input) = val.get("input") {
            append_text_value(input, &mut buf, max_bytes);
        }
    }
    if buf.is_empty() {
        let cap = body.len().min(max_bytes);
        buf.extend_from_slice(&body[..cap]);
    } else if buf.len() > max_bytes {
        buf.truncate(max_bytes);
    }
    buf
}

fn append_text_value(val: &Value, out: &mut Vec<u8>, max_bytes: usize) {
    match val {
        Value::String(s) => out.extend_from_slice(s.as_bytes()),
        Value::Array(items) => {
            for item in items {
                if out.len() >= max_bytes {
                    break;
                }
                if let Some(s) = item.as_str() {
                    out.extend_from_slice(s.as_bytes());
                } else if let Some(obj) = item.as_object() {
                    if let Some(role) = obj.get("role").and_then(Value::as_str) {
                        out.extend_from_slice(role.as_bytes());
                        out.push(b':');
                    }
                    if let Some(t) = obj.get("text").and_then(Value::as_str) {
                        out.extend_from_slice(t.as_bytes());
                    } else if let Some(c) = obj.get("content") {
                        append_text_value(c, out, max_bytes);
                    }
                }
                out.push(b'\n');
            }
        }
        _ => {}
    }
}

/// Computes deterministic 64-bit FNV-1a fingerprints for fixed-size 16-byte prefix chunks.
pub fn chunk_hash_bytes(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks(PREFIX_CHUNK_BYTES)
        .take(MAX_PREFIX_CHUNKS)
        .map(|chunk| {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in chunk {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        })
        .collect()
}
