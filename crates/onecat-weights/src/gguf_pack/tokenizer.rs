// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — GGUF tokenizer.json & tokenizer_config.json synthesizer,
// family-aware pre-tokenizer/normalizer mapping, stale-pack detector, and fast refresher.

use std::fs;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};

use crate::gguf::{GgufMetadata, GgufSource, GgufValue};
use crate::source::SourceFormat;

use super::GgufModelSpec;

/// Schema version stamped in `pack_meta.json` once family-aware GGUF tokenizer synthesis runs.
pub const GGUF_TOKENIZER_SCHEMA_VERSION: u32 = 2;

const QWEN2_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_PRE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DEEPSEEK_V3_PRE_REGEXES: &[&str] = &[
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];
const DEEPSEEK_LLM_PRE_REGEXES: &[&str] = &[
    r"[\r\n]",
    r"\s?[A-Za-zµÀ-ÖØ-öø-ÿ]+",
    r"\s?[!-/:-~！-／：-～‘-“]+",
    r"[一-龥]+",
    r"\p{N}",
];
const DEEPSEEK_CODER_PRE_REGEX: &str = r"[\r\n]|[\s\t]+|\p{N}|[a-zA-Z]+|[^\s\p{L}\p{N}]";

#[derive(Debug, Clone)]
struct TokenizerProfile {
    name: &'static str,
    normalizer: Value,
    pre_tokenizer: Value,
    post_processor: Value,
    decoder: Value,
    byte_fallback: bool,
    fuse_unk: bool,
    unk_token: Option<String>,
}

fn split_regex(pattern: &str) -> Value {
    json!({
        "type": "Split",
        "pattern": { "Regex": pattern },
        "behavior": "Isolated",
        "invert": false
    })
}

fn byte_level(add_prefix_space: bool, trim_offsets: bool, use_regex: bool) -> Value {
    json!({
        "type": "ByteLevel",
        "add_prefix_space": add_prefix_space,
        "trim_offsets": trim_offsets,
        "use_regex": use_regex
    })
}

fn regex_byte_level_pre(patterns: &[&str], trim_offsets: bool) -> Value {
    let mut seq: Vec<Value> = patterns.iter().map(|p| split_regex(p)).collect();
    seq.push(byte_level(false, trim_offsets, false));
    json!({
        "type": "Sequence",
        "pretokenizers": seq
    })
}

fn resolve_tokenizer_profile(
    md: &GgufMetadata,
    gguf_arch: &str,
    tokens: &[&str],
) -> TokenizerProfile {
    let tok_model = md
        .get("tokenizer.ggml.model")
        .and_then(GgufValue::as_str)
        .map(str::to_ascii_lowercase);
    let pre_raw = md
        .get("tokenizer.ggml.pre")
        .and_then(GgufValue::as_str)
        .map(str::to_ascii_lowercase);
    let arch_lc = gguf_arch.to_ascii_lowercase();

    // SentencePiece BPE (`tokenizer.ggml.model == "llama"`, e.g. Llama 2, Mistral, Gemma).
    let is_spm = tok_model.as_deref() == Some("llama")
        || matches!(pre_raw.as_deref(), Some("spm" | "gemma" | "gemma4"));
    if is_spm {
        let add_prefix = md
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(GgufValue::as_bool)
            .unwrap_or_else(|| !arch_lc.starts_with("gemma"));
        let unk_token = md
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(GgufValue::as_usize)
            .and_then(|id| tokens.get(id))
            .map(|s| (*s).to_string());
        let normalizer = if add_prefix {
            json!({
                "type": "Sequence",
                "normalizers": [
                    { "type": "Prepend", "prepend": "\u{2581}" },
                    { "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" }
                ]
            })
        } else {
            json!({
                "type": "Replace",
                "pattern": { "String": " " },
                "content": "\u{2581}"
            })
        };
        let mut decoders = vec![
            json!({ "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " }),
            json!({ "type": "ByteFallback" }),
            json!({ "type": "Fuse" }),
        ];
        if add_prefix {
            decoders.push(json!({ "type": "Strip", "content": " ", "start": 1, "stop": 0 }));
        }
        return TokenizerProfile {
            name: if add_prefix { "spm" } else { "spm_no_prefix" },
            normalizer,
            pre_tokenizer: Value::Null,
            post_processor: Value::Null,
            decoder: json!({ "type": "Sequence", "decoders": decoders }),
            byte_fallback: true,
            fuse_unk: true,
            unk_token,
        };
    }

    // Explicit `tokenizer.ggml.pre` takes priority; only fall back to unambiguously known
    // architecture families when `tokenizer.ggml.pre` is omitted in GGUF metadata.
    // DeepSeek-V4.1 GGUFs carry the pre-tokenizer hash name of a derived tokenizer
    // (`joyai-llm`); the vocabulary and split rules are DeepSeek-V3's.
    let effective_pre: &str = match pre_raw.as_deref() {
        _ if arch_lc == "deepseek41" => "deepseek-v3",
        Some(p) if !p.is_empty() => p,
        _ => match arch_lc.as_str() {
            "qwen2" | "qwen3" | "qwen3moe" | "qwen3_moe" => "qwen2",
            "qwen35" | "qwen3_5" | "qwen35moe" | "qwen3_5_moe" => "qwen35",
            "qwen4" | "qwen4exp" | "qwen4moe" => "qwen4",
            _ => "default",
        },
    };

    match effective_pre {
        "qwen2" => TokenizerProfile {
            name: "qwen2",
            normalizer: json!({ "type": "NFC" }),
            pre_tokenizer: regex_byte_level_pre(&[QWEN2_PRE_REGEX], false),
            post_processor: byte_level(false, false, false),
            decoder: byte_level(false, false, false),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        "qwen35" => TokenizerProfile {
            name: "qwen35",
            normalizer: json!({ "type": "NFC" }),
            pre_tokenizer: regex_byte_level_pre(&[QWEN35_PRE_REGEX], false),
            post_processor: byte_level(false, false, false),
            decoder: byte_level(false, false, false),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        "qwen4" => TokenizerProfile {
            name: "qwen4",
            normalizer: Value::Null,
            pre_tokenizer: regex_byte_level_pre(&[QWEN35_PRE_REGEX], false),
            post_processor: byte_level(false, false, false),
            decoder: byte_level(false, false, false),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        "llama3" | "llama-bpe" | "falcon3" | "pixtral" | "smollm" => TokenizerProfile {
            name: "llama3",
            normalizer: Value::Null,
            pre_tokenizer: regex_byte_level_pre(&[LLAMA3_PRE_REGEX], true),
            post_processor: byte_level(false, false, false),
            decoder: byte_level(false, true, false),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        "deepseek-v3" | "deepseek3" => TokenizerProfile {
            name: "deepseek-v3",
            normalizer: Value::Null,
            pre_tokenizer: regex_byte_level_pre(DEEPSEEK_V3_PRE_REGEXES, true),
            post_processor: byte_level(true, false, true),
            decoder: byte_level(true, true, true),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        "deepseek-llm" => TokenizerProfile {
            name: "deepseek-llm",
            normalizer: Value::Null,
            pre_tokenizer: regex_byte_level_pre(DEEPSEEK_LLM_PRE_REGEXES, true),
            post_processor: byte_level(true, false, true),
            decoder: byte_level(true, true, true),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        "deepseek-coder" => TokenizerProfile {
            name: "deepseek-coder",
            normalizer: Value::Null,
            pre_tokenizer: regex_byte_level_pre(&[DEEPSEEK_CODER_PRE_REGEX], true),
            post_processor: byte_level(true, false, true),
            decoder: byte_level(true, true, true),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
        _ => TokenizerProfile {
            name: "default",
            normalizer: Value::Null,
            pre_tokenizer: byte_level(false, true, true),
            post_processor: Value::Null,
            decoder: byte_level(false, true, true),
            byte_fallback: false,
            fuse_unk: false,
            unk_token: None,
        },
    }
}

/// Synthesizes `tokenizer_config.json` and `tokenizer.json` from GGUF metadata, returning
/// the resolved tokenizer profile name when `tokenizer.json` was synthesized or already present.
pub(super) fn maybe_write_gguf_tokenizer_files(
    out_dir: &Path,
    md: &GgufMetadata,
    spec: &GgufModelSpec,
    overwrite_tok_cfg: bool,
    overwrite_tok_json: bool,
) -> Result<Option<&'static str>> {
    write_gguf_tokenizer_files(
        out_dir,
        md,
        &spec.gguf_arch,
        spec.bos_token_id,
        &spec.eos_token_ids,
        overwrite_tok_cfg,
        overwrite_tok_json,
    )
}

/// `maybe_write_gguf_tokenizer_files` for packers without a `GgufModelSpec` (DeepSeek-V4.1).
pub(crate) fn write_gguf_tokenizer_files(
    out_dir: &Path,
    md: &GgufMetadata,
    gguf_arch: &str,
    bos_token_id: Option<i64>,
    eos_token_ids: &[i64],
    overwrite_tok_cfg: bool,
    overwrite_tok_json: bool,
) -> Result<Option<&'static str>> {
    let tokens = md.tokenizer_tokens();
    let tok_cfg_path = out_dir.join("tokenizer_config.json");
    if (overwrite_tok_cfg || !tok_cfg_path.is_file())
        && let Some(tpl) = md
            .get("tokenizer.chat_template")
            .and_then(GgufValue::as_str)
    {
        let mut tc = Map::new();
        tc.insert("chat_template".into(), json!(tpl));
        if let Some(s) = tokens.as_ref().and_then(|t| {
            bos_token_id
                .and_then(|b| usize::try_from(b).ok())
                .and_then(|i| t.get(i))
        }) {
            tc.insert("bos_token".into(), json!(*s));
        }
        if let Some(s) = tokens.as_ref().and_then(|t| {
            eos_token_ids
                .first()
                .and_then(|&e| usize::try_from(e).ok())
                .and_then(|i| t.get(i))
        }) {
            tc.insert("eos_token".into(), json!(*s));
        }
        fs::write(
            &tok_cfg_path,
            serde_json::to_vec_pretty(&Value::Object(tc))?,
        )?;
    }
    let tok_json_path = out_dir.join("tokenizer.json");
    let Some(toks) = tokens else {
        return Ok(None);
    };
    let profile = resolve_tokenizer_profile(md, gguf_arch, &toks);
    if overwrite_tok_json || !tok_json_path.is_file() {
        let doc = build_tokenizer_json(md, &toks, &profile);
        fs::write(&tok_json_path, serde_json::to_vec(&doc)?)?;
    }
    Ok(Some(profile.name))
}

fn build_tokenizer_json(md: &GgufMetadata, toks: &[&str], profile: &TokenizerProfile) -> Value {
    let vocab: Map<String, Value> = toks
        .iter()
        .enumerate()
        .map(|(id, t)| ((*t).to_string(), json!(id)))
        .collect();
    let merges: Vec<Value> = md
        .tokenizer_merges()
        .unwrap_or_default()
        .into_iter()
        .map(|m| json!(m))
        .collect();
    let mut added_tokens = Vec::new();
    if let Some(ttypes) = md
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_array)
    {
        for (id, ty) in ttypes.iter().enumerate() {
            if let Some(raw_ty) = ty.as_u64()
                && matches!(raw_ty, 3 | 4)
                && let Some(c) = toks.get(id)
            {
                added_tokens.push(json!({
                    "id": id,
                    "content": *c,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": raw_ty == 3
                }));
            }
        }
    }
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": profile.normalizer,
        "pre_tokenizer": profile.pre_tokenizer,
        "post_processor": profile.post_processor,
        "decoder": profile.decoder,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": profile.unk_token,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": profile.fuse_unk,
            "byte_fallback": profile.byte_fallback,
            "vocab": vocab,
            "merges": merges
        }
    })
}

pub(super) struct SynthesizedGgufTokenizer {
    pub(super) profile: &'static str,
    pub(super) token_count: usize,
    pub(super) tokenizer_json: Value,
    pub(super) tokenizer_config_json: Option<Value>,
}

pub(super) fn synthesize_from_gguf_source(src: &GgufSource) -> Result<SynthesizedGgufTokenizer> {
    let md = src.metadata();
    let gguf_arch = md.arch().unwrap_or("llama").to_ascii_lowercase();
    let tokens = md.tokenizer_tokens().ok_or_else(|| {
        anyhow::anyhow!(
            "GGUF '{}' has no tokenizer.ggml.tokens",
            src.path().display()
        )
    })?;
    if tokens.is_empty() {
        bail!(
            "GGUF '{}' has empty tokenizer.ggml.tokens",
            src.path().display()
        );
    }
    let profile = resolve_tokenizer_profile(md, &gguf_arch, &tokens);
    let tokenizer_json = build_tokenizer_json(md, &tokens, &profile);
    let tokenizer_config_json = md
        .get("tokenizer.chat_template")
        .and_then(GgufValue::as_str)
        .map(|tpl| {
            let mut tc = Map::new();
            tc.insert("chat_template".into(), json!(tpl));
            if let Some(id) = md
                .get("tokenizer.ggml.bos_token_id")
                .and_then(GgufValue::as_usize)
                && let Some(tok) = tokens.get(id)
            {
                tc.insert("bos_token".into(), json!(*tok));
            }
            if let Some(id) = md
                .get("tokenizer.ggml.eos_token_id")
                .and_then(GgufValue::as_usize)
                && let Some(tok) = tokens.get(id)
            {
                tc.insert("eos_token".into(), json!(*tok));
            }
            Value::Object(tc)
        });
    Ok(SynthesizedGgufTokenizer {
        profile: profile.name,
        token_count: tokens.len(),
        tokenizer_json,
        tokenizer_config_json,
    })
}

/// Synthesizes `(profile_name, tokenizer_json)` directly from a GGUF header without touching disk.
pub fn synthesize_gguf_tokenizer_json(gguf_path: &Path) -> Result<(String, Value)> {
    let fmt = SourceFormat::detect(gguf_path)?;
    if fmt != SourceFormat::Gguf {
        bail!(
            "GGUF tokenizer synthesis requires a GGUF source (got {} for '{}')",
            fmt.as_str(),
            gguf_path.display()
        );
    }
    let src = GgufSource::open(gguf_path)?;
    let synth = synthesize_from_gguf_source(&src)?;
    Ok((synth.profile.to_string(), synth.tokenizer_json))
}

/// Returns true when a cached GGUF pack has a current tokenizer schema (`>= 2`) or does not match
/// the legacy flat ByteLevel GGUF synthesizer output.
pub fn is_gguf_pack_tokenizer_current(pack_dir: &Path) -> bool {
    let meta_path = pack_dir.join("pack_meta.json");
    let Ok(raw) = fs::read(&meta_path) else {
        return false;
    };
    let Ok(meta) = serde_json::from_slice::<Value>(&raw) else {
        return false;
    };
    if meta.get("source_format").and_then(Value::as_str) != Some("gguf") {
        return true;
    }
    meta.get("gguf_tokenizer_schema")
        .and_then(Value::as_u64)
        .is_some_and(|v| v >= u64::from(GGUF_TOKENIZER_SCHEMA_VERSION))
}

/// Inspects an existing `.1cw` pack directory and returns an actionable warning if it was created
/// with the legacy GGUF tokenizer synthesizer (flat `ByteLevel(use_regex=true)` + `normalizer=null`)
/// for a non-GPT2 model family.
pub fn detect_stale_gguf_tokenizer_pack(pack_dir: &Path) -> Option<String> {
    let meta: Value =
        serde_json::from_slice(&fs::read(pack_dir.join("pack_meta.json")).ok()?).ok()?;
    if meta.get("source_format").and_then(Value::as_str) != Some("gguf") {
        return None;
    }
    if meta
        .get("gguf_tokenizer_schema")
        .and_then(Value::as_u64)
        .is_some_and(|v| v >= u64::from(GGUF_TOKENIZER_SCHEMA_VERSION))
    {
        return None;
    }
    let tok: Value =
        serde_json::from_slice(&fs::read(pack_dir.join("tokenizer.json")).ok()?).ok()?;
    let is_legacy_flat_bytelevel = tok.get("normalizer").is_some_and(Value::is_null)
        && tok
            .get("pre_tokenizer")
            .and_then(|p| p.get("type"))
            .and_then(Value::as_str)
            == Some("ByteLevel")
        && tok
            .get("pre_tokenizer")
            .and_then(|p| p.get("use_regex"))
            .and_then(Value::as_bool)
            == Some(true);
    if !is_legacy_flat_bytelevel {
        return None;
    }
    let cfg: Value = serde_json::from_slice(&fs::read(pack_dir.join("config.json")).ok()?).ok()?;
    let gguf_arch = cfg
        .get("gguf_architecture")
        .or_else(|| cfg.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let needs_family_pre = matches!(
        gguf_arch.as_str(),
        "qwen2"
            | "qwen3"
            | "qwen3moe"
            | "qwen3_moe"
            | "qwen35"
            | "qwen3_5"
            | "qwen35moe"
            | "qwen3_5_moe"
            | "qwen4"
            | "qwen4exp"
            | "qwen4moe"
            | "llama"
            | "mistral"
            | "mixtral"
            | "gemma"
            | "gemma2"
            | "gemma3"
            | "gemma4"
            | "deepseek"
            | "deepseek2"
    );
    if !needs_family_pre {
        return None;
    }
    let src = meta
        .get("source_model")
        .and_then(Value::as_str)
        .unwrap_or("<source.gguf>");
    Some(format!(
        "pack '{}' was built with legacy GGUF tokenizer synthesis (gguf_tokenizer_schema < {}, arch='{}', flat ByteLevel without family pre-tokenizer/NFC); refresh in-place without repacking weights via `onecat pack --model {} --out {} --refresh-tokenizer` or re-pack into a clean directory",
        pack_dir.display(),
        GGUF_TOKENIZER_SCHEMA_VERSION,
        gguf_arch,
        src,
        pack_dir.display()
    ))
}
