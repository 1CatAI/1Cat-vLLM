// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — llguidance TokTrie / ParserFactory construction & compact u32 bitmask helpers.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{ParserFactory, token_bytes_from_tokenizer_json};
use onecat_engine::{OnecatTokenizer, TekkenTokenizer};
use serde_json::Value;
use tokenizers::Tokenizer;

/// Pure-Rust `toktrie::TokenizerEnv` wrapping a `TokTrie` constructed from HF `tokenizer.json`,
/// Mistral `tekken.json`, or decoded vocab pieces, with canonical tokenization when attached.
pub struct OnecatTokEnv {
    trie: TokTrie,
    vocab_size: usize,
    tokenizer: Option<Arc<OnecatTokenizer>>,
    canonical: bool,
}

impl OnecatTokEnv {
    pub fn from_token_bytes(
        words: Vec<Vec<u8>>,
        vocab_size: usize,
        eos_token_ids: &[u32],
    ) -> Result<Self, String> {
        Self::from_token_bytes_with_onecat_tokenizer(words, vocab_size, eos_token_ids, None)
    }

    pub fn from_token_bytes_with_tokenizer(
        words: Vec<Vec<u8>>,
        vocab_size: usize,
        eos_token_ids: &[u32],
        hf_tokenizer: Option<Arc<Tokenizer>>,
    ) -> Result<Self, String> {
        let tok = hf_tokenizer.map(|t| Arc::new(OnecatTokenizer::from_hf_arc(t)));
        Self::from_token_bytes_with_onecat_tokenizer(words, vocab_size, eos_token_ids, tok)
    }

    pub fn from_token_bytes_with_onecat_tokenizer(
        mut words: Vec<Vec<u8>>,
        vocab_size: usize,
        eos_token_ids: &[u32],
        tokenizer: Option<Arc<OnecatTokenizer>>,
    ) -> Result<Self, String> {
        if vocab_size == 0 {
            return Err("vocab_size must be non-zero".to_string());
        }
        if words.len() < vocab_size {
            words.resize(vocab_size, Vec::new());
        } else if words.len() > vocab_size {
            words.truncate(vocab_size);
        }

        let mut valid_eos: Vec<TokenId> = eos_token_ids
            .iter()
            .copied()
            .filter(|&id| (id as usize) < vocab_size)
            .collect();
        valid_eos.sort_unstable();
        valid_eos.dedup();

        // Mark EOS tokens with TokTrie's special marker so llguidance never matches them as plain text.
        for &eos_id in &valid_eos {
            let slot = &mut words[eos_id as usize];
            if slot.first().copied() != Some(TokTrie::SPECIAL_TOKEN_MARKER) {
                let mut marked = Vec::with_capacity(slot.len().max(8) + 1);
                marked.push(TokTrie::SPECIAL_TOKEN_MARKER);
                if slot.is_empty() {
                    marked.extend_from_slice(format!("<eos_{eos_id}>").as_bytes());
                } else {
                    marked.extend_from_slice(slot);
                }
                *slot = marked;
            }
        }

        // If no EOS tokens were provided (e.g. minimal unit-test vocabs), append a synthetic
        // special EOS token past `vocab_size` so real token indices [0..vocab_size) stay untouched.
        let primary_eos = if let Some(&first) = valid_eos.first() {
            first
        } else {
            let synth_id = words.len() as u32;
            words.push(b"\xff<|onecat_eos|>".to_vec());
            valid_eos.push(synth_id);
            synth_id
        };

        let info = TokRxInfo::new(words.len() as u32, primary_eos);
        let trie = TokTrie::from(&info, &words).with_eos_tokens(&valid_eos);
        let canonical = tokenizer.is_some();
        Ok(Self {
            trie,
            vocab_size,
            tokenizer,
            canonical,
        })
    }

    pub fn from_vocab_pieces(vocab: &[String], eos_token_ids: &[u32]) -> Result<Self, String> {
        let words: Vec<Vec<u8>> = vocab.iter().map(|s| s.as_bytes().to_vec()).collect();
        Self::from_token_bytes(words, vocab.len(), eos_token_ids)
    }

    pub fn from_vocab_pieces_with_tokenizer(
        vocab: &[String],
        eos_token_ids: &[u32],
        hf_tokenizer: Arc<Tokenizer>,
    ) -> Result<Self, String> {
        let words: Vec<Vec<u8>> = vocab.iter().map(|s| s.as_bytes().to_vec()).collect();
        Self::from_token_bytes_with_tokenizer(words, vocab.len(), eos_token_ids, Some(hf_tokenizer))
    }

    pub fn into_tok_env(self) -> TokEnv {
        Arc::new(self)
    }
}

impl TokenizerEnv for OnecatTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        if s.is_empty() {
            return Vec::new();
        }
        if let Some(ref tok) = self.tokenizer
            && let Ok(text) = std::str::from_utf8(s)
        {
            if let Ok(ids) = tok.encode_prompt(text)
                && ids.iter().all(|&id| (id as usize) < self.vocab_size)
                && self.trie.decode_raw(&ids) == s
            {
                return ids;
            }
            if tok.is_tekken()
                && let Ok(ids) = tok.encode(text, false)
                && ids.iter().all(|&id| (id as usize) < self.vocab_size)
                && self.trie.decode_raw(&ids) == s
            {
                return ids;
            }
        }
        self.trie.greedy_tokenize(s)
    }

    fn tokenize_is_canonical(&self) -> bool {
        self.canonical
    }
}

/// Builds a shared `llguidance::ParserFactory` from a HuggingFace `tokenizer.json` if available
/// in `model_dir` or `pack_dir`, falling back seamlessly to decoded `vocab_pieces`.
pub fn build_parser_factory(
    model_dir: &Path,
    pack_dir: &Path,
    vocab_pieces: &[String],
    eos_token_ids: &[u32],
) -> Result<Arc<ParserFactory>, String> {
    build_parser_factory_for_mask(model_dir, pack_dir, vocab_pieces, eos_token_ids, false)
}

pub(crate) fn build_parser_factory_for_mask(
    model_dir: &Path,
    pack_dir: &Path,
    vocab_pieces: &[String],
    eos_token_ids: &[u32],
    qwen4_tool_tokens: bool,
) -> Result<Arc<ParserFactory>, String> {
    let vocab_size = vocab_pieces.len();
    let tok_loaded = [
        model_dir.join("tokenizer.json"),
        pack_dir.join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .and_then(|p| {
        let raw = std::fs::read_to_string(p).ok()?;
        let val = serde_json::from_str::<Value>(&raw).ok()?;
        let words = token_bytes_from_tokenizer_json(&val).ok()?;
        let tok = Tokenizer::from_bytes(raw.as_bytes())
            .ok()
            .map(|t| Arc::new(OnecatTokenizer::from_hf(t)));
        Some((words, tok))
    })
    .or_else(|| {
        [model_dir.join("tekken.json"), pack_dir.join("tekken.json")]
            .into_iter()
            .find(|p| p.is_file())
            .and_then(|p| {
                let tekken = TekkenTokenizer::from_file(&p).ok()?;
                let words = tekken.to_toktrie_bytes(TokTrie::SPECIAL_TOKEN_MARKER);
                let tok = Arc::new(OnecatTokenizer::from_tekken(tekken));
                Some((words, Some(tok)))
            })
    });

    let tok_env = match tok_loaded {
        Some((mut words, tok)) if vocab_size > 0 => {
            if qwen4_tool_tokens {
                expose_tool_delimiters(&mut words);
            }
            OnecatTokEnv::from_token_bytes_with_onecat_tokenizer(
                words,
                vocab_size,
                eos_token_ids,
                tok,
            )?
            .into_tok_env()
        }
        _ => OnecatTokEnv::from_vocab_pieces(vocab_pieces, eos_token_ids)?.into_tok_env(),
    };
    build_parser_factory_from_env(tok_env)
}

// HF / Tekken marks Qwen4 XML and Mistral 5 control tool delimiters as special. The tool grammar
// matches literal bytes, so the native single-token spellings would otherwise be masked out.
// Keep all other control tokens special. from_token_bytes re-marks every EOS.
fn expose_tool_delimiters(words: &mut [Vec<u8>]) {
    for word in words {
        if let Some(raw) = word.strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER])
            && matches!(
                raw,
                b"<tool_call>"
                    | b"</tool_call>"
                    | b"[TOOL_CALLS]"
                    | b"[ARGS]"
                    | b"[CALL_ID]"
                    | b"[THINK]"
                    | b"[/THINK]"
            )
        {
            word.remove(0);
        }
    }
}

/// Builds a `ParserFactory` directly from vocab strings and EOS token IDs (non-canonical fallback).
pub fn build_parser_factory_from_vocab(
    vocab: &[String],
    eos_token_ids: &[u32],
) -> Result<Arc<ParserFactory>, String> {
    let tok_env = OnecatTokEnv::from_vocab_pieces(vocab, eos_token_ids)?.into_tok_env();
    build_parser_factory_from_env(tok_env)
}

/// Builds a canonical `ParserFactory` from vocab strings, EOS IDs, and a real HF `Tokenizer`.
pub fn build_parser_factory_from_vocab_with_tokenizer(
    vocab: &[String],
    eos_token_ids: &[u32],
    hf_tokenizer: Arc<Tokenizer>,
) -> Result<Arc<ParserFactory>, String> {
    let tok_env =
        OnecatTokEnv::from_vocab_pieces_with_tokenizer(vocab, eos_token_ids, hf_tokenizer)?
            .into_tok_env();
    build_parser_factory_from_env(tok_env)
}

fn build_parser_factory_from_env(tok_env: TokEnv) -> Result<Arc<ParserFactory>, String> {
    let mut factory = ParserFactory::new_simple(&tok_env)
        .map_err(|e| format!("failed to initialize llguidance ParserFactory: {e}"))?;
    factory.quiet();
    Ok(Arc::new(factory))
}

pub(crate) fn single_byte_validator_factory() -> Result<&'static ParserFactory, String> {
    static FACTORY: OnceLock<Result<ParserFactory, String>> = OnceLock::new();
    FACTORY
        .get_or_init(|| {
            let env = ApproximateTokEnv::single_byte_env();
            let mut f = ParserFactory::new_simple(&env)
                .map_err(|e| format!("failed to initialize single-byte ParserFactory: {e}"))?;
            f.quiet();
            Ok(f)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn strip_inkling_thinking_open(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("<|message_model|>").unwrap_or(trimmed);
    rest.strip_prefix("<|content_thinking|>")
}

fn strip_leading_inkling_text_header(s: &str) -> &str {
    let trimmed = s.trim_start();
    let after_model = trimmed.strip_prefix("<|message_model|>").unwrap_or(trimmed);
    if let Some(after_text) = after_model.strip_prefix("<|content_text|>") {
        after_text
    } else {
        s
    }
}

/// Extracts the active structured output prefix after optional family-specific reasoning
/// (`<think>...</think>`, Gemma 4 `<|channel>thought...<channel|>`, or Inkling 2
/// `<|message_model|><|content_thinking|>...<|end_message|>` / `<|content_text|>`).
/// Returns `None` while reasoning is still open (leaving sampling unconstrained).
pub fn active_structured_prefix(
    prefix: &str,
    implicit_thinking: bool,
    trim_leading_ws: bool,
) -> Option<&str> {
    let trimmed = prefix.trim_start();
    let slice = if let Some(rest) = trimmed.strip_prefix("<|channel>thought") {
        let close_rel = rest.find("<channel|>")?;
        &rest[close_rel + "<channel|>".len()..]
    } else if let Some(after_open) = strip_inkling_thinking_open(trimmed) {
        let text_end = after_open
            .find("<|content_text|>")
            .map(|i| (i, i + "<|content_text|>".len(), false));
        let msg_end = after_open
            .find("<|end_message|>")
            .map(|i| (i, i + "<|end_message|>".len(), true));
        let (_, end_off, via_end_msg) = match (text_end, msg_end) {
            (Some(a), Some(b)) => {
                if a.0 <= b.0 {
                    a
                } else {
                    b
                }
            }
            (a, b) => a.or(b)?,
        };
        let tail = &after_open[end_off..];
        if via_end_msg {
            strip_leading_inkling_text_header(tail)
        } else {
            tail
        }
    } else if implicit_thinking {
        let close_candidates = [
            ("</think>", false),
            ("[/THINK]", false),
            ("<channel|>", false),
            ("<|content_text|>", false),
            ("<|end_message|>", true),
        ];
        let (_, end_off, via_end_msg) = close_candidates
            .into_iter()
            .filter_map(|(tag, is_end)| prefix.find(tag).map(|i| (i, i + tag.len(), is_end)))
            .min_by_key(|&(i, _, _)| i)?;
        let tail = &prefix[end_off..];
        if via_end_msg {
            strip_leading_inkling_text_header(tail)
        } else {
            tail
        }
    } else if trimmed.starts_with("<think>") {
        let idx = prefix.find("</think>")?;
        &prefix[idx + "</think>".len()..]
    } else if let Some(rest) = trimmed.strip_prefix("[THINK]") {
        let close_rel = rest.find("[/THINK]")?;
        &rest[close_rel + "[/THINK]".len()..]
    } else {
        prefix
    };
    if trim_leading_ws {
        Some(slice.trim_start_matches(|c: char| c.is_ascii_whitespace()))
    } else {
        Some(slice)
    }
}

pub(crate) fn extract_json_candidate(output: &str, strict: bool) -> Result<&str, String> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return Err("empty output when JSON was expected".to_string());
    }
    if strict {
        return Ok(trimmed);
    }
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let after_lang = after_open
            .find('\n')
            .map_or(after_open, |nl| &after_open[nl + 1..]);
        if let Some(body) = after_lang.strip_suffix("```") {
            return Ok(body.trim());
        }
    }
    Ok(trimmed)
}

/// Truncates and masks trailing pad bits of a `SimpleVob` `u32` slice to exact `vocab_size`.
pub fn truncate_bitmask_words(src: &[u32], vocab_size: usize) -> Vec<u32> {
    let num_words = vocab_size.div_ceil(32);
    let mut out = vec![0u32; num_words];
    let copy_len = src.len().min(num_words);
    out[..copy_len].copy_from_slice(&src[..copy_len]);
    let rem = vocab_size % 32;
    if rem != 0 && !out.is_empty() {
        out[num_words - 1] &= (1u32 << rem) - 1;
    }
    out
}

/// Unpacks a compact `u32` bitmask into a byte mask (`1` = allowed, `0` = masked),
/// skipping zero words and visiting only set bits via `trailing_zeros`.
pub fn unpack_bitmask_u32(words: &[u32], vocab_size: usize) -> Vec<u8> {
    let mut mask = vec![0u8; vocab_size];
    for (w_idx, &word) in words.iter().enumerate() {
        let mut bits = word;
        let base = w_idx * 32;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let idx = base + tz;
            if idx < vocab_size {
                mask[idx] = 1;
            }
            bits &= bits - 1;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{
        ConstraintKind, LlGuidanceConstraint, ToolChoice, ToolGrammarOptions, compile_tool_grammar,
    };
    use crate::parsers::ParserFamily;
    use serde_json::json;

    #[test]
    fn qwen4_required_tool_mask_accepts_native_delimiters_only_in_tool_mode() {
        let mut words: Vec<_> = (0..128u8).map(|b| vec![b]).collect();
        for s in ["<tool_call>", "</tool_call>", "<tool_response>", "<eos>"] {
            let mut word = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            word.extend_from_slice(s.as_bytes());
            words.push(word);
        }
        let tools = [json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        })];
        let mut opts = ToolGrammarOptions::new(ParserFamily::Qwen4);
        opts.parallel_tool_calls = false;
        opts.allow_optional_think = false;
        let c = compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
            .unwrap()
            .unwrap();
        assert!(c.qwen4_tool_tokens);
        let size = words.len();
        for tool_mode in [false, true] {
            if tool_mode {
                expose_tool_delimiters(&mut words);
            }
            let env = OnecatTokEnv::from_token_bytes(words.clone(), size, &[131]).unwrap();
            let factory = build_parser_factory_from_env(env.into_tok_env()).unwrap();
            let mask = c.instantiate(&factory, size, true, false).unwrap();
            let allowed = |prefix: &str| {
                unpack_bitmask_u32(&mask.bitmask_for_prefix(prefix, size).unwrap(), size)
            };
            let start = allowed("");
            assert_eq!(start[128], u8::from(tool_mode));
            assert_eq!(start[130], 0);
            let close = allowed("<tool_call>\n<function=lookup>\n</function>\n");
            assert_eq!(close[129], u8::from(tool_mode));
            assert_eq!(close[131], 0);
        }
    }

    #[test]
    fn onecat_tok_env_canonical_bpe_beats_greedy_trie_and_non_canonical_blocks_jump_forward() {
        let mut words: Vec<Vec<u8>> =
            ["<", "f", "u", "n", "=", "<f", "fu", "fun", "fun=", "a", "b"]
                .iter()
                .map(|s| s.as_bytes().to_vec())
                .collect();
        // Token 11 is a single non-UTF8 raw byte (first byte of UTF-8 `é`); token 12 is EOS.
        words.push(vec![0xC3]);
        words.push(b"<eos>".to_vec());
        let size = words.len();
        let bpe_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": 12,
                "content": "<eos>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "<": 0, "f": 1, "u": 2, "n": 3, "=": 4,
                    "<f": 5, "fu": 6, "fun": 7, "fun=": 8,
                    "a": 9, "b": 10, "<raw_c3>": 11, "<eos>": 12
                },
                "merges": ["f u", "fu n", "fun =", "< f"]
            }
        });
        let hf_tok = Arc::new(Tokenizer::from_bytes(bpe_json.to_string().as_bytes()).unwrap());
        let grammar = ConstraintKind::Grammar {
            lark: "start: \"<fun=\" (\"a\" | \"b\")".to_string(),
        };

        // 1. Canonical HF BPE tokenizer emits native BPE merges [0, 8] ("<" + "fun="),
        //    NOT greedy byte-trie [5, 2, 3, 4] ("<f", "u", "n", "=").
        let canonical_env =
            OnecatTokEnv::from_token_bytes_with_tokenizer(words.clone(), size, &[12], Some(hf_tok))
                .unwrap();
        assert!(canonical_env.tokenize_is_canonical());
        assert_eq!(canonical_env.tokenize_bytes(b"<fun="), vec![0, 8]);
        assert_eq!(canonical_env.tok_trie().decode_raw(&[0, 8]), b"<fun=");
        // Non-UTF8 partial bytes safely fall back to greedy byte-trie tokenization.
        assert_eq!(canonical_env.tokenize_bytes(&[0xC3]), vec![11]);

        let canonical_factory =
            build_parser_factory_from_env(canonical_env.into_tok_env()).unwrap();
        let canonical_llg = LlGuidanceConstraint::from_factory(
            &canonical_factory,
            grammar.clone(),
            size,
            true,
            false,
        )
        .unwrap();
        assert_eq!(canonical_llg.forced_tokens_for_prefix("", size), vec![0, 8]);

        // 2. Non-canonical vocab-only fallback reports canonical=false and NEVER Jump-Forwards.
        let fallback_env = OnecatTokEnv::from_token_bytes(words, size, &[12]).unwrap();
        assert!(!fallback_env.tokenize_is_canonical());
        assert_eq!(fallback_env.tokenize_bytes(b"<fun="), vec![5, 2, 3, 4]);

        let fallback_factory = build_parser_factory_from_env(fallback_env.into_tok_env()).unwrap();
        let fallback_llg =
            LlGuidanceConstraint::from_factory(&fallback_factory, grammar, size, true, false)
                .unwrap();
        assert!(fallback_llg.forced_tokens_for_prefix("", size).is_empty());
        assert!(fallback_llg.forced_tokens().is_empty());
        assert!(fallback_llg.bitmask_for_prefix("", size).is_some());
    }

    #[test]
    fn mistral5_tekken_grammar_exposes_tool_delimiters_and_strips_think() {
        assert!(active_structured_prefix("[THINK]draft", false, true).is_none());
        assert_eq!(
            active_structured_prefix("[THINK]draft[/THINK]\n{\"a\":1}", false, true),
            Some("{\"a\":1}")
        );
        assert!(active_structured_prefix("draft", true, true).is_none());
        assert_eq!(
            active_structured_prefix("draft[/THINK] {\"a\":1}", true, true),
            Some("{\"a\":1}")
        );

        let mut words: Vec<_> = (0..128u8).map(|b| vec![b]).collect();
        // 128=[TOOL_CALLS], 129=[ARGS], 130=[CALL_ID], 131=</s>
        for s in ["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "</s>"] {
            let mut word = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            word.extend_from_slice(s.as_bytes());
            words.push(word);
        }
        let tools = [json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
                "additionalProperties": false
            }
        })];
        let mut opts = ToolGrammarOptions::new(ParserFamily::Mistral5);
        opts.parallel_tool_calls = false;
        opts.allow_optional_think = false;
        let c = compile_tool_grammar(Some(&tools), &ToolChoice::Required, opts)
            .unwrap()
            .unwrap();
        assert!(c.qwen4_tool_tokens);
        let size = words.len();
        expose_tool_delimiters(&mut words);
        let env = OnecatTokEnv::from_token_bytes(words, size, &[131]).unwrap();
        let factory = build_parser_factory_from_env(env.into_tok_env()).unwrap();
        let mask = c.instantiate(&factory, size, true, false).unwrap();
        let allowed = |prefix: &str| {
            unpack_bitmask_u32(&mask.bitmask_for_prefix(prefix, size).unwrap(), size)
        };
        let start = allowed("");
        assert_eq!(start[128], 1); // [TOOL_CALLS] allowed
        assert_eq!(start[131], 0); // </s> blocked
        let after_name = allowed("[TOOL_CALLS]lookup");
        assert_eq!(after_name[129], 1); // [ARGS] allowed directly
        assert_eq!(after_name[130], 1); // [CALL_ID] also allowed
        let done = allowed("[TOOL_CALLS]lookup[CALL_ID]c1[ARGS]{\"q\":\"ok\"}");
        assert_eq!(done[131], 1); // </s> allowed after closing brace
    }

    #[test]
    fn tekken_json_parser_factory_loads_and_supports_canonical_jump_forward() {
        use base64::Engine as _;
        let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
        let mut vocab: Vec<Value> = (0u16..256)
            .map(|b| json!({"rank": b, "token_bytes": b64(&[b as u8]), "token_str": null}))
            .collect();
        vocab.push(json!({"rank": 256, "token_bytes": b64(b"lookup"), "token_str": "lookup"}));
        let total = 1000 + vocab.len();
        let tekken_doc = json!({
            "config": {
                "pattern": r"[^\r\n\p{L}\p{N}]?[\p{L}]+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+",
                "num_vocab_tokens": total,
                "default_vocab_size": total,
                "default_num_special_tokens": 1000,
                "version": "v15"
            },
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
                {"rank": 32, "token_str": "[ARGS]", "is_control": true},
                {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
                {"rank": 34, "token_str": "[THINK]", "is_control": false},
                {"rank": 35, "token_str": "[/THINK]", "is_control": false}
            ],
            "vocab": vocab
        });

        let dir = std::env::temp_dir().join(format!(
            "onecat_serve_tekken_test_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), tekken_doc.to_string()).unwrap();

        let vocab_pieces: Vec<String> = (0..total).map(|i| format!("t{i}")).collect();
        let factory = build_parser_factory_for_mask(&dir, &dir, &vocab_pieces, &[2], true).unwrap();
        let grammar = ConstraintKind::Grammar {
            lark: "start: \"[TOOL_CALLS]lookup[ARGS]\" (\"a\" | \"b\")".to_string(),
        };
        let llg =
            LlGuidanceConstraint::from_factory(&factory, grammar, total, true, false).unwrap();
        // Canonical Tekken Jump-Forward emits native [TOOL_CALLS] (9), "lookup" (1256), [ARGS] (32).
        assert_eq!(llg.forced_tokens_for_prefix("", total), vec![9, 1256, 32]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
