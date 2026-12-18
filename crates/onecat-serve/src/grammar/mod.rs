// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — llguidance-powered CFG / JSON Schema / Regex structured outputs.

mod compiler;
pub mod single_tool_mask;
#[cfg(test)]
mod tests;
pub mod tool_grammar;
mod tool_grammar_dsml;
mod tool_grammar_qwen4;

use std::sync::{Arc, Mutex};

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokTrie};
use llguidance::{Matcher, ParserFactory};
use onecat_engine::request::TokenMaskProvider;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::parsers::ParserFamily;

pub use self::compiler::{JsonSchemaCompiler, StructuredConstraint, validate_json_response};
pub use self::single_tool_mask::SingleToolStopMask;
pub use self::tool_grammar::{
    ToolChoice, ToolDefinition, ToolGrammarOptions, build_tool_lark, compile_tool_grammar,
    extract_tool_definitions, parse_anthropic_tool_choice, parse_openai_tool_choice,
    resolve_active_mask_constraint, should_use_single_tool_stop_mask,
};
pub use crate::grammar_tok::{
    OnecatTokEnv, active_structured_prefix, build_parser_factory, build_parser_factory_from_vocab,
    build_parser_factory_from_vocab_with_tokenizer, truncate_bitmask_words, unpack_bitmask_u32,
};

/// Canonical type alias for `LlGuidanceConstraint` as a `TokenMaskProvider`.
pub type LlguidanceMaskProvider = LlGuidanceConstraint;

/// OpenAI / Anthropic / Responses structured output format specification.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        json_schema: Option<Box<JsonSchemaSpec>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        schema: Option<Box<Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
    },
    Regex {
        regex: String,
    },
    Grammar {
        grammar: String,
    },
}

/// Inner JSON Schema specification used by `response_format.json_schema`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct JsonSchemaSpec {
    #[serde(default = "default_schema_name")]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub schema: Value,
    #[serde(default)]
    pub strict: bool,
}

pub(super) fn default_schema_name() -> String {
    "structured_output".to_string()
}

/// Byte-mask interface (`1` = allowed, `0` = masked) for constrained sampling.
pub trait AllowedTokenMask: Send + Sync {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConstraintKind {
    JsonObject,
    JsonSchema {
        name: String,
        description: Option<String>,
        schema: Value,
        strict: bool,
    },
    Regex {
        pattern: String,
    },
    Grammar {
        lark: String,
    },
}

impl ConstraintKind {
    pub fn to_top_level_grammar(&self) -> TopLevelGrammar {
        match self {
            Self::JsonObject => TopLevelGrammar::from_json_schema(json!({ "type": "object" })),
            Self::JsonSchema { schema, .. } => TopLevelGrammar::from_json_schema(schema.clone()),
            Self::Regex { pattern } => TopLevelGrammar::from_regex(pattern),
            Self::Grammar { lark } => TopLevelGrammar::from_lark(lark.clone()),
        }
    }

    pub fn to_top_level_grammar_with_thinking(
        &self,
        optional_think_family: Option<ParserFamily>,
    ) -> TopLevelGrammar {
        if let Some(family) = optional_think_family {
            match self {
                Self::JsonObject => {
                    let lark = tool_grammar::build_json_with_optional_thinking_lark(
                        &json!({ "type": "object" }),
                        family,
                    );
                    return TopLevelGrammar::from_lark(lark);
                }
                Self::JsonSchema { schema, .. } => {
                    let lark = tool_grammar::build_json_with_optional_thinking_lark(schema, family);
                    return TopLevelGrammar::from_lark(lark);
                }
                Self::Regex { .. } | Self::Grammar { .. } => {}
            }
        }
        self.to_top_level_grammar()
    }

    pub fn is_json(&self) -> bool {
        matches!(self, Self::JsonObject | Self::JsonSchema { .. })
    }
}

struct MatcherRuntime {
    matcher: Matcher,
    tok_env: TokEnv,
    consumed_prefix: String,
    has_explicit_eos: bool,
}

impl MatcherRuntime {
    fn sync_to_prefix(&mut self, active: &str) -> Result<(), String> {
        if active == self.consumed_prefix {
            return Ok(());
        }
        if let Some(delta) = active.strip_prefix(&self.consumed_prefix)
            && self.try_advance_bytes(delta.as_bytes())?
        {
            self.consumed_prefix.push_str(delta);
            return Ok(());
        }
        // Non-monotonic prefix jump or cross-token merge: reset and replay cleanly.
        self.matcher
            .reset()
            .map_err(|e| format!("llguidance reset failed: {e}"))?;
        self.consumed_prefix.clear();
        if !active.is_empty() {
            let toks = self.tok_env.tokenize_bytes(active.as_bytes());
            if self.tok_env.tok_trie().decode_raw(&toks) != active.as_bytes() {
                return Err("prefix bytes cannot be represented in active vocabulary".to_string());
            }
            self.matcher
                .consume_tokens(&toks)
                .map_err(|e| format!("llguidance consume_tokens failed: {e}"))?;
            self.consumed_prefix.push_str(active);
        }
        Ok(())
    }

    fn try_advance_bytes(&mut self, delta: &[u8]) -> Result<bool, String> {
        if delta.is_empty() {
            return Ok(true);
        }
        let toks = self.tok_env.tokenize_bytes(delta);
        if self.tok_env.tok_trie().decode_raw(&toks) != delta {
            return Ok(false);
        }
        self.matcher
            .consume_tokens(&toks)
            .map_err(|e| format!("llguidance incremental consume failed: {e}"))?;
        Ok(true)
    }

    fn compute_vob(&mut self) -> Result<SimpleVob, String> {
        if self.matcher.is_error() {
            return Err(self
                .matcher
                .get_error()
                .unwrap_or_else(|| "llguidance matcher entered error state".to_string()));
        }
        if self.matcher.is_stopped() {
            let mut vob = self.tok_env.tok_trie().eos_token_set();
            if !self.has_explicit_eos {
                vob.set_all(false);
            }
            return Ok(vob);
        }
        self.matcher
            .compute_mask_or_eos()
            .map_err(|e| format!("llguidance compute_mask failed: {e}"))
    }
}

/// Live compiled `llguidance` structured-output constraint supporting:
/// - Compact `u32` token bitmasks directly from `toktrie::SimpleVob` (microsecond/step)
/// - Jump-Forward forced syntax spans (`forced_tokens` / `forced_bytes`)
/// - Implicit `<think>...</think>` bypass before constrained decoding activates
/// - `TokenMaskProvider` integration with `onecat-engine`
pub struct LlGuidanceConstraint {
    kind: ConstraintKind,
    implicit_thinking: bool,
    vocab_size: usize,
    runtime: Mutex<MatcherRuntime>,
}

impl std::fmt::Debug for LlGuidanceConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlGuidanceConstraint")
            .field("kind", &self.kind)
            .field("implicit_thinking", &self.implicit_thinking)
            .field("vocab_size", &self.vocab_size)
            .finish()
    }
}

impl LlGuidanceConstraint {
    pub fn from_factory(
        factory: &ParserFactory,
        kind: ConstraintKind,
        vocab_size: usize,
        has_explicit_eos: bool,
        implicit_thinking: bool,
    ) -> Result<Self, String> {
        Self::from_factory_with_thinking(
            factory,
            kind,
            vocab_size,
            has_explicit_eos,
            implicit_thinking,
            None,
        )
    }

    pub fn from_factory_with_thinking(
        factory: &ParserFactory,
        kind: ConstraintKind,
        vocab_size: usize,
        has_explicit_eos: bool,
        implicit_thinking: bool,
        optional_thinking_family: Option<ParserFamily>,
    ) -> Result<Self, String> {
        let eff_think = (!implicit_thinking)
            .then_some(optional_thinking_family)
            .flatten();
        let parser = factory
            .create_parser(kind.to_top_level_grammar_with_thinking(eff_think))
            .map_err(|e| format!("llguidance grammar compilation failed: {e}"))?;
        let matcher = Matcher::new(Ok(parser));
        if let Some(err) = matcher.get_error() {
            return Err(format!("llguidance matcher initialization error: {err}"));
        }
        Ok(Self {
            kind,
            implicit_thinking,
            vocab_size,
            runtime: Mutex::new(MatcherRuntime {
                matcher,
                tok_env: factory.tok_env().clone(),
                consumed_prefix: String::new(),
                has_explicit_eos,
            }),
        })
    }

    pub fn from_vocab(
        kind: ConstraintKind,
        vocab: &[String],
        eos_token_ids: &[u32],
        implicit_thinking: bool,
    ) -> Result<Self, String> {
        Self::from_vocab_with_thinking(kind, vocab, eos_token_ids, implicit_thinking, None)
    }

    pub fn from_vocab_with_thinking(
        kind: ConstraintKind,
        vocab: &[String],
        eos_token_ids: &[u32],
        implicit_thinking: bool,
        optional_thinking_family: Option<ParserFamily>,
    ) -> Result<Self, String> {
        let factory = build_parser_factory_from_vocab(vocab, eos_token_ids)?;
        Self::from_factory_with_thinking(
            &factory,
            kind,
            vocab.len(),
            !eos_token_ids.is_empty(),
            implicit_thinking,
            optional_thinking_family,
        )
    }

    pub fn from_vocab_with_tokenizer(
        kind: ConstraintKind,
        vocab: &[String],
        eos_token_ids: &[u32],
        hf_tokenizer: Arc<Tokenizer>,
        implicit_thinking: bool,
        optional_thinking_family: Option<ParserFamily>,
    ) -> Result<Self, String> {
        let f = build_parser_factory_from_vocab_with_tokenizer(vocab, eos_token_ids, hf_tokenizer)?;
        Self::from_factory_with_thinking(
            &f,
            kind,
            vocab.len(),
            !eos_token_ids.is_empty(),
            implicit_thinking,
            optional_thinking_family,
        )
    }

    pub fn kind(&self) -> &ConstraintKind {
        &self.kind
    }

    /// Computes the compact `u32` bitmask at the current matcher state (`bit i == 1` => allowed).
    pub fn compute_bitmask_u32(&self) -> Result<Vec<u32>, String> {
        let mut rt = self
            .runtime
            .lock()
            .map_err(|_| "llguidance runtime mutex poisoned".to_string())?;
        let vob = rt.compute_vob()?;
        Ok(truncate_bitmask_words(vob.as_slice(), self.vocab_size))
    }

    /// Computes the compact `u32` bitmask after syncing to `prefix`, returning `None` while
    /// `<think>...</think>` reasoning is still open or if the prefix leaves the grammar.
    pub fn bitmask_for_prefix(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        let active =
            active_prefix_for_constraint(prefix, self.implicit_thinking, self.kind.is_json())?;
        let mut rt = self.runtime.lock().ok()?;
        rt.sync_to_prefix(active).ok()?;
        let vob = rt.compute_vob().ok()?;
        let words = truncate_bitmask_words(vob.as_slice(), vocab_size);
        if words.iter().all(|&w| w == 0) {
            return None;
        }
        Some(words)
    }

    /// Computes deterministic Jump-Forward tokens guaranteed by the grammar at `prefix`
    /// without mutating the committed matcher state.
    pub fn forced_tokens_for_prefix(&self, prefix: &str, vocab_size: usize) -> Vec<i32> {
        let Some(active) =
            active_prefix_for_constraint(prefix, self.implicit_thinking, self.kind.is_json())
        else {
            return Vec::new();
        };
        let Ok(mut rt) = self.runtime.lock() else {
            return Vec::new();
        };
        if !rt.tok_env.tokenize_is_canonical() {
            return Vec::new();
        }
        if rt.sync_to_prefix(active).is_err() {
            return Vec::new();
        }
        if rt.matcher.is_stopped() || rt.matcher.is_error() {
            return Vec::new();
        }
        let limit = if vocab_size == 0 {
            self.vocab_size
        } else {
            vocab_size.min(self.vocab_size)
        };
        if limit == 0 {
            return Vec::new();
        }
        let eos_vob = rt.tok_env.tok_trie().eos_token_set();
        let eos_words = eos_vob.as_slice();
        let mut probe = rt.matcher.deep_clone();
        let mut out = Vec::new();
        const MAX_FF_TOKENS: usize = 128;

        while out.len() < MAX_FF_TOKENS && !probe.is_stopped() && !probe.is_error() {
            let ff = probe.compute_ff_tokens();
            if !ff.is_empty() {
                if !ff_tokens_roundtrip_cleanly(&rt.tok_env, &ff) {
                    break;
                }
                let mut advanced = false;
                for tok in ff {
                    if out.len() >= MAX_FF_TOKENS
                        || (tok as usize) >= limit
                        || bit_is_set(eos_words, tok as usize)
                    {
                        return out;
                    }
                    let Ok(tok_i32) = i32::try_from(tok) else {
                        return out;
                    };
                    if probe.consume_token(tok).is_err() {
                        return out;
                    }
                    out.push(tok_i32);
                    advanced = true;
                }
                if !advanced {
                    break;
                }
                continue;
            }

            let Ok(vob) = probe.compute_mask_or_eos() else {
                break;
            };
            let words = truncate_bitmask_words(vob.as_slice(), limit);
            let Some(only_tok) = single_allowed_token(&words) else {
                break;
            };
            if bit_is_set(eos_words, only_tok as usize) {
                break;
            }
            if probe.consume_token(only_tok).is_err() {
                break;
            }
            if let Ok(tok_i32) = i32::try_from(only_tok) {
                out.push(tok_i32);
            } else {
                break;
            }
        }
        out
    }

    /// Computes speculative verify bitmasks for `[prefix, prefix + d_0, ..., prefix + d_0..d_{K-1}]`
    /// (`len == draft_tokens.len() + 1`, each entry `Option<Vec<u32>>` of `vocab_size.div_ceil(32)`).
    /// Returns `None` when unconstrained across all verify positions (e.g. still inside `<think>`).
    /// Never returns an all-zero bitmask row (prevents GPU rejection sampling from emitting token 0).
    pub fn spec_verify_bitmasks_for_prefix(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        let num_pos = draft_tokens.len() + 1;
        let mut rt = self.runtime.lock().ok()?;

        if let Some(active) =
            active_prefix_for_constraint(prefix, self.implicit_thinking, self.kind.is_json())
        {
            rt.sync_to_prefix(active).ok()?;
            let mut probe = rt.matcher.deep_clone();
            let mut masks = advance_spec_probe(
                &mut probe,
                &rt.tok_env,
                rt.has_explicit_eos,
                draft_tokens,
                vocab_size,
            );
            sanitize_verify_bitmasks(&mut masks, &rt.tok_env, rt.has_explicit_eos, vocab_size);
            return Some(masks);
        }

        // Still inside reasoning at `prefix`: simulate appending draft tokens so a mid-round
        // `</think>` immediately engages grammar masking at the exact verify step after it.
        let mut sim_text = prefix.to_string();
        let mut out: Vec<Option<Vec<u32>>> = Vec::with_capacity(num_pos);
        out.push(None);

        for (j, &d) in draft_tokens.iter().enumerate() {
            if d >= 0 && (d as usize) < self.vocab_size {
                let raw = rt.tok_env.tok_trie().token(d as u32);
                let piece = raw
                    .strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER])
                    .unwrap_or(raw);
                sim_text.push_str(&String::from_utf8_lossy(piece));
            }
            if let Some(active) =
                active_prefix_for_constraint(&sim_text, self.implicit_thinking, self.kind.is_json())
            {
                let mut probe = rt.matcher.deep_clone();
                if probe.reset().is_err() {
                    out.resize(num_pos, None);
                    return Some(out);
                }
                if !active.is_empty() {
                    let toks = rt.tok_env.tokenize_bytes(active.as_bytes());
                    if rt.tok_env.tok_trie().decode_raw(&toks) != active.as_bytes()
                        || probe.consume_tokens(&toks).is_err()
                    {
                        // Draft token `d` closed `</think>` with invalid trailing bytes:
                        // force rejection of `d` at verify step `j` without emitting an all-zero
                        // row, and fill downstream unreachable rows with a safe non-zero fallback.
                        if let Some(slot) = out.get_mut(j) {
                            *slot = reject_token_bitmask(vocab_size, d);
                        }
                        let fallback =
                            safe_fallback_bitmask(&rt.tok_env, rt.has_explicit_eos, vocab_size);
                        out.resize(num_pos, fallback);
                        sanitize_verify_bitmasks(
                            &mut out,
                            &rt.tok_env,
                            rt.has_explicit_eos,
                            vocab_size,
                        );
                        return Some(out);
                    }
                }
                let rem_masks = advance_spec_probe(
                    &mut probe,
                    &rt.tok_env,
                    rt.has_explicit_eos,
                    &draft_tokens[j + 1..],
                    vocab_size,
                );
                out.extend(rem_masks);
                sanitize_verify_bitmasks(&mut out, &rt.tok_env, rt.has_explicit_eos, vocab_size);
                return Some(out);
            }
            out.push(None);
        }
        None
    }

    /// Directly advances the matcher by one sampled token ID (O(1) incremental step).
    pub fn advance_token(&self, token_id: u32) -> Result<(), String> {
        let mut rt = self
            .runtime
            .lock()
            .map_err(|_| "llguidance runtime mutex poisoned".to_string())?;
        rt.matcher
            .consume_token(token_id)
            .map_err(|e| format!("llguidance consume_token({token_id}) failed: {e}"))?;
        let piece = std::str::from_utf8(rt.tok_env.tok_trie().token(token_id))
            .ok()
            .map(ToOwned::to_owned);
        if let Some(p) = piece {
            rt.consumed_prefix.push_str(&p);
        }
        Ok(())
    }

    /// Fast-forward / Jump-Forward helper: returns deterministic syntax span tokens
    /// (e.g. `{"city":"`) forced by the current grammar state without advancing the matcher.
    pub fn forced_tokens(&self) -> Vec<u32> {
        let Ok(mut rt) = self.runtime.lock() else {
            return Vec::new();
        };
        if !rt.tok_env.tokenize_is_canonical() || rt.matcher.is_stopped() || rt.matcher.is_error() {
            return Vec::new();
        }
        let ff = rt.matcher.compute_ff_tokens();
        if ff_tokens_roundtrip_cleanly(&rt.tok_env, &ff) {
            ff
        } else {
            Vec::new()
        }
    }

    /// Fast-forward / Jump-Forward helper: returns deterministic syntax bytes forced next.
    pub fn forced_bytes(&self) -> Vec<u8> {
        let Ok(mut rt) = self.runtime.lock() else {
            return Vec::new();
        };
        if rt.matcher.is_stopped() || rt.matcher.is_error() {
            return Vec::new();
        }
        rt.matcher.compute_ff_bytes()
    }

    pub fn is_accepting(&self) -> bool {
        self.runtime
            .lock()
            .ok()
            .and_then(|mut rt| rt.matcher.is_accepting().ok())
            .unwrap_or(false)
    }

    pub fn is_stopped(&self) -> bool {
        self.runtime
            .lock()
            .map(|rt| rt.matcher.is_stopped())
            .unwrap_or(true)
    }
}

impl AllowedTokenMask for LlGuidanceConstraint {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        let words = self.bitmask_for_prefix(prefix, vocab_size)?;
        Some(unpack_bitmask_u32(&words, vocab_size))
    }
}

impl TokenMaskProvider for LlGuidanceConstraint {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        AllowedTokenMask::allowed_token_mask(self, prefix, vocab_size)
    }

    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        self.bitmask_for_prefix(prefix, vocab_size)
    }

    fn forced_tokens(&self, prefix: &str, vocab_size: usize) -> Vec<i32> {
        self.forced_tokens_for_prefix(prefix, vocab_size)
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        self.spec_verify_bitmasks_for_prefix(prefix, draft_tokens, vocab_size)
    }
}

fn active_prefix_for_constraint(
    prefix: &str,
    implicit_thinking: bool,
    is_json: bool,
) -> Option<&str> {
    let trimmed = prefix.trim_start();
    let had_think_close = implicit_thinking
        || trimmed.starts_with("<think>")
        || trimmed.starts_with("[THINK]")
        || trimmed.starts_with("<|channel>thought")
        || trimmed.starts_with("<|content_thinking|>")
        || trimmed.starts_with("<|message_model|><|content_thinking|>");
    active_structured_prefix(prefix, implicit_thinking, is_json || had_think_close)
}

fn compute_probe_bitmask(
    probe: &mut Matcher,
    tok_env: &TokEnv,
    has_explicit_eos: bool,
    vocab_size: usize,
) -> Option<Vec<u32>> {
    if probe.is_error() {
        return None;
    }
    if probe.is_stopped() {
        let mut vob = tok_env.tok_trie().eos_token_set();
        if !has_explicit_eos {
            vob.set_all(false);
        }
        return Some(truncate_bitmask_words(vob.as_slice(), vocab_size));
    }
    let vob = probe.compute_mask_or_eos().ok()?;
    Some(truncate_bitmask_words(vob.as_slice(), vocab_size))
}

fn safe_fallback_bitmask(
    tok_env: &TokEnv,
    has_explicit_eos: bool,
    vocab_size: usize,
) -> Option<Vec<u32>> {
    if !has_explicit_eos || vocab_size == 0 {
        return None;
    }
    let vob = tok_env.tok_trie().eos_token_set();
    let words = truncate_bitmask_words(vob.as_slice(), vocab_size);
    words.iter().any(|&w| w != 0).then_some(words)
}

fn reject_token_bitmask(vocab_size: usize, banned_token: i32) -> Option<Vec<u32>> {
    if vocab_size <= 1 || banned_token < 0 || (banned_token as usize) >= vocab_size {
        return None;
    }
    let words = vocab_size.div_ceil(32);
    let mut out = vec![u32::MAX; words];
    let rem = vocab_size & 31;
    if rem != 0
        && let Some(last) = out.last_mut()
    {
        *last = (1u32 << rem) - 1;
    }
    let idx = banned_token as usize;
    out[idx >> 5] &= !(1u32 << (idx & 31));
    out.iter().any(|&w| w != 0).then_some(out)
}

fn sanitize_verify_bitmasks(
    masks: &mut [Option<Vec<u32>>],
    tok_env: &TokEnv,
    has_explicit_eos: bool,
    vocab_size: usize,
) {
    let mut fallback: Option<Option<Vec<u32>>> = None;
    for slot in masks.iter_mut() {
        if slot
            .as_ref()
            .is_some_and(|words| words.iter().all(|&w| w == 0))
        {
            let fb = fallback
                .get_or_insert_with(|| safe_fallback_bitmask(tok_env, has_explicit_eos, vocab_size))
                .clone();
            *slot = fb;
        }
    }
}

fn advance_spec_probe(
    probe: &mut Matcher,
    tok_env: &TokEnv,
    has_explicit_eos: bool,
    draft_tokens: &[i32],
    vocab_size: usize,
) -> Vec<Option<Vec<u32>>> {
    let total = draft_tokens.len() + 1;
    let mut out: Vec<Option<Vec<u32>>> = Vec::with_capacity(total);
    let fallback = || safe_fallback_bitmask(tok_env, has_explicit_eos, vocab_size);

    for j in 0..total {
        let Some(bits) = compute_probe_bitmask(probe, tok_env, has_explicit_eos, vocab_size) else {
            out.resize(total, fallback());
            break;
        };
        let is_all_zero = bits.iter().all(|&w| w == 0);
        let next_allowed = if j < draft_tokens.len() && !is_all_zero {
            let d = draft_tokens[j];
            d >= 0 && (d as usize) < vocab_size && bit_is_set(&bits, d as usize)
        } else {
            false
        };
        if is_all_zero {
            out.push(fallback());
        } else {
            out.push(Some(bits));
        }
        if j == draft_tokens.len() {
            break;
        }
        if !next_allowed {
            out.resize(total, fallback());
            break;
        }
        let d = draft_tokens[j];
        if probe.consume_token(d as u32).is_err() {
            if let Some(slot) = out.last_mut() {
                let cleared_to_zero = if let Some(prev) = slot.as_mut() {
                    let idx = d as usize;
                    if let Some(w) = prev.get_mut(idx >> 5) {
                        *w &= !(1u32 << (idx & 31));
                    }
                    prev.iter().all(|&w| w == 0)
                } else {
                    false
                };
                if cleared_to_zero {
                    *slot = fallback();
                }
            }
            out.resize(total, fallback());
            break;
        }
    }
    out
}

#[inline]
fn bit_is_set(words: &[u32], idx: usize) -> bool {
    words
        .get(idx >> 5)
        .is_some_and(|&w| ((w >> (idx & 31)) & 1) != 0)
}

fn ff_tokens_roundtrip_cleanly(tok_env: &TokEnv, ff: &[u32]) -> bool {
    let bytes = tok_env.tok_trie().decode_raw(ff);
    !bytes.is_empty() && std::str::from_utf8(&bytes).is_ok() && tok_env.tokenize_bytes(&bytes) == ff
}

fn single_allowed_token(words: &[u32]) -> Option<u32> {
    let mut found: Option<u32> = None;
    for (w_idx, &word) in words.iter().enumerate() {
        let cnt = word.count_ones();
        if cnt == 0 {
            continue;
        }
        if cnt > 1 || found.is_some() {
            return None;
        }
        found = Some((w_idx as u32) * 32 + word.trailing_zeros());
    }
    found
}
