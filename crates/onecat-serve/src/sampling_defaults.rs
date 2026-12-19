// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Model `generation_config.json` default sampling resolver,
// Anthropic `document` block extractor, and `thinking.budget_tokens` TokenMaskProvider.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use onecat_engine::request::TokenMaskProvider;
use onecat_engine::{MAX_TOP_LOGPROBS, SamplingParams};
use serde_json::Value;

use crate::parsers::ParserFamily;

/// Maximum supported candidate choices (`n`) per OpenAI request.
pub const MAX_CHOICES_N: usize = 16;

/// Raw client-supplied sampling fields validated before defaults or clamping are applied.
#[derive(Debug, Default)]
pub struct SamplingValidationInput<'a> {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub logit_bias: Option<&'a HashMap<String, f32>>,
    pub max_tokens: Option<usize>,
    pub n: Option<usize>,
    pub top_logprobs: Option<usize>,
    pub logprobs_count: Option<usize>,
    pub vocab_size: Option<usize>,
}

/// Parses a client-supplied `logit_bias` key as a non-negative 32-bit integer token ID.
/// Rejects non-digits, signs (`-1`, `+32`), whitespace, empty strings, and `i32` overflow so
/// malformed keys are never silently ignored.
fn parse_logit_bias_token_id(key: &str) -> Result<i32, String> {
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "`logit_bias` key '{key}' must be a non-negative integer token ID"
        ));
    }
    key.parse::<i32>().map_err(|_| {
        format!("`logit_bias` key '{key}' is out of range for a non-negative 32-bit token ID")
    })
}

/// Validates client-supplied sampling parameters, returning an actionable error message
/// for HTTP 400 (`invalid_request_error`) responses instead of silently clamping invalid values.
pub fn validate_sampling_input(inp: &SamplingValidationInput<'_>) -> Result<(), String> {
    if let Some(t) = inp.temperature
        && (!t.is_finite() || t < 0.0)
    {
        return Err(format!(
            "`temperature` must be a finite number >= 0.0 (got {t})"
        ));
    }
    if let Some(p) = inp.top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(format!(
            "`top_p` must be a finite number in (0.0, 1.0] (got {p})"
        ));
    }
    if let Some(k) = inp.top_k
        && k < -1
    {
        return Err(format!("`top_k` must be >= -1 (got {k})"));
    }
    if let Some(mp) = inp.min_p
        && (!mp.is_finite() || !(0.0..=1.0).contains(&mp))
    {
        return Err(format!(
            "`min_p` must be a finite number in [0.0, 1.0] (got {mp})"
        ));
    }
    if let Some(rp) = inp.repetition_penalty
        && (!rp.is_finite() || rp <= 0.0)
    {
        return Err(format!(
            "`repetition_penalty` must be a finite number > 0.0 (got {rp})"
        ));
    }
    if let Some(pp) = inp.presence_penalty
        && (!pp.is_finite() || !(-2.0..=2.0).contains(&pp))
    {
        return Err(format!(
            "`presence_penalty` must be a finite number in [-2.0, 2.0] (got {pp})"
        ));
    }
    if let Some(fp) = inp.frequency_penalty
        && (!fp.is_finite() || !(-2.0..=2.0).contains(&fp))
    {
        return Err(format!(
            "`frequency_penalty` must be a finite number in [-2.0, 2.0] (got {fp})"
        ));
    }
    if let Some(bias) = inp.logit_bias {
        // Sort raw keys first so validation errors are deterministic across HashMap seeds.
        let mut entries: Vec<(&str, f32)> = bias.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        entries.sort_unstable_by_key(|&(k, _)| k);
        let mut seen: BTreeMap<i32, &str> = BTreeMap::new();
        for (k, v) in entries {
            if !v.is_finite() {
                return Err(format!(
                    "`logit_bias` value for token '{k}' must be finite (got {v})"
                ));
            }
            let tok_id = parse_logit_bias_token_id(k)?;
            if let Some(vocab_size) = inp.vocab_size
                && vocab_size > 0
                && (tok_id as usize) >= vocab_size
            {
                return Err(format!(
                    "`logit_bias` token ID {tok_id} is out of vocab range [0, {vocab_size})"
                ));
            }
            if let Some(prev_key) = seen.insert(tok_id, k) {
                return Err(format!(
                    "`logit_bias` contains duplicate entries for token ID {tok_id} (keys '{prev_key}' and '{k}')"
                ));
            }
        }
    }
    if inp.max_tokens == Some(0) {
        return Err("`max_tokens` must be >= 1 (got 0)".to_string());
    }
    if let Some(n) = inp.n
        && !(1..=MAX_CHOICES_N).contains(&n)
    {
        return Err(format!("`n` must be in [1, {MAX_CHOICES_N}] (got {n})"));
    }
    if let Some(tlp) = inp.top_logprobs
        && tlp > MAX_TOP_LOGPROBS
    {
        return Err(format!(
            "`top_logprobs` must be in [0, {MAX_TOP_LOGPROBS}] (got {tlp})"
        ));
    }
    if let Some(lpc) = inp.logprobs_count
        && lpc > MAX_TOP_LOGPROBS
    {
        return Err(format!(
            "`logprobs` must be in [0, {MAX_TOP_LOGPROBS}] (got {lpc})"
        ));
    }
    Ok(())
}

/// Validates `/v1/completions`-specific compatibility parameters (`suffix`, `best_of`) before
/// prompt encoding so unsupported non-default options fail fast with HTTP 400.
pub fn validate_completion_compat(
    suffix: Option<&str>,
    best_of: Option<usize>,
    n: Option<usize>,
) -> Result<(), String> {
    if suffix.is_some_and(|s| !s.is_empty()) {
        return Err("`suffix` is not supported on `/v1/completions`".to_string());
    }
    if let Some(best_of) = best_of {
        let eff_n = n.unwrap_or(1);
        if best_of < eff_n {
            return Err(format!("`best_of` ({best_of}) must be >= `n` ({eff_n})"));
        }
        if best_of > eff_n {
            return Err(format!(
                "`best_of` > `n` is not supported on `/v1/completions` (got best_of={best_of}, n={eff_n})"
            ));
        }
    }
    Ok(())
}

/// Extended OpenAI/Anthropic/Responses sampling inputs unified into a single builder.
#[derive(Debug, Default)]
pub(crate) struct SamplingInput<'a> {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub max_tokens: usize,
    pub stop_strings: Vec<String>,
    pub seed: Option<u64>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub logit_bias: Option<&'a HashMap<String, f32>>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub n: Option<usize>,
    pub session_id: Option<u64>,
}

/// Deterministically hashes an optional caller session identifier (`user`, `session_id`, or
/// Anthropic `metadata.user_id`) into a non-zero 64-bit FNV-1a session key.
pub(crate) fn hash_session_key(raw: Option<&str>) -> Option<u64> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut h: u64 = 14695981039346656037;
    for &b in trimmed.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    Some(h)
}

/// Generates a fresh 64-bit random seed for requests that omit `seed`.
///
/// Using OS-backed UUIDv4 entropy ensures independent requests with `temperature > 0`
/// sample distinct stochastic trajectories instead of replaying a fixed default seed,
/// while requests passing an explicit `seed` remain strictly deterministic.
pub(crate) fn random_request_seed() -> u64 {
    let bits = uuid::Uuid::new_v4().as_u128();
    (bits as u64) ^ ((bits >> 64) as u64)
}

/// Builds engine `SamplingParams` from HTTP request parameters.
pub(crate) fn build_sampling_params(inp: SamplingInput<'_>) -> SamplingParams {
    let mut logit_bias = Vec::new();
    if let Some(map) = inp.logit_bias {
        let mut raw: Vec<(&str, f32)> = map.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        raw.sort_unstable_by_key(|&(k, _)| k);
        let mut by_id: BTreeMap<i32, f32> = BTreeMap::new();
        for (k, v) in raw {
            if let Ok(tok_id) = parse_logit_bias_token_id(k)
                && v.is_finite()
            {
                by_id.insert(tok_id, v.clamp(-100.0, 100.0));
            }
        }
        logit_bias = by_id.into_iter().filter(|&(_, v)| v != 0.0).collect();
    }
    let want_logprobs = inp.logprobs.unwrap_or(false) || inp.top_logprobs.unwrap_or(0) > 0;
    SamplingParams {
        temperature: inp.temperature.unwrap_or(0.0).max(0.0),
        top_p: inp.top_p.unwrap_or(1.0).clamp(1e-6, 1.0),
        top_k: inp.top_k.unwrap_or(-1),
        max_tokens: inp.max_tokens.max(1),
        stop_token_ids: Vec::new(),
        stop_strings: inp.stop_strings,
        seed: inp.seed.unwrap_or_else(random_request_seed),
        repetition_penalty: inp.repetition_penalty.unwrap_or(1.0).max(1e-4),
        presence_penalty: inp.presence_penalty.unwrap_or(0.0),
        frequency_penalty: inp.frequency_penalty.unwrap_or(0.0),
        min_p: inp.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        logit_bias,
        logprobs: want_logprobs,
        top_logprobs: inp.top_logprobs.unwrap_or(0).min(MAX_TOP_LOGPROBS),
        n: inp.n.unwrap_or(1).clamp(1, MAX_CHOICES_N),
        session_id: inp.session_id,
    }
}

/// Builds engine `SamplingParams` applying `generation_config.json` (or model-family fallback)
/// defaults for omitted fields while keeping explicit `temperature=0` pure greedy.
pub(crate) fn build_sampling_params_with_defaults(
    defaults: &DefaultSamplingConfig,
    mut inp: SamplingInput<'_>,
) -> SamplingParams {
    defaults.apply_input(&mut inp);
    build_sampling_params(inp)
}

/// Resolved `(temperature, top_p, top_k, repetition_penalty, presence_penalty)` tuple after applying defaults.
pub type AppliedSamplingDefaults = (
    Option<f32>,
    Option<f32>,
    Option<i32>,
    Option<f32>,
    Option<f32>,
);

/// Model-provided default sampling parameters loaded once from `generation_config.json`
/// (with official model-family fallbacks when a checkpoint omits `generation_config.json`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DefaultSamplingConfig {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
}

impl DefaultSamplingConfig {
    /// Loads `generation_config.json` from `model_dir` or `pack_dir` (empty when `default_greedy`).
    pub fn from_model_dirs(model_dir: &Path, pack_dir: &Path, default_greedy: bool) -> Self {
        Self::from_model_dirs_for_family(model_dir, pack_dir, "", default_greedy)
    }

    /// Loads `generation_config.json` when present, falling back to official model-family defaults.
    pub fn from_model_dirs_for_family(
        model_dir: &Path,
        pack_dir: &Path,
        arch_hint: &str,
        default_greedy: bool,
    ) -> Self {
        if default_greedy {
            return Self::default();
        }
        for dir in [model_dir, pack_dir] {
            if let Ok(raw) = fs::read_to_string(dir.join("generation_config.json"))
                && let Ok(val) = serde_json::from_str::<Value>(&raw)
            {
                return Self::from_json(&val);
            }
        }
        Self::family_fallback(arch_hint)
    }

    /// Official defaults when a checkpoint omits `generation_config.json`
    /// (DeepSeek-V4.1: T=1.0, top_p=1.0; Mistral 5: T=1.0, top_p=1.0, min_p=0.005).
    pub fn family_fallback(arch_hint: &str) -> Self {
        let low = arch_hint.to_ascii_lowercase();
        let has = |keys: &[&str]| keys.iter().any(|k| low.contains(k));
        if has(&["deepseek_v4", "deepseek-v4", "deepseekv4"]) {
            Self {
                temperature: Some(1.0),
                top_p: Some(1.0),
                ..Self::default()
            }
        } else if has(&["mistral5", "mistral-5", "mistral_5", "nemochonk"]) {
            Self {
                temperature: Some(1.0),
                top_p: Some(1.0),
                min_p: Some(0.005),
                ..Self::default()
            }
        } else if crate::parsers::muse_glimmer::is_muse_glimmer_ident(&low) {
            Self {
                temperature: Some(1.0),
                top_p: Some(0.95),
                top_k: Some(64),
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }

    pub fn from_json(val: &Value) -> Self {
        if val.get("do_sample").and_then(Value::as_bool) == Some(false) {
            return Self::default();
        }
        let f32_field = |k: &str| {
            val.get(k)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .filter(|v| v.is_finite())
        };
        let temperature = f32_field("temperature").filter(|&t| t > 0.0 && t <= 2.0);
        if temperature.is_none() {
            return Self::default();
        }
        let top_k = val
            .get("top_k")
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&k| k > 0);
        Self {
            temperature,
            top_p: f32_field("top_p").filter(|&p| p > 0.0 && p <= 1.0),
            top_k,
            min_p: f32_field("min_p").filter(|&m| m > 0.0 && m <= 1.0),
            repetition_penalty: f32_field("repetition_penalty").filter(|&r| r > 0.0 && r != 1.0),
            presence_penalty: f32_field("presence_penalty").filter(|&p| p != 0.0),
            frequency_penalty: f32_field("frequency_penalty").filter(|&f| f != 0.0),
        }
    }

    /// Applies defaults to a full `SamplingInput` while keeping explicit `temperature=0` greedy.
    pub(crate) fn apply_input(&self, inp: &mut SamplingInput<'_>) {
        let eff_temp = inp.temperature.or(self.temperature);
        let explicit_greedy = inp.temperature.is_some_and(|t| t <= 0.0);
        inp.temperature = eff_temp;
        if explicit_greedy || eff_temp.is_none_or(|t| t <= 0.0) {
            return;
        }
        inp.top_p = inp.top_p.or(self.top_p);
        inp.top_k = inp.top_k.or(self.top_k);
        inp.min_p = inp.min_p.or(self.min_p);
        inp.repetition_penalty = inp.repetition_penalty.or(self.repetition_penalty);
        inp.presence_penalty = inp.presence_penalty.or(self.presence_penalty);
        inp.frequency_penalty = inp.frequency_penalty.or(self.frequency_penalty);
    }

    /// Resolves effective `(temperature, top_p, top_k, repetition_penalty, presence_penalty)`.
    pub fn apply(
        &self,
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<i32>,
        repetition_penalty: Option<f32>,
        presence_penalty: Option<f32>,
    ) -> AppliedSamplingDefaults {
        let mut inp = SamplingInput {
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            presence_penalty,
            ..Default::default()
        };
        self.apply_input(&mut inp);
        (
            inp.temperature,
            inp.top_p,
            inp.top_k,
            inp.repetition_penalty,
            inp.presence_penalty,
        )
    }
}

/// Extracts plain text from an Anthropic `document` content block, or returns a descriptive error
/// for unsupported binary media types (such as `application/pdf`) instead of silently dropping it.
pub fn extract_anthropic_document_text(
    source: Option<&Value>,
    title: Option<&str>,
) -> Result<String, String> {
    let Some(src) = source.and_then(Value::as_object) else {
        return Err("Anthropic `document` block requires a `source` object".to_string());
    };
    let kind = src.get("type").and_then(Value::as_str).unwrap_or("");
    let body = match kind {
        "text" => src
            .get("data")
            .and_then(Value::as_str)
            .ok_or_else(|| "Anthropic text `document` block missing `source.data`".to_string())?
            .to_string(),
        "content" => {
            let mut joined = String::new();
            if let Some(arr) = src.get("content").and_then(Value::as_array) {
                for item in arr {
                    if let Some(t) = item.get("text").and_then(Value::as_str) {
                        if !joined.is_empty() {
                            joined.push('\n');
                        }
                        joined.push_str(t);
                    }
                }
            }
            joined
        }
        "base64" => {
            let media_type = src
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("application/octet-stream");
            if !(media_type.starts_with("text/")
                || media_type == "application/json"
                || media_type == "application/xml")
            {
                return Err(format!(
                    "unsupported Anthropic `document` media_type '{media_type}': render PDF/binary pages as `image` blocks or pass extracted plain text"
                ));
            }
            let b64 = src.get("data").and_then(Value::as_str).ok_or_else(|| {
                "Anthropic base64 `document` block missing `source.data`".to_string()
            })?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64.trim())
                .map_err(|e| format!("invalid base64 in Anthropic `document` block: {e}"))?;
            String::from_utf8(bytes)
                .map_err(|_| format!("Anthropic `document` ({media_type}) is not valid UTF-8"))?
        }
        other => {
            return Err(format!(
                "unsupported Anthropic `document` source type '{other}': pass `text` document or `image` blocks"
            ));
        }
    };
    if let Some(t) = title.filter(|s| !s.trim().is_empty()) {
        Ok(format!("<document title=\"{t}\">\n{body}\n</document>"))
    } else {
        Ok(body)
    }
}

/// Finds the model's closing reasoning tag token ID tailored to `family`
/// (`<|end_message|>` for Inkling-2, `<channel|>` for Gemma 4, `[/THINK]` for Mistral 5,
/// `</think>` for Qwen/DeepSeek).
pub fn find_close_think_token_for_family(
    vocab_pieces: &[String],
    family: ParserFamily,
) -> Option<(i32, &'static str)> {
    let candidates = crate::chat_template::mistral_chat::close_think_candidates(family);
    for &tag in candidates {
        if let Some(idx) = vocab_pieces.iter().position(|p| p == tag)
            && let Ok(id) = i32::try_from(idx)
        {
            return Some((id, tag));
        }
    }
    None
}

/// Finds the model's opening reasoning tag token ID for step-0 explicit thinking allowance
/// when `implicit_thinking` is `false`.
pub fn find_open_think_token_for_family(
    vocab_pieces: &[String],
    family: ParserFamily,
) -> Option<i32> {
    let candidates = crate::chat_template::mistral_chat::open_think_candidates(family);
    for &tag in candidates {
        if let Some(idx) = vocab_pieces.iter().position(|p| p == tag)
            && let Ok(id) = i32::try_from(idx)
        {
            return Some(id);
        }
    }
    None
}

/// Finds the model's closing reasoning tag token ID (`</think>`, `<|/content_thinking|>`, `<channel|>`).
pub fn find_close_think_token(vocab_pieces: &[String]) -> Option<(i32, &'static str)> {
    find_close_think_token_for_family(vocab_pieces, ParserFamily::Generic)
}

fn single_token_bitmask(token_id: i32, vocab_size: usize) -> Vec<u32> {
    let mut bits = vec![0u32; vocab_size.div_ceil(32)];
    if token_id >= 0 && (token_id as usize) < vocab_size {
        let idx = token_id as usize;
        bits[idx >> 5] |= 1u32 << (idx & 31);
    }
    bits
}

/// Enforces Anthropic `thinking.budget_tokens` by forcing the model's closing reasoning tag
/// (`</think>` / `<|end_message|>` / `<channel|>`) once thinking steps reach the budget,
/// allowing an optional step-0 opening reasoning token when `!implicit_thinking`, and
/// delegating seamlessly to any inner grammar/tool constraint after thinking closes.
pub struct ThinkingBudgetMask {
    budget_tokens: usize,
    close_token_id: i32,
    close_tag: &'static str,
    open_token_id: Option<i32>,
    implicit_thinking: bool,
    inner: Option<Arc<dyn TokenMaskProvider>>,
    thinking_steps: AtomicUsize,
}

impl ThinkingBudgetMask {
    pub fn new(
        budget_tokens: usize,
        close_token_id: i32,
        close_tag: &'static str,
        implicit_thinking: bool,
        inner: Option<Arc<dyn TokenMaskProvider>>,
    ) -> Self {
        Self {
            budget_tokens: budget_tokens.max(1),
            close_token_id,
            close_tag,
            open_token_id: None,
            implicit_thinking,
            inner,
            thinking_steps: AtomicUsize::new(0),
        }
    }

    pub fn with_open_think_token(mut self, open_token_id: Option<i32>) -> Self {
        self.open_token_id = open_token_id;
        self
    }

    fn is_in_thinking(&self, prefix: &str) -> bool {
        if prefix.contains(self.close_tag) {
            return false;
        }
        let trimmed = prefix.trim_start();
        self.implicit_thinking
            || trimmed.starts_with("<think>")
            || trimmed.starts_with("[THINK]")
            || trimmed.starts_with("<|content_thinking|>")
            || trimmed.starts_with("<|message_model|><|content_thinking|>")
            || trimmed.starts_with("<|channel>thought")
            || trimmed.starts_with("<|channel>")
    }

    fn should_allow_open_think(&self, prefix: &str) -> bool {
        !self.implicit_thinking
            && prefix.is_empty()
            && self.thinking_steps.load(Ordering::Relaxed) == 0
    }

    fn build_thinking_spec_masks(
        &self,
        closed_prefix: &str,
        draft_tokens: &[i32],
        base_step: usize,
        vocab_size: usize,
    ) -> Vec<Option<Vec<u32>>> {
        let mut masks: Vec<Option<Vec<u32>>> = Vec::with_capacity(draft_tokens.len() + 1);
        for j in 0..=draft_tokens.len() {
            if j > 0 && draft_tokens[j - 1] == self.close_token_id {
                if let Some(ref inner) = self.inner
                    && let Some(tail) =
                        inner.spec_verify_bitmasks(closed_prefix, &draft_tokens[j..], vocab_size)
                {
                    masks.extend(tail);
                } else {
                    masks.resize_with(draft_tokens.len() + 1, || None);
                }
                return masks;
            }
            if base_step + j >= self.budget_tokens {
                masks.push(Some(single_token_bitmask(self.close_token_id, vocab_size)));
            } else {
                masks.push(None);
            }
        }
        masks
    }
}

impl TokenMaskProvider for ThinkingBudgetMask {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        if self.is_in_thinking(prefix) {
            let step = self.thinking_steps.fetch_add(1, Ordering::Relaxed);
            if step >= self.budget_tokens {
                let mut mask = vec![0u8; vocab_size];
                if self.close_token_id >= 0 && (self.close_token_id as usize) < vocab_size {
                    mask[self.close_token_id as usize] = 1;
                }
                return Some(mask);
            }
            return None;
        }
        let mut mask = self
            .inner
            .as_ref()
            .and_then(|m| m.allowed_token_mask(prefix, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
            && open_id >= 0
            && (open_id as usize) < mask.len()
        {
            mask[open_id as usize] = 1;
        }
        Some(mask)
    }

    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        if self.is_in_thinking(prefix) {
            let step = self.thinking_steps.fetch_add(1, Ordering::Relaxed);
            if step >= self.budget_tokens {
                return Some(single_token_bitmask(self.close_token_id, vocab_size));
            }
            return None;
        }
        let mut bits = self
            .inner
            .as_ref()
            .and_then(|m| m.allowed_token_bitmask(prefix, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
            && open_id >= 0
            && (open_id as usize) < vocab_size
        {
            let idx = open_id as usize;
            bits[idx >> 5] |= 1u32 << (idx & 31);
        }
        Some(bits)
    }

    fn forced_tokens(&self, prefix: &str, vocab_size: usize) -> Vec<i32> {
        if self.is_in_thinking(prefix) {
            if self.thinking_steps.load(Ordering::Relaxed) >= self.budget_tokens {
                return vec![self.close_token_id];
            }
            return Vec::new();
        }
        if self.should_allow_open_think(prefix) && self.open_token_id.is_some() {
            return Vec::new();
        }
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |m| m.forced_tokens(prefix, vocab_size))
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        if self.is_in_thinking(prefix) {
            let base_step = self.thinking_steps.load(Ordering::Relaxed);
            let closed_prefix = format!("{prefix}{}", self.close_tag);
            let masks =
                self.build_thinking_spec_masks(&closed_prefix, draft_tokens, base_step, vocab_size);
            return masks.iter().any(Option::is_some).then_some(masks);
        }
        let mut masks = self
            .inner
            .as_ref()
            .and_then(|m| m.spec_verify_bitmasks(prefix, draft_tokens, vocab_size))?;
        if self.should_allow_open_think(prefix)
            && let Some(open_id) = self.open_token_id
        {
            if let Some(Some(bits)) = masks.first_mut()
                && open_id >= 0
                && (open_id as usize) < vocab_size
            {
                let idx = open_id as usize;
                bits[idx >> 5] |= 1u32 << (idx & 31);
            }
            if draft_tokens.first().copied() == Some(open_id) {
                let open_tag = if self.close_tag == "[/THINK]" {
                    "[THINK]"
                } else {
                    "<think>"
                };
                let closed_prefix = format!("{open_tag}{}", self.close_tag);
                let tail = self.build_thinking_spec_masks(
                    &closed_prefix,
                    &draft_tokens[1..],
                    0,
                    vocab_size,
                );
                masks.truncate(1);
                masks.extend(tail);
            }
        }
        Some(masks)
    }

    fn supports_spec_verify(&self, prefix: &str) -> bool {
        if self.is_in_thinking(prefix) {
            return false;
        }
        if self.should_allow_open_think(prefix) && self.open_token_id.is_some() {
            return false;
        }
        self.inner
            .as_ref()
            .is_none_or(|m| m.supports_spec_verify(prefix))
    }
}

/// Resolves `(enable_thinking, thinking_budget)` for OpenAI `/v1/chat/completions`, honoring
/// `enable_thinking`, `thinking_token_budget` (aliases `thinking_budget` / `max_thinking_tokens`),
/// and optional Anthropic-style `thinking: { type, budget_tokens }` (#1862).
pub fn resolve_openai_thinking_controls(
    enable_thinking: Option<bool>,
    thinking_token_budget: Option<usize>,
    thinking: Option<&crate::anthropic_types::AnthropicThinkingConfig>,
) -> (Option<bool>, Option<usize>) {
    let eff_enable = enable_thinking
        .or_else(|| thinking.map(|th| !th.kind.eq_ignore_ascii_case("disabled")))
        .or_else(|| (thinking_token_budget == Some(0)).then_some(false));
    if eff_enable == Some(false) {
        return (Some(false), None);
    }
    let budget = thinking_token_budget.filter(|&b| b > 0).or_else(|| {
        thinking
            .filter(|th| !th.kind.eq_ignore_ascii_case("disabled"))
            .and_then(|th| th.budget_tokens)
            .filter(|&b| b > 0)
    });
    (eff_enable, budget)
}

/// Wraps an optional base token mask with [`ThinkingBudgetMask`] when a positive budget and
/// model closing-reasoning token are both present.
pub fn wrap_thinking_budget(
    base_mask: Option<Arc<dyn TokenMaskProvider>>,
    budget: Option<usize>,
    close_think_token: Option<(i32, &'static str)>,
    open_think_token: Option<i32>,
    implicit_thinking: bool,
) -> Option<Arc<dyn TokenMaskProvider>> {
    if let (Some(b), Some((close_id, close_tag))) = (budget.filter(|&n| n > 0), close_think_token) {
        Some(Arc::new(
            ThinkingBudgetMask::new(b, close_id, close_tag, implicit_thinking, base_mask)
                .with_open_think_token(open_think_token),
        ))
    } else {
        base_mask
    }
}

#[cfg(test)]
#[path = "sampling_defaults_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "sampling_logit_bias_tests.rs"]
mod logit_bias_tests;
