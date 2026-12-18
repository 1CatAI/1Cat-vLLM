// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — StructuredConstraint compilation, prompt instruction & byte-exact validation.

use std::sync::{Arc, OnceLock};

use llguidance::toktrie::TokenId;
use llguidance::{Matcher, ParserFactory};
use onecat_engine::request::TokenMaskProvider;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::grammar_tok::{extract_json_candidate, single_byte_validator_factory};
use crate::parsers::ParserFamily;

use super::{
    AllowedTokenMask, ConstraintKind, JsonSchemaSpec, LlGuidanceConstraint, ResponseFormat,
    default_schema_name,
};

/// Validated structured-output specification produced by `JsonSchemaCompiler::compile`.
#[derive(Debug, Clone)]
pub struct StructuredConstraint {
    pub kind: ConstraintKind,
    pub(crate) qwen4_tool_tokens: bool,
    vocab: Option<Arc<Vec<String>>>,
    hf_tokenizer: Option<Arc<Tokenizer>>,
    eos_token_ids: Vec<u32>,
    implicit_thinking: bool,
    optional_thinking_family: Option<ParserFamily>,
    lazy_matcher: Arc<OnceLock<Result<Arc<LlGuidanceConstraint>, String>>>,
}

impl StructuredConstraint {
    fn new(kind: ConstraintKind) -> Self {
        Self {
            kind,
            qwen4_tool_tokens: false,
            vocab: None,
            hf_tokenizer: None,
            eos_token_ids: Vec::new(),
            implicit_thinking: false,
            optional_thinking_family: None,
            lazy_matcher: Arc::new(OnceLock::new()),
        }
    }

    pub fn with_vocab(mut self, vocab: Vec<String>) -> Self {
        self.vocab = Some(Arc::new(vocab));
        self.lazy_matcher = Arc::new(OnceLock::new());
        self
    }

    pub fn with_shared_vocab(mut self, vocab: Arc<Vec<String>>) -> Self {
        self.vocab = Some(vocab);
        self.lazy_matcher = Arc::new(OnceLock::new());
        self
    }

    pub fn with_tokenizer(mut self, hf_tokenizer: Arc<Tokenizer>) -> Self {
        self.hf_tokenizer = Some(hf_tokenizer);
        self.lazy_matcher = Arc::new(OnceLock::new());
        self
    }

    pub fn with_eos_tokens(mut self, eos_token_ids: Vec<usize>) -> Self {
        self.eos_token_ids = eos_token_ids
            .into_iter()
            .filter_map(|id| u32::try_from(id).ok())
            .collect();
        self.lazy_matcher = Arc::new(OnceLock::new());
        self
    }

    pub fn with_implicit_thinking(mut self, implicit_thinking: bool) -> Self {
        self.implicit_thinking = implicit_thinking;
        self.lazy_matcher = Arc::new(OnceLock::new());
        self
    }

    /// Allows an optional family-specific reasoning prefix before JSON constraints
    /// when `parse_reasoning && !implicit_thinking`.
    pub fn with_optional_thinking(mut self, family: ParserFamily) -> Self {
        self.optional_thinking_family = Some(family);
        self.qwen4_tool_tokens |= matches!(family, ParserFamily::Qwen4 | ParserFamily::Mistral5);
        self.lazy_matcher = Arc::new(OnceLock::new());
        self
    }

    pub fn is_strict(&self) -> bool {
        match &self.kind {
            ConstraintKind::JsonObject => false,
            ConstraintKind::JsonSchema { strict, .. } => *strict,
            ConstraintKind::Regex { .. } | ConstraintKind::Grammar { .. } => true,
        }
    }

    /// Instantiates a fresh per-request `LlGuidanceConstraint` from a shared `ParserFactory`.
    pub fn instantiate(
        &self,
        factory: &ParserFactory,
        vocab_size: usize,
        has_explicit_eos: bool,
        implicit_thinking: bool,
    ) -> Result<LlGuidanceConstraint, String> {
        LlGuidanceConstraint::from_factory_with_thinking(
            factory,
            self.kind.clone(),
            vocab_size,
            has_explicit_eos,
            implicit_thinking,
            self.optional_thinking_family,
        )
    }

    fn get_or_init_matcher(&self) -> Option<&Arc<LlGuidanceConstraint>> {
        let vocab = self.vocab.as_ref()?;
        self.lazy_matcher
            .get_or_init(|| {
                let res = if let Some(ref tok) = self.hf_tokenizer {
                    LlGuidanceConstraint::from_vocab_with_tokenizer(
                        self.kind.clone(),
                        vocab,
                        &self.eos_token_ids,
                        Arc::clone(tok),
                        self.implicit_thinking,
                        self.optional_thinking_family,
                    )
                } else {
                    LlGuidanceConstraint::from_vocab_with_thinking(
                        self.kind.clone(),
                        vocab,
                        &self.eos_token_ids,
                        self.implicit_thinking,
                        self.optional_thinking_family,
                    )
                };
                res.map(Arc::new)
            })
            .as_ref()
            .ok()
    }

    /// Generates a concise system instruction guiding the model to emit the constrained format.
    pub fn system_instruction(&self) -> String {
        match &self.kind {
            ConstraintKind::JsonObject => {
                "Respond with a single valid JSON object only. Do not wrap the JSON in markdown code fences or add explanatory text."
                    .to_string()
            }
            ConstraintKind::JsonSchema {
                name,
                description,
                schema,
                ..
            } => {
                let schema_str = serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string());
                let desc = description
                    .as_deref()
                    .map(|d| format!(" ({d})"))
                    .unwrap_or_default();
                format!(
                    "Respond with a single valid JSON value conforming strictly to the JSON Schema \"{name}\"{desc}: {schema_str}. Output raw JSON only with no markdown fences or extra commentary."
                )
            }
            ConstraintKind::Regex { pattern } => {
                format!("Respond with text strictly matching the regular expression: {pattern}")
            }
            ConstraintKind::Grammar { .. } => {
                "Respond strictly according to the provided formal grammar with no extra commentary."
                    .to_string()
            }
        }
    }

    /// Validates generated text against the compiled `llguidance` grammar (byte-exact).
    pub fn validate(&self, output: &str) -> Result<Value, String> {
        let candidate = if self.kind.is_json() {
            extract_json_candidate(output, self.is_strict())?
        } else {
            output
        };
        validate_with_llguidance(&self.kind, candidate)?;
        if self.kind.is_json() {
            let value: Value = serde_json::from_str(candidate)
                .map_err(|e| format!("output is not valid JSON: {e}"))?;
            if matches!(self.kind, ConstraintKind::JsonObject) && !value.is_object() {
                return Err(
                    "json_object response_format requires a top-level JSON object".to_string(),
                );
            }
            Ok(value)
        } else {
            Ok(Value::String(candidate.to_string()))
        }
    }
}

impl AllowedTokenMask for StructuredConstraint {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        AllowedTokenMask::allowed_token_mask(
            self.get_or_init_matcher()?.as_ref(),
            prefix,
            vocab_size,
        )
    }
}

impl TokenMaskProvider for StructuredConstraint {
    fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        AllowedTokenMask::allowed_token_mask(self, prefix, vocab_size)
    }

    fn allowed_token_bitmask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u32>> {
        self.get_or_init_matcher()?
            .bitmask_for_prefix(prefix, vocab_size)
    }

    fn forced_tokens(&self, prefix: &str, vocab_size: usize) -> Vec<i32> {
        self.get_or_init_matcher()
            .map(|m| m.forced_tokens_for_prefix(prefix, vocab_size))
            .unwrap_or_default()
    }

    fn spec_verify_bitmasks(
        &self,
        prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        self.get_or_init_matcher()?.spec_verify_bitmasks_for_prefix(
            prefix,
            draft_tokens,
            vocab_size,
        )
    }
}

fn validate_with_llguidance(kind: &ConstraintKind, candidate: &str) -> Result<(), String> {
    let parser = single_byte_validator_factory()?
        .create_parser(kind.to_top_level_grammar())
        .map_err(|e| format!("failed to compile grammar for validation: {e}"))?;
    let mut matcher = Matcher::new(Ok(parser));
    let toks: Vec<TokenId> = candidate.as_bytes().iter().map(|&b| b as TokenId).collect();
    let consumed = matcher
        .try_consume_tokens(&toks)
        .map_err(|e| format!("grammar validation error: {e}"))?;
    if consumed != toks.len() {
        return Err(format!(
            "output rejected by grammar at byte offset {consumed}"
        ));
    }
    if !matcher
        .is_accepting()
        .map_err(|e| format!("grammar acceptance check failed: {e}"))?
    {
        return Err("output is an incomplete prefix of the target grammar".to_string());
    }
    Ok(())
}

/// Validates a final response body against a compiled `StructuredConstraint`.
pub fn validate_json_response(
    constraint: &StructuredConstraint,
    output: &str,
) -> Result<Value, String> {
    constraint.validate(output)
}

/// Compiles and eagerly validates `ResponseFormat` declarations via `llguidance`.
pub struct JsonSchemaCompiler;

impl JsonSchemaCompiler {
    pub fn compile(format: &ResponseFormat) -> Result<Option<StructuredConstraint>, String> {
        let kind = match format {
            ResponseFormat::Text => return Ok(None),
            ResponseFormat::JsonObject => ConstraintKind::JsonObject,
            ResponseFormat::JsonSchema {
                json_schema,
                name,
                description,
                schema,
                strict,
            } => {
                let spec = if let Some(inner) = json_schema {
                    inner.as_ref().clone()
                } else {
                    let schema_val = schema.as_deref().cloned().ok_or_else(|| {
                        "response_format.type == 'json_schema' requires `json_schema.schema` or `schema`"
                            .to_string()
                    })?;
                    JsonSchemaSpec {
                        name: name.clone().unwrap_or_else(default_schema_name),
                        description: description.clone(),
                        schema: schema_val,
                        strict: strict.unwrap_or(false),
                    }
                };
                if !spec.schema.is_object() && !spec.schema.is_boolean() {
                    return Err("JSON schema must be a JSON object or boolean".to_string());
                }
                ConstraintKind::JsonSchema {
                    name: spec.name,
                    description: spec.description,
                    schema: spec.schema,
                    strict: spec.strict,
                }
            }
            ResponseFormat::Regex { regex } => {
                if regex.is_empty() {
                    return Err("response_format.regex must not be empty".to_string());
                }
                ConstraintKind::Regex {
                    pattern: regex.clone(),
                }
            }
            ResponseFormat::Grammar { grammar } => {
                if grammar.trim().is_empty() {
                    return Err("response_format.grammar must not be empty".to_string());
                }
                ConstraintKind::Grammar {
                    lark: grammar.clone(),
                }
            }
        };

        let parser = single_byte_validator_factory()?
            .create_parser(kind.to_top_level_grammar())
            .map_err(|e| format!("invalid structured output grammar: {e}"))?;
        let matcher = Matcher::new(Ok(parser));
        if let Some(err) = matcher.get_error() {
            return Err(format!("invalid structured output grammar: {err}"));
        }
        Ok(Some(StructuredConstraint::new(kind)))
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use serde_json::json;

    use super::*;
    use crate::grammar_tok::build_parser_factory_for_mask;

    #[test]
    fn with_optional_thinking_enables_special_delimiter_exposure_for_mistral5_and_qwen4() {
        let fmt = ResponseFormat::JsonSchema {
            json_schema: Some(Box::new(JsonSchemaSpec {
                name: "ans".to_string(),
                description: None,
                schema: json!({
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                    "additionalProperties": false
                }),
                strict: true,
            })),
            name: None,
            description: None,
            schema: None,
            strict: None,
        };
        let base = JsonSchemaCompiler::compile(&fmt).unwrap().unwrap();
        assert!(!base.qwen4_tool_tokens);

        let m5 = base.clone().with_optional_thinking(ParserFamily::Mistral5);
        assert!(m5.qwen4_tool_tokens);
        assert!(
            base.clone()
                .with_optional_thinking(ParserFamily::Qwen4)
                .qwen4_tool_tokens
        );
        assert!(
            !base
                .clone()
                .with_optional_thinking(ParserFamily::Qwen)
                .qwen4_tool_tokens
        );

        let obj_m5 = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap()
            .with_optional_thinking(ParserFamily::Mistral5);
        assert!(obj_m5.qwen4_tool_tokens);

        // End-to-end Tekken v15 test: `[THINK]` (34) and `[/THINK]` (35) are marked special in
        // Tekken and must be exposed to `llguidance` via `m5.qwen4_tool_tokens == true`.
        let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
        let vocab: Vec<Value> = (0u16..256)
            .map(|b| json!({"rank": b, "token_bytes": b64(&[b as u8]), "token_str": null}))
            .collect();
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
                {"rank": 34, "token_str": "[THINK]", "is_control": true},
                {"rank": 35, "token_str": "[/THINK]", "is_control": true}
            ],
            "vocab": vocab
        });
        let dir = std::env::temp_dir().join(format!(
            "onecat_serve_m5_opt_think_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), tekken_doc.to_string()).unwrap();

        let vocab_pieces: Vec<String> = (0..total).map(|i| format!("t{i}")).collect();
        let factory_unexposed =
            build_parser_factory_for_mask(&dir, &dir, &vocab_pieces, &[2], false).unwrap();
        let unexposed_mask = m5
            .instantiate(&factory_unexposed, total, true, false)
            .unwrap();
        let unexposed_bm = unexposed_mask.bitmask_for_prefix("", total).unwrap();
        assert_eq!(
            (unexposed_bm[34 >> 5] >> (34 & 31)) & 1,
            0,
            "without qwen4_tool_tokens, special [THINK] is masked out"
        );

        let factory =
            build_parser_factory_for_mask(&dir, &dir, &vocab_pieces, &[2], m5.qwen4_tool_tokens)
                .unwrap();
        let mask = m5.instantiate(&factory, total, true, false).unwrap();
        let bit_at = |prefix: &str, id: usize| -> bool {
            let bm = mask.bitmask_for_prefix(prefix, total).unwrap();
            ((bm[id >> 5] >> (id & 31)) & 1) != 0
        };
        assert!(bit_at("", 34), "[THINK] must be allowed at start");
        assert!(
            bit_at("", 1000 + b'{' as usize),
            "direct JSON must also be allowed"
        );
        assert!(
            mask.bitmask_for_prefix("[THINK]reasoning", total).is_none(),
            "inside [THINK] block must remain unconstrained until [/THINK]"
        );
        assert!(
            bit_at("[THINK]reasoning[/THINK]{\"answer\":42}", 2),
            "EOS must be allowed after valid JSON"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
