// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for llguidance grammar compilation and constrained masking.

use onecat_engine::request::TokenMaskProvider;
use serde_json::json;

use super::*;

#[test]
fn test_json_object_constraint_validation() {
    let fmt: ResponseFormat = serde_json::from_value(json!({"type": "json_object"})).unwrap();
    let c = JsonSchemaCompiler::compile(&fmt).unwrap().unwrap();
    assert!(c.validate(r#"{"ok": true, "n": 42}"#).is_ok());
    assert!(c.validate("```json\n{\"ok\": true}\n```").is_ok());
    assert!(c.validate("[1, 2, 3]").is_err());
    assert!(c.validate("not json").is_err());
}

#[test]
fn test_json_schema_validation_refs_enum_regex_and_nested() {
    let fmt: ResponseFormat = serde_json::from_value(json!({
        "type": "json_schema",
        "json_schema": {
            "name": "weather_reply",
            "strict": true,
            "schema": {
                "type": "object",
                "$defs": {
                    "unit": { "type": "string", "enum": ["c", "f"] },
                    "coord": {
                        "type": "object",
                        "properties": { "lat": { "type": "number" }, "lon": { "type": "number" } },
                        "required": ["lat", "lon"],
                        "additionalProperties": false
                    }
                },
                "properties": {
                    "city": { "type": "string", "pattern": "^[A-Z][a-z]+$" },
                    "temp": { "type": "integer", "minimum": -100, "maximum": 100 },
                    "unit": { "$ref": "#/$defs/unit" },
                    "coords": { "$ref": "#/$defs/coord" },
                    "tags": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["city", "temp", "unit", "coords"],
                "additionalProperties": false
            }
        }
    }))
    .unwrap();

    let c = JsonSchemaCompiler::compile(&fmt).unwrap().unwrap();
    assert!(c.system_instruction().contains("weather_reply"));
    assert!(
        c.validate(r#"{"city":"Tokyo","temp":22,"unit":"c","coords":{"lat":35.6,"lon":139.7},"tags":["clear"]}"#)
            .is_ok()
    );
    assert!(c.validate("```json\n{\"city\":\"Tokyo\",\"temp\":22,\"unit\":\"c\",\"coords\":{\"lat\":1,\"lon\":2}}\n```").is_err());
    assert!(
        c.validate(r#"{"city":"Tokyo","temp":22,"unit":"c"}"#)
            .is_err()
    );
    assert!(
        c.validate(r#"{"city":"tokyo","temp":22,"unit":"c","coords":{"lat":1,"lon":2}}"#)
            .is_err()
    );
    assert!(
        c.validate(r#"{"city":"Tokyo","temp":22,"unit":"k","coords":{"lat":1,"lon":2}}"#)
            .is_err()
    );
    assert!(
        c.validate(r#"{"city":"Tokyo","temp":22,"unit":"c","coords":{"lat":1,"lon":2},"extra":1}"#)
            .is_err()
    );
}

#[test]
fn test_regex_and_lark_cfg_constraints() {
    let rx_fmt: ResponseFormat =
        serde_json::from_value(json!({"type": "regex", "regex": "[A-Z]{3}-[0-9]{2}"})).unwrap();
    let rx_c = JsonSchemaCompiler::compile(&rx_fmt).unwrap().unwrap();
    assert!(rx_c.validate("NYC-42").is_ok());
    assert!(rx_c.validate("nyc-42").is_err());
    assert!(rx_c.validate("NYC-420").is_err());

    let lark_fmt: ResponseFormat =
        serde_json::from_value(json!({"type": "grammar", "grammar": "start: \"YES\" | \"NO\""}))
            .unwrap();
    let lark_c = JsonSchemaCompiler::compile(&lark_fmt).unwrap().unwrap();
    assert!(lark_c.validate("YES").is_ok());
    assert!(lark_c.validate("NO").is_ok());
    assert!(lark_c.validate("MAYBE").is_err());

    let bad_lark = ResponseFormat::Grammar {
        grammar: "start: [[[unclosed".to_string(),
    };
    assert!(JsonSchemaCompiler::compile(&bad_lark).is_err());
}

#[test]
fn test_allowed_token_mask_json_object_and_u32_bitmask() {
    let vocab: Vec<String> = vec![
        "{".to_string(),
        "hello".to_string(),
        "\"key\":".to_string(),
        "}".to_string(),
        "true".to_string(),
        "<|im_end|>".to_string(),
    ];
    let llg =
        LlGuidanceConstraint::from_vocab(ConstraintKind::JsonObject, &vocab, &[5], false).unwrap();

    let bm0 = llg.bitmask_for_prefix("", 6).unwrap();
    assert_eq!(bm0.len(), 1);
    assert_eq!(bm0[0] & 0b11_1111, 0b00_0001);

    let mask0 = TokenMaskProvider::allowed_token_mask(&llg, "", 6).unwrap();
    assert_eq!(mask0, vec![1, 0, 0, 0, 0, 0]);

    let mask1 = TokenMaskProvider::allowed_token_mask(&llg, "{", 6).unwrap();
    assert_eq!(mask1, vec![0, 0, 1, 1, 0, 0]);

    let mask2 = TokenMaskProvider::allowed_token_mask(&llg, "{\"key\":", 6).unwrap();
    assert_eq!(mask2[0], 1);
    assert_eq!(mask2[4], 1);
    assert_eq!(mask2[3], 0);
    assert_eq!(mask2[5], 0);
}

#[test]
fn test_eos_gating_and_implicit_think_json_mask() {
    let fmt = ResponseFormat::JsonObject;
    let c = JsonSchemaCompiler::compile(&fmt)
        .unwrap()
        .unwrap()
        .with_vocab(vec![
            "{".to_string(),
            "\"ok\":true".to_string(),
            "}".to_string(),
            "oops".to_string(),
            "<|im_end|>".to_string(),
        ])
        .with_eos_tokens(vec![4])
        .with_implicit_thinking(true);

    assert!(TokenMaskProvider::allowed_token_mask(&c, "reasoning about json", 5).is_none());
    let m_start = TokenMaskProvider::allowed_token_mask(&c, "plan</think>\n\n", 5).unwrap();
    assert_eq!(m_start, vec![1, 0, 0, 0, 0]);
    let m_mid =
        TokenMaskProvider::allowed_token_mask(&c, "plan</think>\n\n{\"ok\":true", 5).unwrap();
    assert_eq!(m_mid[2], 1);
    assert_eq!(m_mid[3], 0);
    assert_eq!(m_mid[4], 0);
    let m_done =
        TokenMaskProvider::allowed_token_mask(&c, "plan</think>\n\n{\"ok\":true}", 5).unwrap();
    assert_eq!(m_done, vec![0, 0, 0, 0, 1]);
    assert!(validate_json_response(&c, r#"{"ok":true}"#).is_ok());
}

fn canonical_piece_tokenizer(vocab: &[String], eos_ids: &[u32]) -> Arc<tokenizers::Tokenizer> {
    let vocab_map: serde_json::Map<String, Value> = vocab
        .iter()
        .enumerate()
        .map(|(i, p)| (p.clone(), json!(i)))
        .collect();
    let added: Vec<Value> = vocab
        .iter()
        .enumerate()
        .map(|(i, p)| {
            json!({
                "id": i,
                "content": p,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": eos_ids.contains(&(i as u32))
            })
        })
        .collect();
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab_map,
            "unk_token": vocab[0]
        }
    });
    Arc::new(tokenizers::Tokenizer::from_bytes(doc.to_string().as_bytes()).unwrap())
}

#[test]
fn test_jump_forward_forced_tokens_and_strict_schema_mask() {
    let schema = json!({
        "type": "object",
        "x-guidance": { "whitespace_flexible": false },
        "properties": { "city": { "type": "string", "enum": ["Tokyo", "Paris"] } },
        "required": ["city"],
        "additionalProperties": false
    });
    let vocab: Vec<String> = vec![
        "{".to_string(),
        "\"city\":\"".to_string(),
        "Tokyo".to_string(),
        "Paris".to_string(),
        "London".to_string(),
        "\"}".to_string(),
        "<|im_end|>".to_string(),
    ];
    let kind = ConstraintKind::JsonSchema {
        name: "city_pick".to_string(),
        description: None,
        schema,
        strict: true,
    };
    // Vocab-only fallback without HF tokenizer is non-canonical and must NOT Jump-Forward.
    let non_canon = LlGuidanceConstraint::from_vocab(kind.clone(), &vocab, &[6], false).unwrap();
    assert!(non_canon.forced_tokens().is_empty());
    assert!(
        non_canon
            .forced_tokens_for_prefix("", vocab.len())
            .is_empty()
    );

    let llg = LlGuidanceConstraint::from_vocab_with_tokenizer(
        kind,
        &vocab,
        &[6],
        canonical_piece_tokenizer(&vocab, &[6]),
        false,
        None,
    )
    .unwrap();

    let ff_bytes = llg.forced_bytes();
    assert_eq!(std::str::from_utf8(&ff_bytes).unwrap(), "{\"city\":\"");
    let ff_tokens = llg.forced_tokens();
    assert_eq!(ff_tokens, vec![0, 1]);

    for tok in ff_tokens {
        llg.advance_token(tok).unwrap();
    }
    let bitmask = llg.compute_bitmask_u32().unwrap();
    assert_eq!(
        unpack_bitmask_u32(&bitmask, vocab.len()),
        vec![0, 0, 1, 1, 0, 0, 0]
    );
    assert!(!llg.is_accepting());

    llg.advance_token(2).unwrap();
    assert_eq!(llg.forced_tokens(), vec![5]);
    llg.advance_token(5).unwrap();
    assert!(llg.is_accepting());
    let end_mask = unpack_bitmask_u32(&llg.compute_bitmask_u32().unwrap(), vocab.len());
    assert_eq!(end_mask, vec![0, 0, 0, 0, 0, 0, 1]);
}

fn sample_weather_and_time_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "x-guidance": { "whitespace_flexible": false },
                    "properties": {
                        "city": { "type": "string", "enum": ["Tokyo", "Paris"] }
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_time",
                "parameters": {
                    "type": "object",
                    "x-guidance": { "whitespace_flexible": false },
                    "properties": {
                        "tz": { "type": "string" }
                    },
                    "required": ["tz"],
                    "additionalProperties": false
                }
            }
        }),
    ]
}

#[test]
fn test_tool_choice_parsing_openai_and_anthropic() {
    assert_eq!(parse_openai_tool_choice(None).unwrap(), ToolChoice::Auto);
    assert_eq!(
        parse_openai_tool_choice(Some(&json!("auto"))).unwrap(),
        ToolChoice::Auto
    );
    assert_eq!(
        parse_openai_tool_choice(Some(&json!("none"))).unwrap(),
        ToolChoice::None
    );
    assert_eq!(
        parse_openai_tool_choice(Some(&json!("required"))).unwrap(),
        ToolChoice::Required
    );
    assert_eq!(
        parse_openai_tool_choice(Some(&json!({
            "type": "function",
            "function": { "name": "get_weather" }
        })))
        .unwrap(),
        ToolChoice::Named("get_weather".to_string())
    );
    assert_eq!(
        parse_openai_tool_choice(Some(&json!({
            "type": "function",
            "name": "get_time"
        })))
        .unwrap(),
        ToolChoice::Named("get_time".to_string())
    );
    assert!(parse_openai_tool_choice(Some(&json!("bogus"))).is_err());

    assert_eq!(
        parse_anthropic_tool_choice("any", None).unwrap(),
        ToolChoice::Required
    );
    assert_eq!(
        parse_anthropic_tool_choice("tool", Some("get_weather")).unwrap(),
        ToolChoice::Named("get_weather".to_string())
    );
    assert!(parse_anthropic_tool_choice("tool", None).is_err());
    assert!(parse_anthropic_tool_choice("unknown", None).is_err());
}

#[test]
fn test_tool_choice_required_and_parallel_false_qwen_hermes() {
    use crate::parsers::ParserFamily;

    let tools = sample_weather_and_time_tools();
    let req_single = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Required,
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: false,
            allow_optional_think: true,
        },
    )
    .unwrap()
    .unwrap();

    let call_weather = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Tokyo\"}}\n</tool_call>";
    let call_time =
        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\":\"UTC\"}}\n</tool_call>";

    assert!(req_single.validate(call_weather).is_ok());
    assert!(req_single.validate(call_time).is_ok());
    assert!(
        req_single
            .validate(&format!("<think>plan weather</think>\n\n{call_weather}"))
            .is_ok()
    );
    assert!(req_single.validate("Plain text answer.").is_err());
    assert!(
        req_single
            .validate("<tool_call>\n{\"name\": \"unknown\", \"arguments\": {}}\n</tool_call>")
            .is_err()
    );
    assert!(
        req_single
            .validate("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"London\"}}\n</tool_call>")
            .is_err()
    );
    assert!(
        req_single
            .validate(&format!("{call_weather}\n{call_time}"))
            .is_err()
    );

    let req_parallel = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Required,
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: true,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap();
    assert!(
        req_parallel
            .validate(&format!("{call_weather}\n{call_time}"))
            .is_ok()
    );

    // `tool_choice: "auto"` + `parallel_tool_calls: false` skips heavy CFG and uses SingleToolStopMask.
    let auto_single = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Auto,
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap();
    assert!(auto_single.is_none());
    let stop_vocab = Arc::new(vec![
        "hi".to_string(),
        "</tool_call>".to_string(),
        "<eos>".to_string(),
    ]);
    let stop_mask = SingleToolStopMask::new(ParserFamily::Qwen, vec![2], stop_vocab, false);
    assert!(
        stop_mask
            .allowed_token_bitmask("No tool needed.", 3)
            .is_none()
    );
    assert!(
        stop_mask
            .allowed_token_bitmask("Checking.\n<tool_call>", 3)
            .is_none()
    );
    let eos_only = stop_mask
        .allowed_token_bitmask(&format!("Checking.\n{call_weather}"), 3)
        .unwrap();
    assert_eq!(unpack_bitmask_u32(&eos_only, 3), vec![0, 0, 1]);

    assert!(
        compile_tool_grammar(
            None,
            &ToolChoice::Required,
            ToolGrammarOptions::new(ParserFamily::Qwen),
        )
        .is_err()
    );
    assert!(
        compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Named("missing".to_string()),
            ToolGrammarOptions::new(ParserFamily::Qwen),
        )
        .is_err()
    );
}

#[test]
fn test_named_tool_choice_jump_forward_and_eos_close() {
    use crate::parsers::ParserFamily;

    let tools = sample_weather_and_time_tools();
    let vocab: Vec<String> = vec![
        "<tool_call>\n".to_string(),
        "{\"name\": \"get_weather\", \"arguments\": ".to_string(),
        "{\"city\":\"".to_string(),
        "Tokyo".to_string(),
        "Paris".to_string(),
        "London".to_string(),
        "\"}".to_string(),
        "}\n</tool_call>".to_string(),
        "<|im_end|>".to_string(),
    ];

    let c = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Named("get_weather".to_string()),
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap()
    .with_vocab(vocab.clone())
    .with_tokenizer(canonical_piece_tokenizer(&vocab, &[8]))
    .with_eos_tokens(vec![8]);

    // Jump-Forward deterministically skips wrapper + function name + arguments prefix + key!
    assert_eq!(
        TokenMaskProvider::forced_tokens(&c, "", vocab.len()),
        vec![0, 1, 2]
    );

    let after_prefix = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"";
    let enum_mask = TokenMaskProvider::allowed_token_mask(&c, after_prefix, vocab.len()).unwrap();
    assert_eq!(enum_mask, vec![0, 0, 0, 1, 1, 0, 0, 0, 0]);

    let after_city = format!("{after_prefix}Tokyo");
    assert_eq!(
        TokenMaskProvider::forced_tokens(&c, &after_city, vocab.len()),
        vec![6, 7]
    );

    let full_call = format!("{after_city}\"}}}}\n</tool_call>");
    let eos_only = TokenMaskProvider::allowed_token_mask(&c, &full_call, vocab.len()).unwrap();
    assert_eq!(eos_only, vec![0, 0, 0, 0, 0, 0, 0, 0, 1]);

    // Implicit `<think>` bypasses until `</think>`, then Jump-Forwards immediately!
    let c_think = c.with_implicit_thinking(true);
    assert!(TokenMaskProvider::forced_tokens(&c_think, "thinking", vocab.len()).is_empty());
    assert!(TokenMaskProvider::allowed_token_mask(&c_think, "thinking", vocab.len()).is_none());
    assert_eq!(
        TokenMaskProvider::forced_tokens(&c_think, "thinking</think>\n\n", vocab.len()),
        vec![0, 1, 2]
    );
}

#[test]
fn test_tool_grammar_deepseek_dsml_and_inkling2_roundtrip() {
    use crate::parsers::{ParserFamily, parse_complete};

    let dsml_tools = vec![json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": { "type": "string", "enum": ["Tokyo", "Paris"] },
                    "days": { "type": "integer" }
                },
                "required": ["city", "days"]
            }
        }
    })];

    let v41 = compile_tool_grammar(
        Some(&dsml_tools),
        &ToolChoice::Named("get_weather".to_string()),
        ToolGrammarOptions {
            family: ParserFamily::DeepSeekV41,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap();
    let v41_out = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert!(v41.validate(v41_out).is_ok());
    let parsed_v41 = parse_complete(ParserFamily::DeepSeekV41, v41_out, false, false, true);
    assert_eq!(parsed_v41.tool_calls.len(), 1);
    assert_eq!(parsed_v41.tool_calls[0].name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_v41.tool_calls[0].arguments).unwrap(),
        json!({"city": "Tokyo", "days": 3})
    );
    assert!(v41.validate("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">London</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>").is_err());

    let v32 = compile_tool_grammar(
        Some(&dsml_tools),
        &ToolChoice::Named("get_weather".to_string()),
        ToolGrammarOptions {
            family: ParserFamily::DeepSeekV32,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap();
    let v32_out = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    assert!(v32.validate(v32_out).is_ok());

    let ink_tools = vec![json!({
        "type": "function",
        "function": {
            "name": "calc",
            "parameters": {
                "type": "object",
                "x-guidance": { "whitespace_flexible": false },
                "properties": { "expr": { "type": "string" } },
                "required": ["expr"],
                "additionalProperties": false
            }
        }
    })];
    let ink = compile_tool_grammar(
        Some(&ink_tools),
        &ToolChoice::Named("calc".to_string()),
        ToolGrammarOptions {
            family: ParserFamily::Inkling2,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap();
    let ink_out = "<|message_model|>calc<|content_invoke_tool_json|>{\"name\": \"calc\", \"args\": {\"expr\":\"2+2\"}}<|end_message|>";
    assert!(ink.validate(ink_out).is_ok());
    assert!(ink.validate(&format!("{ink_out}{ink_out}")).is_err());
    let parsed_ink = parse_complete(ParserFamily::Inkling2, ink_out, false, false, true);
    assert_eq!(parsed_ink.tool_calls.len(), 1);
    assert_eq!(parsed_ink.tool_calls[0].name, "calc");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_ink.tool_calls[0].arguments).unwrap(),
        json!({"expr": "2+2"})
    );
}

#[test]
fn test_spec_verify_bitmasks_valid_violation_and_think_transition() {
    let schema = json!({
        "type": "object",
        "x-guidance": { "whitespace_flexible": false },
        "properties": { "city": { "type": "string", "enum": ["Tokyo", "Paris"] } },
        "required": ["city"],
        "additionalProperties": false
    });
    let vocab: Vec<String> = vec![
        "{".to_string(),
        "\"city\":\"".to_string(),
        "Tokyo".to_string(),
        "Paris".to_string(),
        "London".to_string(),
        "\"}".to_string(),
        "<|im_end|>".to_string(),
        "</think>".to_string(),
        "plan".to_string(),
    ];
    let llg = LlGuidanceConstraint::from_vocab(
        ConstraintKind::JsonSchema {
            name: "city".to_string(),
            description: None,
            schema: schema.clone(),
            strict: true,
        },
        &vocab,
        &[6],
        false,
    )
    .unwrap();

    // 1. Valid draft chain [0, 1, 2]: every verify row 0..=3 gets exact advancing bitmask.
    let valid_masks =
        TokenMaskProvider::spec_verify_bitmasks(&llg, "", &[0, 1, 2], vocab.len()).unwrap();
    assert_eq!(valid_masks.len(), 4);
    assert_eq!(
        unpack_bitmask_u32(valid_masks[0].as_ref().unwrap(), vocab.len()),
        vec![1, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        unpack_bitmask_u32(valid_masks[1].as_ref().unwrap(), vocab.len()),
        vec![0, 1, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        unpack_bitmask_u32(valid_masks[2].as_ref().unwrap(), vocab.len()),
        vec![0, 0, 1, 1, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        unpack_bitmask_u32(valid_masks[3].as_ref().unwrap(), vocab.len()),
        vec![0, 0, 0, 0, 0, 1, 0, 0, 0]
    );

    // 2. Violating draft chain [0, 1, 4] ("London" disallowed at j=2 -> j=2 masks bit 4 to 0,
    //    and downstream j=3 gets safe non-zero EOS fallback instead of an illegal all-zero mask!).
    let bad_masks =
        TokenMaskProvider::spec_verify_bitmasks(&llg, "", &[0, 1, 4], vocab.len()).unwrap();
    assert_eq!(bad_masks.len(), 4);
    let m2 = unpack_bitmask_u32(bad_masks[2].as_ref().unwrap(), vocab.len());
    assert_eq!(m2[2], 1);
    assert_eq!(m2[3], 1);
    assert_eq!(m2[4], 0);
    let m3 = unpack_bitmask_u32(bad_masks[3].as_ref().unwrap(), vocab.len());
    assert_eq!(m3[6], 1, "fallback mask must allow explicit EOS token");
    assert_eq!(m3[0], 0, "fallback mask must not silently allow token 0");
    assert!(bad_masks[3].as_ref().unwrap().iter().any(|&w| w != 0));

    // 3. Mid-round `</think>` closing engages grammar at the exact post-`</think>` verify step.
    let llg_think = LlGuidanceConstraint::from_vocab(
        ConstraintKind::JsonSchema {
            name: "city".to_string(),
            description: None,
            schema,
            strict: true,
        },
        &vocab,
        &[6],
        true,
    )
    .unwrap();
    assert!(
        TokenMaskProvider::spec_verify_bitmasks(&llg_think, "reason", &[8, 8], vocab.len())
            .is_none()
    );
    let trans_masks =
        TokenMaskProvider::spec_verify_bitmasks(&llg_think, "reason", &[8, 7, 0], vocab.len())
            .unwrap();
    assert_eq!(trans_masks.len(), 4);
    assert!(trans_masks[0].is_none());
    assert!(trans_masks[1].is_none());
    assert_eq!(
        unpack_bitmask_u32(trans_masks[2].as_ref().unwrap(), vocab.len()),
        vec![1, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        unpack_bitmask_u32(trans_masks[3].as_ref().unwrap(), vocab.len()),
        vec![0, 1, 0, 0, 0, 0, 0, 0, 0]
    );
}

#[test]
fn test_spec_verify_never_returns_all_zero_bitmask_on_invalid_think_close() {
    let schema = json!({
        "type": "object",
        "x-guidance": { "whitespace_flexible": false },
        "properties": { "city": { "type": "string", "enum": ["Tokyo"] } },
        "required": ["city"],
        "additionalProperties": false
    });
    let vocab: Vec<String> = vec![
        "{".to_string(),
        "\"city\":\"Tokyo\"}".to_string(),
        "<|im_end|>".to_string(),
        "</think>oops".to_string(),
        "plan".to_string(),
    ];

    // With explicit EOS (token 2): draft token 3 closes `</think>` with invalid trailing bytes.
    let llg_eos = LlGuidanceConstraint::from_vocab(
        ConstraintKind::JsonSchema {
            name: "city".to_string(),
            description: None,
            schema: schema.clone(),
            strict: true,
        },
        &vocab,
        &[2],
        true,
    )
    .unwrap();
    let masks =
        TokenMaskProvider::spec_verify_bitmasks(&llg_eos, "think", &[3, 4], vocab.len()).unwrap();
    assert_eq!(masks.len(), 3);
    // Row 0 must reject offending token 3 while remaining non-zero.
    let row0 = unpack_bitmask_u32(masks[0].as_ref().unwrap(), vocab.len());
    assert_eq!(row0[3], 0);
    assert!(row0.iter().any(|&b| b != 0));
    // No verify row may ever be an all-zero bitmask!
    for (idx, row) in masks.iter().enumerate() {
        if let Some(words) = row {
            assert!(
                words.iter().any(|&w| w != 0),
                "verify row {idx} returned illegal all-zero bitmask"
            );
        }
    }
    let row1 = unpack_bitmask_u32(masks[1].as_ref().unwrap(), vocab.len());
    assert_eq!(row1[2], 1);

    // Without explicit EOS: fallback must be `None` (unconstrained), never an all-zero mask.
    let llg_no_eos = LlGuidanceConstraint::from_vocab(
        ConstraintKind::JsonSchema {
            name: "city".to_string(),
            description: None,
            schema,
            strict: true,
        },
        &vocab,
        &[],
        true,
    )
    .unwrap();
    let masks_no_eos =
        TokenMaskProvider::spec_verify_bitmasks(&llg_no_eos, "think", &[3, 4], vocab.len())
            .unwrap();
    assert_eq!(masks_no_eos.len(), 3);
    for (idx, row) in masks_no_eos.iter().enumerate() {
        if let Some(words) = row {
            assert!(
                words.iter().any(|&w| w != 0),
                "no-EOS verify row {idx} returned illegal all-zero bitmask"
            );
        }
    }
    assert!(masks_no_eos[1].is_none());
}
