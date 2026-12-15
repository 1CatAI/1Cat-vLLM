// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Regression tests for RSI-0010 attempt 2 (object-level oneOf/anyOf union
// branch resolution for XML/DSML tool arguments and 21-digit wire precision).

use std::sync::Arc;

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use super::ToolParamSchemaIndex;
use crate::anthropic_stream::{AnthropicStreamDriver, build_anthropic_response_with_stop};
use crate::openai_stream::ChatSseDriver;
use crate::parsers::{
    OutputStreamParser, ParsedEvent, ParserFamily, parse_complete_with_finish_and_tools,
};
use crate::responses::build_responses_body_with_cache;
use crate::responses_stream::ResponsesStreamDriver;

fn qwen4_xml(tool_name: &str, params: &[(&str, &str)]) -> String {
    let mut out = format!("<tool_call>\n<function={tool_name}>\n");
    for (k, v) in params {
        out.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    out.push_str("</function>\n</tool_call>");
    out
}

fn apply_event(calls: &mut Vec<(String, String)>, ev: ParsedEvent) {
    match ev {
        ParsedEvent::ToolStart { index, name, .. } => {
            if calls.len() <= index {
                calls.resize(index + 1, (String::new(), String::new()));
            }
            calls[index].0 = name;
        }
        ParsedEvent::ToolArgsDelta { index, delta } => {
            if calls.len() <= index {
                calls.resize(index + 1, (String::new(), String::new()));
            }
            calls[index].1.push_str(&delta);
        }
        _ => {}
    }
}

fn run_byte_stream(raw: &str, schemas: Option<Arc<ToolParamSchemaIndex>>) -> Vec<(String, String)> {
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Qwen4, false, false, true, schemas);
    let mut calls: Vec<(String, String)> = Vec::new();
    for ch in raw.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        for ev in parser.push(s) {
            apply_event(&mut calls, ev);
        }
    }
    for ev in parser.finish() {
        apply_event(&mut calls, ev);
    }
    calls
}

#[test]
fn rsi_0010_r7b_oneof_and_anyof_discriminated_branches_all_cases() {
    let make_union_tool = |kw: &str, branches: Vec<Value>| {
        vec![json!({
            "type": "function",
            "function": {
                "name": "Lookup",
                "parameters": {
                    "type": "object",
                    kw: branches
                },
                "strict": true
            }
        })]
    };

    let branch = |kind_val: &str, key_name: &str, key_schema: Value| {
        json!({
            "type": "object",
            "properties": {
                "kind": { "type": "string", "enum": [kind_val] },
                key_name: key_schema
            },
            "required": ["kind", key_name],
            "additionalProperties": false
        })
    };

    let cases = [
        (
            "oneOf_str",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["12345"]})),
                    branch("count", "key", json!({"type": "integer", "enum": [7]})),
                ],
            ),
            vec![("key", "12345"), ("kind", "site")],
            json!({"kind": "site", "key": "12345"}),
        ),
        (
            "oneOf_int_branch",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["12345"]})),
                    branch("count", "key", json!({"type": "integer", "enum": [7]})),
                ],
            ),
            vec![("key", "7"), ("kind", "count")],
            json!({"kind": "count", "key": 7}),
        ),
        (
            "anyOf_str",
            make_union_tool(
                "anyOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["12345"]})),
                    branch("count", "key", json!({"type": "integer", "enum": [7]})),
                ],
            ),
            vec![("kind", "site"), ("key", "12345")],
            json!({"kind": "site", "key": "12345"}),
        ),
        (
            "flagBranch_str",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["true"]})),
                    branch("qty", "key", json!({"type": "boolean", "enum": [false]})),
                ],
            ),
            vec![("key", "true"), ("kind", "site")],
            json!({"kind": "site", "key": "true"}),
        ),
        (
            "flagBranch_bool",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["true"]})),
                    branch("qty", "key", json!({"type": "boolean", "enum": [false]})),
                ],
            ),
            vec![("key", "false"), ("kind", "qty")],
            json!({"kind": "qty", "key": false}),
        ),
        (
            "nullBranch_str",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["null"]})),
                    branch("qty", "key", json!({"type": "null"})),
                ],
            ),
            vec![("key", "null"), ("kind", "site")],
            json!({"kind": "site", "key": "null"}),
        ),
        (
            "nullBranch_null",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["null"]})),
                    branch("qty", "key", json!({"type": "null"})),
                ],
            ),
            vec![("key", "null"), ("kind", "qty")],
            json!({"kind": "qty", "key": null}),
        ),
        (
            "bothString",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["12345"]})),
                    branch("qty", "key", json!({"type": "string", "enum": ["7"]})),
                ],
            ),
            vec![("key", "12345"), ("kind", "site")],
            json!({"kind": "site", "key": "12345"}),
        ),
        (
            "alphaBranch",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "string", "enum": ["X12345"]})),
                    branch("qty", "key", json!({"type": "integer", "enum": [7]})),
                ],
            ),
            vec![("key", "X12345"), ("kind", "site")],
            json!({"kind": "site", "key": "X12345"}),
        ),
        (
            "reverse_int_first",
            make_union_tool(
                "oneOf",
                vec![
                    branch("site", "key", json!({"type": "integer", "enum": [7]})),
                    branch("qty", "key", json!({"type": "string", "enum": ["12345"]})),
                ],
            ),
            vec![("key", "7"), ("kind", "site")],
            json!({"kind": "site", "key": 7}),
        ),
        (
            "swap_branch_order_str_second",
            make_union_tool(
                "oneOf",
                vec![
                    branch("count", "key", json!({"type": "integer", "enum": [7]})),
                    branch("site", "key", json!({"type": "string", "enum": ["12345"]})),
                ],
            ),
            vec![("key", "12345"), ("kind", "site")],
            json!({"kind": "site", "key": "12345"}),
        ),
        (
            "kind_before_value",
            make_union_tool(
                "oneOf",
                vec![
                    branch(
                        "site",
                        "value",
                        json!({"type": "string", "enum": ["12345"]}),
                    ),
                    branch("count", "value", json!({"type": "integer", "enum": [7]})),
                ],
            ),
            vec![("kind", "site"), ("value", "12345")],
            json!({"kind": "site", "value": "12345"}),
        ),
        (
            "unconstrained_string_with_const_discriminator",
            make_union_tool(
                "oneOf",
                vec![
                    json!({
                        "type": "object",
                        "properties": {
                            "kind": { "const": "site" },
                            "key": { "type": "string" }
                        },
                        "required": ["kind", "key"],
                        "additionalProperties": false
                    }),
                    json!({
                        "type": "object",
                        "properties": {
                            "kind": { "const": "count" },
                            "key": { "type": "integer" }
                        },
                        "required": ["kind", "key"],
                        "additionalProperties": false
                    }),
                ],
            ),
            vec![("key", "12345"), ("kind", "site")],
            json!({"kind": "site", "key": "12345"}),
        ),
    ];

    for (tag, tools, params, expected) in cases {
        let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools)).expect("index");
        let raw = qwen4_xml("Lookup", &params);
        let parsed = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &raw,
            false,
            false,
            true,
            FinishReason::Stop,
            Some(schemas.clone()),
        );
        assert_eq!(parsed.tool_calls.len(), 1, "tag={tag}");
        let got: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).expect("json");
        assert_eq!(got, expected, "non-stream mismatch tag={tag}");

        let streamed = run_byte_stream(&raw, Some(schemas));
        assert_eq!(streamed.len(), 1, "stream count tag={tag}");
        assert_eq!(
            streamed[0].1, parsed.tool_calls[0].arguments,
            "stream parity tag={tag}"
        );
    }
}

#[test]
fn rsi_0010_r7b_21_digit_union_wire_precision_across_three_apis() {
    let big = "123456789012345678901";
    let variants = [
        (
            "firstBig",
            json!({
                "name": "Lookup",
                "input_schema": {
                    "type": "object",
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["site"] },
                                "key": { "type": "string", "enum": [big] }
                            },
                            "required": ["kind", "key"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["count"] },
                                "key": { "type": "integer", "enum": [7] }
                            },
                            "required": ["kind", "key"],
                            "additionalProperties": false
                        }
                    ]
                },
                "strict": true
            }),
            vec![("key", big), ("kind", "site")],
            "key",
        ),
        (
            "lastBig",
            json!({
                "type": "function",
                "function": {
                    "name": "Lookup",
                    "parameters": {
                        "type": "object",
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "kind": { "type": "string", "enum": ["site"] },
                                    "value": { "type": "string", "enum": [big] }
                                },
                                "required": ["kind", "value"],
                                "additionalProperties": false
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "kind": { "type": "string", "enum": ["count"] },
                                    "value": { "type": "integer", "enum": [7] }
                                },
                                "required": ["kind", "value"],
                                "additionalProperties": false
                            }
                        ]
                    },
                    "strict": true
                }
            }),
            vec![("kind", "site"), ("value", big)],
            "value",
        ),
        (
            "swapBig_anyOf",
            json!({
                "type": "function",
                "name": "Lookup",
                "parameters": {
                    "type": "object",
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["count"] },
                                "key": { "type": "integer", "enum": [7] }
                            },
                            "required": ["kind", "key"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["site"] },
                                "key": { "type": "string", "enum": [big] }
                            },
                            "required": ["kind", "key"],
                            "additionalProperties": false
                        }
                    ]
                },
                "strict": true
            }),
            vec![("key", big), ("kind", "site")],
            "key",
        ),
    ];

    for (tag, tool_def, params, field) in variants {
        let tools = [tool_def];
        let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools)).expect("index");
        let raw = qwen4_xml("Lookup", &params);

        let parsed = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &raw,
            false,
            false,
            true,
            FinishReason::Stop,
            Some(schemas.clone()),
        );
        assert_eq!(parsed.tool_calls.len(), 1, "tag={tag}");
        let val: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).expect("json");
        assert_eq!(val["kind"], json!("site"), "tag={tag}");
        assert_eq!(val[field], Value::String(big.to_string()), "tag={tag}");

        let anth_resp = build_anthropic_response_with_stop(
            "msg_big".to_string(),
            "m".to_string(),
            FinishReason::Stop,
            None,
            parsed.clone(),
            10,
            0,
            5,
        );
        let anth_wire = serde_json::to_string(&anth_resp).expect("anth wire");
        assert!(
            anth_wire.contains(&format!("\"{big}\"")),
            "tag={tag} {anth_wire}"
        );
        assert!(!anth_wire.contains("e+20"), "tag={tag} {anth_wire}");

        let resp_body = build_responses_body_with_cache(
            "resp_big".to_string(),
            "m".to_string(),
            1,
            FinishReason::Stop,
            parsed,
            10,
            0,
            5,
        );
        let resp_wire = serde_json::to_string(&resp_body).expect("resp wire");
        assert!(resp_wire.contains(big), "tag={tag} {resp_wire}");
        assert!(!resp_wire.contains("e+20"), "tag={tag} {resp_wire}");

        let mut chat = ChatSseDriver::new(
            "chatcmpl_big".to_string(),
            "m".to_string(),
            1,
            false,
            10,
            OutputStreamParser::with_tool_schemas(
                ParserFamily::Qwen4,
                false,
                false,
                true,
                Some(schemas.clone()),
            ),
        );
        let chat_wire = chat
            .push_token(&raw, Some(FinishReason::Stop), 10, 5)
            .join("\n");
        assert!(chat_wire.contains(big), "tag={tag} {chat_wire}");
        assert!(!chat_wire.contains("e+20"), "tag={tag} {chat_wire}");

        let mut anth_sse = AnthropicStreamDriver::new(
            "msg_big_s".to_string(),
            "m".to_string(),
            10,
            OutputStreamParser::with_tool_schemas(
                ParserFamily::Qwen4,
                false,
                false,
                true,
                Some(schemas.clone()),
            ),
        );
        let anth_sse_wire: String = anth_sse
            .push_token(&raw, Some(FinishReason::Stop), 10, 5)
            .into_iter()
            .map(|(_, d)| d)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(anth_sse_wire.contains(big), "tag={tag} {anth_sse_wire}");
        assert!(!anth_sse_wire.contains("e+20"), "tag={tag} {anth_sse_wire}");

        let mut resp_sse = ResponsesStreamDriver::new(
            "resp_big_s".to_string(),
            "m".to_string(),
            1,
            10,
            OutputStreamParser::with_tool_schemas(
                ParserFamily::Qwen4,
                false,
                false,
                true,
                Some(schemas),
            ),
        );
        let mut resp_evs = resp_sse.ensure_started();
        resp_evs.extend(resp_sse.push_token(&raw, Some(FinishReason::Stop), 10, 5));
        let resp_sse_wire: String = resp_evs
            .into_iter()
            .map(|(_, d)| d)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(resp_sse_wire.contains(big), "tag={tag} {resp_sse_wire}");
        assert!(!resp_sse_wire.contains("e+20"), "tag={tag} {resp_sse_wire}");
    }
}

#[test]
fn rsi_0010_union_rejects_unmatched_or_ambiguous_and_supports_dsml_refs_and_allof() {
    let oneof_tools = [json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "$defs": {
                    "Site": {
                        "type": "object",
                        "properties": {
                            "kind": { "const": "site" },
                            "key": { "type": "string", "enum": ["12345"] }
                        },
                        "required": ["kind", "key"],
                        "additionalProperties": false
                    },
                    "Count": {
                        "type": "object",
                        "properties": {
                            "kind": { "const": "count" },
                            "key": { "type": "integer", "enum": [7] }
                        },
                        "required": ["kind", "key"],
                        "additionalProperties": false
                    }
                },
                "oneOf": [
                    { "$ref": "#/$defs/Site" },
                    { "$ref": "#/$defs/Count" }
                ]
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&oneof_tools)).expect("index");
    for bad in [
        qwen4_xml("Lookup", &[("kind", "site"), ("key", "99999")]),
        qwen4_xml("Lookup", &[("key", "12345")]),
        qwen4_xml(
            "Lookup",
            &[("kind", "site"), ("key", "12345"), ("extra", "1")],
        ),
    ] {
        let p = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &bad,
            false,
            false,
            true,
            FinishReason::Stop,
            Some(schemas.clone()),
        );
        assert!(
            p.tool_calls.is_empty(),
            "must drop invalid union call: {bad}"
        );
    }

    // DSML union branch resolution keeps `"12345"` as string even if string attr is false.
    let dsml_raw = concat!(
        "<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"Lookup\">\n",
        "<｜DSML｜ parameter name=\"key\" string=\"false\">12345</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"kind\" string=\"true\">site</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>",
    );
    let dsml_parsed = parse_complete_with_finish_and_tools(
        ParserFamily::DeepSeekV41,
        dsml_raw,
        false,
        false,
        true,
        FinishReason::Stop,
        Some(schemas),
    );
    assert_eq!(dsml_parsed.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&dsml_parsed.tool_calls[0].arguments).expect("dsml json"),
        json!({"key": "12345", "kind": "site"})
    );

    // Undiscriminated ambiguous oneOf/anyOf (`"12345"` fits both string & integer) must drop.
    for kw in ["oneOf", "anyOf"] {
        let ambig_tools = [json!({
            "type": "function",
            "function": {
                "name": "Lookup",
                "parameters": {
                    "type": "object",
                    kw: [
                        {
                            "type": "object",
                            "properties": { "key": { "type": "string" } },
                            "required": ["key"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": { "key": { "type": "integer" } },
                            "required": ["key"],
                            "additionalProperties": false
                        }
                    ]
                }
            }
        })];
        let ambig_idx = ToolParamSchemaIndex::from_raw_tools(Some(&ambig_tools)).expect("index");
        let p_ambig = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &qwen4_xml("Lookup", &[("key", "12345")]),
            false,
            false,
            true,
            FinishReason::Stop,
            Some(ambig_idx.clone()),
        );
        assert!(p_ambig.tool_calls.is_empty(), "ambiguous {kw} must reject");

        let p_alpha = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &qwen4_xml("Lookup", &[("key", "ALPHA")]),
            false,
            false,
            true,
            FinishReason::Stop,
            Some(ambig_idx),
        );
        assert_eq!(p_alpha.tool_calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&p_alpha.tool_calls[0].arguments).expect("alpha"),
            json!({"key": "ALPHA"})
        );
    }

    // Agreeing anyOf branches + allOf wrapper around oneOf succeed cleanly.
    let allof_tools = [json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "allOf": [
                    {
                        "oneOf": [
                            {
                                "properties": {
                                    "kind": { "const": "site" },
                                    "key": { "type": "string" }
                                },
                                "required": ["kind", "key"]
                            },
                            {
                                "properties": {
                                    "kind": { "const": "count" },
                                    "key": { "type": "integer" }
                                },
                                "required": ["kind", "key"]
                            }
                        ]
                    },
                    {
                        "properties": { "tenant": { "type": "string" } },
                        "required": ["tenant"]
                    }
                ]
            }
        }
    })];
    let allof_idx = ToolParamSchemaIndex::from_raw_tools(Some(&allof_tools)).expect("index");
    let p_allof = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        &qwen4_xml(
            "Lookup",
            &[("tenant", "007"), ("key", "12345"), ("kind", "site")],
        ),
        false,
        false,
        true,
        FinishReason::Stop,
        Some(allof_idx),
    );
    assert_eq!(p_allof.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&p_allof.tool_calls[0].arguments).expect("allof"),
        json!({"tenant": "007", "key": "12345", "kind": "site"})
    );

    // Agreeing anyOf branches (both type `key` as string) succeed unambiguously.
    let agree_tools = [json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "kind": { "const": "site" },
                            "key": { "type": "string" }
                        },
                        "required": ["kind", "key"]
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": { "type": "string" },
                            "key": { "type": "string", "minLength": 5 }
                        },
                        "required": ["kind", "key"]
                    }
                ]
            }
        }
    })];
    let agree_idx = ToolParamSchemaIndex::from_raw_tools(Some(&agree_tools)).expect("index");
    let p_agree = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        &qwen4_xml("Lookup", &[("kind", "site"), ("key", "12345")]),
        false,
        false,
        true,
        FinishReason::Stop,
        Some(agree_idx),
    );
    assert_eq!(p_agree.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&p_agree.tool_calls[0].arguments).expect("agree"),
        json!({"kind": "site", "key": "12345"})
    );
}
