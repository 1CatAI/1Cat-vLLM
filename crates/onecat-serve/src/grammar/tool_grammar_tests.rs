// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Regression tests for RSI-0024 (`tool_choice: "none"` template/mask isolation)
// and RSI-0029 (`SingleToolStopMask` & tool grammar handling of embedded `</tool_call>` tags).

use std::sync::Arc;

use onecat_engine::FinishReason;
use onecat_engine::request::TokenMaskProvider;
use serde_json::{Value, json};

use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateFunctionCall, TemplateMessage,
    TemplateToolCall,
};
use crate::grammar::{
    JsonSchemaCompiler, ResponseFormat, SingleToolStopMask, ToolChoice, ToolGrammarOptions,
    compile_tool_grammar, resolve_active_mask_constraint, should_use_single_tool_stop_mask,
    unpack_bitmask_u32,
};
use crate::parsers::{
    OutputStreamParser, ParsedEvent, ParserFamily, ToolParamSchemaIndex, parse_complete,
    parse_complete_with_finish_and_tools,
};

fn lookup_tool_def() -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "description": "Returns the record for a ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket": { "type": "string", "enum": ["EAGLE-5733"] }
                },
                "required": ["ticket"],
                "additionalProperties": false
            },
            "strict": true
        }
    })]
}

#[test]
fn rsi_0024_tool_choice_none_omits_template_tools_and_keeps_history() {
    let tools = lookup_tool_def();

    // 1. `template_tools` suppresses declarations ONLY under `ToolChoice::None`.
    assert!(ToolChoice::None.template_tools(Some(&tools)).is_none());
    assert!(ToolChoice::Auto.template_tools(Some(&tools)).is_some());
    assert!(ToolChoice::Required.template_tools(Some(&tools)).is_some());
    let named = ToolChoice::Named("Lookup".to_string());
    assert!(named.template_tools(Some(&tools)).is_some());

    // 2. System instruction explicitly disables tool calling when tools were passed, else None.
    assert!(ToolChoice::None.system_instruction(false, false).is_none());
    let inst = ToolChoice::None
        .system_instruction(true, false)
        .expect("none instruction");
    assert!(inst.contains("disabled"));
    assert!(inst.contains("no tools are available"));

    // 3. `ToolChoice::None` never compiles tool grammar, never uses SingleToolStopMask,
    //    and never activates a tool constraint while still preserving `response_format`.
    assert!(
        compile_tool_grammar(
            Some(&tools),
            &ToolChoice::None,
            ToolGrammarOptions::new(ParserFamily::Qwen),
        )
        .expect("compile")
        .is_none()
    );
    assert!(!should_use_single_tool_stop_mask(
        true,
        &ToolChoice::None,
        false,
        false
    ));
    let req_tool = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Required,
        ToolGrammarOptions::new(ParserFamily::Qwen),
    )
    .expect("req")
    .expect("constraint");
    let resp_fmt = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
        .expect("json")
        .expect("constraint");
    assert!(
        resolve_active_mask_constraint(&ToolChoice::None, Some(&req_tool), None).is_none(),
        "ToolChoice::None must never activate tool grammar"
    );
    let active =
        resolve_active_mask_constraint(&ToolChoice::None, Some(&req_tool), Some(&resp_fmt))
            .expect("response format preserved");
    assert!(active.kind.is_json());

    // 4. Across all template families, passing `ToolChoice::None.template_tools(Some(&tools))`
    //    omits `# Tools` / `<tools>` / `tool_declare` declarations while preserving historical
    //    `assistant.tool_calls` and `role: "tool"` messages intact.
    let mut assistant_hist = TemplateMessage::simple("assistant", "");
    assistant_hist.tool_calls = Some(vec![TemplateToolCall {
        id: "call_hist_1".to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "Lookup".to_string(),
            arguments: json!({ "ticket": "EAGLE-5733" }),
        },
    }]);
    let mut tool_result = TemplateMessage::simple("tool", "{\"status\":\"OPEN\"}");
    tool_result.tool_call_id = Some("call_hist_1".to_string());
    tool_result.name = Some("Lookup".to_string());
    let msgs = vec![
        TemplateMessage::simple("user", "Check EAGLE-5733."),
        assistant_hist,
        tool_result,
        TemplateMessage::simple("user", "Summarize without calling any tool."),
    ];

    for (family, forbidden_decl) in [
        (TemplateFamily::QwenChatMl, "<tools>"),
        (TemplateFamily::Qwen4, "<tools>"),
        (TemplateFamily::DeepSeekV41, "### Available Tool Schemas"),
        (TemplateFamily::DeepSeekV32, "### Available Tool Schemas"),
        (TemplateFamily::Inkling2, "tool_declare"),
        (TemplateFamily::Gemma4, "<|tool>declaration:"),
    ] {
        let renderer = ChatTemplateRenderer::from_template_str(None, "", "", family);
        let rendered_none = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                tools: ToolChoice::None.template_tools(Some(&tools)),
                extra_kwargs: None,
            },
        );
        assert!(
            !rendered_none.text.contains(forbidden_decl),
            "family={} leaked tool declaration under ToolChoice::None",
            family.as_str()
        );
        assert!(
            rendered_none.text.contains("OPEN"),
            "family={} dropped historical tool result under ToolChoice::None",
            family.as_str()
        );

        let rendered_auto = renderer.render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                tools: ToolChoice::Auto.template_tools(Some(&tools)),
                extra_kwargs: None,
            },
        );
        assert!(
            rendered_auto.text.contains(forbidden_decl),
            "family={} missing tool declaration under ToolChoice::Auto",
            family.as_str()
        );
    }
}

#[test]
fn rsi_0029_single_tool_stop_mask_ignores_embedded_close_tags() {
    let vocab = Arc::new(vec![
        "left</tool_call>".to_string(),
        "right\"}}\n".to_string(),
        "</tool_call>".to_string(),
        "<|im_end|>".to_string(),
    ]);
    let sz = vocab.len();
    let mask = SingleToolStopMask::new(ParserFamily::Qwen, vec![3], Arc::clone(&vocab), false);

    // 1. Plain prose mentioning `</tool_call>` without `<tool_call>` must NOT force EOS.
    assert!(
        mask.allowed_token_bitmask("Use </tool_call> as an example tag.", sz)
            .is_none()
    );

    // 2. `</tool_call>` inside a JSON string argument must NOT force EOS prematurely.
    let mid_str = "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"left</tool_call>";
    assert!(mask.allowed_token_bitmask(mid_str, sz).is_none());

    let escaped_mid =
        "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"a\\\"</tool_call>b\\\\";
    assert!(mask.allowed_token_bitmask(escaped_mid, sz).is_none());

    // 3. Once the JSON object AND real outer `</tool_call>` close, EOS MUST be forced.
    let full = "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"left</tool_call>right\"}}\n</tool_call>";
    let eos = mask.allowed_token_bitmask(full, sz).expect("eos bitmask");
    assert_eq!(unpack_bitmask_u32(&eos, sz), vec![0, 0, 0, 1]);

    // 4. Speculative verify bitmasks only engage EOS AFTER the real close token (idx 2),
    //    not after the inner string token `left</tool_call>` (idx 0)!
    let prefix = "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"";
    let ver = mask
        .spec_verify_bitmasks(prefix, &[0, 1, 2], sz)
        .expect("spec verify masks");
    assert_eq!(ver.len(), 4);
    assert!(ver[0].is_none());
    assert!(ver[1].is_none(), "inner </tool_call> must not trigger EOS");
    assert!(
        ver[2].is_none(),
        "before real </tool_call> must not trigger EOS"
    );
    assert_eq!(
        unpack_bitmask_u32(ver[3].as_ref().expect("eos row"), sz),
        vec![0, 0, 0, 1]
    );

    // 5. Implicit thinking mode also respects JSON string boundaries before forcing EOS.
    let imp = SingleToolStopMask::new(ParserFamily::Qwen, vec![3], Arc::clone(&vocab), true);
    let mid_think = format!("thinking...{mid_str}");
    let full_think = format!("thinking...{full}");
    assert!(imp.allowed_token_bitmask(&mid_think, sz).is_none());
    assert!(imp.allowed_token_bitmask(&full_think, sz).is_some());

    // 6. Qwen4 XML parameter containing `</tool_call>` before `</parameter>` must not trigger EOS.
    let q4 = SingleToolStopMask::new(ParserFamily::Qwen4, vec![3], Arc::clone(&vocab), false);
    let q4_mid = "<tool_call>\n<function=Lookup>\n<parameter=key>\nleft</tool_call>right";
    assert!(q4.allowed_token_bitmask(q4_mid, sz).is_none());
    let q4_done = format!("{q4_mid}\n</parameter>\n</function>\n</tool_call>");
    assert!(q4.allowed_token_bitmask(&q4_done, sz).is_some());

    // 7. Gemma4 and Inkling2 also ignore close tags inside string arguments.
    let g4 = SingleToolStopMask::new(ParserFamily::Gemma4, vec![3], Arc::clone(&vocab), false);
    let g4_mid = "<|tool_call>call:Lookup{key:<|\"|>left<tool_call|>right";
    assert!(g4.allowed_token_bitmask(g4_mid, sz).is_none());
    let g4_done = format!("{g4_mid}<|\"|>}}<tool_call|>");
    assert!(g4.allowed_token_bitmask(&g4_done, sz).is_some());

    let ink = SingleToolStopMask::new(ParserFamily::Inkling2, vec![3], vocab, false);
    let ink_mid = "<|message_model|>Lookup<|content_invoke_tool_json|>{\"name\":\"Lookup\",\"args\":{\"key\":\"left<|end_message|>";
    assert!(ink.allowed_token_bitmask(ink_mid, sz).is_none());
    let ink_done = format!("{ink_mid}right\"}}}}<|end_message|>");
    assert!(ink.allowed_token_bitmask(&ink_done, sz).is_some());
}

#[test]
fn rsi_0029_tool_grammar_and_parser_roundtrip_with_embedded_close_tag() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "enum": ["left</tool_call>right"] }
                },
                "required": ["key"],
                "additionalProperties": false
            }
        }
    })];

    let qwen_c = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Named("Lookup".to_string()),
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .expect("compile qwen")
    .expect("constraint");
    let qwen_out = "<tool_call>\n{\"name\": \"Lookup\", \"arguments\": {\"key\":\"left</tool_call>right\"}}\n</tool_call>";
    assert!(qwen_c.validate(qwen_out).is_ok());
    let parsed_qwen = parse_complete(ParserFamily::Qwen, qwen_out, false, false, true);
    assert!(parsed_qwen.content.is_empty());
    assert_eq!(parsed_qwen.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_qwen.tool_calls[0].arguments).expect("json"),
        json!({ "key": "left</tool_call>right" })
    );

    let q4_c = compile_tool_grammar(
        Some(&tools),
        &ToolChoice::Named("Lookup".to_string()),
        ToolGrammarOptions {
            family: ParserFamily::Qwen4,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .expect("compile qwen4")
    .expect("constraint");
    let q4_out = concat!(
        "<tool_call>\n<function=Lookup>\n<parameter=key>\n",
        "left</tool_call>right\n",
        "</parameter>\n</function>\n</tool_call>",
    );
    assert!(q4_c.validate(q4_out).is_ok());
    let parsed_q4 = parse_complete(ParserFamily::Qwen4, q4_out, false, false, true);
    assert!(parsed_q4.content.is_empty());
    assert_eq!(parsed_q4.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_q4.tool_calls[0].arguments).expect("json"),
        json!({ "key": "left</tool_call>right" })
    );
}

fn single_key_tool(key_schema: Value) -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": { "key": key_schema },
                "required": ["key"],
                "additionalProperties": false
            },
            "strict": true
        }
    })]
}

fn format_xml_or_dsml_call(family: ParserFamily, params: &[(&str, &str, bool)]) -> String {
    match family {
        ParserFamily::Qwen4 => {
            let mut s = String::from("<tool_call>\n<function=Lookup>\n");
            for (k, v, _) in params {
                s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
            }
            s.push_str("</function>\n</tool_call>");
            s
        }
        ParserFamily::DeepSeekV41 => {
            let mut s = String::from("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Lookup\">\n");
            for (k, v, is_str) in params {
                let sa = if *is_str { "true" } else { "false" };
                s.push_str(&format!(
                    "<｜DSML｜ parameter name=\"{k}\" string=\"{sa}\">{v}</｜DSML｜ parameter>\n"
                ));
            }
            s.push_str("</｜DSML｜ invoke>\n</｜DSML｜ calls>");
            s
        }
        ParserFamily::DeepSeekV32 => {
            let mut s =
                String::from("<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"Lookup\">\n");
            for (k, v, is_str) in params {
                let sa = if *is_str { "true" } else { "false" };
                s.push_str(&format!(
                    "<｜DSML｜parameter name=\"{k}\" string=\"{sa}\">{v}</｜DSML｜parameter>\n"
                ));
            }
            s.push_str("</｜DSML｜invoke>\n</｜DSML｜function_calls>");
            s
        }
        _ => unreachable!("unexpected test family"),
    }
}

#[test]
fn rsi_0034_xml_and_dsml_enforce_string_min_max_length_unicode_and_empty() {
    for family in [
        ParserFamily::Qwen4,
        ParserFamily::DeepSeekV41,
        ParserFamily::DeepSeekV32,
    ] {
        let opts = ToolGrammarOptions {
            family,
            parallel_tool_calls: false,
            allow_optional_think: false,
        };
        let choice = ToolChoice::Named("Lookup".to_string());

        // 1. Exact 5 Unicode scalar values (`minLength: 5, maxLength: 5`):
        //    ASCII, CJK (15 UTF-8 bytes), combining sequence (5 scalars != 4 graphemes), emoji.
        let exact_tools =
            single_key_tool(json!({"type": "string", "minLength": 5, "maxLength": 5}));
        let exact_c = compile_tool_grammar(Some(&exact_tools), &choice, opts)
            .expect("compile exact5")
            .expect("constraint");
        let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&exact_tools));
        for ok_val in ["ALPHA", "北京市民政", "e\u{0301}abc", "🚀ABCD", "12345"] {
            let wire = format_xml_or_dsml_call(family, &[("key", ok_val, true)]);
            assert!(
                exact_c.validate(&wire).is_ok(),
                "family={} must accept {ok_val:?}",
                family.as_str()
            );
            let parsed = parse_complete_with_finish_and_tools(
                family,
                &wire,
                false,
                false,
                true,
                FinishReason::Stop,
                schemas.clone(),
            );
            assert_eq!(parsed.tool_calls.len(), 1);
            assert_eq!(
                serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).expect("json"),
                json!({ "key": ok_val }),
                "family={} roundtrip mismatch for {ok_val:?}",
                family.as_str()
            );
        }
        for bad_val in [
            "",
            "ALPH",
            "ALPHAB",
            "北京",
            "北京市欢迎您",
            "e\u{0301}abcd",
        ] {
            let wire = format_xml_or_dsml_call(family, &[("key", bad_val, true)]);
            assert!(
                exact_c.validate(&wire).is_err(),
                "family={} must reject {bad_val:?}",
                family.as_str()
            );
        }

        // 2. `minLength: 5` only (`capMin`).
        let min_tools = single_key_tool(json!({"type": "string", "minLength": 5}));
        let min_c = compile_tool_grammar(Some(&min_tools), &choice, opts)
            .expect("compile capMin")
            .expect("constraint");
        for ok_val in ["ALPHA", "ALPHAB", "北京市民政局"] {
            let wire = format_xml_or_dsml_call(family, &[("key", ok_val, true)]);
            assert!(min_c.validate(&wire).is_ok(), "capMin accept {ok_val:?}");
        }
        for bad_val in ["", "ALPH", "北京"] {
            let wire = format_xml_or_dsml_call(family, &[("key", bad_val, true)]);
            assert!(min_c.validate(&wire).is_err(), "capMin reject {bad_val:?}");
        }

        // 3. `maxLength: 5` only (`capMax`) — MUST allow empty string `""`!
        let max_tools = single_key_tool(json!({"type": "string", "maxLength": 5}));
        let max_c = compile_tool_grammar(Some(&max_tools), &choice, opts)
            .expect("compile capMax")
            .expect("constraint");
        let max_schemas = ToolParamSchemaIndex::from_raw_tools(Some(&max_tools));
        for ok_val in ["", "A", "ALPHA", "北京市民政"] {
            let wire = format_xml_or_dsml_call(family, &[("key", ok_val, true)]);
            assert!(max_c.validate(&wire).is_ok(), "capMax accept {ok_val:?}");
            let parsed = parse_complete_with_finish_and_tools(
                family,
                &wire,
                false,
                false,
                true,
                FinishReason::Stop,
                max_schemas.clone(),
            );
            assert_eq!(parsed.tool_calls.len(), 1);
            assert_eq!(
                serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).expect("json"),
                json!({ "key": ok_val })
            );
        }
        for bad_val in ["ALPHAB", "北京市欢迎您"] {
            let wire = format_xml_or_dsml_call(family, &[("key", bad_val, true)]);
            assert!(max_c.validate(&wire).is_err(), "capMax reject {bad_val:?}");
        }

        // 4. `maxLength: 0` (`EmptyOnly`) — allows ONLY `""` and roundtrips to `{"key":""}`.
        let zero_tools = single_key_tool(json!({"type": "string", "maxLength": 0}));
        let zero_c = compile_tool_grammar(Some(&zero_tools), &choice, opts)
            .expect("compile max0")
            .expect("constraint");
        let zero_schemas = ToolParamSchemaIndex::from_raw_tools(Some(&zero_tools));
        let empty_wire = format_xml_or_dsml_call(family, &[("key", "", true)]);
        let non_empty_wire = format_xml_or_dsml_call(family, &[("key", "a", true)]);
        assert!(zero_c.validate(&empty_wire).is_ok());
        assert!(zero_c.validate(&non_empty_wire).is_err());
        let p_zero = parse_complete_with_finish_and_tools(
            family,
            &empty_wire,
            false,
            false,
            true,
            FinishReason::Stop,
            zero_schemas,
        );
        assert_eq!(p_zero.tool_calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&p_zero.tool_calls[0].arguments).expect("json"),
            json!({ "key": "" })
        );
    }
}

#[test]
fn rsi_0034_intersects_pattern_enum_allof_mixed_range_and_rejects_unsatisfiable() {
    let q4_opts = ToolGrammarOptions {
        family: ParserFamily::Qwen4,
        parallel_tool_calls: false,
        allow_optional_think: false,
    };
    let dsml_opts = ToolGrammarOptions {
        family: ParserFamily::DeepSeekV41,
        parallel_tool_calls: false,
        allow_optional_think: false,
    };
    let choice = ToolChoice::Named("Lookup".to_string());

    for opts in [q4_opts, dsml_opts] {
        let fam = opts.family;
        let call = |v: &str| format_xml_or_dsml_call(fam, &[("key", v, true)]);

        // 1. Anchored pattern + exact length (`^[A-Z]+$` with min=5, max=5).
        let pat_len = single_key_tool(json!({
            "type": "string",
            "minLength": 5,
            "maxLength": 5,
            "pattern": "^[A-Z]+$"
        }));
        let c_pat = compile_tool_grammar(Some(&pat_len), &choice, opts)
            .expect("compile patLen")
            .expect("constraint");
        assert!(c_pat.validate(&call("ALPHA")).is_ok());
        for bad in ["", "ALPH", "ALPHAB", "alpha", "ALP12"] {
            assert!(c_pat.validate(&call(bad)).is_err(), "patLen reject {bad:?}");
        }

        // 2. Empty-allowing pattern `^[A-Z]*$` + `maxLength: 3`.
        let opt_pat = single_key_tool(json!({
            "type": "string",
            "maxLength": 3,
            "pattern": "^[A-Z]*$"
        }));
        let c_opt = compile_tool_grammar(Some(&opt_pat), &choice, opts)
            .expect("compile optPat")
            .expect("constraint");
        for ok in ["", "A", "ABC"] {
            assert!(c_opt.validate(&call(ok)).is_ok());
        }
        for bad in ["ABCD", "ab"] {
            assert!(c_opt.validate(&call(bad)).is_err());
        }

        // 3. Unanchored pattern `"AB"` + length range `4..=5`.
        let unanch = single_key_tool(json!({
            "type": "string",
            "minLength": 4,
            "maxLength": 5,
            "pattern": "AB"
        }));
        let c_unanch = compile_tool_grammar(Some(&unanch), &choice, opts)
            .expect("compile unanch")
            .expect("constraint");
        for ok in ["xxAB", "AByy", "xAByz"] {
            assert!(c_unanch.validate(&call(ok)).is_ok());
        }
        for bad in ["AB", "xxxABy", "xxxxx"] {
            assert!(c_unanch.validate(&call(bad)).is_err());
        }

        // 4. `enum` intersected with `minLength`/`maxLength`/`pattern`, plus empty literal in enum.
        let enum_inter = single_key_tool(json!({
            "type": "string",
            "enum": ["", "NO", "ALPHA", "alpha", "ALPHAB"],
            "minLength": 5,
            "maxLength": 5,
            "pattern": "^[A-Z]+$"
        }));
        let c_enum = compile_tool_grammar(Some(&enum_inter), &choice, opts)
            .expect("compile enumInter")
            .expect("constraint");
        assert!(c_enum.validate(&call("ALPHA")).is_ok());
        for bad in ["", "NO", "alpha", "ALPHAB"] {
            assert!(c_enum.validate(&call(bad)).is_err());
        }

        let enum_empty = single_key_tool(json!({
            "type": "string",
            "enum": ["", "OK"],
            "maxLength": 2
        }));
        let c_ee = compile_tool_grammar(Some(&enum_empty), &choice, opts)
            .expect("compile enumEmpty")
            .expect("constraint");
        assert!(c_ee.validate(&call("")).is_ok());
        assert!(c_ee.validate(&call("OK")).is_ok());
        assert!(c_ee.validate(&call("NO")).is_err());

        // 5. `allOf` combines tighter bounds + pattern.
        let allof_str = single_key_tool(json!({
            "type": "string",
            "allOf": [
                { "minLength": 3, "maxLength": 6 },
                { "minLength": 5, "pattern": "^[A-Z]+$" },
                { "maxLength": 5 }
            ]
        }));
        let c_all = compile_tool_grammar(Some(&allof_str), &choice, opts)
            .expect("compile allOf")
            .expect("constraint");
        assert!(c_all.validate(&call("ALPHA")).is_ok());
        for bad in ["ABCD", "ALPHAB", "alpha"] {
            assert!(c_all.validate(&call(bad)).is_err());
        }
    }

    // 6. Multi-property `mixedRange` strict roundtrip including 1-byte streaming.
    let mixed_tools = vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": { "type": "string", "minLength": 5, "maxLength": 5 },
                    "count": { "type": "integer" },
                    "note": { "type": "string", "minLength": 1, "maxLength": 10 }
                },
                "required": ["code", "count", "note"],
                "additionalProperties": false
            },
            "strict": true
        }
    })];
    let c_mix = compile_tool_grammar(Some(&mixed_tools), &choice, q4_opts)
        .expect("compile mixed")
        .expect("constraint");
    let ok_mix = format_xml_or_dsml_call(
        ParserFamily::Qwen4,
        &[
            ("code", "12345", true),
            ("count", "7", false),
            ("note", "ok", true),
        ],
    );
    let bad_mix = format_xml_or_dsml_call(
        ParserFamily::Qwen4,
        &[
            ("code", "123456", true),
            ("count", "7", false),
            ("note", "ok", true),
        ],
    );
    assert!(c_mix.validate(&ok_mix).is_ok());
    assert!(c_mix.validate(&bad_mix).is_err());
    let mix_schemas = ToolParamSchemaIndex::from_raw_tools(Some(&mixed_tools));
    let mut stream_p =
        OutputStreamParser::with_tool_schemas(ParserFamily::Qwen4, false, false, true, mix_schemas);
    let mut args_out = String::new();
    for ch in ok_mix.chars() {
        let mut buf = [0u8; 4];
        for ev in stream_p.push(ch.encode_utf8(&mut buf)) {
            if let ParsedEvent::ToolArgsDelta { delta, .. } = ev {
                args_out.push_str(&delta);
            }
        }
    }
    for ev in stream_p.finish() {
        if let ParsedEvent::ToolArgsDelta { delta, .. } = ev {
            args_out.push_str(&delta);
        }
    }
    assert_eq!(
        serde_json::from_str::<Value>(&args_out).expect("mixed json"),
        json!({"code": "12345", "count": 7, "note": "ok"})
    );

    // 7. Explicit compile-time rejections for invalid/unsatisfiable/unsupported constraints.
    let bad_schemas = [
        json!({"type": "string", "minLength": 6, "maxLength": 5}),
        json!({"type": "string", "minLength": -1}),
        json!({"type": "string", "maxLength": 2.5}),
        json!({"type": "string", "maxLength": 0, "pattern": "^[A-Z]+$"}),
        json!({"type": "string", "minLength": 1, "pattern": "^$"}),
        json!({"type": "string", "const": "AB", "minLength": 5}),
        json!({"type": "string", "enum": ["AB", "ALPHAB"], "minLength": 5, "maxLength": 5}),
        json!({"type": "string", "not": { "const": "BAD" }}),
        json!({"type": "string", "pattern": "(?=A)B"}),
    ];
    for bad_schema in bad_schemas {
        let tools = single_key_tool(bad_schema.clone());
        assert!(
            compile_tool_grammar(Some(&tools), &choice, q4_opts).is_err(),
            "Qwen4 must reject {bad_schema}"
        );
        assert!(
            compile_tool_grammar(Some(&tools), &choice, dsml_opts).is_err(),
            "DSML must reject {bad_schema}"
        );
    }

    // Conflicting finite pattern + length (`^[A-Z]{3}$` + `minLength: 5`) either errors at compile
    // time or rejects every candidate at validation time.
    let conflict = single_key_tool(json!({
        "type": "string",
        "minLength": 5,
        "pattern": "^[A-Z]{3}$"
    }));
    if let Ok(Some(c_conf)) = compile_tool_grammar(Some(&conflict), &choice, q4_opts) {
        let q4_call = |v: &str| format_xml_or_dsml_call(ParserFamily::Qwen4, &[("key", v, true)]);
        assert!(c_conf.validate(&q4_call("AAA")).is_err());
        assert!(c_conf.validate(&q4_call("AAAAA")).is_err());
    }
}
