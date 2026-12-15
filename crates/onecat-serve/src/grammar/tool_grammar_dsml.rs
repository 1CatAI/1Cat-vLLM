// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — DeepSeek-V4.1 / V3.2 DSML Lark + JSON-Schema tool grammar builder.

use std::collections::HashSet;
use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use super::tool_grammar::{
    ToolDefinition, ToolGrammarOptions, append_think_tag_rules, escape_lark_regex_literal,
    lark_literal, normalize_schema_object,
};

#[path = "tool_grammar_str.rs"]
mod str_spec;

pub(super) use self::str_spec::{StringValContext, build_dsml_string_val_spec};

#[derive(Clone, Copy)]
pub(super) struct DsmlTags {
    block_open: &'static str,
    block_close: &'static str,
    invoke_open_prefix: &'static str,
    invoke_close: &'static str,
    param_open_prefix: &'static str,
    param_close: &'static str,
}

pub(super) const DSML_V41_TAGS: DsmlTags = DsmlTags {
    block_open: "<｜DSML｜ calls>",
    block_close: "</｜DSML｜ calls>",
    invoke_open_prefix: "<｜DSML｜ invoke ",
    invoke_close: "</｜DSML｜ invoke>",
    param_open_prefix: "<｜DSML｜ parameter ",
    param_close: "</｜DSML｜ parameter>",
};

pub(super) const DSML_V32_TAGS: DsmlTags = DsmlTags {
    block_open: "<｜DSML｜function_calls>",
    block_close: "</｜DSML｜function_calls>",
    invoke_open_prefix: "<｜DSML｜invoke ",
    invoke_close: "</｜DSML｜invoke>",
    param_open_prefix: "<｜DSML｜parameter ",
    param_close: "</｜DSML｜parameter>",
};

pub(super) fn build_dsml_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
    tags: DsmlTags,
) -> Result<String, String> {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");

    let block_open_nl = format!("{}\n", tags.block_open);
    let block_close_nl = format!("\n{}", tags.block_close);
    if require_call {
        g.push_str("body: tool_block\n");
        if opts.parallel_tool_calls {
            let _ = writeln!(
                g,
                "tool_block: {} tool_invoke (\"\\n\" tool_invoke)* {}",
                lark_literal(&block_open_nl),
                lark_literal(&block_close_nl)
            );
        } else {
            let _ = writeln!(
                g,
                "tool_block: {} tool_invoke {}",
                lark_literal(&block_open_nl),
                lark_literal(&block_close_nl)
            );
        }
    } else {
        let b_esc = escape_lark_regex_literal(tags.block_open);
        let i_esc = escape_lark_regex_literal(tags.invoke_open_prefix);
        let _ = writeln!(
            g,
            "body: SAFE_TEXT? | prefix_to_dsml \"\\n\" tool_invoke {}",
            lark_literal(&block_close_nl)
        );
        let _ = writeln!(
            g,
            "SAFE_TEXT: /(?s:.+)/ & ~/(?s:.*){b_esc}(?s:.*)/ & ~/(?s:.*){i_esc}(?s:.*)/"
        );
        let _ = writeln!(g, "prefix_to_dsml[lazy]: /(.|\\n)*{b_esc}/");
    }

    let alts: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    let _ = writeln!(g, "tool_invoke: {}", alts.join(" | "));

    let mut needs_str_close = false;
    let mut needs_any_param = false;
    let pclose_esc = escape_lark_regex_literal(tags.param_close);

    for (i, tool) in tools.iter().enumerate() {
        let inv_open = format!("{}name=\"{}\">", tags.invoke_open_prefix, tool.name);
        let inv_close = format!("\n{}", tags.invoke_close);
        let variants = collect_top_level_variants(&tool.parameters, &tool.parameters, 0);
        if variants.len() <= 1 {
            let eff_schema = variants.first().unwrap_or(&tool.parameters);
            let (param_refs, param_rules, used_str, used_any) = build_dsml_param_rules(
                &i.to_string(),
                eff_schema,
                &tool.parameters,
                tags,
                &pclose_esc,
            )?;
            needs_str_close |= used_str;
            needs_any_param |= used_any;
            emit_dsml_call_rule(
                &mut g,
                &format!("call_{i}"),
                &inv_open,
                &inv_close,
                &param_refs,
                &param_rules,
            );
        } else {
            let var_names: Vec<String> = (0..variants.len())
                .map(|v| format!("call_{i}_v{v}"))
                .collect();
            let _ = writeln!(g, "call_{i}: {}", var_names.join(" | "));
            for (v, var_schema) in variants.iter().enumerate() {
                let tag_id = format!("{i}_v{v}");
                let (param_refs, param_rules, used_str, used_any) = build_dsml_param_rules(
                    &tag_id,
                    var_schema,
                    &tool.parameters,
                    tags,
                    &pclose_esc,
                )?;
                needs_str_close |= used_str;
                needs_any_param |= used_any;
                emit_dsml_call_rule(
                    &mut g,
                    &format!("call_{i}_v{v}"),
                    &inv_open,
                    &inv_close,
                    &param_refs,
                    &param_rules,
                );
            }
        }
    }

    if needs_any_param {
        needs_str_close = true;
        let open_lit = lark_literal(&format!("\n{}name=\"", tags.param_open_prefix));
        let _ = writeln!(
            g,
            "dsml_any_param: {open_lit} DSML_IDENT \"\\\" string=\\\"\" (\"true\" | \"false\") \"\\\">\" dsml_str_close"
        );
        g.push_str("DSML_IDENT: /[A-Za-z0-9_.\\-]+/\n");
    }
    if needs_str_close {
        let _ = writeln!(g, "dsml_str_close[lazy]: /(.|\\n)*{pclose_esc}/");
    }
    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    Ok(g)
}

fn emit_dsml_call_rule(
    g: &mut String,
    rule_name: &str,
    inv_open: &str,
    inv_close: &str,
    param_refs: &[String],
    param_rules: &str,
) {
    if param_refs.is_empty() {
        let _ = writeln!(
            g,
            "{rule_name}: {} {}",
            lark_literal(inv_open),
            lark_literal(inv_close)
        );
    } else {
        let _ = writeln!(
            g,
            "{rule_name}: {} {} {}",
            lark_literal(inv_open),
            param_refs.join(" "),
            lark_literal(inv_close)
        );
    }
    g.push_str(param_rules);
}

fn lookup_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let rel = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in rel.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(seg.as_str())?;
    }
    Some(cur)
}

pub(super) fn resolve_local_ref(schema: &Value, root: &Value, depth: usize) -> Value {
    if depth >= 8 {
        return schema.clone();
    }
    let Some(ref_str) = schema.get("$ref").and_then(Value::as_str) else {
        return schema.clone();
    };
    let Some(target) = lookup_json_pointer(root, ref_str) else {
        return schema.clone();
    };
    let resolved_target = resolve_local_ref(target, root, depth + 1);
    if let (Value::Object(orig), Value::Object(mut base)) = (schema, resolved_target.clone()) {
        for (k, v) in orig {
            if k != "$ref" && k != "$defs" && k != "definitions" {
                base.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        return Value::Object(base);
    }
    resolved_target
}

fn merge_parent_object_fields(parent: &Value, branch: Value) -> Value {
    let Value::Object(mut bmap) = branch else {
        return branch;
    };
    if let Some(p_props) = parent.get("properties").and_then(Value::as_object) {
        let entry = bmap
            .entry("properties".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Value::Object(ref mut b_props) = *entry {
            for (k, v) in p_props {
                b_props.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    if let Some(p_req) = parent.get("required").and_then(Value::as_array) {
        let entry = bmap
            .entry("required".to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Value::Array(ref mut b_req) = *entry {
            for req in p_req {
                if !b_req.contains(req) {
                    b_req.push(req.clone());
                }
            }
        }
    }
    if !bmap.contains_key("additionalProperties")
        && let Some(addl) = parent.get("additionalProperties")
    {
        bmap.insert("additionalProperties".to_string(), addl.clone());
    }
    Value::Object(bmap)
}

pub(super) fn collect_top_level_variants(schema: &Value, root: &Value, depth: usize) -> Vec<Value> {
    let resolved = resolve_local_ref(schema, root, depth);
    if depth < 4 {
        let branches = resolved
            .get("oneOf")
            .or_else(|| resolved.get("anyOf"))
            .and_then(Value::as_array);
        if let Some(items) = branches {
            let mut out = Vec::new();
            for item in items {
                for sub in collect_top_level_variants(item, root, depth + 1) {
                    let merged = merge_parent_object_fields(&resolved, sub);
                    if merged.is_object() {
                        out.push(merged);
                    }
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
    }
    vec![resolved]
}

fn build_dsml_param_rules(
    rule_tag: &str,
    schema: &Value,
    root_schema: &Value,
    tags: DsmlTags,
    pclose_esc: &str,
) -> Result<(Vec<String>, String, bool, bool), String> {
    let props = schema.get("properties").and_then(Value::as_object);
    let required: HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let Some(prop_map) = props else {
        return Ok(empty_props_fallback(schema));
    };
    if prop_map.is_empty() {
        return Ok(empty_props_fallback(schema));
    }

    let mut keys: Vec<&String> = prop_map.keys().collect();
    keys.sort_by(|a, b| {
        let ar = required.contains(a.as_str());
        let br = required.contains(b.as_str());
        br.cmp(&ar).then_with(|| a.cmp(b))
    });

    let defs_val = root_schema
        .get("$defs")
        .or_else(|| schema.get("$defs"))
        .cloned();
    let legacy_defs_val = root_schema
        .get("definitions")
        .or_else(|| schema.get("definitions"))
        .cloned();

    let mut refs = Vec::with_capacity(keys.len());
    let mut rules = String::new();
    let mut used_str_close = false;

    for (j, key) in keys.iter().enumerate() {
        let raw_prop = prop_map.get(*key).cloned().unwrap_or_else(|| json!({}));
        let prop_schema = resolve_local_ref(&raw_prop, root_schema, 0);
        let is_req = required.contains(key.as_str());
        let is_str = schema_is_string(&prop_schema);
        let str_attr = if is_str { "true" } else { "false" };

        let p_rule = format!("p_{rule_tag}_{j}");
        let open_tag = format!(
            "\n{}name=\"{key}\" string=\"{str_attr}\">",
            tags.param_open_prefix
        );

        if is_str {
            let str_ctx = StringValContext {
                rule_tag,
                param_idx: j,
                root_schema,
                pclose_esc,
                forbidden_close: tags.param_close,
                close_literal: tags.param_close,
                forbid_qwen4_frame_tags: false,
            };
            match build_dsml_string_val_spec(&str_ctx, &prop_schema)? {
                DsmlStrSpec::GenericClose => {
                    used_str_close = true;
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} dsml_str_close",
                        lark_literal(&open_tag)
                    );
                }
                DsmlStrSpec::EmptyOnly => {
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} {}",
                        lark_literal(&open_tag),
                        lark_literal(tags.param_close),
                    );
                }
                DsmlStrSpec::RuleRhs { rhs, extra_term } => {
                    let v_rule = format!("pv_{rule_tag}_{j}");
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} {v_rule} {}\n{v_rule}: {rhs}",
                        lark_literal(&open_tag),
                        lark_literal(tags.param_close),
                    );
                    if let Some(term_line) = extra_term {
                        rules.push_str(&term_line);
                    }
                }
                DsmlStrSpec::ClosedRule { rhs, extra_term } => {
                    let v_rule = format!("pv_{rule_tag}_{j}");
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {} {v_rule}\n{v_rule}: {rhs}",
                        lark_literal(&open_tag),
                    );
                    rules.push_str(&extra_term);
                }
            }
        } else {
            let v_rule = format!("pv_{rule_tag}_{j}");
            let eff = attach_root_defs(
                normalize_schema_object(prop_schema),
                defs_val.as_ref(),
                legacy_defs_val.as_ref(),
            );
            let eff_str = serde_json::to_string(&eff).unwrap_or_else(|_| "{}".to_string());
            let _ = writeln!(
                rules,
                "{p_rule}: {} {v_rule} {}\n{v_rule}: %json {eff_str}",
                lark_literal(&open_tag),
                lark_literal(tags.param_close),
            );
        }

        if is_req {
            refs.push(p_rule);
        } else {
            refs.push(format!("{p_rule}?"));
        }
    }

    Ok((refs, rules, used_str_close, false))
}

fn empty_props_fallback(schema: &Value) -> (Vec<String>, String, bool, bool) {
    if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
        return (Vec::new(), String::new(), false, false);
    }
    (
        vec!["(dsml_any_param)*".to_string()],
        String::new(),
        false,
        true,
    )
}

pub(super) enum DsmlStrSpec {
    GenericClose,
    EmptyOnly,
    RuleRhs {
        rhs: String,
        extra_term: Option<String>,
    },
    ClosedRule {
        rhs: String,
        extra_term: String,
    },
}

pub(super) fn schema_is_string(schema: &Value) -> bool {
    if let Some(ty) = schema.get("type") {
        if let Some(s) = ty.as_str() {
            return s == "string";
        }
        if let Some(arr) = ty.as_array() {
            return arr.len() == 1 && arr[0].as_str() == Some("string");
        }
    }
    if schema.get("const").and_then(Value::as_str).is_some() {
        return true;
    }
    schema
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty() && arr.iter().all(|v| v.is_string()))
}

pub(super) fn attach_root_defs(
    mut schema: Value,
    defs: Option<&Value>,
    legacy_defs: Option<&Value>,
) -> Value {
    if let Value::Object(ref mut map) = schema {
        if let Some(d) = defs
            && !map.contains_key("$defs")
        {
            map.insert("$defs".to_string(), d.clone());
        }
        if let Some(d) = legacy_defs
            && !map.contains_key("definitions")
        {
            map.insert("definitions".to_string(), d.clone());
        }
    } else {
        let mut map = Map::new();
        map.insert("type".to_string(), Value::String("object".to_string()));
        return Value::Object(map);
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::str_spec::escape_unescaped_slashes;
    use super::*;
    use crate::grammar::{ToolChoice, compile_tool_grammar};
    use crate::parsers::ParserFamily;

    #[test]
    fn test_dsml_regex_preserves_already_escaped_slashes() {
        assert_eq!(
            escape_unescaped_slashes(r"https:\/\/api\.example\.com\/v1/[0-9]+"),
            r"https:\/\/api\.example\.com\/v1\/[0-9]+"
        );
        // Literal backslash followed by unescaped slash (`\\/`) escapes only the slash.
        assert_eq!(escape_unescaped_slashes(r"a\\/b"), r"a\\\/b");

        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "fetch",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "pattern": r"^https:\/\/[a-z]+\/[0-9]+$"
                        }
                    },
                    "required": ["url"]
                }
            }
        })];
        let c = compile_tool_grammar(
            Some(&tools),
            &ToolChoice::Named("fetch".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::DeepSeekV41,
                parallel_tool_calls: false,
                allow_optional_think: false,
            },
        )
        .unwrap()
        .unwrap();

        let ok = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"fetch\">\n",
            "<｜DSML｜ parameter name=\"url\" string=\"true\">https://api/42</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        let bad = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"fetch\">\n",
            "<｜DSML｜ parameter name=\"url\" string=\"true\">http://bad</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        assert!(c.validate(ok).is_ok());
        assert!(c.validate(bad).is_err());
    }

    #[test]
    fn test_dsml_top_level_ref_oneof_and_anyof_enforced() {
        // 1. Top-level $ref with property $ref.
        let ref_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "$ref": "#/$defs/WeatherArgs",
                    "$defs": {
                        "City": { "type": "string", "enum": ["Tokyo", "Paris"] },
                        "WeatherArgs": {
                            "type": "object",
                            "properties": { "city": { "$ref": "#/$defs/City" } },
                            "required": ["city"]
                        }
                    }
                }
            }
        })];
        let c_ref = compile_tool_grammar(
            Some(&ref_tools),
            &ToolChoice::Named("weather".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::DeepSeekV41,
                parallel_tool_calls: false,
                allow_optional_think: false,
            },
        )
        .unwrap()
        .unwrap();
        let ref_ok = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        let ref_bad = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">London</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        assert!(c_ref.validate(ref_ok).is_ok());
        assert!(c_ref.validate(ref_bad).is_err());

        // 2. Top-level oneOf / anyOf with $ref variants.
        let union_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "locate",
                "parameters": {
                    "oneOf": [
                        { "$ref": "#/$defs/ByCity" },
                        {
                            "type": "object",
                            "properties": { "lat": { "type": "number" } },
                            "required": ["lat"]
                        }
                    ],
                    "$defs": {
                        "ByCity": {
                            "type": "object",
                            "properties": { "city": { "type": "string", "enum": ["Seoul"] } },
                            "required": ["city"]
                        }
                    }
                }
            }
        })];
        let c_union = compile_tool_grammar(
            Some(&union_tools),
            &ToolChoice::Named("locate".to_string()),
            ToolGrammarOptions {
                family: ParserFamily::DeepSeekV41,
                parallel_tool_calls: false,
                allow_optional_think: false,
            },
        )
        .unwrap()
        .unwrap();
        let v0_ok = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"locate\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Seoul</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        let v1_ok = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"locate\">\n",
            "<｜DSML｜ parameter name=\"lat\" string=\"false\">37.5</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        let union_bad = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"locate\">\n",
            "<｜DSML｜ parameter name=\"unknown\" string=\"true\">x</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        assert!(c_union.validate(v0_ok).is_ok());
        assert!(c_union.validate(v1_ok).is_ok());
        assert!(c_union.validate(union_bad).is_err());
    }
}
