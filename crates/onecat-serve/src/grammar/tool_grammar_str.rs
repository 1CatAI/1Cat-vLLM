// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Intersected string constraint compilation (minLength/maxLength/pattern/const/enum)
// for Qwen4 XML and DeepSeek DSML tool grammars.

use llguidance::Matcher;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::TokenId;
use serde_json::{Value, json};

use crate::grammar::tool_grammar::lark_literal;
use crate::grammar_tok::single_byte_validator_factory;

use super::{DsmlStrSpec, resolve_local_ref};

const QWEN4_FRAME_TAG_EXCLUSION: &str =
    "~/(?s:.*)<(parameter=|function=|\\/function>|\\/?tool_call>)(?s:.*)/";
const QWEN4_PARAM_BOUNDARY_EXCLUSION: &str =
    "~/(?s:.*)<\\/parameter>[ \\t\\r\\n]*(<parameter=|<\\/function>)(?s:.*)/";

/// Returns `true` when `lit` contains a Qwen4 XML frame-closing sequence (`</parameter>` followed
/// by optional whitespace and either a valid `<parameter=...>` header or `</function>` at a call
/// boundary) that cannot be represented unambiguously inside raw `<parameter=...>...</parameter>`.
fn qwen4_xml_literal_is_ambiguous(lit: &str) -> bool {
    const PARAM_END: &str = "</parameter>";
    const PARAM_START: &str = "<parameter=";
    const FN_END: &str = "</function>";
    const FN_START: &str = "<function=";
    const TC_END: &str = "</tool_call>";

    let mut scan = 0usize;
    while let Some(rel) = lit[scan..].find(PARAM_END) {
        let after_pos = scan + rel + PARAM_END.len();
        let trimmed = lit[after_pos..].trim_start();
        if let Some(rest_param) = trimmed.strip_prefix(PARAM_START)
            && let Some(gt) = rest_param.find('>')
        {
            let name = rest_param[..gt].trim();
            if !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            {
                return true;
            }
        }
        if let Some(after_fn) = trimmed.strip_prefix(FN_END) {
            let after_fn = after_fn.trim_start();
            if after_fn.is_empty() || after_fn.starts_with(TC_END) || after_fn.starts_with(FN_START)
            {
                return true;
            }
        }
        scan = after_pos;
    }
    false
}

pub(in crate::grammar) struct StringValContext<'a> {
    pub(in crate::grammar) rule_tag: &'a str,
    pub(in crate::grammar) param_idx: usize,
    pub(in crate::grammar) root_schema: &'a Value,
    pub(in crate::grammar) pclose_esc: &'a str,
    pub(in crate::grammar) forbidden_close: &'a str,
    pub(in crate::grammar) close_literal: &'a str,
    pub(in crate::grammar) forbid_qwen4_frame_tags: bool,
}

#[derive(Default)]
struct StringConstraints {
    min_len: Option<usize>,
    max_len: Option<usize>,
    patterns: Vec<String>,
    allowed_literals: Option<Vec<String>>,
}

struct CompiledPattern {
    raw: String,
    full_regex: String,
    matches_empty: bool,
    only_empty: bool,
}

/// Escapes unescaped `/` (and raw line breaks) inside a regex pattern so already-escaped `\/` is
/// preserved verbatim instead of being corrupted into `\\/`.
pub(super) fn escape_unescaped_slashes(pat: &str) -> String {
    let mut out = String::with_capacity(pat.len() + 4);
    let mut backslashes = 0usize;
    for ch in pat.chars() {
        if ch == '\\' {
            backslashes += 1;
            out.push('\\');
        } else if ch == '/' {
            if backslashes.is_multiple_of(2) {
                out.push('\\');
            }
            out.push('/');
            backslashes = 0;
        } else if ch == '\n' {
            out.push_str("\\n");
            backslashes = 0;
        } else if ch == '\r' {
            out.push_str("\\r");
            backslashes = 0;
        } else {
            out.push(ch);
            backslashes = 0;
        }
    }
    out
}

fn strip_unescaped_end_anchor(pat: &str) -> &str {
    let Some(prefix) = pat.strip_suffix('$') else {
        return pat;
    };
    let trailing_bs = prefix.bytes().rev().take_while(|&b| b == b'\\').count();
    if trailing_bs.is_multiple_of(2) {
        prefix
    } else {
        pat
    }
}

fn parse_non_neg_int_bound(schema: &Value, key: &str) -> Result<Option<usize>, String> {
    let Some(v) = schema.get(key) else {
        return Ok(None);
    };
    if let Some(u) = v.as_u64() {
        return usize::try_from(u)
            .map(Some)
            .map_err(|_| format!("`{key}` exceeds supported range"));
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f >= 0.0
        && f.fract() == 0.0
        && f <= (usize::MAX as f64)
    {
        return Ok(Some(f as usize));
    }
    Err(format!(
        "invalid `{key}` constraint: must be a non-negative integer"
    ))
}

fn intersect_allowed_literals(slot: &mut Option<Vec<String>>, incoming: Vec<String>) {
    match slot {
        None => *slot = Some(incoming),
        Some(existing) => {
            existing.retain(|s| incoming.iter().any(|cand| cand == s));
        }
    }
}

fn collect_string_constraints(
    schema: &Value,
    root: &Value,
    depth: usize,
    out: &mut StringConstraints,
) -> Result<(), String> {
    if depth >= 8 {
        return Ok(());
    }
    let resolved = resolve_local_ref(schema, root, 0);
    if resolved == Value::Bool(false) {
        return Err("unsatisfiable string parameter schema (false)".to_string());
    }
    for unsupported in ["oneOf", "anyOf", "not"] {
        if resolved.get(unsupported).is_some() {
            return Err(format!(
                "unsupported `{unsupported}` constraint on XML/DSML string parameter"
            ));
        }
    }
    if let Some(min_l) = parse_non_neg_int_bound(&resolved, "minLength")? {
        out.min_len = Some(out.min_len.map_or(min_l, |prev| prev.max(min_l)));
    }
    if let Some(max_l) = parse_non_neg_int_bound(&resolved, "maxLength")? {
        out.max_len = Some(out.max_len.map_or(max_l, |prev| prev.min(max_l)));
    }
    if let Some(raw_pat) = resolved.get("pattern") {
        let pat = raw_pat
            .as_str()
            .ok_or_else(|| "invalid `pattern` constraint: must be a string".to_string())?;
        out.patterns.push(pat.to_string());
    }
    if let Some(c) = resolved.get("const") {
        let s = c
            .as_str()
            .ok_or_else(|| "unsatisfiable string constraint: non-string `const`".to_string())?;
        intersect_allowed_literals(&mut out.allowed_literals, vec![s.to_string()]);
    }
    if let Some(raw_enum) = resolved.get("enum") {
        let arr = raw_enum
            .as_array()
            .ok_or_else(|| "invalid `enum` constraint: must be an array".to_string())?;
        let mut strs = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str()
                && !strs.iter().any(|prev| prev == s)
            {
                strs.push(s.to_string());
            }
        }
        intersect_allowed_literals(&mut out.allowed_literals, strs);
    }
    if let Some(raw_all) = resolved.get("allOf") {
        let items = raw_all
            .as_array()
            .ok_or_else(|| "invalid `allOf` constraint: must be an array".to_string())?;
        for item in items {
            collect_string_constraints(item, root, depth + 1, out)?;
        }
    }
    Ok(())
}

fn split_top_level_regex_alts(pat: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut paren_depth = 0usize;
    let mut in_char_class = false;
    let mut class_pos = 0usize;
    let mut seen_neg = false;
    let mut escaped = false;
    let mut start = 0usize;

    for (idx, ch) in pat.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if in_char_class {
            if ch == ']' && class_pos > 0 {
                in_char_class = false;
            } else if class_pos == 0 && !seen_neg && ch == '^' {
                seen_neg = true;
            } else {
                class_pos += 1;
            }
            continue;
        }
        match ch {
            '[' => {
                in_char_class = true;
                class_pos = 0;
                seen_neg = false;
            }
            '(' => paren_depth += 1,
            ')' => paren_depth = paren_depth.saturating_sub(1),
            '|' if paren_depth == 0 => {
                out.push(&pat[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    out.push(&pat[start..]);
    out
}

fn json_schema_pattern_to_full_regex(pat: &str) -> String {
    let branches = split_top_level_regex_alts(pat);
    let mut converted = Vec::with_capacity(branches.len());
    for b in branches {
        let (anchored_start, after_start) = match b.strip_prefix('^') {
            Some(rest) => (true, rest),
            None => (false, b),
        };
        let core = strip_unescaped_end_anchor(after_start);
        let anchored_end = core.len() != after_start.len();
        if core.is_empty() && anchored_start && anchored_end {
            converted.push(String::new());
        } else if core.is_empty() {
            converted.push("(?s:.*)".to_string());
        } else {
            let mut piece = String::new();
            if !anchored_start {
                piece.push_str("(?s:.*)");
            }
            piece.push_str("(?:");
            piece.push_str(core);
            piece.push(')');
            if !anchored_end {
                piece.push_str("(?s:.*)");
            }
            converted.push(piece);
        }
    }
    if converted.len() == 1 {
        converted.remove(0)
    } else {
        format!("(?:{})", converted.join("|"))
    }
}

fn json_schema_pattern_matches(raw_pat: &str, candidate: &str) -> Result<bool, String> {
    let schema = json!({ "type": "string", "pattern": raw_pat });
    let factory = single_byte_validator_factory()?;
    let parser = factory
        .create_parser(TopLevelGrammar::from_json_schema(schema))
        .map_err(|e| format!("unsupported string pattern `{raw_pat}`: {e}"))?;
    let mut matcher = Matcher::new(Ok(parser));
    if let Some(err) = matcher.get_error() {
        return Err(format!("unsupported string pattern `{raw_pat}`: {err}"));
    }
    let encoded = serde_json::to_string(candidate).map_err(|e| e.to_string())?;
    let toks: Vec<TokenId> = encoded.as_bytes().iter().map(|&b| b as TokenId).collect();
    let consumed = matcher.try_consume_tokens(&toks).unwrap_or(0);
    Ok(consumed == toks.len() && matcher.is_accepting().unwrap_or(false))
}

fn check_terminal_satisfiable(expr: &str) -> Result<bool, String> {
    let lark = format!("start: T\nT: {expr}\n");
    let factory = single_byte_validator_factory()?;
    let parser = factory
        .create_parser(TopLevelGrammar::from_lark(lark))
        .map_err(|e| e.to_string())?;
    let mut matcher = Matcher::new(Ok(parser));
    if let Some(err) = matcher.get_error() {
        return Err(err);
    }
    if matcher.is_stopped() {
        return Ok(false);
    }
    let vob = matcher
        .compute_mask_or_eos()
        .map_err(|e| format!("failed to validate string terminal: {e}"))?;
    let eos_vob = factory.tok_env().tok_trie().eos_token_set();
    let eos_words = eos_vob.as_slice();
    let has_non_eos = vob
        .as_slice()
        .iter()
        .enumerate()
        .any(|(i, &w)| (w & !eos_words.get(i).copied().unwrap_or(0)) != 0);
    Ok(has_non_eos)
}

fn compile_pattern(raw_pat: &str) -> Result<CompiledPattern, String> {
    let matches_empty = json_schema_pattern_matches(raw_pat, "")?;
    let full_regex = json_schema_pattern_to_full_regex(raw_pat);
    if full_regex.is_empty() {
        return Ok(CompiledPattern {
            raw: raw_pat.to_string(),
            full_regex,
            matches_empty: true,
            only_empty: true,
        });
    }
    let safe = escape_unescaped_slashes(&full_regex);
    let non_empty_expr = format!("/{safe}/ & /(?s:.+)/");
    let has_non_empty = match check_terminal_satisfiable(&non_empty_expr) {
        Ok(sat) => sat,
        Err(_) if matches_empty => false,
        Err(err) => return Err(format!("unsupported string pattern `{raw_pat}`: {err}")),
    };
    if !matches_empty && !has_non_empty {
        return Err(format!("unsatisfiable string pattern `{raw_pat}`"));
    }
    Ok(CompiledPattern {
        raw: raw_pat.to_string(),
        full_regex,
        matches_empty,
        only_empty: matches_empty && !has_non_empty,
    })
}

pub(in crate::grammar) fn build_dsml_string_val_spec(
    ctx: &StringValContext<'_>,
    prop_schema: &Value,
) -> Result<DsmlStrSpec, String> {
    let mut c = StringConstraints::default();
    collect_string_constraints(prop_schema, ctx.root_schema, 0, &mut c)?;
    if let (Some(lo), Some(hi)) = (c.min_len, c.max_len)
        && lo > hi
    {
        return Err(format!(
            "unsatisfiable string length constraint: minLength ({lo}) > maxLength ({hi})"
        ));
    }

    let mut compiled_patterns = Vec::with_capacity(c.patterns.len());
    for raw_pat in &c.patterns {
        compiled_patterns.push(compile_pattern(raw_pat)?);
    }

    if let Some(lits) = c.allowed_literals {
        let mut valid_lits = Vec::new();
        for lit in lits {
            let char_len = lit.chars().count();
            let forbidden = if ctx.forbid_qwen4_frame_tags {
                qwen4_xml_literal_is_ambiguous(&lit)
            } else {
                lit.contains(ctx.forbidden_close)
            };
            if c.min_len.is_some_and(|lo| char_len < lo)
                || c.max_len.is_some_and(|hi| char_len > hi)
                || forbidden
            {
                continue;
            }
            let mut pat_ok = true;
            for pat in &compiled_patterns {
                if !json_schema_pattern_matches(&pat.raw, &lit)? {
                    pat_ok = false;
                    break;
                }
            }
            if pat_ok {
                valid_lits.push(lit);
            }
        }
        if valid_lits.is_empty() {
            return Err(
                "unsatisfiable string constraint: no const/enum literal satisfies all constraints"
                    .to_string(),
            );
        }
        let has_empty = valid_lits.iter().any(String::is_empty);
        let non_empty: Vec<String> = valid_lits
            .into_iter()
            .filter(|s| !s.is_empty())
            .map(|s| lark_literal(&s))
            .collect();
        if non_empty.is_empty() {
            return Ok(DsmlStrSpec::EmptyOnly);
        }
        let rhs = if has_empty {
            format!("({})?", non_empty.join(" | "))
        } else {
            non_empty.join(" | ")
        };
        return Ok(DsmlStrSpec::RuleRhs {
            rhs,
            extra_term: None,
        });
    }

    let min = c.min_len.unwrap_or(0);
    let max = c.max_len;
    if min == 0 && max.is_none() && compiled_patterns.is_empty() {
        return Ok(DsmlStrSpec::GenericClose);
    }

    let allow_empty = min == 0 && compiled_patterns.iter().all(|p| p.matches_empty);
    if max == Some(0) || compiled_patterns.iter().any(|p| p.only_empty) {
        if allow_empty {
            return Ok(DsmlStrSpec::EmptyOnly);
        }
        return Err(
            "unsatisfiable string constraint: empty-only bound conflicts with minLength/pattern"
                .to_string(),
        );
    }

    let non_empty_min = min.max(1);
    let len_regex = match max {
        Some(hi) if hi == non_empty_min => format!("/(?s:.{{{hi}}})/"),
        Some(hi) => format!("/(?s:.{{{non_empty_min},{hi}}})/"),
        None if non_empty_min == 1 => "/(?s:.+)/".to_string(),
        None => format!("/(?s:.{{{non_empty_min},}})/"),
    };

    let mut terms: Vec<String> = Vec::with_capacity(compiled_patterns.len() + 3);
    for pat in &compiled_patterns {
        terms.push(format!("/{}/", escape_unescaped_slashes(&pat.full_regex)));
    }
    terms.push(len_regex);
    if ctx.forbid_qwen4_frame_tags {
        let pattern_mentions_close = compiled_patterns
            .iter()
            .any(|p| p.raw.contains(ctx.forbidden_close));
        if pattern_mentions_close {
            terms.push(QWEN4_PARAM_BOUNDARY_EXCLUSION.to_string());
        } else {
            terms.push(format!("~/(?s:.*){}(?s:.*)/", ctx.pclose_esc));
            if compiled_patterns.is_empty() {
                terms.push(QWEN4_FRAME_TAG_EXCLUSION.to_string());
            } else {
                terms.push(QWEN4_PARAM_BOUNDARY_EXCLUSION.to_string());
            }
        }
    } else {
        terms.push(format!("~/(?s:.*){}(?s:.*)/", ctx.pclose_esc));
    }
    let expr = terms.join(" & ");

    let sat = match check_terminal_satisfiable(&expr) {
        Ok(s) => s,
        Err(_) if allow_empty => false,
        Err(err) => {
            return Err(format!(
                "unsatisfiable or unsupported string constraint: {err}"
            ));
        }
    };
    if !sat {
        if allow_empty {
            return Ok(DsmlStrSpec::EmptyOnly);
        }
        return Err(
            "unsatisfiable string constraint: intersection of length and pattern is empty"
                .to_string(),
        );
    }

    let close_lit = lark_literal(ctx.close_literal);
    let term = format!("PV_{}_{}", ctx.rule_tag, ctx.param_idx);
    // Combine the constrained value regex with the closing delimiter in a single terminal so
    // maximal-munch lexing never greedily swallows the closing delimiter's leading `\n` or `<`
    // into an unbounded (`minLength`) or range-bounded (`min..max`) string value.
    let term_def = format!("{term}: ({expr}) {close_lit}\n");
    let rhs = if allow_empty {
        format!("{close_lit} | {term}")
    } else {
        term
    };
    Ok(DsmlStrSpec::ClosedRule {
        rhs,
        extra_term: term_def,
    })
}
