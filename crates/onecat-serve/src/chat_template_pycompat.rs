// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Python-compatible method dispatch for HuggingFace Jinja2 chat templates in minijinja.

use minijinja::value::{Value, ValueKind};
use minijinja::{Error, ErrorKind, State};

/// Minimal Python-compatible method callback for `minijinja::Environment::set_unknown_method_callback`.
/// Enables official HuggingFace `chat_template.jinja` files (e.g. Qwen3.5/Qwen3.8/Flash-Next)
/// that call `.startswith()`, `.endswith()`, `.strip()`, `.split()`, `.replace()`, `.get()`, etc.
/// to render natively without falling back to generic templates.
pub(crate) fn pycompat_unknown_method(
    _state: &State<'_, '_>,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        return eval_str_method(s, method, args);
    }
    match value.kind() {
        ValueKind::Map => eval_map_method(value, method, args),
        ValueKind::Seq => eval_seq_method(value, method, args),
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

fn eval_str_method(s: &str, method: &str, args: &[Value]) -> Result<Value, Error> {
    match method {
        "startswith" => eval_str_affix(s, args, true),
        "endswith" => eval_str_affix(s, args, false),
        "strip" => eval_str_strip(s, args, StripSide::Both),
        "lstrip" => eval_str_strip(s, args, StripSide::Left),
        "rstrip" => eval_str_strip(s, args, StripSide::Right),
        "split" => eval_str_split(s, args, false),
        "rsplit" => eval_str_split(s, args, true),
        "replace" => eval_str_replace(s, args),
        "lower" => {
            expect_arg_count(method, args, 0, 0)?;
            Ok(Value::from(s.to_lowercase()))
        }
        "upper" => {
            expect_arg_count(method, args, 0, 0)?;
            Ok(Value::from(s.to_uppercase()))
        }
        "capitalize" => {
            expect_arg_count(method, args, 0, 0)?;
            let mut chars = s.chars();
            let out = match chars.next() {
                Some(first) => {
                    format!("{}{}", first.to_uppercase(), chars.as_str().to_lowercase())
                }
                None => String::new(),
            };
            Ok(Value::from(out))
        }
        "title" => {
            expect_arg_count(method, args, 0, 0)?;
            let mut out = String::with_capacity(s.len());
            let mut new_word = true;
            for ch in s.chars() {
                if ch.is_alphabetic() {
                    if new_word {
                        for up in ch.to_uppercase() {
                            out.push(up);
                        }
                    } else {
                        for lo in ch.to_lowercase() {
                            out.push(lo);
                        }
                    }
                    new_word = false;
                } else {
                    out.push(ch);
                    new_word = true;
                }
            }
            Ok(Value::from(out))
        }
        "find" => eval_str_find(s, args, false),
        "rfind" => eval_str_find(s, args, true),
        "count" => {
            expect_arg_count(method, args, 1, 3)?;
            let sub = require_str(&args[0], method)?;
            let sub_slice = slice_str_by_python_bounds(s, args.get(1), args.get(2))?;
            Ok(Value::from(sub_slice.matches(sub).count() as i64))
        }
        "splitlines" => {
            expect_arg_count(method, args, 0, 1)?;
            let keepends = args.first().is_some_and(Value::is_true);
            let parts = split_lines_python(s, keepends);
            Ok(Value::from(parts))
        }
        "join" => {
            expect_arg_count(method, args, 1, 1)?;
            let iter = args[0].try_iter()?;
            let mut items = Vec::new();
            for item in iter {
                items.push(item.to_string());
            }
            Ok(Value::from(items.join(s)))
        }
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

fn eval_map_method(value: &Value, method: &str, args: &[Value]) -> Result<Value, Error> {
    match method {
        "get" => {
            expect_arg_count(method, args, 1, 2)?;
            let found = value.get_item(&args[0])?;
            if found.is_undefined() {
                Ok(args.get(1).cloned().unwrap_or(Value::from(())))
            } else {
                Ok(found)
            }
        }
        "keys" => {
            expect_arg_count(method, args, 0, 0)?;
            let keys: Vec<Value> = value.try_iter()?.collect();
            Ok(Value::from(keys))
        }
        "values" => {
            expect_arg_count(method, args, 0, 0)?;
            let mut vals = Vec::new();
            for key in value.try_iter()? {
                vals.push(value.get_item(&key)?);
            }
            Ok(Value::from(vals))
        }
        "items" => {
            expect_arg_count(method, args, 0, 0)?;
            let mut pairs = Vec::new();
            for key in value.try_iter()? {
                let val = value.get_item(&key)?;
                pairs.push(Value::from(vec![key, val]));
            }
            Ok(Value::from(pairs))
        }
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

fn eval_seq_method(value: &Value, method: &str, args: &[Value]) -> Result<Value, Error> {
    match method {
        "count" => {
            expect_arg_count(method, args, 1, 1)?;
            let needle = &args[0];
            let count = value.try_iter()?.filter(|item| item == needle).count();
            Ok(Value::from(count as i64))
        }
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

#[derive(Clone, Copy)]
enum StripSide {
    Both,
    Left,
    Right,
}

fn eval_str_affix(s: &str, args: &[Value], is_prefix: bool) -> Result<Value, Error> {
    let name = if is_prefix { "startswith" } else { "endswith" };
    expect_arg_count(name, args, 1, 3)?;
    let target = slice_str_by_python_bounds(s, args.get(1), args.get(2))?;
    let matches_one = |affix: &str| {
        if is_prefix {
            target.starts_with(affix)
        } else {
            target.ends_with(affix)
        }
    };
    if let Some(affix) = args[0].as_str() {
        return Ok(Value::from(matches_one(affix)));
    }
    if args[0].kind() == ValueKind::Seq {
        for item in args[0].try_iter()? {
            let affix = require_str(&item, name)?;
            if matches_one(affix) {
                return Ok(Value::from(true));
            }
        }
        return Ok(Value::from(false));
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!("{name} expects a string or sequence of strings"),
    ))
}

fn eval_str_strip(s: &str, args: &[Value], side: StripSide) -> Result<Value, Error> {
    let name = match side {
        StripSide::Both => "strip",
        StripSide::Left => "lstrip",
        StripSide::Right => "rstrip",
    };
    expect_arg_count(name, args, 0, 1)?;
    let out = match args.first() {
        None => match side {
            StripSide::Both => s.trim(),
            StripSide::Left => s.trim_start(),
            StripSide::Right => s.trim_end(),
        },
        Some(arg) if arg.is_none() || arg.is_undefined() => match side {
            StripSide::Both => s.trim(),
            StripSide::Left => s.trim_start(),
            StripSide::Right => s.trim_end(),
        },
        Some(arg) => {
            let chars = require_str(arg, name)?;
            let pred = |c: char| chars.contains(c);
            match side {
                StripSide::Both => s.trim_matches(pred),
                StripSide::Left => s.trim_start_matches(pred),
                StripSide::Right => s.trim_end_matches(pred),
            }
        }
    };
    Ok(Value::from(out))
}

fn eval_str_split(s: &str, args: &[Value], from_right: bool) -> Result<Value, Error> {
    let name = if from_right { "rsplit" } else { "split" };
    expect_arg_count(name, args, 0, 2)?;
    let sep = match args.first() {
        None => None,
        Some(v) if v.is_none() || v.is_undefined() => None,
        Some(v) => Some(require_str(v, name)?),
    };
    let maxsplit = match args.get(1) {
        None => None,
        Some(v) if v.is_none() || v.is_undefined() => None,
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("{name} maxsplit must be an integer"),
                )
            })?;
            if n < 0 { None } else { Some(n as usize) }
        }
    };

    let parts: Vec<String> = match sep {
        None => split_whitespace_python(s, maxsplit, from_right),
        Some("") => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("{name} separator cannot be empty"),
            ));
        }
        Some(pat) => match (from_right, maxsplit) {
            (false, None) => s.split(pat).map(str::to_owned).collect(),
            (false, Some(n)) => s
                .splitn(n.saturating_add(1), pat)
                .map(str::to_owned)
                .collect(),
            (true, None) => s.split(pat).map(str::to_owned).collect(),
            (true, Some(n)) => {
                let mut v: Vec<String> = s
                    .rsplitn(n.saturating_add(1), pat)
                    .map(str::to_owned)
                    .collect();
                v.reverse();
                v
            }
        },
    };
    Ok(Value::from(parts))
}

fn split_whitespace_python(s: &str, maxsplit: Option<usize>, from_right: bool) -> Vec<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Some(limit) = maxsplit else {
        return trimmed.split_whitespace().map(str::to_owned).collect();
    };
    if limit == 0 {
        return vec![trimmed.to_owned()];
    }
    if !from_right {
        let mut out = Vec::with_capacity(limit.saturating_add(1));
        let mut rest = trimmed;
        for _ in 0..limit {
            if let Some(ws_idx) = rest.find(char::is_whitespace) {
                out.push(rest[..ws_idx].to_owned());
                rest = rest[ws_idx..].trim_start();
                if rest.is_empty() {
                    return out;
                }
            } else {
                break;
            }
        }
        out.push(rest.to_owned());
        out
    } else {
        let mut out = Vec::with_capacity(limit.saturating_add(1));
        let mut rest = trimmed;
        for _ in 0..limit {
            if let Some(ws_idx) = rest.rfind(char::is_whitespace) {
                let ch_len = rest[ws_idx..].chars().next().map_or(1, char::len_utf8);
                out.push(rest[ws_idx + ch_len..].to_owned());
                rest = rest[..ws_idx].trim_end();
                if rest.is_empty() {
                    out.reverse();
                    return out;
                }
            } else {
                break;
            }
        }
        out.push(rest.to_owned());
        out.reverse();
        out
    }
}

fn eval_str_replace(s: &str, args: &[Value]) -> Result<Value, Error> {
    expect_arg_count("replace", args, 2, 3)?;
    let old = require_str(&args[0], "replace")?;
    let new = require_str(&args[1], "replace")?;
    let out = match args.get(2) {
        None => s.replace(old, new),
        Some(v) if v.is_none() || v.is_undefined() => s.replace(old, new),
        Some(v) => {
            let count = v.as_i64().ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    "replace count must be an integer",
                )
            })?;
            if count < 0 {
                s.replace(old, new)
            } else {
                s.replacen(old, new, count as usize)
            }
        }
    };
    Ok(Value::from(out))
}

fn eval_str_find(s: &str, args: &[Value], from_right: bool) -> Result<Value, Error> {
    let name = if from_right { "rfind" } else { "find" };
    expect_arg_count(name, args, 1, 3)?;
    let sub = require_str(&args[0], name)?;
    let (start_char, end_char) = resolve_python_char_bounds(s, args.get(1), args.get(2))?;
    let slice = char_range_slice(s, start_char, end_char);
    let found_byte = if from_right {
        slice.rfind(sub)
    } else {
        slice.find(sub)
    };
    let idx = match found_byte {
        Some(b) => (start_char + slice[..b].chars().count()) as i64,
        None => -1,
    };
    Ok(Value::from(idx))
}

fn split_lines_python(s: &str, keepends: bool) -> Vec<String> {
    if s.is_empty() {
        return Vec::new();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' {
            let end = if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i + 2
            } else {
                i + 1
            };
            let slice_end = if keepends { end } else { i };
            out.push(s[start..slice_end].to_owned());
            start = end;
            i = end;
        } else if bytes[i] == b'\n' {
            let end = i + 1;
            let slice_end = if keepends { end } else { i };
            out.push(s[start..slice_end].to_owned());
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start < s.len() {
        out.push(s[start..].to_owned());
    }
    out
}

fn slice_str_by_python_bounds<'a>(
    s: &'a str,
    start: Option<&Value>,
    end: Option<&Value>,
) -> Result<&'a str, Error> {
    let (lo, hi) = resolve_python_char_bounds(s, start, end)?;
    Ok(char_range_slice(s, lo, hi))
}

fn resolve_python_char_bounds(
    s: &str,
    start: Option<&Value>,
    end: Option<&Value>,
) -> Result<(usize, usize), Error> {
    let len = s.chars().count();
    let clamp = |v: Option<&Value>, default_val: usize| -> Result<usize, Error> {
        match v {
            None => Ok(default_val),
            Some(x) if x.is_none() || x.is_undefined() => Ok(default_val),
            Some(x) => {
                let raw = x.as_i64().ok_or_else(|| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "slice index must be an integer",
                    )
                })?;
                let resolved = if raw < 0 {
                    (len as i128 + raw as i128).max(0) as usize
                } else {
                    (raw as usize).min(len)
                };
                Ok(resolved)
            }
        }
    };
    let lo = clamp(start, 0)?;
    let hi = clamp(end, len)?;
    Ok((lo, hi.max(lo)))
}

fn char_range_slice(s: &str, lo: usize, hi: usize) -> &str {
    if lo >= hi {
        return "";
    }
    let start_byte = s.char_indices().nth(lo).map_or(s.len(), |(idx, _)| idx);
    let end_byte = s.char_indices().nth(hi).map_or(s.len(), |(idx, _)| idx);
    &s[start_byte..end_byte]
}

fn expect_arg_count(method: &str, args: &[Value], min: usize, max: usize) -> Result<(), Error> {
    if args.len() < min || args.len() > max {
        return Err(Error::new(
            ErrorKind::TooManyArguments,
            format!(
                "{method} expected {min}..={max} arguments, got {}",
                args.len()
            ),
        ));
    }
    Ok(())
}

fn require_str<'a>(val: &'a Value, method: &str) -> Result<&'a str, Error> {
    val.as_str().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("{method} expects a string argument"),
        )
    })
}
