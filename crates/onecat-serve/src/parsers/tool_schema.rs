// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Schema-aware parameter type indexing, union branch resolution & lossless XML formatting.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Map, Value, json};

#[path = "tool_schema_eval.rs"]
mod eval;

use self::eval::{resolve_local_ref, resolve_union_call_args};

/// Expected JSON type category for a single `(tool_name, param_name)` parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamTypeHint {
    /// Strictly unquoted string (`type: "string"`, `type: ["string"]`, `const: "..."`,
    /// or string-only `enum`). Always JSON-string-encoded verbatim without parsing as JSON.
    String,
    /// String schema that may arrive either JSON-quoted (from `%json` grammar on
    /// `type: ["string", "null"]`, `anyOf`/`oneOf`, or `allOf`) or unquoted (from unconstrained
    /// `auto` mode). Preserves `null` only when `allow_null` is true; never coerces digits,
    /// booleans, arrays, or objects into non-string JSON values.
    FlexibleString { allow_null: bool },
    /// Strictly non-string JSON (`integer`, `number`, `boolean`, `null`, `array`, `object`).
    /// Parses and validates as JSON, preserving exact numeric tokens without f64 rounding.
    Json,
    /// Mixed string + non-string union or untyped fallback.
    Any,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnionKind {
    OneOf,
    AnyOf,
}

#[derive(Debug, Clone)]
pub(super) struct BranchPropSchema {
    pub(super) hint: ParamTypeHint,
    pub(super) schema: Value,
}

#[derive(Debug, Clone)]
pub(super) enum AdditionalPropsPolicy {
    AllowAny,
    Disallow,
    Schema(Box<BranchPropSchema>),
}

#[derive(Debug, Clone)]
pub(super) struct ObjectBranchSchema {
    pub(super) properties: HashMap<String, BranchPropSchema>,
    pub(super) required: Vec<String>,
    pub(super) additional_properties: AdditionalPropsPolicy,
    pub(super) min_properties: Option<usize>,
    pub(super) max_properties: Option<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct ObjectUnionSpec {
    pub(super) kind: UnionKind,
    pub(super) branches: Vec<ObjectBranchSchema>,
}

#[derive(Debug, Clone)]
struct ToolSchemaEntry {
    flat_hints: HashMap<String, ParamTypeHint>,
    union: Option<ObjectUnionSpec>,
    root_schema: Value,
    strict: bool,
    closed_params: Option<HashSet<String>>,
}

/// Per-request index mapping `(tool_name, param_name)` to declared [`ParamTypeHint`]s
/// and preserving object-level `oneOf`/`anyOf` branches for branch-aware XML/DSML resolution.
#[derive(Debug, Clone, Default)]
pub struct ToolParamSchemaIndex {
    tools: HashMap<String, ToolSchemaEntry>,
}

#[derive(Debug, Clone, Copy, Default)]
struct TypeFlags {
    string: bool,
    null: bool,
    other_json: bool,
    unconstrained: bool,
}

impl TypeFlags {
    fn union(self, other: Self) -> Self {
        Self {
            string: self.string || other.string,
            null: self.null || other.null,
            other_json: self.other_json || other.other_json,
            unconstrained: self.unconstrained || other.unconstrained,
        }
    }

    fn has_any_type(self) -> bool {
        self.string || self.null || self.other_json
    }
}

#[derive(Debug, Clone, Copy)]
struct ParamAccum {
    all_direct_string: bool,
    flags: TypeFlags,
}

impl ParamAccum {
    fn into_hint(self) -> ParamTypeHint {
        if self.all_direct_string {
            return ParamTypeHint::String;
        }
        if self.flags.unconstrained {
            return ParamTypeHint::Any;
        }
        if self.flags.string && !self.flags.other_json {
            return ParamTypeHint::FlexibleString {
                allow_null: self.flags.null,
            };
        }
        if !self.flags.string && (self.flags.other_json || self.flags.null) {
            return ParamTypeHint::Json;
        }
        ParamTypeHint::Any
    }
}

impl ToolParamSchemaIndex {
    /// Builds a parameter-type index from OpenAI Chat, Responses, or Anthropic tool definitions.
    /// Returns `None` when no tool schemas with declared parameters or object unions are present.
    pub fn from_raw_tools(tools: Option<&[Value]>) -> Option<Arc<Self>> {
        let tools = tools?;
        let mut indexed: HashMap<String, ToolSchemaEntry> = HashMap::new();
        for tool in tools {
            let fn_obj = tool.get("function").unwrap_or(tool);
            let Some(name) = fn_obj
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let Some(root_schema) = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"))
            else {
                continue;
            };
            let mut raw_params: HashMap<String, ParamAccum> = HashMap::new();
            index_object_schema(root_schema, root_schema, 0, &mut raw_params);
            let flat_hints: HashMap<String, ParamTypeHint> = raw_params
                .into_iter()
                .map(|(k, acc)| (k, acc.into_hint()))
                .collect();
            let union = extract_object_union(root_schema, root_schema, 0);
            if flat_hints.is_empty() && union.is_none() {
                continue;
            }
            let strict = fn_obj
                .get("strict")
                .or_else(|| tool.get("strict"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let closed_params = if let Some(ref u) = union {
                u.branches
                    .iter()
                    .all(|b| matches!(b.additional_properties, AdditionalPropsPolicy::Disallow))
                    .then(|| {
                        u.branches
                            .iter()
                            .flat_map(|b| b.properties.keys().cloned())
                            .collect()
                    })
            } else if root_schema.get("additionalProperties") == Some(&Value::Bool(false))
                && !flat_hints.is_empty()
            {
                Some(flat_hints.keys().cloned().collect())
            } else {
                None
            };
            indexed.insert(
                name.to_string(),
                ToolSchemaEntry {
                    flat_hints,
                    union,
                    root_schema: root_schema.clone(),
                    strict,
                    closed_params,
                },
            );
        }

        if indexed.is_empty() {
            None
        } else {
            Some(Arc::new(Self { tools: indexed }))
        }
    }

    /// Looks up the declared [`ParamTypeHint`] for `(tool_name, param_name)` with zero allocations.
    pub fn param_hint(&self, tool_name: &str, param_name: &str) -> ParamTypeHint {
        self.tools
            .get(tool_name)
            .and_then(|entry| entry.flat_hints.get(param_name))
            .copied()
            .unwrap_or(ParamTypeHint::Any)
    }

    /// Returns `false` only when `tool_name` declares a closed parameter set
    /// (`additionalProperties: false`) that excludes `param_name`.
    pub(crate) fn allows_param_name(&self, tool_name: &str, param_name: &str) -> bool {
        self.tools
            .get(tool_name)
            .and_then(|entry| entry.closed_params.as_ref())
            .is_none_or(|allowed| allowed.contains(param_name))
    }

    /// Returns `true` when `tool_name` can stream XML parameters incrementally without full-call
    /// union branch selection or strict whole-object rejection.
    pub(crate) fn can_stream_xml_tool(&self, tool_name: &str) -> bool {
        self.tools
            .get(tool_name)
            .is_none_or(|entry| entry.union.is_none() && !entry.strict)
    }

    /// Formats a completed Qwen4 XML tool call's raw `(name, value)` parameters into a JSON
    /// object string, resolving object-level `oneOf`/`anyOf` branches against the full candidate
    /// object and validating strict schemas before finalizing parameter types.
    pub(crate) fn format_xml_call_args(
        &self,
        tool_name: &str,
        params: &[(String, String)],
    ) -> Result<String, String> {
        let Some(entry) = self.tools.get(tool_name) else {
            return Ok(format_flat_xml_params(params, |_| ParamTypeHint::Any));
        };
        if let Some(ref union) = entry.union {
            let items: Vec<(&str, &str, Option<bool>)> = params
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str(), None))
                .collect();
            return resolve_union_call_args(tool_name, union, &entry.root_schema, &items);
        }
        let formatted = format_flat_xml_params(params, |param_name| {
            entry
                .flat_hints
                .get(param_name)
                .copied()
                .unwrap_or(ParamTypeHint::Any)
        });
        if entry.strict {
            let parsed = serde_json::from_str::<Value>(&formatted)
                .map_err(|e| format!("tool `{tool_name}` arguments are not valid JSON: {e}"))?;
            if !eval::validate_value_against_schema(
                &parsed,
                &entry.root_schema,
                &entry.root_schema,
                0,
            ) {
                return Err(format!(
                    "tool `{tool_name}` arguments violate declared strict JSON schema"
                ));
            }
        }
        Ok(formatted)
    }

    /// Formats a completed DSML tool call's raw `(name, value, is_string)` parameters into a JSON
    /// object string, preserving branch-aware typing while honoring explicit DSML `string` attrs
    /// for untyped or open-schema properties.
    pub(crate) fn format_dsml_call_args(
        &self,
        tool_name: &str,
        params: &[(String, String, bool)],
    ) -> Result<String, String> {
        let Some(entry) = self.tools.get(tool_name) else {
            return Ok(format_flat_dsml_params(params, |_, is_str| {
                if is_str {
                    ParamTypeHint::String
                } else {
                    ParamTypeHint::Json
                }
            }));
        };
        if let Some(ref union) = entry.union {
            let items: Vec<(&str, &str, Option<bool>)> = params
                .iter()
                .map(|(k, v, is_str)| (k.as_str(), v.as_str(), Some(*is_str)))
                .collect();
            return resolve_union_call_args(tool_name, union, &entry.root_schema, &items);
        }
        let formatted = format_flat_dsml_params(params, |param_name, is_str| {
            match entry
                .flat_hints
                .get(param_name)
                .copied()
                .unwrap_or(ParamTypeHint::Any)
            {
                ParamTypeHint::Any => {
                    if is_str {
                        ParamTypeHint::String
                    } else {
                        ParamTypeHint::Json
                    }
                }
                hint => hint,
            }
        });
        if entry.strict {
            let parsed = serde_json::from_str::<Value>(&formatted)
                .map_err(|e| format!("tool `{tool_name}` arguments are not valid JSON: {e}"))?;
            if !eval::validate_value_against_schema(
                &parsed,
                &entry.root_schema,
                &entry.root_schema,
                0,
            ) {
                return Err(format!(
                    "tool `{tool_name}` arguments violate declared strict JSON schema"
                ));
            }
        }
        Ok(formatted)
    }
}

/// Formats an extracted XML/DSML parameter value into a valid JSON value token according to its
/// schema [`ParamTypeHint`], preserving exact string bytes and arbitrary-precision JSON numbers.
pub(crate) fn format_xml_param_value(raw_val: &str, hint: ParamTypeHint) -> String {
    match hint {
        ParamTypeHint::String => {
            serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string())
        }
        ParamTypeHint::FlexibleString { allow_null } => {
            let trimmed = raw_val.trim();
            if allow_null && trimmed == "null" {
                return "null".to_string();
            }
            if trimmed.starts_with('"')
                && trimmed.ends_with('"')
                && matches!(serde_json::from_str::<Value>(trimmed), Ok(Value::String(_)))
            {
                return trimmed.to_string();
            }
            serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string())
        }
        ParamTypeHint::Json | ParamTypeHint::Any => {
            let trimmed = raw_val.trim();
            match serde_json::from_str::<Value>(trimmed) {
                Ok(_) => trimmed.to_string(),
                Err(_) => serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string()),
            }
        }
    }
}

pub(crate) fn format_flat_xml_params(
    params: &[(String, String)],
    hint_for: impl Fn(&str) -> ParamTypeHint,
) -> String {
    let mut out = String::from("{");
    for (idx, (name, raw_val)) in params.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let key_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string());
        let val_json = format_xml_param_value(raw_val, hint_for(name));
        out.push_str(&key_json);
        out.push(':');
        out.push_str(&val_json);
    }
    out.push('}');
    out
}

pub(crate) fn format_flat_dsml_params(
    params: &[(String, String, bool)],
    hint_for: impl Fn(&str, bool) -> ParamTypeHint,
) -> String {
    let mut out = String::from("{");
    for (idx, (name, raw_val, is_str)) in params.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let key_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string());
        let val_json = format_xml_param_value(raw_val, hint_for(name, *is_str));
        out.push_str(&key_json);
        out.push(':');
        out.push_str(&val_json);
    }
    out.push('}');
    out
}

fn extract_object_union(schema: &Value, root: &Value, depth: usize) -> Option<ObjectUnionSpec> {
    if depth >= 4 {
        return None;
    }
    let resolved = flatten_all_of_object(resolve_local_ref(schema, root, 0), root, depth);
    let (kind, items) = if let Some(arr) = resolved.get("oneOf").and_then(Value::as_array) {
        (UnionKind::OneOf, arr)
    } else {
        let arr = resolved.get("anyOf").and_then(Value::as_array)?;
        (UnionKind::AnyOf, arr)
    };

    let mut branches = Vec::new();
    for item in items {
        for expanded in expand_object_variants(item, root, depth + 1) {
            let merged = merge_parent_into_branch(&resolved, expanded);
            if let Some(branch) = build_object_branch_schema(&merged, root) {
                branches.push(branch);
            }
        }
    }
    if branches.is_empty() {
        None
    } else {
        Some(ObjectUnionSpec { kind, branches })
    }
}

fn expand_object_variants(schema: &Value, root: &Value, depth: usize) -> Vec<Value> {
    let resolved = flatten_all_of_object(resolve_local_ref(schema, root, 0), root, depth);
    if depth < 4
        && let Some(items) = resolved
            .get("oneOf")
            .or_else(|| resolved.get("anyOf"))
            .and_then(Value::as_array)
    {
        let mut out = Vec::new();
        for item in items {
            for sub in expand_object_variants(item, root, depth + 1) {
                out.push(merge_parent_into_branch(&resolved, sub));
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    vec![resolved]
}

fn flatten_all_of_object(schema: Value, root: &Value, depth: usize) -> Value {
    if depth >= 4 {
        return schema;
    }
    let Some(items) = schema.get("allOf").and_then(Value::as_array).cloned() else {
        return schema;
    };
    let mut base = schema;
    if let Value::Object(ref mut map) = base {
        map.remove("allOf");
    }
    for item in items {
        let sub = flatten_all_of_object(resolve_local_ref(&item, root, 0), root, depth + 1);
        base = merge_all_of_objects(base, sub);
    }
    base
}

fn merge_props_and_required(target: &mut Map<String, Value>, src: &Map<String, Value>) {
    if let Some(s_props) = src.get("properties").and_then(Value::as_object) {
        let entry = target
            .entry("properties".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Value::Object(ref mut t_props) = *entry {
            for (k, v) in s_props {
                if let Some(existing) = t_props.get(k).cloned() {
                    if existing != *v {
                        t_props.insert(k.clone(), json!({ "allOf": [v, existing] }));
                    }
                } else {
                    t_props.insert(k.clone(), v.clone());
                }
            }
        }
    }
    if let Some(s_req) = src.get("required").and_then(Value::as_array) {
        let entry = target
            .entry("required".to_string())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Value::Array(ref mut t_req) = *entry {
            for req in s_req {
                if !t_req.contains(req) {
                    t_req.push(req.clone());
                }
            }
        }
    }
}

fn merge_all_of_objects(base: Value, extra: Value) -> Value {
    let Value::Object(mut target) = base else {
        return extra;
    };
    let Value::Object(src) = extra else {
        return Value::Object(target);
    };
    merge_props_and_required(&mut target, &src);
    for (k, v) in src {
        if k == "properties" || k == "required" {
            continue;
        }
        if k == "additionalProperties" {
            if v == Value::Bool(false) || !target.contains_key(&k) {
                target.insert(k, v);
            }
            continue;
        }
        target.entry(k).or_insert(v);
    }
    Value::Object(target)
}

fn merge_parent_into_branch(parent: &Value, branch: Value) -> Value {
    let Value::Object(mut bmap) = branch else {
        return branch;
    };
    if let Some(pmap) = parent.as_object() {
        merge_props_and_required(&mut bmap, pmap);
    }
    for kw in ["additionalProperties", "minProperties", "maxProperties"] {
        if !bmap.contains_key(kw)
            && let Some(val) = parent.get(kw)
        {
            bmap.insert(kw.to_string(), val.clone());
        }
    }
    Value::Object(bmap)
}

fn build_object_branch_schema(schema: &Value, root: &Value) -> Option<ObjectBranchSchema> {
    let obj = schema.as_object()?;
    if let Some(ty) = obj.get("type") {
        let allows_obj = match ty {
            Value::String(s) => s == "object",
            Value::Array(arr) => arr.iter().any(|v| v.as_str() == Some("object")),
            _ => false,
        };
        if !allows_obj {
            return None;
        }
    }
    let mut properties = HashMap::new();
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for (k, raw_prop) in props {
            properties.insert(k.clone(), build_branch_prop_schema(raw_prop, root));
        }
    }
    let required: Vec<String> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let additional_properties = match obj.get("additionalProperties") {
        Some(Value::Bool(false)) => AdditionalPropsPolicy::Disallow,
        Some(Value::Bool(true)) | None => AdditionalPropsPolicy::AllowAny,
        Some(sub) => AdditionalPropsPolicy::Schema(Box::new(build_branch_prop_schema(sub, root))),
    };
    let min_properties = obj
        .get("minProperties")
        .and_then(Value::as_u64)
        .and_then(|u| usize::try_from(u).ok());
    let max_properties = obj
        .get("maxProperties")
        .and_then(Value::as_u64)
        .and_then(|u| usize::try_from(u).ok());
    Some(ObjectBranchSchema {
        properties,
        required,
        additional_properties,
        min_properties,
        max_properties,
    })
}

fn build_branch_prop_schema(raw_prop: &Value, root: &Value) -> BranchPropSchema {
    let prop = resolve_local_ref(raw_prop, root, 0);
    let direct_str = is_direct_string_schema(&prop);
    let flags = collect_type_flags(&prop, root, 0);
    let hint = ParamAccum {
        all_direct_string: direct_str,
        flags,
    }
    .into_hint();
    BranchPropSchema { hint, schema: prop }
}

fn index_object_schema(
    schema: &Value,
    root: &Value,
    depth: usize,
    out: &mut HashMap<String, ParamAccum>,
) {
    if depth >= 6 {
        return;
    }
    let resolved = resolve_local_ref(schema, root, 0);
    if let Some(props) = resolved.get("properties").and_then(Value::as_object) {
        for (param_name, raw_prop) in props {
            let prop = resolve_local_ref(raw_prop, root, 0);
            let direct_str = is_direct_string_schema(&prop);
            let flags = collect_type_flags(&prop, root, 0);
            out.entry(param_name.clone())
                .and_modify(|acc| {
                    acc.all_direct_string = acc.all_direct_string && direct_str;
                    acc.flags = acc.flags.union(flags);
                })
                .or_insert(ParamAccum {
                    all_direct_string: direct_str,
                    flags,
                });
        }
    }
    for kw in ["oneOf", "anyOf", "allOf"] {
        if let Some(items) = resolved.get(kw).and_then(Value::as_array) {
            for item in items {
                index_object_schema(item, root, depth + 1, out);
            }
        }
    }
}

/// Returns `true` iff `schema` matches the exact unquoted-string rule used by Qwen4 XML grammar.
fn is_direct_string_schema(schema: &Value) -> bool {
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
        .is_some_and(|arr| !arr.is_empty() && arr.iter().all(Value::is_string))
}

fn flag_for_type_name(name: &str) -> TypeFlags {
    match name {
        "string" => TypeFlags {
            string: true,
            ..TypeFlags::default()
        },
        "null" => TypeFlags {
            null: true,
            ..TypeFlags::default()
        },
        "integer" | "number" | "boolean" | "array" | "object" => TypeFlags {
            other_json: true,
            ..TypeFlags::default()
        },
        _ => TypeFlags {
            unconstrained: true,
            ..TypeFlags::default()
        },
    }
}

fn flag_for_value(v: &Value) -> TypeFlags {
    match v {
        Value::String(_) => TypeFlags {
            string: true,
            ..TypeFlags::default()
        },
        Value::Null => TypeFlags {
            null: true,
            ..TypeFlags::default()
        },
        _ => TypeFlags {
            other_json: true,
            ..TypeFlags::default()
        },
    }
}

fn collect_type_flags(schema: &Value, root: &Value, depth: usize) -> TypeFlags {
    if depth >= 6 {
        return TypeFlags {
            unconstrained: true,
            ..TypeFlags::default()
        };
    }
    let resolved = resolve_local_ref(schema, root, 0);

    if let Some(ty) = resolved.get("type") {
        if let Some(name) = ty.as_str() {
            return flag_for_type_name(name);
        }
        if let Some(arr) = ty.as_array()
            && !arr.is_empty()
        {
            let mut flags = TypeFlags::default();
            for item in arr {
                if let Some(name) = item.as_str() {
                    flags = flags.union(flag_for_type_name(name));
                } else {
                    flags.unconstrained = true;
                }
            }
            return flags;
        }
    }

    if let Some(c) = resolved.get("const") {
        return flag_for_value(c);
    }

    if let Some(arr) = resolved.get("enum").and_then(Value::as_array)
        && !arr.is_empty()
    {
        return arr
            .iter()
            .fold(TypeFlags::default(), |acc, v| acc.union(flag_for_value(v)));
    }

    for kw in ["anyOf", "oneOf"] {
        if let Some(items) = resolved.get(kw).and_then(Value::as_array)
            && !items.is_empty()
        {
            return items.iter().fold(TypeFlags::default(), |acc, item| {
                acc.union(collect_type_flags(item, root, depth + 1))
            });
        }
    }

    if let Some(items) = resolved.get("allOf").and_then(Value::as_array)
        && !items.is_empty()
    {
        let mut constrained: Option<TypeFlags> = None;
        for item in items {
            let sub = collect_type_flags(item, root, depth + 1);
            if sub.unconstrained || !sub.has_any_type() {
                continue;
            }
            constrained = Some(match constrained {
                None => sub,
                Some(cur) => TypeFlags {
                    string: cur.string && sub.string,
                    null: cur.null && sub.null,
                    other_json: cur.other_json && sub.other_json,
                    unconstrained: false,
                },
            });
        }
        if let Some(narrowed) = constrained
            && narrowed.has_any_type()
        {
            return narrowed;
        }
    }

    if resolved.get("properties").is_some()
        || resolved.get("additionalProperties").is_some()
        || resolved.get("items").is_some()
        || resolved.get("prefixItems").is_some()
    {
        return TypeFlags {
            other_json: true,
            ..TypeFlags::default()
        };
    }

    TypeFlags {
        unconstrained: true,
        ..TypeFlags::default()
    }
}

#[cfg(test)]
#[path = "tool_schema_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tool_schema_union_tests.rs"]
mod union_tests;
