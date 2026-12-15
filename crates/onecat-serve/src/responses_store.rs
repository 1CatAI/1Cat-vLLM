// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Bounded, tenant-isolated ephemeral in-memory continuation store for
// OpenAI Responses API `previous_response_id` (zero disk persistence, strict LRU/byte/TTL caps).

use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use serde_json::Value;

use crate::chat_template::{
    ImagePart, MediaPart, TemplateFunctionCall, TemplateMessage, TemplateToolCall,
};
#[cfg(test)]
use crate::parsers::ParsedOutput;

#[path = "responses_input.rs"]
mod responses_input;

pub(crate) use self::responses_input::{
    ResolvedResponsesConversation, resolve_responses_conversation,
};
pub use self::responses_input::{
    normalize_responses_tools, responses_input_to_messages, try_responses_input_to_messages,
};

pub(crate) const DEFAULT_MAX_ENTRIES: usize = 512;
pub(crate) const DEFAULT_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const DEFAULT_TTL: Duration = Duration::from_secs(30 * 60);

/// Explicit persistence rejection when a `store=true` response cannot fit within
/// the bounded in-memory `ResponsesStore` limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StoreInsertError {
    pub approx_bytes: usize,
    pub max_entry_bytes: usize,
    pub max_total_bytes: usize,
    pub disabled: bool,
}

impl StoreInsertError {
    pub(crate) fn effective_limit(&self) -> usize {
        self.max_entry_bytes.min(self.max_total_bytes)
    }
}

impl fmt::Display for StoreInsertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.disabled {
            write!(
                f,
                "response conversation persistence is disabled (max_entries=0); retry with store=false"
            )
        } else {
            write!(
                f,
                "response conversation ({} bytes) exceeds maximum stored entry limit ({} bytes); retry with store=false or start a new session",
                self.approx_bytes,
                self.effective_limit()
            )
        }
    }
}

struct StoredConversation {
    scope: String,
    turns: Vec<TemplateMessage>,
    item_ids: Vec<String>,
    approx_bytes: usize,
    stored_at: Instant,
    last_access_seq: u64,
}

struct StoredItem {
    scope: String,
    response_id: String,
    item: Value,
}

#[derive(Default)]
struct StoreInner {
    entries: HashMap<String, StoredConversation>,
    items: HashMap<String, StoredItem>,
    total_bytes: usize,
    access_seq: u64,
}

/// Ephemeral in-memory LRU cache of recent `/v1/responses` conversation turns,
/// strictly scoped by caller tenant identity and bounded by entry count, total bytes, and TTL.
pub(crate) struct ResponsesStore {
    inner: Mutex<StoreInner>,
    max_entries: usize,
    max_total_bytes: usize,
    max_entry_bytes: usize,
    ttl: Duration,
}

impl ResponsesStore {
    pub(crate) fn new(
        max_entries: usize,
        max_total_bytes: usize,
        max_entry_bytes: usize,
        ttl: Duration,
    ) -> Self {
        Self {
            inner: Mutex::new(StoreInner::default()),
            max_entries,
            max_total_bytes,
            max_entry_bytes,
            ttl,
        }
    }

    pub(crate) fn with_defaults() -> Self {
        Self::new(
            DEFAULT_MAX_ENTRIES,
            DEFAULT_MAX_TOTAL_BYTES,
            DEFAULT_MAX_ENTRY_BYTES,
            DEFAULT_TTL,
        )
    }

    pub(crate) fn get(&self, scope: &str, response_id: &str) -> Option<Vec<TemplateMessage>> {
        self.get_at(scope, response_id, Instant::now())
    }

    pub(crate) fn get_at(
        &self,
        scope: &str,
        response_id: &str,
        now: Instant,
    ) -> Option<Vec<TemplateMessage>> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        evict_expired(&mut guard, self.ttl, now);
        guard.access_seq = guard.access_seq.wrapping_add(1);
        let next_seq = guard.access_seq;
        let entry = guard.entries.get_mut(response_id)?;
        if entry.scope != scope {
            return None;
        }
        entry.last_access_seq = next_seq;
        Some(entry.turns.clone())
    }

    pub(crate) fn get_item(&self, scope: &str, item_id: &str) -> Option<Value> {
        self.get_item_at(scope, item_id, Instant::now())
    }

    pub(crate) fn get_item_at(&self, scope: &str, item_id: &str, now: Instant) -> Option<Value> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        evict_expired(&mut guard, self.ttl, now);
        let (resp_id, item) = {
            let stored = guard.items.get(item_id)?;
            if stored.scope != scope {
                return None;
            }
            (stored.response_id.clone(), stored.item.clone())
        };
        guard.access_seq = guard.access_seq.wrapping_add(1);
        let next_seq = guard.access_seq;
        if let Some(entry) = guard.entries.get_mut(&resp_id) {
            entry.last_access_seq = next_seq;
        }
        Some(item)
    }

    /// Pre-flight capacity check for `store=true` requests before GPU execution.
    /// Rejects requests whose already-assembled conversation history + storable input items
    /// already exceed the bounded per-entry limit (appending the assistant turn can only grow it).
    pub(crate) fn validate_preflight_capacity(
        &self,
        turns: &[TemplateMessage],
        items: &[(String, Value)],
    ) -> Result<usize, StoreInsertError> {
        let approx_bytes = estimate_turns_bytes(turns).saturating_add(estimate_items_bytes(items));
        if self.max_entries == 0
            || approx_bytes > self.max_entry_bytes
            || approx_bytes > self.max_total_bytes
        {
            return Err(StoreInsertError {
                approx_bytes,
                max_entry_bytes: self.max_entry_bytes,
                max_total_bytes: self.max_total_bytes,
                disabled: self.max_entries == 0,
            });
        }
        Ok(approx_bytes)
    }

    #[cfg(test)]
    pub(crate) fn insert_at(
        &self,
        scope: String,
        response_id: String,
        turns: Vec<TemplateMessage>,
        now: Instant,
    ) -> bool {
        self.insert_with_items_at(scope, response_id, turns, Vec::new(), now)
    }

    pub(crate) fn insert_with_items_checked(
        &self,
        scope: String,
        response_id: String,
        turns: Vec<TemplateMessage>,
        items: Vec<(String, Value)>,
    ) -> Result<(), StoreInsertError> {
        self.insert_with_items_checked_at(scope, response_id, turns, items, Instant::now())
    }

    #[cfg(test)]
    pub(crate) fn insert_with_items_at(
        &self,
        scope: String,
        response_id: String,
        turns: Vec<TemplateMessage>,
        items: Vec<(String, Value)>,
        now: Instant,
    ) -> bool {
        self.insert_with_items_checked_at(scope, response_id, turns, items, now)
            .is_ok()
    }

    pub(crate) fn insert_with_items_checked_at(
        &self,
        scope: String,
        response_id: String,
        mut turns: Vec<TemplateMessage>,
        items: Vec<(String, Value)>,
        now: Instant,
    ) -> Result<(), StoreInsertError> {
        for t in &mut turns {
            t.response_items.clear();
        }
        let approx_bytes = self.validate_preflight_capacity(&turns, &items)?;
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        evict_expired(&mut guard, self.ttl, now);
        remove_entry(&mut guard, &response_id);
        while guard.entries.len() >= self.max_entries
            || guard.total_bytes.saturating_add(approx_bytes) > self.max_total_bytes
        {
            let Some(oldest_key) = guard
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_access_seq)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            remove_entry(&mut guard, &oldest_key);
        }
        guard.access_seq = guard.access_seq.wrapping_add(1);
        let seq = guard.access_seq;
        let mut item_ids = Vec::with_capacity(items.len());
        for (item_id, item) in items {
            if item_id.is_empty() {
                continue;
            }
            guard.items.insert(
                item_id.clone(),
                StoredItem {
                    scope: scope.clone(),
                    response_id: response_id.clone(),
                    item,
                },
            );
            item_ids.push(item_id);
        }
        guard.total_bytes = guard.total_bytes.saturating_add(approx_bytes);
        guard.entries.insert(
            response_id,
            StoredConversation {
                scope,
                turns,
                item_ids,
                approx_bytes,
                stored_at: now,
                last_access_seq: seq,
            },
        );
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.entries.len()
    }
}

/// Process-local ephemeral store (each `ServeState` instance is isolated via its scope tag).
pub(crate) fn global_responses_store() -> &'static ResponsesStore {
    static STORE: OnceLock<ResponsesStore> = OnceLock::new();
    STORE.get_or_init(ResponsesStore::with_defaults)
}

/// Deferred commit handle passed into SSE streaming so completed responses are stored
/// only after normal completion (`FinishReason::Stop` / `FinishReason::Length`), never on failure.
pub(crate) struct ResponseStoreCommit {
    scope: String,
    resp_id: String,
    turns: Vec<TemplateMessage>,
    input_items: Vec<(String, Value)>,
}

impl ResponseStoreCommit {
    pub(crate) fn new(scope: String, resp_id: String, turns: Vec<TemplateMessage>) -> Self {
        Self {
            scope,
            resp_id,
            turns,
            input_items: Vec::new(),
        }
    }

    pub(crate) fn with_items(mut self, items: Vec<(String, Value)>) -> Self {
        self.input_items = items;
        self
    }

    pub(crate) fn commit_into(
        mut self,
        store: &ResponsesStore,
        mut assistant_msg: TemplateMessage,
    ) -> Result<(), StoreInsertError> {
        let mut items = std::mem::take(&mut self.input_items);
        items.extend(std::mem::take(&mut assistant_msg.response_items));
        self.turns.push(assistant_msg);
        store.insert_with_items_checked(self.scope, self.resp_id, self.turns, items)
    }
}

/// Validates and resolves `previous_response_id` against `store` within `scope`.
pub(crate) fn resolve_previous_response_id(
    store: &ResponsesStore,
    scope: &str,
    previous_response_id: Option<&str>,
) -> Result<(Option<String>, Vec<TemplateMessage>), String> {
    let Some(raw) = previous_response_id else {
        return Ok((None, Vec::new()));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("previous_response_id must not be empty".to_string());
    }
    match store.get(scope, trimmed) {
        Some(turns) => Ok((Some(trimmed.to_string()), turns)),
        None => Err(format!(
            "previous_response_id '{trimmed}' not found or expired"
        )),
    }
}

/// Derives a non-reversible 256-bit isolation scope digest from server instance identity,
/// caller auth/tenant headers, and optional request `user` field.
pub(crate) fn derive_response_scope(
    server_tag: usize,
    created_unix: u64,
    served_name: &str,
    headers: &HeaderMap,
    user: Option<&str>,
) -> String {
    let mut hasher = ScopeHasher::new();
    hasher.field(b"srv", &(server_tag as u64).to_le_bytes());
    hasher.field(b"crt", &created_unix.to_le_bytes());
    hasher.field(b"mod", served_name.as_bytes());
    for hdr_name in [
        "authorization",
        "x-api-key",
        "openai-organization",
        "openai-project",
        "x-tenant-id",
        "x-user-id",
    ] {
        let val = headers
            .get(hdr_name)
            .and_then(|v| v.to_str().ok())
            .map_or("", str::trim);
        hasher.field(hdr_name.as_bytes(), val.as_bytes());
    }
    hasher.field(b"user", user.map_or("", str::trim).as_bytes());
    hasher.finish_hex()
}

/// Collects `(call_id -> tool_name)` bindings from prior assistant turns so subsequent
/// `function_call_output` items resolve their tool names cleanly across turns.
pub(crate) fn seed_call_names_from_history(history: &[TemplateMessage]) -> HashMap<String, String> {
    let mut call_names = HashMap::new();
    for msg in history {
        if msg.role == "assistant"
            && let Some(ref tcs) = msg.tool_calls
        {
            for tc in tcs {
                if !tc.id.is_empty() && !tc.function.name.is_empty() {
                    call_names.insert(tc.id.clone(), tc.function.name.clone());
                }
            }
        }
    }
    call_names
}

/// Converts a non-streaming `ParsedOutput` into a stored assistant `TemplateMessage`.
#[cfg(test)]
pub(crate) fn assistant_message_from_parsed(parsed: &ParsedOutput) -> TemplateMessage {
    let tool_calls = (!parsed.tool_calls.is_empty()).then(|| {
        parsed
            .tool_calls
            .iter()
            .map(|tc| TemplateToolCall {
                id: tc.id.clone(),
                kind: "function".to_string(),
                function: TemplateFunctionCall {
                    name: tc.name.clone(),
                    arguments: serde_json::from_str::<Value>(&tc.arguments)
                        .unwrap_or_else(|_| Value::String(tc.arguments.clone())),
                },
            })
            .collect()
    });
    TemplateMessage {
        role: "assistant".to_string(),
        content: parsed.content.clone(),
        name: None,
        tool_call_id: None,
        tool_calls,
        reasoning_content: parsed.reasoning.clone(),
        images: Vec::new(),
        media: Vec::new(),
        response_items: Vec::new(),
    }
}

fn append_item_text_parts(item: &Value, dst: &mut String) {
    if let Some(arr) = item.get("content").and_then(Value::as_array) {
        for part in arr {
            if let Some(t) = part.get("text").and_then(Value::as_str)
                && !t.is_empty()
            {
                if !dst.is_empty() {
                    dst.push('\n');
                }
                dst.push_str(t);
            }
        }
    }
}

/// Converts finalized Responses API `output` JSON items (non-streaming & streaming) into an
/// assistant `TemplateMessage` while retaining item snapshots keyed by their emitted `id`s
/// so follow-up turns can resolve `{"type": "item_reference", "id": "..."}`.
pub(crate) fn assistant_message_from_output_items(items: &[Value]) -> TemplateMessage {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut response_items = Vec::new();
    for item in items {
        if let Some(id) = item
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            response_items.push((id.to_string(), item.clone()));
        }
        match item.get("type").and_then(Value::as_str).unwrap_or("") {
            "reasoning" => append_item_text_parts(item, &mut reasoning),
            "message" => append_item_text_parts(item, &mut content),
            "function_call" => {
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_string();
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = match item.get("arguments") {
                    Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                        .unwrap_or_else(|_| Value::String(s.clone())),
                    Some(other) => other.clone(),
                    None => Value::Object(serde_json::Map::new()),
                };
                tool_calls.push(TemplateToolCall {
                    id: call_id,
                    kind: "function".to_string(),
                    function: TemplateFunctionCall { name, arguments },
                });
            }
            _ => {}
        }
    }
    TemplateMessage {
        role: "assistant".to_string(),
        content,
        name: None,
        tool_call_id: None,
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
        images: Vec::new(),
        media: Vec::new(),
        response_items,
    }
}

fn remove_entry(inner: &mut StoreInner, response_id: &str) {
    if let Some(prev) = inner.entries.remove(response_id) {
        inner.total_bytes = inner.total_bytes.saturating_sub(prev.approx_bytes);
        for item_id in prev.item_ids {
            if inner
                .items
                .get(&item_id)
                .is_some_and(|it| it.response_id == response_id)
            {
                inner.items.remove(&item_id);
            }
        }
    }
}

fn evict_expired(inner: &mut StoreInner, ttl: Duration, now: Instant) {
    let expired: Vec<String> = inner
        .entries
        .iter()
        .filter(|(_, v)| now.saturating_duration_since(v.stored_at) > ttl)
        .map(|(k, _)| k.clone())
        .collect();
    for resp_id in expired {
        remove_entry(inner, &resp_id);
    }
}

fn estimate_image_bytes(img: &ImagePart) -> usize {
    img.url
        .as_ref()
        .map_or(0, String::len)
        .saturating_add(img.base64_data.as_ref().map_or(0, String::len))
        .saturating_add(img.raw_bytes.as_ref().map_or(0, Vec::len))
}

fn estimate_items_bytes(items: &[(String, Value)]) -> usize {
    let mut total = 0usize;
    for (id, item) in items {
        total = total
            .saturating_add(32)
            .saturating_add(id.len())
            .saturating_add(serde_json::to_string(item).map_or(64, |s| s.len()));
    }
    total
}

fn estimate_turns_bytes(turns: &[TemplateMessage]) -> usize {
    let mut total = 64usize;
    for m in turns {
        total = total
            .saturating_add(64)
            .saturating_add(m.role.len())
            .saturating_add(m.content.len())
            .saturating_add(m.name.as_ref().map_or(0, String::len))
            .saturating_add(m.tool_call_id.as_ref().map_or(0, String::len))
            .saturating_add(m.reasoning_content.as_ref().map_or(0, String::len));
        if let Some(ref tcs) = m.tool_calls {
            for tc in tcs {
                total = total
                    .saturating_add(tc.id.len())
                    .saturating_add(tc.kind.len())
                    .saturating_add(tc.function.name.len())
                    .saturating_add(
                        serde_json::to_string(&tc.function.arguments).map_or(32, |s| s.len()),
                    );
            }
        }
        for img in &m.images {
            total = total.saturating_add(estimate_image_bytes(img));
        }
        for mp in &m.media {
            match mp {
                MediaPart::Image { part, .. } => {
                    total = total.saturating_add(estimate_image_bytes(part));
                }
                MediaPart::Video { frames, .. } => {
                    for f in frames {
                        total = total.saturating_add(estimate_image_bytes(f));
                    }
                }
                MediaPart::Audio(a) => {
                    total = total
                        .saturating_add(a.url.as_ref().map_or(0, String::len))
                        .saturating_add(a.base64_data.as_ref().map_or(0, String::len))
                        .saturating_add(a.raw_bytes.as_ref().map_or(0, Vec::len));
                }
            }
        }
    }
    total
}

/// 256-bit domain-separated non-reversible digest for caller/tenant scope isolation.
struct ScopeHasher {
    lanes: [u64; 4],
}

impl ScopeHasher {
    const PRIMES: [u64; 4] = [
        0x0000_0100_0000_01B3,
        0x9E37_79B1_85EB_CA87,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
    ];

    fn new() -> Self {
        Self {
            lanes: [
                0xCBF2_9CE4_8422_2325,
                0x6A09_E667_F3BC_C908,
                0xBB67_AE85_84CA_A73B,
                0x3C6E_F372_FE94_F82B,
            ],
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            for (i, (lane, &prime)) in self.lanes.iter_mut().zip(Self::PRIMES.iter()).enumerate() {
                *lane = (*lane ^ u64::from(b))
                    .wrapping_mul(prime)
                    .rotate_left((i as u32) * 7 + 5);
            }
        }
    }

    fn field(&mut self, tag: &[u8], val: &[u8]) {
        self.update(&(tag.len() as u64).to_le_bytes());
        self.update(tag);
        self.update(&(val.len() as u64).to_le_bytes());
        self.update(val);
    }

    fn finish_hex(mut self) -> String {
        for lane in &mut self.lanes {
            let mut z = *lane;
            z ^= z >> 30;
            z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z ^= z >> 27;
            z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            *lane = z;
        }
        format!(
            "{:016x}{:016x}{:016x}{:016x}",
            self.lanes[0], self.lanes[1], self.lanes[2], self.lanes[3]
        )
    }
}
