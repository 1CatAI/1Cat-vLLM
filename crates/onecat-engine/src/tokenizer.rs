// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unified Tokenizer abstraction (HuggingFace tokenizer.json + Mistral Tekken v15).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;

const DEFAULT_TEKKEN_SPECIAL_TOKENS: usize = 1000;

fn default_num_special_tokens() -> usize {
    DEFAULT_TEKKEN_SPECIAL_TOKENS
}

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    #[serde(default)]
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialToken>,
    #[serde(default)]
    model_settings_builder: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    pattern: String,
    #[serde(default)]
    num_vocab_tokens: usize,
    #[serde(default)]
    default_vocab_size: usize,
    #[serde(default = "default_num_special_tokens")]
    default_num_special_tokens: usize,
    #[serde(default)]
    version: String,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
    #[serde(default)]
    #[allow(dead_code)]
    token_str: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

#[derive(Debug, Clone)]
struct SpecialTokenMeta {
    token_str: String,
    is_control: bool,
    is_placeholder: bool,
}

fn is_special_placeholder(token_str: &str) -> bool {
    token_str.starts_with("<SPECIAL_") && token_str.ends_with('>')
}

/// Pure-Rust Mistral Tekken (`v15` / `v13` / `v11` / `v7` / `v3`) byte-level priority-rank BPE tokenizer.
pub struct TekkenTokenizer {
    version: String,
    vocab_size: usize,
    num_special_tokens: usize,
    unk_token_id: u32,
    pattern: Regex,
    encoder: HashMap<Vec<u8>, u32>,
    decoder_bytes: Vec<Vec<u8>>,
    special_tokens: Vec<SpecialTokenMeta>,
    special_by_first_byte: Vec<Vec<(String, u32)>>,
    model_settings_builder: Option<Value>,
}

impl TekkenTokenizer {
    /// Loads a Mistral `tekken.json` tokenizer file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read tekken tokenizer {}", path.display()))?;
        Self::from_bytes(&bytes)
            .with_context(|| format!("failed to parse tekken tokenizer {}", path.display()))
    }

    /// Parses a Mistral `tekken.json` payload from raw UTF-8 JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let file: TekkenFile =
            serde_json::from_slice(bytes).context("invalid tekken.json structure")?;
        Self::from_parsed(file)
    }

    /// Parses a Mistral `tekken.json` payload from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        Self::from_bytes(json.as_bytes())
    }

    fn from_parsed(file: TekkenFile) -> Result<Self> {
        let num_special_tokens = file.config.default_num_special_tokens;
        let vocab_size = if file.config.default_vocab_size > 0 {
            file.config.default_vocab_size
        } else if file.config.num_vocab_tokens > 0 {
            file.config.num_vocab_tokens
        } else {
            num_special_tokens.saturating_add(file.vocab.len())
        };
        if vocab_size < num_special_tokens {
            bail!(
                "invalid tekken.json: vocab_size ({vocab_size}) < default_num_special_tokens ({num_special_tokens})"
            );
        }
        let num_bpe_tokens = vocab_size - num_special_tokens;
        let pattern = Regex::new(&file.config.pattern)
            .with_context(|| format!("invalid tekken regex pattern: {}", file.config.pattern))?;

        let mut special_tokens = Vec::with_capacity(num_special_tokens);
        for id in 0..num_special_tokens {
            special_tokens.push(SpecialTokenMeta {
                token_str: format!("<SPECIAL_{id}>"),
                is_control: true,
                is_placeholder: true,
            });
        }
        for st in file.special_tokens {
            let idx = st.rank as usize;
            if idx < num_special_tokens {
                let is_placeholder = is_special_placeholder(&st.token_str);
                special_tokens[idx] = SpecialTokenMeta {
                    token_str: st.token_str,
                    is_control: st.is_control,
                    is_placeholder,
                };
            }
        }
        let unk_token_id = special_tokens
            .iter()
            .position(|st| st.token_str == "<unk>")
            .map_or(0, |i| i as u32);

        let mut special_by_first_byte: Vec<Vec<(String, u32)>> = vec![Vec::new(); 256];
        for (id, st) in special_tokens.iter().enumerate() {
            if !st.is_placeholder
                && !st.token_str.is_empty()
                && let Some(&first_b) = st.token_str.as_bytes().first()
            {
                special_by_first_byte[first_b as usize].push((st.token_str.clone(), id as u32));
            }
        }
        for bucket in &mut special_by_first_byte {
            bucket.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        }

        let mut encoder = HashMap::with_capacity(num_bpe_tokens);
        let mut decoder_bytes = vec![Vec::new(); num_bpe_tokens];
        for entry in file.vocab {
            let rank = entry.rank as usize;
            if rank >= num_bpe_tokens {
                continue;
            }
            let raw = base64::engine::general_purpose::STANDARD
                .decode(entry.token_bytes.as_bytes())
                .with_context(|| {
                    format!(
                        "invalid base64 token_bytes for tekken vocab rank {}",
                        entry.rank
                    )
                })?;
            encoder.insert(raw.clone(), entry.rank);
            decoder_bytes[rank] = raw;
        }

        Ok(Self {
            version: file.config.version,
            vocab_size,
            num_special_tokens,
            unk_token_id,
            pattern,
            encoder,
            decoder_bytes,
            special_tokens,
            special_by_first_byte,
            model_settings_builder: file.model_settings_builder,
        })
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_special_tokens(&self) -> usize {
        self.num_special_tokens
    }

    pub fn model_settings_builder(&self) -> Option<&Value> {
        self.model_settings_builder.as_ref()
    }

    /// Returns `true` when `id` is a special control token (`is_control: true`).
    pub fn is_control_token(&self, id: u32) -> bool {
        self.special_tokens
            .get(id as usize)
            .is_some_and(|st| st.is_control)
    }

    /// Encodes `text` into Tekken token IDs.
    ///
    /// - When `add_special_tokens == true`, splits input on known non-placeholder special/control
    ///   token strings (longest match first) and emits their exact special IDs directly, running
    ///   regex + priority-rank BPE on all intervening plain-text segments.
    /// - When `add_special_tokens == false`, encodes the entire string via regex + priority-rank
    ///   BPE without splitting on special tokens.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if !add_special_tokens {
            self.encode_plain_segment(text, &mut out)?;
            return Ok(out);
        }

        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut seg_start = 0usize;
        while pos < bytes.len() {
            let bucket = &self.special_by_first_byte[bytes[pos] as usize];
            let mut matched: Option<(usize, u32)> = None;
            if !bucket.is_empty() && text.is_char_boundary(pos) {
                let tail = &text[pos..];
                for (tok_str, tok_id) in bucket {
                    if tail.starts_with(tok_str.as_str()) {
                        matched = Some((tok_str.len(), *tok_id));
                        break;
                    }
                }
            }
            if let Some((mlen, tok_id)) = matched {
                if pos > seg_start {
                    self.encode_plain_segment(&text[seg_start..pos], &mut out)?;
                }
                out.push(tok_id);
                pos += mlen;
                seg_start = pos;
            } else {
                pos += 1;
            }
        }
        if seg_start < text.len() {
            self.encode_plain_segment(&text[seg_start..], &mut out)?;
        }
        Ok(out)
    }

    fn encode_plain_segment(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for mat_res in self.pattern.find_iter(text) {
            let mat = mat_res.map_err(|e| anyhow::anyhow!("tekken regex match failed: {e}"))?;
            self.encode_piece(mat.as_str().as_bytes(), out);
        }
        Ok(())
    }

    fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let special_off = self.num_special_tokens as u32;
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank + special_off);
            return;
        }
        if piece.len() == 1 {
            out.push(self.unk_token_id);
            return;
        }

        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let rank = if i + 1 < piece.len() {
                self.encoder
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, rank));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let limit = parts.len().saturating_sub(2);
            let mut min_rank = u32::MAX;
            let mut min_idx = 0usize;
            for (i, &(_, rank)) in parts.iter().enumerate().take(limit) {
                if rank < min_rank {
                    min_rank = rank;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            parts[min_idx].1 = self.pair_rank(piece, &parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = self.pair_rank(piece, &parts, min_idx - 1);
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            let id = self
                .encoder
                .get(slice)
                .map_or(self.unk_token_id, |&rank| rank + special_off);
            out.push(id);
        }
    }

    #[inline]
    fn pair_rank(&self, piece: &[u8], parts: &[(usize, u32)], idx: usize) -> u32 {
        if idx + 2 < parts.len() {
            self.encoder
                .get(&piece[parts[idx].0..parts[idx + 2].0])
                .copied()
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    }

    /// Decodes Tekken token IDs to UTF-8 text (`String::from_utf8_lossy`).
    ///
    /// Special tokens with `is_control == false` (such as `[THINK]` and `[/THINK]`) always decode
    /// to text; control tokens (`is_control == true`) are omitted when `skip_special_tokens == true`.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut buf = Vec::with_capacity(ids.len().saturating_mul(4));
        for &id in ids {
            let idx = id as usize;
            if idx < self.num_special_tokens {
                if let Some(st) = self.special_tokens.get(idx)
                    && (!skip_special_tokens || !st.is_control)
                {
                    buf.extend_from_slice(st.token_str.as_bytes());
                }
            } else if let Some(bytes) = self.decoder_bytes.get(idx - self.num_special_tokens) {
                buf.extend_from_slice(bytes);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// Returns the display string for `id`, or `None` if `id >= vocab_size`.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        let idx = id as usize;
        if idx < self.num_special_tokens {
            self.special_tokens.get(idx).map(|st| st.token_str.clone())
        } else {
            self.decoder_bytes
                .get(idx - self.num_special_tokens)
                .map(|b| String::from_utf8_lossy(b).into_owned())
        }
    }

    /// Resolves an exact special token or raw UTF-8 vocabulary piece to its Tekken token ID.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some((idx, _)) = self
            .special_tokens
            .iter()
            .enumerate()
            .find(|(_, st)| st.token_str == token)
        {
            return Some(idx as u32);
        }
        self.encoder
            .get(token.as_bytes())
            .map(|&rank| rank + self.num_special_tokens as u32)
    }

    /// Decodes a single token ID into `(label, raw_bytes)`:
    /// - Control special tokens (`is_control == true`) return `(token_str, None)`.
    /// - Non-control special tokens (`is_control == false`, e.g. `[THINK]`/`[/THINK]`) return
    ///   `(token_str, Some(token_str.into_bytes()))`.
    /// - Regular BPE tokens return `(from_utf8_lossy(raw), Some(raw))`.
    pub fn decode_token_with_raw_bytes(&self, id: u32) -> (String, Option<Vec<u8>>) {
        let idx = id as usize;
        if idx < self.num_special_tokens {
            return match self.special_tokens.get(idx) {
                Some(st) if st.is_control => (st.token_str.clone(), None),
                Some(st) => (st.token_str.clone(), Some(st.token_str.as_bytes().to_vec())),
                None => (String::new(), None),
            };
        }
        match self.decoder_bytes.get(idx - self.num_special_tokens) {
            Some(bytes) => (
                String::from_utf8_lossy(bytes).into_owned(),
                Some(bytes.clone()),
            ),
            None => (String::new(), None),
        }
    }

    /// Builds raw per-token byte entries suitable for `llguidance::toktrie::TokTrie`.
    /// Control tokens are prefixed with `special_marker` (`TokTrie::SPECIAL_TOKEN_MARKER`).
    pub fn to_toktrie_bytes(&self, special_marker: u8) -> Vec<Vec<u8>> {
        let mut words = Vec::with_capacity(self.vocab_size);
        for st in &self.special_tokens {
            if st.is_control {
                let mut marked = Vec::with_capacity(st.token_str.len() + 1);
                marked.push(special_marker);
                marked.extend_from_slice(st.token_str.as_bytes());
                words.push(marked);
            } else {
                words.push(st.token_str.as_bytes().to_vec());
            }
        }
        for raw in &self.decoder_bytes {
            if raw.len() > 1 && raw.first().copied() == Some(special_marker) {
                words.push(Vec::new());
            } else {
                words.push(raw.clone());
            }
        }
        words
    }
}

/// Unified tokenizer supporting both HuggingFace `tokenizer.json` and Mistral `tekken.json`.
#[derive(Clone)]
pub enum OnecatTokenizer {
    HuggingFace(Arc<tokenizers::Tokenizer>),
    Tekken(Arc<TekkenTokenizer>),
}

impl OnecatTokenizer {
    pub fn from_hf(tokenizer: tokenizers::Tokenizer) -> Self {
        Self::HuggingFace(Arc::new(tokenizer))
    }

    pub fn from_hf_arc(tokenizer: Arc<tokenizers::Tokenizer>) -> Self {
        Self::HuggingFace(tokenizer)
    }

    pub fn from_tekken(tokenizer: TekkenTokenizer) -> Self {
        Self::Tekken(Arc::new(tokenizer))
    }

    pub fn from_tekken_arc(tokenizer: Arc<TekkenTokenizer>) -> Self {
        Self::Tekken(tokenizer)
    }

    /// Loads either `tekken.json` or a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: &Path) -> Result<Self> {
        if path.file_name().and_then(|n| n.to_str()) == Some("tekken.json") {
            return Ok(Self::from_tekken(TekkenTokenizer::from_file(path)?));
        }
        let hf = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("failed to load {}: {e}", path.display()))?;
        Ok(Self::from_hf(hf))
    }

    /// Resolves and loads `tokenizer.json` (preferred) or `tekken.json` from `model_path` or `pack_dir`.
    pub fn from_model_dirs(model_path: &Path, pack_dir: &Path) -> Result<Self> {
        let candidates = [
            model_path.join("tokenizer.json"),
            pack_dir.join("tokenizer.json"),
            model_path.join("tekken.json"),
            pack_dir.join("tekken.json"),
        ];
        if let Some(path) = candidates.into_iter().find(|p| p.is_file()) {
            return Self::from_file(&path);
        }
        bail!(
            "no tokenizer.json or tekken.json found in {} or {}",
            model_path.display(),
            pack_dir.display()
        )
    }

    pub fn is_tekken(&self) -> bool {
        matches!(self, Self::Tekken(_))
    }

    pub fn as_tekken(&self) -> Option<&TekkenTokenizer> {
        match self {
            Self::Tekken(t) => Some(t),
            Self::HuggingFace(_) => None,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::HuggingFace(t) => t.get_vocab_size(true),
            Self::Tekken(t) => t.vocab_size(),
        }
    }

    /// Encodes `text` using explicit `add_special_tokens` semantics.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self {
            Self::HuggingFace(t) => {
                let enc = t
                    .encode(text, add_special_tokens)
                    .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
                Ok(enc.get_ids().to_vec())
            }
            Self::Tekken(t) => t.encode(text, add_special_tokens),
        }
    }

    /// Encodes a pre-rendered chat or completion prompt, recognizing embedded special/control
    /// tags (`<s>`, `[INST]`, `<|im_start|>`, etc.) without auto-prepending duplicate BOS tokens.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::HuggingFace(t) => {
                let enc = t
                    .encode(text, false)
                    .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
                Ok(enc.get_ids().to_vec())
            }
            Self::Tekken(t) => t.encode(text, true),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match self {
            Self::HuggingFace(t) => t
                .decode(ids, skip_special_tokens)
                .map_err(|e| anyhow::anyhow!("tokenizer decode failed: {e}")),
            Self::Tekken(t) => Ok(t.decode(ids, skip_special_tokens)),
        }
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match self {
            Self::HuggingFace(t) => t.id_to_token(id),
            Self::Tekken(t) => t.id_to_token(id),
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(t) => t.token_to_id(token),
            Self::Tekken(t) => t.token_to_id(token),
        }
    }
}

/// Minimal detokenization trait satisfied by [`OnecatTokenizer`], [`TekkenTokenizer`],
/// and `tokenizers::Tokenizer`.
pub trait TokenizerDecode: Send + Sync {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String>;
    fn id_to_token_str(&self, id: u32) -> Option<String>;
    fn decode_token_raw(&self, _id: u32) -> Option<(String, Option<Vec<u8>>)> {
        None
    }
}

impl TokenizerDecode for TekkenTokenizer {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        Ok(self.decode(ids, skip_special_tokens))
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        self.id_to_token(id)
    }

    fn decode_token_raw(&self, id: u32) -> Option<(String, Option<Vec<u8>>)> {
        Some(self.decode_token_with_raw_bytes(id))
    }
}

impl TokenizerDecode for tokenizers::Tokenizer {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.decode(ids, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("tokenizer decode failed: {e}"))
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        self.id_to_token(id)
    }
}

impl TokenizerDecode for OnecatTokenizer {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.decode(ids, skip_special_tokens)
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        self.id_to_token(id)
    }

    fn decode_token_raw(&self, id: u32) -> Option<(String, Option<Vec<u8>>)> {
        match self {
            Self::Tekken(t) => Some(t.decode_token_with_raw_bytes(id)),
            Self::HuggingFace(_) => None,
        }
    }
}

impl<T: TokenizerDecode + ?Sized> TokenizerDecode for Arc<T> {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        (**self).decode_ids(ids, skip_special_tokens)
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        (**self).id_to_token_str(id)
    }

    fn decode_token_raw(&self, id: u32) -> Option<(String, Option<Vec<u8>>)> {
        (**self).decode_token_raw(id)
    }
}

#[cfg(test)]
#[path = "tokenizer_tests.rs"]
mod tests;
