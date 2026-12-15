// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust SGLang-style Compressed RadixAttention Prefix Tree.
//
// Safe, arena-backed compressed RadixTree supporting:
// - Block-aligned text (`PrefixToken::Text`) and multimodal (`PrefixToken::ImageHash`) keys
// - Arbitrary compressed-edge node splitting on partial prefix matches
// - Root-to-leaf reference pinning (`lock_ref`) + strict leaf-first Tree-LRU eviction
// - O(matched_blocks) read-only `match_prefix_len` for LPM scheduler admission
// - Shared-prefix split boundary detection for sparse recurrent-state checkpointing

use std::collections::{BTreeSet, HashMap};

mod ops;
#[cfg(test)]
mod tests;

/// Arena index for a node inside [`RadixCache`]. `0` is always the sentinel root.
pub type NodeId = usize;
pub(super) const ROOT_ID: NodeId = 0;

/// FNV-1a 64-bit seed used as the root parent hash for chained prefix block keys.
pub const PREFIX_HASH_SEED: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;
const DOMAIN_TEXT: u8 = 0x01;
const DOMAIN_IMAGE: u8 = 0x02;
const DOMAIN_LORA: u8 = 0x03;

/// Computes a deterministic non-zero 64-bit FNV-1a namespace hash for a LoRA adapter name.
/// Returns `0` for an empty name (base model). Non-empty names always produce a non-zero hash
/// so LoRA prefixes can never collide with the base-model namespace (`0`).
#[inline]
pub fn lora_adapter_hash(name: &str) -> u64 {
    if name.is_empty() {
        return 0;
    }
    let mut h = fnv_byte(PREFIX_HASH_SEED, DOMAIN_LORA);
    for &b in name.as_bytes() {
        h = fnv_byte(h, b);
    }
    if h == 0 { 1 } else { h }
}

/// Computes the root parent hash seed for a prefix block chain.
/// - `lora_adapter_hash == 0` (base model): returns [`PREFIX_HASH_SEED`] directly (zero overhead).
/// - `lora_adapter_hash != 0`: mixes `DOMAIN_LORA` + `lora_adapter_hash` so every downstream
///   chained block hash lives in an isolated `RadixCache` namespace.
#[inline]
pub fn root_prefix_seed(lora_adapter_hash: u64) -> u64 {
    if lora_adapter_hash == 0 {
        return PREFIX_HASH_SEED;
    }
    let mut h = fnv_byte(PREFIX_HASH_SEED, DOMAIN_LORA);
    for b in lora_adapter_hash.to_le_bytes() {
        h = fnv_byte(h, b);
    }
    h
}

/// Canonical element of a prefix sequence. Text tokens and multimodal image content hashes
/// occupy disjoint hash domains so distinct images can never collide across placeholder IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefixToken {
    Text(i32),
    ImageHash(u64),
}

/// Block-aligned canonical prefix keys (`1` chained 64-bit hash per full KV block).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixKey {
    pub block_hashes: Vec<u64>,
}

impl PrefixKey {
    pub fn from_tokens(tokens: &[i32], block_size: usize) -> Self {
        Self::from_tokens_for_lora(tokens, block_size, 0)
    }

    /// Builds block-aligned chained text hashes isolated by `lora_adapter_hash` (`0` = base model).
    pub fn from_tokens_for_lora(tokens: &[i32], block_size: usize, lora_adapter_hash: u64) -> Self {
        if block_size == 0 || tokens.len() < block_size {
            return Self::default();
        }
        let full = tokens.len() / block_size;
        let mut block_hashes = Vec::with_capacity(full);
        let mut parent = root_prefix_seed(lora_adapter_hash);
        for b in 0..full {
            parent = hash_text_block(parent, &tokens[b * block_size..(b + 1) * block_size]);
            block_hashes.push(parent);
        }
        Self { block_hashes }
    }

    pub fn from_prefix_tokens(tokens: &[PrefixToken], block_size: usize) -> Self {
        Self::from_prefix_tokens_for_lora(tokens, block_size, 0)
    }

    /// Builds block-aligned chained [`PrefixToken`] hashes isolated by `lora_adapter_hash`.
    pub fn from_prefix_tokens_for_lora(
        tokens: &[PrefixToken],
        block_size: usize,
        lora_adapter_hash: u64,
    ) -> Self {
        if block_size == 0 || tokens.len() < block_size {
            return Self::default();
        }
        let full = tokens.len() / block_size;
        let mut block_hashes = Vec::with_capacity(full);
        let mut parent = root_prefix_seed(lora_adapter_hash);
        for b in 0..full {
            parent = hash_prefix_token_block(parent, &tokens[b * block_size..(b + 1) * block_size]);
            block_hashes.push(parent);
        }
        Self { block_hashes }
    }

    /// Builds block-aligned chained hashes from text tokens overlaid with multimodal image spans
    /// `(start_token_idx, end_token_idx_exclusive, image_content_hash)`, mixing each patch's
    /// relative offset `(pos - s)` and span length `(e - s)` via [`mix_image_patch_hash`] so
    /// resized or shifted spans of the same image never collide across KV blocks.
    pub fn from_tokens_with_images(
        tokens: &[i32],
        image_spans: &[(usize, usize, u64)],
        block_size: usize,
    ) -> Self {
        Self::from_tokens_with_images_for_lora(tokens, image_spans, block_size, 0)
    }

    /// LoRA-isolated variant of [`Self::from_tokens_with_images`] (`lora_adapter_hash == 0` = base).
    pub fn from_tokens_with_images_for_lora(
        tokens: &[i32],
        image_spans: &[(usize, usize, u64)],
        block_size: usize,
        lora_adapter_hash: u64,
    ) -> Self {
        if block_size == 0 || tokens.len() < block_size {
            return Self::default();
        }
        if image_spans.is_empty() {
            return Self::from_tokens_for_lora(tokens, block_size, lora_adapter_hash);
        }
        let full = tokens.len() / block_size;
        let mut block_hashes = Vec::with_capacity(full);
        let mut parent = root_prefix_seed(lora_adapter_hash);
        for b in 0..full {
            let base = b * block_size;
            let mut h = parent;
            for off in 0..block_size {
                let pos = base + off;
                let ptok = match image_spans.iter().find(|&&(s, e, _)| pos >= s && pos < e) {
                    Some(&(s, e, img_hash)) => {
                        PrefixToken::ImageHash(mix_image_patch_hash(img_hash, e - s, pos - s))
                    }
                    None => PrefixToken::Text(tokens[pos]),
                };
                h = hash_prefix_token(h, ptok);
            }
            parent = h;
            block_hashes.push(parent);
        }
        Self { block_hashes }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        &self.block_hashes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.block_hashes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.block_hashes.is_empty()
    }
}

#[inline]
fn fnv_byte(mut h: u64, byte: u8) -> u64 {
    h ^= byte as u64;
    h.wrapping_mul(FNV_PRIME)
}

/// Mixes a multimodal image span hash with its total span length (`span_len`) and relative patch
/// offset (`patch_off`) so resized or shifted spans of the same image never collide across blocks.
#[inline]
pub fn mix_image_patch_hash(img_hash: u64, span_len: usize, patch_off: usize) -> u64 {
    let mut h = img_hash;
    for b in (span_len as u64).to_le_bytes() {
        h = fnv_byte(h, b);
    }
    for b in (patch_off as u64).to_le_bytes() {
        h = fnv_byte(h, b);
    }
    h
}

#[inline]
fn hash_prefix_token(mut h: u64, tok: PrefixToken) -> u64 {
    match tok {
        PrefixToken::Text(t) => {
            h = fnv_byte(h, DOMAIN_TEXT);
            for b in t.to_le_bytes() {
                h = fnv_byte(h, b);
            }
        }
        PrefixToken::ImageHash(img) => {
            h = fnv_byte(h, DOMAIN_IMAGE);
            for b in img.to_le_bytes() {
                h = fnv_byte(h, b);
            }
        }
    }
    h
}

#[inline]
pub fn hash_text_block(parent_hash: u64, tokens: &[i32]) -> u64 {
    tokens.iter().fold(parent_hash, |h, &t| {
        hash_prefix_token(h, PrefixToken::Text(t))
    })
}

#[inline]
pub fn hash_prefix_token_block(parent_hash: u64, tokens: &[PrefixToken]) -> u64 {
    tokens
        .iter()
        .fold(parent_hash, |h, &t| hash_prefix_token(h, t))
}

/// Streaming zero-allocation iterator yielding chained block hashes for a text prompt.
pub struct TextBlockHashIter<'a> {
    tokens: &'a [i32],
    block_size: usize,
    next_block: usize,
    total_blocks: usize,
    parent: u64,
}

impl<'a> TextBlockHashIter<'a> {
    #[inline]
    pub fn new(tokens: &'a [i32], block_size: usize, max_blocks: usize) -> Self {
        Self::new_with_lora(tokens, block_size, max_blocks, 0)
    }

    #[inline]
    pub fn new_with_lora(
        tokens: &'a [i32],
        block_size: usize,
        max_blocks: usize,
        lora_adapter_hash: u64,
    ) -> Self {
        let total_blocks = tokens
            .len()
            .checked_div(block_size)
            .map_or(0, |b| b.min(max_blocks));
        Self {
            tokens,
            block_size,
            next_block: 0,
            total_blocks,
            parent: root_prefix_seed(lora_adapter_hash),
        }
    }
}

impl Iterator for TextBlockHashIter<'_> {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<u64> {
        if self.next_block >= self.total_blocks {
            return None;
        }
        let start = self.next_block * self.block_size;
        let h = hash_text_block(self.parent, &self.tokens[start..start + self.block_size]);
        self.parent = h;
        self.next_block += 1;
        Some(h)
    }
}

/// Result of pinning a matched prefix inside [`RadixCache`].
#[derive(Debug, Clone, Default)]
pub struct RadixMatch {
    pub blocks: Vec<i32>,
    pub last_node: Option<NodeId>,
    pub last_hash: Option<u64>,
}

/// Physical KV blocks and chained hashes evicted by [`RadixCache::evict_blocks`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvictedBlocks {
    pub block_ids: Vec<i32>,
    pub hashes: Vec<u64>,
}

#[derive(Debug, Clone)]
pub(super) struct RadixNode {
    pub(super) keys: Vec<u64>,
    pub(super) blocks: Vec<i32>,
    pub(super) parent: Option<NodeId>,
    pub(super) children: HashMap<u64, NodeId>,
    /// Root-to-leaf pin count: if any descendant has `lock_ref > 0`, this node also has
    /// `lock_ref > 0`.
    pub(super) lock_ref: u32,
    pub(super) last_access_tick: u64,
    pub(super) hit_count: u64,
}

/// Pure-Rust compressed RadixTree for paged KV block prefix sharing & leaf-first Tree-LRU
/// eviction.
#[derive(Debug)]
pub struct RadixCache {
    pub(super) nodes: Vec<Option<RadixNode>>,
    pub(super) free_ids: Vec<NodeId>,
    pub(super) hash_to_node: HashMap<u64, NodeId>,
    /// Exact set of evictable zero-ref leaf nodes ordered by `(last_access_tick, node_id)`.
    pub(super) evictable_leaves: BTreeSet<(u64, NodeId)>,
    pub(super) total_blocks: usize,
    pub(super) evictable_blocks: usize,
    pub(super) live_nodes: usize,
    pub(super) tick: u64,
}

impl Default for RadixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixCache {
    pub fn new() -> Self {
        let root = RadixNode {
            keys: Vec::new(),
            blocks: Vec::new(),
            parent: None,
            children: HashMap::new(),
            lock_ref: 0,
            last_access_tick: 0,
            hit_count: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            hash_to_node: HashMap::new(),
            evictable_leaves: BTreeSet::new(),
            total_blocks: 0,
            evictable_blocks: 0,
            live_nodes: 0,
            tick: 0,
        }
    }

    #[inline]
    pub fn total_cached_blocks(&self) -> usize {
        self.total_blocks
    }

    #[inline]
    pub fn evictable_blocks(&self) -> usize {
        self.evictable_blocks
    }

    #[inline]
    pub fn live_node_count(&self) -> usize {
        self.live_nodes
    }

    #[inline]
    pub fn contains_hash(&self, block_hash: u64) -> bool {
        self.hash_to_node.contains_key(&block_hash)
    }

    #[inline]
    pub fn is_hash_unpinned(&self, block_hash: u64) -> bool {
        self.hash_to_node
            .get(&block_hash)
            .and_then(|&nid| self.node(nid))
            .is_some_and(|n| n.lock_ref == 0)
    }

    pub fn count_unpinned_hashes(&self, hashes: &[u64]) -> usize {
        hashes.iter().filter(|&&h| self.is_hash_unpinned(h)).count()
    }

    /// Fast read-only O(matched_prefix_blocks) query returning contiguous matched prefix blocks
    /// (used for SGLang LPM scheduler queue sorting).
    pub fn match_prefix_len(&self, keys: &[u64]) -> usize {
        let mut cur = ROOT_ID;
        let mut matched = 0usize;
        while matched < keys.len() {
            let Some(&child_id) = self.node(cur).and_then(|n| n.children.get(&keys[matched]))
            else {
                break;
            };
            let Some(child) = self.node(child_id) else {
                break;
            };
            let common = common_prefix_len(&child.keys, &keys[matched..]);
            matched += common;
            if common < child.keys.len() {
                break;
            }
            cur = child_id;
        }
        matched
    }

    fn walk_iter<I: Iterator<Item = u64>, F: FnMut(u64)>(&self, mut keys: I, mut on_match: F) {
        let mut cur = ROOT_ID;
        let mut pending = keys.next();
        while let Some(first_key) = pending {
            let Some(&child_id) = self.node(cur).and_then(|n| n.children.get(&first_key)) else {
                break;
            };
            let Some(child) = self.node(child_id) else {
                break;
            };
            on_match(first_key);
            let mut full_edge = true;
            for &expected in &child.keys[1..] {
                match keys.next() {
                    Some(k) if k == expected => on_match(k),
                    _ => {
                        full_edge = false;
                        break;
                    }
                }
            }
            if !full_edge {
                break;
            }
            cur = child_id;
            pending = keys.next();
        }
    }

    /// Zero-allocation streaming variant of [`Self::match_prefix_len`] stopping on first mismatch.
    pub fn match_prefix_iter<I: Iterator<Item = u64>>(&self, keys: I) -> usize {
        let mut matched = 0usize;
        self.walk_iter(keys, |_| matched += 1);
        matched
    }

    pub fn peek_matched_hashes(&self, keys: &[u64]) -> Vec<u64> {
        keys[..self.match_prefix_len(keys)].to_vec()
    }

    /// Streaming variant of [`Self::peek_matched_hashes`] stopping on first mismatch.
    pub fn peek_matched_hashes_iter<I: Iterator<Item = u64>>(&self, keys: I) -> Vec<u64> {
        let mut matched = Vec::new();
        self.walk_iter(keys, |k| matched.push(k));
        matched
    }

    /// Detects shared-prefix RadixTree split boundaries (in **block counts**) along `keys`:
    /// existing tree junctions (`children.len() >= 2` or `hit_count >= 2`) plus any partial-edge
    /// or branch divergence offset where `keys` splits away from an existing cached prefix.
    pub fn detect_split_boundaries(&self, keys: &[u64]) -> Vec<usize> {
        let mut boundaries = Vec::new();
        let mut cur = ROOT_ID;
        let mut matched = 0usize;
        while matched < keys.len() {
            let Some(&child_id) = self.node(cur).and_then(|n| n.children.get(&keys[matched]))
            else {
                if matched > 0 {
                    boundaries.push(matched);
                }
                break;
            };
            let Some(child) = self.node(child_id) else {
                break;
            };
            let common = common_prefix_len(&child.keys, &keys[matched..]);
            matched += common;
            if common < child.keys.len() {
                boundaries.push(matched);
                break;
            }
            if child.children.len() >= 2 || child.hit_count >= 2 {
                boundaries.push(matched);
            }
            cur = child_id;
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }

    /// Returns `(block_hash, lock_ref, last_access_tick, hit_count)` for every resident L1 block,
    /// ordered hottest-first (pinned blocks first, then most recent tick, refcount, and hit count).
    pub fn hot_entries(&self) -> Vec<(u64, u32, u64, u64)> {
        let mut entries = Vec::with_capacity(self.total_blocks);
        for (nid, slot) in self.nodes.iter().enumerate() {
            if nid == ROOT_ID {
                continue;
            }
            let Some(node) = slot else {
                continue;
            };
            for &h in &node.keys {
                entries.push((h, node.lock_ref, node.last_access_tick, node.hit_count));
            }
        }
        entries.sort_unstable_by(|a, b| {
            (b.1 > 0)
                .cmp(&(a.1 > 0))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        entries
    }

    /// Returns up to `max_entries` hottest `(block_hash, lock_ref, last_access_tick, hit_count)`
    /// tuples in the exact same order as [`Self::hot_entries`] without allocating or sorting all
    /// `total_blocks` entries (sorts only compressed RadixTree nodes + bounded `<= max_entries`
    /// tie-break heap on the boundary group -> O(nodes log nodes + boundary_len * log k)).
    pub fn hot_entries_top_k(&self, max_entries: usize) -> Vec<(u64, u32, u64, u64)> {
        if max_entries == 0 || self.total_blocks == 0 {
            return Vec::new();
        }
        let mut nodes: Vec<(bool, u64, u32, u64, NodeId)> = Vec::with_capacity(self.live_nodes);
        for (nid, slot) in self.nodes.iter().enumerate() {
            if nid == ROOT_ID {
                continue;
            }
            let Some(node) = slot else {
                continue;
            };
            if node.keys.is_empty() {
                continue;
            }
            nodes.push((
                node.lock_ref > 0,
                node.last_access_tick,
                node.lock_ref,
                node.hit_count,
                nid,
            ));
        }
        nodes.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
        });

        let mut out = Vec::with_capacity(max_entries.min(self.total_blocks));
        let mut idx = 0usize;
        while idx < nodes.len() && out.len() < max_entries {
            let (pinned, tick, lock_ref, hit_count, _) = nodes[idx];
            let mut end = idx + 1;
            let mut group_blocks = self.nodes[nodes[idx].4]
                .as_ref()
                .map_or(0, |n| n.keys.len());
            while end < nodes.len()
                && nodes[end].0 == pinned
                && nodes[end].1 == tick
                && nodes[end].2 == lock_ref
                && nodes[end].3 == hit_count
            {
                group_blocks += self.nodes[nodes[end].4]
                    .as_ref()
                    .map_or(0, |n| n.keys.len());
                end += 1;
            }
            let rem = max_entries - out.len();
            if group_blocks <= rem {
                let mut hashes = Vec::with_capacity(group_blocks);
                for &(_, _, _, _, nid) in &nodes[idx..end] {
                    if let Some(node) = self.node(nid) {
                        hashes.extend_from_slice(&node.keys);
                    }
                }
                hashes.sort_unstable();
                for h in hashes {
                    out.push((h, lock_ref, tick, hit_count));
                }
            } else {
                let mut heap: std::collections::BinaryHeap<u64> =
                    std::collections::BinaryHeap::with_capacity(rem + 1);
                for &(_, _, _, _, nid) in &nodes[idx..end] {
                    if let Some(node) = self.node(nid) {
                        for &h in &node.keys {
                            if heap.len() < rem {
                                heap.push(h);
                            } else if let Some(&worst) = heap.peek()
                                && h < worst
                            {
                                let _ = heap.pop();
                                heap.push(h);
                            }
                        }
                    }
                }
                let mut hashes = heap.into_vec();
                hashes.sort_unstable();
                for h in hashes {
                    out.push((h, lock_ref, tick, hit_count));
                }
            }
            idx = end;
        }
        out
    }

    /// Returns up to `max_hashes` hottest L1-resident prefix block hashes ordered by recency/refcount.
    pub fn radix_digest(&self, max_hashes: usize) -> Vec<u64> {
        if max_hashes == 0 || self.total_blocks == 0 {
            return Vec::new();
        }
        self.hot_entries_top_k(max_hashes)
            .into_iter()
            .map(|(h, _, _, _)| h)
            .collect()
    }

    #[inline]
    pub(super) fn node(&self, id: NodeId) -> Option<&RadixNode> {
        self.nodes.get(id).and_then(Option::as_ref)
    }

    #[inline]
    pub(super) fn node_mut(&mut self, id: NodeId) -> Option<&mut RadixNode> {
        self.nodes.get_mut(id).and_then(Option::as_mut)
    }
}

#[inline]
pub(super) fn common_prefix_len(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}
