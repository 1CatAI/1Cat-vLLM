// onecat-loc-exempt: Cohesive UnifiedRadixCache tree topology, pin/split, and FlashStates Unit Eviction
// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-Rust SGLang-style UnifiedRadixCache with FlashStates Unit Eviction.
//
// Safe, arena-backed compressed RadixTree unifying KV block topology and state-anchor liveness:
// - Block-aligned text (`PrefixToken::Text`) and multimodal (`PrefixToken::ImageHash`) keys
// - LoRA adapter namespace isolation via `root_prefix_seed(lora_adapter_hash)`
// - Arbitrary compressed-edge node splitting preserving active `NodeId` handles & state counts
// - Root-to-leaf reference pinning (`lock_ref`) + Orphan-First Leaf-LRU eviction
// - SGLang FlashStates Unit Eviction (PR #50951): detaching an evicted state checkpoint
//   immediately reclaims its exclusive trailing unpinned KV blocks back to the physical block pool
// - O(matched_blocks) read-only `match_prefix_len` for SGLang LPM scheduler admission
// - Shared-prefix split boundary detection for sparse recurrent-state checkpointing

use std::collections::{BTreeSet, HashMap, HashSet};

#[cfg(test)]
#[path = "unified_radix_tests.rs"]
mod tests;

/// Arena index for a node inside [`UnifiedRadixCache`]. `0` is always the sentinel root.
pub type NodeId = usize;
pub(crate) const ROOT_ID: NodeId = 0;

/// FNV-1a 64-bit seed used as the root parent hash for chained prefix block keys.
pub const PREFIX_HASH_SEED: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;
const DOMAIN_TEXT: u8 = 0x01;
const DOMAIN_IMAGE: u8 = 0x02;
const DOMAIN_LORA: u8 = 0x03;

/// Eviction rank for unpinned leaves in `evictable_leaves`:
/// - `0`: Orphan KV leaf on a stateful/hybrid model (`state_count == 0`, cannot be matched anymore).
/// - `1`: Live leaf (pure-attention model or carries `>= 1` live state checkpoint).
const EVICT_RANK_ORPHAN: u8 = 0;
const EVICT_RANK_LIVE: u8 = 1;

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
///   chained block hash lives in an isolated `UnifiedRadixCache` namespace.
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

/// Result of pinning a matched prefix inside [`UnifiedRadixCache`].
#[derive(Debug, Clone, Default)]
pub struct RadixMatch {
    pub blocks: Vec<i32>,
    pub last_node: Option<NodeId>,
    pub last_hash: Option<u64>,
}

/// Cumulative FlashStates Unit Eviction & Orphan-First KV reclaim counters for [`UnifiedRadixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitEvictionStats {
    pub unit_evictions: u64,
    pub unit_kv_blocks_reclaimed: u64,
    pub orphan_kv_blocks_reclaimed: u64,
}

/// Physical KV blocks and chained hashes evicted by [`UnifiedRadixCache::evict_blocks`] or
/// FlashStates Unit Eviction ([`UnifiedRadixCache::detach_state_anchor_and_reclaim_unit`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvictedBlocks {
    pub block_ids: Vec<i32>,
    pub hashes: Vec<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct RadixNode {
    pub(crate) keys: Vec<u64>,
    pub(crate) blocks: Vec<i32>,
    pub(crate) parent: Option<NodeId>,
    pub(crate) children: HashMap<u64, NodeId>,
    /// Root-to-leaf pin count: if any descendant has `lock_ref > 0`, this node also has
    /// `lock_ref > 0`.
    pub(crate) lock_ref: u32,
    pub(crate) last_access_tick: u64,
    pub(crate) hit_count: u64,
    /// Number of keys in `self.keys` currently anchored to a live hybrid/SWA state checkpoint.
    pub(crate) state_count: u32,
}

/// Pure-Rust compressed UnifiedRadixCache for paged KV block prefix sharing, state-anchor
/// liveness tracking, FlashStates Unit Eviction, and Orphan-First Leaf-LRU eviction.
#[derive(Debug)]
pub struct UnifiedRadixCache {
    pub(crate) nodes: Vec<Option<RadixNode>>,
    pub(crate) free_ids: Vec<NodeId>,
    pub(crate) hash_to_node: HashMap<u64, NodeId>,
    /// Exact set of evictable zero-ref leaf nodes ordered by `(evict_rank, last_access_tick, node_id)`.
    /// When `requires_state_component` is enabled, orphan leaves (`state_count == 0`, rank 0)
    /// are ALWAYS evicted strictly before live state-anchored leaves (rank 1).
    pub(crate) evictable_leaves: BTreeSet<(u8, u64, NodeId)>,
    /// Block hashes that currently hold a live hybrid/SWA state checkpoint in `HybridPrefixCache`.
    pub(crate) state_anchors: HashSet<u64>,
    /// When `true` (hybrid GDN / SWA models), unanchored leaves are classified as orphans and
    /// detaching a state checkpoint immediately triggers FlashStates Unit Eviction.
    pub(crate) requires_state_component: bool,
    pub(crate) total_blocks: usize,
    pub(crate) evictable_blocks: usize,
    pub(crate) live_nodes: usize,
    pub(crate) tick: u64,
    pub(crate) unit_evictions: u64,
    pub(crate) unit_kv_blocks_reclaimed: u64,
    pub(crate) orphan_kv_blocks_reclaimed: u64,
}

/// Backwards-compatible alias for [`UnifiedRadixCache`].
pub type RadixCache = UnifiedRadixCache;

impl Default for UnifiedRadixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedRadixCache {
    pub fn new() -> Self {
        let root = RadixNode {
            keys: Vec::new(),
            blocks: Vec::new(),
            parent: None,
            children: HashMap::new(),
            lock_ref: 0,
            last_access_tick: 0,
            hit_count: 0,
            state_count: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            hash_to_node: HashMap::new(),
            evictable_leaves: BTreeSet::new(),
            state_anchors: HashSet::new(),
            requires_state_component: false,
            total_blocks: 0,
            evictable_blocks: 0,
            live_nodes: 0,
            tick: 0,
            unit_evictions: 0,
            unit_kv_blocks_reclaimed: 0,
            orphan_kv_blocks_reclaimed: 0,
        }
    }

    /// Enables or disables stateful/hybrid component coupling (FlashStates Unit Eviction +
    /// Orphan-First KV eviction). Pure-attention models keep this `false` for zero overhead.
    pub fn set_requires_state_component(&mut self, required: bool) {
        if self.requires_state_component == required {
            return;
        }
        self.requires_state_component = required;
        self.evictable_leaves.clear();
        for (nid, slot) in self.nodes.iter().enumerate() {
            if nid == ROOT_ID {
                continue;
            }
            if let Some(node) = slot
                && node.lock_ref == 0
                && node.children.is_empty()
            {
                let rank = self.leaf_evict_rank(node);
                self.evictable_leaves
                    .insert((rank, node.last_access_tick, nid));
            }
        }
    }

    #[inline]
    pub fn requires_state_component(&self) -> bool {
        self.requires_state_component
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
    pub fn state_anchor_count(&self) -> usize {
        self.state_anchors.len()
    }

    #[inline]
    pub fn unit_evictions(&self) -> u64 {
        self.unit_evictions
    }

    #[inline]
    pub fn unit_kv_blocks_reclaimed(&self) -> u64 {
        self.unit_kv_blocks_reclaimed
    }

    #[inline]
    pub fn orphan_kv_blocks_reclaimed(&self) -> u64 {
        self.orphan_kv_blocks_reclaimed
    }

    #[inline]
    pub fn unit_eviction_stats(&self) -> UnitEvictionStats {
        UnitEvictionStats {
            unit_evictions: self.unit_evictions,
            unit_kv_blocks_reclaimed: self.unit_kv_blocks_reclaimed,
            orphan_kv_blocks_reclaimed: self.orphan_kv_blocks_reclaimed,
        }
    }

    #[inline]
    pub fn contains_hash(&self, block_hash: u64) -> bool {
        self.hash_to_node.contains_key(&block_hash)
    }

    #[inline]
    pub fn has_state_anchor(&self, block_hash: u64) -> bool {
        self.state_anchors.contains(&block_hash)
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

    #[inline]
    pub(crate) fn leaf_evict_rank(&self, node: &RadixNode) -> u8 {
        if self.requires_state_component && node.state_count == 0 {
            EVICT_RANK_ORPHAN
        } else {
            EVICT_RANK_LIVE
        }
    }

    /// Registers `block_hash` as carrying a live hybrid/SWA state checkpoint on its resident
    /// `RadixNode`, promoting an unpinned orphan leaf back to live eviction rank.
    pub fn attach_state_anchor(&mut self, block_hash: u64) -> bool {
        let Some(&nid) = self.hash_to_node.get(&block_hash) else {
            return false;
        };
        if !self.state_anchors.insert(block_hash) {
            return true;
        }
        let requires = self.requires_state_component;
        if let Some(node) = self.node_mut(nid) {
            let eligible = node.lock_ref == 0 && node.children.is_empty();
            let old_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            let tick = node.last_access_tick;
            node.state_count = node.state_count.saturating_add(1);
            let new_rank = EVICT_RANK_LIVE;
            if eligible && old_rank != new_rank {
                self.evictable_leaves.remove(&(old_rank, tick, nid));
                self.evictable_leaves.insert((new_rank, tick, nid));
            }
        }
        true
    }

    /// Detaches a state checkpoint at `block_hash` and executes SGLang FlashStates **Unit Eviction**:
    /// - When `requires_state_component` is active and the anchor sits on an unpinned leaf,
    ///   immediately reclaims all exclusive trailing KV blocks back to the nearest surviving
    ///   live state anchor, branch junction, or pinned ancestor (walking up empty orphan parents).
    /// - When the node is still pinned or has live children, leaves shared KV blocks intact and
    ///   demotes the node's `state_count` so it becomes an Orphan-First (rank 0) eviction target
    ///   if it later turns into an unpinned leaf.
    pub fn detach_state_anchor_and_reclaim_unit(&mut self, block_hash: u64) -> EvictedBlocks {
        if !self.state_anchors.remove(&block_hash) {
            return EvictedBlocks::default();
        }
        let Some(&nid) = self.hash_to_node.get(&block_hash) else {
            return EvictedBlocks::default();
        };

        let requires = self.requires_state_component;
        let is_unpinned_leaf = if let Some(node) = self.node_mut(nid) {
            let eligible = node.lock_ref == 0 && node.children.is_empty();
            let old_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            let tick = node.last_access_tick;
            node.state_count = node.state_count.saturating_sub(1);
            let new_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            if eligible && old_rank != new_rank {
                self.evictable_leaves.remove(&(old_rank, tick, nid));
                self.evictable_leaves.insert((new_rank, tick, nid));
            }
            eligible
        } else {
            return EvictedBlocks::default();
        };

        if !requires || !is_unpinned_leaf {
            return EvictedBlocks::default();
        }

        let mut evicted = EvictedBlocks::default();
        let mut cur = Some(nid);
        while let Some(cid) = cur {
            if cid == ROOT_ID {
                break;
            }
            let Some((eligible, state_count, tick)) = self.node(cid).map(|n| {
                (
                    n.lock_ref == 0 && n.children.is_empty(),
                    n.state_count,
                    n.last_access_tick,
                )
            }) else {
                break;
            };
            if !eligible {
                break;
            }
            if state_count > 0 {
                // Trim only exclusive trailing unanchored KV blocks past the deepest surviving
                // state checkpoint residing in this same compressed node.
                let mut popped = 0usize;
                if let Some(node) = self.nodes.get_mut(cid).and_then(Option::as_mut) {
                    while node
                        .keys
                        .last()
                        .is_some_and(|k| !self.state_anchors.contains(k))
                    {
                        if let (Some(k), Some(bid)) = (node.keys.pop(), node.blocks.pop()) {
                            self.hash_to_node.remove(&k);
                            evicted.hashes.push(k);
                            evicted.block_ids.push(bid);
                            popped += 1;
                        } else {
                            break;
                        }
                    }
                }
                self.total_blocks -= popped;
                self.evictable_blocks -= popped;
                break;
            }

            // Entire unpinned orphan leaf (`state_count == 0`): remove it atomically and walk up.
            self.evictable_leaves
                .remove(&(EVICT_RANK_ORPHAN, tick, cid));
            let Some(node) = self.nodes.get_mut(cid).and_then(Option::take) else {
                break;
            };
            self.free_ids.push(cid);
            self.live_nodes -= 1;

            let leaf_len = node.blocks.len();
            let first_key = node.keys.first().copied();
            let parent_id = node.parent;
            for (&k, &bid) in node.keys.iter().rev().zip(node.blocks.iter().rev()) {
                self.hash_to_node.remove(&k);
                evicted.hashes.push(k);
                evicted.block_ids.push(bid);
            }
            self.total_blocks -= leaf_len;
            self.evictable_blocks -= leaf_len;

            cur = None;
            if let (Some(pid), Some(fk)) = (parent_id, first_key) {
                let promote_parent = self.node_mut(pid).and_then(|p| {
                    p.children.remove(&fk);
                    if pid != ROOT_ID && p.lock_ref == 0 && p.children.is_empty() {
                        let prank = if requires && p.state_count == 0 {
                            EVICT_RANK_ORPHAN
                        } else {
                            EVICT_RANK_LIVE
                        };
                        Some((prank, p.last_access_tick))
                    } else {
                        None
                    }
                });
                if let Some((prank, ptick)) = promote_parent {
                    self.evictable_leaves.insert((prank, ptick, pid));
                    cur = Some(pid);
                }
            }
        }

        if !evicted.block_ids.is_empty() {
            self.unit_evictions = self.unit_evictions.saturating_add(1);
            self.unit_kv_blocks_reclaimed = self
                .unit_kv_blocks_reclaimed
                .saturating_add(evicted.block_ids.len() as u64);
        }
        evicted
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

    /// Matches up to `max_blocks` keys, splits any partial edge, bumps LRU ticks, and pins
    /// every node along `root -> last_node`.
    pub fn match_and_pin(&mut self, keys: &[u64], max_blocks: usize) -> RadixMatch {
        let limit = keys.len().min(max_blocks);
        if limit == 0 {
            return RadixMatch::default();
        }
        let tick = self.next_tick();
        let mut cur = ROOT_ID;
        let mut matched = 0usize;
        let mut blocks = Vec::new();
        let mut last_hash = None;

        while matched < limit {
            let Some(&child_id) = self.node(cur).and_then(|n| n.children.get(&keys[matched]))
            else {
                break;
            };
            let rem = limit - matched;
            let Some((common, child_len)) = self.node(child_id).map(|c| {
                (
                    common_prefix_len(&c.keys, &keys[matched..matched + rem]),
                    c.keys.len(),
                )
            }) else {
                break;
            };
            if common == 0 {
                break;
            }
            let target_id = if common < child_len {
                self.split_node(child_id, common).unwrap_or(child_id)
            } else {
                child_id
            };
            self.touch_node(target_id, tick);
            if let Some(node) = self.node_mut(target_id) {
                node.hit_count += 1;
                blocks.extend_from_slice(&node.blocks);
                last_hash = node.keys.last().copied();
            }
            matched += common;
            cur = target_id;
        }

        if cur != ROOT_ID {
            self.inc_lock_ref(cur);
            RadixMatch {
                blocks,
                last_node: Some(cur),
                last_hash,
            }
        } else {
            RadixMatch::default()
        }
    }

    /// Inserts `new_keys` + `new_blocks` extending from `start_node` (or root if `None`).
    /// When `lock_for_caller` is `true`, atomically transfers caller's pin from `start_node`
    /// to the resulting end node. Returns `(end_node, adopted_mask)`.
    pub fn insert_from(
        &mut self,
        start_node: Option<NodeId>,
        new_keys: &[u64],
        new_blocks: &[i32],
        lock_for_caller: bool,
    ) -> (Option<NodeId>, Vec<bool>) {
        let (end_node, adopted, _) =
            self.insert_from_canonical(start_node, new_keys, new_blocks, lock_for_caller);
        (end_node, adopted)
    }

    /// Like [`Self::insert_from`], and also returns `canonical_blocks` (one physical block ID per
    /// entry in `new_keys`): adopted entries keep their newly inserted block ID, while already
    /// resident prefix entries return the existing canonical physical block ID stored in the tree.
    pub fn insert_from_canonical(
        &mut self,
        start_node: Option<NodeId>,
        new_keys: &[u64],
        new_blocks: &[i32],
        lock_for_caller: bool,
    ) -> (Option<NodeId>, Vec<bool>, Vec<i32>) {
        debug_assert_eq!(new_keys.len(), new_blocks.len());
        let n = new_keys.len();
        if n == 0 {
            return (start_node, Vec::new(), Vec::new());
        }

        let orig = start_node.unwrap_or(ROOT_ID);
        let mut cur = orig;
        let mut pos = 0usize;
        let mut adopted = vec![false; n];
        let mut canonical = new_blocks.to_vec();
        let tick = self.next_tick();

        while pos < n {
            if let Some(&child_id) = self.node(cur).and_then(|n| n.children.get(&new_keys[pos])) {
                let Some((common, child_len)) = self
                    .node(child_id)
                    .map(|c| (common_prefix_len(&c.keys, &new_keys[pos..]), c.keys.len()))
                else {
                    break;
                };
                let target_id = if common < child_len {
                    self.split_node(child_id, common).unwrap_or(child_id)
                } else {
                    child_id
                };
                self.touch_node(target_id, tick);
                if let Some(node) = self.node_mut(target_id) {
                    node.hit_count += 1;
                    canonical[pos..pos + common].copy_from_slice(&node.blocks[..common]);
                }
                cur = target_id;
                pos += common;
            } else {
                let can_extend = cur != ROOT_ID
                    && cur == orig
                    && lock_for_caller
                    && self
                        .node(cur)
                        .is_some_and(|n| n.children.is_empty() && n.lock_ref == 1);
                let added = n - pos;
                if can_extend {
                    if let Some(node) = self.node_mut(cur) {
                        node.keys.extend_from_slice(&new_keys[pos..]);
                        node.blocks.extend_from_slice(&new_blocks[pos..]);
                        node.last_access_tick = tick;
                    }
                    for &k in &new_keys[pos..] {
                        self.hash_to_node.insert(k, cur);
                    }
                    self.total_blocks += added;
                    adopted[pos..n].fill(true);
                    break;
                }

                if cur != ROOT_ID {
                    let remove_entry = self.node(cur).and_then(|cur_node| {
                        (cur_node.lock_ref == 0 && cur_node.children.is_empty())
                            .then_some((self.leaf_evict_rank(cur_node), cur_node.last_access_tick))
                    });
                    if let Some((old_rank, old_tick)) = remove_entry {
                        self.evictable_leaves.remove(&(old_rank, old_tick, cur));
                    }
                }
                let leaf_id = self.alloc_node(RadixNode {
                    keys: new_keys[pos..].to_vec(),
                    blocks: new_blocks[pos..].to_vec(),
                    parent: Some(cur),
                    children: HashMap::new(),
                    lock_ref: 0,
                    last_access_tick: tick,
                    hit_count: 1,
                    state_count: 0,
                });
                if let Some(cur_node) = self.node_mut(cur) {
                    cur_node.children.insert(new_keys[pos], leaf_id);
                }
                for &k in &new_keys[pos..] {
                    self.hash_to_node.insert(k, leaf_id);
                }
                self.total_blocks += added;
                self.evictable_blocks += added;
                let leaf_rank = if self.requires_state_component {
                    EVICT_RANK_ORPHAN
                } else {
                    EVICT_RANK_LIVE
                };
                self.evictable_leaves.insert((leaf_rank, tick, leaf_id));
                adopted[pos..n].fill(true);
                cur = leaf_id;
                break;
            }
        }

        if lock_for_caller && cur != orig {
            if cur != ROOT_ID {
                self.inc_lock_ref(cur);
            }
            if orig != ROOT_ID {
                self.dec_lock_ref(orig);
            }
        }
        (
            if cur == ROOT_ID { None } else { Some(cur) },
            adopted,
            canonical,
        )
    }

    pub fn inc_lock_ref(&mut self, leaf_id: NodeId) {
        let requires = self.requires_state_component;
        let mut cur = leaf_id;
        while cur != ROOT_ID {
            let Some((was_zero, old_rank, old_tick, was_leaf, n_blocks, parent)) =
                self.node_mut(cur).map(|node| {
                    let rank = if requires && node.state_count == 0 {
                        EVICT_RANK_ORPHAN
                    } else {
                        EVICT_RANK_LIVE
                    };
                    let out = (
                        node.lock_ref == 0,
                        rank,
                        node.last_access_tick,
                        node.children.is_empty(),
                        node.blocks.len(),
                        node.parent,
                    );
                    node.lock_ref += 1;
                    out
                })
            else {
                break;
            };
            if was_zero {
                self.evictable_blocks -= n_blocks;
                if was_leaf {
                    self.evictable_leaves.remove(&(old_rank, old_tick, cur));
                }
            }
            cur = parent.unwrap_or(ROOT_ID);
        }
    }

    pub fn dec_lock_ref(&mut self, leaf_id: NodeId) {
        let requires = self.requires_state_component;
        let tick = self.next_tick();
        let mut cur = leaf_id;
        while cur != ROOT_ID {
            let Some((became_zero, rank, is_leaf, n_blocks, parent)) =
                self.node_mut(cur).map(|node| {
                    debug_assert!(node.lock_ref > 0, "dec_lock_ref underflow on node {cur}");
                    node.lock_ref = node.lock_ref.saturating_sub(1);
                    node.last_access_tick = tick;
                    let rank = if requires && node.state_count == 0 {
                        EVICT_RANK_ORPHAN
                    } else {
                        EVICT_RANK_LIVE
                    };
                    (
                        node.lock_ref == 0,
                        rank,
                        node.children.is_empty(),
                        node.blocks.len(),
                        node.parent,
                    )
                })
            else {
                break;
            };
            if became_zero {
                self.evictable_blocks += n_blocks;
                if is_leaf {
                    self.evictable_leaves.insert((rank, tick, cur));
                }
            }
            cur = parent.unwrap_or(ROOT_ID);
        }
    }

    /// Evicts up to `num_blocks` physical KV blocks strictly **leaf-first** in
    /// `(Orphan-First, LRU)` order.
    pub fn evict_blocks(&mut self, num_blocks: usize) -> EvictedBlocks {
        let requires = self.requires_state_component;
        let mut block_ids = Vec::with_capacity(num_blocks);
        let mut hashes = Vec::with_capacity(num_blocks);
        let mut remaining = num_blocks;

        while remaining > 0 {
            let Some(&(rank, tick, leaf_id)) = self.evictable_leaves.first() else {
                break;
            };
            self.evictable_leaves.remove(&(rank, tick, leaf_id));

            let Some(leaf_len) = self.node(leaf_id).map(|n| n.blocks.len()) else {
                continue;
            };
            if leaf_len <= remaining {
                let Some(node) = self.nodes.get_mut(leaf_id).and_then(Option::take) else {
                    continue;
                };
                self.free_ids.push(leaf_id);
                self.live_nodes -= 1;

                let first_key = node.keys.first().copied();
                let parent_id = node.parent;
                for (&k, &bid) in node.keys.iter().rev().zip(node.blocks.iter().rev()) {
                    self.hash_to_node.remove(&k);
                    self.state_anchors.remove(&k);
                    hashes.push(k);
                    block_ids.push(bid);
                }
                self.total_blocks -= leaf_len;
                self.evictable_blocks -= leaf_len;
                if rank == EVICT_RANK_ORPHAN {
                    self.orphan_kv_blocks_reclaimed = self
                        .orphan_kv_blocks_reclaimed
                        .saturating_add(leaf_len as u64);
                }
                remaining -= leaf_len;

                if let (Some(parent_id), Some(first_key)) = (parent_id, first_key) {
                    let promote_parent = self.node_mut(parent_id).and_then(|p| {
                        p.children.remove(&first_key);
                        if parent_id != ROOT_ID && p.lock_ref == 0 && p.children.is_empty() {
                            let prank = if requires && p.state_count == 0 {
                                EVICT_RANK_ORPHAN
                            } else {
                                EVICT_RANK_LIVE
                            };
                            Some((prank, p.last_access_tick))
                        } else {
                            None
                        }
                    });
                    if let Some((prank, ptick)) = promote_parent {
                        self.evictable_leaves.insert((prank, ptick, parent_id));
                    }
                }
            } else {
                let mut new_rank = rank;
                if let Some(node) = self.nodes.get_mut(leaf_id).and_then(Option::as_mut) {
                    for _ in 0..remaining {
                        if let (Some(k), Some(bid)) = (node.keys.pop(), node.blocks.pop()) {
                            self.hash_to_node.remove(&k);
                            if self.state_anchors.remove(&k) {
                                node.state_count = node.state_count.saturating_sub(1);
                            }
                            hashes.push(k);
                            block_ids.push(bid);
                        }
                    }
                    new_rank = if requires && node.state_count == 0 {
                        EVICT_RANK_ORPHAN
                    } else {
                        EVICT_RANK_LIVE
                    };
                }
                self.total_blocks -= remaining;
                self.evictable_blocks -= remaining;
                if rank == EVICT_RANK_ORPHAN {
                    self.orphan_kv_blocks_reclaimed = self
                        .orphan_kv_blocks_reclaimed
                        .saturating_add(remaining as u64);
                }
                remaining = 0;
                self.evictable_leaves.insert((new_rank, tick, leaf_id));
            }
        }
        EvictedBlocks { block_ids, hashes }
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

    /// Splits compressed edge `node_id` at `split_at`, allocating a new prefix node `mid_id`
    /// while preserving `node_id` as the suffix so all active `radix_leaf` handles remain valid
    /// and splitting `state_count` + `evictable_leaves` rank accurately across prefix & suffix.
    fn split_node(&mut self, node_id: NodeId, split_at: usize) -> Option<NodeId> {
        debug_assert!(node_id != ROOT_ID);
        let requires = self.requires_state_component;
        let (
            parent_id,
            lock_ref,
            last_access_tick,
            hit_count,
            was_evictable_leaf,
            old_rank,
            orig_state_count,
            p_keys,
            p_blocks,
            fk_p,
            fk_s,
        ) = {
            let node = self.node_mut(node_id)?;
            debug_assert!(split_at > 0 && split_at < node.keys.len());
            let parent_id = node.parent?;
            let was_evictable_leaf = node.lock_ref == 0 && node.children.is_empty();
            let old_rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            let orig_state_count = node.state_count;
            let s_keys = node.keys.split_off(split_at);
            let p_keys = std::mem::replace(&mut node.keys, s_keys);
            let s_blocks = node.blocks.split_off(split_at);
            let p_blocks = std::mem::replace(&mut node.blocks, s_blocks);
            let fk_p = *p_keys.first()?;
            let fk_s = *node.keys.first()?;
            (
                parent_id,
                node.lock_ref,
                node.last_access_tick,
                node.hit_count,
                was_evictable_leaf,
                old_rank,
                orig_state_count,
                p_keys,
                p_blocks,
                fk_p,
                fk_s,
            )
        };

        let p_state_count = if orig_state_count > 0 {
            p_keys
                .iter()
                .filter(|k| self.state_anchors.contains(k))
                .count() as u32
        } else {
            0
        };
        let s_state_count = orig_state_count.saturating_sub(p_state_count);

        let mut mid_children = HashMap::with_capacity(2);
        mid_children.insert(fk_s, node_id);
        let mid_id = self.alloc_node(RadixNode {
            keys: p_keys,
            blocks: p_blocks,
            parent: Some(parent_id),
            children: mid_children,
            lock_ref,
            last_access_tick,
            hit_count,
            state_count: p_state_count,
        });
        if let Some(n) = self.node_mut(node_id) {
            n.parent = Some(mid_id);
            n.state_count = s_state_count;
        }
        if was_evictable_leaf {
            let new_rank = if requires && s_state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            if new_rank != old_rank {
                self.evictable_leaves
                    .remove(&(old_rank, last_access_tick, node_id));
                self.evictable_leaves
                    .insert((new_rank, last_access_tick, node_id));
            }
        }
        if let Some(p) = self.node_mut(parent_id) {
            p.children.insert(fk_p, mid_id);
        }
        if let Some(ref mid_node) = self.nodes[mid_id] {
            for &k in &mid_node.keys {
                self.hash_to_node.insert(k, mid_id);
            }
        }
        Some(mid_id)
    }

    fn alloc_node(&mut self, node: RadixNode) -> NodeId {
        self.live_nodes += 1;
        if let Some(id) = self.free_ids.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        }
    }

    fn touch_node(&mut self, nid: NodeId, tick: u64) {
        if nid == ROOT_ID {
            return;
        }
        let requires = self.requires_state_component;
        if let Some(node) = self.nodes.get_mut(nid).and_then(Option::as_mut) {
            let eligible = node.lock_ref == 0 && node.children.is_empty();
            let rank = if requires && node.state_count == 0 {
                EVICT_RANK_ORPHAN
            } else {
                EVICT_RANK_LIVE
            };
            if eligible {
                self.evictable_leaves
                    .remove(&(rank, node.last_access_tick, nid));
            }
            node.last_access_tick = tick;
            if eligible {
                self.evictable_leaves.insert((rank, tick, nid));
            }
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    #[inline]
    pub(crate) fn node(&self, id: NodeId) -> Option<&RadixNode> {
        self.nodes.get(id).and_then(Option::as_ref)
    }

    #[inline]
    pub(crate) fn node_mut(&mut self, id: NodeId) -> Option<&mut RadixNode> {
        self.nodes.get_mut(id).and_then(Option::as_mut)
    }
}

#[inline]
fn common_prefix_len(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}
