// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Mutating RadixCache operations (match/pin, insert, split, leaf-first LRU).

use std::collections::HashMap;

use super::{EvictedBlocks, NodeId, ROOT_ID, RadixCache, RadixMatch, RadixNode, common_prefix_len};

impl RadixCache {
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
                    let remove_tick = self.node(cur).and_then(|cur_node| {
                        (cur_node.lock_ref == 0 && cur_node.children.is_empty())
                            .then_some(cur_node.last_access_tick)
                    });
                    if let Some(old_tick) = remove_tick {
                        self.evictable_leaves.remove(&(old_tick, cur));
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
                });
                if let Some(cur_node) = self.node_mut(cur) {
                    cur_node.children.insert(new_keys[pos], leaf_id);
                }
                for &k in &new_keys[pos..] {
                    self.hash_to_node.insert(k, leaf_id);
                }
                self.total_blocks += added;
                self.evictable_blocks += added;
                self.evictable_leaves.insert((tick, leaf_id));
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
        let mut cur = leaf_id;
        while cur != ROOT_ID {
            let Some((was_zero, old_tick, was_leaf, n_blocks, parent)) =
                self.node_mut(cur).map(|node| {
                    let out = (
                        node.lock_ref == 0,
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
                    self.evictable_leaves.remove(&(old_tick, cur));
                }
            }
            cur = parent.unwrap_or(ROOT_ID);
        }
    }

    pub fn dec_lock_ref(&mut self, leaf_id: NodeId) {
        let tick = self.next_tick();
        let mut cur = leaf_id;
        while cur != ROOT_ID {
            let Some((became_zero, is_leaf, n_blocks, parent)) = self.node_mut(cur).map(|node| {
                debug_assert!(node.lock_ref > 0, "dec_lock_ref underflow on node {cur}");
                node.lock_ref = node.lock_ref.saturating_sub(1);
                node.last_access_tick = tick;
                (
                    node.lock_ref == 0,
                    node.children.is_empty(),
                    node.blocks.len(),
                    node.parent,
                )
            }) else {
                break;
            };
            if became_zero {
                self.evictable_blocks += n_blocks;
                if is_leaf {
                    self.evictable_leaves.insert((tick, cur));
                }
            }
            cur = parent.unwrap_or(ROOT_ID);
        }
    }

    /// Evicts up to `num_blocks` physical KV blocks strictly **leaf-first** in LRU order.
    pub fn evict_blocks(&mut self, num_blocks: usize) -> EvictedBlocks {
        let mut block_ids = Vec::with_capacity(num_blocks);
        let mut hashes = Vec::with_capacity(num_blocks);
        let mut remaining = num_blocks;

        while remaining > 0 {
            let Some(&(tick, leaf_id)) = self.evictable_leaves.first() else {
                break;
            };
            self.evictable_leaves.remove(&(tick, leaf_id));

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
                    hashes.push(k);
                    block_ids.push(bid);
                }
                self.total_blocks -= leaf_len;
                self.evictable_blocks -= leaf_len;
                remaining -= leaf_len;

                if let (Some(parent_id), Some(first_key)) = (parent_id, first_key) {
                    let promote_parent = self.node_mut(parent_id).and_then(|p| {
                        p.children.remove(&first_key);
                        (parent_id != ROOT_ID && p.lock_ref == 0 && p.children.is_empty())
                            .then_some(p.last_access_tick)
                    });
                    if let Some(ptick) = promote_parent {
                        self.evictable_leaves.insert((ptick, parent_id));
                    }
                }
            } else {
                if let Some(node) = self.nodes.get_mut(leaf_id).and_then(Option::as_mut) {
                    for _ in 0..remaining {
                        if let (Some(k), Some(bid)) = (node.keys.pop(), node.blocks.pop()) {
                            self.hash_to_node.remove(&k);
                            hashes.push(k);
                            block_ids.push(bid);
                        }
                    }
                }
                self.total_blocks -= remaining;
                self.evictable_blocks -= remaining;
                remaining = 0;
                self.evictable_leaves.insert((tick, leaf_id));
            }
        }
        EvictedBlocks { block_ids, hashes }
    }

    /// Splits compressed edge `node_id` at `split_at`, allocating a new prefix node `mid_id`
    /// while preserving `node_id` as the suffix so all active `radix_leaf` handles remain valid.
    fn split_node(&mut self, node_id: NodeId, split_at: usize) -> Option<NodeId> {
        debug_assert!(node_id != ROOT_ID);
        let (parent_id, lock_ref, last_access_tick, hit_count, p_keys, p_blocks, fk_p, fk_s) = {
            let node = self.node_mut(node_id)?;
            debug_assert!(split_at > 0 && split_at < node.keys.len());
            let parent_id = node.parent?;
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
                p_keys,
                p_blocks,
                fk_p,
                fk_s,
            )
        };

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
        });
        if let Some(n) = self.node_mut(node_id) {
            n.parent = Some(mid_id);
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
        if let Some(node) = self.nodes.get_mut(nid).and_then(Option::as_mut) {
            let eligible = node.lock_ref == 0 && node.children.is_empty();
            if eligible {
                self.evictable_leaves.remove(&(node.last_access_tick, nid));
            }
            node.last_access_tick = tick;
            if eligible {
                self.evictable_leaves.insert((tick, nid));
            }
        }
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }
}
