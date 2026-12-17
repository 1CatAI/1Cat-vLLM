// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — SGLang-style Prefix-Aware DP Load Balancer (`onecat router`).

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::ops_middleware::{DEFAULT_MAX_BODY_BYTES, DEFAULT_REQUEST_TIMEOUT_SECS};

#[path = "router_admin.rs"]
mod router_admin;

pub use crate::router_hash::{
    DEFAULT_TOKEN_BLOCK_SIZE, HASH_KIND_BYTE_CHUNK, HASH_KIND_TOKEN_CHAIN, chunk_hash_bytes,
    extract_canonical_prompt_text, extract_prefix_chunks, extract_token_prefix_hashes,
    hash_token_blocks_chain, load_router_tokenizer,
};
pub use crate::router_proxy::{
    build_dp_router, poll_radix_digests_once, spawn_radix_digest_heartbeat,
    spawn_radix_digest_heartbeat_with_interval,
};
pub use router_admin::{
    KV_PRESSURE_ELEVATED_WATERMARK, KV_PRESSURE_HIGH_WATERMARK, WorkerAddError, WorkerAdminInfo,
    WorkerRemoveError, WorkerRemoveOutcome, WorkerTelemetry, compute_kv_load_score,
    normalize_and_validate_worker_url, parse_worker_status_json, serve_router,
};
pub(crate) use router_admin::{
    add_worker_handler, delete_worker_handler, list_workers_handler, router_shutdown_signal,
};

fn lock_read<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lock_write<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

const DEFAULT_TRIE_MAX_NODES: usize = 8192;
/// Default interval (in ms) for polling `GET /v1/radix_digest` from every healthy worker.
pub const RADIX_DIGEST_HEARTBEAT_MS: u64 = 500;

/// Authoritative L1+L2 hot prefix hash digest reported by a worker's `GET /v1/radix_digest`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadixDigestResponse {
    pub worker_id: String,
    pub block_size: usize,
    #[serde(default)]
    pub hash_kind: String,
    pub l1_blocks: usize,
    pub l2_blocks: usize,
    pub hot_hashes: Vec<u64>,
}

/// Configuration for the prefix-aware DP router (`onecat router`).
#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub workers: Vec<String>,
    /// Prefill cluster URLs for PD-disaggregated routing (`--prefill`).
    pub prefill_workers: Vec<String>,
    /// Decode cluster URLs for PD-disaggregated routing (`--decode`).
    pub decode_workers: Vec<String>,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    /// Optional `tokenizer.json` file or model directory for exact `token_chain_v1` hash alignment.
    pub tokenizer_path: Option<PathBuf>,
    pub health_interval_secs: u64,
    pub balance_threshold: usize,
    pub max_body_bytes: usize,
    pub request_timeout_secs: u64,
    pub fail_threshold: u32,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            workers: Vec::new(),
            prefill_workers: Vec::new(),
            decode_workers: Vec::new(),
            host: "0.0.0.0".to_string(),
            port: 18000,
            api_key: None,
            tokenizer_path: None,
            health_interval_secs: 5,
            balance_threshold: 4,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
            fail_threshold: 3,
        }
    }
}

#[derive(Default)]
struct TrieNode {
    children: HashMap<u64, usize>,
}

/// Bounded per-worker chunk-hash prefix trie for O(prefix_chunks) KV affinity matching.
struct PrefixTrie {
    nodes: Vec<TrieNode>,
    max_nodes: usize,
}

impl PrefixTrie {
    fn new(max_nodes: usize) -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            max_nodes: max_nodes.max(64),
        }
    }

    fn longest_prefix_match(&self, chunks: &[u64]) -> usize {
        let mut cur = 0usize;
        let mut matched = 0usize;
        for &fp in chunks {
            let Some(&next) = self.nodes[cur].children.get(&fp) else {
                break;
            };
            cur = next;
            matched += 1;
        }
        matched
    }

    fn insert(&mut self, chunks: &[u64]) {
        if chunks.is_empty() {
            return;
        }
        if self.nodes.len() + chunks.len() >= self.max_nodes {
            self.nodes.clear();
            self.nodes.push(TrieNode::default());
        }
        let mut cur = 0usize;
        for &fp in chunks {
            if let Some(&next) = self.nodes[cur].children.get(&fp) {
                cur = next;
            } else {
                let next_idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[cur].children.insert(fp, next_idx);
                cur = next_idx;
            }
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(TrieNode::default());
    }
}

#[derive(Default)]
struct AuthoritativeDigest {
    active: bool,
    worker_id: String,
    block_size: usize,
    hash_kind: String,
    l1_blocks: usize,
    l2_blocks: usize,
    hot_hashes: HashSet<u64>,
}

/// Per-worker runtime state: prefix trie, authoritative radix digest, KV telemetry, load & health.
pub struct WorkerSlot {
    pub url: String,
    expected_hash_kind: &'static str,
    in_flight: AtomicUsize,
    healthy: AtomicBool,
    draining: AtomicBool,
    consecutive_failures: AtomicU32,
    total_routed: AtomicU64,
    prefix_hits: AtomicU64,
    digest_updates: AtomicU64,
    kv_usage_bits: AtomicU64,
    waiting_requests: AtomicUsize,
    running_requests: AtomicUsize,
    trie: Mutex<PrefixTrie>,
    digest: Mutex<AuthoritativeDigest>,
}

impl WorkerSlot {
    fn new(url: String, expected_hash_kind: &'static str) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            expected_hash_kind,
            in_flight: AtomicUsize::new(0),
            healthy: AtomicBool::new(true),
            draining: AtomicBool::new(false),
            consecutive_failures: AtomicU32::new(0),
            total_routed: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            digest_updates: AtomicU64::new(0),
            kv_usage_bits: AtomicU64::new(0.0_f64.to_bits()),
            waiting_requests: AtomicUsize::new(0),
            running_requests: AtomicUsize::new(0),
            trie: Mutex::new(PrefixTrie::new(DEFAULT_TRIE_MAX_NODES)),
            digest: Mutex::new(AuthoritativeDigest::default()),
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    pub fn kv_usage_ratio(&self) -> f64 {
        f64::from_bits(self.kv_usage_bits.load(Ordering::Acquire))
    }

    pub fn waiting_requests(&self) -> usize {
        self.waiting_requests.load(Ordering::Acquire)
    }

    pub fn running_requests(&self) -> usize {
        self.running_requests.load(Ordering::Acquire)
    }

    pub fn effective_load(&self) -> usize {
        self.in_flight()
            .max(self.running_requests())
            .saturating_add(self.waiting_requests())
    }

    pub fn update_telemetry(&self, telemetry: WorkerTelemetry) {
        let kv = if telemetry.kv_usage_ratio.is_finite() {
            telemetry.kv_usage_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.kv_usage_bits.store(kv.to_bits(), Ordering::Release);
        self.waiting_requests
            .store(telemetry.waiting_requests, Ordering::Release);
        self.running_requests
            .store(telemetry.running_requests, Ordering::Release);
    }

    pub fn total_routed(&self) -> u64 {
        self.total_routed.load(Ordering::Relaxed)
    }

    pub fn prefix_hits(&self) -> u64 {
        self.prefix_hits.load(Ordering::Relaxed)
    }

    pub fn digest_updates(&self) -> u64 {
        self.digest_updates.load(Ordering::Acquire)
    }

    pub fn has_authoritative_digest(&self) -> bool {
        self.digest.lock().map(|d| d.active).unwrap_or(false)
    }

    pub fn l1_blocks(&self) -> usize {
        self.digest.lock().map(|d| d.l1_blocks).unwrap_or(0)
    }

    pub fn l2_blocks(&self) -> usize {
        self.digest.lock().map(|d| d.l2_blocks).unwrap_or(0)
    }

    pub fn radix_blocks(&self) -> usize {
        self.l1_blocks().saturating_add(self.l2_blocks())
    }

    pub fn admin_info(&self) -> WorkerAdminInfo {
        WorkerAdminInfo {
            url: self.url.clone(),
            healthy: self.is_healthy(),
            inflight: self.in_flight(),
            kv_usage_ratio: self.kv_usage_ratio(),
            waiting_requests: self.waiting_requests(),
            running_requests: self.running_requests(),
            radix_blocks: self.radix_blocks(),
            total_requests: self.total_routed(),
            prefix_hits: self.prefix_hits(),
            draining: self.is_draining(),
        }
    }

    pub fn digest_snapshot(&self) -> RadixDigestResponse {
        if let Ok(d) = self.digest.lock() {
            let mut hashes: Vec<u64> = d.hot_hashes.iter().copied().collect();
            hashes.sort_unstable();
            RadixDigestResponse {
                worker_id: if d.worker_id.is_empty() {
                    self.url.clone()
                } else {
                    d.worker_id.clone()
                },
                block_size: d.block_size,
                hash_kind: if d.hash_kind.is_empty() {
                    self.expected_hash_kind.to_string()
                } else {
                    d.hash_kind.clone()
                },
                l1_blocks: d.l1_blocks,
                l2_blocks: d.l2_blocks,
                hot_hashes: hashes,
            }
        } else {
            RadixDigestResponse {
                worker_id: self.url.clone(),
                hash_kind: self.expected_hash_kind.to_string(),
                ..RadixDigestResponse::default()
            }
        }
    }

    /// Applies an authoritative `/v1/radix_digest` snapshot.
    /// When `resp.hash_kind` matches this router's hash domain (`token_chain_v1` or
    /// `byte_chunk_v1`), replaces local approximate trie state with `resp.hot_hashes`.
    /// When domains differ (e.g., worker sends `token_chain_v1` while router runs without a
    /// tokenizer), updates L1/L2 stats without wiping the local byte-chunk prefix trie.
    pub fn apply_radix_digest(&self, resp: RadixDigestResponse) {
        let domain_matches = resp.hash_kind == self.expected_hash_kind;
        if let Ok(mut d) = self.digest.lock() {
            d.worker_id = resp.worker_id;
            d.block_size = resp.block_size;
            d.hash_kind = resp.hash_kind;
            d.l1_blocks = resp.l1_blocks;
            d.l2_blocks = resp.l2_blocks;
            if domain_matches {
                d.hot_hashes = resp.hot_hashes.into_iter().collect();
                d.active = true;
            }
        }
        if domain_matches && let Ok(mut t) = self.trie.lock() {
            t.clear();
        }
        self.digest_updates.fetch_add(1, Ordering::Release);
    }

    fn prefix_match(&self, chunks: &[u64]) -> usize {
        if chunks.is_empty() {
            return 0;
        }
        if let Ok(d) = self.digest.lock()
            && d.active
        {
            return chunks.iter().filter(|h| d.hot_hashes.contains(h)).count();
        }
        self.trie
            .lock()
            .map(|t| t.longest_prefix_match(chunks))
            .unwrap_or(0)
    }

    fn record_prefix(&self, chunks: &[u64]) {
        if chunks.is_empty() {
            return;
        }
        if let Ok(mut d) = self.digest.lock()
            && d.active
        {
            for &h in chunks {
                d.hot_hashes.insert(h);
            }
            return;
        }
        if let Ok(mut t) = self.trie.lock() {
            t.insert(chunks);
        }
    }
}

/// RAII guard holding a worker's `in_flight` count until the proxied stream completes or drops.
pub struct WorkerInflightGuard {
    worker: Arc<WorkerSlot>,
    pool: Arc<RwLock<Vec<Arc<WorkerSlot>>>>,
}

impl WorkerInflightGuard {
    pub fn worker_url(&self) -> &str {
        &self.worker.url
    }

    pub fn worker_slot(&self) -> &Arc<WorkerSlot> {
        &self.worker
    }
}

impl Drop for WorkerInflightGuard {
    fn drop(&mut self) {
        let prev = self.worker.in_flight.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && self.worker.draining.load(Ordering::SeqCst) {
            let mut pool = lock_write(&self.pool);
            pool.retain(|w| {
                !Arc::ptr_eq(w, &self.worker)
                    || !w.draining.load(Ordering::SeqCst)
                    || w.in_flight.load(Ordering::SeqCst) > 0
            });
        }
    }
}

/// Result of prefix-aware worker selection.
pub struct SelectedWorker {
    pub index: usize,
    pub matched_chunks: usize,
    pub match_ratio: f64,
    pub guard: WorkerInflightGuard,
}

impl SelectedWorker {
    /// Commits prefix ownership to this worker's routing table once the upstream request succeeds.
    pub fn commit_prefix(&self, chunks: &[u64]) {
        self.guard.worker.record_prefix(chunks);
    }
}

/// SGLang-style Prefix-Aware & KV-Load-Aware Data-Parallel Router unifying multiple 1Cat-vLLM nodes.
pub struct PrefixAwareRouter {
    config: RouterConfig,
    tokenizer: Option<Arc<Tokenizer>>,
    hash_kind: &'static str,
    token_block_size: AtomicUsize,
    workers: Arc<RwLock<Vec<Arc<WorkerSlot>>>>,
    client: reqwest::Client,
    requests_total: AtomicU64,
    rejected_503: AtomicU64,
    draining: AtomicBool,
    force_shutdown_tx: watch::Sender<bool>,
}

impl PrefixAwareRouter {
    pub fn new(config: RouterConfig) -> Result<Arc<Self>> {
        let tokenizer = match config.tokenizer_path.as_deref() {
            Some(path) => Some(load_router_tokenizer(path)?),
            None => None,
        };
        Self::build(config, tokenizer)
    }

    pub fn with_tokenizer(config: RouterConfig, tokenizer: Arc<Tokenizer>) -> Result<Arc<Self>> {
        Self::build(config, Some(tokenizer))
    }

    fn build(mut config: RouterConfig, tokenizer: Option<Arc<Tokenizer>>) -> Result<Arc<Self>> {
        config.api_key = config.api_key.filter(|s| !s.trim().is_empty());
        let urls: Vec<String> = config
            .workers
            .iter()
            .filter(|u| !u.trim().is_empty())
            .map(|u| normalize_and_validate_worker_url(u).map_err(anyhow::Error::msg))
            .collect::<Result<_>>()?;
        if urls.is_empty() {
            bail!("PrefixAwareRouter requires at least one worker URL (--workers)");
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .tcp_keepalive(Duration::from_secs(30))
            .pool_max_idle_per_host(64)
            .build()?;
        let hash_kind = if tokenizer.is_some() {
            HASH_KIND_TOKEN_CHAIN
        } else {
            HASH_KIND_BYTE_CHUNK
        };
        let workers: Vec<Arc<WorkerSlot>> = urls
            .into_iter()
            .map(|u| Arc::new(WorkerSlot::new(u, hash_kind)))
            .collect();
        let (force_shutdown_tx, _) = watch::channel(false);
        Ok(Arc::new(Self {
            config,
            tokenizer,
            hash_kind,
            token_block_size: AtomicUsize::new(DEFAULT_TOKEN_BLOCK_SIZE),
            workers: Arc::new(RwLock::new(workers)),
            client,
            requests_total: AtomicU64::new(0),
            rejected_503: AtomicU64::new(0),
            draining: AtomicBool::new(false),
            force_shutdown_tx,
        }))
    }

    pub fn subscribe_force_shutdown(&self) -> watch::Receiver<bool> {
        self.force_shutdown_tx.subscribe()
    }

    pub fn trigger_force_shutdown(&self) {
        let _ = self.force_shutdown_tx.send(true);
    }

    pub fn total_in_flight(&self) -> usize {
        lock_read(&self.workers).iter().map(|w| w.in_flight()).sum()
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    pub fn hash_kind(&self) -> &'static str {
        self.hash_kind
    }

    pub fn token_block_size(&self) -> usize {
        self.token_block_size.load(Ordering::Acquire)
    }

    /// Extracts prefix hashes from a JSON inference payload using this router's active hash domain.
    pub fn extract_request_hashes(&self, body: &[u8]) -> Vec<u64> {
        if let Some(ref tok) = self.tokenizer {
            extract_token_prefix_hashes(tok, body, self.token_block_size())
        } else {
            extract_prefix_chunks(body)
        }
    }

    pub fn commit_worker_prefix(&self, idx: usize, chunks: &[u64]) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            w.record_prefix(chunks);
        }
    }

    pub fn workers(&self) -> Vec<Arc<WorkerSlot>> {
        lock_read(&self.workers).clone()
    }

    pub(crate) fn client(&self) -> &reqwest::Client {
        &self.client
    }

    pub(crate) fn requests_total(&self) -> &AtomicU64 {
        &self.requests_total
    }

    pub(crate) fn record_rejected_503(&self) {
        self.rejected_503.fetch_add(1, Ordering::Relaxed);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub(crate) fn set_draining(&self, draining: bool) {
        self.draining.store(draining, Ordering::Release);
    }

    pub fn worker_count(&self) -> usize {
        lock_read(&self.workers).len()
    }

    pub fn healthy_worker_count(&self) -> usize {
        lock_read(&self.workers)
            .iter()
            .filter(|w| w.is_healthy() && !w.is_draining())
            .count()
    }

    pub fn set_worker_healthy(&self, idx: usize, healthy: bool) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            w.healthy.store(healthy, Ordering::Release);
            if healthy {
                w.consecutive_failures.store(0, Ordering::Release);
            }
        }
    }

    pub fn update_worker_telemetry(&self, idx: usize, telemetry: WorkerTelemetry) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            w.update_telemetry(telemetry);
        }
    }

    pub fn update_worker_telemetry_by_url(&self, url: &str, telemetry: WorkerTelemetry) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.iter().find(|w| w.url == url) {
            w.update_telemetry(telemetry);
        }
    }

    fn apply_digest_to_slot(&self, w: &WorkerSlot, digest: RadixDigestResponse) {
        if self.hash_kind == HASH_KIND_TOKEN_CHAIN
            && digest.hash_kind == HASH_KIND_TOKEN_CHAIN
            && digest.block_size > 0
        {
            self.token_block_size
                .store(digest.block_size, Ordering::Release);
        }
        w.apply_radix_digest(digest);
    }

    /// Applies worker `idx`'s authoritative `/v1/radix_digest` snapshot.
    pub fn apply_worker_radix_digest(&self, idx: usize, digest: RadixDigestResponse) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            self.apply_digest_to_slot(w, digest);
        }
    }

    /// Applies a worker's authoritative `/v1/radix_digest` snapshot matched by worker URL.
    pub fn apply_worker_radix_digest_by_url(&self, url: &str, digest: RadixDigestResponse) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.iter().find(|w| w.url == url) {
            self.apply_digest_to_slot(w, digest);
        }
    }

    /// Polls `GET /v1/radix_digest` and `/v1/1cat/status` once across healthy active workers.
    pub async fn poll_radix_digests_once(&self) {
        poll_radix_digests_once(self).await;
    }

    pub fn record_probe_for_worker(&self, w: &WorkerSlot, ok: bool, draining_503: bool) {
        if ok {
            let was_unhealthy = !w.healthy.swap(true, Ordering::AcqRel);
            w.consecutive_failures.store(0, Ordering::Release);
            if was_unhealthy {
                info!(worker = %w.url, "worker recovered and marked healthy");
            }
            return;
        }
        if draining_503 {
            if w.healthy.swap(false, Ordering::AcqRel) {
                warn!(worker = %w.url, "worker reported 503 draining; removed from rotation");
            }
            return;
        }
        let fails = w.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        if fails >= self.config.fail_threshold.max(1) && w.healthy.swap(false, Ordering::AcqRel) {
            warn!(worker = %w.url, fails, "circuit breaker tripped; worker marked unhealthy");
        }
    }

    pub fn record_probe_result(&self, idx: usize, ok: bool, draining_503: bool) {
        let pool = lock_read(&self.workers);
        if let Some(w) = pool.get(idx) {
            self.record_probe_for_worker(w, ok, draining_503);
        }
    }

    /// KV-load-aware prefix scoring policy:
    /// - Excludes unhealthy and draining workers.
    /// - Maximizes RadixCache prefix hits while KV occupancy is healthy (`< 90%`).
    /// - Strongly penalizes KV-saturated workers (`kv_usage_ratio >= 0.90`) so requests spill
    ///   over to under-loaded replicas instead of triggering KV OOM preemption, while preserving
    ///   deterministic tie-breaking and failover when all workers are heavily loaded.
    pub fn select_worker(&self, chunks: &[u64], exclude: &[usize]) -> Option<SelectedWorker> {
        self.select_worker_filtered(chunks, |idx, _| !exclude.contains(&idx))
    }

    /// Selects a worker excluding any worker URLs already attempted during proxy failover.
    pub fn select_worker_excluding_urls(
        &self,
        chunks: &[u64],
        exclude_urls: &[String],
    ) -> Option<SelectedWorker> {
        self.select_worker_filtered(chunks, |_, w| !exclude_urls.iter().any(|u| u == &w.url))
    }

    fn select_worker_filtered<P>(&self, chunks: &[u64], allow: P) -> Option<SelectedWorker>
    where
        P: Fn(usize, &WorkerSlot) -> bool,
    {
        let pool = lock_read(&self.workers);
        let candidates: Vec<(usize, usize, f64, u64)> = pool
            .iter()
            .enumerate()
            .filter(|(idx, w)| w.is_healthy() && !w.is_draining() && allow(*idx, w))
            .map(|(idx, w)| {
                (
                    idx,
                    w.effective_load(),
                    w.kv_usage_ratio(),
                    w.total_routed(),
                )
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }

        let min_load = candidates.iter().map(|c| c.1).min().unwrap_or(0);
        let max_load = candidates.iter().map(|c| c.1).max().unwrap_or(0);
        let imbalanced = max_load.saturating_sub(min_load) > self.config.balance_threshold;

        let mut best: Option<(usize, usize, i64, bool, usize, u64)> = None;
        for (idx, load, kv, routed) in candidates {
            let matched = pool[idx].prefix_match(chunks);
            let match_ratio = if chunks.is_empty() {
                0.0
            } else {
                matched as f64 / chunks.len() as f64
            };
            let score = compute_kv_load_score(match_ratio, load, kv);
            let kv_saturated = kv >= KV_PRESSURE_HIGH_WATERMARK;
            let better = match best {
                None => true,
                Some((b_idx, b_matched, b_score, b_sat, b_load, b_routed)) => {
                    if imbalanced {
                        (
                            !kv_saturated,
                            Reverse(load),
                            score,
                            matched,
                            Reverse(routed),
                            Reverse(idx),
                        ) > (
                            !b_sat,
                            Reverse(b_load),
                            b_score,
                            b_matched,
                            Reverse(b_routed),
                            Reverse(b_idx),
                        )
                    } else {
                        (score, matched, Reverse(load), Reverse(routed), Reverse(idx))
                            > (
                                b_score,
                                b_matched,
                                Reverse(b_load),
                                Reverse(b_routed),
                                Reverse(b_idx),
                            )
                    }
                }
            };
            if better {
                best = Some((idx, matched, score, kv_saturated, load, routed));
            }
        }

        let (idx, matched, _, _, _, _) = best?;
        let worker = Arc::clone(&pool[idx]);
        worker.in_flight.fetch_add(1, Ordering::SeqCst);
        worker.total_routed.fetch_add(1, Ordering::Relaxed);
        if matched > 0 {
            worker.prefix_hits.fetch_add(1, Ordering::Relaxed);
        }
        drop(pool);
        let match_ratio = if chunks.is_empty() {
            0.0
        } else {
            matched as f64 / chunks.len() as f64
        };
        Some(SelectedWorker {
            index: idx,
            matched_chunks: matched,
            match_ratio,
            guard: WorkerInflightGuard {
                worker,
                pool: Arc::clone(&self.workers),
            },
        })
    }
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "router_admin_tests.rs"]
mod admin_tests;
