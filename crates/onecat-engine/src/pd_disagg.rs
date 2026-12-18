// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Cross-Cluster PD Disaggregation Orchestrator Core & Prefill Server Handlers.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_plan::PdRole;
use parking_lot::RwLock;
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tracing::info;

use crate::engine::types::{ControlCmd, SharedState};
use crate::pd_wire::{
    PdControlCmd, PdHandshakeRequest, PdHandshakeResponse, PdLogprobWire, PdPrefillRequest,
    PdPrefillResponse, PdPrefillTransport, PdReleaseRequest, PdSendRequest, PdSendResponse,
    PdStatusSnapshot, StaticFirstTokenMask, generate_instance_id, parse_stage_nccl_uids,
};
use crate::pp_worker::PdClusterTransport;
use crate::request::{CancellationToken, GenerateRequest, TokenMaskProvider};
use crate::tokenizer::OnecatTokenizer;

pub(crate) struct DecodePeerConn {
    pub(crate) peer_id: u64,
    pub(crate) connect_lock: Arc<AsyncMutex<()>>,
    pub(crate) xfer_lock: Arc<AsyncMutex<()>>,
    pub(crate) connected_prefill_instance_id: RwLock<Option<u64>>,
}

pub(crate) struct PdClientConfig {
    pub(crate) transport: Arc<dyn PdPrefillTransport>,
    pub(crate) peers: Vec<String>,
    pub(crate) min_prompt_tokens: usize,
    pub(crate) runtime: tokio::runtime::Handle,
}

#[derive(Default)]
pub(crate) struct PdMetrics {
    pub(crate) transfers_completed: AtomicU64,
    pub(crate) zero_xfer_completions: AtomicU64,
    pub(crate) transfer_errors: AtomicU64,
    pub(crate) transfer_bytes_total: AtomicU64,
    pub(crate) decode_prefix_cached_blocks: AtomicU64,
    pub(crate) decode_delta_blocks: AtomicU64,
    pub(crate) last_prefill_ms_bits: AtomicU64,
    pub(crate) last_xfer_ms_bits: AtomicU64,
}

/// Cluster-level PD disaggregation coordinator owned by `OnecatEngine`.
pub struct PdOrchestrator {
    pub(crate) role: PdRole,
    pub(crate) instance_id: u64,
    pub(crate) model_name: String,
    pub(crate) pp_size: usize,
    pub(crate) tp_size: usize,
    pub(crate) dcp_size: usize,
    pub(crate) block_size: usize,
    pub(crate) max_context: usize,
    pub(crate) total_kv_blocks: usize,
    pub(crate) vocab_size: usize,
    pub(crate) eos_token_ids: Vec<i32>,
    pub(crate) tokenizer: Arc<OnecatTokenizer>,
    pub(crate) shared: Arc<SharedState>,
    pub(crate) local_transport: Option<Arc<PdClusterTransport>>,
    pub(crate) client: RwLock<Option<Arc<PdClientConfig>>>,
    pub(crate) decode_peers: RwLock<HashMap<String, Arc<DecodePeerConn>>>,
    pub(crate) prefill_connected_decodes: RwLock<HashMap<u64, String>>,
    pub(crate) next_peer_id: AtomicU64,
    pub(crate) next_xfer_id: AtomicU64,
    pub(crate) rr_cursor: AtomicUsize,
    pub(crate) metrics: PdMetrics,
}

impl PdOrchestrator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        role: PdRole,
        model_name: String,
        pp_size: usize,
        tp_size: usize,
        dcp_size: usize,
        block_size: usize,
        max_context: usize,
        total_kv_blocks: usize,
        vocab_size: usize,
        eos_token_ids: Vec<i32>,
        tokenizer: Arc<OnecatTokenizer>,
        shared: Arc<SharedState>,
        local_transport: Option<Arc<PdClusterTransport>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            role,
            instance_id: generate_instance_id(),
            model_name,
            pp_size: pp_size.max(1),
            tp_size: tp_size.max(1),
            dcp_size: dcp_size.max(1),
            block_size: block_size.max(1),
            max_context,
            total_kv_blocks,
            vocab_size,
            eos_token_ids,
            tokenizer,
            shared,
            local_transport,
            client: RwLock::new(None),
            decode_peers: RwLock::new(HashMap::new()),
            prefill_connected_decodes: RwLock::new(HashMap::new()),
            next_peer_id: AtomicU64::new(1),
            next_xfer_id: AtomicU64::new(1),
            rr_cursor: AtomicUsize::new(0),
            metrics: PdMetrics::default(),
        })
    }

    #[inline]
    pub fn role(&self) -> PdRole {
        self.role
    }

    #[inline]
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    #[inline]
    pub fn is_decode_client_active(&self) -> bool {
        self.role == PdRole::Decode
            && self.local_transport.is_some()
            && self.client.read().is_some()
    }

    /// Attaches the HTTP (or test) Prefill transport on a `PdRole::Decode` engine.
    pub fn attach_client(
        &self,
        transport: Arc<dyn PdPrefillTransport>,
        peers: Vec<String>,
        min_prompt_tokens: usize,
        runtime: tokio::runtime::Handle,
    ) -> Result<()> {
        if self.role != PdRole::Decode {
            bail!(
                "attach_client requires PdRole::Decode (got {:?})",
                self.role
            );
        }
        if self.local_transport.is_none() {
            bail!("Decode engine has no PdClusterTransport initialized (requires PP > 1)");
        }
        let cleaned: Vec<String> = peers
            .into_iter()
            .map(|u| u.trim().trim_end_matches('/').to_string())
            .filter(|u| !u.is_empty())
            .collect();
        if cleaned.is_empty() {
            bail!("at least one --pd-prefill peer URL is required in Decode mode");
        }
        for url in &cleaned {
            self.get_or_create_decode_peer(url);
        }
        *self.client.write() = Some(Arc::new(PdClientConfig {
            transport,
            peers: cleaned,
            min_prompt_tokens,
            runtime,
        }));
        Ok(())
    }

    pub(crate) fn get_or_create_decode_peer(&self, peer_url: &str) -> Arc<DecodePeerConn> {
        let norm = peer_url.trim().trim_end_matches('/');
        if let Some(p) = self.decode_peers.read().get(norm) {
            return Arc::clone(p);
        }
        let mut guard = self.decode_peers.write();
        Arc::clone(guard.entry(norm.to_string()).or_insert_with(|| {
            Arc::new(DecodePeerConn {
                peer_id: self.next_peer_id.fetch_add(1, Ordering::Relaxed),
                connect_lock: Arc::new(AsyncMutex::new(())),
                xfer_lock: Arc::new(AsyncMutex::new(())),
                connected_prefill_instance_id: RwLock::new(None),
            })
        }))
    }

    /// Shuts down the local `PdClusterTransport` sideband control plane & IB RDMA threads.
    pub fn shutdown_transport(&self) {
        if let Some(ref tr) = self.local_transport {
            tr.shutdown();
        }
    }

    /// Snapshots live PD status for `/v1/internal/pd/status` and `/v1/1cat/status`.
    pub fn status_snapshot(
        &self,
        held_prefills: usize,
        reserved_decodes: usize,
    ) -> PdStatusSnapshot {
        let connected_peers = if self.role == PdRole::Decode {
            self.decode_peers
                .read()
                .iter()
                .filter(|(_, p)| p.connected_prefill_instance_id.read().is_some())
                .map(|(url, _)| url.clone())
                .collect()
        } else {
            self.prefill_connected_decodes
                .read()
                .values()
                .cloned()
                .collect()
        };
        let configured_prefill_peers = self
            .client
            .read()
            .as_ref()
            .map(|c| c.peers.clone())
            .unwrap_or_default();
        PdStatusSnapshot {
            role: self.role.as_str().to_string(),
            instance_id: self.instance_id,
            connected_peers,
            configured_prefill_peers,
            held_prefills,
            reserved_decodes,
            transfers_completed: self.metrics.transfers_completed.load(Ordering::Relaxed),
            zero_xfer_completions: self.metrics.zero_xfer_completions.load(Ordering::Relaxed),
            transfer_errors: self.metrics.transfer_errors.load(Ordering::Relaxed),
            transfer_bytes_total: self.metrics.transfer_bytes_total.load(Ordering::Relaxed),
            decode_prefix_cached_blocks: self
                .metrics
                .decode_prefix_cached_blocks
                .load(Ordering::Relaxed),
            decode_delta_blocks: self.metrics.decode_delta_blocks.load(Ordering::Relaxed),
            last_prefill_ms: f64::from_bits(
                self.metrics.last_prefill_ms_bits.load(Ordering::Relaxed),
            ),
            last_xfer_ms: f64::from_bits(self.metrics.last_xfer_ms_bits.load(Ordering::Relaxed)),
        }
    }

    // =========================================================================
    // Prefill Cluster Server Handlers (`/v1/internal/pd/*`)
    // =========================================================================

    pub async fn handle_handshake(&self, req: PdHandshakeRequest) -> Result<PdHandshakeResponse> {
        if self.role != PdRole::Prefill {
            bail!("PD handshake rejected: node role is {:?}", self.role);
        }
        let tr = self
            .local_transport
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Prefill node missing PdClusterTransport"))?
            .clone();
        if req.pp_size != self.pp_size
            || req.tp_size != self.tp_size
            || req.dcp_size != self.dcp_size
            || req.block_size != self.block_size
        {
            bail!(
                "PD cluster geometry mismatch: decode=(pp={},tp={},dcp={},bs={}) vs prefill=(pp={},tp={},dcp={},bs={})",
                req.pp_size,
                req.tp_size,
                req.dcp_size,
                req.block_size,
                self.pp_size,
                self.tp_size,
                self.dcp_size,
                self.block_size
            );
        }
        let stage_uids = parse_stage_nccl_uids(&req.stage_nccl_uids, self.pp_size, self.tp_size)?;
        let peer_id = req.decode_instance_id;
        let has_dspark = tr.has_dspark();
        tokio::task::spawn_blocking(move || tr.connect_peer(peer_id, true, &stage_uids))
            .await
            .context("PD Prefill connect_peer task panicked")??;
        self.prefill_connected_decodes
            .write()
            .insert(peer_id, format!("decode-{peer_id:016x}"));
        info!(
            decode_instance_id = peer_id,
            pp_size = self.pp_size,
            tp_size = self.tp_size,
            "PD Prefill accepted Decode IB RDMA peer"
        );
        Ok(PdHandshakeResponse {
            prefill_instance_id: self.instance_id,
            pp_size: self.pp_size,
            tp_size: self.tp_size,
            dcp_size: self.dcp_size,
            block_size: self.block_size,
            has_dspark,
        })
    }

    pub async fn handle_prefill(&self, req: PdPrefillRequest) -> Result<PdPrefillResponse> {
        if self.role != PdRole::Prefill {
            bail!("PD prefill rejected: node role is {:?}", self.role);
        }
        let t0 = Instant::now();
        let xfer_id = self.next_xfer_id.fetch_add(1, Ordering::Relaxed);
        let seq_id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let mut vision_images = Vec::with_capacity(req.vision_images.len());
        for vw in &req.vision_images {
            vision_images.push(vw.to_input()?);
        }
        let token_mask: Option<Arc<dyn TokenMaskProvider>> = req
            .first_token_bitmask
            .map(|bits| Arc::new(StaticFirstTokenMask(bits)) as Arc<dyn TokenMaskProvider>);
        let gen_req = GenerateRequest {
            lora_adapter: None,
            id: seq_id,
            prompt_tokens: req.prompt_tokens,
            vision_images,
            mrope_positions: req.mrope_positions,
            mrope_position_delta: req.mrope_position_delta,
            sampling: req.sampling.to_prefill_params(),
            token_mask,
            prefix_leader_id: None,
            // PD wire protocol does not carry per-request scheduling priority yet.
            priority: 0,
            cancel: cancel.clone(),
            tx,
        };
        let (ready_tx, ready_rx) = oneshot::channel();
        self.shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::EnqueuePrefill {
                xfer_id,
                req: gen_req,
                ready_tx,
            })))?;
        struct CancelOnDrop(CancellationToken, bool);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.cancel();
                }
            }
        }
        let mut guard = CancelOnDrop(cancel, false);
        let ready = ready_rx
            .await
            .context("PD Prefill coordinator dropped before producing first token")??;
        guard.1 = true;

        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.metrics
            .last_prefill_ms_bits
            .store(prefill_ms.to_bits(), Ordering::Relaxed);
        Ok(PdPrefillResponse {
            prefill_instance_id: self.instance_id,
            xfer_id: ready.xfer_id,
            first_token: ready.first_token,
            first_logprob: ready.first_logprob.as_ref().map(PdLogprobWire::from),
            initial_drafts: ready.initial_drafts,
            has_dspark_ctx: ready.has_dspark_ctx,
            prefill_cached_tokens: ready.prefill_cached_tokens,
            total_blocks: ready.total_blocks,
            block_parities: ready.block_parities,
            prefill_ms,
        })
    }

    pub async fn handle_send(&self, req: PdSendRequest) -> Result<PdSendResponse> {
        if self.role != PdRole::Prefill {
            bail!("PD send rejected: node role is {:?}", self.role);
        }
        let tr = self
            .local_transport
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Prefill node missing PdClusterTransport"))?
            .clone();
        let (reply_tx, reply_rx) = oneshot::channel();
        self.shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::BeginHeldSend {
                xfer_id: req.xfer_id,
                reply_tx,
            })))?;
        let held = reply_rx
            .await
            .context("PD coordinator dropped during PdBeginHeldSend")?;
        let Some((state_slot, block_table)) = held else {
            bail!(
                "held prefill xfer_id {} not found or already in flight",
                req.xfer_id
            );
        };
        if req.total_blocks != block_table.len() || req.start_logical_block > block_table.len() {
            let _ = self.release_held_prefill_async(req.xfer_id).await;
            bail!(
                "invalid PD send block slice [{}..{}] for held block_table len {}",
                req.start_logical_block,
                req.total_blocks,
                block_table.len()
            );
        }
        let delta_blocks = block_table[req.start_logical_block..req.total_blocks].to_vec();
        let peer_id = req.decode_instance_id;
        let include_dspark = req.include_dspark && tr.has_dspark();
        let xfer_res = tokio::task::spawn_blocking(move || {
            tr.transfer_kv_and_slot(peer_id, true, state_slot, include_dspark, &delta_blocks)
        })
        .await
        .context("PD Prefill send task panicked")?;

        let _ = self.release_held_prefill_async(req.xfer_id).await;

        let report = xfer_res?;
        self.metrics
            .transfers_completed
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .transfer_bytes_total
            .fetch_add(report.total_bytes, Ordering::Relaxed);
        self.metrics
            .last_xfer_ms_bits
            .store(report.elapsed_ms.to_bits(), Ordering::Relaxed);
        Ok(PdSendResponse {
            bytes_sent: report.total_bytes,
            elapsed_ms: report.elapsed_ms,
        })
    }

    pub async fn handle_release(&self, req: PdReleaseRequest) -> Result<()> {
        let _ = self.release_held_prefill_async(req.xfer_id).await;
        Ok(())
    }

    async fn release_held_prefill_async(&self, xfer_id: u64) -> Result<bool> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.shared.push_control_cmd(ControlCmd::Pd(Box::new(
            PdControlCmd::ReleasePrefillHold { xfer_id, reply_tx },
        )))?;
        Ok(reply_rx.await.unwrap_or(false))
    }
}
