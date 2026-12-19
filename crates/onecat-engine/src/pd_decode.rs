// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Decode-Side Cross-Cluster PD Disaggregation Client Orchestration.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use onecat_ops::comm as ops_comm;
use onecat_plan::PdRole;
use tokio::sync::oneshot;
use tracing::{info, warn};

use crate::engine::types::ControlCmd;
use crate::pd_disagg::{PdClientConfig, PdOrchestrator};
use crate::pd_wire::{
    PdControlCmd, PdHandshakeRequest, PdPrefillRequest, PdReleaseRequest, PdSamplingWire,
    PdSendRequest, PdVisionImageWire, current_preferred_prefill_peer,
};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, TokenLogprobInfo, TokenOutput,
    VisionImageInput,
};
use crate::scheduler::{
    PdActivateDecodeSpec, PdDecodeReserveSpec, PdReserveOutcome, decode_token_with_raw_bytes,
};
use crate::tokenizer::OnecatTokenizer;

impl PdOrchestrator {
    /// Pre-warms IB RDMA NCCL peer connections to all configured Prefill peers in the background.
    /// Retries cleanly when Decode finishes booting before Prefill starts listening.
    pub async fn warm_connect_all_peers(self: &Arc<Self>) {
        let peers = self
            .client
            .read()
            .as_ref()
            .map(|c| c.peers.clone())
            .unwrap_or_default();
        for url in peers {
            for attempt in 1..=60usize {
                if self.shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                match self.ensure_peer_connected(&url, false).await {
                    Ok(pid) => {
                        info!(
                            peer_url = %url,
                            peer_id = pid,
                            attempt,
                            "PD Decode <-> Prefill IB RDMA connected"
                        );
                        break;
                    }
                    Err(e) => {
                        if attempt == 1 || attempt % 6 == 0 {
                            warn!(
                                peer_url = %url,
                                attempt,
                                error = %e,
                                "PD warm handshake waiting for Prefill peer (will retry)"
                            );
                        }
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            }
        }
    }

    pub(crate) fn try_dispatch_decode(
        self: &Arc<Self>,
        req: GenerateRequest,
    ) -> Option<GenerateRequest> {
        if self.role != PdRole::Decode
            || self.local_transport.is_none()
            || req.lora_adapter.is_some()
        {
            return Some(req);
        }
        let Some(client_cfg) = self.client.read().clone() else {
            return Some(req);
        };
        if req.prompt_tokens.len() < client_cfg.min_prompt_tokens {
            return Some(req);
        }
        let preferred_peer = current_preferred_prefill_peer();
        let orch = Arc::clone(self);
        let rt = client_cfg.runtime.clone();
        rt.spawn(async move {
            orch.orchestrate_decode(req, client_cfg, preferred_peer)
                .await;
        });
        None
    }

    fn select_prefill_peer(&self, cfg: &PdClientConfig, preferred: Option<&str>) -> String {
        resolve_prefill_peer(&cfg.peers, &self.rr_cursor, preferred)
    }

    pub(crate) async fn ensure_peer_connected(
        &self,
        peer_url: &str,
        force_reconnect: bool,
    ) -> Result<u64> {
        let client_cfg = self
            .client
            .read()
            .clone()
            .ok_or_else(|| anyhow::anyhow!("PD client not attached"))?;
        let tr = self
            .local_transport
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Decode node missing PdClusterTransport"))?
            .clone();
        let peer = self.get_or_create_decode_peer(peer_url);
        let _guard = peer.connect_lock.lock().await;
        if !force_reconnect && peer.connected_prefill_instance_id.read().is_some() {
            return Ok(peer.peer_id);
        }
        // Pre-flight check BEFORE entering blocking `ncclCommInitRank` so a down/booting Prefill
        // peer fails fast in milliseconds instead of deadlocking `connect_lock` / `peer_ctrl`.
        client_cfg
            .transport
            .probe_ready(peer_url)
            .await
            .with_context(|| format!("PD Prefill peer {peer_url} not ready for IB handshake"))?;
        if force_reconnect {
            let _ = tr.disconnect_peer(peer.peer_id);
            *peer.connected_prefill_instance_id.write() = None;
        }

        let mut stage_uids_arr = Vec::with_capacity(self.pp_size);
        let mut stage_uids_wire = Vec::with_capacity(self.pp_size);
        for _ in 0..self.pp_size {
            let mut rank_arr = Vec::with_capacity(self.tp_size);
            let mut rank_wire = Vec::with_capacity(self.tp_size);
            for _ in 0..self.tp_size {
                let uid = ops_comm::get_nccl_unique_id()?;
                rank_wire.push(uid.to_vec());
                rank_arr.push(uid);
            }
            stage_uids_arr.push(rank_arr);
            stage_uids_wire.push(rank_wire);
        }

        let hs_req = PdHandshakeRequest {
            decode_instance_id: self.instance_id,
            pp_size: self.pp_size,
            tp_size: self.tp_size,
            dcp_size: self.dcp_size,
            block_size: self.block_size,
            model_name: self.model_name.clone(),
            stage_nccl_uids: stage_uids_wire,
        };
        let pid = peer.peer_id;
        let local_fut =
            tokio::task::spawn_blocking(move || tr.connect_peer(pid, false, &stage_uids_arr));
        let remote_fut = client_cfg.transport.handshake(peer_url, hs_req);
        let (local_res, remote_res) = tokio::join!(local_fut, remote_fut);
        let remote_resp =
            remote_res.with_context(|| format!("PD handshake HTTP to {peer_url} failed"))?;
        local_res
            .context("PD Decode connect_peer task panicked")?
            .with_context(|| format!("PD Decode IB connect_peer to {peer_url} failed"))?;
        *peer.connected_prefill_instance_id.write() = Some(remote_resp.prefill_instance_id);
        Ok(peer.peer_id)
    }

    async fn orchestrate_decode(
        self: Arc<Self>,
        req: GenerateRequest,
        cfg: Arc<PdClientConfig>,
        preferred_peer: Option<String>,
    ) {
        let prompt_len = req.prompt_tokens.len();
        if req.cancel.is_cancelled() || req.tx.is_closed() {
            return;
        }
        if prompt_len == 0 {
            send_terminal(&req.tx, 0, 0, FinishReason::Stop);
            return;
        }
        if req.sampling.max_tokens == 0 || prompt_len >= self.max_context {
            send_terminal(&req.tx, prompt_len, 0, FinishReason::Length);
            return;
        }
        if prompt_len.div_ceil(self.block_size) > self.total_kv_blocks {
            send_terminal(&req.tx, prompt_len, 0, FinishReason::CapacityExceeded);
            return;
        }

        let peer_url = self.select_prefill_peer(&cfg, preferred_peer.as_deref());
        let mut peer_id = match self.ensure_peer_connected(&peer_url, false).await {
            Ok(pid) => pid,
            Err(e) => {
                warn!(seq_id = req.id, %peer_url, error = %e, "PD Decode handshake failed");
                self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                return;
            }
        };

        let decode_cached_blocks = self
            .cmd_peek_prefix(
                req.prompt_tokens.clone(),
                req.vision_images.clone(),
                req.lora_hash(),
            )
            .await
            .unwrap_or(0);

        let first_token_bitmask = req
            .token_mask
            .as_ref()
            .and_then(|m| m.allowed_token_bitmask("", self.vocab_size));
        let prefill_req = PdPrefillRequest {
            decode_instance_id: self.instance_id,
            prompt_tokens: req.prompt_tokens.clone(),
            vision_images: req
                .vision_images
                .iter()
                .map(PdVisionImageWire::from_input)
                .collect(),
            mrope_positions: req.mrope_positions.clone(),
            mrope_position_delta: req.mrope_position_delta,
            sampling: PdSamplingWire::from_params(&req.sampling),
            first_token_bitmask,
            decode_cached_blocks,
        };

        let prefill_resp = tokio::select! {
            res = cfg.transport.prefill(&peer_url, prefill_req) => match res {
                Ok(r) => r,
                Err(e) => {
                    warn!(seq_id = req.id, %peer_url, error = %e, "PD remote prefill failed");
                    self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                    send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                    return;
                }
            },
            _ = wait_until_cancelled(&req.cancel, &req.tx) => return,
        };

        if req.cancel.is_cancelled() || req.tx.is_closed() {
            let _ = cfg
                .transport
                .release(
                    &peer_url,
                    PdReleaseRequest {
                        xfer_id: prefill_resp.xfer_id,
                    },
                )
                .await;
            return;
        }

        let peer_conn = self.get_or_create_decode_peer(&peer_url);
        if *peer_conn.connected_prefill_instance_id.read() != Some(prefill_resp.prefill_instance_id)
        {
            match self.ensure_peer_connected(&peer_url, true).await {
                Ok(new_pid) => peer_id = new_pid,
                Err(e) => {
                    warn!(seq_id = req.id, %peer_url, error = %e, "PD reconnect after Prefill restart failed");
                    let _ = cfg
                        .transport
                        .release(
                            &peer_url,
                            PdReleaseRequest {
                                xfer_id: prefill_resp.xfer_id,
                            },
                        )
                        .await;
                    self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                    send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                    return;
                }
            }
        }

        self.metrics
            .last_prefill_ms_bits
            .store(prefill_resp.prefill_ms.to_bits(), Ordering::Relaxed);

        let first_is_eos = self.eos_token_ids.contains(&prefill_resp.first_token)
            || req
                .sampling
                .stop_token_ids
                .contains(&prefill_resp.first_token);
        if first_is_eos || req.sampling.max_tokens == 1 {
            let _ = cfg
                .transport
                .release(
                    &peer_url,
                    PdReleaseRequest {
                        xfer_id: prefill_resp.xfer_id,
                    },
                )
                .await;
            let text_delta = if first_is_eos {
                String::new()
            } else {
                decode_single_token(&self.tokenizer, prefill_resp.first_token)
            };
            let _ = req.tx.send(TokenOutput {
                token_id: prefill_resp.first_token,
                text_delta,
                finish_reason: Some(if first_is_eos {
                    FinishReason::Stop
                } else {
                    FinishReason::Length
                }),
                prompt_tokens: prompt_len,
                cached_tokens: prefill_resp.prefill_cached_tokens,
                completion_tokens: 1,
                logprob_info: prefill_resp.first_logprob.map(TokenLogprobInfo::from),
                matched_stop: None,
                telemetry: None,
            });
            self.metrics
                .zero_xfer_completions
                .fetch_add(1, Ordering::Relaxed);
            return;
        }

        let reserve_t0 = Instant::now();
        let (xfer_guard, reservation) = loop {
            if req.cancel.is_cancelled() || req.tx.is_closed() {
                let _ = cfg
                    .transport
                    .release(
                        &peer_url,
                        PdReleaseRequest {
                            xfer_id: prefill_resp.xfer_id,
                        },
                    )
                    .await;
                return;
            }
            let guard = peer_conn.xfer_lock.clone().lock_owned().await;
            if req.cancel.is_cancelled() || req.tx.is_closed() {
                drop(guard);
                let _ = cfg
                    .transport
                    .release(
                        &peer_url,
                        PdReleaseRequest {
                            xfer_id: prefill_resp.xfer_id,
                        },
                    )
                    .await;
                return;
            }
            let spec = PdDecodeReserveSpec {
                seq_id: req.id,
                prompt_tokens: req.prompt_tokens.clone(),
                vision_images: req.vision_images.clone(),
                lora_hash: req.lora_hash(),
                src_parities: prefill_resp.block_parities.clone(),
            };
            match self.cmd_reserve_decode(spec).await {
                Ok(PdReserveOutcome::Reserved(res)) => break (guard, res),
                Ok(PdReserveOutcome::Busy(_)) => {
                    drop(guard);
                    if reserve_t0.elapsed() >= Duration::from_secs(45) {
                        let _ = cfg
                            .transport
                            .release(
                                &peer_url,
                                PdReleaseRequest {
                                    xfer_id: prefill_resp.xfer_id,
                                },
                            )
                            .await;
                        self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                        send_terminal(&req.tx, prompt_len, 0, FinishReason::CapacityExceeded);
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(15)).await;
                }
                Ok(PdReserveOutcome::Fatal(err)) | Err(err) => {
                    drop(guard);
                    warn!(seq_id = req.id, error = %err, "PD Decode reservation failed");
                    let _ = cfg
                        .transport
                        .release(
                            &peer_url,
                            PdReleaseRequest {
                                xfer_id: prefill_resp.xfer_id,
                            },
                        )
                        .await;
                    self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                    send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                    return;
                }
            }
        };

        let Some(local_tr) = self.local_transport.as_ref().cloned() else {
            drop(xfer_guard);
            self.cmd_abort_decode_reserve(req.id).await;
            let _ = cfg
                .transport
                .release(
                    &peer_url,
                    PdReleaseRequest {
                        xfer_id: prefill_resp.xfer_id,
                    },
                )
                .await;
            send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
            return;
        };
        let include_dspark = prefill_resp.has_dspark_ctx && local_tr.has_dspark();
        let recv_vblocks = reservation.delta_block_ids.clone();
        let d_slot = reservation.state_slot;
        let send_req = PdSendRequest {
            decode_instance_id: self.instance_id,
            xfer_id: prefill_resp.xfer_id,
            start_logical_block: reservation.cached_blocks,
            total_blocks: prefill_resp.total_blocks,
            include_dspark,
        };
        let recv_fut = tokio::task::spawn_blocking(move || {
            local_tr.transfer_kv_and_slot(peer_id, false, d_slot, include_dspark, &recv_vblocks)
        });
        let send_fut = cfg.transport.send(&peer_url, send_req);
        let (recv_res, send_res) = tokio::join!(recv_fut, send_fut);
        drop(xfer_guard);

        let recv_report = match (recv_res, send_res) {
            (Ok(Ok(rep)), Ok(_)) => rep,
            (r, s) => {
                let recv_err_msg = match r {
                    Ok(Ok(_)) => "ok".to_string(),
                    Ok(Err(e)) => e.to_string(),
                    Err(je) => format!("join error: {je}"),
                };
                warn!(
                    seq_id = req.id,
                    %peer_url,
                    recv_err = %recv_err_msg,
                    send_err = ?s.err(),
                    "PD IB RDMA KV transfer failed; aborting reservation"
                );
                self.cmd_abort_decode_reserve(req.id).await;
                *peer_conn.connected_prefill_instance_id.write() = None;
                self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                return;
            }
        };

        self.metrics
            .transfers_completed
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .transfer_bytes_total
            .fetch_add(recv_report.total_bytes, Ordering::Relaxed);
        self.metrics
            .decode_prefix_cached_blocks
            .fetch_add(reservation.cached_blocks as u64, Ordering::Relaxed);
        self.metrics
            .decode_delta_blocks
            .fetch_add(reservation.delta_block_ids.len() as u64, Ordering::Relaxed);
        self.metrics
            .last_xfer_ms_bits
            .store(recv_report.elapsed_ms.to_bits(), Ordering::Relaxed);

        let activate_spec = PdActivateDecodeSpec {
            seq_id: req.id,
            req,
            first_token: prefill_resp.first_token,
            first_logprob: prefill_resp.first_logprob.map(TokenLogprobInfo::from),
            initial_drafts: prefill_resp.initial_drafts,
            prefill_cached_tokens: prefill_resp.prefill_cached_tokens,
        };
        if let Err(e) = self.cmd_activate_decode(activate_spec).await {
            warn!(error = %e, "PD Decode activation failed");
            self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
        }
    }

    async fn cmd_peek_prefix(
        &self,
        prompt_tokens: Vec<i32>,
        vision_images: Vec<VisionImageInput>,
        lora_hash: u64,
    ) -> Result<usize> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::PeekPrefix {
                prompt_tokens,
                vision_images,
                lora_hash,
                reply_tx,
            })))?;
        Ok(reply_rx.await.unwrap_or(0))
    }

    async fn cmd_reserve_decode(
        &self,
        spec: PdDecodeReserveSpec,
    ) -> std::result::Result<PdReserveOutcome, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::ReserveDecode {
                spec,
                reply_tx,
            })))
            .map_err(|e| e.to_string())?;
        reply_rx
            .await
            .map_err(|_| "Decode scheduler dropped during PdReserveDecode".to_string())
    }

    async fn cmd_abort_decode_reserve(&self, seq_id: u64) {
        let (reply_tx, reply_rx) = oneshot::channel();
        if self
            .shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::AbortDecodeReserve {
                seq_id,
                reply_tx,
            })))
            .is_ok()
        {
            let _ = reply_rx.await;
        }
    }

    async fn cmd_activate_decode(&self, spec: PdActivateDecodeSpec) -> Result<()> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::ActivateDecode {
                spec,
                reply_tx,
            })))?;
        reply_rx
            .await
            .context("Decode scheduler dropped during PdActivateDecode")?
    }
}

fn send_terminal(
    tx: &tokio::sync::mpsc::UnboundedSender<TokenOutput>,
    prompt_tokens: usize,
    cached_tokens: usize,
    reason: FinishReason,
) {
    let _ = tx.send(TokenOutput {
        token_id: -1,
        text_delta: String::new(),
        finish_reason: Some(reason),
        prompt_tokens,
        cached_tokens,
        completion_tokens: 0,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    });
}

fn decode_single_token(tokenizer: &OnecatTokenizer, tok: i32) -> String {
    if tok < 0 {
        return String::new();
    }
    let (raw, bytes) = decode_token_with_raw_bytes(tokenizer, tok as u32);
    match bytes {
        Some(b) => String::from_utf8_lossy(&b).into_owned(),
        None => match raw.as_str() {
            "<think>" | "</think>" | "<tool_call>" | "</tool_call>" | "[THINK]" | "[/THINK]"
            | "[TOOL_CALLS]" | "[ARGS]" | "[CALL_ID]" => raw,
            _ => String::new(),
        },
    }
}

async fn wait_until_cancelled(
    cancel: &CancellationToken,
    tx: &tokio::sync::mpsc::UnboundedSender<TokenOutput>,
) {
    loop {
        if cancel.is_cancelled() || tx.is_closed() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Resolves the target Prefill peer URL for a Decode request, restricting `X-Onecat-Pd-Prefill`
/// hints strictly to the configured `--pd-prefill` allowlist so untrusted headers cannot trigger
/// SSRF, leak `--api-key` credentials, or grow `decode_peers` without bound.
fn resolve_prefill_peer(
    peers: &[String],
    rr_cursor: &std::sync::atomic::AtomicUsize,
    preferred: Option<&str>,
) -> String {
    if let Some(pref) = preferred {
        let norm = pref.trim().trim_end_matches('/');
        if !norm.is_empty() {
            if peers.iter().any(|p| p == norm) {
                return norm.to_string();
            }
            warn!(
                preferred_peer = %norm,
                "ignoring unconfigured X-Onecat-Pd-Prefill peer URL"
            );
        }
    }
    let idx = rr_cursor.fetch_add(1, Ordering::Relaxed) % peers.len().max(1);
    peers.get(idx).cloned().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::resolve_prefill_peer;

    #[test]
    fn select_prefill_peer_allows_only_configured_peers() {
        let peers = vec![
            "http://10.0.0.1:18000".to_string(),
            "http://10.0.0.2:18000".to_string(),
        ];
        let rr = AtomicUsize::new(0);

        assert_eq!(
            resolve_prefill_peer(&peers, &rr, Some("http://10.0.0.2:18000/")),
            "http://10.0.0.2:18000"
        );
        // Unconfigured / attacker-supplied URL must never be dialed; falls back to round-robin.
        assert_eq!(
            resolve_prefill_peer(&peers, &rr, Some("http://169.254.169.254:80")),
            "http://10.0.0.1:18000"
        );
        assert_eq!(
            resolve_prefill_peer(&peers, &rr, Some("https://evil.example/steal")),
            "http://10.0.0.2:18000"
        );
    }
}
