// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Reqwest HTTP Transport Implementing `onecat_engine::PdPrefillTransport`.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use onecat_engine::{
    PdBoxFuture, PdHandshakeRequest, PdHandshakeResponse, PdPrefillRequest, PdPrefillResponse,
    PdPrefillTransport, PdReleaseRequest, PdSendRequest, PdSendResponse, PdStatusSnapshot,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::pd_wire_bin::{PD_PREFILL_BIN_CONTENT_TYPE, encode_pd_prefill_bin};

/// HTTP client speaking `/v1/internal/pd/{handshake,prefill,send,release}` to Prefill clusters.
pub struct HttpPdPrefillTransport {
    client: reqwest::Client,
    api_key: Option<String>,
    prefill_timeout: Duration,
}

impl HttpPdPrefillTransport {
    pub fn new(api_key: Option<String>, prefill_timeout: Duration) -> Result<Self> {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .tcp_nodelay(true)
            .tcp_keepalive(Duration::from_secs(30))
            .pool_max_idle_per_host(64)
            .build()
            .context("failed building HTTP client for PD transport")?;
        Ok(Self {
            client,
            api_key: api_key.filter(|s| !s.trim().is_empty()),
            prefill_timeout: prefill_timeout.max(Duration::from_secs(30)),
        })
    }

    async fn post_json<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        peer_url: &str,
        path: &str,
        timeout: Duration,
        body: &Req,
    ) -> Result<Resp> {
        let url = format!("{}{}", peer_url.trim_end_matches('/'), path);
        let mut rb = self.client.post(&url).timeout(timeout).json(body);
        if let Some(ref key) = self.api_key {
            rb = rb.bearer_auth(key);
        }
        let resp = rb
            .send()
            .await
            .with_context(|| format!("PD HTTP request POST {url} failed"))?;
        let status = resp.status();
        if !status.is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            bail!("PD HTTP POST {url} returned {status}: {err_text}");
        }
        resp.json::<Resp>()
            .await
            .with_context(|| format!("PD HTTP POST {url} returned invalid JSON"))
    }

    async fn post_json_empty<Req: Serialize>(
        &self,
        peer_url: &str,
        path: &str,
        timeout: Duration,
        body: &Req,
    ) -> Result<()> {
        let url = format!("{}{}", peer_url.trim_end_matches('/'), path);
        let mut rb = self.client.post(&url).timeout(timeout).json(body);
        if let Some(ref key) = self.api_key {
            rb = rb.bearer_auth(key);
        }
        let resp = rb
            .send()
            .await
            .with_context(|| format!("PD HTTP request POST {url} failed"))?;
        let status = resp.status();
        if !status.is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            bail!("PD HTTP POST {url} returned {status}: {err_text}");
        }
        Ok(())
    }
}

impl PdPrefillTransport for HttpPdPrefillTransport {
    fn probe_ready<'a>(&'a self, peer_url: &'a str) -> PdBoxFuture<'a, ()> {
        Box::pin(async move {
            let url = format!("{}/v1/internal/pd/status", peer_url.trim_end_matches('/'));
            let mut rb = self.client.get(&url).timeout(Duration::from_secs(5));
            if let Some(ref key) = self.api_key {
                rb = rb.bearer_auth(key);
            }
            let resp = rb
                .send()
                .await
                .with_context(|| format!("PD pre-flight GET {url} failed"))?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = resp.text().await.unwrap_or_default();
                bail!("PD pre-flight GET {url} returned {status}: {err_text}");
            }
            let snap: PdStatusSnapshot = resp
                .json()
                .await
                .with_context(|| format!("PD pre-flight GET {url} returned invalid JSON"))?;
            if snap.role != "prefill" {
                bail!(
                    "PD pre-flight GET {url} returned role {:?}, expected \"prefill\"",
                    snap.role
                );
            }
            Ok(())
        })
    }

    fn handshake<'a>(
        &'a self,
        peer_url: &'a str,
        req: PdHandshakeRequest,
    ) -> PdBoxFuture<'a, PdHandshakeResponse> {
        Box::pin(async move {
            self.post_json(
                peer_url,
                "/v1/internal/pd/handshake",
                Duration::from_secs(120),
                &req,
            )
            .await
        })
    }

    fn prefill<'a>(
        &'a self,
        peer_url: &'a str,
        req: PdPrefillRequest,
    ) -> PdBoxFuture<'a, PdPrefillResponse> {
        Box::pin(async move {
            let url = format!("{}/v1/internal/pd/prefill", peer_url.trim_end_matches('/'));
            let body = encode_pd_prefill_bin(&req)?;
            let mut rb = self
                .client
                .post(&url)
                .timeout(self.prefill_timeout)
                .header(reqwest::header::CONTENT_TYPE, PD_PREFILL_BIN_CONTENT_TYPE)
                .body(body);
            if let Some(ref key) = self.api_key {
                rb = rb.bearer_auth(key);
            }
            let resp = rb
                .send()
                .await
                .with_context(|| format!("PD HTTP request POST {url} failed"))?;
            let status = resp.status();
            if !status.is_success() {
                let err_text = resp.text().await.unwrap_or_default();
                bail!("PD HTTP POST {url} returned {status}: {err_text}");
            }
            resp.json::<PdPrefillResponse>()
                .await
                .with_context(|| format!("PD HTTP POST {url} returned invalid JSON"))
        })
    }

    fn send<'a>(
        &'a self,
        peer_url: &'a str,
        req: PdSendRequest,
    ) -> PdBoxFuture<'a, PdSendResponse> {
        Box::pin(async move {
            self.post_json(
                peer_url,
                "/v1/internal/pd/send",
                Duration::from_secs(120),
                &req,
            )
            .await
        })
    }

    fn release<'a>(&'a self, peer_url: &'a str, req: PdReleaseRequest) -> PdBoxFuture<'a, ()> {
        Box::pin(async move {
            self.post_json_empty(
                peer_url,
                "/v1/internal/pd/release",
                Duration::from_secs(15),
                &req,
            )
            .await
        })
    }
}
