# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub Security Advisories for this repository:

- **Private Advisory Form**: <https://github.com/1CatAI/1CatRT/security/advisories/new>

Do **not** open public GitHub issues, pull requests, or discussions for suspected security vulnerabilities.

When submitting a report, please include:

- Affected version (`onecat --version`) and commit SHA.
- Deployment topology (single-node TP vs. multi-node PP, HTTP flags, Docker vs. bare metal).
- Minimal reproduction steps, request payloads, or crash logs.
- Your assessment of impact and any suggested mitigation.

## Supported Versions

| Version / Branch | Architecture | Security Support |
| --- | --- | --- |
| `2.0.x` (`main`) | Pure-Rust 2024 `onecat` + AOT SM70 CUDA `lib1cat_sm70.so` (ABI `20302`) | Active security fixes |
| `1.6.x` (`release/v1.6`, tag `v1.6.1`) | Archived legacy V1 (Python/PyTorch) | Read-only archive; no security updates |

## Threat Model & Hardening Guidelines

1CatRT (formerly 1Cat-vLLM V2) ships as a single native Rust executable (`onecat`) paired with an AOT-compiled SM70 shared library (`lib1cat_sm70.so`), with zero Python runtime and zero pickle deserialization. Operators deploying `onecat serve` or `onecat router` should apply the following boundaries:

1. **HTTP / SSE API Exposure (`onecat-serve`)**
   - Always configure `--api-key` and terminate TLS behind a reverse proxy or private network mesh when serving beyond `127.0.0.1`. Mutating admin/control endpoints (`/v1/sleep`, `/v1/wake`, `/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, and router `/v1/router/workers`) fail closed with HTTP 403 unless `--api-key` is configured.
   - Restrict `--cors-allow-origin` (pass `none` or an explicit origin instead of the default `*`) in browser-reachable deployments.
   - Keep request guardrails bounded (`--max-body-mb`, `--max-queue-depth`, `--request-timeout-s`) to mitigate memory and queue exhaustion.
2. **Multimodal Media Fetching (`onecat-vision`)**
   - Local `file://` media reads are **disabled by default**. Only enable `--allowed-local-media-path` for dedicated, read-only upload directories.
   - Remote `http(s)://` fetches to loopback and private RFC1918 networks are **blocked by default** to prevent SSRF. Do not pass `--allow-private-media-urls` unless the serving host is isolated.
3. **Multi-Node Pipeline Parallelism (`--pp > 1`) & Disaggregated PD (`--pd-role`)**
   - Inter-stage TCP rendezvous (`--pp-master`), InfiniBand/NCCL activation/KV transfers, and internal `/v1/internal/pd/*` endpoints assume a trusted, isolated cluster network (and should additionally configure `--api-key`). Never expose `--pp-master` or PD cluster nodes directly to untrusted networks. Decode nodes only honor `X-Onecat-Pd-Prefill` hints matching their configured `--pd-prefill` allowlist.
4. **Model Artifacts & Templates**
   - Treat untrusted `.safetensors`, `.gguf`, `.1cw` packs, `tokenizer.json`, and `chat_template.jinja` files as untrusted inputs. Verify checksums from trusted sources before loading or packing.

## Severity Classification

Maintainers triage reports using CVSS v3.1 guidelines and real-world exploitability:

- **CRITICAL (CVSS >= 9.0)**: Unauthenticated remote code execution, memory corruption leading to host/GPU compromise, or full authentication bypass on default serving configurations.
- **HIGH (CVSS 7.0 – 8.9)**: Arbitrary local file read/SSRF bypassing media allowlists, privilege escalation in multi-node serving, or authenticated RCE.
- **MODERATE (CVSS 4.0 – 6.9)**: Remote denial of service (server panic, unbounded memory/KV allocation, or deadlocked scheduler) from crafted HTTP requests.
- **LOW (CVSS < 4.0)**: Minor information disclosure, local-only issues requiring privileged host access, or non-exploitable edge cases.

## Triage & Disclosure Process

1. Maintainers aim to acknowledge private reports within **5 business days**.
2. Confirmed issues are investigated privately, patched on a staging branch, and released with a coordinated GitHub Security Advisory.
3. Credit is given to reporters upon publication unless anonymity is requested.
