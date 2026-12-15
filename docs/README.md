# 1Cat-vLLM 2.3.0 Documentation

**1Cat-vLLM V2** is a pure-Rust 2024 + zero-PyTorch AOT CUDA 12.8 inference engine engineered specifically for **NVIDIA Tesla V100 (SM70)**. It pairs a single native executable (`onecat`) with an AOT-compiled SM70 kernel library (`lib1cat_sm70.so`, ABI `20300`).

> Legacy Python/PyTorch V1 (`v1.6.1`) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

## Documentation Map

### Users & Operators
- **[README (English)](../README.md)** · **[中文 README](../README.zh-CN.md)** — Quick start, capabilities, verification status matrix, and packaging.
- **[SM70 (Tesla V100) Deployment Guide](sm70_deployment_guide.md)** — Production serving with `onecat`, Docker, multi-node `PP4×TP4`, Engram/DSpark sidecars, and 1Cat Studio integration.
- **[Release Notes (2.3.0)](../RELEASE.md)** — What's new in 2.3.0, migration from V1 (`v1.6.1`), upgrade, and rollback procedures.
- **[Security Policy](../SECURITY.md)** — Private vulnerability reporting, V2 threat model, and API/media hardening.

### Contributors & Kernel/Model Engineers
- **[Contributing Overview](../CONTRIBUTING.md)** & **[Developer Guide](contributing/README.md)** — Local build/test/audit workflow, CI gates, DCO sign-off, and AI contribution rules.
- **[1Cat V2 Architecture Constitution](contributing/1cat-v2-architecture.md)** — 6-layer acyclic stack, C ABI rules, LOC caps, zero-`unsafe`/zero-panic invariants, and operator/model contracts.
- **[V2 Codebase Guide & Roadmap (中文)](design/v2-codebase-guide-and-roadmap.md)** — Full workspace navigation, reusable `blocks/*` catalog, 8 kernel capability families, and onboarding checklists.
- **[Runtime Acceptance Contract](contributing/1cat-development.md)** — Root-cause-driven experimentation, bounded numerical tolerances, and Track A/B evidence rules.
- **[Agent Instructions](../AGENTS.md)** & **[Editing Agent Instructions](contributing/editing-agent-instructions.md)** — Rules for AI-assisted contributions and keeping agent docs lean.
