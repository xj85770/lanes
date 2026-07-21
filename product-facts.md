# Lanes product facts

Verified 2026-07-19.

- The reference screenshot is the open-source `tonyd2wild/2Wild-Coding-Agent-Latency-Monitor` project.
- Upstream is MIT licensed and deliberately small: Python standard library plus one static HTML file.
- Upstream supports parallel OpenAI-compatible streaming requests, per-run TTFT/live tok/s/E2E/token counts, aggregate throughput, cancellation, and optional hardware metrics.
- Upstream is a benchmark monitor, not a persistent multi-conversation chat client.
- ERI is a XAV harness/profile, not a model. Lanes therefore excludes the `eri` registry alias from model seats.
- Local XAV has streaming model events and durable sessions, but its architecture is explicitly a single-writer agent engine and its browser face includes residency and agent-control workflows.

## Product decision

Keep this repository separate from ERI and XAV. Reuse the upstream streaming/metrics idea, read the existing XAV model registry, and make each visible lane an independent conversation. Treat metrics as fixed interaction chrome, never a secondary analytics view.

## First-draft scope

- Four concurrent lanes by default; one to six selectable.
- Independent model, raw-model/open-harness mode, residency, conversation, send, and stop controls per lane.
- Live TTFT, decode tok/s, output tokens, E2E, and aggregate tok/s always visible.
- Browser-local persistence for lane histories and settings.
- No framework and no third-party runtime dependencies.
- Bind to localhost by default.

## Source

- https://github.com/tonyd2wild/2Wild-Coding-Agent-Latency-Monitor
