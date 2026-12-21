# Roadmap

Each milestone ends with reproducible commands, raw measurements, a short analysis, and an explicit go/no-go decision for the next stage.

## Current experiment queue

- E001 — [draft #2](https://github.com/admud/open-model-lab/pull/2): pinned 0.5B single-stream cache A/B and optional synthetic LoRA smoke test. Offline synthetic harness checks passed; local execution and review pending.
- E002 — proposed: bilingual synthetic supplier-spec extraction, base versus LoRA with disjoint blind test; design only until E001 baseline is measured.
- E003 — later research candidate: local video generation with Wan2.1. Separate license, hardware and cost review; not part of E001/E002.

See [EXPERIMENTS](EXPERIMENTS.md) for evidence, exact gates and next decisions.

## Phase 1 — Understand inference

- [ ] Select permissively licensed 0.5B–1.5B and 7B–9B instruct models
- [ ] Trace tokenization, embeddings, transformer blocks, logits, and sampling
- [ ] Implement a transparent autoregressive generation loop
- [ ] Compare generation with and without a KV cache
- [ ] Measure time to first token, inter-token latency, throughput, and memory

## Phase 2 — Serve the model

- [ ] Package the model runtime in a reproducible GPU container
- [ ] Serve an OpenAI-compatible API with vLLM
- [ ] Add streaming, cancellation, timeouts, and concurrent clients
- [ ] Compare vLLM with SGLang on the same workload

## Phase 3 — Optimize inference

- [ ] Benchmark static and continuous batching
- [ ] Characterize KV-cache capacity and eviction behavior
- [ ] Compare BF16, FP8, and weight-only quantization where supported
- [ ] Explore scheduling, prefix caching, speculative decoding, and context length
- [ ] Report speed, quality, GPU memory, utilization, and cost trade-offs

## Phase 4 — Build the application plane

- [ ] Add FastAPI, users, sessions, chat history, and streaming orchestration
- [ ] Add PostgreSQL, Redis, migrations, caching, rate limits, and quotas
- [ ] Add structured errors, retries, idempotency, and audit events
- [ ] Build conversation creation, messaging, streaming, and history management in the web app

## Phase 5 — Add knowledge and actions

- [ ] Ingest, parse, chunk, embed, and version documents
- [ ] Evaluate retrieval independently from answer generation
- [ ] Add citations and document-level access control
- [ ] Define typed tools with allowlists, timeouts, and least-privilege credentials
- [ ] Build a bounded, observable agent loop
- [ ] Test direct and indirect prompt injection

## Phase 6 — Evaluate and operate

- [ ] Version a representative evaluation dataset
- [ ] Measure answer quality, retrieval quality, latency, errors, and token usage
- [ ] Collect GPU, queue, cache, database, and cost telemetry
- [ ] Add dashboards, alerts, traces, and experiment comparisons
- [ ] Run failure drills for model, database, cache, retrieval, and tool outages

## Phase 7 — Deploy and load test

- [ ] Deploy the application plane to a CPU host and inference to a rented GPU
- [ ] Use private service communication, TLS, secret management, and backups
- [ ] Generate realistic concurrent and burst traffic
- [ ] Locate bottlenecks and improve throughput, latency, utilization, and cost

## Phase 8 — Scale and automate

- [ ] Add multiple model replicas and request routing
- [ ] Explore tensor, pipeline, and data parallel inference
- [ ] Test multi-GPU and multi-node failure behavior
- [ ] Add CI, image and model versioning, evaluation gates, deployment, and rollback
- [ ] Publish the final architecture, benchmark report, and operating guide

## Explicit non-goals for the initial milestones

- Training a foundation model
- Kubernetes before multiple replicas require orchestration
- A complex microservice topology
- An elaborate chat interface
- Supporting every model family or GPU provider
- Unrestricted tools or arbitrary code execution
