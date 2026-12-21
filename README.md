# Open Model Lab

Build the complete production system around an open-weights language model, from a transparent token-generation loop to distributed inference.

This repository is a hands-on AI systems curriculum and a working reference implementation. Every milestone should produce a runnable feature, a reproducible experiment, measurements, and a written conclusion.

> **Status:** Foundation scaffold. The first local inference/LoRA harness is under independent review in [draft PR #2](https://github.com/admud/open-model-lab/pull/2). Only offline synthetic checks have run; no GPU benchmark or fine-tuning result is claimed.

## What we will build

- A transparent PyTorch inference path that exposes tokenization, attention, logits, sampling, and KV caching
- An OpenAI-compatible vLLM server with streaming and concurrent request handling
- A multi-user chat application with authentication, history, limits, and data isolation
- Document ingestion and retrieval-augmented generation
- Restricted tool calling and an observable agent loop
- Evaluation suites for quality, retrieval, latency, safety, and cost
- Load tests, multi-replica serving, distributed inference, deployment automation, and rollback

The complete sequence is maintained in [the roadmap](./docs/ROADMAP.md). Use the [work split and release gates](./docs/WORK_SPLIT.md) and [experiment log](./docs/EXPERIMENTS.md) as the shared handoff between independent development sessions.

## Learning method

For each systems question:

1. Establish a baseline.
2. Form a falsifiable hypothesis.
3. Change one meaningful variable.
4. Measure quality, latency, throughput, memory, and cost as applicable.
5. Record the result, including failed experiments.

Tutorials and external references are used after we have characterized the problem ourselves.

## Planned architecture

```text
Browser
  -> Next.js web app
  -> FastAPI application API
       -> PostgreSQL / pgvector
       -> Redis
       -> object storage
       -> private model endpoint
            -> vLLM or SGLang
            -> open-weights model on rented GPUs
```

The application and inference planes remain separate so they can be deployed, secured, measured, and scaled independently.

## Current stack

- Next.js, React, TypeScript, and Tailwind CSS
- Supabase client and local Supabase tooling

Planned additions are introduced only at the milestone that needs them: Python, PyTorch, Transformers, FastAPI, vLLM, PostgreSQL/pgvector, Redis, OpenTelemetry, Prometheus, Grafana, and load-testing tools.

## Run locally

Requirements: Node.js 20+ and npm.

```bash
git clone https://github.com/admud/open-model-lab.git
cd open-model-lab
cp .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`.

## Project principles

- Measure before optimizing.
- Prefer a simple deployment until scale proves it inadequate.
- Keep model servers private; expose inference through the application API.
- Treat prompts, retrieved documents, and tool outputs as untrusted input.
- Version models, prompts, datasets, evaluations, and infrastructure together.
- Make costs observable and automatically terminate idle GPU capacity.

## Contributing

The project is intentionally experiment-driven. Read [CONTRIBUTING.md](./CONTRIBUTING.md) before opening an issue or pull request. Security issues should follow [SECURITY.md](./SECURITY.md).

## License

Apache License 2.0. See [LICENSE](./LICENSE).
