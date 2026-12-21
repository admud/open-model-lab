<!-- BEGIN:nextjs-agent-rules -->

# This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

## Project: open-model-lab

A production-grade open-weights LLM systems lab, from token inference to distributed serving.

## Stack

- Current: Next.js, TypeScript, Tailwind CSS, Supabase tooling
- Planned by milestone: Python, PyTorch, Transformers, FastAPI, vLLM/SGLang, PostgreSQL/pgvector, Redis, OpenTelemetry

## Conventions

- Every performance change needs a reproducible baseline and comparison.
- Use the shared experiments Supabase (`smrgveitlnwycmawbjiu`) with the SQL-safe `open_model_lab_` table prefix.
- Keep the application and model-serving planes independently deployable.
- Do not expose the inference server directly to the public internet.
- Deploy target: VPS/containerized CPU application plane plus rented GPU inference plane.
- Repo: `admud/open-model-lab`.

## Session handoff

- Read [WORK_SPLIT](./docs/WORK_SPLIT.md) and [EXPERIMENTS](./docs/EXPERIMENTS.md), plus current issues, PRs and commits, before starting new work.
- Work in an isolated branch/worktree; respect the current owner and don't overwrite another session's work. Keep CPU checks separate from GPU execution. The research coordinator does not operate the local GPU workstation.
- Do not launch paid compute, download weights, upload artifacts or merge without the project maintainer's applicable authorization. Keep all claims scoped to completed measurements; CPU synthetic tests do not establish GPU performance.
- Public artifacts must be sanitized and rights-cleared; no private supplier/client data, personal details, credentials, model weights or generated media.
