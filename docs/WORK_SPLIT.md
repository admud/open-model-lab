# Work split and experiment release gates

This is the common handoff for independent research, local development, and review sessions. Before starting: read the latest issue, PR status, commit, test results, this file and [EXPERIMENTS](EXPERIMENTS.md). The repository is the source of truth for shared plans and measured results; use private channels for account details and commercial material.

## Roles

| Role | Responsible for | Boundary |
|---|---|---|
| Research coordinator | Prioritize opportunities, write falsifiable scopes, inspect existing work, update the experiment log, prepare draft PRs and track blockers | Does not operate or access the local GPU workstation; asks the maintainer for decisions only when needed. |
| Experiment operator (existing local Windows coding sessions) | Own local RTX 3080 10 GB execution, approved Hugging Face snapshots, driver/runtime checks, actual GPU measurements, training runs, failures and local results | No external data or tooling without applicable rights and maintainer approval. No remote fallback. The coordinator does not need workstation access. |
| CPU/independent reviewer (Codex Cloud or equivalent) | Read exact candidate commits, small deterministic CPU/offline tests, reproducibility and adversarial review, inspect diff and measurement validity | No automatic policy changes, real GPU claims, cloud charges, or merge. |
| Maintainer | Decide scope, authorize downloads and spend limits where needed, review branches/results, approve merges and public release | Keeps private source materials, budgets and accounts outside the public repository. |

One active owner per experiment. Use separate branches/worktrees for parallel work, pin the base commit, and check open PRs before editing. Do not merge or overwrite another session's work on the strength of a chat status. The operator records the run; the reviewer independently checks it. A draft PR or green CPU unit test does not establish real-world performance.

## 1. Register a run before executing

- Stable experiment ID, hypothesis, baseline and one treatment variable; commit, branch and worktree.
- Exact model ID/revision, weight file(s) and hashes, quantization/precision, license, tokenizer, code/library versions, dataset/split hashes, prompt and decoding configuration, seed, context, batch/concurrency, warmups, repeats and expected outputs.
- Device and memory, driver/runtime, host resource contention and thermal/power settings. Record actual observed utilization and memory including allocator vs device-wide measurements.
- Define quality/latency/memory thresholds and a stop rule before testing. Keep failed and incomplete runs; report why.

For paired experiments, use the same hardware, model, workload and generation configuration in both arms; single stream by default. Warm both, balance order, record actual token IDs/count/EOS, measure synchronized token latency and peak memory; if output differs mark the pairs non-comparable for speedup. The methodology reference is [sudoingX/qwen38-mtp](https://github.com/sudoingX/qwen38-mtp); those community numbers are not our numbers.

For tuning, record adapter config, trainable parameters, optimizer, learning rate, steps, token budget, loss, wall time and peak memory. Separate training and held-out evaluation by source/template as appropriate, and test base and adapter on the same blind holdout with the same decode settings. Do not tune on holdout feedback.

## 2. Local first; rented GPU only by separate approval

Start with a small licensed model on the local RTX 3080 10 GB, inspect available memory (including competing desktop workloads), and stop on OOM/unsupported precision/runtime rather than silently switching devices. Keep runtime services private. Record the device name and actual capacity in each result; the target hardware alone is not evidence that a run happened there.

A rented GPU (e.g. RunPod) is optional after a local baseline or an evidenced capacity gap. The maintainer approves the run and maximum compute **and** storage/egress cost in advance. Use exact image/model revisions, timed termination/watchdog and separately accounted persistence. Before deleting any approved disposable instance or storage, export the raw logs and result manifests to an authorized destination, verify their hashes/readability and confirm no needed artifacts or running work would be lost. Do not silently launch, renew, or destroy paid resources. Record actual cost and any idle time; local energy cost is unknown unless measured.

## 3. Record and review

Store rights-cleared, sanitized, machine-readable raw results (JSON/JSONL or CSV with stable per-run IDs) and a short analysis. Include exact commands, provenance, measurement units, quality results, failure modes and comparisons. Record checks as executed vs pending and explicitly distinguish synthetic fixture data, inference and training results. No screenshots alone as proof. Raw outputs may also contain identifiers; inspect before any public commit.

Do not commit personal or client data, private supplier documents, credentials or account details, generated secrets, unpublished commercial strategy, model weights, checkpoints or generated videos. Do not train on vendor-supplied outputs/data without permission and applicable license. No speculative results presented as proven. Keep draft X/LinkedIn copy, language-learning work and other private publishing workflows separate from this repository. Public posts should be prepared only from independently verified, sanitized results and approved in their own publishing workflow.

See [CONTRIBUTING](../CONTRIBUTING.md) and [EXPERIMENTS](EXPERIMENTS.md).