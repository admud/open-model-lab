# Experiment log

This is the shared record for scopes, artifact provenance, measurements, review status and next decisions. A new run must follow [WORK_SPLIT](WORK_SPLIT.md). Use measured, proposed, synthetic-only, blocked or not run as explicit states. Dates are UTC; no production data.

## E001 — Local single-stream inference and adapter smoke test

**Status:** implementation branch [draft PR #2](https://github.com/admud/open-model-lab/pull/2), head `fb417395cb79f1a544e4973eb3772c5a159aa094`, base `3703fc00e8ca8fd3155feae2f7ebba374c93b7ca`. Latest checked 21 Dec 2026: open draft; no submitted reviews, discussion comments, workflow runs or commit statuses returned by GitHub. No merged runtime, actual GPU measurement, model download or LoRA training.

| Item | Registered design / evidence |
|---|---|
| Question | Does KV caching improve synchronized single-stream greedy decoding without changing generated token IDs? Optional separate question: can a tiny LoRA adapter improve held-out exact JSON extraction? |
| Model | [Qwen2.5-0.5B-Instruct, exact revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), Apache-2.0; weight file approximately 988 MB from model listing, not downloaded. Record actual local model file hash before real execution. |
| Method | [Community MTP benchmark](https://github.com/sudoingX/qwen38-mtp) informs paired baseline controls; E001 is KV-cache A/B, **not** MTP reproduction. Batch one, warm both arms, balanced order, 3 repeats × 4 held-out prompts × 2 cache settings. Preserve token IDs, EOS/finish reason, TTFT, decode tokens/s, inter-token latency, CUDA allocator peak and reserved memory; no aggregate speedup on output divergence. |
| Optional LoRA | 8 original synthetic training examples; 4 disjoint held-out samples; rank 4, alpha 8, 24 steps, learning rate 0.0002, seed 17; report loss, trainable parameters, training elapsed time and base/adapter held-out exact JSON score. This is a smoke test, not a production-quality claim. |
| Target hardware | Local RTX 3080 10 GB (operator-owned); actual VRAM, driver, package versions, temperature and runtime are not yet measured. |
| Verified offline | Standalone patch applied, 3/3 unit tests passed with resource warnings as errors; CLI generated 24 synthetic records, 12 per arm, six first observations per arm. `measurement=false`; fixture timings are deliberately not measurements. |
| Next gate | Independent review, exact local weight/runtime/VRAM checks, run local cache A/B and inspect paired output equality before optional LoRA. No paid GPU requested. |

Commands available on candidate branch (not yet on main):

```sh
python3 experiments/e001/run.py --mode dry-run
python3 -W error::ResourceWarning -m unittest discover -s experiments/e001 -p test_run.py -v
# After the maintainer/operator provides a cached exact model and approved local environment:
python experiments/e001/run.py --mode benchmark --device cuda --allow-local-compute
python experiments/e001/run.py --mode lora --device cuda --allow-local-compute
```

GPU result: **not run**. Training result: **not run**. No cost incurred on rented GPU.

## E002 — Bilingual synthetic supplier-spec extraction (proposed)

**Status:** design only; no dataset, model adaptation, inference or cost. After E001 establishes the local process, use entirely original synthetic English/Chinese product spec notes, including ambiguous/missing values, to extract RAM, storage, quoted price (currency and amount), MOQ and lead time into typed JSON. Compare fixed base and LoRA under the same prompts/decode settings. Pre-register blind holdout separated by supplier/template variants and measure field exactness, valid JSON, unsupported-value rate (abstain instead of inventing), latency, VRAM and training time. No private supplier/client material or vendor-output distillation without rights. A shareable use case is not evidence of business or model performance.

## E003 — Video model (later candidate)

**Status:** proposed only. Evaluate Wan2.1 as a candidate in a separate experiment with verified license, exact revision, local hardware feasibility and compute/storage cap; no launch, weights, generated media or benchmark claimed. Do not mix video with E001/E002 comparison results.

## New run template

- ID/date/status/owner role; hypothesis, baseline and treatment.
- Commit/model revision/weight+dataset hashes/licenses, tokenizer, runtime and full config.
- Hardware/driver, available and peak memory, thermal/competing workload, seed, commands.
- Raw sanitized machine-readable artifact link/hash; per-run metric units and output quality.
- Wall/compute/storage time, actual costs, failures, limits and interpretation.
- Independent review, go/no-go and next decision.