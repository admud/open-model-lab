# E001 — local single-stream and adapter experiment

**Status: dry-run harness verified; no measured GPU, inference, or tuning result.** Hypothesis: KV caching improves inter-token latency at identical greedy output. Follow the same model, settings, prompts and alternating order principle in https://github.com/sudoingX/qwen38-mtp (this is not an MTP replication; the small model has no MTP head).

Model: Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775, Apache-2.0, source https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775. Approx 988 MB weight artifact, 10 GB RTX3080 plausible but confirm available VRAM. The community's separate 27B low-bit benchmark is not our result.

Run from repository root:

    python3 experiments/e001/run.py --mode dry-run

This is the no-dependency, offline synthetic harness. Its timing numbers are fixture constants, not performance.

Real tests require an existing isolated environment and locally cached exact model snapshot (no implicit downloads). Keep original versions in machine-specific requirements; proposed untested environment pins: Python 3.11, torch 2.5.1, transformers 4.47.1, peft 0.14.0, accelerate 1.2.1, safetensors 0.4.5. Select CUDA build appropriate to driver; don't assume installation or compatibility. Capture actual versions in report.

    python experiments/e001/run.py --mode benchmark --device cuda --allow-local-compute > result-e001-cache.json
    python experiments/e001/run.py --mode lora --device cuda --allow-local-compute > result-e001-lora.json

GPU is not required to exercise the harness. Run headless, ensure no other workload or thermal limit; log nvidia-smi before/after and watch for host spill. Do not launch remote GPU; do not claim zero local energy cost. If compute is unavailable, stop without fallback. No datasets, weights, model cache or raw outputs committed.

Each arm uses three repeats x four held-out exact JSON prompts, warm-up excluded, balanced alternating order across prompts/repeats, single-stream greedy decode, fixed configuration, paired token ID equality (cache arms), per-pair divergence and null speedup on divergence; generated token count includes terminal EOS, finish reason, TTFT measured from prefill start (not tokenization), decode tok/s excludes first token, per-token latency, CUDA allocator peak/reserved (not total device utilization), package+GPU metadata. For LoRA training, use eight disjoint synthetic prompts; train 24 steps, r=4; record losses and timing. Evaluate the same held-out records base versus adapter. No broad quality claims permitted; tiny dataset is a smoke test not representative benchmark. LoRA is in-memory only; no upload or checkpoint. Record failure and rationale.

Proceed only if cache token sequence equality passes, quality unchanged and latency improves in paired records; if shorter output confounds a speed comparison, investigate first. LoRA decision is whether this synthetic task demonstrates measurable improvement, not whether we have trained a production model. Expand held-out evaluation before external claims. Add MTP and RunPod as separate experiments only after local baseline is measured and separately authorized.

Current default branch inspected: 3703fc00e8ca8fd3155feae2f7ebba374c93b7ca. Public PR #1 concerns Next.js dependency upgrades; this experiment does not touch that code.