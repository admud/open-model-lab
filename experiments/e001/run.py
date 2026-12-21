#!/usr/bin/env python3
"""Open Model Lab E001: paired KV cache benchmark and optional local LoRA.

Default is an offline synthetic dry run. Real mode can load only a pre-cached
immutable revision, and requires affirmative local compute opt-in. No networking.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
CONFIG = {"max_new_tokens": 32, "repeats": 3, "seed": 17,
          "lora_rank": 4, "lora_alpha": 8, "lora_steps": 24,
          "lora_learning_rate": 0.0002, "max_prompt_tokens": 256}
# Disjoint hand-authored synthetic records. All entries expect object-only JSON.
TRAIN = [("alpha", 3), ("beta", 5), ("gamma", 7), ("delta", 9),
         ("epsilon", 11), ("zeta", 13), ("eta", 15), ("theta", 17)]
EVAL = [("iota", 4), ("kappa", 8), ("lambda", 12), ("mu", 16)]
def prompt(name, quantity):
    return f"Convert the inventory note to JSON only, with keys item and quantity. Note: {quantity} units of {name}."
def target(name, quantity):
    return {"item": name, "quantity": quantity}
def exact(text, expected):
    try:
        actual = json.loads(text)
        return isinstance(actual, dict) and set(actual) == set(expected) and type(actual.get("quantity")) is int and actual == expected
    except (TypeError, ValueError):
        return False
def prompt_ids(tokenizer, name, quantity):
    # transformers 5 returns a BatchEncoding here by default; 4.x returned a tensor.
    # Asking for the dict form works on both, so take input_ids from it.
    encoded = tokenizer.apply_chat_template([{"role": "user", "content": prompt(name, quantity)}],
                                            add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt")
    return encoded["input_ids"]
def answer_ids(tokenizer, name, quantity):
    # End with EOS so the adapter is trained to stop after the JSON.
    return tokenizer(json.dumps(target(name, quantity)), add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
def source_revision():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
def metadata(args, torch=None):
    deps = {}
    for dep in ("torch", "transformers", "peft", "accelerate", "safetensors"):
        try:
            deps[dep] = md.version(dep)
        except md.PackageNotFoundError:
            deps[dep] = None
    result = {"model": MODEL, "model_revision": REVISION, "experiment_revision": source_revision(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if os.path.isfile(__file__) else None,
              "configuration": CONFIG, "train_sha256": digest(TRAIN), "eval_sha256": digest(EVAL),
              "python": sys.version.split()[0], "platform": platform.platform(), "packages": deps,
              "mode": args.mode, "device": args.device if torch else "synthetic/no-device",
              "cuda_runtime": torch.version.cuda if torch else None, "hardware": platform.processor()}
    if torch is not None and args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        result.update(gpu_name=props.name, gpu_total_bytes=props.total_memory)
        try:
            result["gpu_info"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu", "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            result["gpu_info"] = None
    return result
def sync(torch, device):
    if device == "cuda":
        torch.cuda.synchronize()
def scores(rows):
    counts = [r["correct"] for r in rows]
    return {"samples": len(rows), "exact_json": sum(counts) / len(counts),
            "median_ttft_s": statistics.median(r["ttft_s"] for r in rows),
            "median_decode_tokens_s": statistics.median(r["decode_tokens_s"] for r in rows),
            "peak_allocated_bytes": max((r["peak_allocated_bytes"] or 0) for r in rows) or None,
            "peak_reserved_bytes": max((r["peak_reserved_bytes"] or 0) for r in rows) or None}
def synthetic_record(record, run, arm):
    # Deliberate fixture; it is not a model measurement and is not used for claims.
    name, quantity = record
    return {"record": name, "repeat": run, "arm": arm, "text": json.dumps(target(name, quantity)),
            "correct": True, "tokens": 4, "ttft_s": 0.004, "decode_tokens_s": 1000.0,
            "inter_token_s": [0.001] * 3, "peak_allocated_bytes": None, "peak_reserved_bytes": None}
def evaluate(torch, model, tokenizer, device, record, run, arm, use_cache):
    name, quantity = record
    inputs = prompt_ids(tokenizer, name, quantity).to(device)
    if inputs.shape[1] > CONFIG["max_prompt_tokens"]:
        raise ValueError("Prompt exceeds the registered token budget")
    full = inputs
    past = None
    produced, durations = [], []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(torch, device)
    started = time.perf_counter()
    last = started
    eos = model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    with torch.inference_mode():
        for _ in range(CONFIG["max_new_tokens"]):
            current = full[:, -1:] if (use_cache and past is not None) else full
            # The full attention mask accounts for accumulated cached keys.
            out = model(input_ids=current, attention_mask=torch.ones_like(full),
                        past_key_values=past if use_cache else None, use_cache=use_cache)
            token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = int(token.item())
            sync(torch, device)
            now = time.perf_counter()
            durations.append(now - last)
            last = now
            produced.append(token_id)
            past = out.past_key_values if use_cache else None
            full = torch.cat((full, token), dim=1)
            if token_id in stop:
                break
    text = tokenizer.decode(produced, skip_special_tokens=True).strip()
    decode_seconds = sum(durations[1:])
    decode_rate = (len(produced) - 1) / decode_seconds if decode_seconds and len(produced) > 1 else 0.0
    return {"record": name, "repeat": run, "arm": arm, "text": text, "correct": exact(text, target(name, quantity)),
            "tokens": len(produced), "token_ids": produced, "finish_reason": "eos" if produced[-1] in stop else "length",
            "prompt_tokens": int(inputs.shape[1]), "ttft_s": durations[0],
            "decode_tokens_s": decode_rate, "inter_token_s": durations[1:], "elapsed_s": last - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None}
def paired(args, evaluate_fn, arms):
    rows = []
    for trial in range(CONFIG["repeats"]):
        for index, rec in enumerate(EVAL):
            order = arms if (trial + index) % 2 == 0 else list(reversed(arms))
            for arm in order:
                rows.append(evaluate_fn(rec, trial, arm))
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in arms}
    return rows, {arm: scores(records) for arm, records in by_arm.items()}
def load_runtime(args):
    if not args.allow_local_compute:
        raise ValueError("Real mode requires --allow-local-compute")
    # Force HF offline before importing model tooling; no automatic downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(CONFIG["seed"])
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; no automatic remote fallback")
        free, total = torch.cuda.mem_get_info()
        required = (6 if args.mode == "lora" else 3) * (1024 ** 3)
        if free < required:
            raise ValueError(f"Insufficient free VRAM ({free/2**30:.2f} GiB); no alternate device or paid fallback")
    if args.mode == "lora" and args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("LoRA requires BF16-capable CUDA or explicit CPU mode")
    dtype = (torch.bfloat16 if args.mode == "lora" else torch.float16) if args.device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, torch_dtype=dtype)
    model.to(args.device).eval()
    return torch, model, tokenizer
def train_lora(torch, model, tokenizer, device):
    from peft import LoraConfig, get_peft_model
    # Keep frozen base and train only low-rank attention weights; no upload/save.
    adapter = get_peft_model(model, LoraConfig(r=CONFIG["lora_rank"], lora_alpha=CONFIG["lora_alpha"],
                            target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    adapter.train()
    optimizer = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=CONFIG["lora_learning_rate"])
    losses = []
    started = time.perf_counter()
    for step in range(CONFIG["lora_steps"]):
        name, quantity = TRAIN[step % len(TRAIN)]
        prefix = prompt_ids(tokenizer, name, quantity).to(device)
        answer = torch.tensor([answer_ids(tokenizer, name, quantity)], device=device)
        ids = torch.cat((prefix, answer), dim=1)
        labels = ids.clone()
        labels[:, :prefix.shape[1]] = -100
        optimizer.zero_grad(set_to_none=True)
        loss = adapter(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids), use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite training loss; experiment stopped")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
    sync(torch, device)
    result = {"steps": len(losses), "losses": losses, "elapsed_s": time.perf_counter() - started,
              "trainable_parameters": sum(p.numel() for p in adapter.parameters() if p.requires_grad),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None}
    adapter.eval()
    return adapter, result
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run", "benchmark", "lora"], default="dry-run")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--allow-local-compute", action="store_true")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    arms = ["no-cache", "kv-cache"]
    result = {"schema": "open-model-lab-e001/v1", "measurement": args.mode != "dry-run",
              "hypothesis": "KV cache improves single-stream decode latency at same greedy output; LoRA may improve synthetic held-out JSON accuracy.",
              "cost": {"cloud_usd": 0, "local_energy_cost": None}}
    if args.mode == "dry-run":
        result["metadata"] = metadata(args)
        result["rows"], result["summary"] = paired(args, synthetic_record, arms)
        result["warning"] = "SYNTHETIC HARNESS FIXTURE: no model loaded, no GPU or measured token/cost performance"
    else:
        torch, model, tokenizer = load_runtime(args)
        result["metadata"] = metadata(args, torch)
        result["metadata"]["dtype"] = str(model.dtype)
        if args.mode == "benchmark":
            # Warm both arms on a separate synthetic prompt, then alternate order.
            for arm in arms:
                evaluate(torch, model, tokenizer, args.device, ("warmup", 1), 0, arm, arm == "kv-cache")
            result["rows"], result["summary"] = paired(args, lambda rec, run, arm:
                evaluate(torch, model, tokenizer, args.device, rec, run, arm, arm == "kv-cache"), arms)
            by_key = {(r["record"], r["repeat"], r["arm"]): r for r in result["rows"]}
            divergent = [{"record": n, "repeat": k} for n, _ in EVAL for k in range(CONFIG["repeats"])
                         if by_key[n, k, arms[0]]["token_ids"] != by_key[n, k, arms[1]]["token_ids"]]
            result["token_sequences_equal"] = not divergent
            result["divergent_pairs"] = divergent
            result["paired_speedup_comparable"] = not divergent
            result["median_decode_speedup"] = (result["summary"]["kv-cache"]["median_decode_tokens_s"] / result["summary"]["no-cache"]["median_decode_tokens_s"]
                if not divergent and result["summary"]["no-cache"]["median_decode_tokens_s"] > 0 else None)
        else:
            adapter, training = train_lora(torch, model, tokenizer, args.device)
            arms = ["base", "adapter"]
            def adapter_eval(rec, run, arm):
                if arm == "base":
                    with adapter.disable_adapter():
                        return evaluate(torch, adapter, tokenizer, args.device, rec, run, arm, True)
                return evaluate(torch, adapter, tokenizer, args.device, rec, run, arm, True)
            for arm in arms:
                adapter_eval(("warmup", 1), 0, arm)
            result["rows"], result["summary"] = paired(args, adapter_eval, arms)
            result["training"] = training
    result["wall_elapsed_s"] = time.perf_counter() - started if result["measurement"] else None
    print(json.dumps(result, indent=2))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
