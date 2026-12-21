"""Train a LoRA adapter for E002 with Unsloth on one GPU.

python experiments/e002/train.py --model Qwen/Qwen3.5-2B --revision <sha> --data train.jsonl --out runs/e002-a --allow-local-compute

The prompt is the same system prompt predict.py uses, so base and finetune are scored the same way.
Loss is on the answer only.
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict import messages  # noqa: E402


def answer_json(expected):
    return json.dumps(expected, ensure_ascii=False)


def encode(tok, row, max_len):
    msgs = messages(row["message"])
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer_json(row["expected"])}],
                                   tokenize=False, enable_thinking=False)
    assert full.startswith(prompt), "chat template is not prefix-stable"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(full[len(prompt):].rstrip("\n"), add_special_tokens=False)["input_ids"]  # answer + <|im_end|>
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--allow-local-compute", action="store_true")
    a = ap.parse_args()
    if not a.allow_local_compute:
        raise SystemExit("refusing to train without --allow-local-compute")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from unsloth import FastLanguageModel  # must import before transformers
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    path = snapshot_download(a.model, revision=a.revision)  # offline: resolves the pinned local snapshot
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length=a.max_len, dtype=torch.bfloat16, load_in_4bit=False)
    tok = getattr(tok, "tokenizer", tok)
    model = FastLanguageModel.get_peft_model(model, r=a.rank, lora_alpha=a.rank, lora_dropout=0, bias="none",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"],
                                             use_gradient_checkpointing="unsloth", random_state=a.seed)

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    random.Random(a.seed).shuffle(rows)
    data = [encode(tok, r, a.max_len) for r in rows]
    print(json.dumps({"examples": len(data), "max_tokens": max(len(d["input_ids"]) for d in data),
                      "answer_tokens": sum(sum(l != -100 for l in d["labels"]) for d in data)}), flush=True)

    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                             num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="linear", warmup_steps=10,
                             logging_steps=10, save_strategy="no", bf16=True, optim="adamw_8bit", weight_decay=0.01,
                             seed=a.seed, report_to=[], remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=data,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    start = time.time()
    result = trainer.train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    summary = {"model": a.model, "revision": a.revision, "data": os.path.basename(a.data), "examples": len(data),
               "epochs": a.epochs, "lr": a.lr, "rank": a.rank, "batch": a.batch * a.grad_accum, "seed": a.seed,
               "train_loss": round(result.training_loss, 4), "minutes": round((time.time() - start) / 60, 1),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "transformers": transformers.__version__,
               "losses": [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h]}
    with open(os.path.join(a.out, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
