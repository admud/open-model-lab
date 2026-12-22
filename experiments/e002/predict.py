"""Run a model over the E002 test set and write predictions.jsonl for score.py.

python experiments/e002/predict.py --model Qwen/Qwen3.5-2B --revision <sha> --out preds.jsonl --allow-local-compute
Add --adapter <dir> to apply a LoRA adapter on top of the base model.
"""
import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))

SYSTEM = """You read one chat message about an order (Indonesian, English or mixed) and reply with only a JSON object, no code fence, no other text:
{"items": [{"name": str, "qty": number, "unit": str|null, "price": int|null}], "total": int|null, "payment": "cod"|"transfer"|"ewallet"|null, "city": str|null}

Rules:
- Anything the message doesn't say is null. Never guess.
- Not an order (a question about stock, price or shipping, a thank-you, a complaint): {"items": [], "total": null, "payment": null, "city": null}, even if it names a city or payment.
- name: product words as written, lowercase. Leave out quantity, unit, price and sizes (ukuran L, size 30, 160x200). Keep colours and variants. Keep slang and typos. In English leave out a, the, of.
- qty: a number. A product named without a number is 1. Number words count (dua, tiga, two). setengah/half = 0.5. selusin / a dozen = 12 with unit null.
- unit: pcs, kg, gram, liter, meter, lusin, box, pack or null. biji/buah/pc/piece = pcs. kilo = kg. bungkus = pack. kotak/dus/kardus = box. 2 lusin / 2 dozen = lusin. Other counting words (botol, porsi, pasang, pair, toples, ekor, unit) = null.
- price: rupiah for one unit, integer. 85rb/85k/85.000/Rp85.000,- = 85000. 1,2jt / 1.2 million = 1200000. goceng = 5000, ceban = 10000. If only a total is given, price is null.
- total: only if the message states a total. Never compute it.
- payment: cod (bayar di tempat, cash/pay on delivery), transfer (any bank: tf, trf, BCA, Mandiri, BRI, BNI, BSI), ewallet (GoPay, OVO, DANA, ShopeePay, e-wallet). Anything else, such as a credit card, is null.
- city: delivery city only, not the seller's or buyer's own city, written in full (sby = Surabaya, jkt = Jakarta, bdg = Bandung, jogja = Yogyakarta, smg = Semarang, mdn = Medan, dpk = Depok). Parts of a city count as the city (jaksel, Jakarta Utara = Jakarta; Bekasi Barat = Bekasi; Kota Bogor = Bogor)."""


def messages(text, examples=()):
    shots = []
    for r in examples:
        shots += [{"role": "user", "content": r["message"]},
                  {"role": "assistant", "content": json.dumps(r["expected"], ensure_ascii=False)}]
    return [{"role": "system", "content": SYSTEM}, *shots, {"role": "user", "content": text}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--adapter")
    p.add_argument("--test", default=os.path.join(HERE, "dev.jsonl"))
    p.add_argument("--examples", help="jsonl of worked examples to put in the prompt (few-shot baseline)")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--allow-local-compute", action="store_true")
    a = p.parse_args()
    if not a.allow_local_compute:
        raise SystemExit("refusing to load a model without --allow-local-compute")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    tok.padding_side = "left"
    # Qwen3.5 has a vision part. Load the full model class, as training does, so adapter
    # weight names match (model.language_model.layers...). Text-only prompts either way.
    config = AutoConfig.from_pretrained(a.model, revision=a.revision)
    cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = cls.from_pretrained(a.model, revision=a.revision, dtype=torch.bfloat16, device_map="cuda")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
        if not lora_b or all(float(p.abs().sum()) == 0 for p in lora_b):
            raise SystemExit("adapter did not load: no non-zero LoRA weights matched the base model")
    model.eval()

    rows = [json.loads(line) for line in open(a.test, encoding="utf-8") if line.strip()]
    examples = [json.loads(line) for line in open(a.examples, encoding="utf-8")] if a.examples else []
    prompts = [tok.apply_chat_template(messages(r["message"], examples), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for r in rows]
    start, out_tokens = time.time(), 0
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), a.batch):
            enc = tok(prompts[i:i + a.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(rows[i:i + a.batch], new):
                out_tokens += int((ids != (tok.pad_token_id or tok.eos_token_id)).sum())
                f.write(json.dumps({"id": r["id"], "output": tok.decode(ids, skip_special_tokens=True)},
                                   ensure_ascii=False) + "\n")
    secs = time.time() - start
    print(json.dumps({"model": a.model, "class": cls.__name__, "revision": a.revision, "adapter": a.adapter, "n": len(rows),
                      "seconds": round(secs, 1), "output_tokens": out_tokens,
                      "gpu": torch.cuda.get_device_name(0), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "torch": torch.__version__, "transformers": transformers.__version__}))


if __name__ == "__main__":
    main()
