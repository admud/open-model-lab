# E002: Indonesian and English order extractor

**Status: finetune trained and scored. Holdout: base 32/100 → finetune 99/100 exact. Not published yet.**

A small model reads one chat message about an order, in Indonesian, English or a mix, and returns the order as JSON. Goal: beat the base model by a clear margin on messages it has never seen, and run on a laptop.

```
"kak mau kaos item 2 ya @85rb, cod ke sby"
→ {"items": [{"name": "kaos item", "qty": 2, "unit": null, "price": 85000}],
   "total": null, "payment": "cod", "city": "Surabaya"}
```

## Output rules

Every message gets exactly these four keys. Anything the message doesn't say is `null`. Never guess.

If the message is not an order (a question about stock, price or shipping, a thank-you, a complaint), the answer is `{"items": [], "total": null, "payment": null, "city": null}`, even if it names a city or a payment method.

| Key | Rule |
|---|---|
| `items` | One entry per product ordered. |
| `items[].name` | The product words as written, lowercase. Leave out quantity, unit, price and sizes (`ukuran L`, `size 30`, `160x200`). Keep colours and variants (`kaos item`, `isi 6`). Slang and typos stay as written. In English, leave out `a`, `the` and `of` (`2 kg of rice` → `rice`). |
| `items[].qty` | A number. A product named without a number is 1. Number words count: `dua`, `tiga`, `two` and so on; `setengah` and `half` = 0.5. `selusin` and `a dozen` = 12 with unit `null`. |
| `items[].unit` | One of `pcs`, `kg`, `gram`, `liter`, `meter`, `lusin`, `box`, `pack`, or `null`. `biji`, `buah`, `pc`, `piece` = `pcs`. `kilo` = `kg`. `bungkus` = `pack`. `kotak`, `dus`, `kardus` = `box`. `dozen` with a number (`2 lusin`, `2 dozen`) = `lusin`. Any other counting word (`botol`, `porsi`, `pasang`, `pair`, `toples`, `ekor`, `unit`) = `null`. |
| `items[].price` | Price for one unit, in rupiah, as an integer. `85rb`, `85k`, `85.000`, `Rp85.000,-` = 85000. `1,2jt` and `1.2 million` = 1200000. `goceng` = 5000, `ceban` = 10000. If the message gives only a total, price is `null`. |
| `total` | Only if the message states a total. Never computed. |
| `payment` | `cod` (bayar di tempat, cash on delivery, pay on delivery, cash when it arrives), `transfer` (any bank transfer: tf, trf, BCA, Mandiri, BRI, BNI, BSI), `ewallet` (GoPay, OVO, DANA, ShopeePay, e-wallet) or `null`. Anything else, such as a credit card, is `null`. |
| `city` | Delivery city only, not the seller's or buyer's own city. Written in full: `sby` = Surabaya, `jkt` = Jakarta, `bdg` = Bandung, `jogja` = Yogyakarta, `smg` = Semarang, `mdn` = Medan, `dpk` = Depok. Parts of a city count as the city: `jaksel`, `jakbar`, `jaktim`, `Jakarta Utara` = Jakarta; `Bekasi Barat` = Bekasi; `Kota Bogor` = Bogor. |

Out of scope for this first model: QRIS, multiple delivery addresses, and edits across several messages.

## Test sets

Both sets were written by hand by us, the authors, before training. They are never used for training: their product names are kept out of the generated data, and near-duplicate messages are dropped.

| Set | Messages | Use |
|---|---|---|
| `dev.jsonl` | 211: 130 Indonesian, 50 English, 31 mixed; 53 not orders | Scored after every run. We read its errors to improve the training data, so it is no longer a fair final test. |
| `holdout.jsonl` | 100: 60 Indonesian, 25 English, 15 mixed; 27 not orders | Frozen in git before the second training run and scored once, on the final model only. This is the published number. |

Each line is `{"id", "lang", "message", "expected"}`. They cover slang, abbreviations, typos, money written many ways, number words, and traps like the seller's city or a shipping question.

## Scoring

```sh
python3 experiments/e002/score.py experiments/e002/dev.jsonl predictions.jsonl
python3 -m unittest discover -s experiments/e002 -p 'test_*.py'
```

- **Exact:** all four keys right. This is the headline number.
- **Per key:** `items`, `total`, `payment`, `city` scored separately.
- **Strict JSON:** the output is exactly one JSON object, with no code fence or extra text.

Text is compared lowercase with spaces collapsed, and item order doesn't matter. Numbers must be JSON numbers, not strings. Outputs in a code fence still get their keys scored, so the base model isn't marked wrong only for formatting.

## Results

Measured on 21 Dec 2026 on one RTX 3080 10 GB under WSL2, with torch 2.14.1+cu130, transformers 5.18.0, peft 0.22.0, Unsloth 2026.12.13. Base model [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) at revision `15852e8c16360a2fea060d615a32b45270f8a8fc` (Apache 2.0). Greedy decoding, same system prompt for every run.

| Run | Training data | Dev (211) exact | Holdout (100) exact |
|---|---|---|---|
| Base Qwen3.5-2B | none | 34% | 32% |
| Base with 8 worked examples in the prompt | none | not run | 37% and 42% (two example sets) |
| Qwen3-1.7B, for comparison | none | 29% | not run |
| Adapter A | 3,000 generated, v1 | 87% | not run |
| **Adapter B (final)** | 4,000 generated, v2 | **93%** | **99%** |

Holdout by language, base → finetune: Indonesian 25% → 100%, English 40% → 100%, mixed 47% → 93%. The finetune's JSON was valid on every message.

Adapter B: LoRA rank 16 on the attention and MLP projections, 1 epoch, learning rate 2e-4, batch 8, 16.7 minutes, 6.0 GB peak GPU memory. Adapter A used the same settings; only the training data changed between A and B.

**Read this before quoting the number.** Both test sets were written by us, and the holdout was written after we had seen adapter A's errors on the dev set. The holdout score is higher than the dev score, so it is probably the easier set. With 100 messages, 99% has a 95% interval of about 95–99.8%. Real customer messages will be messier; treat 93–99% as an upper bound for this style of message. The one holdout miss ("mau order 1 kg kopi gayo, how much ya kak?") mixes an order with a price question; the model read it as a question.

### Reproduce

```sh
python3 -m venv ~/.venvs/oml-train && . ~/.venvs/oml-train/bin/activate
pip install unsloth==2026.12.13 flash-linear-attention
hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc
python experiments/e002/gen_train.py --n 4000 --seed 2 --out train.jsonl
python experiments/e002/train.py --model Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --data train.jsonl --out runs/e002-b --allow-local-compute
python experiments/e002/predict.py --model Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --adapter runs/e002-b --test experiments/e002/holdout.jsonl --out holdout-preds.jsonl --allow-local-compute
python3 experiments/e002/score.py experiments/e002/holdout.jsonl holdout-preds.jsonl
```

For the few-shot baseline, drop `--adapter` and add `--examples experiments/e002/fewshot-1.jsonl` (or `-2`) and `--batch 8`. The examples were drawn at random by type from the generated training data.

Qwen3.5 is an image-and-text model. Scoring an adapter on the text-only model class silently attaches an empty adapter; `predict.py` loads the full class and stops if the adapter's weights are all zero.
