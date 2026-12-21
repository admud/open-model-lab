# E002: Indonesian and English order extractor

**Status: first adapter trained. Dev set: base 34% → finetune 87% exact. Holdout not scored yet.**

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
