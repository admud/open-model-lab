"""Score order extractions against the E002 test set.

Usage: python score.py test.jsonl predictions.jsonl
predictions.jsonl has one line per test record: {"id": ..., "output": "<raw model text>"}.
"""
import json
import re
import sys

FIELDS = ("items", "total", "payment", "city")
PAYMENTS = {"cod", "transfer", "ewallet", None}


def norm_text(value):
    if value is None:
        return None
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def norm_number(value):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value  # wrong type stays as-is and will not match


def norm_item(item):
    if not isinstance(item, dict):
        return ("<bad item>",)
    return (norm_text(item.get("name")), norm_number(item.get("qty")),
            norm_text(item.get("unit")), norm_number(item.get("price")))


def normalize(order):
    """Canonical form for comparison. Item order does not matter."""
    items = order.get("items")
    items = sorted((norm_item(i) for i in items), key=repr) if isinstance(items, list) else "<bad items>"
    return {"items": items, "total": norm_number(order.get("total")),
            "payment": norm_text(order.get("payment")), "city": norm_text(order.get("city"))}


def parse(text):
    """Return (order or None, strict). Strict means the output is exactly one JSON object."""
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value, True
    except json.JSONDecodeError:
        pass
    # Lenient: take the first {...} block, e.g. from inside a code fence.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start:end + 1])
            if isinstance(value, dict):
                return value, False
        except json.JSONDecodeError:
            pass
    return None, False


def score_one(expected, output):
    order, strict = parse(output)
    result = {"parsed": order is not None, "strict_json": strict}
    if order is None:
        result.update({f: False for f in FIELDS}, exact=False)
        return result
    got, want = normalize(order), normalize(expected)
    for field in FIELDS:
        result[field] = got[field] == want[field]
    result["exact"] = all(result[f] for f in FIELDS) and set(order) <= set(FIELDS)
    return result


def summarize(rows):
    n = len(rows)
    keys = ("exact", "strict_json", "parsed") + FIELDS
    return {"n": n, **{k: round(sum(r[k] for r in rows) / n, 4) if n else None for k in keys}}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(test_path, pred_path):
    tests = {r["id"]: r for r in load_jsonl(test_path)}
    preds = {r["id"]: r["output"] for r in load_jsonl(pred_path)}
    missing = sorted(set(tests) - set(preds))
    if missing:
        sys.exit(f"missing predictions for {len(missing)} ids, e.g. {missing[:5]}")
    rows, by_lang = [], {}
    for rid, rec in tests.items():
        row = score_one(rec["expected"], preds[rid])
        rows.append(row)
        by_lang.setdefault(rec["lang"], []).append(row)
    print(json.dumps({"all": summarize(rows),
                      "by_lang": {k: summarize(v) for k, v in sorted(by_lang.items())}}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
