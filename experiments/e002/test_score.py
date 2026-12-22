import json
import unittest

from score import parse, score_one

ORDER = {"items": [{"name": "kaos hitam", "qty": 2, "unit": "pcs", "price": 85000}],
         "total": 170000, "payment": "cod", "city": "Surabaya"}


class ScoreTest(unittest.TestCase):
    def test_exact_match_ignores_case_spacing_and_number_type(self):
        out = json.dumps({"items": [{"name": "Kaos  Hitam", "qty": 2.0, "unit": "PCS", "price": 85000}],
                          "total": 170000.0, "payment": "COD", "city": "surabaya"})
        r = score_one(ORDER, out)
        self.assertTrue(r["exact"] and r["strict_json"])

    def test_code_fence_parses_leniently_but_is_not_strict(self):
        r = score_one(ORDER, "```json\n" + json.dumps(ORDER) + "\n```")
        self.assertTrue(r["exact"])
        self.assertFalse(r["strict_json"])

    def test_item_order_does_not_matter(self):
        two = {**ORDER, "items": [{"name": "a", "qty": 1, "unit": None, "price": None},
                                  {"name": "b", "qty": 2, "unit": None, "price": None}]}
        swapped = {**two, "items": list(reversed(two["items"]))}
        self.assertTrue(score_one(two, json.dumps(swapped))["exact"])

    def test_wrong_price_fails_items_only(self):
        bad = {**ORDER, "items": [{**ORDER["items"][0], "price": 8500}]}
        r = score_one(ORDER, json.dumps(bad))
        self.assertFalse(r["items"] or r["exact"])
        self.assertTrue(r["total"] and r["payment"] and r["city"])

    def test_string_number_does_not_match(self):
        r = score_one(ORDER, json.dumps({**ORDER, "total": "170000"}))
        self.assertFalse(r["total"])

    def test_extra_keys_break_exact(self):
        r = score_one(ORDER, json.dumps({**ORDER, "note": "x"}))
        self.assertFalse(r["exact"])

    def test_unparseable_output(self):
        self.assertEqual(parse("no json here"), (None, False))
        self.assertFalse(score_one(ORDER, "no json here")["exact"])


class TestSetTest(unittest.TestCase):
    def test_eval_sets_follow_the_rules(self):
        import os
        from score import load_jsonl
        here = os.path.dirname(os.path.abspath(__file__))
        rows = load_jsonl(os.path.join(here, "dev.jsonl")) + load_jsonl(os.path.join(here, "holdout.jsonl")) + load_jsonl(os.path.join(here, "final.jsonl"))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        units = {"pcs", "kg", "gram", "liter", "meter", "lusin", "box", "pack", None}
        for r in rows:
            e = r["expected"]
            self.assertEqual(set(e), {"items", "total", "payment", "city"}, r["id"])
            self.assertIn(e["payment"], {"cod", "transfer", "ewallet", None}, r["id"])
            if not e["items"]:
                self.assertEqual((e["total"], e["payment"], e["city"]), (None, None, None), r["id"])
            for item in e["items"]:
                self.assertIn(item["unit"], units, r["id"])
                self.assertEqual(item["name"], item["name"].lower(), r["id"])
            self.assertTrue(score_one(e, json.dumps(e))["exact"], r["id"])


if __name__ == "__main__":
    unittest.main()
