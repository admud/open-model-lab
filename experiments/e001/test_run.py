import contextlib, io, json, runpy, unittest
from pathlib import Path

module = runpy.run_path(str(Path(__file__).with_name("run.py")))
class DryRunTests(unittest.TestCase):
    def test_main(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(module["main"](["--mode", "dry-run"]), 0)
        report = json.loads(out.getvalue())
        self.assertFalse(report["measurement"])
        self.assertIsNone(report["wall_elapsed_s"])
        self.assertEqual(len(report["rows"]), 24)
        self.assertEqual(report["summary"]["no-cache"]["samples"], 12)
        self.assertEqual(report["summary"]["kv-cache"]["samples"], 12)
        self.assertIsNone(report["summary"]["kv-cache"]["peak_reserved_bytes"])
        self.assertEqual((report["rows"][0]["arm"], report["rows"][8]["arm"]), ("no-cache", "kv-cache"))
        self.assertEqual(sum(r["arm"] == "no-cache" for r in report["rows"][::2]), 6)
        self.assertEqual(sum(r["arm"] == "kv-cache" for r in report["rows"][::2]), 6)
    def test_exact_and_holdout(self):
        expected = {"item": "a", "quantity": 1}
        self.assertTrue(module["exact"]('{"item":"a","quantity":1}', expected))
        for bad in ('{"item":"a","quantity":true}', '{"item":"a","quantity":1,"extra":0}', 'not json'):
            self.assertFalse(module["exact"](bad, expected))
        self.assertFalse(set(module["TRAIN"]) & set(module["EVAL"]))
    def test_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "requires --allow-local-compute"):
            module["main"](["--mode", "benchmark"])
    def test_prompt_ids_uses_dict_form(self):
        # transformers 5 returns a BatchEncoding unless asked otherwise; 4.x returned a tensor.
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.kwargs = kwargs
                return {"input_ids": "ids"} if kwargs.get("return_dict") else "tensor"
        tokenizer = Tokenizer()
        self.assertEqual(module["prompt_ids"](tokenizer, "a", 1), "ids")
        self.assertTrue(tokenizer.kwargs["tokenize"])
    def test_answer_ids_end_with_eos(self):
        class Tokenizer:
            eos_token_id = 99
            def __call__(self, text, add_special_tokens):
                return type("Encoded", (), {"input_ids": [1, 2, 3]})()
        self.assertEqual(module["answer_ids"](Tokenizer(), "a", 1), [1, 2, 3, 99])

if __name__ == "__main__":
    unittest.main()
