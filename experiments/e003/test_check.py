import json
import os
import unittest

from build_examples import BLOCK, DROP
from check import HERE, check, forms, load_words

WORDS = load_words()
BY_ID = {w["id"]: w for w in WORDS}


class WordListTest(unittest.TestCase):
    def test_shape(self):
        self.assertGreaterEqual(len(WORDS), 200)
        self.assertEqual(len(BY_ID), len(WORDS), "duplicate ids")
        for w in WORDS:
            self.assertTrue(w["id_words"] and w["en_words"])
            for t in w["id_words"] + w["en_words"]:
                self.assertRegex(t, r"^[a-z0-9][a-z0-9 -]*$")

    def test_every_accepted_word_is_right(self):
        for w in WORDS:
            for en in w["en_words"]:
                self.assertEqual(check(w, en, WORDS), "right", w["id"])

    def test_other_taught_words_are_wrong(self):
        for w in WORDS:
            for other in WORDS:
                said = other["en_words"][0]
                if said not in forms(w):
                    self.assertEqual(check(w, said, WORDS), "wrong", f"{w['id']} <- {said}")


    def test_examples(self):
        with open(os.path.join(HERE, "examples.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertGreater(len(rows), 500)
        for r in rows:
            self.assertIn(r["word"], BY_ID)
            self.assertTrue(len(r["tatoeba"]) == 2 and len(r["authors"]) == 2 and all(r["authors"]), r)
            self.assertFalse(BLOCK.search(r["en"].lower()) or r["en"] in DROP, r["en"])


class CheckTest(unittest.TestCase):
    def assertMark(self, word_id, text, mark):
        self.assertEqual(check(BY_ID[word_id], text, WORDS), mark, text)

    def test_base_model_mistakes(self):
        # Quiz answers from the first tutor trial, including the ones the base model marked wrongly.
        self.assertMark("animals-dog", "dog!", "right")
        self.assertMark("animals-dog", "cat!", "wrong")
        self.assertMark("colours-red", "blue", "wrong")
        self.assertMark("numbers-seven", "six", "wrong")
        self.assertMark("animals-chicken", "ciken", "close")

    def test_ways_of_answering(self):
        self.assertMark("animals-dog", "It's a dog", "right")
        self.assertMark("animals-dog", "itu dog ya", "right")
        self.assertMark("numbers-seven", "7", "right")
        self.assertMark("food-strawberry", "strawberries", "right")

    def test_not_an_answer(self):
        for text in ("", "gak tau", "anjing", "not a dog", "dog or cat"):
            self.assertMark("animals-dog", text, "wrong")


if __name__ == "__main__":
    unittest.main()
