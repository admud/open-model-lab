"""Mark a child's English answer against the word list. The model never decides what is right.

check(word, text) returns "right", "close" (a likely misspelling) or "wrong".
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
# Words a child may say around the answer, in either language.
FILLER = set("a an the it is its it's this that i think um uh itu ini adalah namanya bahasa inggrisnya "
             "kayaknya mungkin jawabannya kiko ya dong deh sih".split())


def load_words(path=os.path.join(HERE, "words.jsonl")):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean(text):
    tokens = re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))
    return " ".join(t for t in tokens if t not in FILLER)


def forms(word):
    """Accepted spellings: each English word plus its regular plural."""
    out = set()
    for en in word["en_words"]:
        out |= {en, en + "s", en + "es"}
        if en.endswith("y"):
            out.add(en[:-1] + "ies")
    return out


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def check(word, text, words):
    said = clean(text)
    if said in forms(word):
        return "right"
    # A different real lesson word is a wrong answer, not a typo: "cat" for "hat".
    if any(said in forms(w) or said in w["id_words"] for w in words):
        return "wrong"
    for en in word["en_words"]:
        allowed = 0 if len(en) < 4 else 1 if len(en) < 6 else 2
        if said and 0 < distance(said, en) <= allowed:
            return "close"
    return "wrong"
