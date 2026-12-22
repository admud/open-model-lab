"""Pick short example sentences for the lesson words from Tatoeba (CC BY 2.0 FR). Writes examples.jsonl.

python build_examples.py DIR
DIR holds ind_sentences_detailed.tsv.bz2, ind-eng_links.tsv.bz2 and eng_sentences_detailed.tsv.bz2 from
https://downloads.tatoeba.org/exports/per_language/
Each row keeps the sentence ids and authors, which the licence asks us to credit.
"""
import bz2
import json
import os
import re
import sys

from check import HERE, forms, load_words

PER_WORD, MAX_WORDS = 3, 7
# Not for a 5 to 8 year old. Whole English words.
BLOCK = re.compile(r"\b(kill\w*|dead|die[sd]?|dying|death|murder\w*|blood\w*|gun|guns|shot|shoot\w*|knife|war|bomb\w*|drunk|"
                   r"beer|wine|alcohol|drugs?|smok\w+|cigar\w*|sex\w*|naked|nude|kiss\w*|breasts?|hell|damn\w*|shit|bullshit|"
                   r"fuck\w*|ass|stupid|idiot\w*|hate\w*|ugly|fat|suicid\w*|devil|steal\w*|stole\w*|thief|prison|poison\w*|"
                   r"hit|beat\w*|slap\w*|punch\w*|cancer|divorc\w*|pregnan\w*|god|allah|jesus|bet|gambl\w*|lover|wife|husband|"
                   r"communist|ghosts?|bleeds?|sink|overturned|flipped|raw|broke|fire|stinks?|dish soap|ran over)\b")
# Read by eye and dropped: jokes, wrong translations, or facts that would confuse a child.
DROP = {"My dog meows.", "Let's eat Grandma.", "Ten paper plates cost one dollar.", "What's the difference between a duck?",
        "The moon doesn't exist.", "Tom lied in bed.", "See with your ears.", "My dog eats grapes.", "Tom quit school.",
        "I'm a potato.", "I am a potato.", "Watch your mouth, Tom.", "She likes short skirts.", "Hands up!",
        "What is high sensitivity?",
        "Tom is slaughtering a sheep.", "Tom's ancestors were monkeys.", "Muslims don't eat snake.", "Name three angels.",
        "Tom has a Pikachu pillow.", "Sodium hydroxide is used in making soaps.", "I was born with twelve fingers.",
        "Tom should've kept his mouth shut.", "I peed my pants.", "Yanni found Skura's turtle.", "Asians eat rice."}


def rows(folder, name):
    with bz2.open(os.path.join(folder, name), "rt", encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f]


def main(folder):
    indo = {r[0]: r for r in rows(folder, "ind_sentences_detailed.tsv.bz2")}
    links = rows(folder, "ind-eng_links.tsv.bz2")
    need = {b for _, b in links}
    eng = {r[0]: r for r in rows(folder, "eng_sentences_detailed.tsv.bz2") if r[0] in need}
    pairs = [(indo[a], eng[b]) for a, b in links if a in indo and b in eng
             and len(eng[b][2].split()) <= MAX_WORDS and not BLOCK.search(eng[b][2].lower())
             and eng[b][2] not in DROP]
    pairs.sort(key=lambda p: (len(p[1][2].split()), int(p[0][0]), int(p[1][0])))
    total = covered = 0
    with open(os.path.join(HERE, "examples.jsonl"), "w", encoding="utf-8") as f:
        for word in load_words():
            find_id = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, word["id_words"])) + r")(ku|mu|nya)?(?![\w-])")
            find_en = re.compile(r"\b(" + "|".join(map(re.escape, sorted(forms(word)))) + r")\b")
            used, n = set(), 0
            for i, e in pairs:
                if n == PER_WORD:
                    break
                if e[2] in used or i[2] in used or not (find_id.search(i[2].lower()) and find_en.search(e[2].lower())):
                    continue
                used |= {e[2], i[2]}
                n += 1
                f.write(json.dumps({"word": word["id"], "indo": i[2], "en": e[2], "tatoeba": [int(i[0]), int(e[0])],
                                    "authors": [i[3], e[3]]}, ensure_ascii=False) + "\n")
            total += n
            covered += bool(n)
    print(total, "sentences for", covered, "words")


if __name__ == "__main__":
    main(sys.argv[1])
