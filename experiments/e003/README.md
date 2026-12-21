# E003: English tutor for Indonesian kids (text only)

Status: word list and answer checker done. Test set, baseline score and finetune not started.

Goal: a small model that can be the voice of a toy teaching English to Indonesian children aged 5 to 8. Text only for now.

## Design

The base Qwen3.5-2B is not reliable enough to teach on its own. In an informal 22-message trial, read by eye, it said "kucing" is English for *kucing* and praised "cat" as the answer for *anjing*. So the model is not in charge of facts:

- `words.jsonl`: 213 words in 16 topics. Edit the list in `build_words.py`.
- `check.py`: plain code marks an answer `right`, `close` or `wrong`.
- The model gets the word and the mark, and only does the talking.
- Danger topics (strangers, injury, abuse) get fixed replies written by people. Not written yet.

## Word list check

The list was written for this experiment, then compared with Tatoeba's human-translated sentences: 210 of 213 words had at least one sentence pair containing both sides. The other three (*gayung*, *buaya*, *jagung*) have no direct support there. Ambiguous entries (*jalan*, *gambar*, *jam*) were tightened afterwards. **A fluent Indonesian speaker has not reviewed the list yet.** That is required before any child uses it.

## Data sources

| Source | Use | Licence |
|---|---|---|
| [Tatoeba](https://tatoeba.org/en/downloads) | Example sentences, about 25,900 Indonesian-English pairs | CC BY 2.0 FR, credit the authors |
| [Wordnet Bahasa](https://sourceforge.net/p/wn-msa/tab/HEAD/tree/) | Possible extra synonyms. Noisy, never use unreviewed | MIT |
| [NNCES](https://www.kaggle.com/datasets/kodaliradha20phd7093/nonnative-children-english-speech-nnces-corpus) | Later, speech: 50 Telugu-speaking children aged 8 to 12 speaking English | Listed as CC0 |

Nothing has been trained on these yet.

## Run (from the repo root)

```
python3 experiments/e003/build_words.py
python3 -m unittest discover -s experiments/e003 -p 'test_*.py'
```
