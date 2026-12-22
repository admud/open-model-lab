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

The list was written for this experiment, then compared with two public sources: Tatoeba's human-translated sentences (210 of 213 words have a sentence pair containing both sides) and Wordnet Bahasa linked to Princeton WordNet 3.0 (203 of 213). 212 words are supported by at least one. The exception is *jam dinding* (clock); plain *jam* also means hour, so the longer form is kept.

This shows the translations exist, not that each is the best word to teach a child. **A fluent Indonesian speaker still has to review the list before any child uses it.**

`examples.jsonl` holds up to three short sentences per word from Tatoeba, filtered for children by a block list and one read-through. Each row credits its two authors. These sentences are CC BY 2.0 FR, not this repo's licence.

## Data sources

| Source | Use | Licence |
|---|---|---|
| [Tatoeba](https://tatoeba.org/en/downloads) | `examples.jsonl`, picked from about 25,900 Indonesian-English pairs | CC BY 2.0 FR, credit the authors |
| [Wordnet Bahasa](https://sourceforge.net/p/wn-msa/tab/HEAD/tree/) | Cross-check only. Noisy | MIT |
| [NNCES](https://www.kaggle.com/datasets/kodaliradha20phd7093/nonnative-children-english-speech-nnces-corpus) | Later, speech: 50 Telugu-speaking children aged 8 to 12 speaking English | Listed as CC0 |

Nothing has been trained on these yet.

## Run (from the repo root)

```
python3 experiments/e003/build_words.py
python3 experiments/e003/build_examples.py DIR   # DIR: Tatoeba export files, see the script
python3 -m unittest discover -s experiments/e003 -p 'test_*.py'
```
