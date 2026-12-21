# Open Model Lab

Small open models, finetuned on one 10 GB RTX 3080 and shared on Hugging Face. The README is the front page.

## Conventions

- Every experiment lives in `experiments/eNNN/` with a `run.py`, a `test_run.py` and a short README.
- Pin the base model by exact Hugging Face revision. Never download weights implicitly; real runs need `--allow-local-compute`.
- Score the base model and the finetune on the same held-out examples, written before training and never trained on.
- Change one thing per comparison. Record hardware, library versions and exact commands with every number. Keep failed runs.
- Label synthetic or smoke-test results as such. Don't present guesses as measurements.
- Never commit weights, checkpoints, raw run output, credentials or personal data. Weights go to Hugging Face.
- Check free memory with `free -h` before a GPU or training run. Stop on out-of-memory instead of switching device.
- Run each changed experiment's tests before opening a PR, e.g. `python3 -m unittest discover -s experiments/e001 -p 'test_*.py'`.
- When you add or change a result, update the Models table in README.md.
