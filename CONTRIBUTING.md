# Add your numbers

Ran an experiment on your own hardware? Open a PR and add your result. Results from other GPUs are the most useful contribution.

1. Run the experiment's command from the README without changing its settings.
2. Record your hardware (GPU or CPU, VRAM), your OS and your torch, transformers and peft versions.
3. Add a row to the experiment's results table. Put your raw JSON output in the PR description, not in the repo.
4. Say if anything failed or differed from our numbers. Failed runs count.
5. Submit one result per PR.

## Propose a new model

Open an issue first. Say what the model should do, which base model and license you'd use, and how you'd test it. The test examples must be written before training and kept out of training.

## Don't commit

Model weights, checkpoints, datasets you don't have rights to share, credentials or personal data. Weights go to Hugging Face, not this repo.
