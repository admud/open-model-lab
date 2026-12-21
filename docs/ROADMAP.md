# Roadmap

Each step ends with a result in the README's Models table, or a written note on why it failed.

1. **E001 harness, done (smoke test).** Train an adapter, score base vs adapter on unseen examples, time generation with and without the KV cache.
2. **First published model.** Pick a task people need, write the test set first, train on the RTX 3080, publish weights and a GGUF on Hugging Face with a model card.
3. **Run it anywhere.** A one-command script to serve the GGUF with llama.cpp and measure speed on your own card.
4. **Community numbers.** Results from other GPUs, added through pull requests.
