# ![Open Model Lab: small open models finetuned on one gaming GPU](assets/social-cover.gif)

Small open models, finetuned on one 10 GB RTX 3080 and shared on Hugging Face. Every model comes with its training recipe and a before-and-after test.

[See the models](#models) · [Run the first experiment](#run-the-first-experiment) · [Add your numbers](CONTRIBUTING.md)

## Models

| # | Model | What it does | Base model | Before → after | Download |
|---|---|---|---|---|---|
| E004 | Bibi & Rubi, anime video | Makes 2-second clips of two anime characters who look the same in every scene | [Wan2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | Character redrawn each time → same character in 8 of 8 scenes, judged by eye ([details](experiments/e004/README.md)) | [LoRA](https://huggingface.co/muhddahlan/Bibi-Rubi-Wan2.1-1.3B-LoRA) |
| E002 | Indonesian order extractor | Turns a chat order like "kak pesan kaos item 2 @85rb, cod ke sby" into JSON: items, total, payment, city. Indonesian, English or mixed | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 27/100 → 84/100 exact JSON on the hardest test ([details](experiments/e002/README.md)) | [Model](https://huggingface.co/muhddahlan/Pesan-Qwen3.5-2B) · [LoRA](https://huggingface.co/muhddahlan/Pesan-Qwen3.5-2B-LoRA) |
| E001 | JSON extraction smoke test | Turns "4 units of iota" into `{"item": "iota", "quantity": 4}` | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 0/12 → 12/12 exact JSON | Test run, not published |

E002 is our first published model. It still makes mistakes, and its page lists them. A GGUF file is not out yet.

## Run the first experiment

E001 trains a small adapter on 8 examples, then scores the base model and the adapter on 4 examples neither has seen. It runs on a CPU in under 2 minutes, with no GPU needed.

```sh
git clone https://github.com/admud/open-model-lab && cd open-model-lab
python3 -m venv .venv && . .venv/bin/activate
pip install torch transformers peft accelerate safetensors jinja2
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
python experiments/e001/run.py --mode lora --device cpu --allow-local-compute > e001-lora.json
```

Use `--device cuda` on an NVIDIA GPU. Add `--mode benchmark` to time generation with and without the KV cache.

<details>
<summary>See what we measured</summary>

Measured on 21 Dec 2026, on a CPU under WSL2, with torch 2.16.0, transformers 5.27.1 and peft 0.22.0.

| Run | Base model | With adapter |
|---|---|---|
| Exact JSON on 4 unseen examples × 3 repeats | 0/12 | 12/12 |
| Stopped cleanly at the end of the answer | 12/12 | 12/12 |

The base model wraps its answer in a code block and capitalises the item name. The adapter learns to drop both. This is a formatting result on synthetic examples, not a claim about general quality.

| Generation speed, same 12 prompts | Without KV cache | With KV cache |
|---|---|---|
| Decode speed | 2.9 tokens/s | 10.9 tokens/s |
| Identical output tokens | 12/12 pairs | 12/12 pairs |

</details>

## How every result is tested

- The base model and the finetune are scored on the same test examples, written before training and never trained on.
- Each comparison changes one thing. Hardware, settings and prompts stay the same.
- Every number lists the hardware, library versions and exact commands, so you can rerun it.
- Failed runs are recorded too.

## Related

- **[AI Builder Playbook](https://github.com/admud/ai-builder-playbook):** copy a prompt, try it on a real task and check the result.
- **[Taste Index](https://github.com/admud/taste-index):** landing page inspiration and a free landing page audit tool.

## Follow the builds

[Mud AI Builder](https://github.com/admud/mudaibuilder) · [X @md_argv](https://x.com/md_argv) · [LinkedIn](https://www.linkedin.com/in/mudddahlan/) · [Instagram demos](https://www.instagram.com/mudaibuilder/)

## License

Code is under the [Apache License 2.0](LICENSE). Each published model keeps its base model's license, stated on its Hugging Face page.
