# E004: two anime characters who stay the same in every video

A LoRA for Wan2.1 T2V 1.3B, trained on one RTX 3080 10 GB. [Model, demo video and known problems](https://huggingface.co/muhddahlan/Bibi-Rubi-Wan2.1-1.3B-LoRA).

## Result

| | Original model | LoRA at 1.0 | LoRA at 0.6 (recommended) |
|---|---|---|---|
| Same character in every scene | No | Yes | Yes, small details drift |
| Backgrounds | Richest | Plain and flat | Better |

Judged by eye on 8 test scenes, one seed each. There is no numeric score. The original model still draws richer backgrounds. At 0.6, held objects still change shape partway through a clip, and parks and fields look plain.

## How it was tested

- `test_prompts.json` was committed before any training clip was made.
- Four tests use a move and place never paired for that character in training. The other four use places that are not in training at all.
- The checkpoint (step 2,000) and the strength (0.6, out of 0.6, 0.8 and 1.0) were picked on the two prompts in `dev_prompts.json`.
- The test scenes had already been seen at strength 1.0 before 0.6 was tried, so they were not fully blind the second time.

## Settings

| | |
|---|---|
| Base | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` at `0fad780a534b6463e45facd96134c9f345acfa5b` |
| Data | 62 clips, 33 frames, 640×368, 16 fps, rendered in Blender |
| Training | LoRA rank 16, 2,000 steps, learning rate 1e-4, seed 0. About 4.7 s a step, 5.13 GiB peak |
| Making a clip | 30 steps, guidance 6, flow shift 8, seed 0. 61 to 72 s, 3.24 GiB peak. Excludes encoding the text and saving the video |
| Software | Python 3.12, torch 2.14.1, diffusers 0.43.0, transformers 5.18.0, peft 0.22.0. Blender clips: Python 3.13, bpy 5.3.1 |

## Run it

Download AvatarSample_E (Bibi) and AvatarSample_G (Rubi) from [VRoid Studio's CC0 models](https://opengameart.org/content/vroid-studio-cc0-models). `ffmpeg` must be installed. Run from this folder, with `MODEL` set to the downloaded base model.

```sh
python plan.py                                             # writes captions.json
python render_clips.py AvatarSample_E.vrm bibi clips       # needs bpy
python render_clips.py AvatarSample_G.vrm rubi clips
python encode.py $MODEL captions.json cap_emb.pt
python encode.py $MODEL test_prompts.json test_emb.pt
python train.py --model $MODEL --clips clips --emb cap_emb.pt --out run1
python generate.py --model $MODEL --emb test_emb.pt --out before
python generate.py --model $MODEL --emb test_emb.pt --out after --lora run1/step2000 --scale 0.6
```

`encode.py` moves the 23 GB text encoder through the GPU one block at a time, so it does not need 23 GB of memory. `train.py` saves every 100 steps and carries on from the last save if it stops.
