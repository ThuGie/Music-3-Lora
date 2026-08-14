# MiniMax Music 3 Voice LoRA

Standalone local trainer with an [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit)-style web UI. Drop in audio, caption it, train a LoRA on ComfyUI’s **MiniMax Music 3 fp16 DiT**, and load the result with stock `LoraLoader`.

![Jobs](docs/screenshots/jobs.png)

## Features

- **Datasets** — create folders, drop audio, edit captions / lyrics / trigger in the browser
- **Jobs** — guided form + Advanced JSON, presets for speed / quality / 12 GB cards
- **Live Run** — loss chart, VRAM, console, mid-train sample WAVs (open from Jobs while training)
- **Comfy-ready exports** — `lora_down` / `lora_up` keys; optional auto-copy into your Comfy `loras/` folder
- **Auto-resume** — continues from `train_state.pt` + latest LoRA after Stop

## Requirements

- Windows + NVIDIA GPU (CUDA)
- **CPython 3.11, 3.12, or 3.13** — not the experimental **3.13t** free-threading build (no PyTorch / safetensors wheels)
- [Comfy-Org MiniMax Music 3](https://huggingface.co/Comfy-Org/MiniMax-Music-3) weights in your ComfyUI `models/` tree
- Optional: MiniMax `dav.pth` (full Flow-VAE encoder). Comfy’s DAV file is decoder-only; without an encoder, preprocess inverts latents (slower)

## Quick start

1. Clone this repo
2. Run `start.bat` (creates `.venv`, installs CUDA PyTorch + deps, opens the UI)
3. Open [http://127.0.0.1:8676](http://127.0.0.1:8676)
4. **Settings** → set **models root** (your Comfy `models` folder) and optional LoRA / workflow copy dirs
5. **Datasets** → create a folder, add audio, edit captions
6. **New Job** → pick the dataset, save, then **Start** from Jobs (use **Live** while training)

### Low disk on C:

By default `start.bat` uses a project-local `.venv`. To put the venv on another drive, either:

```bat
set MINIMAX_VENV_DIR=D:\venvs\MiniMax-Music3-LoRA
start.bat
```

or copy `start.local.example.bat` → `start.local.bat`, edit the path, and run that (gitignored).

### Weights

Place these under your ComfyUI models folders (or point Settings paths at them):

| File | Typical location |
|------|------------------|
| [minimax_music3_dit_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/diffusion_models/minimax_music3_dit_fp16.safetensors) | `models/diffusion_models/` |
| [minimax_music3_text_encoder_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors) | `models/text_encoders/` |
| [minimax_music3_dav.safetensors](https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/vae/minimax_music3_dav.safetensors) | `models/vae/` |

This app does **not** import ComfyUI Python — text conditioning loads the Hybrid-LM safetensors standalone.

Copy `config/settings.example.json` → `config/settings.json` if you want a starter file (the UI also writes settings on first run).

## Datasets

![Datasets](docs/screenshots/datasets.png)

Use the **Datasets** page (not only a folder path on the job):

- Create a folder, drop/upload MP3 · WAV · FLAC · OGG · M4A
- Play clips, edit the matching `.txt` (caption, genre, BPM, key, lyrics, trigger)
- Fill missing captions, import another folder, **Use in job**

On disk:

```text
datasets/my_voice/
  clip01.mp3
  clip01.txt
```

Example sidecar:

```text
caption: dry close-mic studio vocal, reference mix.
genre: pop, ballad
bpm: 80
key: D minor
signature: 4/4
is_instrumental: false
custom_tag: myvoice
lyrics:
Verse
…
Chorus
…
```

`[trigger]` in captions is replaced with `custom_tag` / the job trigger. Audio is resampled to **44.1 kHz stereo**.

## Jobs & Live Run

![New Job](docs/screenshots/new-job.png)

- **Jobs** — status, Start / Stop / Open / Live / Dataset / Clone / Delete  
  - **Live** is enabled only while that job is running  
  - **Start** / **Stop** follow job state
- **New Job** — guided form + Advanced JSON; presets: Speed (16s crop), Quality (full + EMA), 12GB safe
- **Live Run** — opened from Jobs (not the sidebar): loss chart, VRAM, console, mid-train samples, Force Sample, best LoRA

![Live Run](docs/screenshots/live-run.png)

Training **auto-resumes** from `train_state.pt` + latest LoRA after Stop (checkpoints also save every N steps).

### Recommended defaults

Solid starting point (Speed-style):

- LoRA rank / alpha **32**
- **adamw8bit**, LR **1e-4**, constant schedule
- batch 1, grad accum **4**, bf16, gradient checkpointing
- **train_crop_seconds: 16** + crop coverage
- keep_best on train MA

Optional: Quality preset (full crop, EMA 0.999, cosine + warmup), or holdout validation when you have several chunks.

Example job template: [`config/examples/voice_lora.example.json`](config/examples/voice_lora.example.json).

## Training engine

1. **Preprocess** — chunk audio → DAV latents + text cond cache; unload VAE / Hybrid-LM when possible  
2. **Train** — fp16 DiT + LoRA, CONST flow-matching. Exports ComfyUI keys `lora_down` / `lora_up`

Output: `output/jobs/<name>/lora/music3_voice_<name>.safetensors` (+ `_best`, step checkpoints). Optionally copied to your Comfy `loras/` folder from Settings.

## ComfyUI after training

On launch, the trainer can copy `workflows/music3_lora.json` into your Comfy workflows folder (set **workflows copy dir** in Settings). That graph adds `LoraLoader` between `UNETLoader` and `KSampler`.

- Put the trigger in **Vocal Details**
- Strength **0.7–1.1**, CLIP strength **0**
- Prefer the **best** LoRA file when available

Fallback node pack: `comfy_nodes/ComfyUI-MiniMax-Music3-LoRA` (only if stock `LoraLoader` misses keys). Set **custom nodes dir** in Settings to auto-copy.

## Inspect weights

```bat
.venv\Scripts\python -m trainer.inspect
```

Checks that the fp16 DiT has `to_qkv` and whether the DAV file includes encoder keys.

## License

MIT — see [LICENSE](LICENSE).
