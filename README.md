# MiniMax Music 3 Voice LoRA

Standalone local trainer with an [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit)-style web UI. Drop in audio, caption it, train a LoRA on ComfyUI’s **MiniMax Music 3 fp16 DiT**, and export adapters in a format that stock `LoraLoader` can load.

![Jobs](docs/screenshots/jobs.png)

## Features

- **Datasets** — create folders, drop audio, edit captions / lyrics / trigger in the browser
- **Jobs** — guided form + Advanced JSON, GPU VRAM dropdown (6–48 GB), Voice identity / Speed / Quality presets
- **Live Run** — loss chart, VRAM, console, mid-train sample WAVs (open from Jobs during or after a run)
- **Comfy-ready exports** — `lora_down` / `lora_up` keys; optional auto-copy into your Comfy `loras/` folder
- **Auto-resume** — continues from `train_state.pt` + latest LoRA after Stop
- **VRAM benchmark** — New Job can probe DAV / text-encode windows before a long cache

## Requirements

- Windows + NVIDIA GPU (CUDA)
- **CPython 3.11, 3.12, or 3.13** — not the experimental **3.13t** free-threading build (no PyTorch / safetensors wheels)
- [Comfy-Org MiniMax Music 3](https://huggingface.co/Comfy-Org/MiniMax-Music-3) weights in your ComfyUI `models/` tree (or download them from the Settings page after confirming)
- Optional: MiniMax `dav.pth` (full Flow-VAE encoder). Comfy’s DAV file is decoder-only; without an encoder, preprocess inverts latents (slower)

## Quick start

1. Clone this repo
2. Run `start.bat` (first launch creates `.venv` and installs CUDA PyTorch + deps, then waits for the UI)
3. Open [http://127.0.0.1:8676](http://127.0.0.1:8676)
4. **Settings** → set **models root** (your Comfy `models` folder) and optional LoRA / workflow copy dirs
5. **Settings** → inspect the three required checkpoints and press **Download missing required** only when you want the trainer to fetch them from Hugging Face
6. **Datasets** → create a folder, add audio, edit captions
7. **New Job** → pick the dataset, GPU preset, save, then **Start** from Jobs (**Live** works while training and after the job finishes)

If an existing installation reports a missing `comfy_kitchen` module, set `MINIMAX_REINSTALL=1` in Command Prompt and run `start.bat` once to refresh its dependencies.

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
source_group: song-01
lyrics:
Verse
…
Chorus
…
```

`[trigger]` in captions is replaced with the dataset’s one canonical trigger. If sidecars contain different trigger values, preprocessing stops before any expensive cache work; use **Apply trigger to all clips**. Audio is resampled to **44.1 kHz stereo**.

### Dataset recipe

Use **5–10 varied full songs** from the same singer when possible. One song is a smoke test and usually teaches arrangement or performance memorization rather than a robust identity. If full songs are unavailable, use **5–20 manually cut clips of 20–60 seconds**, and set the same `source_group` in each sidecar when several cuts came from one recording. This lets holdout validation keep related cuts together.

The default recipe uses **16-second overlapping tiles** (2s overlap) with a matching 16-second train crop, so the whole song is used instead of the first 16s of a 45s window. Keep captions consistent, include the same trigger in every clip, and put that exact literal in **Vocal Details** at inference. For a mixed song, enable vocal-forward preprocessing only when you accept its extra dependency and artifacts; isolated vocal stems are preferable.

## Jobs & Live Run

![New Job](docs/screenshots/new-job.png)

- **Jobs** — status, Start / Stop / Open / Live / Dataset / Clone / Delete  
  - **Live** reopens chart, console, and samples after the job finishes  
  - **Start** / **Stop** follow job state
- **New Job** — guided form + Advanced JSON; GPU VRAM dropdown; presets: Voice identity, Speed (16s tiles), Quality (45s chunks + EMA)
- **Live Run** — opened from Jobs (not the sidebar): loss chart, VRAM, console, mid-train samples, Force Sample, best LoRA

![Live Run](docs/screenshots/live-run.png)

Training **auto-resumes** from `train_state.pt` + latest LoRA after Stop (checkpoints also save every N steps).

### Recommended defaults

Solid starting point (Speed-style):

- LoRA rank / alpha **32**
- **adamw8bit**, LR **1e-4**, constant schedule
- batch 1, grad accum **4**, bf16, gradient checkpointing
- **16s overlapping tiles** (`chunk_seconds: 16`, 2s overlap) + **train_crop_seconds: 16** so the whole song is trained, not a prefix of a 45s window
- text cache encodes the **full tile**; changing crop does not rebuild DAV
- use the **Voice identity** preset when you have at least 3 source groups; it enables group-aware 20% holdout validation
- keep_best on train MA, or on holdout when the preset has a valid group split

Optional: Quality preset (45s chunks, full crop, EMA 0.999, cosine + warmup), or holdout validation when you have several chunks.

Example job template: [`config/examples/voice_lora.example.json`](config/examples/voice_lora.example.json).

## Training engine

1. **Preprocess** — chunk audio → DAV latents + text cond cache; unload VAE / Hybrid-LM when possible  
2. **Train** — fp16 DiT + LoRA, CONST flow-matching. Exports ComfyUI keys `lora_down` / `lora_up`

Output: `output/jobs/<name>/lora/music3_voice_<name>.safetensors` (+ `_best`, step checkpoints). Optionally copied to your Comfy `loras/` folder from Settings.

## ComfyUI after training

On launch, the trainer can copy `workflows/music3_lora.json` into your Comfy workflows folder (set **workflows copy dir** in Settings). That graph adds `LoraLoader` between `UNETLoader` and `KSampler`.

- Put the exact dataset trigger in **Vocal Details** (not only in Arrangement or lyrics)
- Strength **0.7–1.1**, CLIP strength **0**
- Prefer the **best** LoRA file when available

Stock loading verifies adapter compatibility at the file level. The trainer builds conditioning from captions and lyrics, so the generated plan can differ from the target recording. An audible effect in trainer previews can vary in stock inference, especially for voice identity. Compare the base model and adapter with the same prompt, seed, and sampler settings before judging an export. See [issue #6](https://github.com/ThuGie/Music-3-Lora/issues/6) for the ongoing investigation.

Fallback node pack: `comfy_nodes/ComfyUI-MiniMax-Music3-LoRA` (only if stock `LoraLoader` misses keys). Set **custom nodes dir** in Settings to auto-copy.

## Inspect weights

```bat
.venv\Scripts\python -m trainer.inspect
```

Checks that the fp16 DiT has `to_qkv` and whether the DAV file includes encoder keys.

## AI & contributions

This project was built with AI assistance. Pull requests that include AI-generated code are welcome; they are merged only after a human review (paths, behavior, and that they still fit a portable local trainer).

Do not commit `config/settings.json`, `jobs/*.json`, `output/`, or personal audio/weights.

## License

MIT — see [LICENSE](LICENSE).
