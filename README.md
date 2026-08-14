# MiniMax Music 3 Voice LoRA

Standalone Desktop trainer with an [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit)-style web GUI. Drop in MP3s, configure a job, train a LoRA on ComfyUI’s **MiniMax Music 3 fp16 DiT**, and load it with stock `LoraLoader`.

Launch: `start.bat` → [http://127.0.0.1:8676](http://127.0.0.1:8676)

`start.bat` uses **CPython 3.13 / 3.12 / 3.11**, never the experimental **3.13t** free-threading build. That ABI has no PyTorch or safetensors wheels, so pip tries to compile them with Rust and fails. The venv lives on `E:\MiniMax-Music3-LoRA-venv` (Desktop `.venv` is a junction) so the CUDA torch wheel does not fill C:.

This is not ACE-Step, Seed-VC, RVC, or MiniMax H3. Music 3 DiT only. INT8 convrot DiT is not a train target.

## What you need

Download Comfy-Org weights into your ComfyUI models folders (defaults point at `E:\ComfyUI2`):

- [minimax_music3_dit_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/diffusion_models/minimax_music3_dit_fp16.safetensors)
- [minimax_music3_text_encoder_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors)
- [minimax_music3_dav.safetensors](https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/vae/minimax_music3_dav.safetensors)

Weights can live under a shared models folder (e.g. Comfy-Desktop) so you do not re-download them. **This app does not import ComfyUI Python** — text conditioning loads the Hybrid-LM safetensors standalone.

Optional: MiniMax `dav.pth` (full Flow-VAE encoder) as `dav_encoder_path`. ComfyUI’s DAV file is decoder-only; without an encoder the trainer inverts latents (slower preprocess).

## Dataset

Open **Datasets** in the UI (not just a folder path on the job):

- Create a folder, drop or upload MP3/WAV/FLAC
- Play clips, see a waveform, edit the matching `song.txt` (caption, genre, BPM, key, lyrics)
- Fill missing captions from the default template
- Import from another folder, rename/delete, **Explorer**
- **Use in job** copies that folder onto a new job

On disk:

```
datasets/my_voice/
  61. Fjord.mp3
  61. Fjord.txt          # caption / genre / bpm / key / lyrics
```

Each MP3 is paired with a `.txt` of the same name. Preprocess builds the Music 3 caption from `caption` + `genre`/`bpm`/`key`, replaces `[trigger]` with `custom_tag` (the trigger word), and turns `Verse` / `Chorus` headings into `[Verse]` / `[Chorus]`. Audio is resampled to **44.1 kHz stereo**.

## GUI

- **Jobs** — status, step, loss, start / stop / clone / delete
- **New Job** — simple cards + Advanced JSON for the full `JobConfig`
- **Live Run** — loss chart, VRAM, log tail, sample WAV player
- **Settings** — ComfyUI root, model files, output dir, port `8676`, optional UI token

Defaults match Toolkit habits: rank 32, 3000 steps, `1e-4`, adamw8bit, save/sample every 250, bf16, cache + unload the text encoder.

## Training engine

1. **Preprocess** — chunk audio → DAV latents (`latents.pt`) + MiniMaxMusic3 AR cond (`cond.pt`). Unload VAE and the 8B Hybrid-LM.
2. **Train** — fp16 DiT + LoRA. CONST flow-matching (`x_t = σ·noise + (1-σ)·x0`, DiT timestep `1-σ`, target `noise-x0`). Checkpoints are ComfyUI keys `lora_down` / `lora_up`.

Smoke test: overfit 1–2 clips for a few hundred steps. If the trigger does nothing in ComfyUI, keys or the flow convention are wrong.

Output: `output/jobs/<name>/lora/music3_voice_<name>.safetensors`, also copied to `E:\ComfyUI2\models\loras\minimax_music3\`.

## ComfyUI after a job

`start.bat` copies `workflows/music3_lora.json` to `E:\ComfyUI2\user\default\workflows\`. That graph expands the official Music 3 subgraph with `LoraLoader` between `UNETLoader` and `KSampler`.

Put the trigger in **Vocal Details**. Strength **0.7–1.1**, CLIP strength **0**.

Fallback node `MiniMaxMusic3LoraLoader` is copied to `custom_nodes/ComfyUI-MiniMax-Music3-LoRA` only for the case native `LoraLoader` misses keys.

## Inspect weights

```
.venv\Scripts\python -m trainer.inspect
```

Prints whether the fp16 DiT has `to_qkv` and whether the DAV file includes encoder keys.

## Out of scope

ACE-Step / Seed-VC / RVC, training the 8B Hybrid-LM, INT8 convrot DiT, MiniMax music-cover API, cloud multi-user auth.
