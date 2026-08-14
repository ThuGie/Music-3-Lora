"""Mid-train Music 3 audio samples (euler / CONST flow)."""

from __future__ import annotations

from pathlib import Path

import torch

from trainer.audio import save_wav
from trainer.flow import flow_euler_sample
from trainer.keys import DAV_SAMPLE_RATE, seconds_to_latent_frames


def align_uncond(uncond: torch.Tensor, frames: int) -> torch.Tensor:
    """Match CFG uncond time length to the sample cond (B, T, D)."""
    if uncond.ndim == 2:
        uncond = uncond.unsqueeze(0)
    if uncond.shape[1] == frames:
        return uncond
    stretched = torch.nn.functional.interpolate(
        uncond.transpose(1, 2),
        size=frames,
        mode='linear',
        align_corners=False,
    )
    return stretched.transpose(1, 2)


def load_cfg_uncond(cache_dir: Path, cond_frames: int):
    """Prefer sample_uncond.pt (encoded at sample duration) over train uncond.pt."""
    cache = Path(cache_dir)
    sample_path = cache / 'sample_uncond.pt'
    train_path = cache / 'uncond.pt'
    path = sample_path if sample_path.exists() else train_path
    if not path.exists():
        return None
    payload = torch.load(path, map_location='cpu', weights_only=True)
    tensor = payload.get('cond', payload) if isinstance(payload, dict) else payload
    return align_uncond(tensor, cond_frames)


@torch.inference_mode()
def generate_samples(model, dav, cache_dir: Path, sample_cfg, step: int, device: str, dtype, log=print, on_progress=None):
    if sample_cfg.disable:
        return []
    cond_dir = Path(cache_dir) / 'sample_cond'
    files = sorted(cond_dir.glob('*.pt'))
    if not files:
        log('No cached sample prompts; skip sampling.')
        return []

    out_dir = Path(cache_dir).parent / 'samples' / f'step_{step:06d}'
    out_dir.mkdir(parents=True, exist_ok=True)

    latent_frames = seconds_to_latent_frames(sample_cfg.duration_seconds)
    saved = []
    was_training = model.training
    model.eval()
    if on_progress:
        on_progress({
            'message': f'Sampling at step {step}',
            'detail': 'Loading DAV decoder onto GPU',
            'action': 'dav_load',
            'log_line': 'Loading DAV for sampling',
        })
    dav.to(device)

    generator = torch.Generator(device=device)
    # Fixed seed across steps so A/B listening shows LoRA change, not new noise.
    # Prompt index keeps multi-prompt samples distinct from each other.
    base_seed = int(sample_cfg.seed)

    # Match training amp: sample activations use train dtype; autocast covers fp32 weights.
    param_dtype = next(model.parameters()).dtype
    sample_dtype = dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else param_dtype

    for i, path in enumerate(files):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        cond = payload['cond'] if isinstance(payload, dict) else payload
        caption = payload.get('caption') if isinstance(payload, dict) else None
        if caption:
            log(f'Sample prompt {i}: {caption[:180]}{"…" if len(caption) > 180 else ""}')
        cond = cond.to(device=device, dtype=sample_dtype)
        if cond.ndim == 2:
            cond = cond.unsqueeze(0)
        generator.manual_seed(base_seed + i)
        noise = torch.randn(
            1, 128, latent_frames,
            device=device,
            dtype=sample_dtype,
            generator=generator,
        )
        uncond_b = None
        if sample_cfg.cfg != 1.0:
            uncond_b = load_cfg_uncond(cache_dir, int(cond.shape[1]))
            if uncond_b is not None:
                uncond_b = uncond_b.to(device=device, dtype=sample_dtype)
                if uncond_b.ndim == 2:
                    uncond_b = uncond_b.unsqueeze(0)
        if on_progress:
            on_progress({
                'message': f'Sampling at step {step}',
                'detail': f'Prompt {i + 1}/{len(files)} · starting euler ({sample_cfg.sampler_steps} steps, CFG {sample_cfg.cfg})',
                'action': 'sample',
            })

        def on_euler(euler_i, euler_n, sigma_v, window_note=''):
            if on_progress:
                extra = f' · {window_note}' if window_note else ''
                on_progress({
                    'message': f'Sampling at step {step} · prompt {i + 1}/{len(files)}',
                    'detail': f'Euler {euler_i}/{euler_n} | s={sigma_v:.3f} | CFG {sample_cfg.cfg} | {sample_cfg.duration_seconds:.0f}s{extra}',
                    'action': 'sample',
                    'window': window_note.replace('window ', '') if window_note else '',
                    'sigma': sigma_v,
                    'log_line': f'sample prompt {i + 1}/{len(files)} euler {euler_i}/{euler_n}{extra} s={sigma_v:.3f}',
                })

        latent = flow_euler_sample(
            model,
            noise,
            cond,
            steps=sample_cfg.sampler_steps,
            cfg=sample_cfg.cfg,
            uncond=uncond_b,
            device=device,
            dtype=sample_dtype,
            on_step=on_euler,
        )
        if on_progress:
            on_progress({
                'message': f'Sampling at step {step}',
                'detail': f'Prompt {i + 1}/{len(files)} · DAV decode',
                'action': 'decode',
                'log_line': f'sample prompt {i + 1}/{len(files)} decoding WAV',
                'always_log': True,
            })
        audio = dav.decode(latent.float())
        wav_path = out_dir / f'sample_{i:02d}.wav'
        save_wav(wav_path, audio.squeeze(0), DAV_SAMPLE_RATE)
        saved.append(str(wav_path))
        log(f'Sample {wav_path.name}')
        del audio, latent, cond, noise

    dav.to('cpu')
    if torch.cuda.is_available():
        from trainer.cuda_gc import empty_cuda
        empty_cuda()
    if was_training:
        model.train()
    return saved
