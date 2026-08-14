"""Download Comfy-Org MiniMax Music 3 weights into the configured ComfyUI folders."""

from __future__ import annotations

from pathlib import Path

from trainer.paths import load_settings

REPO = 'Comfy-Org/MiniMax-Music-3'

MODEL_FILES = {
    'dit': {
        'filename': 'diffusion_models/minimax_music3_dit_fp16.safetensors',
        'settings_key': 'dit_path',
        'url_key': 'dit',
        'label': 'DiT fp16',
    },
    'text_encoder': {
        'filename': 'text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
        'settings_key': 'text_encoder_path',
        'url_key': 'text_encoder',
        'label': 'Text encoder (pruned INT8)',
    },
    'vae': {
        'filename': 'vae/minimax_music3_dav.safetensors',
        'settings_key': 'vae_path',
        'url_key': 'vae',
        'label': 'DAV VAE',
    },
}


def _dest(spec: dict, settings: dict) -> Path:
    configured = Path(settings.get(spec['settings_key']) or '')
    if configured.name:
        configured.parent.mkdir(parents=True, exist_ok=True)
        return configured
    models_root = (settings.get('models_root') or '').strip()
    if models_root:
        dest = Path(models_root) / spec['filename']
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest
    raise RuntimeError(
        'Set Settings → models root (or an explicit model path) before downloading weights.'
    )


def model_status() -> dict:
    settings = load_settings()
    items = {}
    for key, spec in MODEL_FILES.items():
        dest = _dest(spec, settings)
        items[key] = {
            'label': spec['label'],
            'path': str(dest),
            'url': settings.get('model_urls', {}).get(spec['url_key'], ''),
            'filename': spec['filename'],
            'exists': dest.exists(),
            'bytes': dest.stat().st_size if dest.exists() else 0,
        }
    return {'models': items, 'ready': all(item['exists'] for item in items.values())}


def download_one(key: str, log=print) -> Path:
    if key not in MODEL_FILES:
        raise KeyError(key)
    settings = load_settings()
    spec = MODEL_FILES[key]
    dest = _dest(spec, settings)
    if dest.exists() and dest.stat().st_size > 1024:
        log(f'{spec["label"]} already present: {dest}')
        return dest

    log(f'Downloading {spec["label"]} → {dest}')
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as err:
        raise RuntimeError('huggingface_hub is required to download Music 3 weights') from err

    downloaded = hf_hub_download(
        repo_id=REPO,
        filename=spec['filename'],
        local_dir=str(dest.parent.parent),
        local_dir_use_symlinks=False,
    )
    downloaded_path = Path(downloaded)
    if downloaded_path.resolve() != dest.resolve():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        downloaded_path.replace(dest)
    if not dest.exists():
        raise FileNotFoundError(f'Download finished but {dest} is missing')
    log(f'{spec["label"]} ready ({dest.stat().st_size / 1e6:.0f} MB)')
    return dest


def ensure_music3_models(log=print, keys=None) -> dict:
    from trainer.paths import load_settings, resolve_model_paths
    settings = resolve_model_paths(load_settings())
    status = model_status()
    wanted = keys or list(MODEL_FILES)
    for key in wanted:
        spec = MODEL_FILES[key]
        dest = Path(settings.get(spec['settings_key']) or '')
        if dest.exists():
            log(f'{spec["label"]} OK: {dest}')
            continue
        log(f'{spec["label"]} not found at {dest}. Searching models_root / common ComfyUI paths...')
        download_one(key, log=log)
    return model_status()
