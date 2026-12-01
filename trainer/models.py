"""Inspect and explicitly download MiniMax Music 3 weights."""

from __future__ import annotations

import threading
import inspect
from pathlib import Path

from trainer.paths import load_settings

REPO = 'Comfy-Org/MiniMax-Music-3'
DAV_REPO = 'MiniMaxAI/MiniMax-Music3'

# Required trainer checkpoints. Layout matches a normal ComfyUI models/ tree.
MODEL_FILES = {
    'dit': {
        'filename': 'diffusion_models/minimax_music3_dit_fp16.safetensors',
        'repo_filename': 'diffusion_models/minimax_music3_dit_fp16.safetensors',
        'settings_key': 'dit_path',
        'url_key': 'dit',
        'label': 'DiT fp16',
        'required': True,
        'download_root': 'models',
    },
    'text_encoder': {
        'filename': 'text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
        'repo_filename': 'text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
        'settings_key': 'text_encoder_path',
        'url_key': 'text_encoder',
        'label': 'Text encoder (pruned INT8)',
        'required': True,
        'download_root': 'models',
    },
    'vae': {
        'filename': 'vae/minimax_music3_dav.safetensors',
        'repo_filename': 'vae/minimax_music3_dav.safetensors',
        'settings_key': 'vae_path',
        'url_key': 'vae',
        'label': 'DAV VAE',
        'required': True,
        'download_root': 'models',
    },
}

# The official dav.pth is optional: it makes preprocessing a one-pass encode,
# while the Comfy DAV safetensors can still be used with slower inversion.
OPTIONAL_MODEL_FILES = {
    'dav_encoder': {
        'filename': 'vae/dav.pth',
        'repo_filename': 'dav.pth',
        'repo': DAV_REPO,
        'settings_key': 'dav_encoder_path',
        'url_key': 'dav_encoder',
        'label': 'DAV encoder (optional dav.pth)',
        'required': False,
        'download_root': 'parent',
    },
}

ALL_MODEL_FILES = {**MODEL_FILES, **OPTIONAL_MODEL_FILES}
_DOWNLOAD_LOCK = threading.Lock()


def resolve_model_path(spec: dict, settings: dict) -> Path | None:
    configured = (settings.get(spec['settings_key']) or '').strip()
    if configured and Path(configured).name:
        return Path(configured)
    models_root = (settings.get('models_root') or '').strip()
    if models_root:
        return Path(models_root) / spec['filename']
    return None


def _dest(spec: dict, settings: dict) -> Path:
    dest = resolve_model_path(spec, settings)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest
    raise RuntimeError(
        'Set Settings → models root (or an explicit model path) before downloading weights.'
    )


def _status_item(key: str, spec: dict, settings: dict) -> dict:
    try:
        dest = _dest(spec, settings)
        exists = dest.exists()
        size = dest.stat().st_size if exists else 0
        error = ''
    except RuntimeError as err:
        dest = Path('')
        exists = False
        size = 0
        error = str(err)
    return {
        'key': key,
        'label': spec['label'],
        'path': str(dest) if dest.name else '',
        'url': (settings.get('model_urls') or {}).get(spec['url_key'], ''),
        'filename': spec['filename'],
        'exists': exists,
        'ready': exists and size > 1024,
        'bytes': size,
        'required': bool(spec.get('required', False)),
        'error': error,
    }


def model_status() -> dict:
    settings = load_settings()
    required = {
        key: _status_item(key, spec, settings)
        for key, spec in MODEL_FILES.items()
    }
    optional = {
        key: _status_item(key, spec, settings)
        for key, spec in OPTIONAL_MODEL_FILES.items()
    }
    configured = bool(
        str(settings.get('models_root') or '').strip()
        or any(str(settings.get(spec['settings_key']) or '').strip() for spec in ALL_MODEL_FILES.values())
    )
    return {
        'repo': REPO,
        'models': required,
        'optional_models': optional,
        'configured': configured,
        'ready': configured and all(item['ready'] for item in required.values()),
    }


def download_one(key: str, log=print) -> Path:
    if key not in ALL_MODEL_FILES:
        raise KeyError(key)
    settings = load_settings()
    spec = ALL_MODEL_FILES[key]
    dest = _dest(spec, settings)
    if dest.exists() and dest.stat().st_size > 1024:
        log(f'{spec["label"]} already present: {dest}')
        return dest

    log(f'Downloading {spec["label"]} → {dest}')
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as err:
        raise RuntimeError(
            'huggingface_hub is required. Restart start.bat or install requirements.txt.'
        ) from err

    repo = spec.get('repo') or REPO
    if spec.get('download_root') == 'parent':
        local_dir = dest.parent
    else:
        local_dir = dest.parent.parent
    with _DOWNLOAD_LOCK:
        download_kwargs = {
            'repo_id': repo,
            'filename': spec.get('repo_filename') or spec['filename'],
            'local_dir': str(local_dir),
        }
        # huggingface_hub removed this legacy flag in v1.x; retain
        # compatibility with the older versions supported by requirements.txt.
        if 'local_dir_use_symlinks' in inspect.signature(hf_hub_download).parameters:
            download_kwargs['local_dir_use_symlinks'] = False
        downloaded = hf_hub_download(
            **download_kwargs,
        )
    downloaded_path = Path(downloaded)
    if downloaded_path.resolve() != dest.resolve():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        downloaded_path.replace(dest)
    if not dest.exists() or dest.stat().st_size <= 1024:
        raise FileNotFoundError(f'Download finished but {dest} is missing or empty')
    log(f'{spec["label"]} ready ({dest.stat().st_size / 1e6:.0f} MB)')
    return dest


def ensure_music3_models(log=print, keys=None, *, allow_download: bool = False) -> dict:
    """Require configured model files; download only after explicit opt-in."""
    wanted = list(keys or MODEL_FILES)
    unknown = [key for key in wanted if key not in ALL_MODEL_FILES]
    if unknown:
        raise KeyError(', '.join(unknown))

    status = model_status()
    items = {**status.get('models', {}), **status.get('optional_models', {})}
    missing = [key for key in wanted if not items.get(key, {}).get('ready')]
    if missing and not allow_download:
        details = []
        for key in missing:
            item = items.get(key) or {}
            details.append(f'{item.get("label", key)} → {item.get("path") or "set models_root first"}')
        raise FileNotFoundError(
            'Required Music 3 checkpoint(s) are missing: '
            + '; '.join(details)
            + '. Open Settings, set models_root (or explicit paths), '
            'then confirm Download.'
        )
    for key in missing:
        download_one(key, log=log)
    status = model_status()
    items = {**status.get('models', {}), **status.get('optional_models', {})}
    for key in wanted:
        item = items.get(key) or {}
        if item.get('ready'):
            log(f'{item["label"]} OK: {item["path"]}')
    return status
