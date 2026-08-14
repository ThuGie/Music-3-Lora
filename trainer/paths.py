"""App paths and Settings.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = APP_ROOT / 'config'
SETTINGS_PATH = CONFIG_DIR / 'settings.json'
JOBS_DIR = APP_ROOT / 'jobs'
DATASETS_DIR = APP_ROOT / 'datasets'
OUTPUT_DIR = APP_ROOT / 'output'
UI_DIR = APP_ROOT / 'ui'
WORKFLOWS_DIR = APP_ROOT / 'workflows'

DEFAULT_SETTINGS = {
    'models_root': r'E:\Comfy-Desktop\ComfyUI-Shared\models',
    'music3_root': '',
    'dit_path': r'E:\Comfy-Desktop\ComfyUI-Shared\models\diffusion_models\minimax_music3_dit_fp16.safetensors',
    'text_encoder_path': r'E:\Comfy-Desktop\ComfyUI-Shared\models\text_encoders\minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
    'vae_path': r'E:\Comfy-Desktop\ComfyUI-Shared\models\vae\minimax_music3_dav.safetensors',
    'dav_encoder_path': '',
    'lora_copy_dir': r'E:\Comfy-Desktop\ComfyUI-Shared\models\loras\minimax_music3',
    'workflows_copy_dir': r'E:\ComfyUI2\user\default\workflows',
    'custom_nodes_dir': r'E:\ComfyUI2\custom_nodes',
    'datasets_dir': str(DATASETS_DIR),
    'output_dir': str(OUTPUT_DIR),
    'jobs_dir': str(JOBS_DIR),
    'ui_port': 8676,
    'ui_token': '',
    'notify_webhook_url': '',
    'notify_on_done': True,
    'notify_on_best': True,
    'model_urls': {
        'dit': 'https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/diffusion_models/minimax_music3_dit_fp16.safetensors',
        'text_encoder': 'https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
        'vae': 'https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/vae/minimax_music3_dav.safetensors',
    },
}

MODEL_RELATIVE = {
    'dit_path': Path('diffusion_models') / 'minimax_music3_dit_fp16.safetensors',
    'text_encoder_path': Path('text_encoders') / 'minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
    'vae_path': Path('vae') / 'minimax_music3_dav.safetensors',
}

MODEL_SEARCH_ROOTS = [
    Path(r'E:\Comfy-Desktop\ComfyUI-Shared\models'),
    Path(r'E:\Comfy-Desktop\models'),
    Path(r'E:\ComfyUI2\models'),
]


def find_music3_file(relative: Path, extra_roots: list[Path] | None = None) -> Path | None:
    roots = []
    if extra_roots:
        roots.extend(extra_roots)
    roots.extend(MODEL_SEARCH_ROOTS)
    seen = set()
    for root in roots:
        if not root:
            continue
        resolved = Path(root)
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        candidate = resolved / relative
        if candidate.exists():
            return candidate
        # Some installs dump every Music 3 file into vae/
        loose = resolved / 'vae' / relative.name
        if loose.exists():
            return loose
        loose = resolved / relative.name
        if loose.exists():
            return loose
    return None


DAV_ENCODER_NAMES = (
    'dav.pth',
    'minimax_music3_dav_encoder.pth',
    'minimax_music3_dav_encoder.safetensors',
    'minimax_music3_dav_full.safetensors',
    'minimax_dav.pth',
)


def find_dav_encoder(extra_roots: list[Path] | None = None) -> Path | None:
    roots = []
    if extra_roots:
        roots.extend(extra_roots)
    roots.extend(MODEL_SEARCH_ROOTS)
    seen = set()
    for root in roots:
        if not root:
            continue
        resolved = Path(root)
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        candidates = [
            resolved / 'vae',
            resolved,
            resolved / 'checkpoints',
        ]
        for folder in candidates:
            if not folder.is_dir():
                continue
            for name in DAV_ENCODER_NAMES:
                path = folder / name
                if path.exists():
                    return path
            # Loose match: *dav*encoder*
            for path in folder.glob('*dav*encoder*'):
                if path.is_file() and path.suffix.lower() in {'.pth', '.pt', '.safetensors'}:
                    return path
    return None


def resolve_model_paths(settings: dict[str, Any]) -> dict[str, Any]:
    extra = []
    models_root = settings.get('models_root')
    if models_root:
        extra.append(Path(models_root))
    user_data = settings.get('comfyui_user_data') or settings.get('workflows_copy_dir')
    if user_data:
        # Older installs stored models under a Comfy user-data tree; still honor if set.
        candidate = Path(user_data)
        if candidate.name == 'workflows':
            candidate = candidate.parents[2] / 'models' if len(candidate.parents) >= 2 else candidate
        elif (candidate / 'models').is_dir():
            candidate = candidate / 'models'
        if candidate.exists():
            extra.append(candidate)
    changed = False
    for key, relative in MODEL_RELATIVE.items():
        current = Path(settings.get(key) or '')
        if current.exists():
            continue
        found = find_music3_file(relative, extra)
        if found:
            settings[key] = str(found)
            changed = True
    if not Path(settings.get('dav_encoder_path') or '').exists():
        found_enc = find_dav_encoder(extra)
        if found_enc:
            settings['dav_encoder_path'] = str(found_enc)
            changed = True
    if not Path(settings.get('lora_copy_dir') or '').exists():
        shared_loras = Path(r'E:\Comfy-Desktop\ComfyUI-Shared\models\loras\minimax_music3')
        if shared_loras.parent.exists():
            settings['lora_copy_dir'] = str(shared_loras)
            changed = True
    return settings


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CONFIG_DIR / 'examples', JOBS_DIR, DATASETS_DIR, OUTPUT_DIR, UI_DIR, WORKFLOWS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_settings() -> dict[str, Any]:
    ensure_dirs()
    if not SETTINGS_PATH.exists():
        save_settings(DEFAULT_SETTINGS)
        data = dict(DEFAULT_SETTINGS)
    else:
        data = json.loads(SETTINGS_PATH.read_text(encoding='utf-8'))
        merged = dict(DEFAULT_SETTINGS)
        merged.update(data)
        data = merged
    before = json.dumps(data, sort_keys=True)
    data = resolve_model_paths(data)
    if json.dumps(data, sort_keys=True) != before:
        save_settings(data)
    return data


def save_settings(settings: dict[str, Any]) -> None:
    ensure_dirs()
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding='utf-8')


def job_json_path(name: str) -> Path:
    settings = load_settings()
    return Path(settings.get('jobs_dir', JOBS_DIR)) / f'{name}.json'


def job_output_dir(name: str) -> Path:
    settings = load_settings()
    return Path(settings.get('output_dir', OUTPUT_DIR)) / 'jobs' / name
