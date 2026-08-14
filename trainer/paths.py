"""App paths and Settings.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

JOB_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$')

APP_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = APP_ROOT / 'config'
SETTINGS_PATH = CONFIG_DIR / 'settings.json'
JOBS_DIR = APP_ROOT / 'jobs'
DATASETS_DIR = APP_ROOT / 'datasets'
OUTPUT_DIR = APP_ROOT / 'output'
UI_DIR = APP_ROOT / 'ui'
WORKFLOWS_DIR = APP_ROOT / 'workflows'

# App-owned folders stay repo-relative in JSON/UI. Never default to C:\\Users\\...
DEFAULT_SETTINGS = {
    'models_root': '',
    'music3_root': '',
    'dit_path': '',
    'text_encoder_path': '',
    'vae_path': '',
    'dav_encoder_path': '',
    'lora_copy_dir': '',
    'workflows_copy_dir': '',
    'custom_nodes_dir': '',
    'datasets_dir': './datasets',
    'output_dir': './output',
    'jobs_dir': './jobs',
    'ui_port': 8676,
    'ui_token': '',
    'notify_webhook_url': '',
    'notify_on_done': True,
    'notify_on_best': True,
    'model_urls': {
        'dit': 'https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/diffusion_models/minimax_music3_dit_fp16.safetensors',
        'text_encoder': 'https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
        'vae': 'https://huggingface.co/Comfy-Org/MiniMax-Music-3/resolve/main/vae/minimax_music3_dav.safetensors',
        'dav_encoder': 'https://huggingface.co/MiniMaxAI/MiniMax-Music3/resolve/main/dav.pth',
    },
}

MODEL_RELATIVE = {
    'dit_path': Path('diffusion_models') / 'minimax_music3_dit_fp16.safetensors',
    'text_encoder_path': Path('text_encoders') / 'minimax_music3_text_encoder_pruned_int8_convrot.safetensors',
    'vae_path': Path('vae') / 'minimax_music3_dav.safetensors',
}

# Extra search roots are supplied via settings models_root / workflows_copy_dir.
MODEL_SEARCH_ROOTS: list[Path] = []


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


APP_DIR_KEYS = ('datasets_dir', 'output_dir', 'jobs_dir')


def resolve_app_path(value: str | Path | None, *, default: str | Path | None = None) -> Path:
    """Resolve a stored path against the repo root. Relative values never depend on cwd."""
    raw = str(value if value not in (None, '') else (default or '')).strip()
    if not raw:
        return APP_ROOT
    path = Path(raw)
    if not path.is_absolute():
        path = APP_ROOT / path
    return path


def public_path(value: str | Path | None) -> str:
    """Show app-owned paths as ./datasets/foo, not C:\\Users\\..."""
    if value in (None, ''):
        return ''
    path = Path(str(value).strip())
    try:
        absolute = path.resolve() if path.is_absolute() else (APP_ROOT / path).resolve()
        rel = absolute.relative_to(APP_ROOT.resolve())
    except ValueError:
        return str(path)
    posix = rel.as_posix()
    return './' + posix if posix not in {'.', ''} else '.'


def relativize_app_setting(value: str | None, default: str) -> str:
    raw = str(value or '').strip() or default
    path = Path(raw)
    if not path.is_absolute():
        posix = raw.replace('\\', '/').lstrip('./')
        return './' + posix if posix else default
    try:
        rel = path.resolve().relative_to(APP_ROOT.resolve()).as_posix()
        return './' + rel if rel not in {'.', ''} else default
    except ValueError:
        return raw


def resolve_model_paths(settings: dict[str, Any]) -> dict[str, Any]:
    extra = []
    models_root = settings.get('models_root')
    if models_root:
        extra.append(Path(models_root))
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
    lora_copy = (settings.get('lora_copy_dir') or '').strip()
    if not lora_copy and models_root:
        settings['lora_copy_dir'] = str(Path(models_root) / 'loras' / 'minimax_music3')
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
        merged['model_urls'] = {
            **DEFAULT_SETTINGS.get('model_urls', {}),
            **(data.get('model_urls') or {}),
        }
        data = merged
    before = json.dumps(data, sort_keys=True)
    for key in APP_DIR_KEYS:
        data[key] = relativize_app_setting(data.get(key), DEFAULT_SETTINGS[key])
    data = resolve_model_paths(data)
    if json.dumps(data, sort_keys=True) != before:
        save_settings(data)
    return data


def save_settings(settings: dict[str, Any]) -> None:
    ensure_dirs()
    payload = dict(settings)
    for key in APP_DIR_KEYS:
        payload[key] = relativize_app_setting(payload.get(key), DEFAULT_SETTINGS[key])
    SETTINGS_PATH.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def safe_job_name(name: str) -> str:
    """Reject empty names and path traversal so jobs cannot escape jobs/ or output/jobs/."""
    text = str(name or '').strip()
    if not JOB_NAME_RE.match(text):
        raise ValueError(
            'Job name must start with a letter or number and use only '
            'letters, numbers, dot, dash, or underscore (max 81 chars).'
        )
    return text


def job_json_path(name: str) -> Path:
    name = safe_job_name(name)
    settings = load_settings()
    folder = resolve_app_path(settings.get('jobs_dir'), default='./jobs').resolve()
    path = (folder / f'{name}.json').resolve()
    if path.parent != folder:
        raise ValueError('Invalid job path')
    return path


def job_output_dir(name: str) -> Path:
    name = safe_job_name(name)
    settings = load_settings()
    root = (resolve_app_path(settings.get('output_dir'), default='./output') / 'jobs').resolve()
    path = (root / name).resolve()
    if path != root and root not in path.parents:
        raise ValueError('Invalid job output path')
    return path
