"""Dataset folders under Settings.datasets_dir — list, upload, sidecars, playback."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from trainer.audio import AUDIO_SUFFIXES, audio_duration, list_audio_files, waveform_peaks
from trainer.captions import (
    apply_trigger,
    clip_trigger,
    load_clip_meta,
    save_clip_meta,
    sidecar_txt_path,
    to_music3_caption,
)
from trainer.config import DEFAULT_CAPTION, DEFAULT_LYRICS
from trainer.dataset_quality import trigger_values
from trainer.paths import DATASETS_DIR, load_settings

router = APIRouter(prefix='/api/datasets', tags=['datasets'])

SAFE_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$')
AUDIO_TYPES = {
    '.mp3': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.flac': 'audio/flac',
    '.ogg': 'audio/ogg',
    '.m4a': 'audio/mp4',
    '.aac': 'audio/aac',
}


def datasets_root() -> Path:
    settings = load_settings()
    root = Path(settings.get('datasets_dir') or DATASETS_DIR)
    if not root.is_absolute():
        from trainer.paths import APP_ROOT
        root = APP_ROOT / root
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _safe_dataset(name: str) -> Path:
    if not SAFE_NAME.match(name or ''):
        raise HTTPException(400, 'Dataset name must be letters, numbers, dash, underscore')
    folder = (datasets_root() / name).resolve()
    if datasets_root() not in folder.parents and folder != datasets_root():
        raise HTTPException(400, 'Invalid dataset path')
    return folder


def _safe_audio(folder: Path, filename: str) -> Path:
    if '/' in filename or '\\' in filename or filename in {'.', '..'}:
        raise HTTPException(400, 'Invalid filename')
    path = (folder / filename).resolve()
    if path.parent != folder.resolve():
        raise HTTPException(400, 'Invalid filename')
    if path.suffix.lower() not in AUDIO_SUFFIXES:
        raise HTTPException(400, f'Unsupported audio type {path.suffix}')
    return path


def _sidecar_paths(audio: Path) -> dict[str, Path]:
    return {
        'txt': sidecar_txt_path(audio),
        'caption': audio.with_suffix('.caption.txt'),
        'lyrics': audio.with_suffix('.lyrics.txt'),
    }


def _duration(path: Path) -> float | None:
    return audio_duration(path)


def _clip_info(path: Path) -> dict:
    meta = load_clip_meta(path)
    stat = path.stat()
    return {
        'name': path.name,
        'stem': path.stem,
        'suffix': path.suffix.lower(),
        'bytes': stat.st_size,
        'duration': _duration(path),
        'caption': meta.get('caption') or '',
        'lyrics': meta.get('lyrics') or '',
        'genre': meta.get('genre') or '',
        'bpm': meta.get('bpm') or '',
        'key': meta.get('key') or '',
        'signature': meta.get('signature') or '',
        'is_instrumental': str(meta.get('is_instrumental', 'false')).lower() in {'true', '1', 'yes'},
        'custom_tag': clip_trigger(meta),
        'trigger': clip_trigger(meta),
        'source_group': (meta.get('source_group') or '').strip(),
        'has_caption': bool(meta.get('caption')),
        'has_lyrics': bool(meta.get('lyrics')),
        'has_txt': sidecar_txt_path(path).exists(),
        'mtime': stat.st_mtime,
        'music3_caption': apply_trigger(
            to_music3_caption(meta, DEFAULT_CAPTION),
            clip_trigger(meta) or '[trigger]',
        ),
    }


@router.get('')
def list_datasets():
    root = datasets_root()
    items = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        clips = list_audio_files(folder)
        metas = [load_clip_meta(p) for p in clips]
        triggers = trigger_values(metas)
        items.append({
            'name': folder.name,
            'path': str(folder),
            'clips': len(clips),
            'trigger': triggers[0] if triggers else '',
            'triggers': triggers,
            'trigger_conflict': len(triggers) > 1,
            'missing_captions': sum(1 for meta in metas if not meta.get('caption')),
            'missing_lyrics': sum(1 for meta in metas if not meta.get('lyrics')),
        })
    return {'root': str(root), 'datasets': items}


@router.post('')
def create_dataset(payload: dict):
    name = (payload or {}).get('name') or ''
    folder = _safe_dataset(name)
    if folder.exists():
        raise HTTPException(409, f'Dataset {name} already exists')
    folder.mkdir(parents=True)
    return {'name': name, 'path': str(folder), 'clips': 0}


@router.delete('/{name}')
def delete_dataset(name: str):
    folder = _safe_dataset(name)
    if not folder.exists():
        raise HTTPException(404, 'Dataset not found')
    shutil.rmtree(folder)
    return {'ok': True}


@router.get('/{name}')
def get_dataset(name: str):
    folder = _safe_dataset(name)
    if not folder.exists():
        raise HTTPException(404, 'Dataset not found')
    clips = [_clip_info(path) for path in list_audio_files(folder)]
    triggers = trigger_values(clips)
    total = sum(c['duration'] or 0 for c in clips)
    return {
        'name': name,
        'path': str(folder),
        'clips': clips,
        'count': len(clips),
        'total_seconds': round(total, 1),
        'missing_captions': sum(1 for c in clips if not c['has_caption']),
        'missing_lyrics': sum(1 for c in clips if not c['has_lyrics']),
        'trigger': triggers[0] if triggers else '',
        'triggers': triggers,
        'trigger_conflict': len(triggers) > 1,
        'default_caption': DEFAULT_CAPTION,
        'default_lyrics': DEFAULT_LYRICS,
    }


@router.post('/{name}/files')
async def upload_files(name: str, files: list[UploadFile] = File(...)):
    folder = _safe_dataset(name)
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for upload in files:
        filename = Path(upload.filename or 'clip.mp3').name
        if Path(filename).suffix.lower() not in AUDIO_SUFFIXES:
            raise HTTPException(400, f'Unsupported file {filename}')
        dest = folder / filename
        if dest.exists():
            stem, suffix = dest.stem, dest.suffix
            index = 2
            while dest.exists():
                dest = folder / f'{stem}_{index}{suffix}'
                index += 1
        data = await upload.read()
        dest.write_bytes(data)
        saved.append(dest.name)
    return {'saved': saved, 'dataset': get_dataset(name)}


@router.post('/{name}/import')
def import_folder(name: str, payload: dict):
    folder = _safe_dataset(name)
    folder.mkdir(parents=True, exist_ok=True)
    source = Path((payload or {}).get('source') or '')
    if not source.is_dir():
        raise HTTPException(400, f'Source folder not found: {source}')
    copied = []
    for path in list_audio_files(source):
        dest = folder / path.name
        if dest.exists():
            dest = folder / f'{path.stem}_imported{path.suffix}'
        shutil.copy2(path, dest)
        txt = sidecar_txt_path(path)
        if txt.exists():
            sidecar_txt_path(dest).write_text(txt.read_text(encoding='utf-8'), encoding='utf-8')
        copied.append(dest.name)
    return {'copied': copied, 'dataset': get_dataset(name)}


@router.get('/{name}/files/{filename}')
def play_file(name: str, filename: str):
    path = _safe_audio(_safe_dataset(name), filename)
    if not path.exists():
        raise HTTPException(404, 'File not found')
    media = AUDIO_TYPES.get(path.suffix.lower(), 'application/octet-stream')
    return FileResponse(path, media_type=media, filename=filename)


@router.get('/{name}/files/{filename}/peaks')
def file_peaks(name: str, filename: str, bins: int = 240):
    path = _safe_audio(_safe_dataset(name), filename)
    if not path.exists():
        raise HTTPException(404, 'File not found')
    try:
        return {'peaks': waveform_peaks(path, bins)}
    except Exception as err:
        raise HTTPException(400, f'Could not read waveform: {err}') from err


@router.put('/{name}/files/{filename}')
def rename_file(name: str, filename: str, payload: dict):
    folder = _safe_dataset(name)
    src = _safe_audio(folder, filename)
    if not src.exists():
        raise HTTPException(404, 'File not found')
    new_name = Path((payload or {}).get('name') or '').name
    dest = _safe_audio(folder, new_name)
    if dest.exists():
        raise HTTPException(409, f'{new_name} already exists')
    src.rename(dest)
    for kind, side in _sidecar_paths(src).items():
        if side.exists():
            side.rename(_sidecar_paths(dest)[kind])
    return _clip_info(dest)


@router.delete('/{name}/files/{filename}')
def delete_file(name: str, filename: str):
    folder = _safe_dataset(name)
    path = _safe_audio(folder, filename)
    if not path.exists():
        raise HTTPException(404, 'File not found')
    for side in _sidecar_paths(path).values():
        if side.exists():
            side.unlink()
    path.unlink()
    return {'ok': True}


@router.put('/{name}/files/{filename}/sidecar')
def save_sidecar(name: str, filename: str, payload: dict):
    path = _safe_audio(_safe_dataset(name), filename)
    if not path.exists():
        raise HTTPException(404, 'File not found')
    meta = load_clip_meta(path)
    for key in (
        'caption', 'lyrics', 'genre', 'bpm', 'key', 'signature',
        'custom_tag', 'trigger', 'source_group',
    ):
        if key in (payload or {}):
            meta['custom_tag' if key == 'trigger' else key] = payload[key]
    if 'is_instrumental' in (payload or {}):
        meta['is_instrumental'] = 'true' if payload['is_instrumental'] else 'false'
    save_clip_meta(path, meta)
    return _clip_info(path)


@router.put('/{name}/files/{filename}/caption')
def save_caption(name: str, filename: str, payload: dict):
    return save_sidecar(name, filename, {'caption': (payload or {}).get('text', '')})


@router.put('/{name}/files/{filename}/lyrics')
def save_lyrics(name: str, filename: str, payload: dict):
    return save_sidecar(name, filename, {'lyrics': (payload or {}).get('text', '')})


@router.post('/{name}/captions/apply')
def apply_captions(name: str, payload: dict):
    folder = _safe_dataset(name)
    if not folder.exists():
        raise HTTPException(404, 'Dataset not found')
    template = (payload or {}).get('template') or DEFAULT_CAPTION
    only_missing = bool((payload or {}).get('only_missing', True))
    written = 0
    for path in list_audio_files(folder):
        meta = load_clip_meta(path)
        if only_missing and meta.get('caption'):
            continue
        meta['caption'] = template.replace('\r\n', '\n').strip()
        word = ((payload or {}).get('trigger') or (payload or {}).get('word') or '').strip()
        if word:
            meta['custom_tag'] = word
        save_clip_meta(path, meta)
        written += 1
    return {'written': written, 'dataset': get_dataset(name)}


@router.post('/{name}/trigger')
def apply_trigger_word(name: str, payload: dict):
    folder = _safe_dataset(name)
    if not folder.exists():
        raise HTTPException(404, 'Dataset not found')
    word = ((payload or {}).get('word') or (payload or {}).get('trigger') or '').strip()
    if not word:
        raise HTTPException(400, 'Trigger word is required')
    written = 0
    for path in list_audio_files(folder):
        meta = load_clip_meta(path)
        meta['custom_tag'] = word
        save_clip_meta(path, meta)
        written += 1
    return {'written': written, 'word': word, 'dataset': get_dataset(name)}


@router.post('/{name}/reveal')
def reveal_dataset(name: str):
    folder = _safe_dataset(name)
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        os.startfile(folder)  # noqa: S606
    else:
        os.system(f'xdg-open "{folder}"')  # noqa: S605
    return {'ok': True, 'path': str(folder)}
