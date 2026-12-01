"""Preprocess cache fingerprinting and reuse (Toolkit-style disk cache)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trainer.captions import sidecar_txt_path
from trainer.config import JobConfig


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def _sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def audio_fingerprint_changed(old: dict | None, fp: dict) -> bool:
    if not old:
        return True
    return old.get('mtime') != fp['mtime'] or old.get('size') != fp['size']


def sidecar_fingerprint_changed(old: dict | None, fp: dict) -> bool:
    if not old:
        return False
    return (old.get('sidecar_sha1') or '') != (fp.get('sidecar_sha1') or '')


def file_fingerprint(audio_path: Path) -> dict:
    audio_path = Path(audio_path)
    stat = audio_path.stat()
    sidecar = sidecar_txt_path(audio_path)
    return {
        'audio': str(audio_path.resolve()) if audio_path.exists() else str(audio_path),
        'name': audio_path.name,
        'mtime': int(stat.st_mtime) if audio_path.exists() else 0,
        'size': int(stat.st_size) if audio_path.exists() else 0,
        'sidecar_sha1': _sha1_file(sidecar) if sidecar.exists() else '',
    }


def settings_fingerprint(config: JobConfig, trigger_word: str) -> dict:
    return {
        'sample_rate': config.dataset.sample_rate,
        'chunk_seconds': config.dataset.chunk_seconds,
        'chunk_overlap_seconds': config.dataset.chunk_overlap_seconds,
        'vocal_forward': config.dataset.vocal_forward,
        'normalize': getattr(config.dataset, 'normalize', 'none') or 'none',
        'normalize_peak_db': float(getattr(config.dataset, 'normalize_peak_db', -1.0)),
        'normalize_lufs': float(getattr(config.dataset, 'normalize_lufs', -14.0)),
        'trigger': trigger_word,
        'caption_template_sha1': _sha1_text(config.trigger.caption_template or ''),
        'lyrics_fallback_sha1': _sha1_text(config.dataset.lyrics_fallback or ''),
        'vae_path': str(Path(config.model.vae_path).resolve()) if config.model.vae_path else '',
        'dav_encoder_path': str(Path(config.model.dav_encoder_path).resolve()) if config.model.dav_encoder_path else '',
        'text_encoder_path': str(Path(config.model.text_encoder_path).resolve()) if config.model.text_encoder_path else '',
        'cache_text_embeddings': bool(config.train.cache_text_embeddings),
        'seed': int(config.train.seed),
        'sample_disable': bool(config.sample.disable),
        'sample_prompts_sha1': _sha1_text(json.dumps(
            [p.model_dump() for p in config.sample.prompts],
            sort_keys=True,
        )),
        'sample_duration': float(config.sample.duration_seconds),
        'sample_seed': int(config.sample.seed),
        'dav_window_seconds': float(config.preprocess.dav_window_seconds),
        'dav_invert_steps': int(config.preprocess.dav_invert_steps),
        # Old caches capped Hybrid-LM to train_crop (prefix of a longer DAV tile).
        'text_span': 'full_chunk',
        'ar_stop_policy': 'terminal_padding',
    }


# Defaults used when an older manifest fingerprint is missing newly added keys.
# Missing normalize == 'none' (no loudness change) must NOT force a DAV rebuild.
_FINGERPRINT_DEFAULTS = {
    'normalize': 'none',
    'normalize_peak_db': -1.0,
    'normalize_lufs': -14.0,
    'vocal_forward': False,
    'dav_window_seconds': 0.0,
    'dav_invert_steps': 24,
    'dav_encoder_path': '',
    'text_span': 'crop_cap',
}

# Audio/DAV-only knobs: changing these rebuilds latents but captions are unchanged,
# so an existing text cache can be kept.
_DAV_ONLY_KEYS = frozenset({
    'normalize', 'normalize_peak_db', 'normalize_lufs',
    'vocal_forward', 'vae_path', 'dav_encoder_path',
    'dav_window_seconds', 'dav_invert_steps',
})


def _fp_get(settings: dict, key: str):
    if key in settings and settings[key] is not None:
        value = settings[key]
    else:
        value = _FINGERPRINT_DEFAULTS.get(key)
    if key == 'normalize':
        return (value or 'none')
    if key in ('normalize_peak_db', 'normalize_lufs', 'dav_window_seconds'):
        return float(value if value is not None else _FINGERPRINT_DEFAULTS.get(key, 0.0))
    if key == 'dav_invert_steps':
        return int(value if value is not None else 24)
    return value


def _fingerprint_value_equal(old: dict, new: dict, key: str) -> bool:
    """Compare one fingerprint field with backward-compatible defaults."""
    if key in ('normalize_peak_db', 'normalize_lufs'):
        # Peak/LUFS targets only matter when normalize is active.
        if _fp_get(old, 'normalize') == 'none' and _fp_get(new, 'normalize') == 'none':
            return True
    return _fp_get(old, key) == _fp_get(new, key)


def load_manifest(cache: Path) -> dict | None:
    path = cache / 'manifest.json'
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def records_by_audio(manifest: dict | None) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    if not manifest:
        return grouped
    for record in manifest.get('records') or []:
        key = str(Path(record.get('audio', '')).resolve()) if record.get('audio') else ''
        if not key:
            key = str(record.get('audio') or '')
        grouped.setdefault(key, []).append(record)
    for key in grouped:
        grouped[key] = sorted(grouped[key], key=lambda r: int(r.get('chunk', 0)))
    return grouped


def artifacts_exist(record: dict, need_cond: bool) -> bool:
    latent = Path(record.get('latent') or '')
    if not latent.exists():
        return False
    if need_cond:
        cond = Path(record.get('cond') or '')
        if not cond.exists():
            return False
    return True


def latents_exist(record: dict) -> bool:
    return Path(record.get('latent') or '').exists()


def conds_exist(record: dict) -> bool:
    return Path(record.get('cond') or '').exists()


def expected_audio_frames(seconds: float) -> int:
    from trainer.keys import AUDIO_FRAMES_PER_SECOND
    return max(1, int(round(float(seconds or 0.0) * AUDIO_FRAMES_PER_SECOND)))


def tensor_time_frames(path: Path) -> int:
    """Return the Hybrid-LM time axis length stored in a .pt cond/uncond file."""
    try:
        import torch
        payload = torch.load(path, map_location='cpu', weights_only=True)
        tensor = payload.get('cond', payload) if isinstance(payload, dict) else payload
        if not hasattr(tensor, 'ndim') or not hasattr(tensor, 'shape'):
            return 0
        if tensor.ndim >= 3:
            return int(tensor.shape[-2])
        if tensor.ndim == 2:
            return int(tensor.shape[0])
        return 0
    except Exception:
        return 0


def cond_is_complete(record: dict) -> bool:
    """True when the cached cond covers the DAV tile (not a stale crop-length prefix)."""
    path = Path(record.get('cond') or '')
    if not path.exists() or path.stat().st_size <= 0:
        return False
    expected = expected_audio_frames(record.get('seconds') or 0)
    stored = int(record.get('cond_frames') or 0)
    if stored <= 0:
        stored = tensor_time_frames(path)
    return stored >= max(1, expected - 2)


def uncond_is_complete(cache: Path, chunk_seconds: float) -> bool:
    path = Path(cache) / 'uncond.pt'
    if not path.exists() or path.stat().st_size <= 0:
        return False
    expected = expected_audio_frames(chunk_seconds)
    return tensor_time_frames(path) >= max(1, expected - 2)


def write_manifest(
    cache: Path,
    records: list[dict],
    files: list[Path],
    trigger_word: str,
    sample_rate: int,
    dav_encoder: bool,
    config: JobConfig,
    *,
    dav_complete: bool = True,
    text_complete: bool = False,
    song_progress: dict | None = None,
) -> dict:
    """Persist cache index. Call after each DAV chunk (dav_complete=False) and after text."""
    need_cond = bool(config.train.cache_text_embeddings)
    if need_cond:
        text_complete = bool(
            text_complete
            and dav_complete
            and uncond_is_complete(cache, config.dataset.chunk_seconds)
            and all(cond_is_complete(r) for r in records)
        )
    else:
        text_complete = bool(dav_complete)
    manifest = {
        'records': records,
        'count': len(records),
        'trigger': trigger_word,
        'sample_rate': sample_rate,
        'dav_encoder': dav_encoder,
        'dav_complete': bool(dav_complete),
        'text_complete': bool(text_complete),
        'fingerprint': settings_fingerprint(config, trigger_word),
        'files': [file_fingerprint(path) for path in files],
        'song_progress': song_progress or {},
    }
    cache.mkdir(parents=True, exist_ok=True)
    (cache / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def _latents_complete(manifest: dict | None) -> bool:
    if not manifest or not manifest.get('records'):
        return False
    if manifest.get('dav_complete') is False:
        return False
    return all(latents_exist(r) for r in manifest['records'])


def _text_complete(cache: Path, manifest: dict | None, need_cond: bool) -> bool:
    if not need_cond:
        return True
    if not manifest or not manifest.get('records'):
        return False
    chunk_seconds = float((manifest.get('fingerprint') or {}).get('chunk_seconds') or 0)
    if chunk_seconds <= 0:
        chunk_seconds = max(
            (float(r.get('seconds') or 0) for r in manifest['records']),
            default=16.0,
        )
    if not uncond_is_complete(cache, chunk_seconds):
        return False
    return all(cond_is_complete(r) for r in manifest['records'])


def cache_status(
    config: JobConfig,
    files: list[Path],
    trigger_word: str,
) -> dict:
    """Return {mode: skip|text_only|sample_only|incremental|full, dirty, clean, manifest}."""
    cache = Path(config.job.output_path) / 'cache'
    manifest = load_manifest(cache)
    settings = settings_fingerprint(config, trigger_word)
    need_cond = bool(config.train.cache_text_embeddings)

    if config.train.force_preprocess:
        return {
            'mode': 'full',
            'reason': 'force_preprocess',
            'dirty': list(files),
            'clean': [],
            'manifest': manifest,
            'settings': settings,
        }

    if config.train.force_dav:
        keep_text = bool(manifest) and _text_complete(cache, manifest, need_cond)
        return {
            'mode': 'full',
            'reason': 'force_dav',
            'dirty': list(files),
            'clean': [],
            'manifest': manifest,
            'settings': settings,
            'keep_text': keep_text,
        }

    if not manifest or not manifest.get('records'):
        return {
            'mode': 'full',
            'reason': 'missing_manifest',
            'dirty': list(files),
            'clean': [],
            'manifest': manifest,
            'settings': settings,
            'recover_latents': True,  # preprocess may salvage existing *.pt latents
        }

    old_settings = manifest.get('fingerprint') or {}
    # Settings that invalidate DAV latents (chunking / VAE / trigger / captions used at encode time).
    dav_rebuild_keys = (
        'sample_rate', 'chunk_seconds', 'chunk_overlap_seconds', 'vocal_forward',
        'normalize', 'normalize_peak_db', 'normalize_lufs',
        'trigger', 'caption_template_sha1', 'lyrics_fallback_sha1',
        'vae_path', 'dav_encoder_path',
        'dav_window_seconds', 'dav_invert_steps',
    )
    for key in dav_rebuild_keys:
        if _fingerprint_value_equal(old_settings, settings, key):
            continue
        # Audio/DAV-only changes keep caption embeddings when text cache is complete.
        keep_text = (
            key in _DAV_ONLY_KEYS
            and bool(manifest)
            and _text_complete(cache, manifest, need_cond)
        )
        return {
            'mode': 'full',
            'reason': f'settings_changed:{key}',
            'dirty': list(files),
            'clean': [],
            'manifest': manifest,
            'settings': settings,
            'keep_text': keep_text,
        }

    # Text-encoder / seed changes only need text re-cache; keep DAV.
    text_rebuild_keys = ('text_encoder_path', 'cache_text_embeddings', 'seed', 'text_span', 'ar_stop_policy')
    text_settings_changed = any(
        not _fingerprint_value_equal(old_settings, settings, key)
        for key in text_rebuild_keys
    )

    old_files = {fp.get('name'): fp for fp in (manifest.get('files') or []) if fp.get('name')}
    old_by_path = {}
    for fp in manifest.get('files') or []:
        if fp.get('audio'):
            old_by_path[str(Path(fp['audio']).resolve())] = fp

    grouped = records_by_audio(manifest)
    song_progress = manifest.get('song_progress') or {}

    # Mid-DAV stop: resume song-by-song / chunk-by-chunk without wiping done latents.
    if manifest.get('dav_complete') is False:
        dirty = []
        clean = []
        for path in files:
            fp = file_fingerprint(path)
            resolved = fp['audio']
            old = old_by_path.get(resolved) or old_files.get(path.name)
            recs = [r for r in (grouped.get(resolved) or grouped.get(str(path)) or []) if latents_exist(r)]
            if audio_fingerprint_changed(old, fp):
                dirty.append(path)
                continue
            sp = song_progress.get(resolved) or {}
            total = int(sp.get('chunks_total') or 0)
            done = int(sp.get('chunks_done') or 0)
            if total <= 0:
                # Older partial manifests: any existing chunks still resume as dirty.
                dirty.append(path)
                continue
            if done >= total and len(recs) >= total:
                clean.append(path)
            else:
                dirty.append(path)
        return {
            'mode': 'incremental',
            'reason': 'dav_incomplete',
            'dirty': dirty,
            'clean': clean,
            'manifest': manifest,
            'settings': settings,
            'sample_changed': True,
        }

    if _latents_complete(manifest) and (
        text_settings_changed or not _text_complete(cache, manifest, need_cond)
    ):
        return {
            'mode': 'text_only',
            'reason': (
                'text_settings_changed' if text_settings_changed
                else 'missing_text_cache'
            ),
            'dirty': [],
            'clean': list(files),
            'manifest': manifest,
            'settings': settings,
            'sample_changed': True,
        }

    dirty = []
    clean = []
    text_dirty = False
    for path in files:
        fp = file_fingerprint(path)
        resolved = fp['audio']
        old = old_by_path.get(resolved) or old_files.get(path.name)
        records = grouped.get(resolved) or grouped.get(str(path)) or []
        if audio_fingerprint_changed(old, fp):
            dirty.append(path)
            continue
        if sidecar_fingerprint_changed(old, fp):
            text_dirty = True
        if not records or not all(latents_exist(r) for r in records):
            dirty.append(path)
            continue
        sp = song_progress.get(resolved) or {}
        total = int(sp.get('chunks_total') or 0)
        if total > 0 and len(records) < total:
            dirty.append(path)
            continue
        if need_cond and not all(cond_is_complete(r) for r in records):
            text_dirty = True
        clean.append(path)

    sample_uncond_missing = (
        need_cond
        and not bool(config.sample.disable)
        and not (cache / 'sample_uncond.pt').exists()
    )
    sample_changed = (
        old_settings.get('sample_prompts_sha1') != settings.get('sample_prompts_sha1')
        or old_settings.get('sample_duration') != settings.get('sample_duration')
        or old_settings.get('sample_seed') != settings.get('sample_seed')
        or old_settings.get('sample_disable') != settings.get('sample_disable')
        or sample_uncond_missing
    )

    if not dirty and text_dirty:
        return {
            'mode': 'text_only',
            'reason': 'missing_cond',
            'dirty': [],
            'clean': clean,
            'manifest': manifest,
            'settings': settings,
            'sample_changed': True,
        }

    if not dirty and not sample_changed and not text_settings_changed:
        return {
            'mode': 'skip',
            'reason': 'cache_fresh',
            'dirty': [],
            'clean': clean,
            'manifest': manifest,
            'settings': settings,
            'sample_changed': False,
        }

    if not dirty and sample_changed:
        return {
            'mode': 'sample_only',
            'reason': 'sample_prompts_changed',
            'dirty': [],
            'clean': clean,
            'manifest': manifest,
            'settings': settings,
            'sample_changed': True,
        }

    return {
        'mode': 'incremental',
        'reason': 'clips_changed',
        'dirty': dirty,
        'clean': clean,
        'manifest': manifest,
        'settings': settings,
        'sample_changed': sample_changed or text_dirty or text_settings_changed,
    }


def copy_record_artifacts(old_records: list[dict], new_index_start: int, latents_dir: Path, cond_dir: Path, need_cond: bool) -> list[dict]:
    """Copy existing latent/cond tensors into contiguous new indices."""
    import shutil

    out = []
    for offset, old in enumerate(old_records):
        index = new_index_start + offset
        latent_dest = latents_dir / f'{index:05d}.pt'
        src_latent = Path(old['latent'])
        if src_latent.resolve() != latent_dest.resolve():
            shutil.copy2(src_latent, latent_dest)
        cond_dest = cond_dir / f'{index:05d}.pt'
        if need_cond:
            src_cond = Path(old['cond'])
            if src_cond.resolve() != cond_dest.resolve():
                shutil.copy2(src_cond, cond_dest)
        out.append({
            'index': index,
            'audio': old['audio'],
            'chunk': old.get('chunk', offset),
            'latent': str(latent_dest),
            'cond': str(cond_dest),
            'caption': old.get('caption', ''),
            'lyrics': old.get('lyrics', ''),
            'source_group': old.get('source_group', ''),
            'seconds': old.get('seconds', 0.0),
        })
    return out
