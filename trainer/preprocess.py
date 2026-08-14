"""MP3 folder → 44.1 kHz chunks + [trigger] captions + cached DAV latents and TE cond."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from pathlib import Path

import torch

from trainer.audio import audio_duration, chunk_waveform, list_audio_files, load_audio, normalize_audio, try_demucs_vocals
from trainer.cache_meta import (
    cache_status,
    cond_is_complete,
    copy_record_artifacts,
    file_fingerprint,
    records_by_audio,
    settings_fingerprint,
    uncond_is_complete,
    write_manifest,
)
from trainer.captions import (
    apply_trigger,
    load_clip_meta,
    resolve_caption,
    resolve_lyrics,
)
from trainer.config import JobConfig
from trainer.dav import encode_audio, load_dav, suggest_invert_window_seconds
from trainer.dataset_quality import (
    resolve_dataset_trigger,
    source_group_for,
    summarize_dataset,
)
from trainer.keys import AUDIO_FRAMES_PER_SECOND, DAV_SAMPLE_RATE, is_int8_dit_path
from trainer.models import ensure_music3_models


def _cache_dir(config: JobConfig) -> Path:
    return Path(config.job.output_path) / 'cache'


def _noop_progress(_payload: dict) -> None:
    return None


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return '…'
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f'{h}h {m:02d}m'
    if m:
        return f'{m}m {s:02d}s'
    return f'{s}s'


def _estimate_chunk_count(audio_seconds: float, chunk_seconds: float, overlap_seconds: float) -> int:
    chunk = max(1.0, float(chunk_seconds))
    stride = max(1.0, chunk - max(0.0, float(overlap_seconds or 0)))
    if audio_seconds <= 0:
        return 1
    return max(1, int(math.ceil(audio_seconds / stride)))


def _text_encode_seconds(config: JobConfig, seconds: float) -> float:
    """Encode Hybrid-LM for the full DAV tile so a train crop can land anywhere."""
    return max(0.25, float(seconds))


def _estimate_text_seconds_per_chunk(config: JobConfig) -> float:
    """Hybrid-LM is autoregressive: ~25 frames per audio second, a few frames/s on 8–12 GB."""
    frames = max(1.0, _text_encode_seconds(config, float(config.dataset.chunk_seconds)) * AUDIO_FRAMES_PER_SECOND)
    mode = getattr(config.preprocess, 'text_offload', 'auto') or 'auto'
    if mode == 'layers' or config.model.low_vram:
        fps = 1.0
    elif mode == 'kv':
        fps = 4.0
    else:
        fps = 6.0
    return frames / fps


class PhaseEta:
    """Per-phase ETA from completed work units (audio-seconds, chunks, steps)."""

    def __init__(self):
        self.phase = ''
        self.started = time.time()
        self.units_done = 0.0
        self.units_total = 0.0
        self.next_label = ''
        self.next_eta_seconds = None

    def begin(self, phase: str, units_total: float, *, next_label: str = '', next_eta_seconds=None):
        self.phase = phase
        self.started = time.time()
        self.units_done = 0.0
        self.units_total = max(float(units_total), 0.0)
        self.next_label = next_label or ''
        self.next_eta_seconds = next_eta_seconds

    def set_next(self, label: str, eta_seconds=None):
        self.next_label = label
        self.next_eta_seconds = eta_seconds

    def update(self, units_done: float):
        total = self.units_total if self.units_total > 0 else float(units_done)
        self.units_done = max(0.0, min(float(units_done), total))

    def eta_seconds(self) -> float | None:
        if self.units_done <= 0 or self.units_total <= 0:
            return None
        elapsed = time.time() - self.started
        rate = elapsed / self.units_done
        return max(0.0, rate * (self.units_total - self.units_done))


def _write_manifest(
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
    return write_manifest(
        cache,
        records,
        files,
        trigger_word,
        sample_rate,
        dav_encoder,
        config,
        dav_complete=dav_complete,
        text_complete=text_complete,
        song_progress=song_progress,
    )


def _try_recover_latent_records(
    config: JobConfig,
    files: list[Path],
    cache: Path,
    sample_rate: int,
    trigger_word: str,
    log,
) -> list[dict] | None:
    """Rebuild manifest records from on-disk latents after a crash mid text-encode."""
    latents_dir = cache / 'latents'
    cond_dir = cache / 'cond'
    if not latents_dir.is_dir():
        return None
    leftover = list(latents_dir.glob('*.pt'))
    if not leftover:
        log('No leftover DAV latents on disk — starting a full encode.')
        return None
    log(f'Checking {len(leftover)} leftover DAV latent(s) (no Demucs)…')
    records: list[dict] = []
    index = 0
    chunk_sec = float(config.dataset.chunk_seconds)
    for audio_path in files:
        dur = audio_duration(audio_path)
        if not dur or dur <= 0:
            log(f'Cannot reuse latents: no duration for {audio_path.name}')
            return None
        n_chunks = _estimate_chunk_count(
            float(dur),
            config.dataset.chunk_seconds,
            config.dataset.chunk_overlap_seconds,
        )
        caption = resolve_caption(audio_path, config.trigger.caption_template, trigger_word)
        lyrics = resolve_lyrics(audio_path, config.dataset.lyrics_fallback)
        remaining = float(dur)
        for chunk_i in range(n_chunks):
            latent_path = latents_dir / f'{index:05d}.pt'
            if not latent_path.exists():
                log(
                    f'Cannot reuse latents: missing {latent_path.name} '
                    f'(expected for {audio_path.name} chunk {chunk_i})'
                )
                return None
            this_sec = min(chunk_sec, remaining) if remaining > 0 else chunk_sec
            remaining = max(0.0, remaining - chunk_sec + float(config.dataset.chunk_overlap_seconds or 0))
            records.append({
                'index': index,
                'audio': str(audio_path),
                'chunk': chunk_i,
                'latent': str(latent_path),
                'cond': str(cond_dir / f'{index:05d}.pt'),
                'caption': caption,
                'lyrics': lyrics,
                'source_group': source_group_for(audio_path, load_clip_meta(audio_path)),
                'seconds': this_sec,
            })
            index += 1
    log(f'Recovered {len(records)} cached DAV latent(s) — skipping DAV re-encode')
    return records


def _prune_orphans(latents_dir: Path, cond_dir: Path, records: list[dict]) -> None:
    keep_lat = {Path(r['latent']).name for r in records}
    keep_cond = {Path(r['cond']).name for r in records}
    for path in latents_dir.glob('*.pt'):
        if path.name not in keep_lat:
            path.unlink(missing_ok=True)
    for path in cond_dir.glob('*.pt'):
        if path.name not in keep_cond:
            path.unlink(missing_ok=True)


def _encode_text_records(
    config: JobConfig,
    records: list[dict],
    cache: Path,
    samples_dir: Path,
    trigger_word: str,
    device: str,
    log,
    should_stop,
    progress,
    only_indices: set[int] | None = None,
    rebuild_samples: bool = True,
    eta: PhaseEta | None = None,
):
    if not config.train.cache_text_embeddings:
        log('Skipping text encoder cache (not recommended — DiT + TE will not fit).')
        progress(phase='text_skip', message='Skipping text encoder cache', progress=90.0)
        return

    from trainer.keys import AUDIO_FRAMES_PER_SECOND
    from trainer.text_encode import MiniMaxTextEncoder

    targets = [r for r in records if only_indices is None or r['index'] in only_indices]
    pending = []
    cached_n = 0
    stale_n = 0
    for record in targets:
        if cond_is_complete(record):
            cached_n += 1
            continue
        if Path(record['cond']).exists():
            stale_n += 1
        pending.append(record)
    if cached_n:
        log(f'Reusing {cached_n} cached text cond file(s) — {len(pending)} left to encode')
    if stale_n:
        log(f'Re-encoding {stale_n} short/stale cond file(s) (text must cover the full DAV tile)')
    targets = pending
    need_uncond = not uncond_is_complete(cache, float(config.dataset.chunk_seconds))
    need_sample_uncond = rebuild_samples and not config.sample.disable
    if not targets and not need_uncond and not need_sample_uncond:
        log('Text cache already complete — skipping Hybrid-LM load')
        progress(phase='text_encode', message='Text cache already complete', progress=92.0)
        return

    progress(
        phase='text_load',
        message='Loading MiniMax Music 3 text encoder…',
        detail=str(config.model.text_encoder_path),
        progress=72.0,
        current=0,
        total=max(len(targets), 1),
        eta_seconds=None,
    )
    log(f'Loading MiniMax Music 3 text encoder from {config.model.text_encoder_path}')
    # Prefer GPU (DAV is already unloaded). allow_cpu_overflow is DAV-only — unrelated.
    requested = getattr(config.preprocess, 'text_offload', 'auto') or 'auto'
    if config.model.low_vram and requested == 'auto':
        # Still prefer weights-on-GPU; only park KV on CPU.
        attempt_modes = ['kv', 'layers']
    elif requested == 'auto':
        attempt_modes = ['gpu', 'kv', 'layers']
    elif requested == 'gpu':
        attempt_modes = ['gpu']
    else:
        attempt_modes = [requested]

    encoder = None
    last_err = None
    for mode in attempt_modes:
        offload_arg = False if mode == 'gpu' else mode
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            encoder = MiniMaxTextEncoder(
                config.model.text_encoder_path,
                device=device,
                cpu_offload=offload_arg,
            )
            log(
                f'Hybrid-LM loaded · offload={getattr(encoder, "offload_mode", mode)}'
                + (
                    ' (full GPU)' if getattr(encoder, 'offload_mode', None) == 'none'
                    else ' (weights on GPU, KV on CPU — fast)' if getattr(encoder, 'offload_mode', None) == 'kv'
                    else ' (layer CPU offload — slow)'
                )
            )
            break
        except torch.cuda.OutOfMemoryError as err:
            last_err = err
            log(f'Hybrid-LM OOM with mode={mode} — trying next…')
            encoder = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as err:
            # Non-OOM during load should surface.
            if 'out of memory' in str(err).lower():
                last_err = err
                log(f'Hybrid-LM OOM with mode={mode} — trying next…')
                encoder = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise
    if encoder is None:
        raise RuntimeError(
            f'Failed to load Hybrid-LM in VRAM (tried {attempt_modes}). '
            'Set preprocess.text_offload=layers or free GPU memory.'
        ) from last_err

    def _frame_progress(
        label: str,
        base_progress: float,
        span: float,
        chunk_i: int,
        chunk_n: int,
        *,
        frames_before: int,
        encode_frames: int,
        phase_started: float,
        total_frames: int,
    ):
        last_log = {'t': 0.0}

        def on_frame(info: dict):
            if should_stop():
                raise InterruptedError('stopped')
            frame = int(info.get('frame') or 0)
            frames = max(int(info.get('frames') or encode_frames or 1), 1)
            frac = min(1.0, frame / frames)
            this_eta = info.get('eta_seconds')
            fps = info.get('fps')
            phase = info.get('phase') or 'decode'
            frames_done = min(total_frames, frames_before + frame)
            elapsed = time.time() - phase_started
            overall_eta = None
            if frames_done >= 25 and elapsed > 0:
                overall_eta = max(0.0, (elapsed / frames_done) * (total_frames - frames_done))
            # Prefer overall phase ETA for the Live Run clock; keep per-encode in detail.
            eta_s = overall_eta if overall_eta is not None else this_eta
            if phase == 'prefill':
                layer = info.get('layer')
                layers = info.get('layers')
                if layer and layers:
                    message = f'{label} · prefill layer {layer}/{layers}'
                else:
                    message = f'{label} · prompt prefill…'
                mode = info.get('offload_mode') or getattr(encoder, 'offload_mode', '')
                detail = f'offload={mode or "none"}'
            else:
                message = f'{label} · frame {frame}/{frames}'
                detail_bits = [f'{100.0 * frac:.0f}% of this encode']
                if fps:
                    detail_bits.append(f'{fps:.2f} frames/s')
                if this_eta is not None:
                    detail_bits.append(f'this encode {_fmt_eta(this_eta)}')
                if overall_eta is not None:
                    detail_bits.append(f'all text {_fmt_eta(overall_eta)}')
                remaining_encodes = max(0, chunk_n - chunk_i - 1)
                if remaining_encodes and overall_eta is not None:
                    detail_bits.append(f'+{remaining_encodes} more after this')
                mode = info.get('offload_mode') or getattr(encoder, 'offload_mode', '')
                if mode and mode != 'none':
                    detail_bits.append(f'offload={mode}')
                detail = ' · '.join(detail_bits)
            if eta is not None and overall_eta is not None:
                # Drive PhaseEta from fractional chunk progress.
                eta.update(float(chunk_i) + frac)
                eta.set_next('training', None)
            progress(
                phase='text_encode',
                message=message,
                detail=detail,
                progress=base_progress + span * frac,
                current=chunk_i,
                total=max(chunk_n, 1),
                units_done=float(chunk_i) + frac,
                eta_seconds=eta_s,
            )
            now = time.time()
            if frame <= 1 or frame == frames or now - last_log['t'] >= 15.0 or frame % 100 == 0:
                last_log['t'] = now
                if phase == 'prefill':
                    log(f'  {label}: prefill…')
                else:
                    bits = [f'frame {frame}/{frames}']
                    if this_eta is not None:
                        bits.append(f'this {_fmt_eta(this_eta)}')
                    if overall_eta is not None:
                        bits.append(f'all text {_fmt_eta(overall_eta)}')
                    log(f'  {label}: ' + ' · '.join(bits))

        return on_frame

    try:
        need_uncond = not uncond_is_complete(cache, float(config.dataset.chunk_seconds))
        planned: list[tuple[str, int]] = []
        if need_uncond:
            uncond_sec = _text_encode_seconds(config, float(config.dataset.chunk_seconds))
            planned.append((
                'uncond',
                max(1, int(round(uncond_sec * AUDIO_FRAMES_PER_SECOND))),
            ))
        for record in targets:
            planned.append((
                f'chunk {record["index"]}',
                max(1, int(round(_text_encode_seconds(config, record['seconds']) * AUDIO_FRAMES_PER_SECOND))),
            ))
        if rebuild_samples and not config.sample.disable:
            sample_frames = max(
                1,
                int(round(float(config.sample.duration_seconds) * AUDIO_FRAMES_PER_SECOND)),
            )
            planned.append(('sample uncond', sample_frames))
            for i, _prompt in enumerate(config.sample.prompts):
                planned.append((f'sample {i}', sample_frames))
        total_frames = max(1, sum(frames for _, frames in planned))
        frames_before = 0
        phase_started = time.time()
        if eta is not None:
            eta.begin(
                'text encode',
                float(len(targets) + (1 if need_uncond else 0)),
                next_label='training',
                next_eta_seconds=None,
            )

        if need_uncond:
            uncond_sec = _text_encode_seconds(config, float(config.dataset.chunk_seconds))
            uncond_frames = max(1, int(round(uncond_sec * AUDIO_FRAMES_PER_SECOND)))
            log(
                f'Encoding unconditional text cond (~{uncond_sec:.0f}s · {uncond_frames} frames'
                + (
                    ' · layer offload — slow' if getattr(encoder, 'offload_mode', None) == 'layers'
                    else ' · GPU' if getattr(encoder, 'offload_mode', None) == 'none'
                    else ' · GPU weights / KV on CPU'
                )
                + f' · total text work ~{total_frames} frames)'
            )
            progress(
                phase='text_encode',
                message=f'Encoding unconditional… 0/{uncond_frames} frames',
                detail=f'Caption dropout reference · {len(targets)} chunk encodes after this',
                progress=72.5,
                current=0,
                total=max(len(targets), 1),
                eta_seconds=None,
            )
            uncond = encoder.encode(
                '',
                '',
                seed=0,
                duration_seconds=uncond_sec,
                on_progress=_frame_progress(
                    'uncond',
                    72.5,
                    2.0,
                    0,
                    max(len(targets), 1),
                    frames_before=frames_before,
                    encode_frames=uncond_frames,
                    phase_started=phase_started,
                    total_frames=total_frames,
                ),
                should_stop=should_stop,
            )
            torch.save(uncond, cache / 'uncond.pt')
            log(f'  uncond {tuple(uncond.shape)}')
            frames_before += uncond_frames

        for i, record in enumerate(targets):
            if should_stop():
                raise InterruptedError('stopped')
            encode_sec = _text_encode_seconds(config, record['seconds'])
            frames_est = max(1, int(round(encode_sec * AUDIO_FRAMES_PER_SECOND)))
            base = 74.5 + 17.5 * i / max(len(targets), 1)
            span = 17.5 / max(len(targets), 1)
            label = f'chunk {record["index"]} ({i + 1}/{len(targets)})'
            # Warm overall ETA from completed frames before this encode starts.
            warm_eta = None
            if frames_before >= 25:
                elapsed = time.time() - phase_started
                warm_eta = max(0.0, (elapsed / frames_before) * (total_frames - frames_before))
            if eta is not None:
                eta.update(float(i))
            progress(
                phase='text_encode',
                message=f'Text-encoding {label} · 0/{frames_est} frames',
                detail=(
                    f'Caching caption + lyrics · {len(targets) - i} encode(s) left'
                    + (f' · all text {_fmt_eta(warm_eta)}' if warm_eta is not None else '')
                ),
                progress=base,
                current=i,
                total=len(targets),
                units_done=float(i),
                eta_seconds=warm_eta,
            )
            log(
                f'Text-encoding {label} · ~{encode_sec:.1f}s · {frames_est} frames'
                + (f' · all text ETA {_fmt_eta(warm_eta)}' if warm_eta is not None else '')
            )
            if cond_is_complete(record):
                log(f'  cond {record["index"]} already cached — skip')
                frames_before += frames_est
                if eta is not None:
                    eta.update(float(i + 1))
                continue
            hidden = encoder.encode(
                record['caption'],
                record['lyrics'],
                seed=config.train.seed + record['index'],
                duration_seconds=encode_sec,
                on_progress=_frame_progress(
                    label,
                    base,
                    span,
                    i,
                    len(targets),
                    frames_before=frames_before,
                    encode_frames=frames_est,
                    phase_started=phase_started,
                    total_frames=total_frames,
                ),
                should_stop=should_stop,
            )
            torch.save(hidden, record['cond'])
            record['cond_frames'] = int(hidden.shape[0] if hidden.ndim == 2 else hidden.shape[-2])
            log(f'  cond {record["index"]} {tuple(hidden.shape)}')
            frames_before += frames_est
            if eta is not None:
                eta.update(float(i + 1))

        if rebuild_samples and not config.sample.disable:
            samples_dir.mkdir(parents=True, exist_ok=True)
            sample_sec = float(config.sample.duration_seconds)
            sample_frames = max(1, int(round(sample_sec * AUDIO_FRAMES_PER_SECOND)))
            if should_stop():
                raise InterruptedError('stopped')
            log(
                f'Encoding sample unconditional (~{sample_sec:.0f}s · {sample_frames} frames) '
                'so CFG matches mid-train sample duration'
            )
            sample_uncond = encoder.encode(
                '',
                '',
                seed=0,
                duration_seconds=sample_sec,
                on_progress=_frame_progress(
                    'sample uncond',
                    91.0,
                    1.0,
                    len(targets),
                    max(len(targets), 1),
                    frames_before=frames_before,
                    encode_frames=sample_frames,
                    phase_started=phase_started,
                    total_frames=total_frames,
                ),
                should_stop=should_stop,
            )
            torch.save(sample_uncond, cache / 'sample_uncond.pt')
            log(f'  sample uncond {tuple(sample_uncond.shape)}')
            frames_before += sample_frames
            for i, prompt in enumerate(config.sample.prompts):
                if should_stop():
                    raise InterruptedError('stopped')
                caption = apply_trigger(prompt.caption, trigger_word)
                lyrics = apply_trigger(prompt.lyrics, trigger_word)
                label = f'sample {i}'
                sample_frames = max(
                    1,
                    int(round(float(config.sample.duration_seconds) * AUDIO_FRAMES_PER_SECOND)),
                )
                warm_eta = None
                if frames_before >= 25:
                    elapsed = time.time() - phase_started
                    warm_eta = max(0.0, (elapsed / frames_before) * (total_frames - frames_before))
                progress(
                    phase='text_encode',
                    message=f'Text-encoding {label}…',
                    detail='Sample prompt cond for mid-train previews',
                    progress=92.0 + 5.0 * i / max(len(config.sample.prompts), 1),
                    current=len(targets),
                    total=len(targets),
                    eta_seconds=warm_eta,
                )
                hidden = encoder.encode(
                    caption,
                    lyrics,
                    seed=config.sample.seed + i,
                    duration_seconds=config.sample.duration_seconds,
                    on_progress=_frame_progress(
                        label,
                        92.0,
                        5.0,
                        len(targets),
                        max(len(targets), 1),
                        frames_before=frames_before,
                        encode_frames=sample_frames,
                        phase_started=phase_started,
                        total_frames=total_frames,
                    ),
                    should_stop=should_stop,
                )
                torch.save(
                    {'cond': hidden, 'caption': caption, 'lyrics': lyrics},
                    samples_dir / f'{i:02d}.pt',
                )
                log(f'  sample cond {i} {tuple(hidden.shape)}')
                frames_before += sample_frames
    finally:
        try:
            encoder.close()
        except Exception:
            pass
        if config.train.unload_text_encoder:
            log('Text encoder unloaded.')


def _prepare_song(audio_path: Path, config: JobConfig, sample_rate: int, trigger_word: str, log=None):
    if log:
        log(f'  decode {audio_path.name}')
    waveform = load_audio(audio_path, sample_rate)
    if config.dataset.vocal_forward:
        waveform = try_demucs_vocals(
            waveform,
            sample_rate,
            log=log,
            name=audio_path.name,
        )
    waveform = normalize_audio(
        waveform,
        mode=getattr(config.dataset, 'normalize', 'none') or 'none',
        peak_db=float(getattr(config.dataset, 'normalize_peak_db', -1.0)),
        lufs=float(getattr(config.dataset, 'normalize_lufs', -14.0)),
    )
    chunks = chunk_waveform(
        waveform,
        config.dataset.chunk_seconds,
        config.dataset.chunk_overlap_seconds,
        sample_rate,
    )
    caption = resolve_caption(audio_path, config.trigger.caption_template, trigger_word)
    lyrics = resolve_lyrics(audio_path, config.dataset.lyrics_fallback)
    source_group = source_group_for(audio_path, load_clip_meta(audio_path))
    return {
        'path': audio_path,
        'chunks': chunks,
        'caption': caption,
        'lyrics': lyrics,
        'source_group': source_group,
        'seconds': float(waveform.shape[-1] / sample_rate),
    }


def preprocess(
    config: JobConfig,
    log=print,
    should_stop=lambda: False,
    on_progress=None,
    force: bool | None = None,
) -> dict:
    report = on_progress or _noop_progress
    started = time.time()
    eta = PhaseEta()
    if force is not None:
        config.train.force_preprocess = bool(force)

    def progress(**kwargs):
        payload = dict(kwargs)
        payload.setdefault('elapsed', time.time() - started)
        units_done = payload.pop('units_done', None)
        if units_done is not None:
            eta.update(units_done)
        if 'eta_seconds' not in payload:
            computed = eta.eta_seconds()
            if computed is not None:
                payload['eta_seconds'] = computed
            elif payload.get('total') and payload.get('current') is not None and payload['current'] > 0:
                # Fallback only when PhaseEta has no signal yet (e.g. reuse/skip).
                rate = (time.time() - started) / max(payload['current'], 1)
                remaining = max(0, payload['total'] - payload['current'])
                payload['eta_seconds'] = rate * remaining
        if eta.next_label:
            payload.setdefault('next_phase', eta.next_label)
            payload.setdefault('next_eta_seconds', eta.next_eta_seconds)
        report(payload)

    if is_int8_dit_path(config.model.dit_path):
        raise ValueError('INT8 convrot DiT is not a supported train target.')

    folder = Path(config.dataset.folder)
    if not folder.exists():
        raise FileNotFoundError(f'Dataset folder not found: {folder}')

    files = list_audio_files(folder, config.dataset.extensions)
    if not files:
        raise FileNotFoundError(f'No audio files in {folder}')

    cache = _cache_dir(config)
    latents_dir = cache / 'latents'
    cond_dir = cache / 'cond'
    samples_dir = cache / 'sample_cond'
    for path in (latents_dir, cond_dir, samples_dir):
        path.mkdir(parents=True, exist_ok=True)

    sample_rate = config.dataset.sample_rate or DAV_SAMPLE_RATE
    device = config.job.device if torch.cuda.is_available() and config.job.device == 'cuda' else 'cpu'

    metas = [load_clip_meta(path) for path in files]
    trigger_word = resolve_dataset_trigger(metas, config.trigger.word)
    if trigger_word != config.trigger.word:
        log(f'Trigger word {trigger_word} from song.txt custom_tag (job had {config.trigger.word})')
    else:
        log(f'Trigger word {trigger_word}')

    durations = [audio_duration(path) or 0.0 for path in files]
    dataset_summary, dataset_warnings = summarize_dataset(
        files,
        metas,
        durations=durations,
        chunk_seconds=config.dataset.chunk_seconds,
        overlap_seconds=config.dataset.chunk_overlap_seconds,
        crop_seconds=config.train.train_crop_seconds,
    )
    dataset_summary['trigger'] = trigger_word
    for warning in dataset_warnings:
        log(f'Dataset warning: {warning}')
    crop_sec = float(config.train.train_crop_seconds or 0)
    chunk_sec = float(config.dataset.chunk_seconds)
    if 0 < crop_sec < chunk_sec:
        log(
            f'Train crop is {crop_sec:g}s inside {chunk_sec:g}s tiles. '
            'Text encodes the full tile so random crops stay aligned. '
            f'For a faster cache, set chunk_seconds to {crop_sec:g}.'
        )
    progress(
        phase='preflight',
        message=(
            f'Dataset preflight · {dataset_summary["files"]} file(s) · '
            f'{dataset_summary["source_groups"]} source group(s)'
        ),
        detail=(
            f'{dataset_summary["total_seconds"]:.1f}s audio · '
            f'~{dataset_summary["estimated_chunks"]} chunks · trigger={trigger_word}'
        ),
        progress=0.5,
        current=0,
        total=len(files),
        dataset_summary=dataset_summary,
        warnings=dataset_warnings,
    )

    status = cache_status(config, files, trigger_word)
    mode = status['mode']

    if mode == 'skip' and config.train.skip_preprocess_if_cached and not config.train.force_preprocess and not config.train.force_dav:
        manifest = status['manifest']
        progress(
            phase='preprocess_done',
            message=f'Reusing cache · {manifest.get("count", 0)} chunks',
            detail=str(cache),
            progress=100.0,
            current=len(files),
            total=len(files),
        )
        log(f'Reusing cache: {manifest.get("count", 0)} chunks in {cache} (skip preprocess)')
        return manifest

    if mode == 'sample_only' and config.train.skip_preprocess_if_cached and not config.train.force_preprocess and not config.train.force_dav:
        manifest = status['manifest']
        records = list(manifest.get('records') or [])
        progress(phase='text_load', message='Refreshing sample text cond only…', progress=80.0)
        log('Cache latents fresh; rebuilding sample text embeddings only.')
        ensure_music3_models(log=log, allow_download=False)
        _encode_text_records(
            config, records, cache, samples_dir, trigger_word, device,
            log, should_stop, progress,
            only_indices=set(),
            rebuild_samples=True,
            eta=eta,
        )
        manifest = _write_manifest(
            cache, records, files, trigger_word, sample_rate,
            bool(manifest.get('dav_encoder')), config,
            dav_complete=True,
            text_complete=True,
        )
        progress(phase='preprocess_done', message='Sample cond refreshed', progress=100.0, current=len(files), total=len(files))
        return manifest

    # Crash recovery: DAV finished previously but manifest was never written (stopped during text encode).
    if (
        mode == 'full'
        and status.get('reason') == 'missing_manifest'
        and not config.train.force_preprocess
    ):
        recovered = _try_recover_latent_records(
            config, files, cache, sample_rate, trigger_word, log,
        )
        if recovered:
            mode = 'text_only'
            status = {
                **status,
                'mode': 'text_only',
                'reason': 'recovered_latents',
                'manifest': {
                    'records': recovered,
                    'dav_complete': True,
                    'text_complete': False,
                    'dav_encoder': False,
                },
            }

    if mode == 'text_only':
        manifest = status.get('manifest') or {}
        records = list(manifest.get('records') or [])
        progress(
            phase='text_load',
            message='Reusing DAV latents — text cache only…',
            detail=f'{len(records)} chunks already on disk',
            progress=70.0,
            current=0,
            total=len(files),
        )
        log(
            f'Preprocess mode: text_only ({status.get("reason")}) — '
            f'reusing {len(records)} DAV latent(s), rebuilding text cond'
        )
        ensure_music3_models(log=log, allow_download=False)
        # Persist DAV index immediately so another stop mid-text still recovers.
        _write_manifest(
            cache, records, files, trigger_word, sample_rate,
            bool(manifest.get('dav_encoder')), config,
            dav_complete=True,
            text_complete=False,
        )
        missing = {r['index'] for r in records if not Path(r['cond']).exists()}
        only = missing if missing and status.get('reason') == 'missing_cond' else None
        _encode_text_records(
            config, records, cache, samples_dir, trigger_word, device,
            log, should_stop, progress,
            only_indices=only,
            rebuild_samples=bool(status.get('sample_changed', True)),
            eta=eta,
        )
        manifest = _write_manifest(
            cache, records, files, trigger_word, sample_rate,
            bool(manifest.get('dav_encoder')), config,
            dav_complete=True,
            text_complete=True,
        )
        progress(
            phase='preprocess_done',
            message=f'Text cache done · {len(records)} chunks',
            detail=str(cache),
            progress=100.0,
            current=len(files),
            total=len(files),
        )
        log(f'Text cache complete for {len(records)} chunks in {cache}')
        return manifest

    progress(
        phase='weights',
        message='Checking MiniMax Music 3 weights…',
        detail=f'{len(files)} songs · mode={mode}',
        progress=1.0,
        current=0,
        total=len(files),
    )
    log('Checking MiniMax Music 3 weights (use Settings → Download if any are missing)...')
    ensure_music3_models(log=log, allow_download=False)
    log(f'Preprocess mode: {mode} ({status.get("reason")})')

    need_dav = mode in {'full', 'incremental'}
    dav = None
    dav_info = {'encoder_loaded': False}
    if need_dav and (mode == 'full' or status['dirty']):
        progress(phase='dav_load', message='Loading DAV VAE…', detail=str(config.model.vae_path), progress=3.0)
        log(f'Loading DAV from {config.model.vae_path}')
        dav, dav_info = load_dav(
            config.model.vae_path,
            encoder_path=config.model.dav_encoder_path or None,
            device=device,
            dtype=torch.float32,
        )
        if dav_info['encoder_loaded']:
            log('Official dav.pth encoder loaded — one-pass Flow-VAE encode (no inversion).')
        else:
            auto_win = suggest_invert_window_seconds(
                device=device,
                target_fraction=config.preprocess.target_vram_fraction,
                max_seconds=config.dataset.chunk_seconds,
            )
            configured = config.preprocess.dav_window_seconds
            use_win = configured if configured and configured > 0 else auto_win
            log(
                'DAV checkpoint has no encoder weights (ComfyUI dav is decoder-only). '
                f'Windowed inversion: {use_win:.0f}s windows, {config.preprocess.dav_invert_steps} steps'
                + (' (auto from free VRAM)' if not configured else '')
                + (', CPU overflow ON' if config.preprocess.allow_cpu_overflow else ', CPU overflow OFF')
                + '. Set dav_encoder_path to MiniMax dav.pth for a one-pass encode.'
            )
            if configured and configured > 0:
                log(f'preprocess.dav_window_seconds={configured} (manual)')
            else:
                log(f'preprocess.dav_window_seconds=0 → auto chose {use_win:.0f}s (target {config.preprocess.target_vram_fraction:.0%} VRAM)')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    grouped = records_by_audio(status.get('manifest'))
    dirty_set = {str(p.resolve()) for p in status.get('dirty') or []}
    clean_set = {str(p.resolve()) for p in status.get('clean') or []}
    if mode == 'full':
        dirty_set = {str(p.resolve()) for p in files}
        clean_set = set()

    # Reuse already-encoded chunks when resuming a mid-DAV stop (same settings).
    existing_chunk_latents: dict[tuple[str, int], dict] = {}
    allow_chunk_reuse = mode == 'incremental' or status.get('reason') in {
        'dav_incomplete',
        'clips_changed',
    }
    if allow_chunk_reuse:
        for key, recs in grouped.items():
            for rec in recs:
                if not Path(rec.get('latent') or '').exists():
                    continue
                try:
                    resolved_key = str(Path(rec.get('audio') or key).resolve())
                except Exception:
                    resolved_key = key
                existing_chunk_latents[(resolved_key, int(rec.get('chunk', 0)))] = rec

    records: list[dict] = []
    index = 0
    song_count = len(files)
    need_cond = bool(config.train.cache_text_embeddings)
    dirty_indices: set[int] = set()
    song_progress: dict[str, dict] = dict((status.get('manifest') or {}).get('song_progress') or {})

    def checkpoint_dav(*, complete: bool = False):
        _write_manifest(
            cache, records, files, trigger_word, sample_rate,
            bool(dav_info.get('encoder_loaded')), config,
            dav_complete=complete,
            text_complete=False,
            song_progress=song_progress,
        )

    # Prefetch next dirty song's waveform on a background thread while GPU encodes.
    prefetch_q: queue.Queue = queue.Queue(maxsize=1)
    dirty_paths = [p for p in files if str(p.resolve()) in dirty_set]
    stop_prefetch = threading.Event()

    dirty_sec_by_path: dict[str, float] = {}
    for path in dirty_paths:
        dur = audio_duration(path)
        dirty_sec_by_path[str(path.resolve())] = float(dur) if dur and dur > 0 else float(config.dataset.chunk_seconds)
    dav_total_sec = sum(dirty_sec_by_path.values()) if dirty_paths else 0.0
    dav_done_sec = 0.0

    text_paths = dirty_paths if mode == 'incremental' else list(files)
    text_chunk_est = 0
    for path in text_paths:
        sec = dirty_sec_by_path.get(str(path.resolve()))
        if sec is None:
            dur = audio_duration(path)
            sec = float(dur) if dur and dur > 0 else float(config.dataset.chunk_seconds)
        text_chunk_est += _estimate_chunk_count(
            sec,
            config.dataset.chunk_seconds,
            config.dataset.chunk_overlap_seconds,
        )
    text_eta_prior = text_chunk_est * _estimate_text_seconds_per_chunk(config) if need_cond else 0.0

    if dirty_paths and dav is not None:
        eta.begin(
            'DAV',
            dav_total_sec or 1.0,
            next_label='text encode' if need_cond else 'training',
            next_eta_seconds=text_eta_prior if need_cond else None,
        )
        log(
            f'DAV ETA tracking {len(dirty_paths)} dirty song(s) · ~{dav_total_sec:.0f}s audio · '
            f'next: {"text encode ~" + _fmt_eta(text_eta_prior) if need_cond else "training"}'
        )
        if config.dataset.vocal_forward:
            log('Vocal-forward is ON: each song runs Demucs on CPU before the fast DAV encode. Live will show elapsed while Demucs runs.')

    def prefetch_worker():
        for path in dirty_paths:
            if stop_prefetch.is_set() or should_stop():
                break
            try:
                prepared = _prepare_song(path, config, sample_rate, trigger_word, log=log)
            except Exception as err:
                prepared = {'path': path, 'error': err}
            prefetch_q.put(prepared)
        prefetch_q.put(None)

    def wait_for_prepare(audio_path: Path, song_i: int):
        vocal = bool(config.dataset.vocal_forward)
        phase = 'demucs' if vocal else 'dav_encode'
        detail = (
            'HTDemucs CPU vocal stem — often 1–3 min per song. DAV encode is a few seconds after this.'
            if vocal else
            'Decode MP3 → chunk'
        )
        progress(
            phase=phase,
            message=(
                f'Demucs vocal split {song_i + 1}/{song_count}: {audio_path.name}'
                if vocal else
                f'Loading song {song_i + 1}/{song_count}: {audio_path.name}'
            ),
            detail=detail,
            action='demucs' if vocal else 'decode',
            progress=5.0 + 65.0 * song_i / max(song_count, 1),
            current=song_i,
            total=song_count,
        )
        if vocal:
            log(f'  waiting on Demucs for {audio_path.name} (CPU stem split, not DAV)')
        stop_wait = threading.Event()
        started = time.time()

        def beat():
            while not stop_wait.wait(2.0):
                elapsed = time.time() - started
                progress(
                    phase=phase,
                    message=(
                        f'Demucs vocal split {song_i + 1}/{song_count}: {audio_path.name}'
                        if vocal else
                        f'Loading song {song_i + 1}/{song_count}: {audio_path.name}'
                    ),
                    detail=f'{detail} · {elapsed:.0f}s on this song',
                    action='demucs' if vocal else 'decode',
                    progress=5.0 + 65.0 * song_i / max(song_count, 1),
                    current=song_i,
                    total=song_count,
                )

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            if prefetch_thread is not None:
                prepared = prefetch_q.get()
                if prepared is None:
                    prepared = _prepare_song(audio_path, config, sample_rate, trigger_word, log=log)
                elif prepared.get('path') and Path(prepared['path']).resolve() != audio_path.resolve():
                    prepared_by_path[str(Path(prepared['path']).resolve())] = prepared
                    prepared = prepared_by_path.pop(resolved, None) or _prepare_song(
                        audio_path, config, sample_rate, trigger_word, log=log,
                    )
            else:
                prepared = _prepare_song(audio_path, config, sample_rate, trigger_word, log=log)
        finally:
            stop_wait.set()
            thread.join(timeout=0.2)
        return prepared

    prefetch_thread = None
    if dirty_paths and dav is not None:
        prefetch_thread = threading.Thread(target=prefetch_worker, daemon=True)
        prefetch_thread.start()

    prepared_by_path: dict[str, dict] = {}

    for song_i, audio_path in enumerate(files):
        if should_stop():
            stop_prefetch.set()
            raise InterruptedError('stopped')

        resolved = str(audio_path.resolve())
        is_dirty = resolved in dirty_set

        if not is_dirty:
            old_recs = grouped.get(resolved) or grouped.get(str(audio_path)) or []
            copied = copy_record_artifacts(old_recs, index, latents_dir, cond_dir, need_cond)
            records.extend(copied)
            song_progress[resolved] = {
                'chunks_total': len(copied),
                'chunks_done': len(copied),
                'name': audio_path.name,
            }
            log(f'Reusing cache for {audio_path.name} ({len(copied)} chunk(s))')
            progress(
                phase='dav_encode',
                message=f'Reused {audio_path.name} ({song_i + 1}/{song_count})',
                detail='Latents already cached',
                progress=5.0 + 65.0 * (song_i + 1) / max(song_count, 1),
                current=song_i + 1,
                total=song_count,
            )
            index += len(copied)
            checkpoint_dav(complete=False)
            continue

        log(f'Loading {audio_path.name} ({song_i + 1}/{song_count})')
        prepared = wait_for_prepare(audio_path, song_i)
        if 'error' in prepared:
            raise prepared['error']

        chunks = prepared['chunks']
        caption = prepared['caption']
        lyrics = prepared['lyrics']
        song_sec = float(prepared.get('seconds') or dirty_sec_by_path.get(resolved) or config.dataset.chunk_seconds)
        prior_sec = dirty_sec_by_path.get(resolved)
        if prior_sec is not None and abs(song_sec - prior_sec) > 0.5:
            dav_total_sec = max(0.0, dav_total_sec - prior_sec + song_sec)
            eta.units_total = max(dav_total_sec, 1.0)
        dirty_sec_by_path[resolved] = song_sec
        song_progress[resolved] = {
            'chunks_total': len(chunks),
            'chunks_done': int(song_progress.get(resolved, {}).get('chunks_done') or 0),
            'name': audio_path.name,
        }
        # Clamp done to available reusable chunks.
        reusable = sum(
            1 for chunk_i in range(len(chunks))
            if (resolved, chunk_i) in existing_chunk_latents
        )
        song_progress[resolved]['chunks_done'] = min(
            int(song_progress[resolved]['chunks_done']),
            reusable,
            len(chunks),
        )
        log(
            f'  {len(chunks)} chunk(s) · {song_sec:.1f}s audio'
            + (f' · resuming with {reusable} cached' if reusable else '')
        )
        checkpoint_dav(complete=False)

        for chunk_i, chunk in enumerate(chunks):
            if should_stop():
                stop_prefetch.set()
                checkpoint_dav(complete=False)
                raise InterruptedError('stopped')

            song_base = 5.0 + 65.0 * song_i / max(song_count, 1)
            song_span = 65.0 / max(song_count, 1)
            prior = existing_chunk_latents.get((resolved, chunk_i))
            if prior is not None:
                copied = copy_record_artifacts([prior], index, latents_dir, cond_dir, need_cond=False)
                rec = copied[0]
                rec['caption'] = caption
                rec['lyrics'] = lyrics
                rec['source_group'] = prepared['source_group']
                rec['seconds'] = float(chunk.shape[-1] / sample_rate)
                records.append(rec)
                log(f'  chunk {index} reused latent ({chunk_i + 1}/{len(chunks)} of song)')
                index += 1
                song_progress[resolved]['chunks_done'] = chunk_i + 1
                checkpoint_dav(complete=False)
                progress(
                    phase='dav_encode',
                    message=f'Reused {audio_path.name} · chunk {chunk_i + 1}/{len(chunks)}',
                    detail='Latent already on disk — skipped DAV',
                    progress=song_base + song_span * (chunk_i + 1) / max(len(chunks), 1),
                    current=song_i,
                    total=song_count,
                    units_done=dav_done_sec + song_sec * ((chunk_i + 1) / max(len(chunks), 1)),
                )
                continue

            chunk = chunk.to(device)

            def window_progress(
                info,
                _song_base=song_base,
                _song_span=song_span,
                _chunk_i=chunk_i,
                _song_sec=song_sec,
                _n_chunks=len(chunks),
            ):
                if should_stop():
                    raise InterruptedError('stopped')
                windows = max(int(info.get('windows') or 1), 1)
                window = int(info.get('window') or 1)
                chunk_frac = (_chunk_i + (window / windows)) / max(_n_chunks, 1)
                units = dav_done_sec + _song_sec * chunk_frac
                if need_cond and eta.next_eta_seconds is not None:
                    eta.set_next('text encode', text_eta_prior)
                progress(
                    phase='dav_encode',
                    message=(
                        f'Encoding {audio_path.name} · chunk {_chunk_i + 1}/{_n_chunks} '
                        f'· window {window}/{windows}'
                    ),
                    detail='DAV latent inversion — saved to manifest after each chunk',
                    progress=_song_base + _song_span * chunk_frac,
                    current=song_i,
                    total=song_count,
                    units_done=units,
                )

            progress(
                phase='dav_encode',
                message=f'Encoding {audio_path.name} · chunk {chunk_i + 1}/{len(chunks)}',
                detail='DAV latent encode' + (' (one-pass encoder)' if dav_info['encoder_loaded'] else ' via windowed inversion'),
                progress=song_base + song_span * chunk_i / max(len(chunks), 1),
                current=song_i,
                total=song_count,
                units_done=dav_done_sec + song_sec * (chunk_i / max(len(chunks), 1)),
            )
            latent = encode_audio(
                dav,
                chunk.unsqueeze(0),
                on_progress=None if dav_info['encoder_loaded'] else window_progress,
                window_seconds=config.preprocess.dav_window_seconds,
                steps=config.preprocess.dav_invert_steps,
                allow_cpu_overflow=config.preprocess.allow_cpu_overflow,
                target_vram_fraction=config.preprocess.target_vram_fraction,
                max_window_seconds=config.dataset.chunk_seconds,
                should_stop=should_stop,
            ).squeeze(0).cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            latent_path = latents_dir / f'{index:05d}.pt'
            torch.save(latent, latent_path)
            records.append({
                'index': index,
                'audio': str(audio_path),
                'chunk': chunk_i,
                'latent': str(latent_path),
                'cond': str(cond_dir / f'{index:05d}.pt'),
                'caption': caption,
                'lyrics': lyrics,
                'source_group': prepared['source_group'],
                'seconds': float(chunk.shape[-1] / sample_rate),
            })
            dirty_indices.add(index)
            existing_chunk_latents[(resolved, chunk_i)] = records[-1]
            log(f'  chunk {index} latent {tuple(latent.shape)} ({chunk_i + 1}/{len(chunks)} of song)')
            index += 1
            song_progress[resolved]['chunks_done'] = chunk_i + 1
            checkpoint_dav(complete=False)
            progress(
                phase='dav_encode',
                message=f'Encoded {audio_path.name} · chunk {chunk_i + 1}/{len(chunks)}',
                detail=f'Saved · {chunk_i + 1}/{len(chunks)} chunks in manifest',
                progress=song_base + song_span * (chunk_i + 1) / max(len(chunks), 1),
                current=song_i,
                total=song_count,
                units_done=dav_done_sec + song_sec * ((chunk_i + 1) / max(len(chunks), 1)),
            )

        song_progress[resolved]['chunks_done'] = len(chunks)
        dav_done_sec += song_sec
        eta.update(dav_done_sec)
        checkpoint_dav(complete=False)

    stop_prefetch.set()
    if prefetch_thread is not None:
        while True:
            try:
                item = prefetch_q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                break
        prefetch_thread.join(timeout=1.0)

    if dav is not None:
        del dav
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _prune_orphans(latents_dir, cond_dir, records)

    # Final DAV checkpoint before text encode.
    checkpoint_dav(complete=True)
    log(
        f'DAV latents saved ({len(records)} chunk(s)) — manifest written. '
        'Safe to stop/restart; text cache will resume without re-encoding audio.'
    )
    progress(
        phase='dav_done',
        message=f'DAV done · {len(records)} latents cached',
        detail='Starting text encoder cache…',
        progress=70.0,
        current=song_count,
        total=song_count,
    )

    if mode == 'incremental' and dirty_indices:
        _encode_text_records(
            config, records, cache, samples_dir, trigger_word, device,
            log, should_stop, progress,
            only_indices=dirty_indices,
            rebuild_samples=bool(status.get('sample_changed', True)),
            eta=eta,
        )
    elif status.get('keep_text'):
        reason = status.get('reason') or 'dav_rebuild'
        log(f'DAV latents rebuilt ({reason}); keeping existing text cache.')
    else:
        _encode_text_records(
            config, records, cache, samples_dir, trigger_word, device,
            log, should_stop, progress,
            only_indices=None,
            rebuild_samples=True,
            eta=eta,
        )

    manifest = _write_manifest(
        cache, records, files, trigger_word, sample_rate,
        bool(dav_info.get('encoder_loaded')), config,
        dav_complete=True,
        text_complete=True,
        song_progress=song_progress,
    )
    progress(
        phase='preprocess_done',
        message=f'Preprocess done · {len(records)} chunks cached',
        detail=str(cache),
        progress=100.0,
        current=song_count,
        total=song_count,
    )
    log(f'Cached {len(records)} chunks in {cache}')
    return manifest
