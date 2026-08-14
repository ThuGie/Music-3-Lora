"""Probe DAV / text-encoder settings that stay under a VRAM budget."""

from __future__ import annotations

import threading
import time
import traceback
from typing import Any

import torch

from trainer.config import JobConfig
from trainer.dav import load_dav
from trainer.keys import DAV_SAMPLE_RATE


# Largest → smallest: prefer the fastest safe window.
DAV_WINDOW_CANDIDATES = (6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0)


def _vram_snapshot() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {'total_gb': 0.0, 'used_gb': 0.0, 'free_gb': 0.0, 'peak_alloc_gb': 0.0}
    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.memory_reserved()
    return {
        'total_gb': total / (1024 ** 3),
        'used_gb': (total - free) / (1024 ** 3),
        'free_gb': free / (1024 ** 3),
        'peak_alloc_gb': max(peak, reserved) / (1024 ** 3),
    }


def _reset_cuda():
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def _peak_used_gb() -> float:
    snap = _vram_snapshot()
    return max(snap['used_gb'], snap['peak_alloc_gb'])


class VRAMBenchRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.state: dict[str, Any] = self._idle_state()

    def _idle_state(self) -> dict[str, Any]:
        return {
            'status': 'idle',
            'name': None,
            'message': '',
            'detail': '',
            'progress': 0.0,
            'current': 0,
            'total': 0,
            'trials': [],
            'recommended': None,
            'budget_gb': None,
            'total_vram_gb': None,
            'error': None,
            'started_at': None,
            'elapsed': 0.0,
            'log': [],
        }

    def is_busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            snap = dict(self.state)
            snap['trials'] = list(self.state.get('trials') or [])
            snap['log'] = list(self.state.get('log') or [])
            if self.state.get('recommended') is not None:
                snap['recommended'] = dict(self.state['recommended'])
            if snap.get('started_at') and snap.get('status') in {'running', 'stopping'}:
                snap['elapsed'] = time.time() - snap['started_at']
        return snap

    def _set(self, **kwargs) -> None:
        with self.lock:
            self.state.update(kwargs)
            if self.state.get('started_at'):
                self.state['elapsed'] = time.time() - self.state['started_at']

    def _log(self, message: str) -> None:
        line = f'[{time.strftime("%H:%M:%S")}] {message}'
        with self.lock:
            logs = list(self.state.get('log') or [])
            logs.append(line)
            self.state['log'] = logs[-80:]
            self.state['detail'] = message

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            if self.state.get('status') == 'running':
                self.state['status'] = 'stopping'
                self.state['message'] = 'Stopping benchmark…'
                self.state['detail'] = 'Waiting for the current probe to finish…'

    def start(
        self,
        config: JobConfig,
        *,
        max_vram_fraction: float = 0.75,
        max_vram_gb: float | None = None,
        probe_text: bool = True,
        probe_audio_seconds: float = 6.0,
        dav_invert_steps: int | None = None,
    ) -> None:
        from trainer.runtime import RUNNER

        with self.lock:
            if self.is_busy():
                raise RuntimeError('VRAM benchmark is already running')
            if RUNNER.is_busy():
                raise RuntimeError('Stop the running job before starting a VRAM benchmark')
            self.stop_event.clear()
            self.state = self._idle_state()
            self.state.update({
                'status': 'running',
                'name': config.job.name,
                'message': 'Starting VRAM benchmark…',
                'started_at': time.time(),
            })
            self.thread = threading.Thread(
                target=self._run,
                kwargs={
                    'config': config,
                    'max_vram_fraction': float(max_vram_fraction),
                    'max_vram_gb': float(max_vram_gb) if max_vram_gb else None,
                    'probe_text': bool(probe_text),
                    'probe_audio_seconds': float(probe_audio_seconds),
                    'dav_invert_steps': dav_invert_steps,
                },
                daemon=True,
            )
            self.thread.start()

    def _run(
        self,
        config: JobConfig,
        max_vram_fraction: float,
        max_vram_gb: float | None,
        probe_text: bool,
        probe_audio_seconds: float,
        dav_invert_steps: int | None,
    ) -> None:
        trials: list[dict] = []
        try:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is required for the VRAM benchmark')

            _reset_cuda()
            snap0 = _vram_snapshot()
            total_gb = snap0['total_gb']
            budget_gb = float(max_vram_gb) if max_vram_gb and max_vram_gb > 0 else total_gb * max_vram_fraction
            budget_gb = min(budget_gb, total_gb * 0.98)
            target_fraction = min(0.95, max(0.40, budget_gb / max(total_gb, 1e-6)))
            self._set(
                total_vram_gb=round(total_gb, 2),
                budget_gb=round(budget_gb, 2),
                message=f'Budget {budget_gb:.2f} / {total_gb:.2f} GiB',
            )
            self._log(f'GPU {total_gb:.2f} GiB · budget {budget_gb:.2f} GiB ({target_fraction:.0%})')

            if not config.model.vae_path:
                raise RuntimeError('Job has no DAV / VAE path — set model.vae_path or Settings')

            steps = int(dav_invert_steps if dav_invert_steps is not None else min(12, config.preprocess.dav_invert_steps or 12))
            steps = max(4, steps)
            audio_sec = max(3.0, min(float(probe_audio_seconds), float(config.dataset.chunk_seconds or 45)))
            samples = int(audio_sec * DAV_SAMPLE_RATE)
            samples = (samples // 1920) * 1920  # DAV hop alignment
            waveform = torch.randn(1, 2, samples, device='cuda', dtype=torch.float32) * 0.05

            self._set(message='Loading DAV…', progress=2.0)
            self._log(f'Loading DAV from {config.model.vae_path}')
            dav, dav_info = load_dav(
                config.model.vae_path,
                encoder_path=config.model.dav_encoder_path or None,
                device='cuda',
                dtype=torch.float32,
            )
            encoder_loaded = bool(dav_info.get('encoder_loaded'))
            self._log('DAV encoder weights present' if encoder_loaded else 'Decoder-only DAV — probing windowed inversion')

            window_list = list(DAV_WINDOW_CANDIDATES)
            # Cap candidates by probe length and chunk setting.
            window_list = [w for w in window_list if w <= audio_sec + 1e-6]
            if not window_list:
                window_list = [min(1.0, audio_sec)]

            total_steps = len(window_list) + (2 if probe_text else 0)
            best_dav = None

            if encoder_loaded:
                self._set(message='Probing one-pass DAV encode…', current=0, total=1, progress=10.0)
                trial = self._trial_dav(
                    dav,
                    waveform,
                    window_seconds=0.0,
                    steps=steps,
                    budget_gb=budget_gb,
                    label='one-pass encoder',
                    encoder_loaded=True,
                )
                trials.append(trial)
                self._set(trials=list(trials), current=1, total=1, progress=40.0)
                if trial['ok'] and trial['peak_gb'] <= budget_gb + 0.05:
                    best_dav = {'dav_window_seconds': 0.0, **trial}
                else:
                    self._log('One-pass encode exceeded budget or failed — falling back to window probe')
                    encoder_loaded = False

            if not encoder_loaded:
                for i, window in enumerate(window_list):
                    if self.stop_event.is_set():
                        raise InterruptedError('stopped')
                    self._set(
                        message=f'Probing DAV window {window:g}s…',
                        current=i + 1,
                        total=len(window_list),
                        progress=5.0 + 55.0 * (i / max(len(window_list), 1)),
                    )
                    self._log(f'Trial DAV window={window:g}s · invert_steps={steps}')
                    trial = self._trial_dav(
                        dav,
                        waveform,
                        window_seconds=window,
                        steps=steps,
                        budget_gb=budget_gb,
                        label=f'window {window:g}s',
                        encoder_loaded=False,
                    )
                    trials.append(trial)
                    self._set(trials=list(trials))
                    if trial['ok'] and trial['peak_gb'] <= budget_gb + 0.05:
                        best_dav = {'dav_window_seconds': window, **trial}
                        self._log(
                            f'OK {window:g}s · peak {trial["peak_gb"]:.2f} GiB · '
                            f'{trial["seconds_per_audio_sec"]:.1f}s wall / audio-sec'
                        )
                        # Keep searching smaller only if we want speed ranking among safe —
                        # largest first already; stop once we find the largest safe.
                        break
                    reason = trial.get('error') or f'peak {trial["peak_gb"]:.2f} GiB > budget'
                    self._log(f'Fail {window:g}s · {reason}')

            del dav
            _reset_cuda()

            text_offload = None
            text_peak_gpu = None
            text_peak_offload = None
            if probe_text and config.model.text_encoder_path and not self.stop_event.is_set():
                self._set(message='Probing text encoder (GPU)…', progress=70.0)
                text_peak_gpu, err_gpu = self._trial_text(config, cpu_offload=False, duration=2.0)
                trials.append({
                    'kind': 'text',
                    'label': 'Hybrid-LM full GPU',
                    'ok': err_gpu is None and text_peak_gpu is not None and text_peak_gpu <= budget_gb + 0.15,
                    'peak_gb': text_peak_gpu,
                    'error': err_gpu,
                    'cpu_offload': False,
                })
                self._set(trials=list(trials))
                if err_gpu or (text_peak_gpu is not None and text_peak_gpu > budget_gb + 0.15):
                    self._log(f'Full GPU text encode not under budget ({err_gpu or f"{text_peak_gpu:.2f} GiB"})')
                    self._set(message='Probing text encoder (CPU offload)…', progress=85.0)
                    text_peak_offload, err_off = self._trial_text(config, cpu_offload=True, duration=2.0)
                    trials.append({
                        'kind': 'text',
                        'label': 'Hybrid-LM CPU offload',
                        'ok': err_off is None and text_peak_offload is not None and text_peak_offload <= budget_gb + 0.15,
                        'peak_gb': text_peak_offload,
                        'error': err_off,
                        'cpu_offload': True,
                    })
                    self._set(trials=list(trials))
                    text_offload = True
                    if err_off:
                        self._log(f'CPU offload text encode failed: {err_off}')
                    else:
                        self._log(f'CPU offload text OK · peak {text_peak_offload:.2f} GiB')
                else:
                    text_offload = False
                    self._log(f'Full GPU text OK · peak {text_peak_gpu:.2f} GiB')

            recommended = self._recommend(
                best_dav=best_dav,
                target_fraction=target_fraction,
                budget_gb=budget_gb,
                total_gb=total_gb,
                text_offload=text_offload,
                encoder_one_pass=bool(best_dav and best_dav.get('dav_window_seconds') == 0.0),
            )
            summary = recommended.get('summary') or 'Benchmark done'
            self._set(
                status='done',
                message=summary,
                detail=recommended.get('detail') or '',
                progress=100.0,
                trials=list(trials),
                recommended=recommended,
                error=None,
            )
            self._log(summary)
        except InterruptedError:
            self._set(status='stopped', message='Benchmark stopped', progress=self.state.get('progress') or 0, trials=trials)
            self._log('Stopped')
        except Exception as err:
            self._set(
                status='error',
                message=str(err),
                error=str(err),
                trials=trials,
                progress=self.state.get('progress') or 0,
            )
            self._log(traceback.format_exc())
            self._log(f'ERROR: {err}')
        finally:
            _reset_cuda()

    def _trial_dav(
        self,
        dav,
        waveform: torch.Tensor,
        *,
        window_seconds: float,
        steps: int,
        budget_gb: float,
        label: str,
        encoder_loaded: bool,
    ) -> dict:
        _reset_cuda()
        t0 = time.time()
        peak = 0.0
        err = None
        ok = False
        try:
            with torch.cuda.device(waveform.device):
                if encoder_loaded:
                    with torch.no_grad():
                        dav.encode(waveform)
                else:
                    dav.invert_encode(
                        waveform,
                        steps=steps,
                        window_seconds=window_seconds,
                        on_progress=None,
                        allow_cpu_overflow=False,
                        target_vram_fraction=0.98,
                        max_window_seconds=max(window_seconds, 1.0),
                        should_stop=self.stop_event.is_set,
                    )
            torch.cuda.synchronize()
            peak = _peak_used_gb()
            ok = peak <= budget_gb + 0.05
        except InterruptedError:
            raise
        except torch.cuda.OutOfMemoryError as oom:
            err = 'CUDA OOM'
            peak = max(_peak_used_gb(), budget_gb + 0.5)
            ok = False
            _reset_cuda()
            del oom
        except Exception as exc:
            err = str(exc)
            peak = _peak_used_gb()
            ok = False
            _reset_cuda()
        elapsed = time.time() - t0
        audio_sec = waveform.shape[-1] / DAV_SAMPLE_RATE
        return {
            'kind': 'dav',
            'label': label,
            'window_seconds': window_seconds,
            'ok': ok and err is None,
            'peak_gb': round(peak, 3),
            'elapsed_seconds': round(elapsed, 2),
            'seconds_per_audio_sec': round(elapsed / max(audio_sec, 1e-6), 2),
            'error': err,
            'under_budget': peak <= budget_gb + 0.05,
        }

    def _trial_text(self, config: JobConfig, *, cpu_offload: bool, duration: float) -> tuple[float | None, str | None]:
        from trainer.text_encode import MiniMaxTextEncoder

        _reset_cuda()
        encoder = None
        try:
            if self.stop_event.is_set():
                raise InterruptedError('stopped')
            encoder = MiniMaxTextEncoder(
                config.model.text_encoder_path,
                device='cuda',
                cpu_offload=cpu_offload,
            )
            encoder.encode(
                'Global Metadata: benchmark.',
                '[Verse]\nbenchmark vocals',
                seed=0,
                duration_seconds=duration,
                should_stop=self.stop_event.is_set,
            )
            torch.cuda.synchronize()
            peak = _peak_used_gb()
            return round(peak, 3), None
        except InterruptedError:
            raise
        except torch.cuda.OutOfMemoryError:
            _reset_cuda()
            return None, 'CUDA OOM'
        except Exception as exc:
            _reset_cuda()
            return None, str(exc)
        finally:
            if encoder is not None:
                try:
                    encoder.close()
                except Exception:
                    pass
            _reset_cuda()

    def _recommend(
        self,
        *,
        best_dav: dict | None,
        target_fraction: float,
        budget_gb: float,
        total_gb: float,
        text_offload: bool | None,
        encoder_one_pass: bool,
    ) -> dict:
        settings: dict[str, Any] = {
            'preprocess.target_vram_fraction': round(float(target_fraction), 3),
            'train.batch_size': 1,
            'train.gradient_checkpointing': True,
        }
        if best_dav is None:
            settings['preprocess.dav_window_seconds'] = 1.0
            settings['preprocess.allow_cpu_overflow'] = True
            summary = f'No DAV window stayed under {budget_gb:.2f} GiB — applying safest fallback (1s + CPU overflow)'
            detail = 'Expect slow preprocess if windows spill to system RAM.'
        elif encoder_one_pass:
            settings['preprocess.dav_window_seconds'] = 0.0
            settings['preprocess.allow_cpu_overflow'] = False
            summary = f'One-pass DAV OK under {budget_gb:.2f} GiB (peak {best_dav["peak_gb"]:.2f})'
            detail = 'dav_window_seconds=0 (encoder path)'
        else:
            win = float(best_dav['dav_window_seconds'])
            settings['preprocess.dav_window_seconds'] = win
            settings['preprocess.allow_cpu_overflow'] = False
            summary = (
                f'Recommended DAV window {win:g}s · peak {best_dav["peak_gb"]:.2f} / '
                f'{budget_gb:.2f} GiB · ~{best_dav["seconds_per_audio_sec"]:.1f}s per audio-sec'
            )
            detail = 'Largest window that stayed under budget (CPU overflow OFF)'

        if text_offload is True:
            settings['model.low_vram'] = True
            detail = (detail + ' · Hybrid-LM needs CPU offload (low_vram ON)').strip(' ·')
        elif text_offload is False:
            settings['model.low_vram'] = False
        else:
            # Text not probed — keep conservative on small cards.
            settings['model.low_vram'] = total_gb <= 14.0

        return {
            'settings': settings,
            'summary': summary,
            'detail': detail,
            'budget_gb': round(budget_gb, 2),
            'total_vram_gb': round(total_gb, 2),
        }


BENCH = VRAMBenchRunner()


def apply_recommended_settings(config: JobConfig, recommended: dict) -> JobConfig:
    """Mutate and return job config from dotted recommended settings."""
    settings = (recommended or {}).get('settings') or {}
    for path, value in settings.items():
        parts = str(path).split('.')
        if len(parts) != 2:
            continue
        section, key = parts
        target = getattr(config, section, None)
        if target is None or not hasattr(target, key):
            continue
        setattr(target, key, value)
    return config
