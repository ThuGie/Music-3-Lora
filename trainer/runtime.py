"""Job runner: preprocess then train, with live status and cooperative stop."""

from __future__ import annotations

import sys
import threading
import time
import traceback
from pathlib import Path

from trainer.config import JobConfig, save_job_config
from trainer.cuda_gc import empty_cuda
from trainer.paths import job_json_path, job_output_dir, load_settings, public_path, resolve_app_path
from trainer.preprocess import preprocess
from trainer.train import train


ACTIVE = {'queued', 'preprocessing', 'training', 'sampling', 'stopping'}


def _vram_stats() -> dict[str, float]:
    """GPU memory used / total as nvidia-smi / Task Manager see it."""
    empty = {'vram_gb': 0.0, 'vram_total_gb': 0.0, 'vram_pct': 0.0}
    try:
        import torch
        if not torch.cuda.is_available():
            return empty
        free, total = torch.cuda.mem_get_info()
        used = max(0, total - free)
        reserved = torch.cuda.memory_reserved()
        used = max(used, reserved)
        total_f = float(total)
        used_f = float(used)
        return {
            'vram_gb': used_f / (1024 ** 3),
            'vram_total_gb': total_f / (1024 ** 3),
            'vram_pct': (100.0 * used_f / total_f) if total_f > 0 else 0.0,
        }
    except Exception:
        return empty


def _vram_gb() -> float:
    return float(_vram_stats()['vram_gb'])


class JobRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.sample_event = threading.Event()
        self.state = {
            'name': None,
            'status': 'idle',
            'phase': 'idle',
            'message': '',
            'detail': '',
            'progress': 0.0,
            'current': 0,
            'total': 0,
            'step': 0,
            'steps_total': 0,
            'loss': None,
            'elapsed': 0.0,
            'vram_gb': 0.0,
            'vram_total_gb': 0.0,
            'vram_pct': 0.0,
            'epoch': 0.0,
            'error': None,
            'started_at': None,
            'eta_seconds': None,
            'next_phase': None,
            'next_eta_seconds': None,
            'action': '',
            'microbatch': '',
            'window': '',
            'sigma': None,
            'latent_frames': None,
            'lr': None,
            'step_seconds': None,
            'smoothed_loss': None,
            'best_loss': None,
            'best_step': None,
            'holdout_loss': None,
            'holdout_ma': None,
            'best_metric': '',
            'warnings': [],
            'dataset_summary': None,
            'sample_pending': False,
        }

    def is_busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def log_path(self, name: str) -> Path:
        path = job_output_dir(name) / 'logs' / 'train.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _log(self, name: str, message: str) -> None:
        line = f'[{time.strftime("%H:%M:%S")}] {message}'
        # Windows consoles often use cp1252; print/flush can raise OSError 22
        # (Invalid argument) as well as UnicodeEncodeError — never let that kill the job.
        try:
            print(line, flush=True)
        except (UnicodeEncodeError, OSError, ValueError):
            enc = getattr(sys.stdout, 'encoding', None) or 'utf-8'
            try:
                sys.stdout.buffer.write((line + '\n').encode(enc, errors='replace'))
                sys.stdout.flush()
            except Exception:
                try:
                    safe = line.encode(enc, errors='replace').decode(enc, errors='replace')
                    print(safe, flush=True)
                except Exception:
                    pass
        try:
            with self.log_path(name).open('a', encoding='utf-8') as handle:
                handle.write(line + '\n')
        except OSError:
            pass

    def _set_progress(self, **kwargs) -> None:
        with self.lock:
            self.state.update(kwargs)
            if self.state.get('started_at'):
                self.state['elapsed'] = time.time() - self.state['started_at']
            self.state.update(_vram_stats())

    def start(self, config: JobConfig) -> None:
        from trainer.vram_bench import BENCH

        empty_cuda()
        with self.lock:
            if self.is_busy():
                raise RuntimeError(f'Job {self.state["name"]} is already running')
            if BENCH.is_busy():
                raise RuntimeError('Stop the VRAM benchmark before starting a job')
            self.stop_event.clear()
            self.sample_event.clear()
            name = config.job.name
            out = job_output_dir(name)
            out.mkdir(parents=True, exist_ok=True)
            config.job.output_path = public_path(out)
            if config.dataset.folder:
                config.dataset.folder = public_path(config.dataset.folder)
            save_job_config(config, job_json_path(name))
            self.state.update({
                'name': name,
                'status': 'queued',
                'phase': 'queued',
                'message': 'Starting…',
                'detail': '',
                'progress': 0.0,
                'current': 0,
                'total': 0,
                'step': 0,
                'steps_total': config.train.steps,
                'loss': None,
                'elapsed': 0.0,
                'vram_gb': 0.0,
                'vram_total_gb': 0.0,
                'vram_pct': 0.0,
                'epoch': 0.0,
                'error': None,
                'started_at': time.time(),
                'eta_seconds': None,
                'next_phase': None,
                'next_eta_seconds': None,
                'action': '',
                'microbatch': '',
                'window': '',
                'sigma': None,
                'latent_frames': None,
                'lr': None,
                'step_seconds': None,
                'smoothed_loss': None,
                'best_loss': None,
                'best_step': None,
                'holdout_loss': None,
                'holdout_ma': None,
                'best_metric': '',
                'warnings': [],
                'dataset_summary': None,
                'sample_pending': False,
            })
            self.thread = threading.Thread(target=self._run, args=(config,), daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            if self.state['status'] in {'queued', 'preprocessing', 'training', 'sampling', 'stopping'}:
                self.state['status'] = 'stopping'
                self.state['message'] = 'Stopping…'
                self.state['detail'] = 'Waiting for the current window/frame to finish…'

    def request_sample(self) -> None:
        with self.lock:
            if not self.is_busy():
                raise RuntimeError('No job is running')
            if self.state.get('status') not in {'training', 'sampling'}:
                raise RuntimeError('Force sample is only available while training')
            self.sample_event.set()
            self.state['sample_pending'] = True
            self.state['detail'] = 'Force sample queued — runs after the current step finishes'

    def consume_sample_request(self) -> bool:
        if not self.sample_event.is_set():
            return False
        self.sample_event.clear()
        with self.lock:
            self.state['sample_pending'] = False
        return True

    def _run(self, config: JobConfig) -> None:
        name = config.job.name
        config.job.output_path = str(resolve_app_path(config.job.output_path or job_output_dir(name)))
        if config.dataset.folder:
            config.dataset.folder = str(resolve_app_path(config.dataset.folder))
        train_started = None
        step_times: list[float] = []
        last_sample_seconds = 0.0

        def log(message: str):
            self._log(name, message)

        def _remaining_samples(after_step: int, total: int) -> int:
            if config.sample.disable:
                return 0
            every = max(1, int(config.sample.every_n_steps or 1))
            count = 0
            for upcoming in range(after_step + 1, total + 1):
                if upcoming == 1:
                    if getattr(config.sample, 'sample_first', False):
                        count += 1
                    continue
                if upcoming % every == 0:
                    count += 1
            return count

        def on_progress(payload: dict):
            # Do not clobber a cooperative stop with the next progress tick.
            if self.stop_event.is_set():
                with self.lock:
                    self.state['status'] = 'stopping'
                    self.state['message'] = payload.get('message') or 'Stopping…'
                    if payload.get('detail'):
                        self.state['detail'] = payload['detail']
                    if payload.get('progress') is not None:
                        self.state['progress'] = float(payload.get('progress') or 0)
                    self.state.update(_vram_stats())
                    if self.state.get('started_at'):
                        self.state['elapsed'] = time.time() - self.state['started_at']
                return
            phase = payload.get('phase', 'preprocessing')
            status = 'training' if phase == 'training' else 'preprocessing'
            if phase == 'sampling':
                status = 'sampling'
            update = {
                'status': status,
                'phase': phase,
                'message': payload.get('message', ''),
                'detail': payload.get('detail', ''),
                'progress': float(payload.get('progress') or 0),
                'current': int(payload.get('current') or 0),
                'total': int(payload.get('total') or 0),
                'eta_seconds': payload.get('eta_seconds'),
                'next_phase': payload.get('next_phase'),
                'next_eta_seconds': payload.get('next_eta_seconds'),
            }
            if 'step' in payload:
                update['step'] = payload['step']
            if 'loss' in payload:
                update['loss'] = payload['loss']
            if 'epoch' in payload:
                update['epoch'] = payload['epoch']
            if 'steps_total' in payload:
                update['steps_total'] = payload['steps_total']
            for key in (
                'action', 'microbatch', 'window', 'sigma', 'latent_frames',
                'lr', 'step_seconds', 'smoothed_loss', 'best_loss', 'best_step',
                'holdout_loss', 'holdout_ma', 'best_metric', 'warnings', 'dataset_summary',
            ):
                if key in payload:
                    update[key] = payload[key]
            self._set_progress(**update)

        def on_metrics(metrics: dict):
            nonlocal last_sample_seconds
            steps = config.train.steps or 1
            step = int(metrics.get('step') or 0)
            step_seconds = metrics.get('step_seconds')
            if step_seconds:
                step_times.append(float(step_seconds))
                del step_times[:-20]
            sample_seconds = metrics.get('sample_seconds')
            if sample_seconds:
                last_sample_seconds = float(sample_seconds)
            train_eta = None
            if step > 0 and step_times:
                rate = sum(step_times) / len(step_times)
                remaining = max(0, steps - step)
                train_eta = rate * remaining
                extra_samples = _remaining_samples(step, steps)
                if extra_samples and last_sample_seconds:
                    train_eta += last_sample_seconds * extra_samples
            secs = metrics.get('step_seconds')
            pace = f'{secs:.0f}s/step' if secs else ''
            best_bit = ''
            if metrics.get('best_step'):
                best_bit = f"  · best@{metrics.get('best_step')}={float(metrics.get('best_loss')):.5f}"
            ma_bit = ''
            if metrics.get('smoothed_loss') is not None:
                ma_bit = f"  · MA={float(metrics.get('smoothed_loss')):.5f}"
            if metrics.get('is_best'):
                settings = load_settings()
                if settings.get('notify_on_best', True):
                    from trainer.notify import notify_async
                    notify_async(
                        settings.get('notify_webhook_url') or '',
                        f'New best LoRA for **{name}** @ step {step} '
                        f'(loss {float(metrics.get("best_loss") or 0):.5f})',
                    )
            on_progress({
                'phase': 'training',
                'message': f'Training step {step}/{steps}',
                'detail': (
                    f"loss={metrics.get('loss')}"
                    + (f'  · {pace}' if pace else '')
                    + ma_bit
                    + best_bit
                    + ('  · NEW BEST' if metrics.get('is_best') else '')
                ),
                'progress': 100.0 * step / steps,
                'current': step,
                'total': steps,
                'step': step,
                'steps_total': steps,
                'loss': metrics.get('loss'),
                'epoch': metrics.get('epoch', 0),
                'eta_seconds': train_eta,
                'next_phase': None,
                'next_eta_seconds': None,
                'action': 'step',
                'microbatch': f"{config.train.gradient_accumulation}/{config.train.gradient_accumulation}",
                'window': '',
                'sigma': None,
                'latent_frames': None,
                'lr': metrics.get('lr'),
                'step_seconds': metrics.get('step_seconds'),
                'smoothed_loss': metrics.get('smoothed_loss'),
                'best_loss': metrics.get('best_loss'),
                'best_step': metrics.get('best_step'),
                'holdout_loss': metrics.get('holdout_loss'),
                'holdout_ma': metrics.get('holdout_ma'),
                'best_metric': metrics.get('best_metric'),
            })

        try:
            self._set_progress(
                status='preprocessing',
                phase='preprocess',
                message='Preprocess starting…',
                progress=0.0,
            )
            log(f'Preprocess {name}')
            log(
                'Flow: encode each song once into DAV latents + text cond cache, '
                'then train reuses that cache every step (does not reload MP3s each step).'
            )
            if config.train.force_preprocess:
                log('force_preprocess=true — rebuilding full cache (DAV + text).')
            elif config.train.force_dav:
                log('force_dav=true — rebuilding DAV latents; keeping text cache when complete.')
            elif config.train.skip_preprocess_if_cached:
                log('skip_preprocess_if_cached=true — will reuse fresh cache when possible.')
            preprocess(
                config,
                log=log,
                should_stop=self.stop_event.is_set,
                on_progress=on_progress,
            )
            # One-shot flags: clear so a later Start does not rebuild again.
            if config.train.force_preprocess or config.train.force_dav:
                config.train.force_preprocess = False
                config.train.force_dav = False
                try:
                    save_job_config(config, job_json_path(name))
                    log('Cleared force_preprocess / force_dav after preprocess.')
                except Exception as err:
                    log(f'Could not clear one-shot preprocess flags on disk: {err}')
            if self.stop_event.is_set():
                self._set_progress(status='stopped', phase='stopped', message='Stopped during preprocess.')
                log('Stopped during preprocess.')
                return
            empty_cuda()
            train_started = time.time()
            self._set_progress(
                status='training',
                phase='training',
                message='Starting training…',
                progress=0.0,
                detail='Using cached latents from preprocess',
                eta_seconds=None,
                next_phase=None,
                next_eta_seconds=None,
            )
            log(f'Train {name}')
            train(
                config,
                log=log,
                on_metrics=on_metrics,
                on_progress=on_progress,
                should_stop=self.stop_event.is_set,
                should_force_sample=self.consume_sample_request,
            )
            done = 'stopped' if self.stop_event.is_set() else 'done'
            self._set_progress(
                status=done,
                phase=done,
                message='Stopped.' if self.stop_event.is_set() else 'Job finished.',
                progress=100.0 if done == 'done' else self.state.get('progress', 0),
            )
            log('Job finished.' if done == 'done' else 'Stopped.')
            if done == 'done':
                settings = load_settings()
                if settings.get('notify_on_done', True):
                    from trainer.notify import notify_async
                    best = self.state.get('best_step')
                    best_loss = self.state.get('best_loss')
                    tip = f' Best @ {best} ({best_loss:.5f}).' if best and best_loss is not None else ''
                    notify_async(
                        settings.get('notify_webhook_url') or '',
                        f'Job **{name}** finished.{tip}',
                    )
        except InterruptedError:
            self._set_progress(status='stopped', phase='stopped', message='Stopped.')
            log('Stopped.')
        except Exception as err:
            self._set_progress(status='error', phase='error', message=str(err), error=str(err))
            log(traceback.format_exc())
            log(f'ERROR: {err}')
            settings = load_settings()
            from trainer.notify import notify_async
            notify_async(
                settings.get('notify_webhook_url') or '',
                f'Job **{name}** failed: {err}',
            )
            try:
                err.__traceback__ = None
            except Exception:
                pass
        finally:
            empty_cuda()

    def snapshot(self) -> dict:
        with self.lock:
            snap = dict(self.state)
        if snap.get('started_at') and snap.get('status') in ACTIVE:
            snap['elapsed'] = time.time() - snap['started_at']
            snap.update(_vram_stats())
        elif not snap.get('vram_total_gb'):
            snap.update(_vram_stats())
        return snap


RUNNER = JobRunner()
