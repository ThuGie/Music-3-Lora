"""FastAPI job dashboard for the Music 3 LoRA trainer."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from server.dataset_api import router as dataset_router

from pydantic import ValidationError

from trainer.config import JobConfig, load_job_config, save_job_config
from trainer.paths import (
    UI_DIR,
    job_json_path as _job_json_path,
    job_output_dir as _job_output_dir,
    load_settings,
    resolve_app_path,
    save_settings,
)
from trainer.install_comfy import install_comfy_artifacts
from trainer.models import ALL_MODEL_FILES, download_one, model_status
from trainer.runtime import RUNNER, _vram_stats

app = FastAPI(title='MiniMax Music 3 LoRA Trainer', version='1.5.2')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)
app.include_router(dataset_router)


def _check_token(x_ui_token: str | None):
    token = load_settings().get('ui_token') or ''
    if token and x_ui_token != token:
        raise HTTPException(401, 'Invalid UI token')


def job_json_path(name: str) -> Path:
    try:
        return _job_json_path(name)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err


def job_output_dir(name: str) -> Path:
    try:
        return _job_output_dir(name)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err


def _job_status(name: str) -> dict:
    path = job_json_path(name)
    if not path.exists():
        raise HTTPException(404, f'Unknown job {name}')
    config = json.loads(path.read_text(encoding='utf-8'))
    snap = RUNNER.snapshot()
    status = 'idle'
    step = 0
    loss = None
    elapsed = 0
    vram = 0
    vram_total = 0
    vram_pct = 0
    epoch = 0
    error = None
    phase = 'idle'
    message = ''
    detail = ''
    progress = 0.0
    current = 0
    total = 0
    steps_total = int((config.get('train') or {}).get('steps') or 0)
    eta_seconds = None
    next_phase = None
    next_eta_seconds = None
    warnings = []
    dataset_summary = None
    holdout_loss = None
    holdout_ma = None
    best_metric = ''
    lr = None
    step_seconds = None
    smoothed_loss = None
    best_loss = None
    best_step = None
    out = job_output_dir(name)
    best_meta_path = out / 'logs' / 'best.json'
    if best_meta_path.exists():
        try:
            meta = json.loads(best_meta_path.read_text(encoding='utf-8'))
            best_loss = meta.get('best_loss')
            best_step = meta.get('best_step')
        except Exception:
            pass
    if snap.get('name') == name:
        status = snap.get('status') or 'idle'
        step = snap.get('step') or 0
        loss = snap.get('loss')
        elapsed = snap.get('elapsed') or 0
        vram = snap.get('vram_gb') or 0
        vram_total = snap.get('vram_total_gb') or 0
        vram_pct = snap.get('vram_pct') or 0
        epoch = snap.get('epoch') or 0
        error = snap.get('error')
        phase = snap.get('phase') or status
        message = snap.get('message') or ''
        detail = snap.get('detail') or ''
        progress = snap.get('progress') or 0
        current = snap.get('current') or 0
        total = snap.get('total') or 0
        steps_total = snap.get('steps_total') or steps_total
        eta_seconds = snap.get('eta_seconds')
        next_phase = snap.get('next_phase')
        next_eta_seconds = snap.get('next_eta_seconds')
        warnings = snap.get('warnings') or []
        dataset_summary = snap.get('dataset_summary')
        holdout_loss = snap.get('holdout_loss')
        holdout_ma = snap.get('holdout_ma')
        best_metric = snap.get('best_metric') or ''
        lr = snap.get('lr')
        step_seconds = snap.get('step_seconds')
        smoothed_loss = snap.get('smoothed_loss')
        if snap.get('best_loss') is not None:
            best_loss = snap.get('best_loss')
        if snap.get('best_step') is not None:
            best_step = snap.get('best_step')
    else:
        if (out / 'lora' / f'music3_voice_{name}_best.safetensors').exists():
            status = 'done'
            phase = 'done'
            message = 'Best LoRA on disk'
            progress = 100.0
        elif (out / 'lora' / f'music3_voice_{name}.safetensors').exists():
            status = 'done'
            phase = 'done'
            message = 'Latest LoRA on disk'
            progress = 100.0
        metrics = out / 'logs' / 'metrics.jsonl'
        if metrics.exists():
            lines = [ln for ln in metrics.read_text(encoding='utf-8').splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                step = last.get('step', 0)
                loss = last.get('loss')
                elapsed = last.get('elapsed', 0)
                epoch = last.get('epoch', 0)
                lr = last.get('lr')
                step_seconds = last.get('step_seconds')
                smoothed_loss = last.get('smoothed_loss')
                holdout_loss = last.get('holdout_loss')
                holdout_ma = last.get('holdout_ma')
                best_metric = last.get('best_metric') or ''
                if last.get('best_loss') is not None:
                    best_loss = last.get('best_loss')
                if last.get('best_step') is not None:
                    best_step = last.get('best_step')
                if steps_total:
                    progress = 100.0 * step / steps_total
    if not vram_total:
        stats = _vram_stats()
        vram = vram or stats['vram_gb']
        vram_total = stats['vram_total_gb']
        vram_pct = stats['vram_pct'] if not vram else (
            100.0 * float(vram) / float(vram_total) if vram_total else 0.0
        )
    return {
        'name': name,
        'status': status,
        'phase': phase,
        'message': message,
        'detail': detail,
        'progress': progress,
        'current': current,
        'total': total,
        'step': step,
        'steps_total': steps_total,
        'loss': loss,
        'elapsed': elapsed,
        'vram_gb': vram,
        'vram_total_gb': vram_total,
        'vram_pct': vram_pct,
        'epoch': epoch,
        'eta_seconds': eta_seconds,
        'next_phase': next_phase,
        'next_eta_seconds': next_eta_seconds,
        'warnings': warnings,
        'dataset_summary': dataset_summary,
        'holdout_loss': holdout_loss,
        'holdout_ma': holdout_ma,
        'best_metric': best_metric,
        'action': snap.get('action') if snap.get('name') == name else '',
        'microbatch': snap.get('microbatch') if snap.get('name') == name else '',
        'window': snap.get('window') if snap.get('name') == name else '',
        'sigma': snap.get('sigma') if snap.get('name') == name else None,
        'latent_frames': snap.get('latent_frames') if snap.get('name') == name else None,
        'lr': lr,
        'step_seconds': step_seconds,
        'smoothed_loss': smoothed_loss,
        'best_loss': best_loss,
        'best_step': best_step,
        'best_path': (
            str(out / 'lora' / f'music3_voice_{name}_best.safetensors')
            if (out / 'lora' / f'music3_voice_{name}_best.safetensors').exists()
            else None
        ),
        'lora_dir': str(out / 'lora'),
        'sample_pending': bool(snap.get('sample_pending')) if snap.get('name') == name else False,
        'error': error,
        'config': config,
    }


@app.middleware('http')
async def token_middleware(request: Request, call_next):
    if request.url.path.startswith('/api/'):
        token = load_settings().get('ui_token') or ''
        if token and request.headers.get('x-ui-token') != token:
            return JSONResponse({'detail': 'Invalid UI token'}, status_code=401)
    return await call_next(request)


@app.get('/api/settings')
def get_settings():
    return load_settings()


@app.put('/api/settings')
def put_settings(payload: dict):
    current = load_settings()
    current.update(payload)
    save_settings(current)
    return current


@app.get('/api/models')
def get_models():
    """Return required/optional checkpoint status without downloading anything."""
    return model_status()


@app.post('/api/models/download')
def download_models(payload: dict | None = None):
    """Download explicitly selected checkpoints after the UI confirmation."""
    if RUNNER.is_busy():
        raise HTTPException(409, 'Stop the active job before downloading or changing model files.')
    requested = (payload or {}).get('keys') or ['dit', 'text_encoder', 'vae']
    if isinstance(requested, str):
        requested = [requested]
    keys = [str(key) for key in requested]
    unknown = [key for key in keys if key not in ALL_MODEL_FILES]
    if unknown:
        raise HTTPException(400, f'Unknown model key(s): {", ".join(unknown)}')
    downloaded = []
    try:
        for key in keys:
            downloaded.append(str(download_one(key)))
    except Exception as err:
        raise HTTPException(502, str(err)) from err
    return {'downloaded': downloaded, **model_status()}


@app.get('/api/jobs')
def list_jobs():
    settings = load_settings()
    folder = resolve_app_path(settings.get('jobs_dir'), default='./jobs')
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for path in sorted(folder.glob('*.json')):
        try:
            jobs.append(_job_status(path.stem))
        except Exception:
            continue
    return {'jobs': jobs, 'runner': RUNNER.snapshot()}


@app.post('/api/jobs')
def create_job(payload: dict):
    try:
        config = JobConfig.model_validate(payload).apply_settings_defaults(load_settings())
    except (ValidationError, ValueError) as err:
        raise HTTPException(400, str(err)) from err
    path = job_json_path(config.job.name)
    if path.exists():
        raise HTTPException(409, f'Job {config.job.name} already exists')
    save_job_config(config, path)
    return _job_status(config.job.name)


@app.get('/api/jobs/{name}')
def get_job(name: str):
    return _job_status(name)


@app.put('/api/jobs/{name}')
def update_job(name: str, payload: dict):
    try:
        config = JobConfig.model_validate(payload).apply_settings_defaults(load_settings())
    except (ValidationError, ValueError) as err:
        raise HTTPException(400, str(err)) from err
    config.job.name = name
    save_job_config(config, job_json_path(name))
    return _job_status(name)


@app.delete('/api/jobs/{name}')
def delete_job(name: str):
    snap = RUNNER.snapshot()
    if snap.get('name') == name and snap.get('status') in {'queued', 'preprocessing', 'training', 'sampling'}:
        raise HTTPException(400, 'Stop the job before deleting it')
    path = job_json_path(name)
    if path.exists():
        path.unlink()
    out = job_output_dir(name)
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    return {'ok': True}


@app.post('/api/jobs/{name}/clone')
def clone_job(name: str, payload: dict | None = None):
    src = job_json_path(name)
    if not src.exists():
        raise HTTPException(404, f'Unknown job {name}')
    data = json.loads(src.read_text(encoding='utf-8'))
    new_name = (payload or {}).get('name') or f'{name}_copy'
    data.setdefault('job', {})['name'] = new_name
    dest = job_json_path(new_name)
    if dest.exists():
        raise HTTPException(409, f'Job {new_name} already exists')
    dest.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return _job_status(new_name)


@app.post('/api/jobs/{name}/start')
def start_job(name: str):
    config = load_job_config(job_json_path(name)).apply_settings_defaults(load_settings())
    try:
        RUNNER.start(config)
    except RuntimeError as err:
        raise HTTPException(409, str(err)) from err
    return RUNNER.snapshot()


@app.post('/api/jobs/{name}/stop')
def stop_job(name: str):
    from trainer.vram_bench import BENCH

    snap = RUNNER.snapshot()
    bench = BENCH.snapshot()
    stopped_any = False
    if snap.get('name') == name and snap.get('status') in {
        'queued', 'preprocessing', 'training', 'sampling', 'stopping',
    }:
        RUNNER.stop()
        stopped_any = True
    if bench.get('name') == name and bench.get('status') in {'running', 'stopping'}:
        BENCH.stop()
        stopped_any = True
    if not stopped_any:
        raise HTTPException(400, 'That job is not running (train or benchmark)')
    return {
        'ok': True,
        'runner': RUNNER.snapshot(),
        'benchmark': BENCH.snapshot(),
    }


@app.post('/api/jobs/{name}/sample')
def force_sample(name: str):
    snap = RUNNER.snapshot()
    if snap.get('name') != name:
        raise HTTPException(400, 'That job is not the active run')
    try:
        RUNNER.request_sample()
    except RuntimeError as err:
        raise HTTPException(400, str(err)) from err
    return RUNNER.snapshot()


@app.post('/api/jobs/{name}/reveal-best')
def reveal_best(name: str):
    """Open Explorer on the best LoRA file (or lora/ folder)."""
    import os
    import subprocess

    out = job_output_dir(name)
    lora_dir = out / 'lora'
    best = lora_dir / f'music3_voice_{name}_best.safetensors'
    latest = lora_dir / f'music3_voice_{name}.safetensors'
    if best.exists():
        target = best
    elif latest.exists():
        target = latest
    else:
        target = lora_dir
    lora_dir.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        if target.is_file():
            subprocess.Popen(['explorer', f'/select,{target}'])
        else:
            os.startfile(target)  # noqa: S606
    else:
        folder = target if target.is_dir() else target.parent
        subprocess.Popen(['xdg-open', str(folder)])
    return {'ok': True, 'path': str(target)}


@app.get('/api/jobs/{name}/logs')
def job_logs(name: str, tail: int = 200):
    path = job_output_dir(name) / 'logs' / 'train.log'
    if not path.exists():
        return {'text': ''}
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    return {'text': '\n'.join(lines[-tail:])}


@app.get('/api/jobs/{name}/metrics')
def job_metrics(name: str):
    path = job_output_dir(name) / 'logs' / 'metrics.jsonl'
    points = []
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                points.append(json.loads(line))
    return {'points': points}


@app.get('/api/jobs/{name}/samples')
def job_samples(name: str):
    import re
    root = job_output_dir(name) / 'samples'
    files = []
    step_re = re.compile(r'(?:^|/)step_(\d+)(?:/|$)', re.I)
    if root.exists():
        for wav in sorted(root.rglob('*.wav'), key=lambda p: p.stat().st_mtime, reverse=True):
            rel = str(wav.relative_to(root)).replace('\\', '/')
            step = None
            match = step_re.search(rel.replace('\\', '/'))
            if match:
                step = int(match.group(1))
            prompt = wav.stem
            files.append({
                'name': wav.name,
                'rel': rel,
                'step': step,
                'prompt': prompt,
                'mtime': wav.stat().st_mtime,
            })
    return {'files': files}


@app.get('/api/jobs/{name}/samples/{rel:path}')
def job_sample_file(name: str, rel: str):
    path = (job_output_dir(name) / 'samples' / rel).resolve()
    root = (job_output_dir(name) / 'samples').resolve()
    if root not in path.parents and path != root:
        raise HTTPException(400, 'Invalid path')
    if not path.exists():
        raise HTTPException(404, 'Sample not found')
    return FileResponse(path, media_type='audio/wav')


@app.post('/api/jobs/{name}/vram-bench/start')
def start_vram_bench(name: str, payload: dict | None = None):
    from trainer.vram_bench import BENCH

    payload = payload or {}
    config = load_job_config(job_json_path(name)).apply_settings_defaults(load_settings())
    try:
        BENCH.start(
            config,
            max_vram_fraction=float(payload.get('max_vram_fraction') or 0.75),
            max_vram_gb=payload.get('max_vram_gb'),
            probe_text=bool(payload.get('probe_text', True)),
            probe_audio_seconds=float(payload.get('probe_audio_seconds') or 6.0),
            dav_invert_steps=payload.get('dav_invert_steps'),
        )
    except RuntimeError as err:
        raise HTTPException(409, str(err)) from err
    return BENCH.snapshot()


@app.get('/api/jobs/{name}/vram-bench')
def get_vram_bench(name: str):
    from trainer.vram_bench import BENCH

    snap = BENCH.snapshot()
    if snap.get('name') not in {None, name} and snap.get('status') in {'running', 'stopping'}:
        # Another job's bench is active — still return it so UI can warn.
        return snap
    if snap.get('name') is None or snap.get('name') == name:
        return snap
    return {
        'status': 'idle',
        'name': name,
        'message': '',
        'trials': [],
        'recommended': None,
        'log': [],
    }


@app.post('/api/jobs/{name}/vram-bench/stop')
def stop_vram_bench(name: str):
    from trainer.vram_bench import BENCH

    snap = BENCH.snapshot()
    if snap.get('name') != name:
        raise HTTPException(400, 'That VRAM benchmark is not running')
    BENCH.stop()
    return BENCH.snapshot()


@app.post('/api/jobs/{name}/vram-bench/apply')
def apply_vram_bench(name: str):
    from trainer.vram_bench import BENCH, apply_recommended_settings

    snap = BENCH.snapshot()
    if snap.get('name') != name:
        raise HTTPException(400, 'No benchmark results for this job')
    recommended = snap.get('recommended')
    if not recommended or not recommended.get('settings'):
        raise HTTPException(400, 'Benchmark has no recommended settings yet — wait until it finishes')
    if snap.get('status') not in {'done', 'stopped'}:
        # Allow apply only after a finished successful run.
        if snap.get('status') != 'done':
            raise HTTPException(400, 'Wait until the benchmark finishes before applying')
    config = load_job_config(job_json_path(name)).apply_settings_defaults(load_settings())
    apply_recommended_settings(config, recommended)
    save_job_config(config, job_json_path(name))
    return {
        'ok': True,
        'applied': recommended['settings'],
        'summary': recommended.get('summary'),
        'job': _job_status(name),
    }


@app.get('/api/docs')
def field_docs():
    from server.docs import DOCS
    return DOCS


@app.get('/api/example')
def example_job():
    return JobConfig().apply_settings_defaults(load_settings()).model_dump()


def install_static():
    if UI_DIR.exists():
        app.mount('/', StaticFiles(directory=str(UI_DIR), html=True), name='ui')


install_static()


def main():
    import uvicorn
    from trainer.paths import ensure_dirs
    # Avoid Windows cp1252 UnicodeEncodeError on console logs (sigma, middot, Delta, titles).
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    ensure_dirs()
    settings = load_settings()
    for note in install_comfy_artifacts():
        print(note)
    port = int(settings.get('ui_port', 8676))
    print(f'MiniMax Music 3 LoRA trainer  http://127.0.0.1:{port}')
    uvicorn.run('server.app:app', host='127.0.0.1', port=port, reload=False)


if __name__ == '__main__':
    main()
