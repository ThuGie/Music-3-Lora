"""PEFT-style flow-matching LoRA trainer for minimax_music3_dit_fp16."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from trainer.config import JobConfig
from trainer.dataset_quality import group_holdout_indices
from trainer.dav import load_dav
from trainer.dit_load import load_dit
from trainer.flow import flow_target, noisy_latent, process_timestep, sample_sigma
from trainer.keys import latent_length, seconds_to_latent_frames
from trainer.lora import export_comfy_lora, inject_lora, load_lora_into_model, lora_parameters
from trainer.paths import load_settings
from trainer.resume import (
    LoRAEMA,
    apply_lora_and_optimizer,
    resolve_resume,
    save_train_state,
    state_path,
)
from trainer.cuda_gc import empty_cuda
from trainer.sample import generate_samples


COVERAGE_BINS = 16


def _random_crop_pair(
    latent: torch.Tensor,
    cond: torch.Tensor,
    max_latent_frames: int,
    *,
    coverage_key: str | None = None,
    coverage: dict | None = None,
    use_coverage: bool = False,
):
    """Crop latent (B,C,L) + cond (B,T,D) to an aligned random segment."""
    if max_latent_frames <= 0:
        return latent, cond
    lat_len = int(latent.shape[-1])
    cond_len = int(cond.shape[1])
    # Stale caches may have a shorter cond (crop-capped text on a longer DAV tile).
    # Clamp to the prefix those conds actually cover; full-chunk text skips this.
    cond_lat = int(latent_length(cond_len))
    if cond_lat > 0:
        lat_len = min(lat_len, cond_lat)
        latent = latent[..., :lat_len]
    if lat_len <= max_latent_frames:
        return latent, cond
    max_start = lat_len - max_latent_frames
    if use_coverage and coverage is not None and coverage_key is not None:
        hist = coverage.setdefault(coverage_key, [0] * COVERAGE_BINS)
        # Prefer bins with lowest sample counts.
        weights = [1.0 / (1.0 + float(c)) for c in hist]
        total = sum(weights)
        pick = random.random() * total
        acc = 0.0
        bin_i = 0
        for i, w in enumerate(weights):
            acc += w
            if pick <= acc:
                bin_i = i
                break
        bin_w = max(1, (max_start + 1) // COVERAGE_BINS)
        lo = bin_i * bin_w
        hi = min(max_start, lo + bin_w - 1) if bin_i < COVERAGE_BINS - 1 else max_start
        start = random.randint(lo, max(lo, hi))
        hist[min(bin_i, COVERAGE_BINS - 1)] += 1
    else:
        start = random.randint(0, max_start)
    end = start + max_latent_frames
    cond_len = int(cond.shape[1])
    c0 = int(start * cond_len / lat_len)
    c1 = min(cond_len, max(int(math.ceil(end * cond_len / lat_len)), c0 + 1))
    return latent[..., start:end], cond[:, c0:c1]


class CachedChunks(Dataset):
    def __init__(self, manifest_path: Path):
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.records = self.manifest['records']

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        latent = torch.load(record['latent'], map_location='cpu', weights_only=True)
        cond = torch.load(record['cond'], map_location='cpu', weights_only=True)
        if cond.ndim == 2:
            cond = cond.unsqueeze(0)
        if latent.ndim == 2:
            latent = latent.unsqueeze(0)
        return {
            'index': int(record.get('index', index)),
            'latent': latent.squeeze(0),
            'cond': cond.squeeze(0) if cond.shape[0] == 1 else cond,
        }


def _dtype(name: str):
    return {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[name]


def _optimizer(name: str, params, lr: float, weight_decay: float):
    if name == 'adamw8bit':
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == 'adafactor':
        try:
            from transformers.optimization import Adafactor
            return Adafactor(params, lr=lr, weight_decay=weight_decay, scale_parameter=False, relative_step=False)
        except Exception:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _lr_at(step: int, total: int, base: float, scheduler: str, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    if scheduler == 'cosine':
        return base * 0.5 * (1 + math.cos(math.pi * progress))
    if scheduler == 'linear':
        return base * (1 - progress)
    return base


def _copy_to_comfy(src: Path, job_name: str, *, suffix: str = '') -> Path | None:
    settings = load_settings()
    dest_dir = Path(settings.get('lora_copy_dir', ''))
    if not dest_dir:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    tag = f'_{suffix}' if suffix else ''
    dest = dest_dir / f'music3_voice_{job_name}{tag}.safetensors'
    dest.write_bytes(src.read_bytes())
    return dest


def _recommended_lora(last_path: Path, best_path: Path, keep_best: bool) -> Path:
    """Choose the file that should receive the canonical ComfyUI filename."""
    if keep_best and best_path.exists():
        return best_path
    return last_path


def _write_best_meta(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def _load_best_meta(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def train(config: JobConfig, log=print, on_metrics=None, on_progress=None, should_stop=lambda: False, should_force_sample=lambda: False) -> Path:
    if not config.train.cache_text_embeddings:
        raise ValueError(
            'cache_text_embeddings must stay on. The DiT cannot share VRAM with Hybrid-LM; '
            'train from the text cache built during preprocess.'
        )
    cache = Path(config.job.output_path) / 'cache'
    manifest_path = cache / 'manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError('Preprocess cache missing. Run preprocess first.')

    dataset = CachedChunks(manifest_path)
    if len(dataset) == 0:
        raise RuntimeError('Empty cache')

    steps_per_epoch = math.ceil(len(dataset) / max(1, config.train.batch_size * config.train.gradient_accumulation))
    if config.train.epochs and not config.train.steps:
        config.train.steps = int(config.train.epochs * max(1, steps_per_epoch))

    device = config.job.device if torch.cuda.is_available() and config.job.device == 'cuda' else 'cpu'
    dtype = _dtype(config.train.dtype)
    if device == 'cuda' and getattr(config.train, 'allow_tf32', True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
        log('TF32 + cudnn.benchmark enabled')

    torch.manual_seed(config.train.seed)
    random.seed(config.train.seed)

    log(f'Loading DiT {config.model.dit_path}')
    model = load_dit(config.model.dit_path, device=device, dtype=dtype)
    model.gradient_checkpointing = config.train.gradient_checkpointing or config.model.low_vram
    crop_seconds = float(config.train.train_crop_seconds or 0.0)
    max_crop_latents = seconds_to_latent_frames(crop_seconds) if crop_seconds > 0 else 0
    use_coverage = bool(getattr(config.train, 'crop_coverage', True) and max_crop_latents)
    if max_crop_latents:
        log(
            f'Train crop {crop_seconds:g}s (~{max_crop_latents} latent frames)'
            + (' with coverage sampling' if use_coverage else '')
        )
    if model.gradient_checkpointing:
        log('Gradient checkpointing ON (slower, less VRAM)')
    else:
        log('Gradient checkpointing OFF (faster; uses more VRAM)')
    injected = inject_lora(
        model,
        rank=config.network.linear_rank,
        alpha=float(config.network.linear_alpha or config.network.linear_rank),
        dropout=config.network.dropout,
        targets=config.network.target_modules,
        only_if_contains=config.network.only_if_contains,
        ignore_if_contains=config.network.ignore_if_contains,
    )
    log(f'LoRA on {len(injected)} modules: {injected[:8]}...')
    model.to(device=device, dtype=dtype)

    lora_dir = Path(config.job.output_path) / 'lora'
    lora_dir.mkdir(parents=True, exist_ok=True)
    resume_lora, start_step, resume_state = resolve_resume(config, lora_dir, log=log)

    for param in model.parameters():
        param.requires_grad = False
    for param in lora_parameters(model):
        param.requires_grad = True
    model.train()

    opt = _optimizer(config.train.optimizer, lora_parameters(model), config.train.learning_rate, config.train.weight_decay)
    apply_lora_and_optimizer(model, opt, resume_lora, resume_state, log=log)

    ema_decay = float(getattr(config.train, 'ema_decay', 0.0) or 0.0)
    ema = LoRAEMA(model, ema_decay)
    if resume_state:
        ema.restore_from(resume_state.get('ema_shadow'))
    if ema_decay > 0:
        log(f'LoRA EMA decay={ema_decay}')

    coverage: dict = {}
    if resume_state and isinstance(resume_state.get('coverage'), dict):
        coverage = {str(k): list(v) for k, v in resume_state['coverage'].items()}
    def collate(items):
        max_lat = max(item['latent'].shape[-1] for item in items)
        max_cond = max(item['cond'].shape[0] for item in items)
        latents = []
        conds = []
        indices = []
        for item in items:
            latent = item['latent']
            cond = item['cond']
            if latent.shape[-1] < max_lat:
                latent = torch.nn.functional.pad(latent, (0, max_lat - latent.shape[-1]))
            if cond.shape[0] < max_cond:
                cond = torch.nn.functional.pad(cond, (0, 0, 0, max_cond - cond.shape[0]))
            latents.append(latent)
            conds.append(cond)
            indices.append(int(item.get('index', 0)))
        return {
            'latent': torch.stack(latents),
            'cond': torch.stack(conds),
            'index': torch.tensor(indices, dtype=torch.long),
        }

    holdout_frac = float(getattr(config.train, 'holdout_fraction', 0.0) or 0.0)
    holdout_set = None
    train_set: Dataset = dataset
    if 0.0 < holdout_frac < 0.5 and len(dataset) >= 2:
        train_indices, holdout_indices = group_holdout_indices(
            dataset.records,
            holdout_frac,
            int(config.train.seed),
        )
        if not holdout_indices:
            log(
                'Holdout skipped: need at least 3 source groups. '
                'Set source_group on manual cuts from the same recording.'
            )
        else:
            holdout_set = Subset(dataset, holdout_indices)
            train_set = Subset(dataset, train_indices)
            holdout_groups = len({dataset.records[i].get('source_group') or dataset.records[i].get('audio') for i in holdout_indices})
            log(
                f'Holdout {len(holdout_indices)}/{len(dataset)} chunks from '
                f'{holdout_groups} complete source group(s) reserved for validation best tracking'
            )
    elif holdout_frac > 0:
        log('Holdout skipped (need at least 2 chunks and holdout_fraction < 0.5)')

    loader = DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        shuffle=config.dataset.shuffle,
        drop_last=False,
        num_workers=0,
        collate_fn=collate,
        pin_memory=False,
    )
    holdout_loader = None
    if holdout_set is not None and len(holdout_set) > 0:
        holdout_loader = DataLoader(
            holdout_set,
            batch_size=config.train.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=collate,
            pin_memory=False,
        )
    iterator = iter(loader)
    uncond_path = cache / 'uncond.pt'
    uncond = torch.load(uncond_path, map_location='cpu', weights_only=True) if uncond_path.exists() else None

    dav = None

    def ensure_dav():
        nonlocal dav
        if dav is None:
            log(f'Loading DAV for sampling from {config.model.vae_path}')
            dav, _ = load_dav(
                config.model.vae_path,
                config.model.dav_encoder_path or None,
                device='cpu',
                dtype=torch.float32,
            )
        return dav

    metrics_path = Path(config.job.output_path) / 'logs' / 'metrics.jsonl'
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # Fresh chart only when starting from step 0; resume appends.
    if start_step <= 0:
        metrics_path.write_text('', encoding='utf-8')

    writer = None
    if config.logging.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(Path(config.job.output_path) / 'logs' / 'tb'))
        except Exception as err:
            log(f'TensorBoard disabled: {err}')

    start = time.time()
    opt.zero_grad(set_to_none=True)
    last_path = lora_dir / f'music3_voice_{config.job.name}.safetensors'
    best_path = lora_dir / f'music3_voice_{config.job.name}_best.safetensors'
    best_meta_path = Path(config.job.output_path) / 'logs' / 'best.json'
    save_dtype = _dtype(config.save.dtype)
    checkpoints = []
    recent_losses: list[float] = []
    best_loss = float('inf')
    best_step = 0
    best_ma = None
    early_stop_bad = 0
    early_stop_patience = int(getattr(config.train, 'early_stop_patience', 0) or 0)
    keep_best = bool(config.save.keep_best)
    best_after = max(1, int(config.save.best_after_steps or 1))
    ma_window = max(1, int(config.save.best_ma_window or 5))
    min_delta = float(config.save.best_min_delta or 0.001)
    if resume_state:
        if resume_state.get('recent_losses'):
            recent_losses = [float(x) for x in resume_state['recent_losses']]
        if resume_state.get('best_loss') is not None:
            best_loss = float(resume_state['best_loss'])
            best_step = int(resume_state.get('best_step') or 0)
            best_ma = best_loss
        early_stop_bad = int(resume_state.get('early_stop_bad') or 0)
    resume_state = None
    resume_lora = None
    prior = _load_best_meta(best_meta_path)
    if (best_loss == float('inf')) and prior and prior.get('best_loss') is not None and best_path.exists():
        best_loss = float(prior['best_loss'])
        best_step = int(prior.get('best_step') or 0)
        best_ma = best_loss
        log(f'Resuming best tracker from step {best_step} MA={best_loss:.5f}')
    if keep_best:
        log(
            f'Best LoRA tracking ON after step {best_after} '
            f'(MA{ma_window}, delta>={min_delta}) -> {best_path.name}'
        )
    if early_stop_patience > 0:
        log(f'Early stop patience={early_stop_patience} steps without MA improvement')
    if start_step >= config.train.steps:
        log(f'Already at step {start_step}/{config.train.steps} — nothing to do (raise train.steps to continue).')
        recommended = _recommended_lora(last_path, best_path, keep_best)
        if config.save.copy_to_comfy and recommended.exists():
            _copy_to_comfy(recommended, config.job.name)
        return recommended if recommended.exists() else last_path
    if start_step > 0:
        log(f'Continuing training from step {start_step + 1} → {config.train.steps}')

    def persist_resume(completed_step: int, reason: str = '') -> None:
        """Write last LoRA + train_state so auto-resume survives Stop / crash."""
        if completed_step <= 0:
            return
        export_comfy_lora(model, last_path, dtype=save_dtype)
        save_train_state(
            state_path(lora_dir),
            step=int(completed_step),
            optimizer=opt,
            best_loss=best_loss,
            best_step=best_step,
            recent_losses=recent_losses,
            ema_shadow=ema.shadow if ema_decay > 0 else None,
            coverage=coverage,
            early_stop_bad=early_stop_bad,
        )
        tip = f' ({reason})' if reason else ''
        log(f'Resume snapshot @ step {completed_step}{tip} → {last_path.name} + train_state.pt')
        if device == 'cuda':
            empty_cuda()

    def next_batch():
        nonlocal iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(loader)
            return next(iterator)

    last_log = [0.0]
    last_loss = [None]  # last completed optimizer-step average (UI Loss field)
    last_micro_loss = [None]
    last_step_seconds = [None]
    accum = max(1, config.train.gradient_accumulation)
    total_steps = config.train.steps

    def _eta(step_idx: int, frac: float) -> float | None:
        rate = last_step_seconds[0]
        if not rate:
            return None
        remaining = max(0.0, (total_steps - step_idx + 1) - frac)
        return rate * remaining

    def live(step_idx: int, *, message: str, detail: str, frac: float = 0.0, action='', micro='', window='', sigma=None, frames=None, log_line=None, always_log=False, phase='training'):
        if log_line and (always_log or time.time() - last_log[0] >= 3.0):
            last_log[0] = time.time()
            log(log_line)
        if not on_progress:
            return
        on_progress({
            'phase': phase,
            'message': message,
            'detail': detail,
            'progress': 100.0 * (step_idx - 1 + max(0.0, min(1.0, frac))) / max(1, total_steps),
            'current': step_idx,
            'total': total_steps,
            'step': step_idx,
            'steps_total': total_steps,
            # Keep Loss = last finished step avg; microbatch values stay in detail only.
            'loss': last_loss[0],
            'epoch': step_idx / max(1, steps_per_epoch),
            'eta_seconds': _eta(step_idx, frac),
            'action': action,
            'microbatch': micro,
            'window': window,
            'sigma': sigma,
            'latent_frames': frames,
        })

    def run_microbatch(step_idx: int, micro_i: int):
        batch = next_batch()
        x0 = batch['latent'].to(device=device, dtype=dtype, non_blocking=(device == 'cuda'))
        cond = batch['cond'].to(device=device, dtype=dtype, non_blocking=(device == 'cuda'))
        if cond.ndim == 2:
            cond = cond.unsqueeze(0)
        if x0.ndim == 2:
            x0 = x0.unsqueeze(0)
        cov_key = None
        if 'index' in batch:
            cov_key = str(int(batch['index'].view(-1)[0].item()))
        x0, cond = _random_crop_pair(
            x0, cond, max_crop_latents,
            coverage_key=cov_key,
            coverage=coverage,
            use_coverage=use_coverage,
        )
        if random.random() < config.dataset.caption_dropout_rate and uncond is not None:
            dropped = uncond.to(device=device, dtype=dtype)
            if dropped.ndim == 2:
                dropped = dropped.unsqueeze(0)
            # Match cropped cond length for dropout.
            if dropped.shape[1] != cond.shape[1]:
                t = cond.shape[1]
                if dropped.shape[1] > t:
                    start = random.randint(0, dropped.shape[1] - t)
                    dropped = dropped[:, start:start + t]
                else:
                    dropped = dropped[:, :t]
            cond = dropped.expand(x0.shape[0], *dropped.shape[1:])
        noise = torch.randn_like(x0)
        sigma = sample_sigma(
            x0.shape[0],
            device,
            config.train.timestep_sampling,
            config.train.sigmoid_scale,
            config.train.shift,
        )
        xt = noisy_latent(x0, noise, sigma)
        timestep = process_timestep(sigma)
        sigma_v = float(sigma[0].item())
        frames = int(x0.shape[-1])
        micro = f'{micro_i}/{accum}'

        def on_window(index, total, start, end):
            # Skip most window ticks — CUDA mem queries here fragment the allocator.
            if index != total and (time.time() - last_log[0] < 2.5):
                return
            frac = (micro_i - 1 + (index / max(total, 1))) / accum
            live(
                step_idx,
                message=f'Training step {step_idx}/{total_steps} · accum {micro}',
                detail=f'DiT forward | window {index}/{total} | latent {start}:{end} / {frames} | s={sigma_v:.3f}',
                frac=frac,
                action='forward',
                micro=micro,
                window=f'{index}/{total}',
                sigma=sigma_v,
                frames=frames,
                log_line=f'step {step_idx}/{total_steps} accum {micro} window {index}/{total} latent {end}/{frames} s={sigma_v:.3f}',
            )

        autocast = device == 'cuda' and dtype != torch.float32
        with torch.autocast(device_type='cuda' if device == 'cuda' else 'cpu', dtype=dtype, enabled=autocast):
            pred = model(xt, timestep, cond, on_window=on_window)
            target = flow_target(x0, noise)
            loss = torch.nn.functional.mse_loss(pred.float(), target.float())
        live(
            step_idx,
            message=f'Training step {step_idx}/{total_steps} · accum {micro}',
            detail=f'Backward | latent {frames} | s={sigma_v:.3f}',
            frac=(micro_i - 0.15) / accum,
            action='backward',
            micro=micro,
            sigma=sigma_v,
            frames=frames,
        )
        (loss / accum).backward()
        value = float(loss.detach())
        del pred, target, loss, xt, x0, cond, noise, timestep, sigma
        last_micro_loss[0] = value
        live(
            step_idx,
            message=f'Training step {step_idx}/{total_steps} · accum {micro}',
            detail=f'Microbatch loss={value:.5f} | latent {frames} | s={sigma_v:.3f}',
            frac=micro_i / accum,
            action='microbatch',
            micro=micro,
            sigma=sigma_v,
            frames=frames,
            log_line=f'step {step_idx}/{total_steps} accum {micro} loss={value:.5f} latent={frames} s={sigma_v:.3f}',
            always_log=True,
        )
        return value

    holdout_every = int(getattr(config.train, 'holdout_every_n_steps', 10) or 0)
    best_metric = getattr(config.save, 'best_metric', 'train_ma') or 'train_ma'
    if best_metric == 'holdout' and holdout_loader is None:
        log('save.best_metric=holdout but no holdout set — falling back to train_ma')
        best_metric = 'train_ma'
    if holdout_loader is not None:
        log(f'Holdout eval every {max(1, holdout_every or config.logging.every_n_steps)} steps · best_metric={best_metric}')
    recent_holdout: list[float] = []
    last_holdout = [None]

    @torch.no_grad()
    def eval_holdout() -> float | None:
        if holdout_loader is None:
            return None
        model.eval()
        losses = []
        autocast = device == 'cuda' and dtype != torch.float32
        for batch in holdout_loader:
            x0 = batch['latent'].to(device=device, dtype=dtype, non_blocking=(device == 'cuda'))
            cond = batch['cond'].to(device=device, dtype=dtype, non_blocking=(device == 'cuda'))
            if cond.ndim == 2:
                cond = cond.unsqueeze(0)
            if x0.ndim == 2:
                x0 = x0.unsqueeze(0)
            x0, cond = _random_crop_pair(x0, cond, max_crop_latents, use_coverage=False)
            noise = torch.randn_like(x0)
            sigma = sample_sigma(
                x0.shape[0], device,
                config.train.timestep_sampling,
                config.train.sigmoid_scale,
                config.train.shift,
            )
            xt = noisy_latent(x0, noise, sigma)
            timestep = process_timestep(sigma)
            with torch.autocast(device_type='cuda' if device == 'cuda' else 'cpu', dtype=dtype, enabled=autocast):
                pred = model(xt, timestep, cond)
                target = flow_target(x0, noise)
                loss = torch.nn.functional.mse_loss(pred.float(), target.float())
            losses.append(float(loss.detach().cpu()))
        model.train()
        if not losses:
            return None
        return sum(losses) / len(losses)

    for step in range(start_step + 1, config.train.steps + 1):
        if should_stop():
            persist_resume(step - 1, 'stop before step')
            log(f'Stopped after step {max(0, step - 1)} — resume will continue from here.')
            break
        step_t0 = time.time()
        running = 0.0
        live(
            step,
            message=f'Training step {step}/{total_steps}',
            detail=f'Starting {accum} microbatch(es)',
            frac=0.0,
            action='step',
            log_line=f'step {step}/{total_steps} starting ({accum} accum)',
            always_log=(step == 1 or step % max(1, config.logging.every_n_steps) == 0),
        )
        aborted = False
        for micro_i in range(1, accum + 1):
            if should_stop():
                aborted = True
                break
            running += run_microbatch(step, micro_i)
        if aborted or should_stop():
            persist_resume(step - 1, 'stop mid-step')
            log(f'Stopped after step {max(0, step - 1)} — resume will continue from here.')
            break
        live(
            step,
            message=f'Training step {step}/{total_steps}',
            detail='Clip grads + optimizer step',
            frac=0.97,
            action='optim',
        )
        torch.nn.utils.clip_grad_norm_(lora_parameters(model), config.train.max_grad_norm)
        lr = _lr_at(step, config.train.steps, config.train.learning_rate, config.train.lr_scheduler, config.train.warmup_steps)
        for group in opt.param_groups:
            group['lr'] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model)
        step_seconds = time.time() - step_t0
        last_step_seconds[0] = step_seconds

        avg = running / accum
        last_loss[0] = avg
        vram = 0.0
        if device == 'cuda':
            free, total = torch.cuda.mem_get_info()
            vram = max(total - free, torch.cuda.memory_reserved()) / (1024 ** 3)
        elapsed = time.time() - start
        epoch = step / max(1, steps_per_epoch)

        smoothed = None
        is_new_best = False
        recent_losses.append(avg)
        del recent_losses[:-ma_window]
        smoothed = sum(recent_losses) / len(recent_losses)

        holdout_loss = None
        holdout_ma = None
        do_holdout = (
            holdout_loader is not None
            and step >= best_after
            and (
                step == best_after
                or step % max(1, holdout_every or config.logging.every_n_steps) == 0
                or step == config.train.steps
            )
        )
        if do_holdout:
            holdout_loss = eval_holdout()
            if holdout_loss is not None:
                last_holdout[0] = holdout_loss
                recent_holdout.append(holdout_loss)
                del recent_holdout[:-ma_window]
                holdout_ma = sum(recent_holdout) / len(recent_holdout)

        score = holdout_ma if (best_metric == 'holdout' and holdout_ma is not None) else smoothed
        score_label = 'holdoutMA' if (best_metric == 'holdout' and holdout_ma is not None) else f'MA{ma_window}'

        if keep_best and step >= best_after and score is not None:
            if score < best_loss - min_delta:
                best_loss = score
                best_step = step
                best_ma = score
                is_new_best = True
                early_stop_bad = 0
                export_comfy_lora(model, best_path, dtype=save_dtype)
                if ema_decay > 0 and getattr(config.save, 'save_ema', True):
                    # Temporarily swap EMA weights into model for export, then restore live weights.
                    live_backup = {
                        n: p.detach().clone()
                        for n, p in model.named_parameters()
                        if p.requires_grad
                    }
                    ema.copy_to_model(model)
                    ema_path = lora_dir / f'music3_voice_{config.job.name}_best_ema.safetensors'
                    export_comfy_lora(model, ema_path, dtype=save_dtype)
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in live_backup:
                                p.copy_(live_backup[n])
                meta = {
                    'best_loss': best_loss,
                    'best_step': best_step,
                    'best_ma_window': ma_window,
                    'best_metric': best_metric,
                    'raw_loss': avg,
                    'holdout_loss': holdout_loss,
                    'path': str(best_path),
                }
                _write_best_meta(best_meta_path, meta)
                copied_best = None
                if config.save.copy_best_to_comfy:
                    copied_best = _copy_to_comfy(best_path, config.job.name, suffix='best')
                log(
                    f'Best LoRA @ step {step} {score_label}={score:.5f}'
                    + (f' -> {copied_best}' if copied_best else '')
                )
            elif early_stop_patience > 0:
                early_stop_bad += 1

        if step % config.logging.every_n_steps == 0 or step == 1 or is_new_best:
            bits = [
                f'step {step}/{config.train.steps}',
                f'loss={avg:.5f}',
                f'lr={lr:.2e}',
                f'vram={vram:.2f}GiB',
                f'{step_seconds:.0f}s/step',
            ]
            if smoothed is not None:
                bits.append(f'MA{ma_window}={smoothed:.5f}')
            if holdout_ma is not None:
                bits.append(f'holdout={holdout_ma:.5f}')
            if best_step:
                bits.append(f'best@{best_step}={best_loss:.5f}')
            log(' '.join(bits))
        metrics = {
            'step': step,
            'loss': avg,
            'lr': lr,
            'vram_gb': vram,
            'elapsed': elapsed,
            'epoch': epoch,
            'step_seconds': step_seconds,
            'smoothed_loss': smoothed,
            'holdout_loss': holdout_loss,
            'holdout_ma': holdout_ma,
            'best_loss': best_loss if best_step else None,
            'best_step': best_step or None,
            'is_best': is_new_best,
            'best_metric': best_metric,
        }
        with metrics_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(metrics) + '\n')
        if writer:
            writer.add_scalar('train/loss', avg, step)
            if smoothed is not None:
                writer.add_scalar('train/loss_ma', smoothed, step)
            if best_step:
                writer.add_scalar('train/best_loss', best_loss, step)
        if on_metrics:
            on_metrics(metrics)

        if early_stop_patience > 0 and step >= best_after and early_stop_bad >= early_stop_patience:
            log(
                f'Early stop at step {step}: no MA improvement for {early_stop_patience} steps '
                f'(best@{best_step}={best_loss:.5f})'
            )
            break

        should_sample = False
        forced = False
        try:
            forced = bool(should_force_sample())
        except Exception:
            forced = False
        if forced:
            should_sample = True
        elif not config.sample.disable:
            if step == 1:
                should_sample = bool(getattr(config.sample, 'sample_first', False))
            elif step % max(1, config.sample.every_n_steps) == 0:
                should_sample = True
        if should_sample:
            log(f'{"Forced s" if forced else "S"}ampling at step {step}')

            def on_sample(payload: dict):
                live(
                    step,
                    phase='sampling',
                    message=payload.get('message') or f'Sampling at step {step}',
                    detail=payload.get('detail') or '',
                    frac=1.0,
                    action=payload.get('action') or 'sample',
                    window=payload.get('window') or '',
                    sigma=payload.get('sigma'),
                    log_line=payload.get('log_line'),
                    always_log=bool(payload.get('always_log')),
                )

            sample_t0 = time.time()
            generate_samples(
                model, ensure_dav(), cache, config.sample, step, device, dtype,
                log=log, on_progress=on_sample,
            )
            if dav is not None:
                dav.to('cpu')
            if device == 'cuda':
                empty_cuda()
            metrics['sample_seconds'] = time.time() - sample_t0
            if on_metrics:
                on_metrics(metrics)

        if step % max(1, config.save.every_n_steps) == 0 or step == config.train.steps:
            ckpt = lora_dir / f'music3_voice_{config.job.name}_step_{step:06d}.safetensors'
            export_comfy_lora(model, ckpt, dtype=save_dtype)
            persist_resume(step, 'checkpoint')
            checkpoints.append(ckpt)
            while len(checkpoints) > config.save.max_checkpoints:
                old = checkpoints.pop(0)
                if old.exists() and old != last_path and old != best_path:
                    old.unlink(missing_ok=True)
            copied = _copy_to_comfy(last_path, config.job.name) if config.save.copy_to_comfy else None
            log(f'Saved {ckpt.name}' + (f' copied to {copied}' if copied else ''))
        elif step % max(1, config.logging.every_n_steps) == 0:
            # Lightweight crash recovery between numbered checkpoints.
            persist_resume(step, 'periodic')

        if should_stop():
            persist_resume(step, 'stop after step')
            log(f'Stopped after step {step} — resume will continue from here.')
            break

    if writer:
        writer.close()
    export_comfy_lora(model, last_path, dtype=save_dtype)
    recommended = _recommended_lora(last_path, best_path, keep_best)
    if config.save.copy_to_comfy:
        copied = _copy_to_comfy(recommended, config.job.name)
        if copied:
            log(f'Canonical ComfyUI LoRA uses {recommended.name} → {copied.name}')
    if keep_best and best_path.exists():
        log(f'Done. Latest {last_path.name} | Best @ step {best_step} MA={best_loss:.5f} -> {best_path.name}')
        return best_path
    log(f'Done. LoRA at {last_path}')
    return last_path
