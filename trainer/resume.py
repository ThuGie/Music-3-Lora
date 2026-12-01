"""Checkpoint resume helpers: LoRA + optimizer + step (Toolkit-style)."""

from __future__ import annotations

import re
import random
from pathlib import Path

import torch

from trainer.lora import lora_parameters, load_lora_into_model


_STEP_RE = re.compile(r'_step_(\d+)\.safetensors$', re.I)


def find_latest_step_checkpoint(lora_dir: Path, job_name: str) -> tuple[Path, int] | None:
    """Return (path, step) for the highest music3_voice_<job>_step_XXXXXX.safetensors."""
    lora_dir = Path(lora_dir)
    if not lora_dir.is_dir():
        return None
    best = None
    best_step = -1
    prefix = f'music3_voice_{job_name}_step_'
    for path in lora_dir.glob(f'music3_voice_{job_name}_step_*.safetensors'):
        match = _STEP_RE.search(path.name)
        if not match:
            continue
        step = int(match.group(1))
        if step > best_step:
            best_step = step
            best = path
    if best is None:
        return None
    return best, best_step


def state_path(lora_dir: Path) -> Path:
    return Path(lora_dir) / 'train_state.pt'


def save_train_state(
    path: Path,
    *,
    step: int,
    optimizer,
    best_loss: float,
    best_step: int,
    recent_losses: list[float],
    ema_shadow: dict[str, torch.Tensor] | None = None,
    coverage: dict | None = None,
    early_stop_bad: int = 0,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'step': int(step),
        'optimizer': optimizer.state_dict(),
        'best_loss': float(best_loss) if best_loss != float('inf') else None,
        'best_step': int(best_step),
        'recent_losses': [float(x) for x in recent_losses],
        'early_stop_bad': int(early_stop_bad),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'python_rng': random.getstate(),
        'ema_shadow': ema_shadow,
        'coverage': coverage or {},
    }
    from trainer.cuda_gc import tensors_to_cpu
    cpu_payload = tensors_to_cpu(payload)
    del payload
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(cpu_payload, tmp)
    del cpu_payload
    tmp.replace(path)


def load_train_state(path: Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except Exception:
        return None


def resolve_resume(config, lora_dir: Path, log=print) -> tuple[str | None, int, dict | None]:
    """Return (lora_path, start_step, state_blob). start_step is last completed step (0 = fresh)."""
    lora_dir = Path(lora_dir)
    last_path = lora_dir / f'music3_voice_{config.job.name}.safetensors'
    explicit = (config.train.resume_from or '').strip()
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f'resume_from not found: {path}')
        state = load_train_state(state_path(lora_dir))
        step = 0
        if state and int(state.get('step') or 0) > 0:
            step = int(state['step'])
        else:
            match = _STEP_RE.search(path.name)
            if match:
                step = int(match.group(1))
        log(f'Resume from explicit LoRA {path} (continue after step {step})')
        return str(path), step, state

    if not getattr(config.train, 'auto_resume', True):
        return None, 0, None

    found = find_latest_step_checkpoint(lora_dir, config.job.name)
    state = load_train_state(state_path(lora_dir))
    state_step = int(state.get('step') or 0) if state else 0
    ckpt_step = found[1] if found else 0
    ckpt_path = found[0] if found else None

    # Prefer train_state step + "last" weights when they are ahead of the numbered checkpoint.
    # (Numbered saves only every save.every_n_steps; stop/crash snapshots write last + train_state.)
    if state_step > 0 and last_path.exists() and state_step >= ckpt_step:
        log(
            f'Auto-resume {last_path.name} from train_state '
            f'(continue after step {state_step}'
            + (f'; numbered ckpt was step {ckpt_step}' if ckpt_step and ckpt_step < state_step else '')
            + ')'
        )
        return str(last_path), state_step, state

    if ckpt_path is not None:
        step = max(ckpt_step, state_step)
        # If state claims a higher step than the weights we are loading, clamp to weight step.
        if state_step > ckpt_step and not last_path.exists():
            log(
                f'Warning: train_state says step {state_step} but only numbered ckpt '
                f'{ckpt_path.name} exists — resuming weights/step {ckpt_step}'
            )
            step = ckpt_step
        log(f'Auto-resume latest checkpoint {ckpt_path.name} (continue after step {step})')
        return str(ckpt_path), step, state if state_step else None

    if last_path.exists() and state_step > 0:
        log(f'Auto-resume {last_path.name} from train_state (continue after step {state_step})')
        return str(last_path), state_step, state

    return None, 0, None


def apply_lora_and_optimizer(model, optimizer, lora_path: str | None, state: dict | None, log=print) -> None:
    if lora_path:
        load_lora_into_model(model, lora_path)
        log(f'Loaded LoRA weights from {lora_path}')
    if state and state.get('optimizer') is not None:
        try:
            optimizer.load_state_dict(state['optimizer'])
            log('Restored optimizer state')
        except Exception as err:
            log(f'Optimizer state not restored ({err}); continuing with fresh optimizer')
    if state and state.get('torch_rng') is not None:
        try:
            torch.set_rng_state(state['torch_rng'])
            if state.get('cuda_rng') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state['cuda_rng'])
            log('Restored RNG state')
        except Exception as err:
            log(f'RNG state not restored ({err})')
    if state and state.get('python_rng') is not None:
        try:
            random.setstate(state['python_rng'])
            log('Python RNG state restored')
        except Exception as err:
            log(f'Python RNG state not restored ({err})')


class LoRAEMA:
    """Exponential moving average of LoRA weights (optional)."""

    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {}
        if self.decay <= 0:
            return
        for name, module in model.named_modules():
            from trainer.lora import LoRAConv1d, LoRALinear
            if isinstance(module, (LoRALinear, LoRAConv1d)):
                self.shadow[f'{name}.down'] = module.lora_down.weight.detach().float().clone()
                self.shadow[f'{name}.up'] = module.lora_up.weight.detach().float().clone()

    def update(self, model) -> None:
        if self.decay <= 0 or not self.shadow:
            return
        from trainer.lora import LoRAConv1d, LoRALinear
        with torch.no_grad():
            for name, module in model.named_modules():
                if not isinstance(module, (LoRALinear, LoRAConv1d)):
                    continue
                for key, param in (('down', module.lora_down.weight), ('up', module.lora_up.weight)):
                    shadow = self.shadow[f'{name}.{key}']
                    shadow.mul_(self.decay).add_(param.detach().float(), alpha=1.0 - self.decay)

    def copy_to_model(self, model) -> None:
        if self.decay <= 0 or not self.shadow:
            return
        from trainer.lora import LoRAConv1d, LoRALinear
        with torch.no_grad():
            for name, module in model.named_modules():
                if not isinstance(module, (LoRALinear, LoRAConv1d)):
                    continue
                module.lora_down.weight.copy_(self.shadow[f'{name}.down'].to(dtype=module.lora_down.weight.dtype))
                module.lora_up.weight.copy_(self.shadow[f'{name}.up'].to(dtype=module.lora_up.weight.dtype))

    def restore_from(self, blob: dict | None) -> None:
        if not blob or self.decay <= 0:
            return
        for key, value in blob.items():
            if key in self.shadow:
                self.shadow[key] = value.to(self.shadow[key], copy=True)
