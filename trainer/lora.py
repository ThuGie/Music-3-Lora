"""Inject LoRA into Music 3 DiT linears and export ComfyUI-key safetensors."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from safetensors.torch import save_file

from trainer.keys import comfy_lora_key


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_down = nn.Linear(base.in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_up = nn.Linear(rank, base.out_features, bias=False, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_up.weight)
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling


class LoRAConv1d(nn.Module):
    def __init__(self, base: nn.Conv1d, rank: int, alpha: float, dropout: float):
        super().__init__()
        if base.kernel_size != (1,) or base.groups != 1:
            raise ValueError('LoRAConv1d only supports 1x1 convs')
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_down = nn.Conv1d(base.in_channels, rank, 1, bias=False, device=device, dtype=dtype)
        self.lora_up = nn.Conv1d(rank, base.out_channels, 1, bias=False, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_up.weight)
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling


def _match(name: str, targets: list[str], only_if: list[str], ignore_if: list[str]) -> bool:
    if ignore_if and any(token in name for token in ignore_if):
        return False
    if only_if and not any(token in name for token in only_if):
        return False
    return any(name.endswith(target) or f'.{target}' in name or name == target for target in targets)


def inject_lora(model: nn.Module, rank: int, alpha: float, dropout: float, targets: list[str], only_if_contains: list[str], ignore_if_contains: list[str]) -> list[str]:
    injected = []
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f'{module_name}.{child_name}' if module_name else child_name
            if not _match(full, targets, only_if_contains, ignore_if_contains):
                continue
            if isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, rank, alpha, dropout))
                injected.append(full)
            elif isinstance(child, nn.Conv1d) and child.kernel_size == (1,) and child.groups == 1:
                setattr(module, child_name, LoRAConv1d(child, rank, alpha, dropout))
                injected.append(full)
    if not injected:
        raise RuntimeError(
            f'No LoRA targets matched {targets}. Check DiT keys / only_if_contains / ignore_if_contains.'
        )
    return injected


def lora_parameters(model: nn.Module):
    params = []
    for module in model.modules():
        if isinstance(module, (LoRALinear, LoRAConv1d)):
            params.extend([module.lora_down.weight, module.lora_up.weight])
    return params


def export_comfy_lora(model: nn.Module, path: str | Path, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    tensors = {}
    for name, module in model.named_modules():
        if not isinstance(module, (LoRALinear, LoRAConv1d)):
            continue
        down = module.lora_down.weight.detach().to(device='cpu', dtype=dtype).contiguous()
        up = module.lora_up.weight.detach().to(device='cpu', dtype=dtype).contiguous()
        if isinstance(module, LoRAConv1d):
            down = down.flatten(1)
            up = up.flatten(1)
        prefix = name
        tensors[comfy_lora_key(prefix, 'lora_down.weight')] = down
        tensors[comfy_lora_key(prefix, 'lora_up.weight')] = up
        tensors[comfy_lora_key(prefix, 'alpha')] = torch.tensor(float(module.alpha), dtype=torch.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    save_file(tensors, str(tmp))
    tmp.replace(path)
    return tensors


def load_lora_into_model(model: nn.Module, path: str | Path) -> None:
    from safetensors.torch import load_file
    blob = load_file(str(path))
    by_prefix = {}
    for key, value in blob.items():
        name = key
        if name.startswith('diffusion_model.'):
            name = name[len('diffusion_model.'):]
        if name.endswith('.lora_down.weight'):
            by_prefix.setdefault(name[:-len('.lora_down.weight')], {})['down'] = value
        elif name.endswith('.lora_up.weight'):
            by_prefix.setdefault(name[:-len('.lora_up.weight')], {})['up'] = value
        elif name.endswith('.alpha'):
            by_prefix.setdefault(name[:-len('.alpha')], {})['alpha'] = value
    lookup = dict(model.named_modules())
    for prefix, parts in by_prefix.items():
        module = lookup.get(prefix)
        if not isinstance(module, (LoRALinear, LoRAConv1d)):
            continue
        if 'down' in parts:
            weight = parts['down']
            if isinstance(module, LoRAConv1d) and weight.ndim == 2:
                weight = weight.view(module.lora_down.weight.shape)
            module.lora_down.weight.data.copy_(
                weight.to(device=module.lora_down.weight.device, dtype=module.lora_down.weight.dtype)
            )
        if 'up' in parts:
            weight = parts['up']
            if isinstance(module, LoRAConv1d) and weight.ndim == 2:
                weight = weight.view(module.lora_up.weight.shape)
            module.lora_up.weight.data.copy_(
                weight.to(device=module.lora_up.weight.device, dtype=module.lora_up.weight.dtype)
            )
        if 'alpha' in parts:
            module.alpha = float(parts['alpha'].item() if torch.is_tensor(parts['alpha']) else parts['alpha'])
            module.scaling = module.alpha / module.rank
