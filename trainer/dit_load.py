"""Load fp16 Music 3 DiT weights into the standalone module."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from trainer.dit import MiniMaxMusic3DiT
from trainer.keys import is_int8_dit_path, strip_dit_prefix


def load_dit(path: str | Path, device='cpu', dtype=torch.float16) -> MiniMaxMusic3DiT:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f'Music 3 fp16 DiT not found: {path}\n'
            'Download minimax_music3_dit_fp16.safetensors from '
            'https://huggingface.co/Comfy-Org/MiniMax-Music-3'
        )
    if is_int8_dit_path(str(path)):
        raise ValueError('INT8 convrot DiT is not a supported train target. Use the fp16 DiT.')

    raw = load_file(str(path))
    mapped = {strip_dit_prefix(k): v for k, v in raw.items()}
    del raw
    model = MiniMaxMusic3DiT()
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    del mapped
    missing_weights = [k for k in missing if 'lora_' not in k]
    if any('to_qkv.weight' in k for k in missing_weights):
        raise RuntimeError(
            'DiT state dict is missing attention keys (to_qkv). '
            f'Unexpected={unexpected[:8]} missing={missing_weights[:12]}'
        )
    from trainer.cuda_gc import empty_cuda
    empty_cuda()
    model.to(device=device, dtype=dtype)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model
