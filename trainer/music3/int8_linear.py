"""INT8 ConvRot linear used by the standalone Hybrid-LM (comfy-kitchen, not ComfyUI)."""

from __future__ import annotations

import json

import torch
from torch import Tensor, nn
import comfy_kitchen as ck


class Int8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, convrot: bool = True, convrot_groupsize: int = 256):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.convrot = convrot
        self.convrot_groupsize = convrot_groupsize
        self.register_buffer('weight', torch.zeros(out_features, in_features, dtype=torch.int8), persistent=True)
        self.register_buffer('weight_scale', torch.ones(out_features, 1, dtype=torch.float32), persistent=True)

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1])
        out = ck.int8_linear(
            flat,
            self.weight,
            self.weight_scale,
            bias=None,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
        )
        return out.reshape(*x.shape[:-1], self.out_features)


def load_int8_linear(module: Int8Linear, state: dict[str, Tensor], prefix: str) -> None:
    weight = state[prefix + 'weight']
    scale = state[prefix + 'weight_scale']
    meta_key = prefix + 'comfy_quant'
    convrot = True
    group = 256
    if meta_key in state:
        meta = json.loads(bytes(state[meta_key].detach().cpu().numpy().tobytes()).decode('utf-8'))
        convrot = bool(meta.get('convrot', False))
        group = int(meta.get('convrot_groupsize', 256))
    module.convrot = convrot
    module.convrot_groupsize = group
    module.weight = torch.nn.Parameter(weight.to(dtype=torch.int8), requires_grad=False)
    module.weight_scale = torch.nn.Parameter(scale.float(), requires_grad=False)
