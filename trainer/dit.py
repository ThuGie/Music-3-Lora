"""Standalone MiniMax Music 3 DiT matching ComfyUI module names and keys."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from trainer.keys import CONDITION_HOP_FRAMES, MAX_CONDITION_FRAMES, latent_length


def _window_spans(length: int, window: int, hop: int) -> list[tuple[int, int]]:
    if length <= window:
        return [(0, length)]
    spans = []
    start = 0
    while start < length:
        end = min(start + window, length)
        spans.append((start, end))
        if end == length:
            break
        start += hop
    return spans


def _sdpa(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)


class FourierFeatures(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features // 2, in_features))

    def forward(self, value):
        features = 2.0 * math.pi * value @ self.weight.to(dtype=value.dtype).T
        return torch.cat((features.cos(), features.sin()), dim=-1)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))
        self.register_buffer('beta', torch.zeros(dim))

    def forward(self, x):
        return torch.nn.functional.layer_norm(
            x,
            (x.shape[-1],),
            self.gamma.to(dtype=x.dtype),
            self.beta.to(dtype=x.dtype),
        )


class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('inv_freq', torch.empty(dim // 2))

    def forward_from_seq_len(self, length, device, dtype):
        positions = torch.arange(length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
        frequencies = frequencies.to(dtype)
        cos, sin = frequencies.cos(), frequencies.sin()
        return torch.stack((cos, -sin, sin, cos), dim=-1).reshape(
            1, 1, length, frequencies.shape[-1], 2, 2
        )


def _apply_rope(x, rotation_matrix):
    x_dtype = x.dtype
    x = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(rotation_matrix.dtype)
    x = rotation_matrix[..., 0] * x[..., 0] + rotation_matrix[..., 1] * x[..., 1]
    return x.movedim(-1, -2).flatten(-2).to(x_dtype)


class Attention(nn.Module):
    def __init__(self, dim, dim_heads):
        super().__init__()
        self.num_heads = dim // dim_heads
        self.dim_heads = dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, rotation_matrix):
        batch, length, _dim = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.reshape(batch, length, self.num_heads, self.dim_heads).transpose(1, 2)
        k = k.reshape(batch, length, self.num_heads, self.dim_heads).transpose(1, 2)
        v = v.reshape(batch, length, self.num_heads, self.dim_heads).transpose(1, 2)
        rotary_dims = rotation_matrix.shape[-3] * 2
        q = torch.cat((_apply_rope(q[..., :rotary_dims], rotation_matrix), q[..., rotary_dims:]), dim=-1)
        k = torch.cat((_apply_rope(k[..., :rotary_dims], rotation_matrix), k[..., rotary_dims:]), dim=-1)
        out = _sdpa(q, k, v)
        out = out.transpose(1, 2).reshape(batch, length, -1)
        return self.to_out(out)


class GLU(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2)

    def forward(self, x):
        value, gate = self.proj(x).chunk(2, dim=-1)
        return value * torch.nn.functional.silu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.ff = nn.Sequential(
            GLU(dim, inner_dim),
            nn.Identity(),
            nn.Linear(inner_dim, dim),
        )

    def forward(self, x):
        return self.ff(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, dim_heads, inner_dim):
        super().__init__()
        self.pre_norm = LayerNorm(dim)
        self.self_attn = Attention(dim, dim_heads)
        self.ff_norm = LayerNorm(dim)
        self.ff = FeedForward(dim, inner_dim)

    def forward(self, x, rotation_matrix):
        x = x + self.self_attn(self.pre_norm(x), rotation_matrix)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project_in = nn.Linear(2304, 2048, bias=False)
        self.project_out = nn.Linear(2048, 128, bias=False)
        self.rotary_pos_emb = RotaryEmbedding(32)
        self.layers = nn.ModuleList([
            TransformerBlock(2048, 64, 8192) for _ in range(36)
        ])

    def forward(self, x, timestep_embedding, use_checkpoint=False):
        x = self.project_in(x)
        x = torch.cat((timestep_embedding.unsqueeze(1), x), dim=1)
        rotation_matrix = self.rotary_pos_emb.forward_from_seq_len(x.shape[1], x.device, x.dtype)

        def run_layer(layer, hidden):
            return layer(hidden, rotation_matrix)

        for layer in self.layers:
            if use_checkpoint:
                x = checkpoint(run_layer, layer, x, use_reentrant=False)
            else:
                x = layer(x, rotation_matrix)
        return self.project_out(x[:, 1:])


class DiffusionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = ContinuousTransformer()
        self.timestep_features = FourierFeatures(1, 256)
        self.to_timestep_embed = nn.Sequential(
            nn.Linear(256, 2048),
            nn.SiLU(),
            nn.Linear(2048, 2048),
        )
        self.preprocess_conv = nn.Conv1d(2304, 2304, 1, bias=False)
        self.postprocess_conv = nn.Conv1d(128, 128, 1, bias=False)

    def forward(self, x, timestep, condition, use_checkpoint=False):
        full = torch.cat((x, torch.zeros_like(x), condition), dim=1)
        full = self.preprocess_conv(full) + full
        timestep_features = self.timestep_features(timestep[:, None]).to(dtype=x.dtype)
        timestep_embedding = self.to_timestep_embed(timestep_features)
        out = self.transformer(
            full.transpose(1, 2),
            timestep_embedding,
            use_checkpoint=use_checkpoint,
        ).transpose(1, 2)
        return self.postprocess_conv(out) + out


class MiniMaxMusic3DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_conditioners = nn.Sequential(
            nn.Conv1d(4096, 2048, kernel_size=3, padding=1)
        )
        self.diffusion_transformer = DiffusionTransformer()
        self.cond_layer_logits = nn.Parameter(torch.empty(8))
        self.cond_layer_scale = nn.Parameter(torch.empty(1))
        self.gradient_checkpointing = False

    def aligned_condition(self, hidden):
        frames = hidden.shape[1]
        hidden = hidden.transpose(1, 2).reshape(hidden.shape[0], 8, 4096, frames)
        weights = torch.softmax(self.cond_layer_logits.to(dtype=hidden.dtype), dim=0)
        hidden = torch.einsum('blht,l->bht', hidden, weights)
        hidden = self.cond_layer_scale.to(dtype=hidden.dtype) * hidden
        condition = self.latent_conditioners(hidden)
        return torch.nn.functional.interpolate(condition, size=latent_length(frames), mode='nearest')

    def forward(self, x, timestep, context, conditioning_scale=None, **kwargs):
        condition = self.aligned_condition(context)
        if conditioning_scale is None:
            conditioning_scale = torch.ones(x.shape[0], 1, 1, device=x.device, dtype=x.dtype)
        elif conditioning_scale.ndim == 1:
            conditioning_scale = conditioning_scale.view(-1, 1, 1)
        condition = condition * conditioning_scale.to(device=x.device, dtype=x.dtype)
        if condition.shape[-1] < x.shape[-1]:
            condition = torch.nn.functional.pad(condition, (0, x.shape[-1] - condition.shape[-1]))
        else:
            condition = condition[..., :x.shape[-1]]

        window = latent_length(MAX_CONDITION_FRAMES)
        hop = latent_length(CONDITION_HOP_FRAMES)
        use_checkpoint = bool(self.gradient_checkpointing and self.training)
        on_window = kwargs.get('on_window')
        spans = _window_spans(x.shape[-1], window, hop)
        output = torch.zeros_like(x)
        count = torch.zeros((1, 1, x.shape[-1]), device=x.device, dtype=x.dtype)
        for index, (start, end) in enumerate(spans, 1):
            if on_window:
                on_window(index, len(spans), start, end)
            output[..., start:end] = output[..., start:end] - self.diffusion_transformer(
                x[..., start:end],
                timestep,
                condition[..., start:end],
                use_checkpoint=use_checkpoint,
            )
            count[..., start:end] += 1
        return output / count
