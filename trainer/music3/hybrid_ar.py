"""Standalone MiniMax Music 3 Hybrid-LM AR (no ComfyUI imports)."""

from __future__ import annotations

import hashlib
import time

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from trainer.music3.constants import AR_CFG_SCALE, AR_CFG_TOP_K, MAX_AUDIO_FRAMES, MAX_PROMPT_TOKENS
from trainer.music3.int8_linear import Int8Linear, load_int8_linear
from trainer.music3.prompt import AUDIO_CODE_OFFSET, SPECIAL_TOKEN_IDS

C0_VOCAB_SIZE = 16384


def normalize_offload_mode(value) -> str:
    """Return 'none' | 'kv' | 'layers'."""
    if value is True or value in {'layers', 'layer', 'full', 'cpu'}:
        return 'layers'
    if value in {'kv', 'partial', 'weights_gpu'}:
        return 'kv'
    if value is False or value in {None, 'none', 'gpu', 'off', 'false', '0'}:
        return 'none'
    return 'none'


def derive_seed(seed: int, *parts: object) -> int:
    digest = hashlib.blake2b(digest_size=8, person=b'minimax-ttm')
    digest.update(int(seed).to_bytes(8, 'little', signed=False))
    for part in parts:
        raw = str(part).encode('utf-8')
        digest.update(len(raw).to_bytes(4, 'little'))
        digest.update(raw)
    return int.from_bytes(digest.digest(), 'little') & ((1 << 63) - 1)


def sample_topk(logits: Tensor, top_k: int, generator: torch.Generator) -> Tensor:
    values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    top_k = min(top_k, values.shape[-1])
    threshold = torch.topk(values, top_k, dim=-1).values[..., -1, None]
    values = values.masked_fill(values < threshold, -float('inf'))
    probabilities = torch.nan_to_num(torch.softmax(values, dim=-1), nan=0.0)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(dtype=x.dtype), self.eps)


class Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.qkv_proj = Int8Linear(hidden_size, (num_heads + 2 * num_kv_heads) * head_dim)
        self.o_proj = Int8Linear(num_heads * head_dim, hidden_size)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, past_kv=None):
        batch, length, _ = x.shape
        qkv = self.qkv_proj(x)
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(batch, length, self.num_heads, self.head_dim)
        k = k.view(batch, length, self.num_kv_heads, self.head_dim)
        v = v.view(batch, length, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat((pk, k), dim=2)
            v = torch.cat((pv, v), dim=2)
        new_kv = (k, v)
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=past_kv is None)
        out = out.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.o_proj(out), new_kv


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = Int8Linear(hidden_size, intermediate_size * 2)
        self.down_proj = Int8Linear(intermediate_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = Attention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp = MLP(hidden_size, intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, past_kv=None):
        h, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, past_kv=past_kv)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_kv


class RVQAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = Int8Linear(hidden_size, hidden_size * 3)
        self.o_proj = Int8Linear(hidden_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.o_proj(out)


class RVQMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = Int8Linear(hidden_size, intermediate_size * 2)
        self.down_proj = Int8Linear(intermediate_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class RVQBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = RVQAttention(hidden_size, num_heads)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp = RVQMLP(hidden_size, intermediate_size)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class RVQDepthDecoder(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, num_layers: int, audio_vocab: int, num_codebooks: int):
        super().__init__()
        self.projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.pos_embedding = nn.Embedding(16, hidden_size)
        self.audio_heads = nn.ModuleList([
            nn.Linear(hidden_size, audio_vocab, bias=False) for _ in range(num_codebooks - 1)
        ])
        self.layers = nn.ModuleList([
            RVQBlock(hidden_size, num_heads, intermediate_size) for _ in range(num_layers)
        ])
        self.norm = RMSNorm(hidden_size)

    def forward(self, sequence: Tensor) -> Tensor:
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        x = sequence + self.pos_embedding(positions).to(dtype=sequence.dtype).unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class MiniMaxMusic3HybridAR(nn.Module):
    def __init__(self, cpu_offload: bool | str = False):
        super().__init__()
        hidden = 4096
        self.hidden_size = hidden
        self.num_codebooks = 8
        self.audio_vocab_size = 1024
        self.head_dim = 128
        self.num_heads = 32
        self.num_kv_heads = 8
        self.rope_theta = 1000000.0
        mode = normalize_offload_mode(cpu_offload)
        self.offload_mode = mode
        # Back-compat: truthy means any offload (UI / old logs).
        self.cpu_offload = mode != 'none'
        self.offload_layers = mode == 'layers'
        self.offload_kv = mode in {'kv', 'layers'}
        self.embed_tokens_prefill = nn.Embedding(AUDIO_CODE_OFFSET, hidden)
        self.embed_tokens_audio = nn.Embedding(C0_VOCAB_SIZE, hidden)
        self.layers = nn.ModuleList([
            DecoderLayer(hidden, 12288, 32, 8, 128) for _ in range(36)
        ])
        self.norm = RMSNorm(hidden)
        self.lm_head_pruned = nn.Linear(hidden, C0_VOCAB_SIZE + 1, bias=False)
        self.audio_extra_embedding = nn.Embedding(1024 * 7, hidden)
        self.audio_decoder = RVQDepthDecoder(hidden, 16, 6144, 4, 1024, 8)
        self.embedding_scale = 8 ** -0.5

    def _compute_device(self):
        return next(self.embed_tokens_prefill.parameters()).device

    def _maybe_to(self, module: nn.Module, device):
        if self.offload_layers:
            module.to(device)

    def _rope(self, positions: Tensor, device, dtype):
        inv = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        freqs = torch.outer(positions.float(), inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None, :, :].to(dtype=dtype)
        sin = emb.sin()[None, None, :, :].to(dtype=dtype)
        return cos, sin

    def _forward_tokens(self, embeds: Tensor, start_pos: int = 0, past=None, on_layer=None):
        batch, length, _ = embeds.shape
        device = embeds.device
        positions = torch.arange(start_pos, start_pos + length, device=device)
        cos, sin = self._rope(positions, device, embeds.dtype)
        x = embeds
        new_past = []
        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            layer_past = None if past is None else past[i]
            if self.offload_layers:
                layer.to(device)
            if layer_past is not None and self.offload_kv:
                layer_past = (layer_past[0].to(device), layer_past[1].to(device))
            x, kv = layer(x, cos, sin, past_kv=layer_past)
            if self.offload_kv:
                # Park KV on CPU — weights can stay on GPU (fast) or move back (layers mode).
                kv = (kv[0].to('cpu'), kv[1].to('cpu'))
            if self.offload_layers:
                layer.to('cpu')
            new_past.append(kv)
            if on_layer and (i == 0 or (i + 1) % 6 == 0 or i + 1 == n_layers):
                on_layer(i + 1, n_layers)
        if self.offload_layers:
            self.norm.to(device)
        x = self.norm(x)
        if self.offload_layers:
            self.norm.to('cpu')
        return x, new_past

    def _embed_c0(self, codes: Tensor, dtype) -> Tensor:
        return self.embed_tokens_audio(codes).to(dtype=dtype)

    def _embed_audio_frame(self, codes: Tensor, dtype) -> Tensor:
        c0 = self._embed_c0(codes[:, 0], dtype)
        offsets = torch.arange(self.num_codebooks - 1, device=codes.device) * self.audio_vocab_size
        extra = self.audio_extra_embedding(codes[:, 1:] + offsets.unsqueeze(0)).to(dtype=dtype).sum(dim=1)
        return ((c0 + extra) * self.embedding_scale).unsqueeze(1)

    def _guided_c0(self, logits: Tensor, cfg_scale: float, top_k: int) -> Tensor:
        conditioned = logits[0:1].float()
        unconditioned = logits[1:2].float()
        guided = unconditioned + (conditioned - unconditioned) * cfg_scale
        threshold = torch.topk(conditioned, top_k, dim=-1).values[..., -1, None]
        return guided.masked_fill(conditioned < threshold, -float('inf'))

    def _depth_codes(self, hidden: Tensor, c0: Tensor, c0_embed: Tensor, generator: torch.Generator, dtype, cfg_scale: float, top_k: int):
        decoder = self.audio_decoder
        if self.offload_layers:
            decoder.to(hidden.device)
            self.audio_extra_embedding.to(hidden.device)
        sequence = [decoder.projection(hidden).unsqueeze(1), decoder.projection(c0_embed).unsqueeze(1)]
        codes = [c0]
        hidden_parts = []
        for index in range(1, self.num_codebooks):
            out = decoder(torch.cat(sequence, dim=1))[:, -1]
            hidden_parts.append(out[:1].detach())
            logits = decoder.audio_heads[index - 1](out)
            conditioned = logits[:1].float()
            unconditioned = logits[1:2].float()
            code = sample_topk(unconditioned + (conditioned - unconditioned) * cfg_scale, top_k, generator).repeat(2)
            codes.append(code)
            if index < self.num_codebooks - 1:
                embedding = self.audio_extra_embedding(code + (index - 1) * self.audio_vocab_size).to(dtype=dtype)
                sequence.append(decoder.projection(embedding).unsqueeze(1))
        result = torch.stack(codes, dim=1), torch.cat(hidden_parts, dim=-1)
        if self.offload_layers:
            decoder.to('cpu')
            self.audio_extra_embedding.to('cpu')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return result

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        seed: int,
        max_audio_frames: int,
        device,
        cfg_scale: float = AR_CFG_SCALE,
        top_k: int = AR_CFG_TOP_K,
        on_progress=None,
        should_stop=None,
    ) -> Tensor:
        if input_ids.shape[1] > MAX_PROMPT_TOKENS:
            raise ValueError(f'Prompt has {input_ids.shape[1]} tokens; max is {MAX_PROMPT_TOKENS}')
        device = torch.device(device)
        dtype = torch.bfloat16
        input_ids = input_ids.to(device)
        unconditioned = input_ids.clone()
        unconditioned[:, 1:-2] = SPECIAL_TOKEN_IDS['<|audio_cfg|>']
        text_ids = torch.cat((input_ids, unconditioned), dim=0)
        self.embed_tokens_prefill.to(device)
        text_embeds = self.embed_tokens_prefill(text_ids).to(dtype=dtype)
        if self.offload_layers:
            self.embed_tokens_prefill.to('cpu')
        decode_limit = min(int(max_audio_frames), MAX_AUDIO_FRAMES)
        if decode_limit < 1:
            raise ValueError('MiniMax Music 3 requires at least one audio frame')
        if on_progress:
            on_progress({
                'phase': 'prefill',
                'frame': 0,
                'frames': decode_limit,
                'message': 'Hybrid-LM prompt prefill',
                'layer': 0,
                'layers': 36,
                'offload_mode': self.offload_mode,
            })

        def on_prefill_layer(done: int, total: int):
            if on_progress:
                on_progress({
                    'phase': 'prefill',
                    'frame': 0,
                    'frames': decode_limit,
                    'layer': done,
                    'layers': total,
                    'message': f'Hybrid-LM prefill layer {done}/{total}',
                    'offload_mode': self.offload_mode,
                })

        hidden_seq, past = self._forward_tokens(
            text_embeds,
            on_layer=on_prefill_layer if self.offload_layers else None,
        )
        last_hidden = hidden_seq[:, -1]
        generator = torch.Generator(device=device).manual_seed(derive_seed(seed, 'ar'))
        hidden_frames = []
        started = time.time()
        if on_progress:
            on_progress({
                'phase': 'decode',
                'frame': 0,
                'frames': decode_limit,
                'message': 'Hybrid-LM decode starting',
                'cpu_offload': self.cpu_offload,
                'offload_mode': self.offload_mode,
            })

        cuda_device = device.type == 'cuda'
        pending_code = torch.empty(1, dtype=torch.long, device='cpu', pin_memory=cuda_device)
        pending_event = torch.cuda.Event() if cuda_device else None
        pending_frame = None
        # The prefill step has no output frame. The final iteration drains the pending frame.
        for frame_index in range(decode_limit + 2):
            if should_stop and should_stop():
                raise InterruptedError('stopped')
            if frame_index:
                if pending_event is not None:
                    pending_event.synchronize()
                if pending_code.item() == 0:
                    break
                if pending_frame is not None:
                    hidden_frames.append(pending_frame)
                if len(hidden_frames) >= decode_limit:
                    break

            if self.offload_layers:
                self.lm_head_pruned.to(device)
            logits = self.lm_head_pruned(last_hidden).float()
            if self.offload_layers:
                self.lm_head_pruned.to('cpu')
            guided = self._guided_c0(logits, cfg_scale, top_k)
            code_or_stop = sample_topk(guided, top_k, generator)
            # Record the copy before the remaining frame work so checking the token
            # next iteration waits only for the copy, without draining the stream.
            pending_code.copy_(code_or_stop, non_blocking=cuda_device)
            if pending_event is not None:
                pending_event.record(torch.cuda.current_stream(device))
            elif pending_code.item() == 0:
                break
            c0 = (code_or_stop - 1).clamp_min(0).repeat(2)
            if self.offload_layers:
                self.embed_tokens_audio.to(device)
            c0_embed = self._embed_c0(c0, dtype)
            if self.offload_layers:
                self.embed_tokens_audio.to('cpu')
            codes, depth_hidden = self._depth_codes(last_hidden, c0, c0_embed, generator, dtype, cfg_scale, top_k)
            frame_hidden = torch.cat((last_hidden[:1].detach(), depth_hidden), dim=-1)
            if frame_index > 0:
                pending_frame = frame_hidden[0]

            if self.offload_layers:
                self.embed_tokens_audio.to(device)
                self.audio_extra_embedding.to(device)
            feedback = self._embed_audio_frame(codes, dtype)
            if self.offload_layers:
                self.embed_tokens_audio.to('cpu')
                self.audio_extra_embedding.to('cpu')
            hidden_seq, past = self._forward_tokens(feedback, start_pos=text_embeds.shape[1] + frame_index, past=past)
            last_hidden = hidden_seq[:, -1]

            done_frames = len(hidden_frames)
            if on_progress and (
                done_frames <= 2
                or done_frames % 50 == 0
                or frame_index == 0
            ):
                elapsed = time.time() - started
                rate = elapsed / max(done_frames, 1) if done_frames else None
                eta = rate * (decode_limit - done_frames) if rate is not None and done_frames else None
                on_progress({
                    'phase': 'decode',
                    'frame': done_frames,
                    'frames': decode_limit,
                    'elapsed': elapsed,
                    'eta_seconds': eta,
                    'fps': (done_frames / elapsed) if elapsed > 0 and done_frames else None,
                    'cpu_offload': self.cpu_offload,
                    'offload_mode': self.offload_mode,
                })

        if hidden_frames:
            result = torch.stack(hidden_frames).cpu()
            if result.shape[0] < decode_limit:
                padding = result[-1:].expand(decode_limit - result.shape[0], -1)
                result = torch.cat((result, padding), dim=0)
        else:
            result = torch.zeros((decode_limit, last_hidden.shape[-1] * self.num_codebooks), dtype=dtype)
        if on_progress:
            on_progress({
                'phase': 'decode',
                'frame': decode_limit,
                'frames': decode_limit,
                'message': (
                    f'Hybrid-LM stopped after {len(hidden_frames)} frames, padded to {decode_limit}'
                    if len(hidden_frames) < decode_limit else 'Hybrid-LM decode complete'
                ),
                'cpu_offload': self.cpu_offload,
                'offload_mode': self.offload_mode,
            })
        return result


def _strip_model_prefix(state: dict[str, Tensor]) -> dict[str, Tensor]:
    out = {}
    for key, value in state.items():
        if key == 'tokenizer_json':
            continue
        out[key[6:] if key.startswith('model.') else key] = value
    return out


def suggest_text_offload_mode(device: str = 'cuda') -> str:
    """Prefer full GPU after DAV unload; fall back to KV-on-CPU, then layer offload."""
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        return 'none'
    try:
        free, total = torch.cuda.mem_get_info()
        free_gb = free / (1024 ** 3)
        total_gb = total / (1024 ** 3)
    except Exception:
        return 'kv'
    # Hybrid-LM INT8 weights ~8–9 GiB. With DAV unloaded, 11 GB cards often fit fully.
    if free_gb >= 9.0:
        return 'none'
    # Weights on GPU + KV parked on CPU — much faster than shuffling every layer.
    if free_gb >= 5.0 or total_gb <= 16.0:
        return 'kv'
    return 'layers'


def _auto_cpu_offload(device: str, explicit: bool | str | None) -> str:
    if explicit is not None and explicit != 'auto':
        return normalize_offload_mode(explicit)
    return suggest_text_offload_mode(device)


def load_hybrid_ar(
    state: dict[str, Tensor],
    device: str,
    dtype=torch.bfloat16,
    cpu_offload: bool | str | None = None,
) -> MiniMaxMusic3HybridAR:
    mode = _auto_cpu_offload(device, cpu_offload)
    model = MiniMaxMusic3HybridAR(cpu_offload=mode)
    state = _strip_model_prefix(state)

    def copy_param(module_param: nn.Parameter, key: str):
        module_param.data.copy_(state[key].to(dtype=module_param.dtype))

    copy_param(model.embed_tokens_prefill.weight, 'embed_tokens_prefill.weight')
    copy_param(model.embed_tokens_audio.weight, 'embed_tokens_audio.weight')
    copy_param(model.norm.weight, 'norm.weight')
    copy_param(model.lm_head_pruned.weight, 'lm_head_pruned.weight')
    copy_param(model.audio_extra_embedding.weight, 'audio_extra_embedding.weight')
    copy_param(model.audio_decoder.projection.weight, 'audio_decoder.projection.weight')
    copy_param(model.audio_decoder.pos_embedding.weight, 'audio_decoder.pos_embedding.weight')
    copy_param(model.audio_decoder.norm.weight, 'audio_decoder.norm.weight')
    for i, head in enumerate(model.audio_decoder.audio_heads):
        copy_param(head.weight, f'audio_decoder.audio_heads.{i}.weight')

    for i, layer in enumerate(model.layers):
        prefix = f'layers.{i}.'
        copy_param(layer.input_layernorm.weight, prefix + 'input_layernorm.weight')
        copy_param(layer.post_attention_layernorm.weight, prefix + 'post_attention_layernorm.weight')
        copy_param(layer.self_attn.q_norm.weight, prefix + 'self_attn.q_norm.weight')
        copy_param(layer.self_attn.k_norm.weight, prefix + 'self_attn.k_norm.weight')
        load_int8_linear(layer.self_attn.qkv_proj, state, prefix + 'self_attn.qkv_proj.')
        load_int8_linear(layer.self_attn.o_proj, state, prefix + 'self_attn.o_proj.')
        load_int8_linear(layer.mlp.gate_up_proj, state, prefix + 'mlp.gate_up_proj.')
        load_int8_linear(layer.mlp.down_proj, state, prefix + 'mlp.down_proj.')

    for i, layer in enumerate(model.audio_decoder.layers):
        prefix = f'audio_decoder.layers.{i}.'
        copy_param(layer.input_layernorm.weight, prefix + 'input_layernorm.weight')
        copy_param(layer.post_attention_layernorm.weight, prefix + 'post_attention_layernorm.weight')
        load_int8_linear(layer.self_attn.qkv_proj, state, prefix + 'self_attn.qkv_proj.')
        load_int8_linear(layer.self_attn.o_proj, state, prefix + 'self_attn.o_proj.')
        load_int8_linear(layer.mlp.gate_up_proj, state, prefix + 'mlp.gate_up_proj.')
        load_int8_linear(layer.mlp.down_proj, state, prefix + 'mlp.down_proj.')

    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.Linear, RMSNorm)):
            module.to(dtype=dtype)

    if mode == 'layers':
        # Residencies: weights on CPU; activations move onto GPU layer-by-layer.
        model.to('cpu')
    else:
        # 'none' and 'kv': keep weights on GPU (kv parks cache on CPU only).
        model.to(device=device)

    model.offload_mode = mode
    model.cpu_offload = mode != 'none'
    model.offload_layers = mode == 'layers'
    model.offload_kv = mode in {'kv', 'layers'}
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model
