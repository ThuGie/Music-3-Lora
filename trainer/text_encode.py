"""Encode caption+lyrics with MiniMax Music 3 Hybrid-LM (standalone, no ComfyUI)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from trainer.keys import AUDIO_FRAMES_PER_SECOND
from trainer.music3.constants import AR_CFG_SCALE, AR_CFG_TOP_K
from trainer.music3.hybrid_ar import load_hybrid_ar
from trainer.music3.prompt import SPECIAL_TOKEN_IDS, build_prompt


def _load_state(path: str) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    with safe_open(path, framework='pt', device='cpu') as handle:
        for key in handle.keys():
            state[key] = handle.get_tensor(key)
    return state


class MiniMaxTextEncoder:
    def __init__(
        self,
        path: str,
        device: str = 'cuda',
        cpu_offload: bool | str | None = None,
        _unused_comfyui_root: str | None = None,
    ):
        if not Path(path).exists():
            raise FileNotFoundError(
                f'Music 3 text encoder not found: {path}\n'
                'Set Settings → text encoder path to the Hybrid-LM safetensors. '
                'ComfyUI Python source is not required — only the weight file.'
            )
        self.device = device if torch.cuda.is_available() and str(device).startswith('cuda') else 'cpu'
        state = _load_state(path)
        tokenizer_tensor = state.get('tokenizer_json')
        if tokenizer_tensor is None:
            raise RuntimeError('Text encoder checkpoint is missing tokenizer_json')
        tokenizer_json = tokenizer_tensor.detach().cpu().numpy().tobytes().decode('utf-8')
        self.tokenizer = Tokenizer.from_str(tokenizer_json)
        for token, expected in SPECIAL_TOKEN_IDS.items():
            if self.tokenizer.token_to_id(token) != expected:
                raise ValueError(f'MiniMax Music 3 tokenizer mismatch for {token}')
        self.model = load_hybrid_ar(
            state,
            device=self.device,
            dtype=torch.bfloat16,
            cpu_offload=cpu_offload,
        )
        self.offload_mode = getattr(self.model, 'offload_mode', 'none')
        self.cpu_offload = bool(getattr(self.model, 'cpu_offload', False))
        del state

    @torch.inference_mode()
    def encode(
        self,
        caption: str,
        lyrics: str,
        seed: int,
        duration_seconds: float,
        cfg_scale: float = AR_CFG_SCALE,
        top_k: int = AR_CFG_TOP_K,
        on_progress=None,
        should_stop=None,
    ) -> torch.Tensor:
        prompt = build_prompt(caption, lyrics)
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        max_frames = max(1, int(round(duration_seconds * AUDIO_FRAMES_PER_SECOND)))
        if on_progress:
            on_progress({
                'phase': 'start',
                'frame': 0,
                'frames': max_frames,
                'duration_seconds': duration_seconds,
                'cpu_offload': self.cpu_offload,
                'offload_mode': getattr(self, 'offload_mode', 'none'),
            })
        hidden = self.model.generate(
            input_ids,
            seed=seed,
            max_audio_frames=max_frames,
            device=self.device,
            cfg_scale=cfg_scale,
            top_k=top_k,
            on_progress=on_progress,
            should_stop=should_stop,
        )
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        return hidden.detach().cpu()

    def close(self):
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
