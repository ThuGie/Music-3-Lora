"""MiniMax Music 3 helpers (standalone — no ComfyUI imports)."""

from trainer.music3.constants import AR_CFG_SCALE, AR_CFG_TOP_K, AR_HIDDEN_SIZE, MAX_AUDIO_FRAMES
from trainer.music3.prompt import build_prompt, clean_caption, normalize_lyrics

__all__ = [
    'AR_CFG_SCALE',
    'AR_CFG_TOP_K',
    'AR_HIDDEN_SIZE',
    'MAX_AUDIO_FRAMES',
    'build_prompt',
    'clean_caption',
    'normalize_lyrics',
]
