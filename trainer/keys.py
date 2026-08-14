"""Music 3 DiT / DAV / flow-matching conventions reverse-engineered from ComfyUI.

Source of truth (ComfyUI master, not the older Desktop tree):
  comfy/ldm/minimax_music/dit.py
  comfy/ldm/minimax_music/dav.py
  comfy/model_base.py          MiniMaxMusic3.process_timestep = 1 - t
  comfy/supported_models.py    ModelType.FLOW, sampling_settings.multiplier = 1.0
  comfy/model_sampling.py      CONST + ModelSamplingDiscreteFlow
  comfy/latent_formats.py      MiniMaxMusic3: 128 ch, temporal downscale 512

Do not train the INT8 convrot DiT. LoRA keys must match the fp16 DiT module names
so stock ComfyUI LoraLoader can patch UNETLoader output.
"""

from __future__ import annotations

DIT_PREFIXES = (
    'diffusion_model.',
    'model.diffusion_model.',
    'model.',
)

# Linear names inside MiniMaxMusic3DiT that LoRA should target by default.
DEFAULT_LORA_TARGETS = [
    'to_qkv',
    'to_out',
    'ff.ff.0.proj',
    'ff.ff.2',
]

# 1x1 convs around the transformer — optional extra targeting.
OPTIONAL_LORA_TARGETS = [
    'preprocess_conv',
    'postprocess_conv',
    'project_in',
    'project_out',
    'latent_conditioners',
    'to_timestep_embed',
]

UNSUPPORTED_DIT_HINTS = (
    'int8',
    'convrot',
    'int8_convrot',
)

# DAV decoder is 512x temporal. Comfy latent_length() uses 44.1 kHz:
#   latent_frames = audio_frames * 44100/24000 * 960/512
#   audio_frames = duration * 25
# which equals duration * 44100 / 512. Plan mentioned 32 kHz (H3 / other MiniMax);
# Music 3 DAV in ComfyUI is 44.1 kHz stereo.
DAV_SAMPLE_RATE = 44100
DAV_HOP = 512
DAV_LATENT_CHANNELS = 128
DAV_FOLDED_CHANNELS = 64
AUDIO_FRAMES_PER_SECOND = 25
MAX_CONDITION_FRAMES = 200
CONDITION_HOP_FRAMES = 100

# CONST flow-matching (ComfyUI ModelType.FLOW):
#   x_t = sigma * noise + (1 - sigma) * x0
#   timestep fed to DiT = process_timestep(sigma) = 1 - sigma  (multiplier=1)
#   denoised = x_t - model_output * sigma
#   => model_output target is velocity (noise - x0)
# DiT.forward already returns -diffusion_transformer(...).
FLOW_MULTIPLIER = 1.0


def latent_length(audio_frames: int) -> int:
    return max(1, int(audio_frames * 44100 / 24000 * 960 / 512))


def seconds_to_latent_frames(seconds: float, sample_rate: int = DAV_SAMPLE_RATE) -> int:
    return max(1, int(round(seconds * sample_rate / DAV_HOP)))


def seconds_to_audio_frames(seconds: float) -> int:
    return max(1, int(round(seconds * AUDIO_FRAMES_PER_SECOND)))


def strip_dit_prefix(key: str) -> str:
    for prefix in DIT_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def is_int8_dit_path(path: str) -> bool:
    lowered = path.replace('\\', '/').lower()
    return any(hint in lowered for hint in UNSUPPORTED_DIT_HINTS)


def comfy_lora_key(module_path: str, suffix: str) -> str:
    """ComfyUI LoraLoader looks up `{diffusion_model.path}.lora_down.weight`."""
    clean = module_path.removeprefix('diffusion_model.')
    return f'diffusion_model.{clean}.{suffix}'


def inspect_state_dict_keys(state_dict: dict) -> dict:
    keys = [strip_dit_prefix(k) for k in state_dict]
    linear_like = [
        k for k in keys
        if k.endswith('.weight') and any(
            t in k for t in DEFAULT_LORA_TARGETS + OPTIONAL_LORA_TARGETS
        )
    ]
    return {
        'count': len(state_dict),
        'sample': sorted(keys)[:40],
        'lora_candidate_weights': sorted(linear_like)[:80],
        'has_to_qkv': any('to_qkv.weight' in k for k in keys),
        'has_decoder': any(k.startswith('decoder.') or 'dec_in_proj' in k for k in keys),
        'has_encoder': any('encoder' in k.lower() for k in keys),
    }
