"""Fallback Music 3 LoRA loader if native LoraLoader misses DiT keys."""

from __future__ import annotations

import folder_paths
from safetensors.torch import load_file


class MiniMaxMusic3LoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            'required': {
                'model': ('MODEL',),
                'lora_name': (folder_paths.get_filename_list('loras'),),
                'strength': ('FLOAT', {'default': 0.85, 'min': -2.0, 'max': 2.0, 'step': 0.01}),
            }
        }

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'load'
    CATEGORY = 'MiniMax Music 3'
    DESCRIPTION = (
        'Fallback loader for Music 3 DiT LoRAs trained by MiniMax-Music3-LoRA. '
        'Prefer stock LoraLoader; use this only if it reports missing keys.'
    )

    def load(self, model, lora_name, strength):
        import comfy.sd
        import comfy.utils

        path = folder_paths.get_full_path('loras', lora_name)
        lora = comfy.utils.load_torch_file(path, safe_load=True)
        remapped = {}
        for key, value in lora.items():
            name = key
            if name.startswith('lora_unet_'):
                name = 'diffusion_model.' + name[len('lora_unet_'):].replace('_', '.')
                name = name.replace('.lora.down.weight', '.lora_down.weight').replace('.lora.up.weight', '.lora_up.weight')
            remapped[name] = value
        model_lora, _clip = comfy.sd.load_lora_for_models(model, None, remapped, strength, 0.0)
        return (model_lora,)


NODE_CLASS_MAPPINGS = {
    'MiniMaxMusic3LoraLoader': MiniMaxMusic3LoraLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    'MiniMaxMusic3LoraLoader': 'MiniMax Music 3 LoRA Loader',
}
