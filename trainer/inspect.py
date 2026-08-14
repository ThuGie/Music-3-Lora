"""Dump DiT / DAV keys from local ComfyUI weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from trainer.keys import inspect_state_dict_keys
from trainer.paths import load_settings


def load_any(path: Path) -> dict:
    if path.suffix == '.safetensors':
        return load_file(str(path))
    blob = torch.load(str(path), map_location='cpu', weights_only=True)
    return blob if isinstance(blob, dict) else blob.get('state_dict', blob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dit', default='')
    parser.add_argument('--vae', default='')
    args = parser.parse_args()
    settings = load_settings()
    dit = Path(args.dit or settings['dit_path'])
    vae = Path(args.vae or settings['vae_path'])
    report = {}
    if dit.exists():
        report['dit'] = inspect_state_dict_keys(load_any(dit))
        report['dit']['path'] = str(dit)
    else:
        report['dit'] = {'missing': str(dit), 'url': settings['model_urls']['dit']}
    if vae.exists():
        report['vae'] = inspect_state_dict_keys(load_any(vae))
        report['vae']['path'] = str(vae)
    else:
        report['vae'] = {'missing': str(vae), 'url': settings['model_urls']['vae']}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
