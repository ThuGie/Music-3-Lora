"""Copy the expanded Music 3 + LoRA workflow and fallback node into ComfyUI."""

from __future__ import annotations

import shutil
from pathlib import Path

from trainer.paths import APP_ROOT, load_settings


def install_comfy_artifacts() -> list[str]:
    settings = load_settings()
    notes = []
    src_workflow = APP_ROOT / 'workflows' / 'music3_lora.json'
    workflows = (settings.get('workflows_copy_dir') or '').strip()
    if src_workflow.exists() and workflows:
        dest_dir = Path(workflows)
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / 'music3_lora.json'
            shutil.copy2(src_workflow, dest)
            notes.append(f'Workflow copied to {dest}')
        except OSError as err:
            notes.append(f'Could not copy workflow: {err}')

    src_node = APP_ROOT / 'comfy_nodes' / 'ComfyUI-MiniMax-Music3-LoRA'
    custom = (settings.get('custom_nodes_dir') or '').strip()
    if src_node.exists() and custom:
        dest_node = Path(custom) / 'ComfyUI-MiniMax-Music3-LoRA'
        try:
            if dest_node.exists():
                shutil.copy2(src_node / 'nodes.py', dest_node / 'nodes.py')
                shutil.copy2(src_node / '__init__.py', dest_node / '__init__.py')
            else:
                shutil.copytree(src_node, dest_node)
            notes.append(f'Fallback node at {dest_node}')
        except OSError as err:
            notes.append(f'Could not copy custom node: {err}')

    lora_dir = (settings.get('lora_copy_dir') or '').strip()
    if lora_dir:
        try:
            Path(lora_dir).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    return notes
