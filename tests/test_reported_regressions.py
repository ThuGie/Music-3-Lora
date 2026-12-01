import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from trainer.config import JobConfig
from trainer.install_comfy import install_comfy_artifacts
from trainer.lora import LoRALinear
from trainer.models import ALL_MODEL_FILES
from trainer.music3.hybrid_ar import MiniMaxMusic3HybridAR
from trainer.resume import LoRAEMA


class ReportedRegressions(unittest.TestCase):
    def test_job_paths_match_models_root_and_preserve_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            override = root / 'custom.safetensors'
            override.touch()
            config = JobConfig()
            config.model.dit_path = str(override)
            config.apply_settings_defaults({'models_root': tmp})
            self.assertEqual(config.model.dit_path, str(override))
            for key in ('text_encoder', 'vae'):
                spec = ALL_MODEL_FILES[key]
                self.assertEqual(getattr(config.model, spec['settings_key']), str(root / spec['filename']))
            self.assertEqual(config.model.dav_encoder_path, '')
            dav = root / ALL_MODEL_FILES['dav_encoder']['filename']
            dav.parent.mkdir()
            dav.touch()
            config.apply_settings_defaults({'models_root': tmp})
            self.assertEqual(config.model.dav_encoder_path, str(dav))

    def test_blank_comfy_destinations_do_not_copy_or_create_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workflow = root / 'workflows' / 'music3_lora.json'
            workflow.parent.mkdir()
            workflow.write_text('{}')
            node = root / 'comfy_nodes' / 'ComfyUI-MiniMax-Music3-LoRA'
            node.mkdir(parents=True)
            settings = {'workflows_copy_dir': '', 'custom_nodes_dir': '  ', 'lora_copy_dir': None}
            with (
                patch('trainer.install_comfy.APP_ROOT', root),
                patch('trainer.install_comfy.load_settings', return_value=settings),
                patch('trainer.install_comfy.shutil.copy2') as copy_file,
                patch('trainer.install_comfy.shutil.copytree') as copy_tree,
                patch('trainer.install_comfy.Path.mkdir') as mkdir,
            ):
                self.assertEqual(install_comfy_artifacts(), [])
                copy_file.assert_not_called()
                copy_tree.assert_not_called()
                mkdir.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for CPU-to-GPU EMA restore')
    def test_ema_restores_cpu_checkpoint_into_cuda_shadows(self):
        model = LoRALinear(torch.nn.Linear(2, 2, device='cuda'), rank=1, alpha=1, dropout=0)
        ema = LoRAEMA(model, decay=0.5)
        checkpoint = {key: torch.full_like(shadow, 2, device='cpu') for key, shadow in ema.shadow.items()}
        with torch.no_grad():
            model.lora_down.weight.fill_(4)
            model.lora_up.weight.fill_(4)
        ema.restore_from(checkpoint)
        ema.update(model)
        for shadow in ema.shadow.values():
            self.assertTrue(shadow.is_cuda)
            torch.testing.assert_close(shadow, torch.full_like(shadow, 3))

    def test_ar_stop_excludes_stop_frame_and_repeats_last_valid_frame(self):
        self._check_ar('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for pinned stop-token copy')
    def test_cuda_ar_stop_excludes_stop_frame_and_repeats_last_valid_frame(self):
        self._check_ar('cuda')

    def _check_ar(self, device):
        cases = [
            ([1, 2, 3, 0], [1, 2, 2, 2]),
            ([0], [0, 0, 0, 0]),
            ([1, 2, 3, 4, 5], [1, 2, 3, 4]),
        ]
        for tokens, expected in cases:
            with self.subTest(tokens=tokens):
                hidden = torch.zeros((2, 1, 2), dtype=torch.bfloat16, device=device)
                model = SimpleNamespace(
                    embed_tokens_prefill=Mock(return_value=hidden),
                    offload_layers=False,
                    cpu_offload=False,
                    offload_mode='none',
                    num_codebooks=2,
                    lm_head_pruned=Mock(return_value=hidden),
                    _forward_tokens=Mock(return_value=(hidden, None)),
                    _guided_c0=Mock(),
                    _embed_c0=Mock(),
                    _depth_codes=lambda last, c0, *args: (c0, c0[:1, None].expand(1, 2).to(last)),
                    _embed_audio_frame=Mock(),
                )
                codes = [torch.tensor([token], device=device) for token in tokens]
                with patch('trainer.music3.hybrid_ar.sample_topk', side_effect=codes) as sample:
                    result = MiniMaxMusic3HybridAR.generate(
                        model, torch.ones((1, 3), dtype=torch.long), 42, 4, device,
                    )
                self.assertEqual(sample.call_count, len(tokens))
                self.assertEqual(tuple(result.shape), (4, 4))
                self.assertEqual(result[:, -1].tolist(), expected)
