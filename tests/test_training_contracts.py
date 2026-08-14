import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from trainer.config import JobConfig
from trainer.models import download_one, ensure_music3_models, model_status
from trainer.resume import apply_lora_and_optimizer, load_train_state, save_train_state
from trainer.train import _recommended_lora


class TrainingContractTests(unittest.TestCase):
    def test_new_jobs_use_voice_identity_crop_default(self):
        self.assertEqual(JobConfig().train.train_crop_seconds, 16.0)

    def test_python_rng_is_saved_and_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train_state.pt'
            parameter = torch.nn.Parameter(torch.ones(1))
            optimizer = torch.optim.AdamW([parameter], lr=1e-3)
            random.seed(123)
            save_train_state(
                path,
                step=1,
                optimizer=optimizer,
                best_loss=1.0,
                best_step=1,
                recent_losses=[1.0],
            )
            expected = random.random()
            random.random()
            state = load_train_state(path)
            apply_lora_and_optimizer(None, optimizer, None, state, log=lambda _msg: None)
            self.assertEqual(random.random(), expected)

    def test_best_is_promoted_to_canonical_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            last = Path(tmp) / 'last.safetensors'
            best = Path(tmp) / 'best.safetensors'
            last.write_bytes(b'last')
            best.write_bytes(b'best')
            self.assertEqual(_recommended_lora(last, best, True), best)
            self.assertEqual(_recommended_lora(last, best, False), last)

    def test_missing_models_require_explicit_download_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = {
                'models_root': tmp,
                'model_urls': {},
                'dit_path': '',
                'text_encoder_path': '',
                'vae_path': '',
                'dav_encoder_path': '',
            }
            with patch('trainer.models.load_settings', return_value=settings):
                status = model_status()
                self.assertFalse(status['ready'])
                with self.assertRaisesRegex(FileNotFoundError, 'explicit'):
                    ensure_music3_models(log=lambda _msg: None)

    def test_optional_dav_download_uses_native_models_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = {
                'models_root': tmp,
                'model_urls': {},
                'dit_path': '',
                'text_encoder_path': '',
                'vae_path': '',
                'dav_encoder_path': '',
            }

            def fake_download(*, repo_id, filename, local_dir, **_kwargs):
                self.assertEqual(repo_id, 'MiniMaxAI/MiniMax-Music3')
                destination = Path(local_dir) / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b'x' * 2048)
                return str(destination)

            with patch('trainer.models.load_settings', return_value=settings):
                with patch('huggingface_hub.hf_hub_download', side_effect=fake_download):
                    path = download_one('dav_encoder', log=lambda _msg: None)
            self.assertEqual(path, Path(tmp) / 'vae' / 'dav.pth')
            self.assertEqual(path.stat().st_size, 2048)


if __name__ == '__main__':
    unittest.main()
