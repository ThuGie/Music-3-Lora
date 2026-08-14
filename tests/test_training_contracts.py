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
        cfg = JobConfig()
        self.assertEqual(cfg.train.train_crop_seconds, 16.0)
        self.assertEqual(cfg.dataset.chunk_seconds, 16.0)
        self.assertEqual(cfg.sample.duration_seconds, 16.0)

    def test_text_encode_uses_full_chunk_not_crop(self):
        from trainer.preprocess import _text_encode_seconds
        cfg = JobConfig.model_validate({
            'dataset': {'chunk_seconds': 45.0},
            'train': {'train_crop_seconds': 16.0},
        })
        self.assertEqual(_text_encode_seconds(cfg, 45.0), 45.0)
        self.assertEqual(_text_encode_seconds(cfg, 12.0), 12.0)

    def test_text_span_fingerprint_rebuilds_crop_capped_cache(self):
        from trainer.cache_meta import _fingerprint_value_equal, settings_fingerprint
        cfg = JobConfig()
        current = settings_fingerprint(cfg, 'myvoice')
        self.assertEqual(current['text_span'], 'full_chunk')
        old = {k: v for k, v in current.items() if k != 'text_span'}
        self.assertFalse(_fingerprint_value_equal(old, current, 'text_span'))

    def test_short_cond_is_treated_as_incomplete(self):
        from trainer.cache_meta import cond_is_complete
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '00000.pt'
            torch.save(torch.zeros(400, 8), path)
            self.assertFalse(cond_is_complete({'cond': str(path), 'seconds': 45.0}))
            self.assertTrue(cond_is_complete({'cond': str(path), 'seconds': 16.0}))
            self.assertFalse(cond_is_complete({
                'cond': str(path),
                'seconds': 45.0,
                'cond_frames': 400,
            }))

    def test_sample_cfg_prefers_sample_uncond_duration(self):
        from trainer.sample import align_uncond, load_cfg_uncond
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            torch.save(torch.zeros(400, 4), cache / 'uncond.pt')
            torch.save(torch.zeros(500, 4), cache / 'sample_uncond.pt')
            loaded = load_cfg_uncond(cache, 500)
            self.assertEqual(tuple(loaded.shape), (1, 500, 4))
            aligned = align_uncond(torch.zeros(400, 4), 500)
            self.assertEqual(tuple(aligned.shape), (1, 500, 4))

    def test_sidecar_edit_is_not_an_audio_change(self):
        from trainer.cache_meta import audio_fingerprint_changed, sidecar_fingerprint_changed
        old = {'mtime': 1, 'size': 10, 'sidecar_sha1': 'aaa'}
        same_audio = {'mtime': 1, 'size': 10, 'sidecar_sha1': 'bbb'}
        self.assertFalse(audio_fingerprint_changed(old, same_audio))
        self.assertTrue(sidecar_fingerprint_changed(old, same_audio))
        self.assertTrue(audio_fingerprint_changed(old, {'mtime': 2, 'size': 10, 'sidecar_sha1': 'aaa'}))

    def test_cache_text_embeddings_cannot_be_turned_off(self):
        from trainer.train import train
        cfg = JobConfig.model_validate({
            'job': {'name': 'x', 'device': 'cpu', 'output_path': '.'},
            'train': {'cache_text_embeddings': False},
        })
        with self.assertRaisesRegex(ValueError, 'cache_text_embeddings'):
            train(cfg, log=lambda _msg: None)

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
