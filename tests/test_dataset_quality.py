import tempfile
import unittest
import wave
from pathlib import Path

from trainer.captions import dump_clip_txt, parse_clip_txt
from trainer.config import JobConfig
from trainer.dataset_quality import (
    group_holdout_indices,
    resolve_dataset_trigger,
    source_group_for,
    summarize_dataset,
)


class DatasetQualityTests(unittest.TestCase):
    def test_sidecar_round_trips_source_group(self):
        meta = parse_clip_txt(
            'caption: close mic\ncustom_tag: myvoice\nsource_group: song-a\nlyrics:\n[Verse]\nhello\n'
        )
        self.assertEqual(meta['custom_tag'], 'myvoice')
        self.assertEqual(meta['source_group'], 'song-a')
        self.assertIn('source_group: song-a', dump_clip_txt(meta))

    def test_default_source_group_is_filename_not_a_folder_path(self):
        path = Path(r'C:\Users\someone\datasets\voice\take-03.mp3')
        self.assertEqual(source_group_for(path, {}), 'take-03')
        self.assertEqual(source_group_for(path, {'source_group': 'song-01'}), 'song-01')

    def test_conflicting_triggers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Conflicting dataset triggers'):
            resolve_dataset_trigger([
                {'custom_tag': 'voice_a'},
                {'custom_tag': 'voice_b'},
            ], 'fallback')

    def test_summary_warns_for_one_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / 'song.mp3']
            summary, warnings = summarize_dataset(
                files,
                [{'custom_tag': 'myvoice'}],
                durations=[45.0],
                chunk_seconds=45.0,
                overlap_seconds=2.0,
                crop_seconds=0.0,
            )
        self.assertEqual(summary['source_groups'], 1)
        self.assertEqual(summary['estimated_chunks'], 2)
        self.assertTrue(any('one source group' in warning for warning in warnings))
        self.assertTrue(any('full long chunks' in warning for warning in warnings))

    def test_summary_warns_when_crop_is_shorter_than_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / 'a.mp3', Path(tmp) / 'b.mp3', Path(tmp) / 'c.mp3']
            summary, warnings = summarize_dataset(
                files,
                [{'custom_tag': 'myvoice'}] * 3,
                durations=[32.0, 32.0, 32.0],
                chunk_seconds=45.0,
                overlap_seconds=2.0,
                crop_seconds=16.0,
            )
        self.assertEqual(summary['chunk_seconds'], 45.0)
        self.assertTrue(any('full 45s tile' in warning for warning in warnings))

    def test_holdout_keeps_source_groups_intact(self):
        records = []
        for group in ('song-a', 'song-b', 'song-c', 'song-d'):
            for chunk in range(2):
                records.append({
                    'audio': f'{group}.mp3',
                    'source_group': group,
                    'chunk': chunk,
                })
        train, holdout = group_holdout_indices(records, 0.2, 42)
        self.assertTrue(train)
        self.assertTrue(holdout)
        self.assertEqual(sorted(train + holdout), list(range(len(records))))
        train_groups = {records[i]['source_group'] for i in train}
        holdout_groups = {records[i]['source_group'] for i in holdout}
        self.assertTrue(train_groups.isdisjoint(holdout_groups))
        self.assertEqual(len(holdout), 2)

    def test_holdout_is_disabled_without_three_groups(self):
        records = [
            {'audio': 'one.mp3', 'source_group': 'one'},
            {'audio': 'two.mp3', 'source_group': 'two'},
        ]
        train, holdout = group_holdout_indices(records, 0.2, 42)
        self.assertEqual(train, [0, 1])
        self.assertEqual(holdout, [])

    def test_preprocess_rejects_conflicting_triggers_before_model_work(self):
        from trainer.preprocess import preprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'dataset'
            folder.mkdir()
            for name, trigger in (('one.wav', 'voice_a'), ('two.wav', 'voice_b')):
                path = folder / name
                with wave.open(str(path), 'wb') as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(44100)
                    audio.writeframes(b'\x00\x00' * 4410)
                path.with_suffix('.txt').write_text(
                    f'custom_tag: {trigger}\nlyrics:\n[Verse]\nhello\n',
                    encoding='utf-8',
                )
            config = JobConfig.model_validate({
                'job': {'name': 'conflict', 'device': 'cpu', 'output_path': str(Path(tmp) / 'out')},
                'dataset': {'folder': str(folder)},
            })
            with self.assertRaisesRegex(ValueError, 'Conflicting dataset triggers'):
                preprocess(config, log=lambda _msg: None)


if __name__ == '__main__':
    unittest.main()
