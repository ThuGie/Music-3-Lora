import unittest
from pathlib import Path

from trainer.paths import APP_ROOT, public_path, relativize_app_setting, resolve_app_path


class AppPathTests(unittest.TestCase):
    def test_defaults_stay_repo_relative(self):
        self.assertEqual(relativize_app_setting('', './datasets'), './datasets')
        self.assertEqual(relativize_app_setting('datasets', './datasets'), './datasets')
        self.assertEqual(relativize_app_setting('.\\datasets', './datasets'), './datasets')

    def test_absolute_app_folder_becomes_relative(self):
        absolute = APP_ROOT / 'datasets' / 'voice'
        self.assertEqual(public_path(absolute), './datasets/voice')
        self.assertEqual(relativize_app_setting(str(absolute), './datasets'), './datasets/voice')

    def test_outside_repo_stays_absolute(self):
        outside = Path(r'C:\diffusioncomfy\models')
        self.assertEqual(public_path(outside), str(outside))

    def test_resolve_does_not_depend_on_cwd(self):
        resolved = resolve_app_path('./datasets/voice')
        self.assertEqual(resolved, (APP_ROOT / 'datasets' / 'voice').resolve())


if __name__ == '__main__':
    unittest.main()
