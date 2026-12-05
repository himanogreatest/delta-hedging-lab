import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from delta_hedging_lab.theme import load_theme, save_theme, theme_file


class ThemeTests(unittest.TestCase):
    def test_existing_preference_migrates_and_new_preference_wins(self):
        with TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"LOCALAPPDATA": directory}):
                path = theme_file()
            self.assertEqual(path, Path(directory) / "DeltaHedgingLab" / "theme.txt")
            self.assertEqual(load_theme(path), "light")
            old = Path(directory) / "NVDAHedgingDesktop" / "theme.txt"
            save_theme(old, "dark")
            self.assertEqual(load_theme(path), "dark")
            self.assertEqual(path.read_text(encoding="utf-8").strip(), "dark")
            save_theme(path, "light")
            self.assertEqual(load_theme(path), "light")
