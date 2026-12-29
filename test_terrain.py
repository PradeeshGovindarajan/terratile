import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from terrain import features, load, predict


class Tests(unittest.TestCase):
    def test_dimensions(self):
        with self.assertRaises(ValueError):
            features(Image.new("RGB", (128, 64)))

    def test_uniform_tile(self):
        m = load()
        x = features(Image.new("RGB", (64, 64)))
        self.assertTrue(np.isfinite(x).all())
        scores = predict(x, m)
        self.assertEqual(scores.shape, (4,))
        self.assertAlmostEqual(float(scores.sum()), 1, places=5)

    def test_sort(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            Image.new("RGB", (64, 64)).save(root / "tile.png")
            (root / "broken.jpg").write_bytes(b"invalid")
            cmd = [
                sys.executable,
                "terrain.py",
                d,
                "--out",
                str(root / "results.csv"),
                "--sort",
                str(root / "sorted"),
            ]
            subprocess.run(cmd, check=True, timeout=20)
            self.assertTrue((root / "sorted/Invalid/broken.jpg").is_file())
            self.assertTrue((root / "tile.png").exists())
            self.assertEqual(len(list((root / "sorted").glob("*/tile.png"))), 1)
            with (root / "results.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            self.assertNotEqual(
                subprocess.run(
                    cmd, capture_output=True, timeout=20, check=False
                ).returncode,
                0,
            )
