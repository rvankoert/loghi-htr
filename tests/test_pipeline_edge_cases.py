import os
os.environ['TF_USE_LEGACY_KERAS'] = '0'
import logging
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import tensorflow as tf
from PIL import Image

# > Local Dependencies
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from data.loader import DataLoader
from utils.text import Tokenizer


def write_png(path, width, height=32, color=255):
    Image.new("L", (width, height), color=color).save(path)


def build_dataset(dl, files, labels, weights, batch_size):
    """The exact dataset construction from data/manager.py::_create_dataset
    (minus shuffle/repeat, which are training-only)."""
    ds = tf.data.Dataset.from_tensor_slices(list(zip(files, labels, weights)))
    ds = ds.map(lambda i: dl.process_sample(i),
                num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    ds = ds.padded_batch(
        batch_size,
        padded_shapes=([None, None, 1], [None], []),
        padding_values=(tf.constant(-10, dtype=tf.float32),
                        tf.constant(0, dtype=tf.int64),
                        tf.constant(1.0, dtype=tf.float32)),
    )
    return ds


class TestPaddedBatchLastBatch(unittest.TestCase):
    """A final batch smaller than batch_size must be kept intact
    (history: c593b99 'fix case where last batch is smaller')."""

    def test_last_batch_smaller_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i in range(70):
                p = os.path.join(tmp, "img_%03d.png" % i)
                write_png(p, 64, 32)
                files.append(p)
            dl = DataLoader(tokenizer=Tokenizer(tokens=list("ab")),
                            height=64, channels=1, augmentation_model=None,
                            is_training=False, max_width=65536)
            sizes = [b[0].shape[0] for b in build_dataset(
                dl, files, ["a"] * 70, ["1.0"] * 70, batch_size=64)]
            self.assertEqual(sizes, [64, 6])
            self.assertEqual(sum(sizes), 70)


class TestCtcWidthPadding(unittest.TestCase):
    """_ensure_width_for_ctc must enforce the 16 px per label column
    invariant per sample. The `if width_diff > 0` branch in there is plain
    Python over a tensor; autograph converts it to a dynamic tf.cond. These
    tests pin that down (if autograph ever stops applying, the branch would
    be fixed at trace time and the second case below would fail)."""

    def _widths(self, tmp, first, second):
        p1 = os.path.join(tmp, "first.png")
        p2 = os.path.join(tmp, "second.png")
        write_png(p1, first[0])
        write_png(p2, second[0])
        dl = DataLoader(tokenizer=Tokenizer(tokens=list("abcdef")),
                        height=64, channels=1, augmentation_model=None,
                        is_training=False, max_width=65536)
        # The first call traces process_sample; the second reuses the same
        # concrete function (identical input spec) - exactly like a real job.
        r1 = dl.process_sample((p1, first[1], "1.0"))
        r2 = dl.process_sample((p2, second[1], "1.0"))
        return r1[0].shape[0], r2[0].shape[0]

    def test_padding_when_first_sample_needs_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            w1, w2 = self._widths(tmp, (10, "abcdef"), (400, "ab"))
            # 10x32 -> 20x64 after resize; "abcdef" needs 6 * 16 = 96 px
            self.assertEqual(w1, 96)
            # 400x32 -> 800x64; "ab" needs 32 px -> unchanged
            self.assertEqual(w2, 800)

    def test_padding_when_first_sample_wide(self):
        with tempfile.TemporaryDirectory() as tmp:
            w1, w2 = self._widths(tmp, (400, "ab"), (10, "abcdef"))
            self.assertEqual(w1, 800)
            # The second sample still needs padding even though the trace
            # was driven by a wide sample
            self.assertEqual(w2, 96)


class TestRepeatedPipelineBuilds(unittest.TestCase):
    """In-process smoke test: repeated pipeline builds over the same
    DataLoader (cached concrete function) must stay consistent."""

    def test_ten_builds_sixty_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i in range(60):
                p = os.path.join(tmp, "img_%03d.png" % i)
                # varying widths: 32, 40, 48, 56, 64 -> 64..128 after resize
                write_png(p, 32 + (i % 5) * 8, 32)
                files.append(p)
            dl = DataLoader(tokenizer=Tokenizer(tokens=list("ab")),
                            height=64, channels=1, augmentation_model=None,
                            is_training=False, max_width=65536)
            for build in range(10):
                total = 0
                for images, encoded, weights in build_dataset(
                        dl, files, ["a"] * 60, ["1.0"] * 60, batch_size=16):
                    # padded to the widest entry (64 -> 128 after resize)
                    self.assertEqual(images.shape[1:], (128, 64, 1))
                    total += images.shape[0]
                self.assertEqual(total, 60)


class TestFilenameIndexMapping(unittest.TestCase):
    """process_batches indexes the raw list with `i * batch_size + j`; the
    indices must cover every input exactly once, in order
    (history: cd8f6c3 'last lines aborted early')."""

    def test_indices_cover_all_items(self):
        for n, b in [(26126, 64), (5390, 64), (64, 64), (63, 64), (1, 64),
                     (5, 64)]:
            with self.subTest(n=n, b=b):
                seen = []
                for i in range((n + b - 1) // b):
                    size = min(b, n - i * b)  # == tf.shape(images)[0]
                    seen.extend(i * b + j for j in range(size))
                self.assertEqual(seen, list(range(n)))


if __name__ == '__main__':
    unittest.main()

