import os
os.environ['TF_USE_LEGACY_KERAS'] = '0'
import logging
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import numpy as np
import tensorflow as tf
from PIL import Image

# > Local Dependencies
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from data.loader import DataLoader
from utils.text import Tokenizer

VOCAB = list("abcdefghijklmnopqrstuvwxyz 0123456789")


def write_png(path, width, height=32, color=255, noise=False):
    if noise:
        Image.fromarray(np.random.randint(0, 256, (height, width),
                                          dtype=np.uint8), mode="L").save(path)
    else:
        Image.new("L", (width, height), color=color).save(path)


def make_images(tmp, count, widths):
    paths = []
    for i in range(count):
        p = os.path.join(tmp, "img_%04d.png" % i)
        write_png(p, widths[i % len(widths)], noise=(i % 3 == 0))
        paths.append(p)
    return paths


def build_dataset(dl, files, labels, weights, batch_size, prefetch=True):
    """The production dataset construction
    (data/manager.py::_create_dataset, inference variant)."""
    ds = tf.data.Dataset.from_tensor_slices(list(zip(files, labels, weights)))
    ds = ds.map(lambda i: dl.process_sample(i),
                num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    ds = ds.padded_batch(
        batch_size,
        padded_shapes=([None, None, 1], [None], []),
        padding_values=(tf.constant(-10, dtype=tf.float32),
                        tf.constant(0, dtype=tf.int64),
                        tf.constant(1.0, dtype=tf.float32)),
        drop_remainder=False)
    if prefetch:
        ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


class TestBatchFetchFirstTouch(unittest.TestCase):
    """The StridedSlice race always surfaces at the same spot: right after
    `next(dataset)` returns a batch, at the first dynamic op on the batch
    tensors (`current_batch_size = tf.shape(images)[0]` in
    src/modes/utils.py::process_batches). These tests stress exactly that
    fetch->first-touch transition across many batches, batch sizes, pipeline
    rebuilds, and prefetch on/off.

    They pin the correct behaviour of the sequence and act as a stress
    probe: if the race ever triggers in-process, it will show up here.
    """

    @classmethod
    def setUpClass(cls):
        logging.disable(logging.CRITICAL)
        cls.tokenizer = Tokenizer(tokens=VOCAB)

    def _new_loader(self):
        return DataLoader(tokenizer=self.tokenizer, height=64, channels=1,
                          augmentation_model=None, is_training=False,
                          max_width=65536)

    def _iterate_with_touch(self, dl, files, batch_size, prefetch=True):
        """Full iteration doing the production first-touch sequence on every
        batch (unpack, static shape, tf.shape, range(size) indexing)."""
        ds = build_dataset(dl, files, ["ab"] * len(files),
                           ["1.0"] * len(files), batch_size, prefetch)
        sizes = []
        for i, (images, labels, sample_weights) in enumerate(ds):
            # === exact production sequence (process_batches) ===
            images.shape  # static shape access (logged at line 105)
            current_batch_size = tf.shape(images)[0]  # line 106, race spot
            size = int(current_batch_size)
            for j in range(size):  # the filenames list comprehension
                _ = i * batch_size + j
            # =====================================================
            self.assertEqual(images.shape[0], size)
            self.assertEqual(images.shape[2], 64)
            self.assertEqual(images.shape[3], 1)
            self.assertEqual(labels.shape[0], size)
            self.assertEqual(sample_weights.shape, (size,))
            sizes.append(size)
        return sizes

    def test_fetch_touch_all_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = make_images(tmp, 200, [16, 48, 128, 320, 640])
            sizes = self._iterate_with_touch(self._new_loader(), files, 16)
            self.assertEqual(len(sizes), 13)  # 12*16 + 8
            self.assertEqual(sizes[-1], 8)
            self.assertEqual(sum(sizes), 200)

    def test_varied_batch_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = make_images(tmp, 100, [32, 256, 512])
            for batch_size in (1, 7, 48, 64):  # 48 = production retry value
                with self.subTest(batch_size=batch_size):
                    sizes = self._iterate_with_touch(self._new_loader(),
                                                     files, batch_size)
                    self.assertEqual(sum(sizes), 100)

    def test_repeated_fresh_pipelines(self):
        # A fresh DataLoader per round => a fresh tf.function trace, like the
        # first batch of a fresh process.
        with tempfile.TemporaryDirectory() as tmp:
            files = make_images(tmp, 96, [64, 128, 1000])
            for round_no in range(5):
                with self.subTest(round=round_no):
                    sizes = self._iterate_with_touch(self._new_loader(),
                                                     files, 32)
                    self.assertEqual(sizes, [32, 32, 32])

    def test_extreme_widths(self):
        # Stresses dynamic batch-max padding at the batch boundaries.
        with tempfile.TemporaryDirectory() as tmp:
            files = make_images(tmp, 7, [1, 2, 8, 64, 256, 1024, 3000])
            sizes = self._iterate_with_touch(self._new_loader(), files, 3)
            self.assertEqual(sizes, [3, 3, 1])

    def test_tiny_datasets(self):
        for n in (1, 2, 3):
            with self.subTest(n=n), tempfile.TemporaryDirectory() as tmp:
                files = make_images(tmp, n, [100])
                sizes = self._iterate_with_touch(self._new_loader(),
                                                 files, 64)
                self.assertEqual(sizes, [n])

    def test_prefetch_off(self):
        # Diagnostic A/B knob: the same full iteration without prefetch.
        with tempfile.TemporaryDirectory() as tmp:
            files = make_images(tmp, 200, [16, 48, 128, 320, 640])
            ds = build_dataset(self._new_loader(), files,
                               ["ab"] * 200, ["1.0"] * 200, 16,
                               prefetch=False)
            total = 0
            for images, labels, weights in ds:
                current_batch_size = tf.shape(images)[0]
                total += int(current_batch_size)
            self.assertEqual(total, 200)

    def test_dual_iterators_concurrent(self):
        # Non-production amplifier: two threads, two fresh iterators over
        # the same dataset, each doing the full fetch->first-touch sequence.
        with tempfile.TemporaryDirectory() as tmp:
            files = make_images(tmp, 128, [32, 128, 512])
            ds = build_dataset(self._new_loader(), files,
                               ["ab"] * 128, ["1.0"] * 128, 16)

            def worker(results, errors):
                try:
                    total = 0
                    for images, labels, weights in ds:
                        current_batch_size = tf.shape(images)[0]
                        total += int(current_batch_size)
                    results.append(total)
                except Exception as e:  # noqa: BLE001 - report any failure
                    errors.append(e)

            outcomes, errors = [], []
            threads = [threading.Thread(target=worker,
                                        args=(outcomes, errors))
                       for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=300)
            self.assertFalse(any(t.is_alive() for t in threads),
                             "iteration thread hung")
            self.assertEqual(errors, [], "concurrent iteration raised: %r"
                             % errors)
            self.assertEqual(outcomes, [128, 128])


if __name__ == '__main__':
    unittest.main()

