import os
os.environ['TF_USE_LEGACY_KERAS'] = '0'
import io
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

from data.loader import DataLoader, safe_decode_image, safe_decode_image_py
from utils.text import Tokenizer


def make_png_bytes(width, height, color=255, fmt="PNG", noise=False):
    """Create a real image and return its raw bytes."""
    if noise:
        arr = np.random.randint(0, 256, (height, width), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
    else:
        img = Image.new("L", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestSafeDecodeImageCallback(unittest.TestCase):
    """Unit tests for the Python callback of safe_decode_image (data/loader.py).

    This callback was changed on 2026-09-28 (a828c93) from a tf.py_function
    wrapper returning TF tensors to a tf.numpy_function wrapper receiving and
    returning numpy values. These tests pin its behaviour for valid and
    corrupted inputs.
    """

    def test_valid_png_roundtrip(self):
        png = make_png_bytes(32, 16)
        out = safe_decode_image_py(np.array(png, dtype=object), 1, False)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (16, 32, 1))

    def test_raw_bytes_input(self):
        # The callback must also accept plain Python bytes
        png = make_png_bytes(8, 8)
        out = safe_decode_image_py(png, 1, False)
        self.assertEqual(out.shape, (8, 8, 1))

    def test_garbage_bytes_fallback(self):
        out = safe_decode_image_py(b"this is definitely not an image", 1, False)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (64, 64, 1))
        self.assertTrue((out == 0).all())

    def test_empty_bytes_fallback(self):
        out = safe_decode_image_py(b"", 1, False)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (64, 64, 1))
        self.assertTrue((out == 0).all())

    def test_zero_byte_file_fallback(self):
        out = safe_decode_image_py(b"\x00" * 100, 1, False)
        self.assertEqual(out.shape, (64, 64, 1))
        self.assertTrue((out == 0).all())

    def test_rgb_converted_to_single_channel(self):
        img = Image.new("RGB", (16, 8), color=(255, 128, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out = safe_decode_image_py(np.array(buf.getvalue(), dtype=object), 1, False)
        self.assertEqual(out.shape, (8, 16, 1))
        self.assertEqual(out.dtype, np.uint8)

    def test_four_channels_keeps_alpha(self):
        # 4-channel models (e.g. generic_new_17_2023_05_25_4channel) need the
        # alpha channel of RGBA line images; it must match tf.io.decode_image.
        arr = np.random.randint(0, 256, (8, 16, 4), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        out = safe_decode_image_py(np.array(buf.getvalue(), dtype=object), 4, False)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (8, 16, 4))
        np.testing.assert_array_equal(out, arr)
        expected = tf.io.decode_image(buf.getvalue(), channels=4, expand_animations=False).numpy()
        np.testing.assert_array_equal(out, expected)

    def test_four_channels_from_rgb_gets_opaque_alpha(self):
        arr = np.random.randint(0, 256, (8, 16, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        out = safe_decode_image_py(np.array(buf.getvalue(), dtype=object), 4, False)
        self.assertEqual(out.shape, (8, 16, 4))
        expected = tf.io.decode_image(buf.getvalue(), channels=4, expand_animations=False).numpy()
        np.testing.assert_array_equal(out, expected)

    def test_three_channels_drops_alpha(self):
        arr = np.random.randint(0, 256, (8, 16, 4), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        out = safe_decode_image_py(np.array(buf.getvalue(), dtype=object), 3, False)
        self.assertEqual(out.shape, (8, 16, 3))
        expected = tf.io.decode_image(buf.getvalue(), channels=3, expand_animations=False).numpy()
        np.testing.assert_array_equal(out, expected)

    def test_jpeg_input(self):
        jpeg = make_png_bytes(32, 16, fmt="JPEG")
        out = safe_decode_image_py(np.array(jpeg, dtype=object), 1, False)
        self.assertEqual(out.shape, (16, 32, 1))


def corruption_cases():
    """A family of corrupted/invalid image payloads."""
    png = make_png_bytes(100, 32)
    return {
        "garbage_text": b"hello world this is not an image",
        "empty": b"",
        "zero_bytes": b"\x00" * 100,
        "png_8_byte_header": png[:8],
        "png_10pct_truncated": png[: len(png) // 10],
        "png_50pct_truncated": png[: len(png) // 2],
        "png_90pct_truncated": png[: int(len(png) * 0.9)],
        "png_header_plus_junk": png[:8] + b"\xff" * 64,
        "png_byte_reversed": png[::-1],
        "jpeg_truncated": make_png_bytes(100, 32, fmt="JPEG")[:20],
    }


class TestDecodeErrorTypes(unittest.TestCase):
    """Characterization: every corrupted payload that makes
    tf.io.decode_image fail must fail with tf.errors.InvalidArgumentError.

    safe_decode_image_py only catches tf.errors.InvalidArgumentError. If any
    corruption raises a different error class (e.g. DataLossError), that image
    would abort the entire pipeline instead of falling back to the 64x64 zero
    image. If this test fails, widen the except clause in data/loader.py.
    """

    def test_all_corruptions_raise_invalid_argument_error(self):
        uncaught = {}
        for name, data in corruption_cases().items():
            with self.subTest(case=name):
                try:
                    tf.io.decode_image(data, channels=1)
                except tf.errors.InvalidArgumentError:
                    pass  # the error type the fallback catches
                except tf.errors.OpError as e:
                    uncaught[name] = "%s: %s" % (type(e).__name__, str(e)[:80])
        self.assertEqual(
            uncaught, {},
            msg="Corruption types raising error classes NOT caught by "
                "safe_decode_image_py: %s" % uncaught,
        )


class TestSafeDecodeImageOp(unittest.TestCase):
    """The tf.numpy_function wrapper (safe_decode_image) must never abort the
    graph regardless of the bytes, and must always return uint8 (Tout)."""

    def test_op_never_aborts_on_corrupt_bytes(self):
        for name, data in corruption_cases().items():
            with self.subTest(case=name):
                out = safe_decode_image(
                    tf.constant(data), channels=1, expand_animations=False
                ).numpy()
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(len(out.shape), 3)
                self.assertEqual(out.shape[2], 1)

    def test_op_matches_callback_on_valid_png(self):
        png = make_png_bytes(24, 12)
        via_op = safe_decode_image(
            tf.constant(png), channels=1, expand_animations=False
        ).numpy()
        via_py = safe_decode_image_py(np.array(png, dtype=object), 1, False)
        np.testing.assert_array_equal(via_op, via_py)



class TestPipelineWithCorruptImages(unittest.TestCase):
    """End-to-end: the exact tf.data construction used in
    data/manager.py::_create_dataset with corrupt images mixed in must
    survive and produce the constant 0.5 fallback for corrupt entries
    (0.5 == 0.5 - 0/255: the 64x64 zero fallback after normalization).
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = cls._tmp.name
        cls.vocab = list("abcdefghijklmnopqrstuvwxyz 0123456789")
        cls.tokenizer = Tokenizer(tokens=cls.vocab)
        cls.order = [
            "good1", "corrupt_garbage", "good2", "corrupt_empty",
            "corrupt_truncated",
        ]
        payloads = {
            "good1": make_png_bytes(400, 32, noise=True),
            "good2": make_png_bytes(200, 32, noise=True),
            "corrupt_garbage": b"not an image at all",
            "corrupt_empty": b"",
            "corrupt_truncated": make_png_bytes(400, 32)[:20],
        }
        cls.paths = {}
        for name, data in payloads.items():
            p = os.path.join(root, name + ".png")
            with open(p, "wb") as f:
                f.write(data)
            cls.paths[name] = p

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_pipeline_survives_corrupt_images(self):
        files = [self.paths[n] for n in self.order]
        labels = ["ab"] * len(files)
        weights = ["1.0"] * len(files)
        dl = DataLoader(tokenizer=self.tokenizer, height=64, channels=1,
                        augmentation_model=None, is_training=False,
                        max_width=65536)
        ds = tf.data.Dataset.from_tensor_slices(list(zip(files, labels, weights)))
        ds = ds.map(lambda i: dl.process_sample(i),
                    num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
        ds = ds.padded_batch(
            5,
            padded_shapes=([None, None, 1], [None], []),
            padding_values=(tf.constant(-10, dtype=tf.float32),
                            tf.constant(0, dtype=tf.int64),
                            tf.constant(1.0, dtype=tf.float32)),
        )
        images, encoded, sample_weights = next(iter(ds))
        # Padded to the widest entry (400x32 -> 800x64)
        self.assertEqual(images.shape, (5, 800, 64, 1))
        self.assertEqual(images.dtype, tf.float32)

        for idx, name in enumerate(self.order):
            with self.subTest(entry=name):
                if name.startswith("corrupt"):
                    # Fallback is a 64x64 block of zeros -> 0.5 after
                    # (0.5 - x/255); the remaining columns are the -10
                    # padded-batch fill.
                    self.assertTrue(np.allclose(images[idx, :64], 0.5))
                    self.assertTrue(np.allclose(images[idx, 64:], -10.0))
                else:
                    # Noisy input must not be constant
                    self.assertGreater(float(np.std(images[idx, :, :, 0])), 0.01)
        self.assertEqual(encoded.shape, (5, 2))
        self.assertEqual(sample_weights.shape, (5,))

    def test_missing_file_aborts_pipeline_with_io_error(self):
        # Documents current behaviour: a missing file aborts the pipeline with
        # an I/O error from read_file (this is what --test_images /
        # --no_verify_image_exists exist for).
        files = [self.paths["good1"], "/nonexistent/dir/missing.png"]
        dl = DataLoader(tokenizer=self.tokenizer, height=64, channels=1,
                        augmentation_model=None, is_training=False,
                        max_width=65536)
        ds = tf.data.Dataset.from_tensor_slices(
            list(zip(files, ["ab", "cd"], ["1.0", "1.0"])))
        ds = ds.map(lambda i: dl.process_sample(i),
                    num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
        with self.assertRaises(tf.errors.OpError):
            for _ in ds:
                pass


if __name__ == '__main__':
    unittest.main()

