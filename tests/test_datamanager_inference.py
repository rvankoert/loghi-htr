import os
os.environ['TF_USE_LEGACY_KERAS'] = '0'
import logging
from pathlib import Path
import sys
import tempfile
import unittest

import tensorflow as tf


class DataManagerInferenceTest(unittest.TestCase):
    """DataManager-level tests for the inference partition - the exact path
    production jobs take: _process_raw_data -> _create_dataset("inference").

    Lines file format (data/manager.py::_process_line):
        filename [\\t sample_weight [\\t ground_truth]]
    (weight is the MIDDLE field; ground truth is the LAST field)
    """

    @classmethod
    def setUpClass(cls):
        logging.disable(logging.CRITICAL)
        cls.current_file_dir = Path(__file__).resolve().parent
        cls.project_root = (cls.current_file_dir.parent
                            if cls.current_file_dir.name == "tests"
                            else cls.current_file_dir)
        sys.path.append(str(cls.project_root / 'src'))
        from data.manager import DataManager
        cls.DataManager = DataManager
        from utils.text import Tokenizer
        cls.Tokenizer = Tokenizer
        cls.data_dir = cls.project_root / "tests" / "data"
        cls.image_paths = [str(cls.data_dir / f"test-image{i + 1}.png")
                           for i in range(3)]

    def _write_lines(self, lines):
        f = tempfile.NamedTemporaryFile(delete=False, mode="w+")
        for line in lines:
            f.write(line + "\n")
        f.close()
        return f.name

    def _config(self, list_file, **overrides):
        config = {
            "do_validate": False,
            "train_list": "",
            "validation_list": "",
            "test_list": "",
            "inference_list": list_file,
            "replace_final_layer": False,
            "use_mask": False,
            "bidirectional": False,
            "test_images": False,
            "no_verify_image_exists": False,
            "batch_size": 2,
            "normalization_file": None,
        }
        config.update(overrides)
        return config

    def _manager(self, list_file, **overrides):
        # img_size = (height, width, channels) as in initialize_data_manager
        return self.DataManager(img_size=(64, 65536, 1),
                                config=self._config(list_file, **overrides),
                                tokenizer=self.Tokenizer(tokens=list("abc")))

    def test_inference_empty_gt_becomes_to_be_determined(self):
        lines_file = self._write_lines(self.image_paths)
        try:
            dm = self._manager(lines_file)
            names, labels, weights = dm.raw_data["inference"]
            self.assertEqual(names, self.image_paths)
            self.assertEqual(labels, ["to be determined"] * 3)
            self.assertEqual(weights, ["1.0"] * 3)
        finally:
            os.remove(lines_file)

    def test_inference_column_formats(self):
        p0, p1, p2 = self.image_paths
        lines_file = self._write_lines([
            p0,                          # 1 column: path only
            p1 + "\tground truth two",    # 2 columns: path \t gt
            p2 + "\t0.5\tground truth three",  # 3 columns: path \t w \t gt
        ])
        try:
            dm = self._manager(lines_file)
            names, labels, weights = dm.raw_data["inference"]
            self.assertEqual(names, [p0, p1, p2])
            self.assertEqual(labels, ["to be determined",
                                      "ground truth two",
                                      "ground truth three"])
            self.assertEqual(weights, ["1.0", "1.0", "0.5"])
        finally:
            os.remove(lines_file)

    def test_blank_and_comment_lines_skipped(self):
        lines_file = self._write_lines(
            ["", "   ", "# a comment line", self.image_paths[0],
             self.image_paths[1]])
        try:
            dm = self._manager(lines_file)
            names, _, _ = dm.raw_data["inference"]
            self.assertEqual(names, self.image_paths[:2])
        finally:
            os.remove(lines_file)

    def test_inference_missing_image_skipped(self):
        lines_file = self._write_lines(
            self.image_paths[:2] + ["/nonexistent/dir/missing.png"])
        try:
            dm = self._manager(lines_file)
            names, _, _ = dm.raw_data["inference"]
            self.assertEqual(names, self.image_paths[:2])
        finally:
            os.remove(lines_file)

    def test_get_filename_and_ground_truth_mapping(self):
        lines_file = self._write_lines(self.image_paths)
        try:
            dm = self._manager(lines_file)
            for i in range(3):
                self.assertEqual(dm.get_filename("inference", i),
                                 self.image_paths[i])
                self.assertEqual(dm.get_ground_truth("inference", i),
                                 "to be determined")
        finally:
            os.remove(lines_file)

    def test_inference_dataset_iteration(self):
        lines_file = self._write_lines(self.image_paths)
        try:
            dm = self._manager(lines_file)
            ds = dm.datasets["inference"]
            # element spec: (image, encoded label, sample weight).
            # padded_batch declares [None, None, 1], so only the channel
            # dim is static in the spec; width/height are dynamic and
            # checked per batch below (height is 64 in practice).
            spec = ds.element_spec
            self.assertEqual(spec[0].dtype, tf.float32)
            self.assertEqual(spec[0].shape.as_list()[-1], 1)
            self.assertEqual(spec[1].dtype, tf.int64)
            self.assertEqual(spec[2].dtype, tf.float32)
            # 3 samples, batch_size 2 -> batch sizes [2, 1]
            sizes = []
            for images, labels, weights in ds:
                sizes.append(images.shape[0])
                self.assertEqual(images.shape[2], 64)
                self.assertEqual(images.shape[3], 1)
                self.assertGreater(images.shape[1], 0)
                # "to be determined" = 16 characters -> 16 encoded tokens
                self.assertEqual(labels.shape, (images.shape[0], 16))
                self.assertEqual(weights.shape, (images.shape[0],))
            self.assertEqual(sizes, [2, 1])
        finally:
            os.remove(lines_file)


if __name__ == '__main__':
    unittest.main()

