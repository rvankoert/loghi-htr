"""Tests for the ground-truth error checker tool.

These tests exercise every checker category using the existing sample data in
``tests/data/`` plus synthetic temp files for edge cases.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Ensure the src directory is on sys.path so we can import tools.*
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from tools.gt_error_checker import (  # noqa: E402
    Issue,
    ParsedEntry,
    PredictionEntry,
    build_parser,
    check_duplicates_and_leakage,
    check_format_and_files,
    check_labels,
    check_model_loss,
    check_predictions,
    check_statistics,
    compute_cer,
    load_predictions,
    load_vocabulary,
    main,
    write_report,
    _normalize_text,
    _load_normalization,
    _run_model_inference,
)

DATA_DIR = _PROJECT_ROOT / "tests" / "data"

# Paths to test images that ship with the repo
_IMG1 = str(DATA_DIR / "test-image1.png")
_IMG2 = str(DATA_DIR / "test-image2.png")
_IMG3 = str(DATA_DIR / "test-image3.png")


def _tmp_file(content: str) -> str:
    """Write *content* to a named temp file and return the path."""
    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8")
    f.write(content)
    f.close()
    return f.name


def _tmp_json_path() -> str:
    """Return a path for a temporary JSON file (not yet created)."""
    f = tempfile.NamedTemporaryFile(
        suffix=".json", delete=False)
    path = f.name
    f.close()
    os.unlink(path)
    return path


class TestFormatAndFileChecks(unittest.TestCase):
    """check_format_and_files – field counts, sample weights, file existence."""

    def test_good_lines(self):
        path = _tmp_file(
            f"{_IMG1}\tHello world\n"
            f"{_IMG2}\t1.5\tWeighted label\n"
        )
        issues = []
        entries = check_format_and_files([path], check_images=False,
                                         issues=issues)
        os.unlink(path)

        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].label, "Hello world")
        self.assertAlmostEqual(entries[1].sample_weight, 1.5)
        # No issues expected for well-formed lines
        self.assertEqual(len(issues), 0)

    def test_missing_fields(self):
        path = _tmp_file("single_field_no_tab\n")
        issues = []
        check_format_and_files([path], check_images=False, issues=issues)
        os.unlink(path)

        self.assertTrue(any(i.error_type == "format/missing_fields"
                            for i in issues))

    def test_extra_fields(self):
        path = _tmp_file(f"{_IMG1}\t1.0\tsome text\textra\n")
        issues = []
        check_format_and_files([path], check_images=False, issues=issues)
        os.unlink(path)

        self.assertTrue(any(i.error_type == "format/extra_fields"
                            for i in issues))

    def test_bad_sample_weight(self):
        path = _tmp_file(f"{_IMG1}\tNOT_A_NUMBER\ttext\n")
        issues = []
        check_format_and_files([path], check_images=False, issues=issues)
        os.unlink(path)

        self.assertTrue(any(i.error_type == "format/bad_sample_weight"
                            for i in issues))

    def test_missing_image(self):
        path = _tmp_file("/nonexistent/img.png\tsome text\n")
        issues = []
        check_format_and_files([path], check_images=False, issues=issues)
        os.unlink(path)

        self.assertTrue(any(i.error_type == "file/missing" for i in issues))

    def test_zero_byte_image(self):
        img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.close()  # 0 bytes
        path = _tmp_file(f"{img.name}\tsome text\n")
        issues = []
        check_format_and_files([path], check_images=False, issues=issues)
        os.unlink(path)
        os.unlink(img.name)

        self.assertTrue(any(i.error_type == "file/zero_bytes" for i in issues))

    def test_blank_and_comment_lines_skipped(self):
        path = _tmp_file(
            "\n"
            "# This is a comment\n"
            f"{_IMG1}\tHello\n"
        )
        issues = []
        entries = check_format_and_files([path], check_images=False,
                                         issues=issues)
        os.unlink(path)

        # Only the data line should produce an entry
        self.assertEqual(len(entries), 1)
        # No issues for blank/comment lines
        self.assertEqual(len(issues), 0)

    def test_check_images_valid(self):
        """With --check-images, valid PNGs should record dimensions."""
        path = _tmp_file(f"{_IMG1}\tHello\n")
        issues = []
        entries = check_format_and_files([path], check_images=True,
                                         issues=issues)
        os.unlink(path)

        self.assertIsNotNone(entries[0].image_width)
        self.assertIsNotNone(entries[0].image_height)
        # No corruption issues for valid images
        self.assertFalse(any(i.error_type == "file/corrupt_image"
                             for i in issues))

    def test_check_images_corrupt(self):
        """With --check-images, a non-image file should be flagged."""
        img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.write(b"this is not a png")
        img.close()
        path = _tmp_file(f"{img.name}\tsome text\n")
        issues = []
        check_format_and_files([path], check_images=True, issues=issues)
        os.unlink(path)
        os.unlink(img.name)

        self.assertTrue(any(i.error_type == "file/corrupt_image"
                            for i in issues))


class TestLabelChecks(unittest.TestCase):
    """check_labels – empty, control chars, length, OOV."""

    @staticmethod
    def _entry(label: str, **kw) -> ParsedEntry:
        defaults = dict(source_file="test.txt", line_no=1,
                        image_path="/img.png", sample_weight=1.0)
        defaults.update(kw)
        return ParsedEntry(label=label, **defaults)

    def test_empty_label(self):
        issues = []
        check_labels([self._entry("")], issues, vocab=None,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/empty" for i in issues))

    def test_whitespace_only_label(self):
        issues = []
        check_labels([self._entry("   ")], issues, vocab=None,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/empty" for i in issues))

    def test_control_chars(self):
        label_with_ctrl = "hello\u202Aworld"
        issues = []
        check_labels([self._entry(label_with_ctrl)], issues, vocab=None,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/control_chars"
                            for i in issues))

    def test_general_control_category(self):
        # U+0007 BEL is category Cc
        label_with_bel = "hello\x07world"
        issues = []
        check_labels([self._entry(label_with_bel)], issues, vocab=None,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/control_chars"
                            for i in issues))

    def test_too_short(self):
        issues = []
        check_labels([self._entry("ab")], issues, vocab=None,
                     normalization_map=None, label_min_length=3,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/too_short"
                            for i in issues))

    def test_too_long(self):
        issues = []
        check_labels([self._entry("a" * 501)], issues, vocab=None,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/too_long"
                            for i in issues))

    def test_oov_chars(self):
        vocab = set("abcdefghijklmnopqrstuvwxyz ")
        issues = []
        check_labels([self._entry("hello WORLD")], issues, vocab=vocab,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/oov_chars"
                            for i in issues))

    def test_no_oov_when_all_in_vocab(self):
        vocab = set("helo wrd")
        issues = []
        check_labels([self._entry("hello world")], issues, vocab=vocab,
                     normalization_map=None, label_min_length=1,
                     label_max_length=500)
        self.assertFalse(any(i.error_type == "label/oov_chars"
                             for i in issues))

    def test_normalization_applied_before_checks(self):
        """Normalization that maps 'X' → '' should make 'X' become empty."""
        norm = {"X": ""}
        issues = []
        check_labels([self._entry("X")], issues, vocab=None,
                     normalization_map=norm, label_min_length=1,
                     label_max_length=500)
        self.assertTrue(any(i.error_type == "label/empty" for i in issues))


class TestDuplicatesAndLeakage(unittest.TestCase):
    """check_duplicates_and_leakage – conflicts, mass labels, cross-file."""

    @staticmethod
    def _entry(image_path, label, source_file="train.txt", line_no=1):
        return ParsedEntry(source_file=source_file, line_no=line_no,
                           image_path=image_path, label=label,
                           sample_weight=1.0)

    def test_conflicting_labels(self):
        entries = [
            self._entry("/img1.png", "label A", line_no=1),
            self._entry("/img1.png", "label B", line_no=2),
        ]
        issues = []
        check_duplicates_and_leakage(entries, issues,
                                     duplicate_label_threshold=5)
        self.assertTrue(any(i.error_type == "duplicate/conflicting_labels"
                            for i in issues))

    def test_no_conflict_same_label(self):
        entries = [
            self._entry("/img1.png", "same", line_no=1),
            self._entry("/img1.png", "same", line_no=2),
        ]
        issues = []
        check_duplicates_and_leakage(entries, issues,
                                     duplicate_label_threshold=5)
        self.assertFalse(any(i.error_type == "duplicate/conflicting_labels"
                             for i in issues))

    def test_mass_duplicated_label(self):
        entries = [
            self._entry(f"/img{i}.png", "same label", line_no=i)
            for i in range(10)
        ]
        issues = []
        check_duplicates_and_leakage(entries, issues,
                                     duplicate_label_threshold=5)
        self.assertTrue(any(i.error_type == "duplicate/mass_label"
                            for i in issues))

    def test_cross_file_leakage(self):
        entries = [
            self._entry("/img1.png", "text", source_file="train.txt",
                        line_no=1),
            self._entry("/img1.png", "text", source_file="val.txt",
                        line_no=1),
        ]
        issues = []
        check_duplicates_and_leakage(entries, issues,
                                     duplicate_label_threshold=99)
        self.assertTrue(any(i.error_type == "leakage/cross_file"
                            for i in issues))

    def test_no_leakage_single_file(self):
        entries = [
            self._entry("/img1.png", "text", source_file="train.txt",
                        line_no=1),
            self._entry("/img1.png", "text", source_file="train.txt",
                        line_no=2),
        ]
        issues = []
        check_duplicates_and_leakage(entries, issues,
                                     duplicate_label_threshold=99)
        self.assertFalse(any(i.error_type == "leakage/cross_file"
                             for i in issues))


class TestStatistics(unittest.TestCase):
    """check_statistics – rare chars, label-length outliers, dimension ratio."""

    @staticmethod
    def _entry(label, image_width=None, image_height=None,
               source_file="test.txt", line_no=1):
        return ParsedEntry(source_file=source_file, line_no=line_no,
                           image_path="/img.png", label=label,
                           sample_weight=1.0, image_width=image_width,
                           image_height=image_height)

    def test_rare_char_flagged(self):
        # 'Z' appears once among many 'a's  → very rare
        entries = [self._entry("a" * 100, line_no=1)]
        entries.append(self._entry("Z", line_no=2))
        issues = []
        check_statistics(entries, issues, rare_char_threshold=1.0,
                         check_images=False)
        rare_issues = [i for i in issues
                       if i.error_type == "stats/rare_char"]
        # 'Z' should be flagged
        self.assertTrue(any("'Z'" in i.details for i in rare_issues))

    def test_label_length_outlier(self):
        # 50 entries of length ~10, then one of length 200
        entries = [self._entry("a" * 10, line_no=i) for i in range(50)]
        entries.append(self._entry("b" * 200, line_no=51))
        issues = []
        check_statistics(entries, issues, rare_char_threshold=0.001,
                         check_images=False)
        self.assertTrue(any(i.error_type == "stats/label_length_outlier"
                            for i in issues))

    def test_image_label_ratio_outlier(self):
        # Most entries: width ~100, label ~10 chars → ratio ~10
        entries = [self._entry("a" * 10, image_width=100, image_height=64,
                               line_no=i)
                   for i in range(50)]
        # One outlier: width 5000, label 1 char → ratio 5000
        entries.append(self._entry("x", image_width=5000, image_height=64,
                                   line_no=51))
        issues = []
        check_statistics(entries, issues, rare_char_threshold=0.001,
                         check_images=True)
        self.assertTrue(any(i.error_type == "stats/image_label_ratio_outlier"
                            for i in issues))


class TestVocabularyLoader(unittest.TestCase):
    """load_vocabulary for JSON and legacy charlist formats."""

    def test_load_json(self):
        data = {"0": "[PAD]", "1": "[UNK]", "2": "a", "3": "b", "4": "c"}
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(data, f)
        f.close()
        path = f.name
        vocab = load_vocabulary(path)
        os.unlink(path)

        self.assertEqual(vocab, {"a", "b", "c"})

    def test_load_charlist_txt(self):
        path = _tmp_file("abc123")
        # Rename to .txt
        txt_path = path  # already .txt suffix
        vocab = load_vocabulary(txt_path)
        os.unlink(txt_path)

        self.assertIn("a", vocab)
        self.assertIn("3", vocab)

    def test_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_vocabulary("/nonexistent/tokenizer.json")


class TestNormalization(unittest.TestCase):

    def test_normalize_text(self):
        repl = {"oe": "ö", "  ": " "}
        result = _normalize_text("groeten  vriend", repl)
        self.assertEqual(result, "gröten vriend")

    def test_load_normalization(self):
        norm_path = str(DATA_DIR / "norm_chars.json")
        replacements = _load_normalization(norm_path)
        self.assertIsInstance(replacements, dict)
        self.assertIn("a", replacements)


class TestReportFile(unittest.TestCase):
    """write_report – JSON structure validation."""

    def test_json_report_structure(self):
        issues = [
            Issue(source_file="f.txt", line_no=1,
                  image_path="/img.png",
                  error_type="label/empty", severity="error",
                  details="test detail"),
            Issue(source_file="f.txt", line_no=2,
                  image_path="/img2.png",
                  error_type="label/too_short", severity="warning",
                  details="test detail 2"),
        ]
        path = _tmp_json_path()
        write_report(issues, path)
        with open(path) as f:
            data = json.load(f)
        os.unlink(path)

        self.assertEqual(len(data), 2)
        self.assertIn("source_file", data[0])
        self.assertIn("line_no", data[0])
        self.assertIn("image_path", data[0])
        self.assertIn("error_type", data[0])
        self.assertIn("severity", data[0])
        self.assertIn("details", data[0])
        # sort_key should NOT be in the output
        self.assertNotIn("sort_key", data[0])


class TestMainCLI(unittest.TestCase):
    """Integration tests for the main() entry point."""

    def test_clean_file_returns_zero(self):
        path = _tmp_file(
            f"{_IMG1}\tbleek cum annexis\n"
            f"{_IMG2}\tde voorleden jaarse\n"
        )
        rc = main([path])
        os.unlink(path)
        self.assertEqual(rc, 0)

    def test_errors_return_one(self):
        path = _tmp_file(
            "/nonexistent/img.png\tsome text\n"
        )
        rc = main([path])
        os.unlink(path)
        self.assertEqual(rc, 1)

    def test_missing_input_file_returns_two(self):
        rc = main(["/nonexistent/list.txt"])
        self.assertEqual(rc, 2)

    def test_report_file_created(self):
        report = _tmp_json_path()
        path = _tmp_file(f"{_IMG1}\tHello\n")
        main([path, "--report-file", report])
        os.unlink(path)

        self.assertTrue(os.path.isfile(report))
        with open(report) as f:
            data = json.load(f)
        os.unlink(report)
        self.assertIsInstance(data, list)

    def test_tokenizer_flag(self):
        # Create a minimal tokenizer JSON that does NOT include uppercase
        tok = {"0": "[PAD]", "1": "[UNK]", "2": "h", "3": "e",
               "4": "l", "5": "o", "6": " "}
        tok_path = _tmp_json_path()
        with open(tok_path, "w") as f:
            json.dump(tok, f)
        gt_path = _tmp_file(f"{_IMG1}\tHello\n")
        report = _tmp_json_path()

        main([gt_path, "--tokenizer", tok_path, "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(tok_path)
        os.unlink(report)

        # 'H' should be flagged as OOV
        oov_issues = [d for d in data if d["error_type"] == "label/oov_chars"]
        self.assertTrue(len(oov_issues) > 0)

    def test_normalization_flag(self):
        norm_path = str(DATA_DIR / "norm_chars.json")
        gt_path = _tmp_file(f"{_IMG1}\table\n")
        report = _tmp_json_path()

        main([gt_path, "--normalization-file", norm_path,
              "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(report)

        # After normalization with norm_chars.json: a→4, b→8, l→1, e→3
        # so "able" → "4813" — all fine, but we can verify it ran without
        # crashing
        self.assertIsInstance(data, list)


class TestComputeCer(unittest.TestCase):
    """compute_cer – character error rate calculation."""

    def test_identical_strings(self):
        self.assertAlmostEqual(compute_cer("hello", "hello"), 0.0)

    def test_completely_different(self):
        # "abc" vs "xyz" → 3 substitutions / 3 chars = 1.0
        self.assertAlmostEqual(compute_cer("abc", "xyz"), 1.0)

    def test_empty_reference_empty_hypothesis(self):
        self.assertAlmostEqual(compute_cer("", ""), 0.0)

    def test_empty_reference_nonempty_hypothesis(self):
        self.assertEqual(compute_cer("", "abc"), float("inf"))

    def test_partial_error(self):
        # "abcd" vs "abXd" → 1 substitution / 4 chars = 0.25
        self.assertAlmostEqual(compute_cer("abcd", "abXd"), 0.25)

    def test_insertion(self):
        # "abc" vs "abXc" → 1 insertion / 3 chars ≈ 0.333
        cer = compute_cer("abc", "abXc")
        self.assertAlmostEqual(cer, 1 / 3, places=4)


class TestLoadPredictions(unittest.TestCase):
    """load_predictions – parsing of predictions files."""

    def test_well_formed(self):
        path = _tmp_file(
            "/img1.png\t0.95\tHello world\n"
            "/img2.png\t0.80\tFoo bar\n"
        )
        preds = load_predictions(path)
        os.unlink(path)

        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0].image_path, "/img1.png")
        self.assertAlmostEqual(preds[0].confidence, 0.95)
        self.assertEqual(preds[0].prediction, "Hello world")

    def test_skips_blank_and_comment_lines(self):
        path = _tmp_file(
            "# comment\n"
            "\n"
            "/img1.png\t0.95\tHello\n"
        )
        preds = load_predictions(path)
        os.unlink(path)

        self.assertEqual(len(preds), 1)

    def test_skips_malformed_lines(self):
        path = _tmp_file(
            "only_one_field\n"
            "/img.png\tnot_a_float\ttext\n"
            "/img.png\t0.5\n"  # only 2 fields, needs 3
        )
        preds = load_predictions(path)
        os.unlink(path)

        # All lines are malformed
        self.assertEqual(len(preds), 0)


class TestCheckPredictions(unittest.TestCase):
    """check_predictions – cross-referencing GT with model output."""

    @staticmethod
    def _entry(image_path, label, source_file="train.txt", line_no=1):
        return ParsedEntry(source_file=source_file, line_no=line_no,
                           image_path=image_path, label=label,
                           sample_weight=1.0)

    def test_high_cer_flagged(self):
        entries = [self._entry("/img1.png", "hello world")]
        pred_path = _tmp_file("/img1.png\t0.5\tXXXXX XXXXX\n")
        issues = []
        check_predictions(entries, issues, pred_path, cer_threshold=0.3)
        os.unlink(pred_path)

        high_cer = [i for i in issues
                    if i.error_type == "predictions/high_cer"]
        self.assertTrue(len(high_cer) > 0)

    def test_low_cer_not_flagged(self):
        entries = [self._entry("/img1.png", "hello")]
        pred_path = _tmp_file("/img1.png\t0.99\thello\n")
        issues = []
        check_predictions(entries, issues, pred_path, cer_threshold=0.3)
        os.unlink(pred_path)

        high_cer = [i for i in issues
                    if i.error_type == "predictions/high_cer"]
        self.assertEqual(len(high_cer), 0)

    def test_no_match_in_gt_skipped(self):
        entries = [self._entry("/img1.png", "hello")]
        pred_path = _tmp_file("/other_img.png\t0.5\tsome text\n")
        issues = []
        check_predictions(entries, issues, pred_path, cer_threshold=0.3)
        os.unlink(pred_path)

        self.assertEqual(len(issues), 0)

    def test_empty_predictions_file(self):
        entries = [self._entry("/img1.png", "hello")]
        pred_path = _tmp_file("")
        issues = []
        check_predictions(entries, issues, pred_path, cer_threshold=0.3)
        os.unlink(pred_path)

        self.assertEqual(len(issues), 0)

    def test_issue_has_image_path(self):
        """Every prediction issue should carry the image_path field."""
        entries = [self._entry("/img1.png", "hello world")]
        pred_path = _tmp_file("/img1.png\t0.5\tXXXXX XXXXX\n")
        issues = []
        check_predictions(entries, issues, pred_path, cer_threshold=0.01)
        os.unlink(pred_path)

        for iss in issues:
            self.assertEqual(iss.image_path, "/img1.png")


class TestMainCLIPredictions(unittest.TestCase):
    """Integration tests for main() with --predictions-file flag."""

    def test_predictions_flag_with_high_cer(self):
        gt_path = _tmp_file(f"{_IMG1}\thello world\n")
        pred_path = _tmp_file(f"{_IMG1}\t0.5\tXXXXX XXXXX\n")
        report = _tmp_json_path()

        rc = main([gt_path, "--predictions-file", pred_path,
                   "--cer-threshold", "0.3", "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(pred_path)
        os.unlink(report)

        high_cer = [d for d in data
                    if d["error_type"] == "predictions/high_cer"]
        self.assertTrue(len(high_cer) > 0)
        # Return code should be 0 (predictions issues are warnings, not errors)
        self.assertEqual(rc, 0)

    def test_predictions_flag_with_matching_labels(self):
        gt_path = _tmp_file(f"{_IMG1}\thello\n")
        pred_path = _tmp_file(f"{_IMG1}\t0.99\thello\n")
        report = _tmp_json_path()

        rc = main([gt_path, "--predictions-file", pred_path,
                   "--cer-threshold", "0.3", "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(pred_path)
        os.unlink(report)

        high_cer = [d for d in data
                    if d["error_type"] == "predictions/high_cer"]
        self.assertEqual(len(high_cer), 0)
        self.assertEqual(rc, 0)

    def test_report_includes_image_path(self):
        """JSON report entries should include the image_path field."""
        gt_path = _tmp_file(f"{_IMG1}\thello world\n")
        pred_path = _tmp_file(f"{_IMG1}\t0.5\tXXXXX XXXXX\n")
        report = _tmp_json_path()

        main([gt_path, "--predictions-file", pred_path,
              "--cer-threshold", "0.01", "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(pred_path)
        os.unlink(report)

        for entry in data:
            self.assertIn("image_path", entry)


class TestModelLoss(unittest.TestCase):
    """check_model_loss – model-based CTC loss detection (mocked inference)."""

    @staticmethod
    def _entry(image_path, label, source_file="train.txt", line_no=1):
        return ParsedEntry(source_file=source_file, line_no=line_no,
                           image_path=image_path, label=label,
                           sample_weight=1.0)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_high_loss_flagged(self, mock_inference):
        """Samples with loss above a fixed threshold should be flagged."""
        entries = [
            self._entry(_IMG1, "hello"),
            self._entry(_IMG2, "world"),
        ]
        # First sample: high loss, second: low loss
        mock_inference.return_value = [(0, 50.0, "hallo"), (1, 2.0, "world")]

        issues = []
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="10.0", batch_size=16)

        high_loss = [i for i in issues if i.error_type == "model/high_loss"]
        self.assertEqual(len(high_loss), 1)
        self.assertEqual(high_loss[0].image_path, _IMG1)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_auto_threshold(self, mock_inference):
        """Auto threshold (mean + 3σ) should only flag extreme outliers."""
        # Use 51 entries so the single outlier is clearly above mean + 3σ
        entries = [self._entry(_IMG1, "text", line_no=i)
                   for i in range(1, 52)]
        # 50 samples with loss 5.0, 1 extreme outlier at 100.0
        # mean ≈ 6.86, σ ≈ 13.17, cutoff ≈ 46.4 → 100 > 46.4 ✓
        losses = [(i, 5.0, "text") for i in range(50)]
        losses.append((50, 100.0, "text"))
        mock_inference.return_value = losses

        issues = []
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="auto", batch_size=16)

        high_loss = [i for i in issues if i.error_type == "model/high_loss"]
        # Only the outlier (loss=100) should be flagged
        self.assertEqual(len(high_loss), 1)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_fixed_threshold(self, mock_inference):
        """Fixed threshold should use the exact cutoff value."""
        entries = [
            self._entry(_IMG1, "hello"),
            self._entry(_IMG2, "world"),
        ]
        mock_inference.return_value = [(0, 15.0, "hallo"), (1, 5.0, "world")]

        issues = []
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="10.0", batch_size=16)

        high_loss = [i for i in issues if i.error_type == "model/high_loss"]
        self.assertEqual(len(high_loss), 1)
        self.assertIn("15.0", high_loss[0].details)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_no_loss_above_threshold(self, mock_inference):
        """No issues when all losses are below the threshold."""
        entries = [self._entry(_IMG1, "hello")]
        mock_inference.return_value = [(0, 2.0, "hello")]

        issues = []
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="10.0", batch_size=16)

        high_loss = [i for i in issues if i.error_type == "model/high_loss"]
        self.assertEqual(len(high_loss), 0)

    @patch('tools.gt_error_checker._run_model_inference',
           side_effect=ImportError("No module named 'tensorflow'"))
    def test_tf_not_installed(self, mock_inference):
        """Graceful degradation when TF is not available."""
        entries = [self._entry(_IMG1, "hello")]
        issues = []
        # Should not raise, just print error to stderr
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="auto", batch_size=16)
        self.assertEqual(len(issues), 0)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_issue_contains_loss_value_and_label(self, mock_inference):
        """Issue details should include the numeric loss value and label."""
        entries = [self._entry(_IMG1, "hello world")]
        mock_inference.return_value = [(0, 42.5, "hallo warld")]

        issues = []
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="10.0", batch_size=16)

        high_loss = [i for i in issues if i.error_type == "model/high_loss"]
        self.assertEqual(len(high_loss), 1)
        self.assertIn("42.5", high_loss[0].details)
        self.assertIn("hello world", high_loss[0].details)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_auto_threshold_details_string(self, mock_inference):
        """Auto threshold should include mean/σ/cutoff in details."""
        # 51 entries: 50 normal + 1 outlier (same setup as test_auto_threshold)
        entries = [self._entry(_IMG1, "t", line_no=i) for i in range(1, 52)]
        losses = [(i, 5.0, "t") for i in range(50)]
        losses.append((50, 100.0, "t"))
        mock_inference.return_value = losses

        issues = []
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="auto", batch_size=16)

        high_loss = [i for i in issues if i.error_type == "model/high_loss"]
        self.assertTrue(len(high_loss) > 0)
        # Details should mention "auto:" with mean and σ
        self.assertIn("auto:", high_loss[0].details)
        self.assertIn("σ=", high_loss[0].details)

    def test_no_valid_images_skips(self):
        """When no image files exist, check_model_loss should return early."""
        entries = [self._entry("/nonexistent/img.png", "hello")]
        issues = []
        # Should not call _run_model_inference at all
        check_model_loss(entries, issues, "/fake/model",
                         "/fake/tokenizer.json",
                         loss_threshold="auto", batch_size=16)
        self.assertEqual(len(issues), 0)

    def test_no_tokenizer_prints_error(self):
        """Missing tokenizer should print an error and return."""
        entries = [self._entry(_IMG1, "hello")]
        issues = []
        # model_path doesn't contain tokenizer files, tokenizer_path is None
        result = check_model_loss(entries, issues, "/nonexistent/model", None,
                         loss_threshold="auto", batch_size=16)
        self.assertEqual(len(issues), 0)
        self.assertEqual(result, {})

    @patch('tools.gt_error_checker._run_model_inference')
    def test_returns_prediction_dict(self, mock_inference):
        """check_model_loss should return a dict of image_path → decoded text."""
        entries = [
            self._entry(_IMG1, "hello"),
            self._entry(_IMG2, "world"),
        ]
        mock_inference.return_value = [
            (0, 5.0, "hallo"),
            (1, 3.0, "warld"),
        ]

        issues = []
        result = check_model_loss(entries, issues, "/fake/model",
                                  "/fake/tokenizer.json",
                                  loss_threshold="10.0", batch_size=16)

        self.assertIsInstance(result, dict)
        self.assertEqual(result[_IMG1], "hallo")
        self.assertEqual(result[_IMG2], "warld")

    @patch('tools.gt_error_checker._run_model_inference')
    def test_returns_empty_dict_on_no_results(self, mock_inference):
        """check_model_loss returns empty dict when inference yields nothing."""
        entries = [self._entry(_IMG1, "hello")]
        mock_inference.return_value = []

        issues = []
        result = check_model_loss(entries, issues, "/fake/model",
                                  "/fake/tokenizer.json",
                                  loss_threshold="10.0", batch_size=16)

        self.assertEqual(result, {})


class TestMainCLIModelLoss(unittest.TestCase):
    """Integration tests for main() with --model flag."""

    @staticmethod
    def _make_tokenizer():
        """Create a minimal tokenizer JSON file and return its path."""
        tok = {"0": "[PAD]", "1": "[UNK]", "2": "h", "3": "e",
               "4": "l", "5": "o", "6": " ", "7": "w", "8": "r",
               "9": "d"}
        tok_path = _tmp_json_path()
        with open(tok_path, "w") as f:
            json.dump(tok, f)
        return tok_path

    @patch('tools.gt_error_checker._run_model_inference')
    def test_model_flag_produces_issues(self, mock_inference):
        """main() with --model should produce model/high_loss issues."""
        gt_path = _tmp_file(f"{_IMG1}\thello world\n")
        tok_path = self._make_tokenizer()
        report = _tmp_json_path()

        # Return high loss for the single entry
        mock_inference.return_value = [(0, 50.0, "hallo warld")]

        rc = main([gt_path, "--model", "/fake/model",
                   "--tokenizer", tok_path,
                   "--loss-threshold", "10.0",
                   "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(tok_path)
        os.unlink(report)

        high_loss = [d for d in data
                     if d["error_type"] == "model/high_loss"]
        self.assertTrue(len(high_loss) > 0)
        # model/high_loss is a warning, so return code is 0
        self.assertEqual(rc, 0)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_model_flag_report_includes_loss(self, mock_inference):
        """JSON report should include loss value in details."""
        gt_path = _tmp_file(f"{_IMG1}\thello\n")
        tok_path = self._make_tokenizer()
        report = _tmp_json_path()

        mock_inference.return_value = [(0, 99.9, "hallo")]

        main([gt_path, "--model", "/fake/model",
              "--tokenizer", tok_path,
              "--loss-threshold", "5.0",
              "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(tok_path)
        os.unlink(report)

        high_loss = [d for d in data
                     if d["error_type"] == "model/high_loss"]
        self.assertEqual(len(high_loss), 1)
        self.assertIn("99.9", high_loss[0]["details"])
        self.assertIn("image_path", high_loss[0])

    @patch('tools.gt_error_checker._run_model_inference')
    def test_model_and_predictions_coexist(self, mock_inference):
        """--model and --predictions-file can be used together."""
        gt_path = _tmp_file(f"{_IMG1}\thello world\n")
        pred_path = _tmp_file(f"{_IMG1}\t0.5\tXXXXX XXXXX\n")
        tok_path = self._make_tokenizer()
        report = _tmp_json_path()

        mock_inference.return_value = [(0, 50.0, "hallo warld")]

        rc = main([gt_path,
                   "--predictions-file", pred_path, "--cer-threshold", "0.3",
                   "--model", "/fake/model",
                   "--tokenizer", tok_path,
                   "--loss-threshold", "10.0",
                   "--report-file", report])

        with open(report) as f:
            data = json.load(f)
        os.unlink(gt_path)
        os.unlink(pred_path)
        os.unlink(tok_path)
        os.unlink(report)

        # Both types of issues should be present
        pred_issues = [d for d in data
                       if d["error_type"] == "predictions/high_cer"]
        model_issues = [d for d in data
                        if d["error_type"] == "model/high_loss"]
        self.assertTrue(len(pred_issues) > 0)
        self.assertTrue(len(model_issues) > 0)
        self.assertEqual(rc, 0)

    @patch('tools.gt_error_checker._run_model_inference')
    def test_html_report_includes_model_predictions(self, mock_inference):
        """HTML report should include model-decoded predictions."""
        gt_path = _tmp_file(f"{_IMG1}\thello world\n")
        tok_path = self._make_tokenizer()
        html_path = _tmp_json_path().replace(".json", ".html")

        mock_inference.return_value = [(0, 50.0, "hallo warld")]

        main([gt_path, "--model", "/fake/model",
              "--tokenizer", tok_path,
              "--loss-threshold", "10.0",
              "--html-report", html_path])

        with open(html_path, "r") as f:
            html_content = f.read()
        os.unlink(gt_path)
        os.unlink(tok_path)
        os.unlink(html_path)

        # The decoded prediction should appear in the HTML report
        self.assertIn("hallo warld", html_content)


if __name__ == "__main__":
    unittest.main()









