import os
os.environ['TF_USE_LEGACY_KERAS'] = '0'
import logging
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from queue import Queue, Empty

# > Local Dependencies
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np

from utils.text import Tokenizer
from utils.threading import DecodingWorker, ResultWriter

VOCAB = list("abcdefghijklmnopqrstuvwxyz 0123456789")
CLASSES = len(VOCAB) + 2  # [PAD] + [UNK] + vocab, as in a real model head


def make_config():
    # DecodingWorker only reads config["greedy"] and config["beam_width"]
    return {"greedy": True, "beam_width": 1}


def make_predictions(batch_size, timesteps=50):
    return np.random.rand(batch_size, timesteps, CLASSES).astype("float32")


def make_filenames(n, offset=0):
    return ["img_%05d.png" % (offset + i) for i in range(n)]


def drain(queue):
    """Collect every item currently in the queue (no new items arrive)."""
    items = []
    while True:
        try:
            items.extend(queue.get_nowait())
        except Empty:
            return items


class TestDecodingWorkerShutdown(unittest.TestCase):
    """DecodingWorker shutdown (history: cd8f6c3, cc6a2ba). In every
    interleaving no batch may be lost, duplicated, or hang the stop."""

    def _no_loss(self, n_batches, batch_size, stop_delay, seed=0):
        random.seed(seed)
        np.random.seed(seed)
        stop_event = threading.Event()
        writer_queue = Queue(maxsize=1000)
        worker = DecodingWorker(Tokenizer(tokens=VOCAB), make_config(),
                                writer_queue, stop_event=stop_event,
                                maxsize=n_batches + 2)
        worker.start()
        all_filenames = []
        for b in range(n_batches):
            fn = make_filenames(batch_size, offset=b * batch_size)
            all_filenames.extend(fn)
            worker.input_queue.put(
                (make_predictions(batch_size), batch_size, fn, None))
        if stop_delay is not None:
            time.sleep(stop_delay)
        t0 = time.time()
        worker.stop()
        self.assertLess(time.time() - t0, 15.0, "worker.stop() hung")
        results = drain(writer_queue)
        got = sorted(r["filename"] for r in results)
        self.assertEqual(got, sorted(all_filenames),
                         "batches lost or duplicated during shutdown")

    def test_stop_immediately(self):
        self._no_loss(5, 8, stop_delay=0.0)

    def test_stop_after_worker_catchup(self):
        # The worker has likely finished everything before stop()
        self._no_loss(5, 8, stop_delay=3.0)

    def test_stop_race_repeated(self):
        for i in range(5):
            with self.subTest(i=i):
                self._no_loss(6, 8, stop_delay=random.uniform(0.0, 0.5),
                              seed=i)

    def test_poison_item_sets_stop_event(self):
        stop_event = threading.Event()
        writer_queue = Queue(maxsize=1000)
        worker = DecodingWorker(Tokenizer(tokens=VOCAB), make_config(),
                                writer_queue, stop_event=stop_event,
                                maxsize=10)
        worker.start()
        worker.input_queue.put(
            (make_predictions(4), 4, make_filenames(4), None))
        time.sleep(0.5)  # let the good batch decode
        # None predictions raise inside decode_batch_predictions
        worker.input_queue.put((None, 1, ["poison.png"], None))
        time.sleep(1.0)
        self.assertTrue(stop_event.is_set(),
                        "a crashing worker must set stop_event")
        t0 = time.time()
        worker.stop()
        self.assertLess(time.time() - t0, 15.0, "stop() hung after poison")
        got = [r["filename"] for r in drain(writer_queue)]
        self.assertIn("img_00000.png", got,
                      "the batch before the poison must survive")



class TestResultWriter(unittest.TestCase):
    """ResultWriter shutdown: the reported line count must always equal the
    number of lines actually in the file. These tests stress the
    double-file-handle interleaving in ResultWriter.stop(): the writer
    thread writes with a 'w' fd while stop() (main thread) appends with an
    'a' fd - if the thread is mid-batch, stop()'s lines can be overwritten.
    Run under load for a better chance of hitting the window.
    """

    @staticmethod
    def make_results(n, offset=0):
        return [{"filename": "img_%05d.png" % (offset + i),
                 "confidence": 0.5,
                 "prediction": "text %d" % (offset + i)} for i in range(n)]

    def _feed_and_stop(self, n_batches, batch_size, stop_delay, seed=0):
        random.seed(seed)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "results.txt")
            stop_event = threading.Event()
            writer = ResultWriter(path, stop_event, maxsize=100)
            writer.start()
            for b in range(n_batches):
                writer.queue.put(
                    self.make_results(batch_size, offset=b * batch_size))
            if stop_delay is not None:
                time.sleep(stop_delay)
            writer.stop()
            with open(path, encoding="utf-8") as f:
                file_lines = sum(1 for _ in f)
            return (writer.get_written_line_count(), file_lines,
                    n_batches * batch_size)

    def test_count_matches_file_immediate_stop(self):
        for i in range(10):
            with self.subTest(i=i):
                count, file_lines, total = self._feed_and_stop(6, 16, 0.0,
                                                               seed=i)
                self.assertEqual(total, 96)
                self.assertEqual(count, total,
                                 "reported count != fed results")
                self.assertEqual(file_lines, total,
                                 "file lost or duplicated lines")

    def test_count_matches_file_staggered_stop(self):
        for i in range(5):
            with self.subTest(i=i):
                count, file_lines, total = self._feed_and_stop(
                    6, 16, random.uniform(0.0, 0.4), seed=100 + i)
                self.assertEqual(count, total)
                self.assertEqual(file_lines, total)


class TestMultiDecodeWorkers(unittest.TestCase):
    """Multiple decode workers with round-robin dispatch: the pre-cc6a2ba
    topology (cc6a2ba forced a single worker after 'slicing errors' with
    several). Regression net for the multi-worker path re-enabled by
    --decoding_threads."""

    def test_round_robin_no_loss_no_dup(self):
        np.random.seed(0)
        n_workers, n_batches, batch_size = 4, 16, 8
        stop_event = threading.Event()
        writer_queue = Queue(maxsize=1000)
        workers = [DecodingWorker(Tokenizer(tokens=VOCAB), make_config(),
                                  writer_queue, stop_event=stop_event,
                                  maxsize=n_batches)
                   for _ in range(n_workers)]
        for w in workers:
            w.start()
        all_filenames = []
        for b in range(n_batches):
            fn = make_filenames(batch_size, offset=b * batch_size)
            all_filenames.extend(fn)
            workers[b % n_workers].input_queue.put(
                (make_predictions(batch_size), batch_size, fn, None))
        for w in workers:
            w.stop()
        got = sorted(r["filename"] for r in drain(writer_queue))
        self.assertEqual(got, sorted(all_filenames))


if __name__ == '__main__':
    unittest.main()

