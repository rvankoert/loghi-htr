# Imports

# > Standard Library
import json
import logging
import os
import queue
import threading

# > Third party libraries
import psutil
import tensorflow as tf

# > Local dependencies
from utils.text import Tokenizer
from setup.config import Config


class LoghiCustomCallback(tf.keras.callbacks.Callback):
    """
    Custom callback for TensorFlow Keras models to manage saving models and
    additional data during training.

    Parameters
    ----------
    save_best : bool
        If True, saves the model with the best validation metric.
    save_checkpoint : bool
        If True, saves the model at the end of each epoch.
    output : str
        Directory path to save the model and additional files.
    tokenizer : Tokenizer
        Tokenizer object to be saved with the model.
    config : object, optional
        Configuration object to be saved with the model.
    normalization_file : str, optional
        Path to the normalization file to be saved with the model.
    logging_level : str, default 'info'
        Logging level to be used in the callback.
    rss_sample_steps : int, default 250
        Log process RSS every N training batches (0 to disable). A per-step
        RSS series distinguishes per-step memory growth from per-epoch
        growth (e.g. tf.data iterator churn or model saves).

    Attributes
    ----------
    best_val_metric : float
        The best validation metric observed during training. Initialized as
        infinity.
    logger : logging.Logger
        Logger object used for logging information.
    """

    def __init__(self, save_best: bool = True, save_checkpoint: bool = True,
                 output: str = "output", tokenizer: Tokenizer = None,
                 config: Config = None, normalization_file: str = None,
                 logging_level: str = "info", rss_sample_steps: int = 250):
        """
        Initialize the callback with provided configuration.
        """

        super().__init__()
        self.save_best = save_best
        self.save_checkpoint = save_checkpoint
        self.output = output
        self.tokenizer = tokenizer
        self.config = config
        self.normalization_file = normalization_file
        self.logging_level = logging_level
        self.best_val_metric = float("inf")
        # Log process RSS every N training batches (0 disables): a per-step
        # RSS series distinguishes per-step memory growth from per-epoch
        # growth (e.g. tf.data iterator churn or model saves).
        self.rss_sample_steps = rss_sample_steps
        self._current_epoch = 0
        # Single-worker save queue holding at most one pending save, so that
        # at most one model clone is kept in memory at a time
        self._save_queue = queue.Queue(maxsize=1)
        self._save_worker = None
        self._setup_logging()

    def _setup_logging(self):
        """
        Set up the logging configuration for the callback.
        """
        logging.basicConfig(level=self.logging_level.upper())
        self.logger = logging.getLogger(__name__)

    def _async_save_model(self, subdir: str):
        """
        Queue the model and additional data for asynchronous saving.

        Saves are processed by a single background worker, and at most one
        save is queued at a time. If a save is already in progress, the new
        one is skipped. This prevents memory buildup from stacked model
        clones when saving is slower than an epoch.

        Parameters
        ----------
        subdir : str
            Subdirectory name under the main output directory to save the
            model.
        """
        self._start_save_worker()
        try:
            self._save_queue.put_nowait(subdir)
        except queue.Full:
            self.logger.warning(
                "Skipping save of '%s': a previous save is still in progress",
                subdir)

    def _start_save_worker(self):
        """Start the background save worker thread if it is not running."""
        if self._save_worker is None or not self._save_worker.is_alive():
            self._save_worker = threading.Thread(
                target=self._save_worker_loop, name="loghi-model-saver",
                daemon=True)
            self._save_worker.start()

    def _save_worker_loop(self):
        """Process saves from the queue until a None sentinel is received."""
        while True:
            subdir = self._save_queue.get()
            if subdir is None:
                self._save_queue.task_done()
                break
            self._save_model(subdir)
            self._save_queue.task_done()

    def _save_model(self, subdir: str):
        """
        Save the model and additional data to the specified subdirectory.

        Parameters
        ----------
        subdir : str
            Subdirectory name under the main output directory to save the
            model.

        Raises
        ------
        Exception
            If there is an error during saving the model or additional data.
        """

        try:
            # Extract the functional model (excluding augmentation_model)
            if isinstance(self.model, tf.keras.Sequential):
                functional_model = self.model.layers[-1]
            else:
                functional_model = self.model

            # Create output directory if necessary
            outputdir = os.path.join(self.output, functional_model.name, subdir)
            os.makedirs(outputdir, exist_ok=True)
            model_path = os.path.join(outputdir, "model.keras")

            # Save model on CPU to avoid extra GPU memory usage.
            # When no layer is frozen, save the model directly: the clone
            # below only exists to unfreeze layers, and cloning allocates a
            # full second copy of the weights (hundreds of MB of transient
            # host memory per save).
            with tf.device("/CPU:0"):
                if all(layer.trainable for layer in functional_model.layers):
                    functional_model.save(model_path)
                else:
                    unfrozen_model = tf.keras.models.clone_model(functional_model)
                    unfrozen_model.set_weights(functional_model.get_weights())
                    for layer in unfrozen_model.layers:
                        layer.trainable = True
                    unfrozen_model.save(model_path)

            if self.tokenizer:
                self.tokenizer.save_to_json(os.path.join(outputdir, "tokenizer.json"))
            if self.config:
                self.config.save(os.path.join(outputdir, "config.json"))
            if self.normalization_file:
                with open(self.normalization_file, "r", encoding="utf-8") as norm_file:
                    normalization = json.load(norm_file)
                with open(os.path.join(outputdir, "normalization.json"), "w", encoding="utf-8") as norm_file:
                    json.dump(normalization, norm_file, indent=4, ensure_ascii=False)

        except Exception as e:
            self.logger.error("Error saving model: %s", e)

    def on_train_batch_end(self, batch: int, logs: dict = None):
        """
        Actions to perform at the end of each training batch.

        Parameters
        ----------
        batch : int
            The index of the batch that just ended.
        logs : dict, optional
            A dictionary of logs from the training process.
        """
        current_lr = self.model.optimizer.learning_rate.numpy()

        logs = logs or {}
        logs["lr"] = current_lr

        # Periodic step-level RSS sampling: a linear ramp within an epoch
        # indicates per-step growth; flat within epochs with steps at the
        # boundaries indicates per-epoch growth (iterator churn / saves).
        if self.rss_sample_steps > 0 and batch % self.rss_sample_steps == 0:
            rss_mb = psutil.Process().memory_info().rss / 1e6
            self.logger.info("Epoch %s batch %s - RSS: %.1fMB",
                             self._current_epoch, batch, rss_mb)

    def on_epoch_begin(self, epoch: int, logs: dict = None):
        """
        Remember the current epoch for the step-level RSS logging.

        Parameters
        ----------
        epoch : int
            The index of the epoch that is about to start.
        logs : dict, optional
            A dictionary of logs from the training process.
        """
        self._current_epoch = epoch

    def on_epoch_end(self, epoch: int, logs: dict = None):
        """
        Actions to perform at the end of each epoch.

        Parameters
        ----------
        epoch : int
            The index of the epoch that just ended.
        logs : dict, optional
            A dictionary of logs from the training process.
        """

        logs = logs or {}
        current_val_metric = logs.get("val_CER_metric", None)

        # Log epoch metrics
        logging_text = f"Epoch {epoch} - Average CER: " \
                       f"{logs.get('CER_metric', 0):.4f}"
        if current_val_metric is not None:
            logging_text += f" - Validation CER: {current_val_metric:.4f}"
        print()
        self.logger.info(logging_text)

        # Log memory usage to help diagnose memory growth
        self._log_memory_stats(epoch)

        # Save model if necessary
        if self.save_best and current_val_metric is not None:
            if current_val_metric < self.best_val_metric:
                self.logger.info("Validation CER improved from %.4f to %.4f",
                                 self.best_val_metric, current_val_metric)
                self.best_val_metric = current_val_metric
                self._async_save_model("best_val")

        # Save checkpoint
        if self.save_checkpoint:
            ckpt_name = f"epoch_{epoch}_CER_{logs.get('CER_metric', 0):.4f}"
            if current_val_metric is not None:
                ckpt_name += f"_val_{current_val_metric:.4f}"
            self.logger.info("Saving checkpoint...")
            self._async_save_model(ckpt_name)

    def on_train_end(self, logs: dict = None):
        """
        Actions to perform at the end of training.

        Waits for the background save worker to finish any pending save so
        no model clones are left in memory when training exits.

        Parameters
        ----------
        logs : dict, optional
            A dictionary of logs from the training process.
        """
        if self._save_worker is not None:
            self._save_queue.put(None)
            self._save_worker.join()
            self._save_worker = None

    def _log_memory_stats(self, epoch: int):
        """
        Log memory usage statistics for the current epoch.

        Logs per-GPU current/peak memory (when GPUs are visible), the
        process RSS, and the number of active threads. This helps diagnose
        memory growth during training.

        Parameters
        ----------
        epoch : int
            The index of the epoch that just ended.
        """
        parts = []
        try:
            num_gpus = len(tf.config.list_physical_devices("GPU"))
            for i in range(num_gpus):
                info = tf.config.experimental.get_memory_info("GPU:{}".format(i))
                parts.append(
                    "GPU{}: {:.1f}MB/{:.1f}MB (current/peak)"
                    .format(i, info["current"] / 1e6, info["peak"] / 1e6))
        except Exception as e:
            parts.append("GPU: n/a ({})".format(type(e).__name__))
        try:
            rss_mb = psutil.Process().memory_info().rss / 1e6
            parts.append("RSS: {:.1f}MB".format(rss_mb))
        except Exception as e:
            parts.append("RSS: n/a ({})".format(type(e).__name__))
        parts.append("threads: {}".format(threading.active_count()))
        self.logger.info("Epoch %d memory - %s", epoch, " | ".join(parts))
