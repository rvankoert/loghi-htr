# Imports

# > Standard library
import os

# > Third-party dependencies
import matplotlib.pyplot as plt
import tensorflow as tf

# > Local dependencies
from data.manager import DataManager
from setup.config import Config
from model.custom_callback import LoghiCustomCallback


def train_model(model: tf.keras.Model,
                config: Config,
                training_dataset: tf.data.Dataset,
                validation_dataset: tf.data.Dataset,
                data_manager: DataManager) -> tf.keras.callbacks.History:
    """
    Trains a Keras model using the provided training and validation datasets,
    along with additional arguments.

    Parameters
    ----------
    model : tf.keras.Model
        The Keras model to be trained.
    config : Config
        A Config object containing model and training configurations.
    training_dataset : tf.data.Dataset
        The dataset to be used for training.
    validation_dataset : tf.data.Dataset
        The dataset to be used for validation.
    data_manager : DataManager
        A DataManager containing additional information like character list.

    Returns
    -------
    tf.keras.callbacks.History
        The training history object containing information about the training
        process (e.g., loss values, metrics).

    Notes
    -----
    This function sets up a custom training routine for a Keras model, with
    logging and early stopping functionalities. The actual training process
    depends on the specific model and data provided.
    """

    # CSV logger
    log_filename = os.path.join(config["output"], 'log.csv')
    logging_callback = tf.keras.callbacks.CSVLogger(
        log_filename, separator=",", append=True)

    # Loghi custom callback
    loghi_custom_callback = \
        LoghiCustomCallback(save_best=True,
                            save_checkpoint=config["output_checkpoints"],
                            output=config["output"],
                            tokenizer=data_manager.tokenizer,
                            config=config,
                            normalization_file=config["normalization_file"])

    # Add all default callbacks
    callbacks = [logging_callback, loghi_custom_callback]

    # If we defined an early stopping patience, add it to the callbacks
    if config["early_stopping_patience"] > 0 and validation_dataset:
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_CER_metric',
            patience=config["early_stopping_patience"],
            restore_best_weights=True,
            mode='min'
        )
        callbacks.append(early_stopping)

    # Determine the number of steps per epoch.
    # Always provide a concrete value (defaulting to the number of training
    # batches) so Keras reuses a single tf.data iterator across epochs. A
    # None value makes Keras rebuild the iterator — and with it the
    # full-corpus shuffle buffer + worker pool — every epoch, ratcheting
    # host RAM.
    steps_per_epoch = config["steps_per_epoch"] \
        if config["steps_per_epoch"] else data_manager.get_train_batches()

    # Train the model
    # NOTE: shuffle is not applicable to tf.data.Dataset inputs (the dataset
    # is already shuffled in the data pipeline), so it is not passed here.
    history = model.fit(
        training_dataset,
        validation_data=validation_dataset,
        epochs=config["epochs"],
        callbacks=callbacks,
        steps_per_epoch=steps_per_epoch,
        verbose=config["training_verbosity_mode"]
    )

    return history


def plot_metric(metric, history, title, output_path, plot_validation_metric):
    plt.style.use("ggplot")
    plt.figure()

    # Check if the metric exists in the history
    if metric not in history.history:
        raise ValueError(f"Metric '{metric}' not found in history")

    # Plot the training metric
    plt.plot(history.history[metric], label='Training ' + metric)

    # Plot the validation metric if requested
    if plot_validation_metric:
        print(f"Validation metric: val_{metric}")
        val_metric = f"val_{metric}"
        if val_metric not in history.history:
            raise ValueError(f"Validation metric '{val_metric}' not found in history")
        plt.plot(history.history[val_metric], label=f"Validation {metric}")

    plt.title(title)
    plt.xlabel("Epoch #")
    plt.ylabel(metric)
    plt.legend(loc="upper right")
    plt.savefig(output_path)
    plt.close()


def plot_training_history(history: tf.keras.callbacks.History,
                          output_path: str,
                          plot_validation: bool = False) -> None:
    """
    Plots the training history of a Keras model, including loss and Character
    Error Rate (CER).

    Parameters
    ----------
    history : tf.keras.callbacks.History
        The training history object returned by a model training process,
        containing metrics like loss and CER over epochs.
    output_path : str
        Path to save the plots.
    plot_validation : bool, default False
        Whether to plot validation metrics.

    Notes
    -----
    This function generates and saves two plots: one for training loss and the
    other for Character Error Rate (CER).
    """

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    plot_metric(metric="loss",
                history=history,
                title="Training Loss",
                output_path=os.path.join(output_path, 'loss_plot.png'),
                plot_validation_metric=plot_validation)
    plot_metric(metric="CER_metric",
                history=history,
                title="Character Error Rate (CER)",
                output_path=os.path.join(output_path, 'cer_plot.png'),
                plot_validation_metric=plot_validation)
