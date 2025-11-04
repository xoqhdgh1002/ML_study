"""
Training utilities and callbacks
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras


class CyclicalLearningRate(keras.callbacks.Callback):
    """
    Cyclical learning rate callback
    Based on L1METML implementation
    """

    def __init__(
        self, base_lr=0.001, max_lr=0.006, step_size=2000, mode="triangular"
    ):
        super().__init__()
        self.base_lr = base_lr
        self.max_lr = max_lr
        self.step_size = step_size
        self.mode = mode
        self.clr_iterations = 0.0
        self.trn_iterations = 0.0
        self.history = {}

    def clr(self):
        cycle = np.floor(1 + self.clr_iterations / (2 * self.step_size))
        x = np.abs(self.clr_iterations / self.step_size - 2 * cycle + 1)

        if self.mode == "triangular":
            lr = self.base_lr + (self.max_lr - self.base_lr) * np.maximum(0, (1 - x))
        elif self.mode == "triangular2":
            lr = self.base_lr + (self.max_lr - self.base_lr) * np.maximum(
                0, (1 - x)
            ) / float(2 ** (cycle - 1))
        elif self.mode == "exp_range":
            lr = self.base_lr + (self.max_lr - self.base_lr) * np.maximum(
                0, (1 - x)
            ) * (0.99999**self.clr_iterations)

        return lr

    def on_train_begin(self, logs=None):
        logs = logs or {}
        if self.clr_iterations == 0:
            keras.backend.set_value(self.model.optimizer.lr, self.base_lr)
        else:
            keras.backend.set_value(self.model.optimizer.lr, self.clr())

    def on_batch_end(self, epoch, logs=None):
        logs = logs or {}
        self.trn_iterations += 1
        self.clr_iterations += 1
        keras.backend.set_value(self.model.optimizer.lr, self.clr())


def create_callbacks(
    output_dir,
    monitor="val_loss",
    patience=10,
    use_clr=False,
    base_lr=0.001,
    max_lr=0.006,
):
    """
    Create standard callbacks for training

    Args:
        output_dir: Directory to save checkpoints and logs
        monitor: Metric to monitor
        patience: Patience for early stopping
        use_clr: Whether to use cyclical learning rate
        base_lr: Base learning rate for CLR
        max_lr: Maximum learning rate for CLR

    Returns:
        List of callbacks
    """
    os.makedirs(output_dir, exist_ok=True)

    callbacks = []

    # Model checkpoint
    checkpoint_path = os.path.join(output_dir, "best_model.h5")
    callbacks.append(
        keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor=monitor,
            save_best_only=True,
            mode="min" if "loss" in monitor else "max",
            verbose=1,
        )
    )

    # Early stopping
    callbacks.append(
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True, verbose=1
        )
    )

    # TensorBoard
    log_dir = os.path.join(output_dir, "logs")
    callbacks.append(keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1))

    # Learning rate scheduler
    if use_clr:
        callbacks.append(CyclicalLearningRate(base_lr=base_lr, max_lr=max_lr))
    else:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor, factor=0.5, patience=5, min_lr=1e-7, verbose=1
            )
        )

    # CSV logger
    csv_path = os.path.join(output_dir, "training_log.csv")
    callbacks.append(keras.callbacks.CSVLogger(csv_path))

    return callbacks


def save_config(config_dict, output_dir):
    """
    Save configuration to JSON file

    Args:
        config_dict: Configuration dictionary
        output_dir: Directory to save config
    """
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, "config.json")

    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"Saved config to {config_path}")


def load_config(config_path):
    """
    Load configuration from JSON file

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, "r") as f:
        config = json.load(f)

    return config


class MetricsLogger:
    """Simple metrics logger for tracking training progress"""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.metrics = {}
        os.makedirs(output_dir, exist_ok=True)

    def log(self, epoch, metrics_dict):
        """Log metrics for an epoch"""
        for key, value in metrics_dict.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)

    def save(self, filename="metrics.json"):
        """Save metrics to file"""
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"Saved metrics to {filepath}")

    def load(self, filename="metrics.json"):
        """Load metrics from file"""
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "r") as f:
            self.metrics = json.load(f)
        return self.metrics
