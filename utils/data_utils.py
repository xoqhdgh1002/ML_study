"""
Data loading and preprocessing utilities
"""

import numpy as np
import pandas as pd
import h5py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class DataGenerator:
    """
    Custom data generator for batch training
    Based on L1METML DataGenerator pattern
    """

    def __init__(self, data_path, batch_size=32, shuffle=True):
        self.data_path = data_path
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = None

    def __len__(self):
        """Number of batches per epoch"""
        return int(np.floor(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        """Generate one batch of data"""
        batch_indices = self.indices[
            index * self.batch_size : (index + 1) * self.batch_size
        ]
        X, y = self._load_batch(batch_indices)
        return X, y

    def _load_batch(self, indices):
        """Load a batch from disk"""
        raise NotImplementedError("Subclass must implement _load_batch")

    def on_epoch_end(self):
        """Updates indices after each epoch"""
        if self.shuffle:
            np.random.shuffle(self.indices)


def load_hdf5_data(filepath, dataset_name="data"):
    """
    Load data from HDF5 file

    Args:
        filepath: Path to HDF5 file
        dataset_name: Name of dataset in HDF5 file

    Returns:
        numpy array of data
    """
    with h5py.File(filepath, "r") as f:
        data = f[dataset_name][:]
    return data


def save_hdf5_data(filepath, data, dataset_name="data"):
    """
    Save data to HDF5 file

    Args:
        filepath: Path to save HDF5 file
        data: Data to save
        dataset_name: Name for dataset in HDF5 file
    """
    with h5py.File(filepath, "w") as f:
        f.create_dataset(dataset_name, data=data)


def prepare_data(X, y, test_size=0.2, val_size=0.1, random_state=42, scale=True):
    """
    Prepare data for training: split and optionally scale

    Args:
        X: Features
        y: Labels
        test_size: Fraction for test set
        val_size: Fraction for validation set (from training set)
        random_state: Random seed
        scale: Whether to scale features

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, scaler
    """
    # Split into train+val and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Split train+val into train and val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
    )

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


def normalize_data(data, method="standard", axis=0):
    """
    Normalize data using specified method

    Args:
        data: Data to normalize
        method: 'standard', 'minmax', or 'custom'
        axis: Axis along which to normalize

    Returns:
        Normalized data and scaler
    """
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
        normalized = scaler.fit_transform(data).flatten()
    else:
        normalized = scaler.fit_transform(data)

    return normalized, scaler
