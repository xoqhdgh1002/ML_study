"""
Custom loss functions
"""

import tensorflow as tf
from tensorflow import keras


class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for handling class imbalance
    """

    def __init__(self, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma

    def call(self, y_true, y_pred):
        # Clip predictions to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)

        # Calculate cross entropy
        ce = -y_true * tf.math.log(y_pred)

        # Calculate focal loss
        focal_loss = self.alpha * tf.pow(1 - y_pred, self.gamma) * ce

        return tf.reduce_mean(focal_loss)


class WeightedMSE(keras.losses.Loss):
    """
    Weighted Mean Squared Error
    """

    def __init__(self, weights=None, **kwargs):
        super().__init__(**kwargs)
        self.weights = weights

    def call(self, y_true, y_pred):
        squared_error = tf.square(y_true - y_pred)

        if self.weights is not None:
            squared_error = squared_error * self.weights

        return tf.reduce_mean(squared_error)


def huber_loss(y_true, y_pred, delta=1.0):
    """
    Huber loss - less sensitive to outliers than MSE

    Args:
        y_true: True values
        y_pred: Predicted values
        delta: Threshold parameter

    Returns:
        Huber loss
    """
    error = y_true - y_pred
    abs_error = tf.abs(error)

    quadratic = tf.minimum(abs_error, delta)
    linear = abs_error - quadratic

    loss = 0.5 * quadratic**2 + delta * linear

    return tf.reduce_mean(loss)


def custom_mae_with_penalty(y_true, y_pred, penalty_weight=0.1):
    """
    MAE with additional penalty for large errors

    Args:
        y_true: True values
        y_pred: Predicted values
        penalty_weight: Weight for the penalty term

    Returns:
        Custom MAE loss
    """
    mae = tf.reduce_mean(tf.abs(y_true - y_pred))
    large_error_penalty = tf.reduce_mean(tf.square(y_true - y_pred))

    return mae + penalty_weight * large_error_penalty
