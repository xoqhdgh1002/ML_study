"""
Plotting and visualization utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc


# Set default style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12


def plot_training_history(history, metrics=["loss", "accuracy"], save_path=None):
    """
    Plot training history

    Args:
        history: Training history object or dict
        metrics: List of metrics to plot
        save_path: Path to save figure
    """
    if hasattr(history, "history"):
        history = history.history

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))

    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        if metric in history:
            ax.plot(history[metric], label=f"Train {metric}")
        if f"val_{metric}" in history:
            ax.plot(history[f"val_{metric}"], label=f"Val {metric}")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"{metric.capitalize()} vs. Epoch")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved training history plot to {save_path}")

    plt.show()


def plot_confusion_matrix(y_true, y_pred, labels=None, save_path=None):
    """
    Plot confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
        save_path: Path to save figure
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved confusion matrix to {save_path}")

    plt.show()


def plot_roc_curve(y_true, y_score, save_path=None):
    """
    Plot ROC curve

    Args:
        y_true: True binary labels
        y_score: Predicted scores/probabilities
        save_path: Path to save figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved ROC curve to {save_path}")

    plt.show()


def plot_predictions(y_true, y_pred, title="Predictions vs. True Values", save_path=None):
    """
    Plot predictions vs true values for regression

    Args:
        y_true: True values
        y_pred: Predicted values
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--", lw=2)
    plt.xlabel("True Values")
    plt.ylabel("Predicted Values")
    plt.title(title)
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved predictions plot to {save_path}")

    plt.show()


def plot_distribution(data, labels=None, title="Data Distribution", save_path=None):
    """
    Plot data distribution

    Args:
        data: Data to plot (can be list of arrays for multiple distributions)
        labels: Labels for each distribution
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))

    if isinstance(data, list):
        for i, d in enumerate(data):
            label = labels[i] if labels else f"Data {i}"
            plt.hist(d, bins=50, alpha=0.6, label=label)
    else:
        plt.hist(data, bins=50, alpha=0.7)

    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.title(title)
    if labels:
        plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved distribution plot to {save_path}")

    plt.show()
