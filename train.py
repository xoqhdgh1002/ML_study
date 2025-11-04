"""
Basic training script for ML experiments
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras

from models.simple_models import create_mlp
from utils.data_utils import prepare_data
from utils.plot_utils import plot_training_history
from utils.training_utils import create_callbacks, save_config


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train a simple ML model")

    parser.add_argument("--data", type=str, required=True, help="Path to data file")
    parser.add_argument("--output", type=str, default="./experiments/test",
                        help="Output directory")
    parser.add_argument("--model-type", type=str, default="mlp",
                        choices=["mlp", "cnn", "lstm"],
                        help="Model architecture")
    parser.add_argument("--units", type=int, nargs="+", default=[64, 32, 16],
                        help="Hidden layer units")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--activation", type=str, default="relu",
                        help="Activation function")
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["adam", "sgd", "rmsprop"],
                        help="Optimizer")
    parser.add_argument("--use-clr", action="store_true",
                        help="Use cyclical learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    return parser.parse_args()


def create_optimizer(name, learning_rate):
    """Create optimizer"""
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=learning_rate)
    elif name == "sgd":
        return keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def main():
    """Main training function"""
    args = parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Save configuration
    config = vars(args)
    save_config(config, args.output)

    print("=" * 50)
    print("Training Configuration:")
    print("=" * 50)
    for key, value in config.items():
        print(f"{key:20s}: {value}")
    print("=" * 50)

    # Load data (you'll need to implement this based on your data format)
    # For now, this is a placeholder
    print("\nLoading data...")
    # X, y = load_your_data(args.data)
    # For demonstration, create dummy data
    X = np.random.randn(1000, 20)
    y = np.random.randint(0, 2, size=(1000,))

    # Prepare data
    print("Preparing data...")
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_data(
        X, y, test_size=0.2, val_size=0.1, random_state=args.seed
    )

    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")

    # Create model
    print("\nCreating model...")
    input_dim = X_train.shape[1]
    output_dim = len(np.unique(y))

    if args.model_type == "mlp":
        model = create_mlp(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_units=args.units,
            activation=args.activation,
            dropout_rate=args.dropout,
            output_activation="softmax" if output_dim > 1 else "sigmoid",
        )
    else:
        raise NotImplementedError(f"Model type {args.model_type} not implemented yet")

    # Compile model
    optimizer = create_optimizer(args.optimizer, args.learning_rate)
    loss = "sparse_categorical_crossentropy" if output_dim > 1 else "binary_crossentropy"
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])

    # Print model summary
    model.summary()

    # Create callbacks
    callbacks = create_callbacks(
        output_dir=args.output,
        monitor="val_loss",
        patience=10,
        use_clr=args.use_clr,
        base_lr=args.learning_rate * 0.3,
        max_lr=args.learning_rate,
    )

    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test loss: {test_results[0]:.4f}")
    print(f"Test accuracy: {test_results[1]:.4f}")

    # Save final model
    final_model_path = os.path.join(args.output, "final_model.h5")
    model.save(final_model_path)
    print(f"\nSaved final model to {final_model_path}")

    # Plot training history
    print("\nPlotting training history...")
    plot_path = os.path.join(args.output, "training_history.png")
    plot_training_history(history, metrics=["loss", "accuracy"], save_path=plot_path)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
