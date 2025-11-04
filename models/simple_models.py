"""
Simple model architectures for experiments
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def create_mlp(
    input_dim,
    output_dim,
    hidden_units=[64, 32, 16],
    activation="relu",
    dropout_rate=0.2,
    output_activation=None,
):
    """
    Create a simple Multi-Layer Perceptron

    Args:
        input_dim: Input dimension
        output_dim: Output dimension
        hidden_units: List of hidden layer sizes
        activation: Activation function
        dropout_rate: Dropout rate
        output_activation: Output activation (None, 'softmax', 'sigmoid', etc.)

    Returns:
        Keras model
    """
    model = keras.Sequential(name="MLP")

    # Input layer
    model.add(layers.Input(shape=(input_dim,)))

    # Hidden layers
    for i, units in enumerate(hidden_units):
        model.add(layers.Dense(units, activation=activation, name=f"dense_{i+1}"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_{i+1}"))

    # Output layer
    model.add(layers.Dense(output_dim, activation=output_activation, name="output"))

    return model


def create_cnn(
    input_shape,
    output_dim,
    conv_filters=[32, 64, 128],
    dense_units=[128, 64],
    activation="relu",
    dropout_rate=0.2,
    output_activation=None,
):
    """
    Create a simple Convolutional Neural Network

    Args:
        input_shape: Input shape (height, width, channels)
        output_dim: Output dimension
        conv_filters: List of filter sizes for conv layers
        dense_units: List of dense layer sizes
        activation: Activation function
        dropout_rate: Dropout rate
        output_activation: Output activation

    Returns:
        Keras model
    """
    model = keras.Sequential(name="CNN")

    # Input
    model.add(layers.Input(shape=input_shape))

    # Convolutional layers
    for i, filters in enumerate(conv_filters):
        model.add(
            layers.Conv2D(
                filters,
                kernel_size=(3, 3),
                activation=activation,
                padding="same",
                name=f"conv_{i+1}",
            )
        )
        model.add(layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{i+1}"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_conv_{i+1}"))

    # Flatten
    model.add(layers.Flatten())

    # Dense layers
    for i, units in enumerate(dense_units):
        model.add(layers.Dense(units, activation=activation, name=f"dense_{i+1}"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_dense_{i+1}"))

    # Output
    model.add(layers.Dense(output_dim, activation=output_activation, name="output"))

    return model


def create_lstm(
    input_shape,
    output_dim,
    lstm_units=[64, 32],
    dense_units=[32],
    activation="relu",
    dropout_rate=0.2,
    output_activation=None,
    return_sequences=False,
):
    """
    Create a simple LSTM network for sequence data

    Args:
        input_shape: Input shape (timesteps, features)
        output_dim: Output dimension
        lstm_units: List of LSTM layer sizes
        dense_units: List of dense layer sizes
        activation: Activation function for dense layers
        dropout_rate: Dropout rate
        output_activation: Output activation
        return_sequences: Whether final LSTM returns sequences

    Returns:
        Keras model
    """
    model = keras.Sequential(name="LSTM")

    # Input
    model.add(layers.Input(shape=input_shape))

    # LSTM layers
    for i, units in enumerate(lstm_units):
        return_seq = True if i < len(lstm_units) - 1 else return_sequences
        model.add(
            layers.LSTM(units, return_sequences=return_seq, name=f"lstm_{i+1}")
        )
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_lstm_{i+1}"))

    # Dense layers
    for i, units in enumerate(dense_units):
        model.add(layers.Dense(units, activation=activation, name=f"dense_{i+1}"))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate, name=f"dropout_dense_{i+1}"))

    # Output
    model.add(layers.Dense(output_dim, activation=output_activation, name="output"))

    return model


def create_autoencoder(input_dim, encoding_dim, hidden_units=[128, 64]):
    """
    Create a simple autoencoder

    Args:
        input_dim: Input dimension
        encoding_dim: Encoding dimension (bottleneck)
        hidden_units: List of hidden layer sizes for encoder

    Returns:
        encoder, decoder, autoencoder models
    """
    # Encoder
    encoder_input = layers.Input(shape=(input_dim,), name="encoder_input")
    x = encoder_input

    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, activation="relu", name=f"encoder_dense_{i+1}")(x)

    encoding = layers.Dense(encoding_dim, activation="relu", name="encoding")(x)

    encoder = keras.Model(encoder_input, encoding, name="encoder")

    # Decoder
    decoder_input = layers.Input(shape=(encoding_dim,), name="decoder_input")
    x = decoder_input

    for i, units in enumerate(reversed(hidden_units)):
        x = layers.Dense(units, activation="relu", name=f"decoder_dense_{i+1}")(x)

    decoder_output = layers.Dense(input_dim, activation="sigmoid", name="decoder_output")(x)

    decoder = keras.Model(decoder_input, decoder_output, name="decoder")

    # Autoencoder
    autoencoder_input = layers.Input(shape=(input_dim,), name="autoencoder_input")
    encoded = encoder(autoencoder_input)
    decoded = decoder(encoded)

    autoencoder = keras.Model(autoencoder_input, decoded, name="autoencoder")

    return encoder, decoder, autoencoder
