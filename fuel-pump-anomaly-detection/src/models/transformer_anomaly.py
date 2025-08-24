"""
This module implements a Transformer-based model for anomaly detection in
time-series data. It uses a multi-head attention mechanism to capture complex
temporal patterns.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Dropout, LayerNormalization,
                                     MultiHeadAttention, GlobalAveragePooling1D)
from tensorflow.keras.models import Model

class TransformerEncoderLayer(tf.keras.layers.Layer):
    """A single layer of the Transformer encoder."""
    def __init__(self, d_model, n_heads, dff, rate=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.mha = MultiHeadAttention(num_heads=n_heads, key_dim=d_model)
        self.ffn = tf.keras.Sequential([
            Dense(dff, activation='relu'),
            Dense(d_model)
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, x, training):
        attn_output = self.mha(x, x, x)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2

class PositionalEncoding(tf.keras.layers.Layer):
    """Injects positional information into the input sequence."""
    def __init__(self, position, d_model):
        super(PositionalEncoding, self).__init__()
        self.pos_encoding = self.positional_encoding(position, d_model)

    def get_angles(self, position, i, d_model):
        angles = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
        return position * angles

    def positional_encoding(self, position, d_model):
        angle_rads = self.get_angles(
            np.arange(position)[:, np.newaxis],
            np.arange(d_model)[np.newaxis, :],
            d_model
        )
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        pos_encoding = angle_rads[np.newaxis, ...]
        return tf.cast(pos_encoding, dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]

class TransformerAnomalyDetector:
    """
    A Transformer-based model for time-series anomaly detection.

    This model uses an encoder-only Transformer architecture to learn the
    patterns in sequential data. It is trained as a classifier to distinguish
    between normal and anomalous sequences.

    Attributes:
        seq_len (int): The length of the input sequences.
        d_model (int): The dimensionality of the model's embeddings.
        n_heads (int): The number of attention heads.
        model (tf.keras.Model): The compiled Keras model.
    """
    def __init__(self, seq_len: int, num_features: int, d_model: int = 128, n_heads: int = 8, num_encoder_layers: int = 2):
        self.seq_len = seq_len
        self.num_features = num_features
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_encoder_layers = num_encoder_layers
        self.model = self._build_model()

    def _build_model(self):
        """Builds the Transformer encoder model for anomaly detection."""
        inputs = Input(shape=(self.seq_len, self.num_features))

        # Dense layer to project input features to d_model
        x = Dense(self.d_model)(inputs)
        x = PositionalEncoding(self.seq_len, self.d_model)(x)

        for _ in range(self.num_encoder_layers):
            x = TransformerEncoderLayer(d_model=self.d_model, n_heads=self.n_heads, dff=self.d_model*2)(x)

        # Global average pooling to get a fixed-size representation
        x = GlobalAveragePooling1D()(x)
        x = Dropout(0.2)(x)
        x = Dense(self.d_model // 2, activation='relu')(x)

        # Output layer for binary classification (normal vs. anomaly)
        outputs = Dense(1, activation='sigmoid')(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.summary()
        return model

    def _create_sequences(self, data: pd.DataFrame, labels: pd.Series):
        """Creates sequences and corresponding labels."""
        sequences, sequence_labels = [], []
        for i in range(len(data) - self.seq_len + 1):
            sequences.append(data.iloc[i:(i + self.seq_len)].values)
            # Label of a sequence is determined by the last element's label
            sequence_labels.append(labels.iloc[i + self.seq_len - 1])
        return np.array(sequences), np.array(sequence_labels)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, epochs: int = 20, batch_size: int = 32):
        """
        Trains the Transformer model.

        Note: This model is supervised and requires labels for training. For
        unsupervised scenarios, the architecture could be adapted to a
        reconstruction task, similar to the LSTM autoencoder.

        Args:
            X_train (pd.DataFrame): The training feature data.
            y_train (pd.Series): The training labels (0 for normal, 1 for anomaly).
            epochs (int): The number of training epochs.
            batch_size (int): The size of the training batches.
        """
        print("Creating training sequences for the Transformer model...")
        X_sequences, y_sequences = self._create_sequences(X_train, y_train)

        print("Starting Transformer model training...")
        self.model.fit(
            X_sequences, y_sequences,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, mode='min')
            ]
        )

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Predicts anomaly scores for new data.

        Args:
            data (pd.DataFrame): The data to make predictions on.

        Returns:
            np.ndarray: An array of anomaly scores (probabilities).
        """
        print("Creating prediction sequences...")
        # Create dummy labels for sequence creation
        dummy_labels = pd.Series(np.zeros(len(data)))
        X_sequences, _ = self._create_sequences(data, dummy_labels)

        print("Making predictions with the Transformer model...")
        anomaly_scores = self.model.predict(X_sequences)
        return anomaly_scores.flatten()
