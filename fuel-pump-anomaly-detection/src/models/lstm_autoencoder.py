"""
This module implements an LSTM-based autoencoder for anomaly detection in
time-series sensor data. The model is trained on normal operational data and
identifies anomalies by detecting high reconstruction errors.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, RepeatVector, TimeDistributed

class LSTMAutoencoder:
    """
    An LSTM Autoencoder for time-series anomaly detection.

    This class defines a Keras-based LSTM autoencoder model. The architecture
    is designed to learn a compressed representation of normal time-series
    sequences. Anomalies are detected when the model fails to reconstruct
    an input sequence accurately, resulting in a high reconstruction error.

    Attributes:
        sequence_length (int): The length of the input sequences.
        num_features (int): The number of features in the input data.
        encoding_dim (int): The dimensionality of the compressed representation.
        model (tf.keras.Model): The compiled Keras model.
        history (tf.keras.callbacks.History): The training history.
        threshold (float): The anomaly detection threshold based on training data.
    """
    def __init__(self, sequence_length: int, num_features: int, encoding_dim: int = 32):
        """
        Initializes and builds the LSTM Autoencoder model.

        Args:
            sequence_length (int): The number of time steps in each sequence.
            num_features (int): The number of features for each time step.
            encoding_dim (int): The size of the latent space representation.
        """
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.encoding_dim = encoding_dim
        self.model = self._build_model()
        self.history = None
        self.threshold = 0.0

    def _build_model(self):
        """Constructs the LSTM autoencoder architecture."""
        # Encoder
        inputs = Input(shape=(self.sequence_length, self.num_features))
        encoder = LSTM(128, activation='relu', return_sequences=True)(inputs)
        encoder = Dropout(0.2)(encoder)
        encoder = LSTM(64, activation='relu', return_sequences=False)(encoder)
        encoder = Dropout(0.2)(encoder)

        # Bottleneck
        bottleneck = Dense(self.encoding_dim, activation='relu')(encoder)

        # Decoder
        decoder = RepeatVector(self.sequence_length)(bottleneck)
        decoder = LSTM(64, activation='relu', return_sequences=True)(decoder)
        decoder = Dropout(0.2)(decoder)
        decoder = LSTM(128, activation='relu', return_sequences=True)(decoder)
        decoder = Dropout(0.2)(decoder)

        # Output layer
        output = TimeDistributed(Dense(self.num_features))(decoder)

        model = Model(inputs=inputs, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        model.summary()
        return model

    def _create_sequences(self, data: pd.DataFrame):
        """Converts a time-series DataFrame into sequences."""
        sequences = []
        for i in range(len(data) - self.sequence_length + 1):
            sequences.append(data.iloc[i:(i + self.sequence_length)].values)
        return np.array(sequences)

    def train(self, normal_data: pd.DataFrame, epochs: int = 50, batch_size: int = 32):
        """
        Trains the autoencoder on normal (anomaly-free) data.

        Args:
            normal_data (pd.DataFrame): A DataFrame of normal operational data.
            epochs (int): The number of training epochs.
            batch_size (int): The size of the training batches.
        """
        print("Creating training sequences...")
        X_train = self._create_sequences(normal_data)

        print("Starting model training...")
        self.history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, mode='min')
            ]
        )

        # Set the anomaly detection threshold
        X_train_pred = self.model.predict(X_train)
        train_mse_loss = np.mean(np.square(X_train_pred - X_train), axis=(1,2))
        self.threshold = np.max(train_mse_loss) # A more conservative threshold
        print(f"Anomaly detection threshold set to: {self.threshold}")

    def detect_anomalies(self, data: pd.DataFrame, threshold_percentile: int = 95):
        """
        Detects anomalies in new data based on reconstruction error.

        Args:
            data (pd.DataFrame): The data to check for anomalies.
            threshold_percentile (int): The percentile of reconstruction errors
                                        on the training data to use as the threshold.
                                        This is an alternative to the max error.

        Returns:
            tuple: A tuple containing:
                   - reconstruction_errors (np.ndarray): The MSE for each sequence.
                   - anomaly_threshold (float): The calculated threshold.
                   - anomalies (np.ndarray): A boolean array indicating anomalies.
        """
        if self.threshold == 0.0:
            raise ValueError("Model has not been trained. Please call train() first.")

        print("Creating test sequences...")
        X_test = self._create_sequences(data)

        print("Calculating reconstruction errors...")
        X_test_pred = self.model.predict(X_test)
        reconstruction_errors = np.mean(np.square(X_test_pred - X_test), axis=(1,2))

        # Use the pre-set threshold, but also calculate the percentile for reference
        anomaly_threshold = self.threshold
        if threshold_percentile:
             # This can be used if a less conservative threshold is desired
             # For example, by fitting on training data reconstruction errors
             # and then applying percentile here
             pass

        anomalies = reconstruction_errors > anomaly_threshold

        print(f"Detected {np.sum(anomalies)} anomalies.")
        return reconstruction_errors, anomaly_threshold, anomalies
