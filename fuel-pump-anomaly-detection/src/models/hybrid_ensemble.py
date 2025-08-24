"""
This module implements a hybrid ensemble model that combines the predictions
from multiple anomaly detection models to improve overall accuracy and
robustness.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression

class HybridEnsemble:
    """
    A hybrid ensemble for combining multiple anomaly detection models.

    This class provides two main strategies for combining model outputs:
    1. Weighted Voting/Averaging: A simple but effective method where the
       final anomaly score is a weighted average of the scores from the
       base models.
    2. Stacking: A more sophisticated approach that uses a meta-learner
       (e.g., Logistic Regression) to learn the optimal way to combine
       the base model predictions.

    Attributes:
        models (dict): A dictionary of trained model instances, where keys are
                       model names and values are the model objects.
        weights (dict): A dictionary of weights for the weighted average method.
        meta_learner: A scikit-learn compatible model to use for stacking.
        scaler: A scaler to normalize the outputs of different models.
    """
    def __init__(self, models_dict: dict):
        """
        Initializes the HybridEnsemble.

        Args:
            models_dict (dict): A dictionary of trained model objects.
                                Example: {'lstm': lstm_model, 'iforest': iforest_model}
        """
        if not models_dict:
            raise ValueError("The models_dict cannot be empty.")
        self.models = models_dict
        self.weights = None
        self.meta_learner = None
        self.scaler = MinMaxScaler()

    def _get_model_predictions(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generates normalized anomaly scores from all base models.
        """
        predictions_df = pd.DataFrame(index=data.index)

        # Note: The data passed here must be appropriate for each model.
        # For sequence models (LSTM, Transformer), you might need to handle
        # the sequence creation and prediction alignment carefully.
        # This implementation assumes the predictions can be aligned to the
        # original data's index.

        if 'lstm' in self.models:
            # This is a simplified example. In practice, you need to align
            # the sequence-level predictions back to the original timestamps.
            errors, _, _ = self.models['lstm'].detect_anomalies(data)
            # This alignment is tricky. Let's assume the error corresponds to the end of the sequence.
            s_len = self.models['lstm'].sequence_length
            predictions_df['lstm'] = pd.Series(errors, index=data.index[s_len-1:])

        if 'iforest' in self.models:
            scores, _ = self.models['iforest'].train_and_detect(data)
            # IForest scores are lower for anomalies, so we invert them.
            predictions_df['iforest'] = -scores

        if 'transformer' in self.models:
            # Similar to LSTM, requires careful sequence-to-timestamp alignment.
            scores = self.models['transformer'].predict(data)
            s_len = self.models['transformer'].seq_len
            predictions_df['transformer'] = pd.Series(scores, index=data.index[s_len-1:])

        # Fill NaNs that result from sequence models and normalize
        predictions_df.fillna(method='bfill', inplace=True)
        predictions_df.fillna(method='ffill', inplace=True) # Fill any remaining

        # Normalize all scores to a [0, 1] range
        return pd.DataFrame(self.scaler.fit_transform(predictions_df),
                            columns=predictions_df.columns,
                            index=predictions_df.index)

    def predict_weighted_average(self, data: pd.DataFrame, weights: dict) -> pd.Series:
        """
        Predicts anomalies using a weighted average of model scores.

        Args:
            data (pd.DataFrame): The input data.
            weights (dict): A dictionary of weights for each model.
                            Example: {'lstm': 0.5, 'iforest': 0.3, 'transformer': 0.2}

        Returns:
            pd.Series: The final weighted anomaly scores.
        """
        if sum(weights.values()) != 1.0:
            raise ValueError("The sum of weights must be 1.0.")
        self.weights = weights

        model_scores = self._get_model_predictions(data)

        final_scores = pd.Series(0.0, index=model_scores.index)
        for model_name, weight in self.weights.items():
            if model_name in model_scores.columns:
                final_scores += model_scores[model_name] * weight

        return final_scores

    def fit_meta_learner(self, data: pd.DataFrame, true_labels: pd.Series):
        """
        Trains a meta-learner on the predictions of the base models.

        Args:
            data (pd.DataFrame): The training data for the base models.
            true_labels (pd.Series): The ground truth anomaly labels.
        """
        print("Training the meta-learner...")
        self.meta_learner = LogisticRegression(class_weight='balanced', random_state=42)

        # Get predictions from base models to use as features for the meta-learner
        X_meta = self._get_model_predictions(data)

        # Align labels with the prediction features
        y_meta = true_labels.loc[X_meta.index]

        self.meta_learner.fit(X_meta, y_meta)
        print("Meta-learner training complete.")

    def predict_with_meta_learner(self, data: pd.DataFrame) -> pd.Series:
        """
        Predicts anomalies using the trained meta-learner.

        Returns:
            pd.Series: The anomaly probabilities from the meta-learner.
        """
        if self.meta_learner is None:
            raise ValueError("The meta-learner has not been trained. Call fit_meta_learner() first.")

        X_meta = self._get_model_predictions(data)

        # Return the probability of the positive class (anomaly)
        return pd.Series(self.meta_learner.predict_proba(X_meta)[:, 1], index=X_meta.index)
