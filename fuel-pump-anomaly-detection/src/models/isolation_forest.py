"""
This module implements the Isolation Forest algorithm for anomaly detection.
This is a tree-based model that is efficient for identifying outliers in
multidimensional data.
"""

import pandas as pd
from sklearn.ensemble import IsolationForest

class PumpIsolationForest:
    """
    An Isolation Forest model for detecting anomalies in pump sensor data.

    This class is a wrapper around the scikit-learn IsolationForest implementation.
    It is configured with parameters that are commonly tuned for industrial
    time-series data. This model is unsupervised and does not require training
    on purely normal data.

    Attributes:
        contamination_rate (float): The expected proportion of anomalies in the
                                    dataset. This is a key hyperparameter.
        n_estimators (int): The number of base estimators (trees) in the ensemble.
        model (IsolationForest): The scikit-learn IsolationForest model instance.
    """
    def __init__(self, contamination_rate: float = 0.1, n_estimators: int = 100):
        """
        Initializes the PumpIsolationForest model.

        Args:
            contamination_rate (float): The estimated proportion of outliers in
                                        the data.
            n_estimators (int): The number of trees to build in the forest.
        """
        self.contamination_rate = contamination_rate
        self.n_estimators = n_estimators
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination_rate,
            max_samples='auto',
            random_state=42,
            n_jobs=-1  # Use all available CPU cores
        )

    def train_and_detect(self, data: pd.DataFrame) -> (pd.Series, pd.Series):
        """
        Trains the Isolation Forest model and detects anomalies.

        The feature engineering (e.g., rolling stats, lags) should be performed
        on the input data before calling this method.

        Args:
            data (pd.DataFrame): The input DataFrame containing feature-engineered
                                 sensor data.

        Returns:
            tuple: A tuple containing:
                   - anomaly_scores (pd.Series): The anomaly score for each data
                                                 point. Lower scores are more anomalous.
                   - predictions (pd.Series): A boolean series where True indicates
                                              an anomaly.
        """
        print("Training Isolation Forest and detecting anomalies...")

        # The model returns 1 for inliers, -1 for outliers.
        predictions_raw = self.model.fit_predict(data)

        # Convert to boolean: True for anomalies (-1), False for normal (1)
        predictions = pd.Series(predictions_raw == -1, index=data.index)

        # Get the anomaly scores (the lower, the more abnormal)
        anomaly_scores = pd.Series(self.model.decision_function(data), index=data.index)

        print(f"Detected {predictions.sum()} anomalies out of {len(data)} data points.")

        return anomaly_scores, predictions

    def get_feature_importance(self, data: pd.DataFrame):
        """
        Placeholder for feature importance calculation.

        Native Isolation Forest in scikit-learn does not directly provide
        feature importances. However, this can be approximated by training
        a standard RandomForest on the anomaly labels predicted by the IForest
        or by using SHAP.

        Args:
            data (pd.DataFrame): The input data used for training.

        Returns:
            dict: A dictionary of feature importances (placeholder).
        """
        print("Note: Native Isolation Forest does not provide direct feature importances.")
        print("Consider using SHAP or a proxy model (e.g., RandomForest) for interpretation.")

        # Example of a proxy method:
        # from sklearn.ensemble import RandomForestClassifier
        # _, predictions = self.train_and_detect(data)
        # proxy_model = RandomForestClassifier()
        # proxy_model.fit(data, predictions)
        # importances = proxy_model.feature_importances_
        # feature_importance_dict = dict(zip(data.columns, importances))
        # return feature_importance_dict

        return {"placeholder": "Feature importance not implemented"}
