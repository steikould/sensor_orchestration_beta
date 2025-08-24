"""
This module provides a comprehensive framework for evaluating and comparing
the performance of anomaly detection models. It includes various metrics,
visualizations, and utilities for a thorough analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    average_precision_score
)

class ModelEvaluator:
    """
    A class for evaluating and comparing anomaly detection models.

    This evaluator takes trained models and test data to generate a suite
    of performance metrics and visualizations. It is designed to handle
    the nuances of evaluating models on imbalanced datasets, which are
    common in anomaly detection tasks.

    Attributes:
        models (dict): A dictionary of trained model instances.
        X_test (pd.DataFrame): The test feature data.
        y_test (pd.Series): The ground truth labels for the test data.
        results (pd.DataFrame): A DataFrame to store the evaluation results.
    """
    def __init__(self, models: dict, X_test: pd.DataFrame, y_test: pd.Series):
        """
        Initializes the ModelEvaluator.

        Args:
            models (dict): A dictionary of trained model objects.
            X_test (pd.DataFrame): The test feature data.
            y_test (pd.Series): The true labels for the test data.
        """
        self.models = models
        self.X_test = X_test
        self.y_test = y_test
        self.results = pd.DataFrame()

    def _get_predictions(self, model_name: str, model):
        """Generates anomaly scores and binary predictions for a given model."""
        # This function needs to be carefully adapted based on each model's output
        if model_name == 'lstm':
            errors, threshold, _ = model.detect_anomalies(self.X_test)
            s_len = model.sequence_length
            scores = pd.Series(errors, index=self.y_test.index[s_len-1:])
            # Align y_test with scores
            y_true_aligned = self.y_test.loc[scores.index]
            predictions = scores > threshold
            return scores, predictions, y_true_aligned
        elif model_name == 'iforest':
            scores, predictions = model.train_and_detect(self.X_test)
            return -scores, predictions, self.y_test # Invert scores
        elif model_name == 'transformer':
            scores = model.predict(self.X_test)
            s_len = model.seq_len
            scores = pd.Series(scores, index=self.y_test.index[s_len-1:])
            y_true_aligned = self.y_test.loc[scores.index]
            predictions = scores > 0.5 # Default threshold for sigmoid
            return scores, predictions, y_true_aligned
        elif model_name == 'ensemble':
            # Assuming the ensemble has a predict method that returns scores
            scores = model.predict_with_meta_learner(self.X_test)
            y_true_aligned = self.y_test.loc[scores.index]
            predictions = scores > 0.5
            return scores, predictions, y_true_aligned
        else:
            raise ValueError(f"Unsupported model type: {model_name}")

    def evaluate_all_models(self, threshold: float = 0.5):
        """
        Runs the full evaluation suite on all models.
        """
        print("Starting evaluation of all models...")
        all_results = []
        for name, model in self.models.items():
            print(f"\n--- Evaluating: {name} ---")
            scores, predictions, y_true = self._get_predictions(name, model)

            # Classification metrics
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, predictions, average='binary'
            )
            acc = accuracy_score(y_true, predictions)

            # AUC scores
            roc_auc = roc_auc_score(y_true, scores)
            pr_auc = average_precision_score(y_true, scores)

            results_dict = {
                'Model': name,
                'F1-Score': f1,
                'Precision': precision,
                'Recall': recall,
                'Accuracy': acc,
                'ROC-AUC': roc_auc,
                'PR-AUC': pr_auc
            }
            all_results.append(results_dict)

            # Visualizations
            self.plot_confusion_matrix(y_true, predictions, name)
            self.plot_roc_curve(y_true, scores, name)
            self.plot_pr_curve(y_true, scores, name)

        self.results = pd.DataFrame(all_results).set_index('Model')
        print("\n--- Evaluation Summary ---")
        print(self.results)
        return self.results

    def plot_confusion_matrix(self, y_true, y_pred, model_name: str):
        """Plots the confusion matrix for a model's predictions."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'Anomaly'],
                    yticklabels=['Normal', 'Anomaly'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.show()

    def plot_roc_curve(self, y_true, y_scores, model_name: str):
        """Plots the Receiver Operating Characteristic (ROC) curve."""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = roc_auc_score(y_true, y_scores)
        plt.figure(figsize=(7, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.show()

    def plot_pr_curve(self, y_true, y_scores, model_name: str):
        """Plots the Precision-Recall (PR) curve."""
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = average_precision_score(y_true, y_scores)
        plt.figure(figsize=(7, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend(loc="lower left")
        plt.show()

    def perform_shap_analysis(self, model_name: str):
        """
        Performs SHAP analysis for model interpretability. (Placeholder)

        Note: This requires the `shap` library to be installed. It can be
        computationally expensive, especially for deep learning models.
        """
        print(f"\n--- SHAP Analysis for {model_name} (Placeholder) ---")
        print("To implement this, you would:")
        print("1. Install the 'shap' library: pip install shap")
        print("2. Create a SHAP explainer based on the model type.")
        print("3. Calculate SHAP values for your test data.")
        print("4. Use SHAP's plotting functions to visualize feature importance.")
        # Example for a tree-based model:
        # import shap
        # explainer = shap.TreeExplainer(self.models[model_name].model)
        # shap_values = explainer.shap_values(self.X_test)
        # shap.summary_plot(shap_values, self.X_test)
        pass
