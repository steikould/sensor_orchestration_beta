"""
This script serves as the primary integration point for the fuel pump anomaly
detection pipeline. It provides high-level functions that can be easily imported
and used in a Jupyter notebook environment to orchestrate the entire workflow,
from data extraction to model deployment.
"""

from typing import List, Dict, Any
import pandas as pd

# Import from our source modules
from data.bigquery_client import PumpDataExtractor
from data.data_preprocessing import preprocess_data
from data.sensor_config import get_sensor_ids, get_preprocessing_config

from models.lstm_autoencoder import LSTMAutoencoder
from models.isolation_forest import PumpIsolationForest
from models.transformer_anomaly import TransformerAnomalyDetector
from models.hybrid_ensemble import HybridEnsemble
from models.model_evaluator import ModelEvaluator

from deployment.model_registry import ModelRegistry
from deployment.bqml_deployment import BQMLDeployment

def initialize_pump_detector(sensor_ids: List[str], service_account_path: str = None) -> PumpDataExtractor:
    """
    Initializes the complete anomaly detection pipeline by creating a data extractor.

    Args:
        sensor_ids (List[str]): A list of sensor IDs to monitor.
        service_account_path (str, optional): Path to GCP service account key.

    Returns:
        PumpDataExtractor: An instance of the data extractor.
    """
    print("--- Initializing Pump Anomaly Detection Pipeline ---")
    extractor = PumpDataExtractor(sensor_ids=sensor_ids, service_account_path=service_account_path)
    print("PumpDataExtractor initialized successfully.")
    return extractor

def train_all_models(
    historical_data: pd.DataFrame,
    normal_data: pd.DataFrame,
    labeled_data: tuple
) -> Dict[str, Any]:
    """
    Trains the LSTM-AE, IForest, and Transformer models.

    Args:
        historical_data (pd.DataFrame): Full historical data for IForest.
        normal_data (pd.DataFrame): A dataframe containing only normal data for
                                    training the LSTM autoencoder.
        labeled_data (tuple): A tuple of (X_train, y_train) for the supervised
                              Transformer model.

    Returns:
        Dict[str, Any]: A dictionary containing the trained model instances.
    """
    print("\n--- Training All Models ---")

    # Preprocess data for each model type as needed
    # For simplicity, we'll use a generic config here. In reality, you might have different configs.
    proc_config = get_preprocessing_config('default')

    # LSTM Autoencoder Training (Unsupervised on normal data)
    print("\nTraining LSTM Autoencoder...")
    lstm_data, _ = preprocess_data(normal_data, proc_config)
    lstm_ae = LSTMAutoencoder(sequence_length=24, num_features=lstm_data.shape[1])
    lstm_ae.train(lstm_data, epochs=5) # Using fewer epochs for demo

    # Isolation Forest Training (Unsupervised on all data)
    print("\nTraining Isolation Forest...")
    iforest_data, _ = preprocess_data(historical_data, proc_config)
    iforest = PumpIsolationForest(contamination_rate=0.05)
    # The 'train_and_detect' method fits the model, so we just initialize it here.

    # Transformer Training (Supervised on labeled data)
    print("\nTraining Transformer Anomaly Detector...")
    X_train_labeled, y_train_labeled = labeled_data
    transformer_data, _ = preprocess_data(X_train_labeled, proc_config)
    transformer = TransformerAnomalyDetector(seq_len=24, num_features=transformer_data.shape[1])
    # transformer.train(transformer_data, y_train_labeled, epochs=5) # Requires labels

    print("\n--- Model Training Complete ---")

    models_dict = {
        'lstm': lstm_ae,
        'iforest': iforest,
        'transformer': transformer # This model is not trained in this demo flow
    }
    return models_dict

def evaluate_model_performance(
    models_dict: Dict,
    test_data: pd.DataFrame,
    test_labels: pd.Series
) -> pd.DataFrame:
    """
    Compares all models and returns performance metrics.

    Args:
        models_dict (Dict): A dictionary of trained models.
        test_data (pd.DataFrame): The test dataset.
        test_labels (pd.Series): The ground truth labels for the test set.

    Returns:
        pd.DataFrame: A summary of performance metrics for all models.
    """
    print("\n--- Evaluating Model Performance ---")
    # Note: Preprocessing for test data should use the scaler from the training data.
    # This is a simplified flow.
    proc_config = get_preprocessing_config('default')
    X_test_proc, _ = preprocess_data(test_data, proc_config)

    evaluator = ModelEvaluator(models_dict, X_test_proc, test_labels)
    # The 'transformer' model is not trained, so we will exclude it from evaluation for now.
    evaluator.models.pop('transformer', None)
    results = evaluator.evaluate_all_models()
    return results

def deploy_best_model(
    best_model: Any,
    model_name: str,
    deployment_target: str,
    gcp_project_id: str,
    gcs_bucket_name: str
):
    """
    Deploys the best model to the specified target.

    Args:
        best_model: The trained model object to deploy.
        model_name (str): The name for the deployed model.
        deployment_target (str): Deployment target ('GCS' or 'BQML').
        gcp_project_id (str): Your GCP project ID.
        gcs_bucket_name (str): The GCS bucket for model storage.
    """
    print(f"\n--- Deploying Best Model ('{model_name}') to {deployment_target} ---")
    registry = ModelRegistry(bucket_name=gcs_bucket_name)

    if deployment_target.upper() == 'GCS':
        gcs_path = registry.upload_to_gcs(best_model, model_name)
        print(f"Model deployed to GCS at: {gcs_path}")
        # Placeholder for Artifact Registry upload
        registry.upload_to_artifact_registry(model_name, "v1", gcs_path)

    elif deployment_target.upper() == 'BQML':
        if not isinstance(best_model, tf.keras.Model):
            print("Error: BQML deployment is only supported for TensorFlow models in this pipeline.")
            return
        gcs_path = registry.upload_to_gcs(best_model, model_name)
        bqml_deployer = BQMLDeployment(project_id=gcp_project_id, dataset_name='pump_anomaly_models')
        bqml_deployer.export_tf_model_to_bqml(model_name, gcs_path)

    else:
        print(f"Error: Unknown deployment target '{deployment_target}'")

if __name__ == '__main__':
    # This block demonstrates how to use the pipeline functions.

    # 1. Initialization
    all_sensor_ids = get_sensor_ids()
    data_extractor = initialize_pump_detector(all_sensor_ids)

    # 2. Data Extraction (using mock data)
    raw_data = data_extractor.extract_data('2023-01-01', '2023-01-31', 'atlanta-main', 'mock.table')

    # 3. Create dummy data for different training regimes
    # In a real scenario, this data would be carefully curated.
    normal_training_data = raw_data.head(int(len(raw_data) * 0.5))
    X_test = raw_data.tail(int(len(raw_data) * 0.2))
    y_test = pd.Series(np.random.randint(0, 2, size=len(X_test)), index=X_test.index) # Dummy labels

    # 4. Model Training
    trained_models = train_all_models(raw_data, normal_training_data, (raw_data, y_test))

    # 5. Model Evaluation
    # For this demo, we'll only evaluate the models that don't require supervised labels
    eval_models = {'lstm': trained_models['lstm'], 'iforest': trained_models['iforest']}
    performance_summary = evaluate_model_performance(eval_models, X_test, y_test)

    # 6. Select and Deploy Best Model
    # best_model_name = performance_summary['F1-Score'].idxmax()
    # best_model_object = trained_models[best_model_name]
    # print(f"\nBest performing model is: {best_model_name}")

    # Deploying the LSTM model as an example
    deploy_best_model(
        best_model=trained_models['lstm'],
        model_name='lstm_autoencoder_prod',
        deployment_target='GCS',
        gcp_project_id='your-gcp-project-id',
        gcs_bucket_name='your-fuel-pump-models-bucket'
    )
