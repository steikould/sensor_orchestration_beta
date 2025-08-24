# Advanced Fuel Pump Anomaly Detection System

This repository contains the source code for an industrial-grade machine learning pipeline focused on anomaly and outlier detection for fuel pump systems at an Atlanta fuel blending facility. The system is designed to be robust, scalable, and deployable on Google Cloud Platform (GCP).

## 🚀 Features

- **Multi-Model Approach:** Implements and compares multiple ML architectures (LSTM Autoencoder, Isolation Forest, Transformer) for robust anomaly detection.
- **Hybrid Ensemble:** Combines model predictions using advanced techniques like stacking to improve accuracy and reduce false positives.
- **Knowledge Distillation Framework:** A conceptual framework for compressing large language models (LLMs) into smaller, specialized agents for orchestration and diagnostics.
- **End-to-End MLOps Pipeline:** Includes utilities for data extraction, preprocessing, model training, evaluation, and deployment.
- **GCP Integration:** Production-ready deployment capabilities for Google Cloud Storage (GCS), Artifact Registry, BigQuery ML (BQML), and Vertex AI.
- **Jupyter Notebook Integration:** Designed to be easily controlled and experimented with from a Jupyter environment.

## 📁 Repository Structure

```
fuel-pump-anomaly-detection/
├── src/
│   ├── data/
│   │   ├── bigquery_client.py       # BigQuery data extraction
│   │   ├── data_preprocessing.py    # Data cleaning, feature engineering
│   │   └── sensor_config.py         # Sensor ID mappings and configurations
│   ├── models/
│   │   ├── lstm_autoencoder.py      # LSTM-AE anomaly detection
│   │   ├── isolation_forest.py     # Isolation Forest implementation
│   │   ├── transformer_anomaly.py  # Transformer-based anomaly detection
│   │   ├── hybrid_ensemble.py      # Ensemble combining multiple models
│   │   └── model_evaluator.py      # Performance evaluation framework
│   ├── deployment/
│   │   ├── model_registry.py       # GCS/Artifact Registry upload utilities
│   │   ├── bqml_deployment.py      # BigQuery ML deployment functions
│   │   └── mlops_utils.py          # GCP MLOps integration utilities
│   ├── knowledge_distillation/
│   │   ├── teacher_student.py      # Core distillation framework
│   │   ├── llm_compression.py      # Foundation LLM compression
│   │   └── orchestration_agent.py  # sLLM orchestration system
│   └── main_pipeline.py            # Primary Jupyter notebook integration
├── notebooks/
│   ├── 01_data_exploration.ipynb   # EDA and data understanding
│   ├── 02_model_training.ipynb     # Multi-model training pipeline
│   ├── 03_knowledge_distillation.ipynb  # LLM compression experiments
│   └── 04_deployment_demo.ipynb    # Deployment showcase
├── config/
│   ├── atlanta_pump_config.yaml    # Atlanta location-specific configuration
│   ├── model_config.yaml          # Model hyperparameters
│   └── deployment_config.yaml     # Deployment settings
├── tests/
├── requirements.txt
├── setup.py
└── README.md
```

## 🛠️ Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd fuel-pump-anomaly-detection
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure GCP Authentication:**
    - Authenticate the gcloud CLI: `gcloud auth login`
    - Set up Application Default Credentials: `gcloud auth application-default login`
    - Alternatively, set the `GOOGLE_APPLICATION_CREDENTIALS` environment variable to point to your service account key file.

5.  **Update Configuration Files:**
    - Review and update the YAML files in the `config/` directory with your specific GCP project details, GCS bucket names, and other settings.

## 📈 Usage

The easiest way to get started is by running through the Jupyter notebooks in the `notebooks/` directory.

1.  **`01_data_exploration.ipynb`**: Load and visualize the sensor data.
2.  **`02_model_training.ipynb`**: Train and evaluate the different anomaly detection models.
3.  **`03_knowledge_distillation.ipynb`**: Explore the conceptual framework for LLM compression and agent creation.
4.  **`04_deployment_demo.ipynb`**: See how to deploy a trained model to GCP services.

The core logic is also available as importable functions in `src/main_pipeline.py` for use in custom scripts.

## 🔬 Core Components

-   **`src/data`**: Handles all data-related tasks, from extraction from BigQuery to preprocessing and feature engineering.
-   **`src/models`**: Contains all the machine learning model implementations, the hybrid ensemble, and the evaluation framework.
-   **`src/deployment`**: Includes all utilities for deploying models to GCP, including GCS, BQML, and Vertex AI.
-   **`src/knowledge_distillation`**: A conceptual module showcasing advanced techniques for creating specialized small language models.

## 🧪 Testing

The `tests/` directory is set up for unit and integration tests. For a production-grade system, it is crucial to develop a comprehensive test suite using a framework like `pytest`.

## 🔒 Security and Compliance

-   **Authentication:** The pipeline is designed to use GCP's standard authentication mechanisms (service accounts, application default credentials). Ensure that the principle of least privilege is followed when creating service accounts.
-   **Data Privacy:** The system handles potentially sensitive operational data. Ensure that access controls on BigQuery tables and GCS buckets are properly configured.
-   **Audit Trails:** Model versions and metadata are tracked upon upload to GCS, providing a basic audit trail for model lineage. For more advanced tracking, use Vertex AI Model Registry.
