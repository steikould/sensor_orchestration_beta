"""
This module provides utilities for saving, versioning, and uploading trained
machine learning models to Google Cloud Platform (GCP) services like
Google Cloud Storage (GCS) and Artifact Registry.
"""

import os
import json
import joblib
import tensorflow as tf
from datetime import datetime
from google.cloud import storage

class ModelRegistry:
    """
    Manages the lifecycle of ML models, including serialization and upload.

    This class provides a centralized way to handle trained models, ensuring
    they are versioned and stored securely in a cloud environment. It supports
    both scikit-learn and TensorFlow/Keras models.

    Attributes:
        bucket_name (str): The name of the GCS bucket to upload models to.
        storage_client: The Google Cloud Storage client.
    """
    def __init__(self, bucket_name: str, service_account_path: str = None):
        """
        Initializes the ModelRegistry.

        Args:
            bucket_name (str): The GCS bucket for storing models.
            service_account_path (str, optional): Path to the GCP service account key.
        """
        self.bucket_name = bucket_name
        # In a real environment, initialize the client like this:
        # if service_account_path:
        #     self.storage_client = storage.Client.from_service_account_json(service_account_path)
        # else:
        #     self.storage_client = storage.Client()
        self.storage_client = self._create_mock_client()

    def _create_mock_client(self):
        """Creates a mock GCS client for demonstration purposes."""
        class MockBucket:
            def blob(self, blob_name):
                class MockBlob:
                    def __init__(self, name):
                        self.name = name
                    def upload_from_filename(self, filename, content_type=None):
                        print(f"Mock upload of '{filename}' to GCS blob '{self.name}'")
                    def upload_from_string(self, data, content_type):
                        print(f"Mock upload of data string to GCS blob '{self.name}' with type '{content_type}'")
                return MockBlob(blob_name)

        class MockStorageClient:
            def bucket(self, bucket_name):
                print(f"Accessing mock GCS bucket: {bucket_name}")
                return MockBucket()

        return MockStorageClient()

    def upload_to_gcs(self, model, model_name: str, version: str = None):
        """
        Serializes a model and uploads it to Google Cloud Storage.

        This method handles both scikit-learn and Keras models, saving them
        in the appropriate format (.joblib or SavedModel). It also creates a
        metadata file for lineage tracking.

        Args:
            model: The trained model object (scikit-learn or Keras).
            model_name (str): The name of the model (e.g., 'lstm_autoencoder').
            version (str, optional): The model version. If None, a timestamp-based
                                     version is generated.

        Returns:
            str: The GCS path to the uploaded model.
        """
        if version is None:
            version = datetime.now().strftime("%Y%m%d%H%M%S")

        local_model_path = f"/tmp/{model_name}"
        gcs_model_path = f"models/{model_name}/{version}/"

        # Serialize the model based on its type
        if isinstance(model, tf.keras.Model):
            model_filename = "model"
            tf.saved_model.save(model, local_model_path)
            # For SavedModel, we need to upload the directory
            for root, _, files in os.walk(local_model_path):
                for file in files:
                    local_file = os.path.join(root, file)
                    gcs_blob_name = os.path.join(gcs_model_path, os.path.relpath(local_file, local_model_path))
                    bucket = self.storage_client.bucket(self.bucket_name)
                    blob = bucket.blob(gcs_blob_name)
                    blob.upload_from_filename(local_file)
            gcs_path = f"gs://{self.bucket_name}/{gcs_model_path}"

        else: # Assuming scikit-learn compatible model
            model_filename = "model.joblib"
            joblib.dump(model, local_model_path + "_" + model_filename)
            bucket = self.storage_client.bucket(self.bucket_name)
            blob = bucket.blob(f"{gcs_model_path}{model_filename}")
            blob.upload_from_filename(local_model_path + "_" + model_filename)
            gcs_path = f"gs://{self.bucket_name}/{gcs_model_path}{model_filename}"

        # Create and upload metadata
        metadata = {
            'model_name': model_name,
            'version': version,
            'upload_timestamp_utc': datetime.utcnow().isoformat(),
            'model_type': str(type(model)),
            'gcs_path': gcs_path
        }
        metadata_blob = self.storage_client.bucket(self.bucket_name).blob(f"{gcs_model_path}metadata.json")
        metadata_blob.upload_from_string(json.dumps(metadata, indent=4), 'application/json')

        print(f"Successfully uploaded model '{model_name}' version '{version}' to GCS.")
        return gcs_path

    def upload_to_artifact_registry(self, model_name: str, model_version: str, gcs_model_path: str):
        """
        Placeholder for packaging and uploading a model to Artifact Registry.

        This process typically involves containerizing the model with a serving
        framework (like FastAPI or TF Serving) and pushing the resulting
        Docker image to Artifact Registry.

        Args:
            model_name (str): The name of the model.
            model_version (str): The version of the model.
            gcs_model_path (str): The GCS path where the model artifact is stored.
        """
        print("\n--- Uploading to Artifact Registry (Placeholder) ---")
        print("This is a multi-step process typically handled by a CI/CD pipeline.")

        region = "us-central1"
        repository = "fuel-pump-models"
        image_name = f"{region}-docker.pkg.dev/{os.environ.get('GCP_PROJECT_ID')}/{repository}/{model_name}:{model_version}"

        print("\nSteps to implement:")
        print("1. Create a 'serving/' directory for the model.")
        print("2. Inside 'serving/', create a main.py with a web server (e.g., FastAPI) to serve predictions.")
        print("   - The server should load the model from the GCS path:", gcs_model_path)
        print("3. Create a Dockerfile in 'serving/' that:")
        print("   - Uses a base image (e.g., python:3.9-slim).")
        print("   - Copies the application code.")
        print("   - Installs dependencies from requirements.txt.")
        print("   - Exposes the serving port (e.g., 8080).")
        print("   - Defines the command to run the server (e.g., `uvicorn main:app`).")
        print("4. Build the Docker image:")
        print(f"   docker build -t {image_name} ./serving")
        print("5. Configure Docker to authenticate with GCP:")
        print(f"   gcloud auth configure-docker {region}-docker.pkg.dev")
        print("6. Push the image to Artifact Registry:")
        print(f"   docker push {image_name}")
        print("\nProcess complete.")
