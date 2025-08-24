"""
This module provides a collection of utility functions for integrating the
ML pipeline with Google Cloud MLOps services, particularly Vertex AI.
"""

import os
import json
from google.cloud import aiplatform
from google.cloud import storage

def log_metrics_to_vertex_ai(
    experiment_name: str,
    run_name: str,
    metrics: dict,
    params: dict,
    project_id: str,
    location: str
):
    """
    Logs model evaluation metrics and hyperparameters to a Vertex AI Experiment run.

    This function is crucial for tracking the performance of different models
    and experiments over time.

    Args:
        experiment_name (str): The name of the Vertex AI experiment.
        run_name (str): The name for this specific run within the experiment.
        metrics (dict): A dictionary of scalar metrics (e.g., {'f1_score': 0.95}).
        params (dict): A dictionary of hyperparameters used for the run.
        project_id (str): Your GCP project ID.
        location (str): The GCP region for Vertex AI.
    """
    print("\n--- Logging to Vertex AI Experiment (Placeholder) ---")
    print(f"Project: {project_id}, Location: {location}")
    print(f"Experiment: {experiment_name}, Run: {run_name}")
    print("Params logged:")
    print(json.dumps(params, indent=2))
    print("Metrics logged:")
    print(json.dumps(metrics, indent=2))

    # Real implementation:
    # aiplatform.init(project=project_id, location=location, experiment=experiment_name)
    # with aiplatform.start_run(run=run_name) as my_run:
    #     my_run.log_params(params)
    #     my_run.log_metrics(metrics)
    print("--- Logging complete ---")

def trigger_vertex_pipeline(
    pipeline_name: str,
    pipeline_parameters: dict,
    project_id: str,
    location: str
):
    """
    Triggers a pre-compiled Vertex AI Pipeline.

    This is used to execute complex, multi-step MLOps workflows that have
    been defined and uploaded to Vertex AI.

    Args:
        pipeline_name (str): The display name of the pipeline to run.
        pipeline_parameters (dict): Parameters to pass to the pipeline run.
        project_id (str): Your GCP project ID.
        location (str): The GCP region where the pipeline is located.
    """
    print("\n--- Triggering Vertex AI Pipeline (Placeholder) ---")
    print(f"Project: {project_id}, Location: {location}")
    print(f"Triggering pipeline: '{pipeline_name}'")
    print("With parameters:")
    print(json.dumps(pipeline_parameters, indent=2))

    # Real implementation:
    # aiplatform.init(project=project_id, location=location)
    # pipeline_job = aiplatform.PipelineJob(
    #     display_name=f"run-{pipeline_name}",
    #     template_path="path/to/your/compiled/pipeline.json", # The compiled pipeline spec
    #     parameter_values=pipeline_parameters
    # )
    # pipeline_job.submit()
    print("--- Pipeline triggered successfully ---")

def create_vertex_ai_endpoint(endpoint_name: str, project_id: str, location: str):
    """
    Creates a new endpoint in Vertex AI for serving models.
    """
    print(f"\n--- Creating Vertex AI Endpoint '{endpoint_name}' (Placeholder) ---")
    # Real implementation:
    # aiplatform.init(project=project_id, location=location)
    # endpoint = aiplatform.Endpoint.create(display_name=endpoint_name)
    # print(f"Endpoint created: {endpoint.resource_name}")
    # return endpoint
    return f"projects/{project_id}/locations/{location}/endpoints/12345"

def deploy_model_to_endpoint(
    endpoint_resource_name: str,
    model_name: str,
    gcs_model_path: str,
    project_id: str,
    location: str
):
    """
    Deploys a model from GCS to a Vertex AI Endpoint for real-time inference.
    """
    print(f"\n--- Deploying Model to Endpoint (Placeholder) ---")
    print(f"Deploying model '{model_name}' from {gcs_model_path} to endpoint {endpoint_resource_name}")

    # Real implementation:
    # aiplatform.init(project=project_id, location=location)
    # # First, upload the model to Vertex AI Model Registry
    # model = aiplatform.Model.upload(
    #     display_name=model_name,
    #     artifact_uri=gcs_model_path,
    #     serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/tf2-cpu.2.8:latest" # Example image
    # )
    # # Then, deploy to the endpoint
    # endpoint = aiplatform.Endpoint(endpoint_resource_name)
    # model.deploy(
    #     endpoint=endpoint,
    #     deployed_model_display_name=model_name,
    #     machine_type="n1-standard-4",
    #     traffic_percentage=100
    # )
    print("--- Model deployed successfully ---")
