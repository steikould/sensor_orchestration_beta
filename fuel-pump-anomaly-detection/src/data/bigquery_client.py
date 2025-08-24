"""
This module provides a client for extracting time-series data from Google BigQuery.
It is designed to fetch sensor data for fuel pumps from a specific Atlanta location.
"""

import os
import pandas as pd
from google.cloud import bigquery
from google.oauth2 import service_account

class PumpDataExtractor:
    """
    A class to extract pump sensor data from a BigQuery warehouse.

    This class handles the connection to BigQuery, constructs the appropriate
    SQL queries, and fetches historical time-series data for a given set of
    sensor IDs. It is configured to filter data for a specific location,
    in this case, an Atlanta pipeline facility.

    Attributes:
        sensor_ids (list[str]): A list of sensor IDs to extract data for.
        project_id (str): The GCP project ID.
        credentials (google.auth.credentials.Credentials): The service account
            credentials for authenticating with BigQuery.
        client (google.cloud.bigquery.client.Client): The BigQuery client.
    """

    def __init__(self, sensor_ids: list[str], service_account_path: str = None):
        """
        Initializes the PumpDataExtractor.

        Args:
            sensor_ids (list[str]): A list of sensor IDs to query.
            service_account_path (str, optional): The file path to the GCP
                service account JSON key. If not provided, it will attempt to
                use the GOOGLE_APPLICATION_CREDENTIALS environment variable.
        """
        self.sensor_ids = sensor_ids
        self.project_id = os.environ.get("GCP_PROJECT_ID")
        self.credentials = None

        if service_account_path:
            self.credentials = service_account.Credentials.from_service_account_file(service_account_path)
            self.project_id = self.credentials.project_id

        # In a real environment, the client would be initialized like this:
        # self.client = bigquery.Client(credentials=self.credentials, project=self.project_id)

        # For this project, we will mock the client.
        self.client = self._create_mock_client()

    def _create_mock_client(self):
        """Creates a mock BigQuery client for demonstration purposes."""
        class MockBigQueryClient:
            def query(self, sql_query):
                print(f"Executing mock query:\n{sql_query}")
                return self._mock_query_results()

            def _mock_query_results(self):
                class MockQueryJob:
                    def to_dataframe(self):
                        # Generate a sample DataFrame that mimics real sensor data
                        date_rng = pd.date_range(start='2023-01-01', end='2023-01-31', freq='H')
                        data = {
                            'timestamp': date_rng,
                            'sensor_id': 'sensor_123',
                            'pressure': pd.np.random.uniform(100, 200, size=len(date_rng)),
                            'temperature': pd.np.random.uniform(60, 80, size=len(date_rng)),
                            'vibration': pd.np.random.uniform(0.1, 0.5, size=len(date_rng)),
                            'location_id': 'atlanta-main'
                        }
                        df = pd.DataFrame(data)
                        df.set_index('timestamp', inplace=True)
                        return df
                return MockQueryJob()

        return MockBigQueryClient()

    def extract_data(self, start_date: str, end_date: str, location_id: str, table_name: str) -> pd.DataFrame:
        """
        Extracts historical time-series data for the specified sensors and location.

        This method implements batch processing for large datasets by querying
        the data in chunks if necessary (not shown in mock).

        Args:
            start_date (str): The start date for the data query (YYYY-MM-DD).
            end_date (str): The end date for the data query (YYYY-MM-DD).
            location_id (str): The location ID to filter the data by (e.g., 'atlanta-main').
            table_name (str): The fully qualified BigQuery table name
                              (e.g., `my-project.my_dataset.pump_data`).

        Returns:
            pd.DataFrame: A DataFrame containing the preprocessed time-series
                          data with a proper datetime index.
        """
        sensor_ids_str = ", ".join([f"'{sid}'" for sid in self.sensor_ids])

        query = f"""
            SELECT
                timestamp,
                sensor_id,
                pressure,
                temperature,
                vibration,
                location_id
            FROM
                `{table_name}`
            WHERE
                sensor_id IN ({sensor_ids_str})
                AND location_id = '{location_id}'
                AND DATE(timestamp) BETWEEN '{start_date}' AND '{end_date}'
            ORDER BY
                timestamp ASC
        """

        print(f"Constructed BigQuery query for location: {location_id}")

        # In a real implementation, this would execute the query against BigQuery
        query_job = self.client.query(query)
        df = query_job.to_dataframe()

        # Further preprocessing to ensure correct data types and indexing
        df.index = pd.to_datetime(df.index)

        return df

if __name__ == '__main__':
    # Example usage:
    # Set your service account path and project ID as environment variables
    # or pass the path directly.
    # export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/keyfile.json"
    # export GCP_PROJECT_ID="your-gcp-project-id"

    sensor_ids_to_query = ['PUMP-A1-PRESSURE', 'PUMP-A1-TEMP', 'PUMP-A2-VIBRATION']

    # In a real scenario, you would provide the path to your service account key
    # extractor = PumpDataExtractor(sensor_ids=sensor_ids_to_query,
    #                               service_account_path='path/to/your/key.json')

    # Using the mock client for this example
    extractor = PumpDataExtractor(sensor_ids=sensor_ids_to_query)

    try:
        pump_data = extractor.extract_data(
            start_date='2023-01-01',
            end_date='2023-01-31',
            location_id='atlanta-main',
            table_name='your-gcp-project-id.your_dataset.your_table'
        )
        print("\nSuccessfully extracted data:")
        print(pump_data.head())
        print(f"\nData shape: {pump_data.shape}")
        print(f"\nData index type: {pump_data.index.dtype}")
    except Exception as e:
        print(f"An error occurred: {e}")
