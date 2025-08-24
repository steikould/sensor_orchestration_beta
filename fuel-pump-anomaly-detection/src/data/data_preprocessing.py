"""
This module provides a suite of functions for cleaning, transforming, and
engineering features from time-series sensor data. These preprocessing steps
are essential for preparing the data for anomaly detection models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def handle_missing_values(df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
    """
    Handles missing values in the sensor data DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame with a datetime index.
        method (str): The method to use for handling missing data.
                      Options: 'interpolate', 'ffill', 'bfill'.

    Returns:
        pd.DataFrame: The DataFrame with missing values handled.
    """
    if method == 'interpolate':
        return df.interpolate(method='time')
    elif method == 'ffill':
        return df.ffill()
    elif method == 'bfill':
        return df.bfill()
    else:
        raise ValueError("Unsupported method. Choose from 'interpolate', 'ffill', 'bfill'.")

def generate_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates time-based features from the DataFrame's datetime index.

    Args:
        df (pd.DataFrame): The input DataFrame with a datetime index.

    Returns:
        pd.DataFrame: The DataFrame with added time-based features.
    """
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['day_of_month'] = df.index.day
    df['month'] = df.index.month
    df['week_of_year'] = df.index.isocalendar().week.astype(int)
    return df

def generate_rolling_features(df: pd.DataFrame, windows: list[str]) -> pd.DataFrame:
    """
    Generates rolling window statistics for numeric columns.

    Args:
        df (pd.DataFrame): The input DataFrame.
        windows (list[str]): A list of window sizes (e.g., ['3H', '12H', '1D']).

    Returns:
        pd.DataFrame: The DataFrame with added rolling features.
    """
    for window in windows:
        for col in df.select_dtypes(include=np.number).columns:
            df[f'{col}_roll_mean_{window}'] = df[col].rolling(window).mean()
            df[f'{col}_roll_std_{window}'] = df[col].rolling(window).std()
            df[f'{col}_roll_min_{window}'] = df[col].rolling(window).min()
            df[f'{col}_roll_max_{window}'] = df[col].rolling(window).max()
    df.bfill(inplace=True) # Backfill NaNs created by rolling windows
    return df

def generate_lag_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """
    Generates lag features for numeric columns.

    Args:
        df (pd.DataFrame): The input DataFrame.
        lags (list[int]): A list of lag periods (e.g., [1, 3, 6]).

    Returns:
        pd.DataFrame: The DataFrame with added lag features.
    """
    for lag in lags:
        for col in df.select_dtypes(include=np.number).columns:
            df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    df.bfill(inplace=True) # Backfill NaNs created by lags
    return df

def clean_outliers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Detects and caps outliers using the Interquartile Range (IQR) method.

    Args:
        df (pd.DataFrame): The input DataFrame.
        columns (list[str]): The list of columns to clean.

    Returns:
        pd.DataFrame: The DataFrame with outliers handled.
    """
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower_bound, upper_bound)
    return df

def normalize_data(df: pd.DataFrame) -> (pd.DataFrame, StandardScaler):
    """
    Normalizes the numeric features in the DataFrame using StandardScaler.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        tuple: A tuple containing the normalized DataFrame and the fitted scaler.
    """
    scaler = StandardScaler()
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df, scaler

def preprocess_data(df: pd.DataFrame, config: dict) -> (pd.DataFrame, StandardScaler):
    """
    A full pipeline for preprocessing time-series sensor data.

    Args:
        df (pd.DataFrame): The raw input DataFrame.
        config (dict): A configuration dictionary specifying preprocessing steps.
                       Example:
                       {
                           'missing_values_method': 'interpolate',
                           'rolling_windows': ['3H', '12H'],
                           'lag_periods': [1, 3, 6],
                           'outlier_cols': ['pressure', 'temperature']
                       }

    Returns:
        tuple: A tuple containing the fully preprocessed DataFrame and the scaler.
    """
    print("Starting data preprocessing pipeline...")

    # Step 1: Handle missing values
    df = handle_missing_values(df, method=config.get('missing_values_method', 'interpolate'))

    # Step 2: Generate time-based features
    df = generate_time_features(df)

    # Step 3: Generate rolling features
    rolling_windows = config.get('rolling_windows', [])
    if rolling_windows:
        df = generate_rolling_features(df, rolling_windows)

    # Step 4: Generate lag features
    lag_periods = config.get('lag_periods', [])
    if lag_periods:
        df = generate_lag_features(df, lag_periods)

    # Step 5: Clean outliers
    outlier_cols = config.get('outlier_cols', [])
    if outlier_cols:
        df = clean_outliers(df, outlier_cols)

    # Step 6: Normalize data
    df, scaler = normalize_data(df.select_dtypes(include=np.number))

    print("Data preprocessing complete.")
    return df, scaler
