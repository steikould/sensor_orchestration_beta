"""
This module contains configuration details for the fuel pump sensors
at the Atlanta pipeline facility. It provides mappings for sensor IDs
and other relevant metadata.
"""

# This dictionary maps human-readable sensor names to their unique IDs.
# In a real-world scenario, this might be loaded from a database or a
# more complex configuration management system.
SENSOR_ID_MAPPING = {
    'Pump_A1_Inlet_Pressure': 'P-A1-IN-PRESS',
    'Pump_A1_Outlet_Pressure': 'P-A1-OUT-PRESS',
    'Pump_A1_Motor_Temperature': 'P-A1-MOT-TEMP',
    'Pump_A1_Vibration_X': 'P-A1-VIB-X',
    'Pump_A1_Vibration_Y': 'P-A1-VIB-Y',

    'Pump_B2_Inlet_Pressure': 'P-B2-IN-PRESS',
    'Pump_B2_Outlet_Pressure': 'P-B2-OUT-PRESS',
    'Pump_B2_Motor_Temperature': 'P-B2-MOT-TEMP',
    'Pump_B2_Vibration_X': 'P-B2-VIB-X',
    'Pump_B2_Vibration_Y': 'P-B2-VIB-Y',
}

# Configuration for data preprocessing specific to sensor types
SENSOR_PREPROCESSING_CONFIG = {
    'default': {
        'missing_values_method': 'interpolate',
        'rolling_windows': ['3H', '12H', '24H'],
        'lag_periods': [1, 6, 12, 24],
        'outlier_cols': ['pressure', 'temperature', 'vibration']
    },
    'P-A1-MOT-TEMP': {
        'rolling_windows': ['1H', '6H'],
        'lag_periods': [1, 2, 3],
    }
}

# Specifies the normal operating ranges for key sensor types.
# This can be used for rule-based filtering or simple anomaly detection.
NORMAL_OPERATING_RANGES = {
    'pressure': (100, 250),   # PSI
    'temperature': (50, 90),    # Celsius
    'vibration': (0.05, 0.75) # g-force
}

def get_sensor_ids() -> list[str]:
    """Returns a list of all configured sensor IDs."""
    return list(SENSOR_ID_MAPPING.values())

def get_preprocessing_config(sensor_id: str) -> dict:
    """
    Returns the preprocessing configuration for a given sensor ID.
    If no specific configuration is found, it returns the default.
    """
    return SENSOR_PREPROCESSING_CONFIG.get(sensor_id, SENSOR_PREPROCESSING_CONFIG['default'])
