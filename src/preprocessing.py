"""
Data Preprocessing Module
-------------------------

Responsibilities
----------------
1. Validate raw dataset
2. Generate Remaining Useful Life (RUL)
3. Analyze sensor variance
4. Remove low-information sensors
5. Save processed datasets

Author : Divija Rengaraj
Project : AI-Based Predictive Maintenance System
"""

import pandas as pd
from src.config import (
    TRAIN_PROCESSED,
    TEST_PROCESSED,
    DROP_SENSORS,
    MAX_RUL
)
from src.data_loader import load_all_data

from src.config import (
    TRAIN_PROCESSED,
    TEST_PROCESSED,
    DROP_SENSORS,
    MAX_RUL
)
def validate_dataset(df: pd.DataFrame, dataset_name: str) -> None:
    """
    Validate the input dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to validate

    dataset_name : str
        Dataset name
    """

    print(f"\nValidating {dataset_name} Dataset...")

    if df.empty:
        raise ValueError(f"{dataset_name} dataset is empty.")

    if df.isnull().sum().sum() > 0:
        raise ValueError(
            f"{dataset_name} contains missing values."
        )

    print("✓ Validation Successful")

def generate_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate Remaining Useful Life labels.
    """

    max_cycle = (
        train_df
        .groupby("id")["cycle"]
        .max()
        .rename("max_cycle")
    )

    train_df = train_df.merge(
        max_cycle,
        on="id"
    )

    train_df["RUL"] = (
        train_df["max_cycle"] -
        train_df["cycle"]
    )

    train_df["RUL"] = train_df["RUL"].clip(
        upper=MAX_RUL
    )

    train_df.drop(
        columns=["max_cycle"],
        inplace=True
    )

    print("✓ RUL Generated")

    return train_df
def analyze_sensor_variance(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze sensor variance to identify low-information sensors.

    Returns
    -------
    pd.DataFrame
        Sensor variance report
    """

    sensor_columns = [
        col for col in train_df.columns
        if col.startswith("s")
    ]

    variance_report = pd.DataFrame({
        "Sensor": sensor_columns,
        "Variance": [
            train_df[col].var()
            for col in sensor_columns
        ]
    })

    variance_report = variance_report.sort_values(
        by="Variance"
    )

    print("\nSensor Variance Report")
    print(variance_report)

    return variance_report
def remove_low_information_sensors(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
):
    """
    Remove low-information sensors.
    """

    train_df = train_df.drop(
        columns=DROP_SENSORS
    )

    test_df = test_df.drop(
        columns=DROP_SENSORS
    )

    print(
        f"\n✓ Removed {len(DROP_SENSORS)} low-information sensors."
    )

    return train_df, test_df
def save_processed_dataset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
):
    """
    Save processed datasets.
    """

    train_df.to_csv(
        TRAIN_PROCESSED,
        index=False
    )

    test_df.to_csv(
        TEST_PROCESSED,
        index=False
    )

    print("\n✓ Processed datasets saved.")
def run_preprocessing():

    train_df, test_df, _ = load_all_data()

    validate_dataset(train_df, "Train")

    validate_dataset(test_df, "Test")

    train_df = generate_rul(train_df)

    analyze_sensor_variance(train_df)

    train_df, test_df = remove_low_information_sensors(
        train_df,
        test_df
    )

    save_processed_dataset(
        train_df,
        test_df
    )

    print("\n✅ Module 3 Completed Successfully")

    return train_df, test_df