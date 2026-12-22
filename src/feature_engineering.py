"""
Feature Engineering Module
--------------------------

Creates temporal features for
Remaining Useful Life prediction.
"""

import pandas as pd

from src.config import (
    FEATURE_SENSORS,
    ROLLING_WINDOW,
    TRAIN_PROCESSED,
    TEST_PROCESSED,
    TRAIN_FEATURES,
    TEST_FEATURES
)
def load_processed_data():

    train_df = pd.read_csv(TRAIN_PROCESSED)

    test_df = pd.read_csv(TEST_PROCESSED)

    return train_df, test_df
def add_rolling_mean(df):

    for sensor in FEATURE_SENSORS:

        df[f"{sensor}_mean"] = (
            df.groupby("id")[sensor]
              .transform(
                lambda x:
                x.rolling(
                    window=ROLLING_WINDOW,
                    min_periods=1
                ).mean()
            )
        )

    return df
def add_rolling_std(df):

    for sensor in FEATURE_SENSORS:

        df[f"{sensor}_std"] = (
            df.groupby("id")[sensor]
              .transform(
                lambda x:
                x.rolling(
                    window=ROLLING_WINDOW,
                    min_periods=1
                ).std()
            )
        )

    df.fillna(0, inplace=True)

    return df
def add_lag_features(df):

    for sensor in FEATURE_SENSORS:

        df[f"{sensor}_lag1"] = (
            df.groupby("id")[sensor]
              .shift(1)
        )

    df.fillna(0, inplace=True)

    return df
def add_rate_of_change(df):

    for sensor in FEATURE_SENSORS:

        df[f"{sensor}_delta"] = (
            df.groupby("id")[sensor]
              .diff()
        )

    df.fillna(0, inplace=True)

    return df
def validate_features(df):

    if df.isnull().sum().sum() != 0:

        raise ValueError(
            "Feature Engineering produced missing values."
        )

    print("✓ Feature Validation Successful")
def save_feature_data(train_df, test_df):

    train_df.to_csv(
        TRAIN_FEATURES,
        index=False
    )

    test_df.to_csv(
        TEST_FEATURES,
        index=False
    )

    print("✓ Feature datasets saved.")
def run_feature_engineering():

    train_df, test_df = load_processed_data()

    train_df = add_rolling_mean(train_df)
    test_df = add_rolling_mean(test_df)

    train_df = add_rolling_std(train_df)
    test_df = add_rolling_std(test_df)

    train_df = add_lag_features(train_df)
    test_df = add_lag_features(test_df)

    train_df = add_rate_of_change(train_df)
    test_df = add_rate_of_change(test_df)

    validate_features(train_df)

    validate_features(test_df)

    save_feature_data(
        train_df,
        test_df
    )

    print("\n✅ Module 4 Completed Successfully")

    return train_df, test_df