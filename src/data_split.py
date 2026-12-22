"""
Train Validation Split
----------------------
Splits engines into Train and Validation.
"""

import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    TRAIN_FEATURES,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    VALIDATION_SIZE,
    RANDOM_STATE
)
def load_feature_dataset():

    return pd.read_csv(TRAIN_FEATURES)
def split_by_engine(train_df):

    engine_ids = train_df["id"].unique()

    train_engines, validation_engines = train_test_split(
        engine_ids,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    train_split = train_df[
        train_df["id"].isin(train_engines)
    ]

    validation_split = train_df[
        train_df["id"].isin(validation_engines)
    ]

    return (
        train_split,
        validation_split
    )
def validate_split(
    train_df,
    validation_df
):

    train_ids = set(train_df["id"])

    validation_ids = set(validation_df["id"])

    overlap = train_ids.intersection(
        validation_ids
    )

    if len(overlap) != 0:

        raise ValueError(
            "Engine overlap detected."
        )

    print("✓ No Engine Overlap Found")

def save_split(
    train_df,
    validation_df
):

    train_df.to_csv(
        TRAIN_SPLIT,
        index=False
    )

    validation_df.to_csv(
        VALIDATION_SPLIT,
        index=False
    )

    print("✓ Train Validation Split Saved")
def run_data_split():

    train_df = load_feature_dataset()

    train_df, validation_df = split_by_engine(
        train_df
    )

    validate_split(
        train_df,
        validation_df
    )

    save_split(
        train_df,
        validation_df
    )

    print()

    print("Training Engines :",
          train_df["id"].nunique())

    print("Validation Engines :",
          validation_df["id"].nunique())

    print()

    print("Training Samples :",
          len(train_df))

    print("Validation Samples :",
          len(validation_df))

    return (
        train_df,
        validation_df
    )