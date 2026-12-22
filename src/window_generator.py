"""
Sliding Window Generator
------------------------

Creates 3D windows for:

1. Training
2. Validation
3. Testing

Output Shape

(samples, window_size, features)
"""

import numpy as np
import pandas as pd

from src.config import (
    WINDOW_SIZE,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    TEST_FEATURES,
    X_TRAIN,
    Y_TRAIN,
    X_VALIDATION,
    Y_VALIDATION,
    X_TEST,
    Y_TEST,
)


from src.data_loader import load_all_data


# -------------------------------------------------------
# Load datasets
# -------------------------------------------------------

def load_split_data():

    train_df = pd.read_csv(TRAIN_SPLIT)

    validation_df = pd.read_csv(VALIDATION_SPLIT)

    test_df = pd.read_csv(TEST_FEATURES)

    _, _, rul_df = load_all_data()

    return train_df, validation_df, test_df, rul_df


# -------------------------------------------------------
# Feature Columns
# -------------------------------------------------------

def get_feature_columns(df):

    return [
        col
        for col in df.columns
        if col not in ["id", "cycle", "RUL"]
    ]


# -------------------------------------------------------
# Create windows
# -------------------------------------------------------

def create_windows(df, feature_columns, mode="train"):

    X = []

    y = []

    for engine_id in df["id"].unique():

        engine = df[df["id"] == engine_id]

        if mode == "test":

            if len(engine) >= WINDOW_SIZE:

                window = engine.iloc[-WINDOW_SIZE:][feature_columns].values

            else:

                pad = np.repeat(
                    engine.iloc[[0]][feature_columns].values,
                    WINDOW_SIZE - len(engine),
                    axis=0
                )

                window = np.vstack([
                    pad,
                    engine[feature_columns].values
                ])

            X.append(window)

        else:

            for i in range(len(engine) - WINDOW_SIZE):

                window = engine.iloc[
                    i:i + WINDOW_SIZE
                ][feature_columns].values

                target = engine.iloc[
                    i + WINDOW_SIZE
                ]["RUL"]

                X.append(window)

                y.append(target)

    if mode == "test":

        return np.array(X)

    return np.array(X), np.array(y)


# -------------------------------------------------------
# Save arrays
# -------------------------------------------------------

def save_arrays(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
):

    np.save(X_TRAIN, X_train)

    np.save(Y_TRAIN, y_train)

    np.save(X_VALIDATION, X_validation)

    np.save(Y_VALIDATION, y_validation)

    np.save(X_TEST, X_test)

    np.save(Y_TEST, y_test)


# -------------------------------------------------------
# Run module
# -------------------------------------------------------

def run_window_generator():

    (
        train_df,
        validation_df,
        test_df,
        rul_df,
    ) = load_split_data()

    feature_columns = get_feature_columns(train_df)

    X_train, y_train = create_windows(
        train_df,
        feature_columns,
        mode="train"
    )

    X_validation, y_validation = create_windows(
        validation_df,
        feature_columns,
        mode="validation"
    )

    X_test = create_windows(
        test_df,
        feature_columns,
        mode="test"
    )

    y_test = rul_df.iloc[:, 0].values

    save_arrays(
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    )

    print("\nSliding Window Generation Completed")

    print(f"Training Windows   : {X_train.shape}")

    print(f"Validation Windows : {X_validation.shape}")

    print(f"Testing Windows    : {X_test.shape}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    )