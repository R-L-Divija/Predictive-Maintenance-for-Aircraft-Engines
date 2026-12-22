"""
Prediction Module
-----------------
Predict Remaining Useful Life (RUL)
for a selected engine from the
NASA C-MAPSS test dataset.
"""

import joblib
import pandas as pd


from src.config import DROP_SENSORS
import numpy as np


from src.feature_engineering import (
    add_rolling_mean,
    add_rolling_std,
    add_lag_features,
    add_rate_of_change
)

from src.window_generator import (
    create_windows,
    get_feature_columns
)
from src.config import (
    LIGHTGBM_MODEL,
    TEST_DATA,
    PREDICTION_FILE
)


def load_model():
    """
    Load the best trained model.
    """

    model = joblib.load(LIGHTGBM_MODEL)

    print("✓ Best Model Loaded")

    return model


def load_test_dataset():
    """
    Load NASA test dataset.
    """

    columns = [
        "id",
        "cycle",
        "op1",
        "op2",
        "op3",
        *[f"s{i}" for i in range(1, 22)]
    ]

    df = pd.read_csv(
        TEST_DATA,
        sep=r"\s+",
        header=None,
        names=columns
    )

    print("✓ NASA Test Dataset Loaded")

    print(f"Total Samples : {len(df)}")

    print(f"Total Engines : {df['id'].nunique()}")

    return df


def select_engine(df):
    """
    Select one engine from the dataset.
    """

    while True:

        try:

            engine_input = input(
                "\nEnter Engine ID (1-100): "
            ).strip()

            if engine_input == "":
                print("❌ Engine ID cannot be empty.")
                continue

            engine_id = int(engine_input)

            engine_data = df[
                df["id"] == engine_id
            ].copy()

            if engine_data.empty:
                print("❌ Invalid Engine ID.")
                continue

            print(f"\n✓ Engine {engine_id} Selected")
            print(f"Cycles : {len(engine_data)}")

            return engine_data

        except ValueError:
            print("❌ Please enter a valid integer.")
def get_engine_data(df, engine_id):
    """
    Get engine data using engine ID.
    """

    engine_data = df[
        df["id"] == engine_id
    ].copy()

    if engine_data.empty:
        raise ValueError(
            "Invalid Engine ID."
        )

    return engine_data

def dataset_summary(engine_data):
    """
    Display engine information.
    """

    print("\n" + "=" * 60)

    print("ENGINE SUMMARY")

    print("=" * 60)

    print(
        f"Engine ID : {engine_data.iloc[0]['id']}"
    )

    print(
        f"Total Cycles : {len(engine_data)}"
    )

    print(
        f"Features : {engine_data.shape[1]}"
    )

    print("\nFirst Five Rows\n")

    print(engine_data.head())


def preprocess_engine(engine_data):
    """
    Apply preprocessing to a single engine.
    """

    print("\nApplying Preprocessing...")

    processed = engine_data.drop(
        columns=DROP_SENSORS,
        errors="ignore"
    )

    print("✓ Low-information sensors removed")

    print("Remaining Features :", processed.shape[1])

    return processed
def feature_engineering(engine_data):
    """
    Apply the same feature engineering
    used during training.
    """

    print("\nGenerating Features...")

    feature_data = engine_data.copy()

    feature_data = add_rolling_mean(feature_data)

    feature_data = add_rolling_std(feature_data)

    feature_data = add_lag_features(feature_data)

    feature_data = add_rate_of_change(feature_data)

    print("✓ Feature Engineering Completed")

    print("Feature Shape :", feature_data.shape)

    return feature_data


def generate_window(feature_data):
    """
    Generate prediction window for
    selected engine.
    """

    print("\nGenerating Sliding Window...")

    feature_columns = get_feature_columns(
        feature_data
    )

    X = create_windows(
        feature_data,
        feature_columns,
        mode="test"
    )

    print("✓ Sliding Window Created")

    print("Window Shape :", X.shape)

    return X
def prepare_prediction_data(X):
    """
    Convert 3D window
    into 2D features.
    """

    X = X.reshape(
        X.shape[0],
        -1
    )

    X = X.astype(np.float32)

    print("\nPrediction Shape")

    print(X.shape)

    return X
def predict_rul(model, X):
    """
    Predict Remaining Useful Life.
    """

    print("\nPredicting RUL...")

    prediction = model.predict(X)

    predicted_rul = float(prediction[0])

    print("✓ Prediction Completed")

    return predicted_rul
def get_health_status(rul):
    """
    Determine engine health.
    """

    if rul >= 100:

        return (
            "Healthy",
            "Low",
            "Continue Normal Operation"
        )

    elif rul >= 60:

        return (
            "Good",
            "Medium",
            "Schedule Maintenance"
        )

    elif rul >= 30:

        return (
            "Warning",
            "High",
            "Inspect Engine Soon"
        )

    else:

        return (
            "Critical",
            "Very High",
            "Immediate Maintenance Required"
        )
def print_report(
    engine_id,
    predicted_rul,
    health,
    risk,
    recommendation
):
    """
    Print prediction report.
    """

    print("\n")

    print("="*60)

    print("ENGINE HEALTH REPORT")

    print("="*60)

    print(f"Engine ID        : {engine_id}")

    print(f"Predicted RUL    : {predicted_rul:.2f} cycles")

    print(f"Health Status    : {health}")

    print(f"Risk Level       : {risk}")

    print(f"Recommendation   : {recommendation}")

    print("="*60)

def save_prediction(
    engine_id,
    predicted_rul,
    health,
    risk,
    recommendation
):
    """
    Save prediction results.
    """

    result = pd.DataFrame({

        "Engine ID": [engine_id],

        "Predicted RUL": [round(predicted_rul, 2)],

        "Health": [health],

        "Risk": [risk],

        "Recommendation": [recommendation]

    })

    result.to_csv(
        PREDICTION_FILE,
        index=False
    )

    print("\n✓ Prediction Saved")

    print(PREDICTION_FILE)
def run_prediction():
    """
    Complete Prediction Pipeline.
    """

    print("\n" + "=" * 60)
    print("NASA ENGINE RUL PREDICTION")
    print("=" * 60)

    # -----------------------------
    # Load Model
    # -----------------------------
    model = load_model()

    # -----------------------------
    # Load Test Dataset
    # -----------------------------
    df = load_test_dataset()

    # -----------------------------
    # Select Engine
    # -----------------------------
    engine_data = select_engine(df)

    dataset_summary(engine_data)

    # -----------------------------
    # Preprocessing
    # -----------------------------
    processed = preprocess_engine(
        engine_data
    )

    # -----------------------------
    # Feature Engineering
    # -----------------------------
    feature_data = feature_engineering(
        processed
    )

    # -----------------------------
    # Sliding Window
    # -----------------------------
    X = generate_window(
        feature_data
    )

    # -----------------------------
    # Flatten for Model
    # -----------------------------
    X = prepare_prediction_data(
        X
    )

    print("\nPrediction Shape :", X.shape)

    # -----------------------------
    # Prediction
    # -----------------------------
    predicted_rul = predict_rul(
        model,
        X
    )

    engine_id = int(
        engine_data.iloc[0]["id"]
    )

    health, risk, recommendation = get_health_status(
        predicted_rul
    )

    save_prediction(
        engine_id,
        predicted_rul,
        health,
        risk,
        recommendation
    )

    print_report(
        engine_id,
        predicted_rul,
        health,
        risk,
        recommendation
    )

    print("\n" + "=" * 60)
    print("✓ Module 10 Part 3 Completed")
    print("=" * 60)

    return predicted_rul
def predict_engine(engine_id):

    print("Step 1")
    model = load_model()

    print("Step 2")
    df = load_test_dataset()

    print("Step 3")
    engine_data = get_engine_data(df, engine_id)

    print("Step 4")
    processed = preprocess_engine(engine_data)

    print("Step 5")
    feature_data = feature_engineering(processed)

    print("Step 6")
    X = generate_window(feature_data)

    print("Step 7")
    X = prepare_prediction_data(X)

    print("Step 8")
    predicted_rul = predict_rul(model, X)

    print("Step 9")
    health, risk, recommendation = get_health_status(predicted_rul)

    print("Step 10")

    return (
        predicted_rul,
        health,
        risk,
        recommendation
    )
    