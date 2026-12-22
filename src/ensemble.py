"""
Weighted Ensemble Module
------------------------
Loads trained models and generates
ensemble predictions.
"""

import joblib
import numpy as np
import pandas as pd
from itertools import product

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.config import ENSEMBLE_RESULTS

from src.config import (
    RANDOM_FOREST_MODEL,
    XGBOOST_MODEL,
    LIGHTGBM_MODEL,
    CATBOOST_MODEL,
    X_VALIDATION,
    Y_VALIDATION
)
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    LIGHTGBM_MODEL,
    XGBOOST_MODEL,
    FIGURES_DIR
)
def load_models():
    """
    Load trained models.
    """

    models = {

        "Random Forest":
        joblib.load(RANDOM_FOREST_MODEL),

        "XGBoost":
        joblib.load(XGBOOST_MODEL),

        "LightGBM":
        joblib.load(LIGHTGBM_MODEL),

        "CatBoost":
        joblib.load(CATBOOST_MODEL)

    }

    print("\n✓ Models Loaded Successfully")

    return models
def load_validation_data():
    """
    Load validation dataset.
    """

    X_validation = np.load(X_VALIDATION)

    y_validation = np.load(Y_VALIDATION)

    X_validation = X_validation.reshape(
        X_validation.shape[0],
        -1
    ).astype(np.float32)

    print("✓ Validation Dataset Loaded")

    return X_validation, y_validation
def generate_predictions(
    models,
    X_validation
):
    """
    Generate predictions
    from every model.
    """

    predictions = {}

    for name, model in models.items():

        predictions[name] = model.predict(
            X_validation
        )

        print(f"✓ {name} Prediction Completed")

    return predictions

def weighted_average(predictions):
    """
    Weighted ensemble prediction.
    """

    weights = {

        "LightGBM": 0.40,

        "XGBoost": 0.30,

        "CatBoost": 0.20,

        "Random Forest": 0.10

    }

    ensemble_prediction = (

        weights["LightGBM"] *
        predictions["LightGBM"]

        +

        weights["XGBoost"] *
        predictions["XGBoost"]

        +

        weights["CatBoost"] *
        predictions["CatBoost"]

        +

        weights["Random Forest"] *
        predictions["Random Forest"]

    )

    print("\n✓ Ensemble Prediction Generated")

    return ensemble_prediction
def optimize_weights(
    predictions,
    y_validation
):
    """
    Search for the best ensemble weights.
    """

    print("\n" + "=" * 60)
    print("Optimizing Ensemble Weights")
    print("=" * 60)

    best_rmse = float("inf")
    best_prediction = None
    best_weights = None

    # Search space
    weight_values = [0.1,0.2,0.3,0.4,0.5,0.6,0.7]

    for w1, w2, w3, w4 in product(
        weight_values,
        repeat=4
    ):

        if abs((w1+w2+w3+w4)-1.0) > 1e-6:
            continue

        prediction = (

            w1 * predictions["LightGBM"]

            + w2 * predictions["XGBoost"]

            + w3 * predictions["CatBoost"]

            + w4 * predictions["Random Forest"]

        )

        rmse = np.sqrt(
            mean_squared_error(
                y_validation,
                prediction
            )
        )

        if rmse < best_rmse:

            best_rmse = rmse

            best_prediction = prediction

            best_weights = {

                "LightGBM": w1,

                "XGBoost": w2,

                "CatBoost": w3,

                "Random Forest": w4

            }

    print("\n✓ Best RMSE :", round(best_rmse,4))

    print("\nBest Weights")

    for k,v in best_weights.items():
        print(f"{k:<18}: {v}")

    return best_prediction,best_weights
def evaluate_ensemble(
    ensemble_prediction,
    y_validation
):
    """
    Evaluate ensemble performance.
    """

    rmse = np.sqrt(
        mean_squared_error(
            y_validation,
            ensemble_prediction
        )
    )

    mae = mean_absolute_error(
        y_validation,
        ensemble_prediction
    )

    r2 = r2_score(
        y_validation,
        ensemble_prediction
    )

    print("\n" + "=" * 60)
    print("Ensemble Evaluation")
    print("=" * 60)

    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")

    return {
        "Model": "Weighted Ensemble",
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2
    }
def save_ensemble_results(result):
    """
    Save ensemble metrics.
    """

    df = pd.DataFrame([result])

    df.to_csv(
        ENSEMBLE_RESULTS,
        index=False
    )

    print("\n✓ Ensemble Results Saved")

    print(ENSEMBLE_RESULTS)

    return df
def run_ensemble():
    """
    Complete Weighted Ensemble Pipeline
    """

    print("\n" + "=" * 60)
    print("WEIGHTED ENSEMBLE PIPELINE")
    print("=" * 60)

    # =====================================================
    # Load Models
    # =====================================================

    models = load_models()

    # =====================================================
    # Load Validation Dataset
    # =====================================================

    X_validation, y_validation = load_validation_data()

    # =====================================================
    # Generate Predictions
    # =====================================================

    predictions = generate_predictions(
        models,
        X_validation
    )

    # =====================================================
    # Find Best Ensemble Weights
    # =====================================================

    ensemble_prediction, best_weights = optimize_weights(
        predictions,
        y_validation
    )

    # =====================================================
    # Dataset Information
    # =====================================================

    print("\nValidation Samples :", len(y_validation))
    print("Prediction Samples :", len(ensemble_prediction))

    print("\nFirst 10 Ensemble Predictions")

    print(ensemble_prediction[:10])

    # =====================================================
    # Evaluate Ensemble
    # =====================================================

    result = evaluate_ensemble(
        ensemble_prediction,
        y_validation
    )

    # =====================================================
    # Save Results
    # =====================================================

    result_df = save_ensemble_results(
        result
    )

    # =====================================================
    # Display Summary
    # =====================================================

    print("\n" + "=" * 60)
    print("ENSEMBLE SUMMARY")
    print("=" * 60)

    print(result_df)

    print("\n" + "=" * 60)
    print("OPTIMIZED WEIGHTS")
    print("=" * 60)

    for model, weight in best_weights.items():
        print(f"{model:<20}: {weight}")

    print("\n" + "=" * 60)
    print("BEST ENSEMBLE MODEL")
    print("=" * 60)

    print(f"RMSE : {result['RMSE']:.4f}")
    print(f"MAE  : {result['MAE']:.4f}")
    print(f"R²   : {result['R2 Score']:.4f}")

    print("\n" + "=" * 60)
    print("MODULE 8 COMPLETED SUCCESSFULLY")
    print("=" * 60)

    return (
        ensemble_prediction,
        result_df,
        best_weights
    )