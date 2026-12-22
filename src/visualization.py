"""
Visualization Module
--------------------
Generates comparison charts for
machine learning models.
"""

import pandas as pd

import matplotlib.pyplot as plt
import joblib
import numpy as np

from src.config import (
    LIGHTGBM_MODEL,
    X_VALIDATION,
    Y_VALIDATION
)


from src.config import (
    LIGHTGBM_MODEL,
    XGBOOST_MODEL,
    FIGURES_DIR
)
from src.config import (
    MODEL_RESULTS,
    FIGURES_DIR
)
def load_results():
    """
    Load model comparison CSV.
    """

    df = pd.read_csv(
        MODEL_RESULTS
    )

    print("✓ Model Results Loaded")

    return df
def load_best_model():
    """
    Load the best trained model.
    """

    model = joblib.load(
        LIGHTGBM_MODEL
    )

    return model
def actual_vs_predicted_plot(
    y_true,
    y_pred
):
    """
    Actual vs Predicted plot.
    """

    plt.figure(figsize=(7,7))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.6
    )

    plt.plot(
        [y_true.min(), y_true.max()],
        [y_true.min(), y_true.max()],
        linestyle="--"
    )

    plt.xlabel("Actual RUL")

    plt.ylabel("Predicted RUL")

    plt.title("Actual vs Predicted")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    print("✓ Actual vs Predicted Plot Saved")
def residual_plot(
    y_true,
    y_pred
):
    """
    Residual plot.
    """

    residuals = y_true - y_pred

    plt.figure(figsize=(7,5))

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.6
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel("Predicted RUL")

    plt.ylabel("Residual")

    plt.title("Residual Plot")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "residual_plot.png",
        dpi=300
    )

    plt.close()

    print("✓ Residual Plot Saved")
def error_distribution(
    y_true,
    y_pred
):
    """
    Prediction error distribution.
    """

    errors = y_true - y_pred

    plt.figure(figsize=(7,5))

    plt.hist(
        errors,
        bins=30
    )

    plt.xlabel("Prediction Error")

    plt.ylabel("Frequency")

    plt.title("Error Distribution")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "error_distribution.png",
        dpi=300
    )

    plt.close()

    print("✓ Error Distribution Saved")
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

    return X_validation, y_validation
def rmse_plot(df):
    """
    RMSE Comparison Chart.
    """

    plt.figure(figsize=(8,5))

    plt.bar(
        df["Model"],
        df["RMSE"]
    )

    plt.title(
        "RMSE Comparison"
    )

    plt.ylabel("RMSE")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "rmse_comparison.png"
    )

    plt.show()

    print("✓ RMSE Plot Saved")
def mae_plot(df):
    """
    MAE Comparison Chart.
    """

    plt.figure(figsize=(8,5))

    plt.bar(
        df["Model"],
        df["MAE"]
    )

    plt.title(
        "MAE Comparison"
    )

    plt.ylabel("MAE")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "mae_comparison.png"
    )

    plt.show()

    print("✓ MAE Plot Saved")
def r2_plot(df):
    """
    R² Comparison Chart.
    """

    plt.figure(figsize=(8,5))

    plt.bar(
        df["Model"],
        df["R2 Score"]
    )

    plt.title(
        "R² Score Comparison"
    )

    plt.ylabel("R² Score")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "r2_comparison.png"
    )

    plt.show()

    print("✓ R² Plot Saved")
def get_feature_names():
    """
    Generate feature names for
    flattened sliding window features.
    """

    feature_names = []

    for t in range(30):

        for f in range(73):

            feature_names.append(
                f"T{t+1}_F{f+1}"
            )

    return feature_names
def lightgbm_feature_importance():
    """
    Plot LightGBM feature importance.
    """

    model = joblib.load(
        LIGHTGBM_MODEL
    )

    importance = model.feature_importances_

    names = get_feature_names()

    df = pd.DataFrame({

        "Feature": names,

        "Importance": importance

    })

    df = df.sort_values(
        by="Importance",
        ascending=False
    ).head(20)

    plt.figure(figsize=(10,6))

    plt.barh(
        df["Feature"],
        df["Importance"]
    )

    plt.gca().invert_yaxis()

    plt.title(
        "LightGBM Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "lightgbm_feature_importance.png",
        dpi=300
    )

    plt.close()

    print("✓ LightGBM Feature Importance Saved")
def xgboost_feature_importance():
    """
    Plot XGBoost feature importance.
    """

    model = joblib.load(
        XGBOOST_MODEL
    )

    importance = model.feature_importances_

    names = get_feature_names()

    df = pd.DataFrame({

        "Feature": names,

        "Importance": importance

    })

    df = df.sort_values(
        by="Importance",
        ascending=False
    ).head(20)

    plt.figure(figsize=(10,6))

    plt.barh(
        df["Feature"],
        df["Importance"]
    )

    plt.gca().invert_yaxis()

    plt.title(
        "XGBoost Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        "xgboost_feature_importance.png",
        dpi=300
    )

    plt.close()

    print("✓ XGBoost Feature Importance Saved")
def run_visualization():
    """
    Run complete visualization module.
    """

    print("\n" + "=" * 60)
    print("MODEL VISUALIZATION")
    print("=" * 60)

    # ---------------------------------
    # Model Comparison
    # ---------------------------------

    df = load_results()

    rmse_plot(df)

    mae_plot(df)

    r2_plot(df)

    # ---------------------------------
    # Prediction Analysis
    # ---------------------------------

    model = load_best_model()

    X_validation, y_validation = load_validation_data()

    predictions = model.predict(
        X_validation
    )

    actual_vs_predicted_plot(
        y_validation,
        predictions
    )

    residual_plot(
        y_validation,
        predictions
    )

    error_distribution(
        y_validation,
        predictions
    )
    # ---------------------------------
# Feature Importance
# ---------------------------------

    lightgbm_feature_importance()

    xgboost_feature_importance()

    print("\n✓ Feature Importance Completed")

    print("\n✓ Visualization Module Completed")