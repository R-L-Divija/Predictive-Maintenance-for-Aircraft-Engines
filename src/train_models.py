"""
Model Training Module
---------------------

Trains multiple machine learning models
for Remaining Useful Life prediction.
"""

from src.config import MODEL_RESULTS
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from xgboost import XGBRegressor

from lightgbm import LGBMRegressor

from catboost import CatBoostRegressor

from src.config import (
    RANDOM_STATE,
    X_TRAIN,
    Y_TRAIN,
    X_VALIDATION,
    Y_VALIDATION,
    X_TEST,
    Y_TEST,
    RANDOM_FOREST_MODEL,
    GRADIENT_BOOST_MODEL,
    XGBOOST_MODEL,
    LIGHTGBM_MODEL,
    CATBOOST_MODEL
)

import warnings

warnings.filterwarnings("ignore")
def load_numpy_data():
    """
    Load training, validation and testing arrays.
    """

    X_train = np.load(X_TRAIN)

    y_train = np.load(Y_TRAIN)

    X_validation = np.load(X_VALIDATION)

    y_validation = np.load(Y_VALIDATION)

    X_test = np.load(X_TEST)

    y_test = np.load(Y_TEST)

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    )
def flatten_windows(X):
    """
    Convert 3D windows into
    2D feature vectors.
    """

    return X.reshape(
        X.shape[0],
        -1
    )
def create_models():
    """
    Fast models for development.
    """

    models = {

        "Random Forest":
        RandomForestRegressor(
            n_estimators=20,
            max_depth=10,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=50,
            max_depth=3,
            random_state=RANDOM_STATE
        ),

        "XGBoost":
        XGBRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=4,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=0
        ),

        "LightGBM":
        LGBMRegressor(
            n_estimators=50,
            learning_rate=0.1,
            num_leaves=31,
            random_state=RANDOM_STATE,
            verbose=-1
        ),

        "CatBoost":
        CatBoostRegressor(
            iterations=50,
            learning_rate=0.1,
            depth=4,
            random_state=RANDOM_STATE,
            verbose=False
        )

    }

    return models
def save_model(model_name, model):
    """
    Save trained model.
    """

    paths = {

        "Random Forest": RANDOM_FOREST_MODEL,

        "Gradient Boosting": GRADIENT_BOOST_MODEL,

        "XGBoost": XGBOOST_MODEL,

        "LightGBM": LIGHTGBM_MODEL,

        "CatBoost": CATBOOST_MODEL

    }

    joblib.dump(
        model,
        paths[model_name]
    )
def train_single_model(
    model_name,
    model,
    X_train,
    y_train
):
    """
    Train a single machine learning model.

    Parameters
    ----------
    model_name : str
        Name of the model.

    model : object
        Machine learning model.

    X_train : np.ndarray
        Training features.

    y_train : np.ndarray
        Training labels.

    Returns
    -------
    tuple
        (trained_model, training_time)
    """

    print("\n" + "=" * 60)
    print(f"Training {model_name}")
    print("=" * 60)

    start_time = time.time()

    try:
        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        save_model(model_name, model)

        print(f"✓ {model_name} trained successfully.")
        print(f"Training Time : {training_time:.2f} sec")

        return model, training_time

    except Exception as e:

        print(f"❌ Error while training {model_name}")
        print(e)

        return None, None
def evaluate_model(
    model_name,
    model,
    training_time,
    X_validation,
    y_validation
):
    """
    Evaluate a trained model.
    """

    start = time.time()

    predictions = model.predict(X_validation)

    prediction_time = time.time() - start

    rmse = np.sqrt(mean_squared_error(
        y_validation,
        predictions
    ))

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    r2 = r2_score(
        y_validation,
        predictions
    )

    print(f"\n{model_name}")

    print(f"RMSE            : {rmse:.4f}")

    print(f"MAE             : {mae:.4f}")

    print(f"R2 Score        : {r2:.4f}")

    print(f"Training Time   : {training_time:.2f} sec")

    print(f"Prediction Time : {prediction_time:.4f} sec")

    return {

        "Model": model_name,

        "RMSE": rmse,

        "MAE": mae,

        "R2 Score": r2,

        "Training Time": training_time,

        "Prediction Time": prediction_time

    }
def save_metrics(results):
    """
    Save model metrics.
    """

    df = pd.DataFrame(results)

    df = df.sort_values(
        by="RMSE"
    )

    df.to_csv(
        MODEL_RESULTS,
        index=False
    )

    print("\nMetrics saved successfully.")

    print(MODEL_RESULTS)

    return df
def run_training():
    """
    Train all machine learning models,
    evaluate them, and save the results.
    """

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    ) = load_numpy_data()

    # =====================================================
    # Prepare Data
    # =====================================================

    X_train = flatten_windows(X_train).astype(np.float32)
    X_validation = flatten_windows(X_validation).astype(np.float32)
    X_test = flatten_windows(X_test).astype(np.float32)

    print("\n" + "=" * 60)
    print("Training Dataset Information")
    print("=" * 60)

    print(f"X_train Shape      : {X_train.shape}")
    print(f"y_train Shape      : {y_train.shape}")
    print(f"X_validation Shape : {X_validation.shape}")
    print(f"y_validation Shape : {y_validation.shape}")
    print(f"X_test Shape       : {X_test.shape}")
    print(f"y_test Shape       : {y_test.shape}")

    # =====================================================
    # Data Validation
    # =====================================================

    if np.isnan(X_train).any():
        raise ValueError("X_train contains NaN values.")

    if np.isnan(y_train).any():
        raise ValueError("y_train contains NaN values.")

    # =====================================================
    # Create Models
    # =====================================================

    models = create_models()

    trained_models = {}

    print("\n" + "=" * 60)
    print("Training Started")
    print("=" * 60)

    # =====================================================
    # Train Models
    # =====================================================

    for name, model in models.items():

        trained_model, training_time = train_single_model(
            name,
            model,
            X_train,
            y_train
        )

        if trained_model is not None:

            trained_models[name] = {
                "model": trained_model,
                "training_time": training_time
            }

    print("\n" + "=" * 60)
    print("All Models Trained Successfully")
    print("=" * 60)

    print("\nSaved Models:")

    for name in trained_models.keys():
        print(f"✓ {name}")

    # =====================================================
    # Evaluate Models
    # =====================================================

    results = []

    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    for name, data in trained_models.items():

        metrics = evaluate_model(
            model_name=name,
            model=data["model"],
            training_time=data["training_time"],
            X_validation=X_validation,
            y_validation=y_validation
        )

        results.append(metrics)

    # =====================================================
    # Save Metrics
    # =====================================================

    result_df = save_metrics(results)

    print("\n" + "=" * 60)
    print("Model Ranking")
    print("=" * 60)

    print(result_df)

    best_model = result_df.iloc[0]

    print("\n" + "=" * 60)
    print("Best Model")
    print("=" * 60)

    print(f"Model : {best_model['Model']}")
    print(f"RMSE  : {best_model['RMSE']:.4f}")
    print(f"MAE   : {best_model['MAE']:.4f}")
    print(f"R²    : {best_model['R2 Score']:.4f}")

    # =====================================================
    # Return
    # =====================================================

    return (
        trained_models,
        result_df
    )