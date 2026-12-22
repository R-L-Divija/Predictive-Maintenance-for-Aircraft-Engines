import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from src.predictor import predict_engine
# -----------------------------------------------------
# Page Configuration
# -----------------------------------------------------

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="✈️",
    layout="wide"
)

# -----------------------------------------------------
# Title
# -----------------------------------------------------

st.title("✈️ AI Predictive Maintenance System")

st.markdown(
"""
### Remaining Useful Life Prediction using Machine Learning

This dashboard predicts the Remaining Useful Life (RUL)
of aircraft engines using the NASA C-MAPSS dataset.
"""
)

st.divider()

# -----------------------------------------------------
# Sidebar
# -----------------------------------------------------

with st.sidebar:

    st.header("Dashboard")

    st.success("Best Model : LightGBM")

    st.info("Dataset : NASA C-MAPSS FD001")

    st.write("---")

    st.subheader("Developer")

    st.write("**Divija Rengaraj**")

# -----------------------------------------------------
# Main Layout
# -----------------------------------------------------

left, right = st.columns(2)

# -----------------------------------------------------
# Left Panel
# -----------------------------------------------------

with left:

    st.subheader("Engine Selection")

    engine_id = st.number_input(
        "Engine ID",
        min_value=1,
        max_value=100,
        value=1,
        step=1
    )

    predict = st.button(
        "🚀 Predict Remaining Useful Life",
        use_container_width=True
    )

# -----------------------------------------------------
# Right Panel
# -----------------------------------------------------

# -----------------------------------------------------
# Right Panel
# -----------------------------------------------------

with right:

    st.subheader("Prediction")

    if predict:

        try:

            with st.spinner("Predicting..."):

                rul, health, risk, recommendation = predict_engine(
                    int(engine_id)
                )

            st.metric(
                "Predicted RUL",
                f"{rul:.2f} Cycles"
            )

            st.metric(
                "Health Status",
                health
            )

            st.metric(
                "Risk Level",
                risk
            )

            st.success(recommendation)

        except Exception as e:

            st.error(f"Prediction Failed!\n\n{e}")

    else:

        st.metric("Predicted RUL", "--")
        st.metric("Health Status", "--")
        st.metric("Risk Level", "--")
# -----------------------------------------------------
# About
# -----------------------------------------------------

st.divider()

st.subheader("Project Overview")

st.write("""
This project predicts the Remaining Useful Life (RUL)
of aircraft engines using sensor data from the NASA
C-MAPSS FD001 dataset.

The prediction pipeline includes:

- Data Preprocessing
- Feature Engineering
- Sliding Window Generation
- LightGBM Model
- Ensemble Learning
- Interactive Prediction Dashboard
""")

st.divider()

st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.image(
        "reports/figures/rmse_comparison.png",
        caption="RMSE Comparison",
        use_container_width=True
    )

with col2:
    st.image(
        "reports/figures/mae_comparison.png",
        caption="MAE Comparison",
        use_container_width=True
    )

st.divider()

st.subheader("📈 Feature Importance")

col1, col2 = st.columns(2)

with col1:
    st.image(
        "reports/figures/lightgbm_feature_importance.png",
        caption="LightGBM Feature Importance",
        use_container_width=True
    )

with col2:
    st.image(
        "reports/figures/xgboost_feature_importance.png",
        caption="XGBoost Feature Importance",
        use_container_width=True
    )
import pandas as pd

st.divider()

st.subheader("📋 Prediction History")

try:
    history = pd.read_csv("output/prediction.csv")

    st.dataframe(
        history,
        use_container_width=True
    )

except FileNotFoundError:
    st.info("No predictions available yet.")

st.divider()

st.subheader("📄 Download Prediction Report")

try:

    with open("output/prediction.csv", "rb") as file:

        st.download_button(
            label="⬇ Download Prediction CSV",
            data=file,
            file_name="prediction.csv",
            mime="text/csv"
        )

except FileNotFoundError:

    st.warning("Prediction report not found.")

st.divider()

st.markdown(
"""
<center>

Developed by <b>Divija Rengaraj</b>

AI-Based Predictive Maintenance System

NASA C-MAPSS Dataset

</center>
""",
unsafe_allow_html=True
)