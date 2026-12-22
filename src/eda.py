"""
Exploratory Data Analysis (EDA)
--------------------------------
Performs exploratory analysis on the NASA C-MAPSS dataset.

Outputs:
- Dataset Summary
- Missing Value Report
- Engine Life Distribution
- Sensor Distribution
- Correlation Heatmap
- Sensor Boxplots
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_all_data
from src.config import REPORT_DIR, FIGURE_DIR

# ----------------------------------------------------
# Plot Style
# ----------------------------------------------------

sns.set_theme(style="whitegrid")

# ----------------------------------------------------
# Dataset Summary
# ----------------------------------------------------

def dataset_summary(train_df):

    engine_cycles = train_df.groupby("id")["cycle"].max()

    summary = {
        "Rows": len(train_df),
        "Columns": train_df.shape[1],
        "Total Engines": train_df["id"].nunique(),
        "Missing Values": train_df.isnull().sum().sum(),
        "Average Engine Life": round(engine_cycles.mean(), 2),
        "Maximum Engine Life": engine_cycles.max(),
        "Minimum Engine Life": engine_cycles.min(),
    }

    summary_df = pd.DataFrame(summary.items(), columns=["Metric", "Value"])

    summary_df.to_csv(
        REPORT_DIR / "eda_summary.csv",
        index=False
    )

    print(summary_df)

# ----------------------------------------------------
# Missing Value Report
# ----------------------------------------------------

def missing_value_report(train_df):

    missing = train_df.isnull().sum()

    report = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    report.to_csv(
        REPORT_DIR / "missing_values.csv",
        index=False
    )

# ----------------------------------------------------
# Engine Life Distribution
# ----------------------------------------------------

def engine_life_distribution(train_df):

    engine_cycles = train_df.groupby("id")["cycle"].max()

    plt.figure(figsize=(10,5))

    sns.histplot(engine_cycles, bins=20)

    plt.title("Engine Life Distribution")

    plt.xlabel("Maximum Cycle")

    plt.ylabel("Number of Engines")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "engine_life_distribution.png"
    )

    plt.close()

# ----------------------------------------------------
# Correlation Heatmap
# ----------------------------------------------------

def correlation_heatmap(train_df):

    plt.figure(figsize=(18,14))

    corr = train_df.corr(numeric_only=True)

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_heatmap.png"
    )

    plt.close()

# ----------------------------------------------------
# Sensor Distribution
# ----------------------------------------------------

def sensor_distribution(train_df):

    sensors = [
        "s2","s3","s4",
        "s7","s11","s12",
        "s15","s20","s21"
    ]

    train_df[sensors].hist(
        figsize=(15,10),
        bins=30
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "sensor_distribution.png"
    )

    plt.close()

# ----------------------------------------------------
# Sensor Boxplots
# ----------------------------------------------------

def boxplots(train_df):

    sensors = [
        "s2","s3","s4",
        "s7","s11","s12"
    ]

    plt.figure(figsize=(14,6))

    sns.boxplot(
        data=train_df[sensors]
    )

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "boxplots.png"
    )

    plt.close()

# ----------------------------------------------------
# Run Entire EDA
# ----------------------------------------------------

def run_eda():

    train_df, _, _ = load_all_data()

    print("\nRunning Exploratory Data Analysis...\n")

    dataset_summary(train_df)

    missing_value_report(train_df)

    engine_life_distribution(train_df)

    correlation_heatmap(train_df)

    sensor_distribution(train_df)

    boxplots(train_df)

    print("\nEDA Completed Successfully.")

    print(f"\nReports Saved To : {REPORT_DIR}")

    print(f"Figures Saved To : {FIGURE_DIR}")