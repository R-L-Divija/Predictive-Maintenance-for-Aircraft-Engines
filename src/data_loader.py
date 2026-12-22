"""
Data Loader Module
------------------
Loads the NASA C-MAPSS dataset and validates it.
"""

import pandas as pd

from src.config import TRAIN_FILE, TEST_FILE, RUL_FILE

# =====================================================
# Dataset Column Names
# =====================================================

COLUMN_NAMES = (
    ["id", "cycle"]
    + [f"op{i}" for i in range(1, 4)]
    + [f"s{i}" for i in range(1, 22)]
)


# =====================================================
# Load Single Dataset
# =====================================================

def load_dataset(file_path):
    """
    Load a NASA C-MAPSS dataset.

    Parameters
    ----------
    file_path : Path

    Returns
    -------
    pandas.DataFrame
    """

    try:

        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None
        )

        # Remove empty columns
        df.dropna(axis=1, inplace=True)

        df.columns = COLUMN_NAMES

        return df

    except Exception as e:

        raise RuntimeError(
            f"Unable to load dataset:\n{file_path}\n\n{e}"
        )


# =====================================================
# Load Entire Project Dataset
# =====================================================

def load_all_data():
    """
    Loads train, test and RUL datasets.

    Returns
    -------
    train_df
    test_df
    rul_df
    """

    train_df = load_dataset(TRAIN_FILE)

    test_df = load_dataset(TEST_FILE)

    rul_df = pd.read_csv(RUL_FILE, header=None)

    return train_df, test_df, rul_df


# =====================================================
# Dataset Information
# =====================================================

def dataset_info(df, dataset_name):
    """
    Print basic dataset information.
    """

    print("=" * 60)

    print(dataset_name)

    print("=" * 60)

    print(f"Shape : {df.shape}")

    print(f"Missing Values : {df.isnull().sum().sum()}")

    print(df.head())

    print()