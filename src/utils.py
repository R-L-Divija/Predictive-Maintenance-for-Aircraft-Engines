# utils.py
"""Utility functions for the RUL predictive maintenance project.
Add common helpers such as data splitting, logging, and seed setting.
"""

def set_seed(seed=42):
    """Set random seeds for reproducibility.
    Args:
        seed (int): Seed value.
    """
    import random, os, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def train_test_split(df, test_size=0.2, random_state=42):
    """Simple train‑test split for a DataFrame.
    Returns:
        (train_df, test_df)
    """
    # TODO: replace with sklearn.model_selection.train_test_split if needed
    shuffled = df.sample(frac=1, random_state=random_state)
    split_idx = int(len(df) * (1 - test_size))
    return shuffled.iloc[:split_idx], shuffled.iloc[split_idx:]
