"""Pytest shared fixtures and configuration."""
import os
import sys
import pytest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for testing

# Add project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


@pytest.fixture
def sample_df():
    """
    Creates a minimal synthetic dataset mirroring the credit card fraud schema.
    Uses 500 samples with 5% fraud rate to ensure SMOTE k_neighbors constraint (k=5 requires at least 6 samples of minority class).
    For validation tests, this returns features only (no Class column).
    """
    from src.preprocessing import EXPECTED_COLUMNS
    np.random.seed(42)
    n_samples = 500

    # Create data in the expected column order with Class column
    data = {}
    for col in EXPECTED_COLUMNS:
        if col == "Time":
            data[col] = np.random.uniform(0, 172800, n_samples)
        elif col == "Amount":
            data[col] = np.random.uniform(1, 25000, n_samples)
        else:
            data[col] = np.random.normal(0, 1, n_samples)

    return pd.DataFrame(data)


@pytest.fixture
def training_df(sample_df):
    """
    Creates training dataset with Class target column for training-specific tests.
    """
    np.random.seed(42)
    n_samples = len(sample_df)
    n_fraud = 25  # 5% fraud rate

    df = sample_df.copy()
    # Create imbalanced labels with sufficient minority samples for SMOTE
    labels = [0] * (n_samples - n_fraud) + [1] * n_fraud
    np.random.shuffle(labels)
    df["Class"] = labels
    return df


@pytest.fixture
def split_data():
    """
    Returns pre-split X and y arrays using the project's split_data function.
    Creates training data with Class column for proper SMOTE splitting.
    """
    from src.preprocessing import split_data as split_data_func

    np.random.seed(42)
    n_samples = 500
    n_fraud = 25  # 5% fraud rate, ensuring at least 6 samples for SMOTE k_neighbors=5

    # Create feature data
    from src.preprocessing import EXPECTED_COLUMNS
    data = {}
    for col in EXPECTED_COLUMNS:
        if col == "Time":
            data[col] = np.random.uniform(0, 172800, n_samples)
        elif col == "Amount":
            data[col] = np.random.uniform(1, 25000, n_samples)
        else:
            data[col] = np.random.normal(0, 1, n_samples)

    df = pd.DataFrame(data)
    # Create imbalanced labels
    labels = [0] * (n_samples - n_fraud) + [1] * n_fraud
    np.random.shuffle(labels)
    df["Class"] = labels

    feature_cols = EXPECTED_COLUMNS
    X = df[feature_cols]
    y = df["Class"]

    return split_data_func(X, y, test_size=0.15, val_size=0.15, random_state=42)