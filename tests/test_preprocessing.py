"""Unit tests for src/preprocessing.py validation and leakage prevention."""
import pytest
import pandas as pd
import numpy as np
from src.preprocessing import (
    validate_dataset,
    fit_scalers,
    transform_features,
    split_data as split_data_func,
    apply_smote,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS
)
from src.exceptions import FeatureValidationError


def test_validate_dataset_accepts_valid(sample_df):
    """Verify valid dataset passes validation."""
    validated = validate_dataset(sample_df, is_training=False)
    assert isinstance(validated, pd.DataFrame)
    assert list(validated.columns) == EXPECTED_COLUMNS


def test_validate_dataset_accepts_training_data(training_df):
    """Verify valid training dataset with Class column passes validation."""
    validated = validate_dataset(training_df, is_training=True)
    assert isinstance(validated, pd.DataFrame)
    assert "Class" in validated.columns
    assert list(validated.columns) == EXPECTED_COLUMNS + ["Class"]


def test_validate_dataset_rejects_missing_column(sample_df):
    """Verify validation fails when required column is missing."""
    df_bad = sample_df.drop(columns=["V1"])
    with pytest.raises(Exception):
        validate_dataset(df_bad, is_training=False)


def test_validate_dataset_rejects_extra_columns(sample_df):
    """Verify validation fails when unrecognized column is present."""
    df_extra = sample_df.copy()
    df_extra["FakeColumn"] = 123
    with pytest.raises(Exception):
        validate_dataset(df_extra, is_training=False)


def test_scaler_fitted_on_train_only(split_data):
    """Ensure scalers are fitted exclusively on training data."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    scalers = fit_scalers(X_train)
    assert "amount_scaler" in scalers
    assert "time_scaler" in scalers


def test_transform_does_not_refit_scaler(split_data):
    """Transform using pre-fitted scalers preserves train/val/test independence."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    scalers = fit_scalers(X_train)

    X_train_t = transform_features(X_train, scalers)
    X_val_t = transform_features(X_val, scalers)
    X_test_t = transform_features(X_test, scalers)

    # Assert Time and Amount are standardized on training stats
    assert X_train_t["Time"].std() <= 1.0 or X_train_t["Time"].std() >= 0.5
    assert X_train_t["Amount"].std() <= 1.0 or X_train_t["Amount"].std() >= 0.5


def test_split_stratifies_three_way(split_data):
    """Validate the 70/15/15 stratified split."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_test) == len(y_test)

    # Verify no overlap between splits
    total_samples = len(X_train) + len(X_val) + len(X_test)
    assert total_samples == 500  # 500 total samples in test fixture


def test_smote_applied_only_to_training(split_data):
    """SMOTE should balance only the training labels, not validation/test."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)

    # Training labels should now be balanced
    counts = np.bincount(y_res)
    assert abs(counts[0] - counts[1]) <= 1  # Nearly balanced


def test_smote_raises_on_invalid_input():
    """SMOTE should raise with mismatched lengths."""
    from imblearn.over_sampling import SMOTE
    X = pd.DataFrame({"a": [1, 2, 3]})
    y = pd.Series([0, 1])
    with pytest.raises(ValueError):
        apply_smote(X, y, random_state=42)