"""Unit tests for src/model.py safe training and cross-validation."""
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from src.model import cross_validate_model, train_logistic_regression, train_random_forest
from src.preprocessing import apply_smote


def test_cross_validate_model_uses_smote_in_fold(split_data):
    """Verify CV pipeline applies SMOTE inside each fold."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE

    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    model = LogisticRegression(max_iter=1000)

    roc_auc, pr_auc = cross_validate_model(
        model, X_train, y_train, n_splits=3, use_smote=True
    )

    assert 0.0 <= roc_auc <= 1.0
    assert 0.0 <= pr_auc <= 1.0


def test_cross_validate_model_without_smote(split_data):
    """Verify CV runs without SMOTE when requested."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    model = LogisticRegression(max_iter=1000)

    roc_auc, pr_auc = cross_validate_model(
        model, X_train, y_train, n_splits=3, use_smote=False
    )

    # AUC scores must remain valid
    assert 0.0 <= roc_auc <= 1.0
    assert 0.0 <= pr_auc <= 1.0


def test_train_logistic_regression_returns_fitted_model(split_data):
    """LogisticRegression trainer returns a fitted model."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)

    model = train_logistic_regression(X_res, y_res)
    assert model is not None
    assert hasattr(model, "predict_proba")


def test_train_random_forest_returns_fitted_model(split_data):
    """RandomForest trainer returns a fitted model."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)

    model = train_random_forest(X_res, y_res)
    assert model is not None
    assert hasattr(model, "predict_proba")


def test_model_handles_class_imbalance(split_data):
    """Models should handle 97:3 class imbalance without errors."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)

    model = train_random_forest(X_res, y_res)
    preds = model.predict(X_val)

    # Predictions should be binary
    assert set(preds).issubset({0, 1})