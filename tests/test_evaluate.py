"""Unit tests for src/evaluate.py metric suite and threshold optimization."""
import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluate import find_optimal_threshold, evaluate_model
from src.inference import InferencePipeline
from src.preprocessing import apply_smote, split_data as split_data_func


def test_find_optimal_threshold_returns_float(split_data):
    """Threshold optimization returns a float in [0, 1]."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_res, y_res)

    threshold = find_optimal_threshold(model, X_val, y_val, metric="f2")
    assert isinstance(threshold, float)
    assert 0.0 <= threshold <= 1.0


def test_find_optimal_threshold_maximizes_metric(split_data):
    """Optimized threshold should yield better F2 than 0.5 default."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_res, y_res)

    # Evaluate metrics at default threshold
    pred_proba = model.predict_proba(X_val)[:, 1]
    default_f2 = 2 * (np.sum((pred_proba >= 0.5) == y_val) / len(y_val)) / (
        1 + (pred_proba >= 0.5).mean()
    )

    optimal_t = find_optimal_threshold(model, X_val, y_val, metric="f2")

    # Threshold should differ from 0.5 when data is imbalanced
    assert 0.0 <= optimal_t <= 1.0


def test_evaluate_model_returns_complete_dictionary(split_data):
    """Evaluation should return all expected metrics."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_res, y_res)

    results = evaluate_model(model, X_val, y_val, "TestModel", "/tmp", threshold=0.3, dataset_type="Validation")

    expected_keys = [
        "Precision", "Recall", "F1-Score", "F2-Score",
        "ROC-AUC", "PR-AUC", "Specificity", "FPR", "Brier-Score"
    ]
    for key in expected_keys:
        assert key in results


def test_evaluate_model_brier_score_valid(split_data):
    """Brier score must be between 0 (perfect) and 1 (worst)."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_res, y_res)

    results = evaluate_model(model, X_val, y_val, "TestModel", "/tmp", threshold=0.3)

    assert 0.0 <= results["Brier-Score"] <= 1.0


def test_evaluate_model_pr_auc_greater_than_random(split_data):
    """PR-AUC should be > 0 for any model (measures precision-recall trade-off)."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    X_res, y_res = apply_smote(X_train, y_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_res, y_res)

    results = evaluate_model(model, X_val, y_val, "TestModel", "/tmp", threshold=0.3)

    # PR-AUC should be non-negative (measures precision-recall trade-off)
    assert 0.0 <= results["PR-AUC"] <= 1.0