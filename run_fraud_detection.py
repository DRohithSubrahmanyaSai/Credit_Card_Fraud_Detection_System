#!/usr/bin/env python3
"""
FraudSense AI - Credit Card Fraud Detection Pipeline
========================================================
A complete standalone script to run the fraud detection workflow.

Prerequisites:
    pip install pandas numpy scikit-learn imbalanced-learn

Usage:
    python run_fraud_detection.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss
)

# Constants
EXPECTED_V_FEATURES = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time"] + EXPECTED_V_FEATURES + ["Amount"]


def validate_dataset(df, is_training=True):
    """
    Validates dataset and returns cleaned copy.

    For training: allows Time, V1-V28, Amount, and Class columns
    For inference: allows only Time, V1-V28, Amount columns
    """
    df = df.copy()

    # Check required columns exist
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required feature column: {col}")

    # Define allowed columns based on mode
    allowed_cols = list(EXPECTED_COLUMNS)
    if is_training:
        allowed_cols.append("Class")

    # Check for extra columns outside allowed set
    extra_cols = set(df.columns) - set(allowed_cols)
    if extra_cols and is_training:
        unexpected = extra_cols - {"Class"}
        if unexpected:
            raise ValueError(f"Unexpected columns: {unexpected}")
    elif extra_cols and not is_training:
        raise ValueError(f"Unexpected columns: {extra_cols}")

    return df[allowed_cols].copy()


def create_sample_data(n_samples=1000, fraud_rate=0.05):
    """Create synthetic credit card transaction data."""
    np.random.seed(42)
    data = {}
    for col in EXPECTED_COLUMNS:
        if col == "Time":
            data[col] = np.random.uniform(0, 172800, n_samples)
        elif col == "Amount":
            data[col] = np.random.uniform(1, 25000, n_samples)
        else:
            data[col] = np.random.normal(0, 1, n_samples)

    # Add imbalanced labels
    n_fraud = int(n_samples * fraud_rate)
    labels = [0] * (n_samples - n_fraud) + [1] * n_fraud
    np.random.shuffle(labels)
    data["Class"] = labels

    return pd.DataFrame(data)


def evaluate_model(model, X_val, y_val, threshold=0.3):
    """Evaluate model and return metrics dictionary."""
    y_prob = model.predict_proba(X_val)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "Precision": round(precision_score(y_val, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_val, y_pred, zero_division=0), 4),
        "F1-Score": round(f1_score(y_val, y_pred, zero_division=0), 4),
        "F2-Score": round(fbeta_score(y_val, y_pred, beta=2.0, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_val, y_prob), 4),
        "PR-AUC": round(average_precision_score(y_val, y_prob), 4),
        "Brier-Score": round(brier_score_loss(y_val, y_prob), 4),
    }

    cm = confusion_matrix(y_val, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics["Specificity"] = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0
    metrics["FPR"] = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

    return metrics


def main():
    """Run the complete fraud detection pipeline."""
    print("FraudSense AI - Credit Card Fraud Detection")
    print("=" * 50)

    # 1. Create/load data
    print("\n[1] Loading data...")
    df = create_sample_data(n_samples=1000)
    print(f"    Loaded {len(df)} transactions")

    # 2. Validate
    print("\n[2] Validating dataset...")
    df_validated = validate_dataset(df, is_training=True)
    print(f"    Validation passed. Columns: {len(df_validated.columns)}")

    # 3. Split data (70/15/15 stratified)
    print("\n[3] Splitting data (70% train / 15% val / 15% test)...")
    X = df_validated[EXPECTED_COLUMNS]
    y = df_validated["Class"]

    # First split: 85% temp, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # Second split: from temp, 82.35% train, 17.65% val (maintains 70/15 split)
    relative_val_size = 0.15 / (1.0 - 0.15)  # ~0.1765
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, random_state=42, stratify=y_temp
    )

    print(f"    Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"    Fraud in train: {(y_train==1).sum()}, val: {(y_val==1).sum()}, test: {(y_test==1).sum()}")

    # 4. Fit scalers on training data only
    print("\n[4] Fitting scalers on training data only (data leakage prevention)...")
    amount_scaler = StandardScaler()
    time_scaler = StandardScaler()
    amount_scaler.fit(X_train[["Amount"]])
    time_scaler.fit(X_train[["Time"]])

    # 5. Transform features using fitted scalers
    print("\n[5] Transforming features...")
    X_train_scaled = X_train.copy()
    X_train_scaled["Amount"] = amount_scaler.transform(X_train[["Amount"]])
    X_train_scaled["Time"] = time_scaler.transform(X_train[["Time"]])

    X_val_scaled = X_val.copy()
    X_val_scaled["Amount"] = amount_scaler.transform(X_val[["Amount"]])
    X_val_scaled["Time"] = time_scaler.transform(X_val[["Time"]])

    X_test_scaled = X_test.copy()
    X_test_scaled["Amount"] = amount_scaler.transform(X_test[["Amount"]])
    X_test_scaled["Time"] = time_scaler.transform(X_test[["Time"]])

    # 6. Apply SMOTE to training data only (class imbalance handling)
    print("\n[6] Applying SMOTE to training data only...")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"    After SMOTE: Normal={(y_res==0).sum()}, Fraud={(y_res==1).sum()}")

    # 7. Train model
    print("\n[7] Training logistic regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_res, y_res)

    # 8. Evaluate on validation set
    print("\n[8] Evaluating model on validation set...")
    results = evaluate_model(model, X_val_scaled.values, y_val.values, threshold=0.3)

    print(f"\n    Metrics (threshold=0.30):")
    print(f"    - Precision:    {results['Precision']:.4f}")
    print(f"    - Recall:       {results['Recall']:.4f}")
    print(f"    - F1-Score:     {results['F1-Score']:.4f}")
    print(f"    - F2-Score:     {results['F2-Score']:.4f}")
    print(f"    - ROC-AUC:      {results['ROC-AUC']:.4f}")
    print(f"    - PR-AUC:       {results['PR-AUC']:.4f}")
    print(f"    - Brier-Score:  {results['Brier-Score']:.4f}")
    print(f"    - Specificity:  {results['Specificity']:.4f}")

    # 9. Evaluate on untouched test set
    print("\n[9] Evaluating on untouched test set...")
    test_results = evaluate_model(model, X_test_scaled.values, y_test.values, threshold=0.3)
    print(f"    Test ROC-AUC: {test_results['ROC-AUC']:.4f}")
    print(f"    Test PR-AUC:  {test_results['PR-AUC']:.4f}")
    print(f"    Test F2-Score: {test_results['F2-Score']:.4f}")

    print("\n" + "=" * 50)
    print("Pipeline completed successfully!")

    return results


if __name__ == "__main__":
    main()