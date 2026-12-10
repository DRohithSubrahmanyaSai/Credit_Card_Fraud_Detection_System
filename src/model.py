import os
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

# Optional dependencies handling
try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

# -------------------------------------------------
# Logging
# -------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

LOGGER = logging.getLogger(__name__)


# -------------------------------------------------
# Logistic Regression
# -------------------------------------------------

def train_logistic_regression(X_train, y_train):
    LOGGER.info("Training Logistic Regression...")
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)
    LOGGER.info("Logistic Regression completed.")
    return model


# -------------------------------------------------
# Random Forest
# -------------------------------------------------

def train_random_forest(X_train, y_train):
    LOGGER.info("Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    LOGGER.info("Random Forest completed.")
    return model


# -------------------------------------------------
# XGBoost
# -------------------------------------------------

def train_xgboost(X_train, y_train):
    LOGGER.info("Training XGBoost...")
    scale_pos_weight = (
        float((y_train == 0).sum()) / max(1, float((y_train == 1).sum()))
    )
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
        verbosity=0
    )
    model.fit(X_train, y_train)
    LOGGER.info("XGBoost completed.")
    return model


# -------------------------------------------------
# LightGBM (Optional)
# -------------------------------------------------

def train_lightgbm(X_train, y_train):
    if not HAS_LIGHTGBM:
        LOGGER.warning("LightGBM not installed. Skipping.")
        return None
    LOGGER.info("Training LightGBM...")
    model = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    LOGGER.info("LightGBM completed.")
    return model


# -------------------------------------------------
# CatBoost (Optional)
# -------------------------------------------------

def train_catboost(X_train, y_train):
    if not HAS_CATBOOST:
        LOGGER.warning("CatBoost not installed. Skipping.")
        return None
    LOGGER.info("Training CatBoost...")
    model = CatBoostClassifier(
        iterations=100,
        learning_rate=0.05,
        depth=6,
        verbose=False,
        random_state=42
    )
    model.fit(X_train, y_train)
    LOGGER.info("CatBoost completed.")
    return model


# -------------------------------------------------
# Leakage-Safe Cross Validation (In-Fold SMOTE)
# -------------------------------------------------

def cross_validate_model(model, X_train_raw, y_train_raw, n_splits=5, use_smote=True):
    """
    Performs leakage-safe 5-Fold Stratified Cross Validation.
    Resampling is performed INSIDE each training fold via imblearn Pipeline.
    """
    LOGGER.info(f"Performing {n_splits}-Fold Stratified Cross Validation (in-fold resampling={use_smote})...")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    if use_smote:
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', model)
        ])
    else:
        pipeline = model

    scoring = ['roc_auc', 'average_precision']
    scores = cross_validate(pipeline, X_train_raw, y_train_raw, cv=cv, scoring=scoring, n_jobs=-1)

    roc_auc_mean = scores['test_roc_auc'].mean()
    pr_auc_mean = scores['test_average_precision'].mean()

    LOGGER.info(f"Cross Validation | Mean ROC-AUC: {roc_auc_mean:.4f} | Mean PR-AUC: {pr_auc_mean:.4f}")
    return roc_auc_mean, pr_auc_mean


# -------------------------------------------------
# Compare Models
# -------------------------------------------------

def compare_models(results):
    df = pd.DataFrame(results)
    if "PR_AUC" in df.columns:
        df = df.sort_values(by="PR_AUC", ascending=False)
    else:
        df = df.sort_values(by="ROC_AUC", ascending=False)
    return df


# -------------------------------------------------
# Save Comparison Report
# -------------------------------------------------

def save_comparison_report(df):
    os.makedirs("outputs/reports", exist_ok=True)
    path = "outputs/reports/model_comparison.csv"
    df.to_csv(path, index=False)
    LOGGER.info(f"Comparison report saved at {path}")


# -------------------------------------------------
# Best Model Selection
# -------------------------------------------------

def get_best_model(results, metric="PR_AUC"):
    """
    Selects champion model using validation metric (PR-AUC preferred for imbalanced data).
    """
    valid_metric = metric if metric in results[0] else "ROC_AUC"
    best = max(results, key=lambda x: x.get(valid_metric, 0))
    LOGGER.info(f"Best Model selected by {valid_metric}: {best['Model']} ({valid_metric}={best[valid_metric]:.4f})")
    return best


# -------------------------------------------------
# Model Persistence
# -------------------------------------------------

def save_model(model, filepath):
    if model is None:
        return
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    LOGGER.info(f"Model saved at {filepath}")


def load_model(filepath):
    LOGGER.info(f"Loading model from {filepath}")
    return joblib.load(filepath)
