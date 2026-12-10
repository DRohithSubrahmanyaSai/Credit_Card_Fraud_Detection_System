import os
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from imblearn.over_sampling import SMOTE

# -------------------------------------------------
# Logging Configuration
# -------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

LOGGER = logging.getLogger(__name__)

# -------------------------------------------------
# Directory for saved preprocessing objects
# -------------------------------------------------

MODEL_DIR = "outputs/models"
os.makedirs(MODEL_DIR, exist_ok=True)

SCALER_PATH = os.path.join(MODEL_DIR, "scalers.pkl")

EXPECTED_V_FEATURES = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time"] + EXPECTED_V_FEATURES + ["Amount"]

# Feature columns for DataFrame construction
FEATURE_COLUMNS = EXPECTED_COLUMNS
NUMERICAL_COLS_TO_SCALE = ["Time", "Amount"]  # Only these need standardization (V features are PCA-transformed)


# -------------------------------------------------
# Dataset Contract & Validation
# -------------------------------------------------

def validate_dataset(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """
    Validates dataset contract, feature order, data types, missing/infinite values.
    Returns cleaned copy of DataFrame. For training: includes Class column.
    For inference: returns only feature columns.
    """
    df = df.copy()

    # Check required feature columns
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required feature column: {col}")

    # Define allowed columns based on mode
    allowed_cols = list(EXPECTED_COLUMNS)
    if is_training:
        allowed_cols.append("Class")

    # Check for extra columns outside allowed set
    extra_cols = set(df.columns) - set(allowed_cols)
    if extra_cols:
        raise ValueError(f"Unexpected columns found: {extra_cols}. Dataset must contain only expected columns: {allowed_cols}")

    # Keep only allowed columns in order
    df = df[allowed_cols].copy()

    if is_training:
        if "Class" not in df.columns:
            raise ValueError("Training dataset must contain 'Class' target column.")

        # Log class distribution
        class_counts = df["Class"].value_counts().to_dict()
        LOGGER.info(f"Dataset target distribution: {class_counts}")

    # Check for NaNs or Infinite values
    if df[EXPECTED_COLUMNS].isnull().sum().sum() > 0:
        LOGGER.warning("Dataset contains NaN values. Filling missing values with median.")
        df[EXPECTED_COLUMNS] = df[EXPECTED_COLUMNS].fillna(df[EXPECTED_COLUMNS].median())

    if np.isinf(df[EXPECTED_COLUMNS].values).any():
        raise ValueError("Dataset contains infinite values.")

    # Deduplicate training data
    if is_training:
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            LOGGER.info(f"Removing {duplicates} duplicate rows from training dataset.")
            df = df.drop_duplicates().reset_index(drop=True)

    LOGGER.info("Dataset contract validation successful.")
    return df


# -------------------------------------------------
# Leakage-Safe Feature Scaling
# -------------------------------------------------

def fit_scalers(X_train: pd.DataFrame) -> dict:
    """
    Fits StandardScaler ONLY on training data for Amount and Time.
    Saves scalers to outputs/models/scalers.pkl.
    """
    amount_scaler = StandardScaler()
    time_scaler = StandardScaler()

    amount_scaler.fit(X_train[["Amount"]])
    time_scaler.fit(X_train[["Time"]])

    scalers = {
        "amount_scaler": amount_scaler,
        "time_scaler": time_scaler
    }

    joblib.dump(scalers, SCALER_PATH)
    LOGGER.info(f"Fitted scalers saved to {SCALER_PATH}")
    return scalers


def transform_features(X: pd.DataFrame, scalers: dict = None) -> pd.DataFrame:
    """Transforms Amount and Time using fitted scalers (prevents data leakage)."""
    if scalers is None:
        scalers = load_scaler()
    X_scaled = X.copy()
    X_scaled["Amount"] = scalers["amount_scaler"].transform(X[["Amount"]])
    X_scaled["Time"] = scalers["time_scaler"].transform(X[["Time"]])
    return X_scaled[EXPECTED_COLUMNS]  # Ensure correct column order: Time, V1..V28, Amount


# -------------------------------------------------
# Stratified Train/Validation/Test Split
# -------------------------------------------------

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
):
    """
    Splits dataset into Train (70%), Validation (15%), and Untouched Test (15%) sets.
    Uses stratified splitting to preserve fraud ratio across splits.
    """
    LOGGER.info(f"Splitting data into Train/Validation/Test (test={test_size}, val={val_size})...")

    # First split off the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Calculate remaining validation proportion relative to X_temp
    relative_val_size = val_size / (1.0 - test_size)

    # Second split: Train vs Validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, random_state=random_state, stratify=y_temp
    )

    LOGGER.info(
        f"Splits completed | Train: {len(X_train)} (Fraud: {(y_train==1).sum()}), "
        f"Val: {len(X_val)} (Fraud: {(y_val==1).sum()}), "
        f"Test: {len(X_test)} (Fraud: {(y_test==1).sum()})"
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# -------------------------------------------------
# Resampling (Training Set ONLY)
# -------------------------------------------------

def apply_smote(X_train, y_train, random_state: int = 42):
    """Applies SMOTE oversampling exclusively to training set observations."""
    LOGGER.info("Applying SMOTE oversampling on training data only...")
    smote = SMOTE(random_state=random_state, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    LOGGER.info(f"SMOTE Completed | Normal={(y_res==0).sum()} Fraud={(y_res==1).sum()}")
    return X_res, y_res


# -------------------------------------------------
# Load Saved Scaler
# -------------------------------------------------

def load_scaler() -> dict:
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler file not found at {SCALER_PATH}. Run training pipeline first."
        )

    LOGGER.info("Loading saved scalers...")
    return joblib.load(SCALER_PATH)
