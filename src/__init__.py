"""
FraudSense AI Core Package.

Public API:
- validate_dataset: Contract validation for input DataFrame
- split_data: Stratified three-way train/val/test split
- fit_scalers: Leakage-safe feature scaler fitting (Amount, Time)
- transform_features: Apply fitted scalers
- apply_smote: Training-only oversampling
- cross_validate_model: Leakage-safe cross-validation with SMOTE within folds
- find_optimal_threshold: Validation-only threshold optimization
- evaluate_model: Full metric suite (PR-AUC, F2, Brier, Specificity)
- InferencePipeline: Production-grade leak-free inference engine
- FraudExplainer: SHAP-based feature attribution
"""

from src.preprocessing import (
    validate_dataset,
    split_data,
    fit_scalers,
    transform_features,
    apply_smote,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS
)

from src.inference import InferencePipeline, FeatureValidationError

from src.evaluate import (
    find_optimal_threshold,
    evaluate_model
)

__all__ = [
    "validate_dataset",
    "split_data",
    "fit_scalers",
    "transform_features",
    "apply_smote",
    "cross_validate_model",
    "find_optimal_threshold",
    "evaluate_model",
    "InferencePipeline",
    "FeatureValidationError",
    "EXPECTED_COLUMNS",
    "FEATURE_COLUMNS"
]