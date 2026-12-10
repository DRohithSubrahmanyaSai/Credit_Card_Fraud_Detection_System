import os
import sys
import time
import joblib
import pandas as pd

from src.data_loader import load_data, get_features_and_target
from src.eda import generate_eda_report
from src.preprocessing import (
    validate_dataset,
    split_data,
    fit_scalers,
    transform_features,
    apply_smote,
    EXPECTED_COLUMNS
)

from src.model import (
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    train_lightgbm,
    train_catboost,
    cross_validate_model,
    compare_models,
    save_comparison_report,
    get_best_model,
    save_model
)

from src.evaluate import (
    evaluate_model,
    find_optimal_threshold,
    plot_threshold_analysis,
    compare_models as compare_eval_models
)

DATA_PATH = os.path.join("data", "creditcard.csv")
PLOTS_DIR = os.path.join("outputs", "plots")
MODELS_DIR = os.path.join("outputs", "models")
REPORTS_DIR = os.path.join("outputs", "reports")


def main():
    start_time = time.time()

    print("=" * 70)
    print(" FRAUDSENSE AI — LEAK-FREE ML PIPELINE ")
    print("=" * 70)

    # 1. Dataset Verification
    if not os.path.exists(DATA_PATH):
        print(f"\n[ERROR] Dataset not found at '{DATA_PATH}'.")
        print("Please download creditcard.csv from Kaggle and place it in the 'data/' directory.")
        print("Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        sys.exit(1)

    for directory in [PLOTS_DIR, MODELS_DIR, REPORTS_DIR]:
        os.makedirs(directory, exist_ok=True)

    print("\n[Step 1/8] Loading and Validating Dataset...")
    df_raw = load_data(DATA_PATH)
    df = validate_dataset(df_raw, is_training=True)

    print("[Step 2/8] Generating Exploratory Data Analysis (EDA) Report...")
    generate_eda_report(df, PLOTS_DIR)

    # 2. Extract Features and Target
    X_raw, y = get_features_and_target(df)

    # 3. Stratified Train / Validation / Test Split (70% / 15% / 15%)
    print("[Step 3/8] Performing Stratified Train / Validation / Test Split...")
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_data(
        X_raw, y, test_size=0.15, val_size=0.15, random_state=42
    )

    # 4. Fit Preprocessing ONLY on Training Data (Prevent Leakage!)
    print("[Step 4/8] Fitting Feature Scalers on Training Set ONLY...")
    scalers = fit_scalers(X_train_raw)

    # Transform Train, Validation, and Untouched Test sets using fitted scalers
    X_train = transform_features(X_train_raw, scalers)
    X_val = transform_features(X_val_raw, scalers)
    X_test = transform_features(X_test_raw, scalers)

    # 5. Apply Resampling ONLY to Training Set
    print("[Step 5/8] Applying SMOTE Oversampling on Training Set ONLY...")
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # 6. Model Candidates Setup
    print("[Step 6/8] Training Baseline Candidate Models...")
    model_trainers = {
        "Logistic Regression": lambda: train_logistic_regression(X_train_res, y_train_res),
        "Random Forest": lambda: train_random_forest(X_train_res, y_train_res),
        "XGBoost": lambda: train_xgboost(X_train_res, y_train_res),
        "LightGBM": lambda: train_lightgbm(X_train_res, y_train_res),
        "CatBoost": lambda: train_catboost(X_train_res, y_train_res),
    }

    trained_models = {}
    val_results = []
    metadata = {}

    # 7. Model Training, In-Fold Cross Validation, and Threshold Tuning on Validation Data
    print("\n[Step 7/8] Evaluating Models & Tuning Decision Thresholds on Validation Data...\n")

    for name, trainer in model_trainers.items():
        print(f"--- Training & Evaluating: {name} ---")
        model = trainer()

        if model is None:
            continue

        trained_models[name] = model

        # Leakage-safe Cross Validation on original unresampled training data
        roc_auc_cv, pr_auc_cv = cross_validate_model(
            model, X_train, y_train, n_splits=5, use_smote=True
        )

        # Threshold Selection using VALIDATION set ONLY
        opt_threshold = plot_threshold_analysis(model, X_val, y_val, name, PLOTS_DIR)

        # Evaluate on Validation set using optimal threshold
        val_eval = evaluate_model(
            model, X_val, y_val, name, PLOTS_DIR, threshold=opt_threshold, dataset_type="Validation"
        )
        val_eval["CV_ROC_AUC"] = round(roc_auc_cv, 4)
        val_eval["CV_PR_AUC"] = round(pr_auc_cv, 4)
        val_results.append(val_eval)

        # Save individual model artifact
        safe_model_name = name.lower().replace(" ", "_")
        save_model(model, os.path.join(MODELS_DIR, f"{safe_model_name}.pkl"))

        metadata[safe_model_name] = {
            "optimal_threshold": opt_threshold,
            "validation_pr_auc": val_eval["PR-AUC"],
            "validation_f2": val_eval["F2-Score"]
        }

    # Save model comparison summary table
    val_comparison_df = pd.DataFrame(val_results)
    save_comparison_report(val_comparison_df)
    compare_eval_models(val_results, PLOTS_DIR)

    # 8. Select Champion Model based on Validation PR-AUC & Evaluate ONCE on Untouched Test Set
    print("\n[Step 8/8] Champion Model Selection & Untouched Test Set Evaluation...")
    best_info = get_best_model(val_results, metric="PR-AUC")
    best_name = best_info["Model"]
    best_model = trained_models[best_name]
    best_threshold = metadata[best_name.lower().replace(" ", "_")]["optimal_threshold"]

    print(f"\n🏆 CHAMPION MODEL SELECTED: {best_name}")
    print(f"   Validation PR-AUC    : {best_info['PR-AUC']:.4f}")
    print(f"   Optimal Threshold    : {best_threshold:.2f}")

    # Final Untouched Test Set Evaluation (EXACTLY ONCE)
    print("\nEvaluating Champion Model on Untouched Test Set (Final Holdout)...")
    test_eval = evaluate_model(
        best_model, X_test, y_test, best_name, PLOTS_DIR, threshold=best_threshold, dataset_type="Test"
    )

    # Save Champion Model & Metadata Artifacts
    save_model(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    metadata["champion_model"] = {
        "name": best_name,
        "threshold": best_threshold,
        "test_pr_auc": test_eval["PR-AUC"],
        "test_f1": test_eval["F1-Score"],
        "test_f2": test_eval["F2-Score"],
        "feature_order": EXPECTED_COLUMNS
    }
    joblib.dump(metadata, os.path.join(MODELS_DIR, "pipeline_metadata.pkl"))
    print(f"Saved pipeline metadata to {os.path.join(MODELS_DIR, 'pipeline_metadata.pkl')}")

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(" PIPELINE FINISHED SUCCESSFULLY")
    print(f" Total Execution Time : {elapsed:.2f} seconds")
    print("=" * 70)


if __name__ == "__main__":
    main()
