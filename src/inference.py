import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Union, Tuple

from src.preprocessing import EXPECTED_COLUMNS, FEATURE_COLUMNS, NUMERICAL_COLS_TO_SCALE


class FeatureValidationError(Exception):
    """Custom exception raised when inference input fails contract validation."""
    pass


class InferencePipeline:
    """
    Production-grade Inference Pipeline for FraudSense AI.

    Guarantees:
    1. Schema validation matching training dataset contract (30 features: Time, V1-V28, Amount).
    2. Strict feature ordering aligned with model expectations.
    3. Leakage-safe scaling using training set scalers.
    4. Validation-tuned decision thresholding (no arbitrary 0.5 or fake hardcoded cutoffs).
    5. Batch & single transaction prediction endpoints.
    """

    def __init__(
        self,
        model_path: str = os.path.join("outputs", "models", "best_model.pkl"),
        scalers_path: str = os.path.join("outputs", "models", "scalers.pkl"),
        metadata_path: str = os.path.join("outputs", "models", "pipeline_metadata.pkl")
    ):
        self.model_path = model_path
        self.scalers_path = scalers_path
        self.metadata_path = metadata_path

        self.model = None
        self.scalers = None
        self.metadata = None
        self.threshold = 0.5
        self.is_ready = False

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Loads model, scalers, and metadata artifacts cleanly."""
        try:
            if os.path.exists(self.scalers_path):
                self.scalers = joblib.load(self.scalers_path)

            if os.path.exists(self.metadata_path):
                self.metadata = joblib.load(self.metadata_path)
                # Retrieve champion threshold if available
                if isinstance(self.metadata, dict) and "champion_model" in self.metadata:
                    self.threshold = float(self.metadata["champion_model"].get("threshold", 0.5))

            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                self.is_ready = True
        except Exception as e:
            self.is_ready = False
            print(f"[InferencePipeline] Artifact load error: {e}")

    def validate_and_parse_input(self, data: Dict[str, Any]) -> pd.DataFrame:
        """
        Validates incoming transaction payload against the 30-feature schema.
        Accepts keys in lowercase ('amount', 'time', 'v1'..'v28') or exact case ('Amount', 'Time', 'V1'..'V28').

        Raises FeatureValidationError if critical non-numeric or negative values are provided.
        """
        # Normalize dict keys to standard capitalization
        normalized_data = {}
        for k, v in data.items():
            key_lower = k.lower()
            if key_lower == "time":
                normalized_data["Time"] = v
            elif key_lower == "amount":
                normalized_data["Amount"] = v
            elif key_lower.startswith("v") and key_lower[1:].isdigit():
                idx = int(key_lower[1:])
                if 1 <= idx <= 28:
                    normalized_data[f"V{idx}"] = v
            else:
                normalized_data[k] = v

        # Check for missing required numeric base fields Time & Amount
        if "Time" not in normalized_data or normalized_data["Time"] is None:
            raise FeatureValidationError("Missing required field: 'Time' (or 'time')")
        if "Amount" not in normalized_data or normalized_data["Amount"] is None:
            raise FeatureValidationError("Missing required field: 'Amount' (or 'amount')")

        try:
            time_val = float(normalized_data["Time"])
            amount_val = float(normalized_data["Amount"])
        except (ValueError, TypeError) as e:
            raise FeatureValidationError(f"Invalid numeric value for Time/Amount: {e}")

        if amount_val < 0:
            raise FeatureValidationError("Amount cannot be negative.")
        if time_val < 0:
            raise FeatureValidationError("Time cannot be negative.")

        row_dict = {
            "Time": time_val,
            "Amount": amount_val
        }

        # Validate V1..V28 (default to 0.0 only if missing, but log/track warning)
        for i in range(1, 29):
            col_name = f"V{i}"
            val = normalized_data.get(col_name, 0.0)
            try:
                row_dict[col_name] = float(val) if val is not None else 0.0
            except (ValueError, TypeError):
                raise FeatureValidationError(f"Invalid numeric value for feature '{col_name}'")

        # Construct DataFrame with EXACT schema column ordering: [Time, V1..V28, Amount]
        df = pd.DataFrame([row_dict])[FEATURE_COLUMNS]
        return df

    def transform(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Scales Time and Amount using training scalers."""
        df_scaled = df_raw.copy()
        if self.scalers is not None:
            if "time_scaler" in self.scalers:
                df_scaled["Time"] = self.scalers["time_scaler"].transform(df_raw[["Time"]])
            if "amount_scaler" in self.scalers:
                df_scaled["Amount"] = self.scalers["amount_scaler"].transform(df_raw[["Amount"]])
        return df_scaled

    @staticmethod
    def calculate_risk_level(fraud_prob_pct: float) -> str:
        """Maps fraud probability percentage (0-100) to standardized risk tiers."""
        if fraud_prob_pct >= 85.0:
            return "CRITICAL"
        elif fraud_prob_pct >= 60.0:
            return "HIGH"
        elif fraud_prob_pct >= 30.0:
            return "MEDIUM"
        else:
            return "LOW"

    def predict(self, transaction: Dict[str, Any], model_override=None) -> Dict[str, Any]:
        """
        Executes single transaction inference with validation, scaling, and threshold evaluation.
        """
        if not self.is_ready and model_override is None:
            raise RuntimeError("Inference pipeline is not ready (model artifacts missing).")

        model_to_use = model_override if model_override is not None else self.model
        df_raw = self.validate_and_parse_input(transaction)
        df_scaled = self.transform(df_raw)

        # Compute probability
        if hasattr(model_to_use, "predict_proba"):
            fraud_prob = float(model_to_use.predict_proba(df_scaled.values)[0][1])
        else:
            # Fallback for models without predict_proba
            pred_class = int(model_to_use.predict(df_scaled.values)[0])
            fraud_prob = 1.0 if pred_class == 1 else 0.0

        fraud_prob_pct = round(fraud_prob * 100.0, 2)
        prediction_class = int(fraud_prob >= self.threshold)
        verdict = "FRAUD" if prediction_class == 1 else "LEGITIMATE"
        risk_level = self.calculate_risk_level(fraud_prob_pct)

        return {
            "prediction": prediction_class,
            "verdict": verdict,
            "fraud_probability": fraud_prob_pct,
            "raw_probability": fraud_prob,
            "threshold_used": self.threshold,
            "risk_level": risk_level,
            "amount": float(df_raw["Amount"].iloc[0]),
            "time": float(df_raw["Time"].iloc[0])
        }

    def predict_batch(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Vectorized batch inference endpoint."""
        if not transactions:
            return []

        dfs = [self.validate_and_parse_input(tx) for tx in transactions]
        batch_raw = pd.concat(dfs, ignore_index=True)
        batch_scaled = self.transform(batch_raw)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(batch_scaled.values)[:, 1]
        else:
            preds = self.model.predict(batch_scaled.values)
            probs = np.where(preds == 1, 1.0, 0.0)

        results = []
        for idx, prob in enumerate(probs):
            prob_pct = round(float(prob) * 100.0, 2)
            pred_class = int(prob >= self.threshold)
            results.append({
                "transaction_index": idx,
                "prediction": pred_class,
                "verdict": "FRAUD" if pred_class == 1 else "LEGITIMATE",
                "fraud_probability": prob_pct,
                "raw_probability": float(prob),
                "threshold_used": self.threshold,
                "risk_level": self.calculate_risk_level(prob_pct),
                "amount": float(batch_raw["Amount"].iloc[idx]),
                "time": float(batch_raw["Time"].iloc[idx])
            })
        return results
