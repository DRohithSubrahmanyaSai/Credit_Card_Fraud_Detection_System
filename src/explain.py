import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from src.preprocessing import FEATURE_COLUMNS


class FraudExplainer:
    """
    Genuine Explainable AI module using SHAP (SHapley Additive exPlanations).
    Calculates feature contributions for tabular features (Time, V1..V28, Amount)
    without fabricating fake mappings to unmodeled domain concepts.
    """

    def __init__(self, model_path: str = os.path.join("outputs", "models", "best_model.pkl")):
        self.model_path = model_path
        self.model = None
        self.explainer = None
        self._initialize_explainer()

    def _initialize_explainer(self):
        """Initializes model and SHAP explainer cleanly."""
        if not os.path.exists(self.model_path):
            return

        try:
            self.model = joblib.load(self.model_path)
            if HAS_SHAP and self.model is not None:
                # Tree-based models (RandomForest, XGBoost, LightGBM, CatBoost)
                if hasattr(self.model, "tree_explanation_") or type(self.model).__name__ in [
                    "RandomForestClassifier", "XGBClassifier", "LGBMClassifier", "CatBoostClassifier"
                ]:
                    self.explainer = shap.TreeExplainer(self.model)
                else:
                    # Linear models or general kernel fallback
                    self.explainer = shap.Explainer(self.model.predict_proba, np.zeros((1, 30)))
        except Exception as e:
            print(f"[FraudExplainer] Warning: Could not initialize SHAP explainer: {e}")

    def explain_transaction(
        self,
        df_scaled: pd.DataFrame,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Calculates exact SHAP contributions for a single scaled transaction.

        Returns:
            Dict with:
            - top_positive_contributions: Features driving risk UP
            - top_negative_contributions: Features driving risk DOWN
            - summary: Human-readable explanation grounded strictly in statistical features.
        """
        if not HAS_SHAP or self.explainer is None:
            return self._heuristic_explanation(df_scaled, top_k)

        try:
            shap_values = self.explainer(df_scaled.values)

            # Handle binary classification SHAP shapes (values can be shape (1, 30, 2) or (1, 30))
            if len(shap_values.values.shape) == 3:
                # Select positive class (index 1)
                vals = shap_values.values[0, :, 1]
            elif len(shap_values.values.shape) == 2:
                vals = shap_values.values[0, :]
            else:
                vals = shap_values.values.ravel()

            feature_contributions = []
            for name, val in zip(FEATURE_COLUMNS, vals):
                feature_contributions.append({
                    "feature": name,
                    "shap_value": round(float(val), 4),
                    "impact": "INCREASES_RISK" if val > 0 else "REDUCES_RISK"
                })

            # Sort by absolute SHAP magnitude
            feature_contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

            positive_drivers = [f for f in feature_contributions if f["shap_value"] > 0][:top_k]
            negative_drivers = [f for f in feature_contributions if f["shap_value"] < 0][:top_k]

            pos_names = [f["feature"] for f in positive_drivers]
            neg_names = [f["feature"] for f in negative_drivers]

            summary_text = (
                f"Top risk-increasing features for this transaction: {', '.join(pos_names) if pos_names else 'None'}. "
                f"Top risk-mitigating features: {', '.join(neg_names) if neg_names else 'None'}. "
                f"(Note: V1-V28 are anonymized principal components from PCA)."
            )

            return {
                "explanation_method": "SHAP (SHapley Additive exPlanations)",
                "top_positive_contributions": positive_drivers,
                "top_negative_contributions": negative_drivers,
                "all_contributions": feature_contributions[:top_k * 2],
                "explanation_summary": summary_text
            }

        except Exception as e:
            print(f"[FraudExplainer] SHAP computation error: {e}")
            return self._heuristic_explanation(df_scaled, top_k)

    def _heuristic_explanation(self, df_scaled: pd.DataFrame, top_k: int = 5) -> Dict[str, Any]:
        """Fallback feature importance calculation based on feature deviation from zero."""
        values = df_scaled.values.ravel()
        abs_deviations = np.abs(values)
        top_indices = np.argsort(abs_deviations)[::-1][:top_k]

        contributions = []
        for idx in top_indices:
            feat_name = FEATURE_COLUMNS[idx]
            val = float(values[idx])
            contributions.append({
                "feature": feat_name,
                "feature_value": round(val, 4),
                "impact": "DEVIATION_ALERT" if abs(val) > 2.0 else "NORMAL"
            })

        return {
            "explanation_method": "Feature Deviation Heuristic (SHAP fallback)",
            "top_contributions": contributions,
            "explanation_summary": "Explanation computed via feature standardized deviation due to SHAP engine unavailability."
        }
