import os
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify

from src.inference import InferencePipeline, FeatureValidationError
from src.explain import FraudExplainer

app = Flask(__name__)

# ==========================================================
# Global Inference Engine & Explainer
# ==========================================================
inference_pipeline = InferencePipeline()
fraud_explainer = FraudExplainer()


# ==========================================================
# Health & Readiness Endpoints
# ==========================================================

@app.route("/health", methods=["GET"])
def health():
    """Liveness probe."""
    return jsonify({
        "status": "ok",
        "service": "FraudSense AI API",
        "timestamp": datetime.utcnow().isoformat()
    }), 200


@app.route("/ready", methods=["GET"])
def ready():
    """Readiness probe checking model artifacts availability."""
    ready_state = inference_pipeline.is_ready
    status_code = 200 if ready_state else 503
    return jsonify({
        "ready": ready_state,
        "model_loaded": inference_pipeline.model is not None,
        "scalers_loaded": inference_pipeline.scalers is not None,
        "threshold": inference_pipeline.threshold,
        "timestamp": datetime.utcnow().isoformat()
    }), status_code


@app.route("/model_status", methods=["GET"])
def model_status():
    """Detailed model metadata and operational status."""
    return jsonify({
        "ready": inference_pipeline.is_ready,
        "model_name": type(inference_pipeline.model).__name__ if inference_pipeline.model else None,
        "threshold": inference_pipeline.threshold,
        "scalers_present": list(inference_pipeline.scalers.keys()) if inference_pipeline.scalers else [],
        "metadata": inference_pipeline.metadata if inference_pipeline.metadata else "No metadata file found",
        "shap_available": fraud_explainer.explainer is not None
    }), 200


# ==========================================================
# Frontend Dashboard View
# ==========================================================

@app.route("/")
def index():
    return render_template("index.html")


# ==========================================================
# Inference Endpoints
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():
    """
    Primary endpoint for single transaction prediction.
    Returns clear verdict with fraud/safety percentages and reasons.
    """
    if not inference_pipeline.is_ready:
        return jsonify({
            "success": False,
            "error": "Model or scaler artifacts are not loaded. Run pipeline training first."
        }), 503

    payload = request.get_json(silent=True)
    if not payload or not isinstance(payload, dict):
        return jsonify({
            "success": False,
            "error": "Invalid JSON body provided."
        }), 400

    try:
        prediction_result = inference_pipeline.predict(payload)

        fraud_pct = prediction_result["fraud_probability"]
        safe_pct = round(100.0 - fraud_pct, 2)

        # Build reasons array
        reasons = build_reasons(prediction_result, payload)

        return jsonify({
            "success": True,
            "verdict": "Transaction is SAFE" if prediction_result["prediction"] == 0 else "Transaction is NOT SAFE",
            "final_verdict": prediction_result["verdict"],
            "risk_level": prediction_result["risk_level"],
            "confidence": prediction_result["fraud_probability"],
            "fraud_probability": fraud_pct,
            "safety_probability": safe_pct,
            "threshold_used": prediction_result["threshold_used"],
            "amount": prediction_result["amount"],
            "time": prediction_result["time"],
            "reasons": reasons,
            "models": {
                "champion_model": {
                    "prediction": prediction_result["prediction"],
                    "fraud_probability": prediction_result["fraud_probability"],
                    "verdict": prediction_result["verdict"]
                }
            }
        }), 200

    except FeatureValidationError as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Internal inference error: {str(e)}"
        }), 500


def build_reasons(result, payload):
    """Build plain-language reasons for the prediction based on actual model features."""
    reasons = []
    is_fraud = result["prediction"] == 1
    fraud_prob = result["fraud_probability"]
    amount = result.get("amount", 0)
    time_val = result.get("time", 0)

    # Extract PCA feature values (V1-V28)
    pca_values = {}
    for i in range(1, 29):
        key = f"V{i}"
        # Try uppercase first, then lowercase for backwards compatibility
        pca_values[key] = payload.get(key, payload.get(key.lower(), 0.0))

    if is_fraud:
        reasons.append(f"Fraud probability {fraud_prob:.1f}% exceeds safety threshold")

        # Amount-based reasons
        if amount > 100000:
            reasons.append(f"Very large transaction amount (₹{amount:,.0f}) - significant deviation from normal patterns")
        elif amount > 50000:
            reasons.append(f"Large transaction amount (₹{amount:,.0f}) - unusual spending level")

        # Time-based reasons
        if time_val > 86400:
            reasons.append("Transaction occurs after extended period of inactivity - potential account takeover")

        # PCA-based fraud indicators (negative values in certain V features indicate fraud)
        fraud_indicators = []

        # V14 is the strongest fraud indicator (negative = fraud)
        v14 = pca_values.get("V14", 0)
        if v14 < -4:
            fraud_indicators.append("strong fraud signature")
        elif v14 < -2:
            fraud_indicators.append("elevated fraud risk")

        # V17 is critical for fraud correlation
        v17 = pca_values.get("V17", 0)
        if v17 < -4:
            fraud_indicators.append("fraud profile detected")

        # V4 positive values indicate fraud
        v4 = pca_values.get("V4", 0)
        if v4 > 3:
            fraud_indicators.append("high-risk transaction pattern")

        # V11 positive values indicate fraud
        v11 = pca_values.get("V11", 0)
        if v11 > 3:
            fraud_indicators.append("fraud correlation detected")

        # V10 negative indicates fraud
        v10 = pca_values.get("V10", 0)
        if v10 < -3:
            fraud_indicators.append("fraudulent behavior pattern")

        # V12 negative indicates session anomaly
        v12 = pca_values.get("V12", 0)
        if v12 < -2:
            fraud_indicators.append("session anomaly detected")

        if fraud_indicators:
            reasons.append("; ".join(fraud_indicators))

    else:
        reasons.append(f"Low fraud probability ({fraud_prob:.1f}%) indicates normal transaction pattern")

        # Safety reasons
        if amount <= 100:
            reasons.append(f"Small transaction amount (₹{amount:,.0f}) typical of routine daily spending")
        elif amount <= 1000:
            reasons.append(f"Moderate transaction amount (₹{amount:,.0f}) consistent with normal spending")

        # PCA-based safety indicators (near-zero V values = normal)
        safety_factors = []

        # Check that fraud indicators are near zero
        if abs(pca_values.get("V14", 0)) < 1:
            safety_factors.append("no strong fraud signature")
        if abs(pca_values.get("V17", 0)) < 1:
            safety_factors.append("no fraud profile indicators")
        if abs(pca_values.get("V4", 0)) < 0.5:
            safety_factors.append("standard risk profile")

        if amount > 0 and time_val >= 0:
            safety_factors.append("transaction parameters within expected ranges")

        if safety_factors:
            reasons.append(", ".join(safety_factors))

    # Add generic but helpful reason
    if len(reasons) == 1:
        reasons.append("Transaction features align with historical legitimate patterns")

    return reasons


@app.route("/api/v1/predict", methods=["POST"])
def api_v1_predict():
    """REST v1 single transaction inference endpoint."""
    return predict()


@app.route("/api/v1/predict/batch", methods=["POST"])
def api_v1_predict_batch():
    """REST v1 batch transaction inference endpoint."""
    if not inference_pipeline.is_ready:
        return jsonify({
            "success": False,
            "error": "Model artifacts not ready."
        }), 503

    payload = request.get_json(silent=True)
    if not payload or not isinstance(payload, dict) or "transactions" not in payload:
        return jsonify({
            "success": False,
            "error": "Request body must be a JSON object with a 'transactions' array."
        }), 400

    transactions = payload["transactions"]
    if not isinstance(transactions, list):
        return jsonify({
            "success": False,
            "error": "'transactions' must be a list of transaction objects."
        }), 400

    if len(transactions) == 0:
        return jsonify({
            "success": True,
            "count": 0,
            "results": []
        }), 200

    try:
        results = inference_pipeline.predict_batch(transactions)
        return jsonify({
            "success": True,
            "count": len(results),
            "results": results
        }), 200
    except FeatureValidationError as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Batch inference error: {str(e)}"
        }), 500


@app.route("/api/v1/explain", methods=["POST"])
def api_v1_explain():
    """
    Calculates genuine SHAP-based feature importance contributions for a transaction.
    """
    if not inference_pipeline.is_ready:
        return jsonify({
            "success": False,
            "error": "Model artifacts not ready."
        }), 503

    payload = request.get_json(silent=True)
    if not payload or not isinstance(payload, dict):
        return jsonify({
            "success": False,
            "error": "Invalid JSON body provided."
        }), 400

    try:
        df_raw = inference_pipeline.validate_and_parse_input(payload)
        df_scaled = inference_pipeline.transform(df_raw)
        explanation = fraud_explainer.explain_transaction(df_scaled, top_k=5)

        return jsonify({
            "success": True,
            "explanation": explanation
        }), 200

    except FeatureValidationError as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Explanation calculation error: {str(e)}"
        }), 500


# ==========================================================
# Application Entrypoint
# ==========================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
