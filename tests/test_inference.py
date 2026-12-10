"""Unit tests for src/inference.py leak-free inference pipeline."""
import pytest
import pandas as pd
import numpy as np
import os
import joblib

from src.inference import InferencePipeline, FeatureValidationError
from src.preprocessing import EXPECTED_COLUMNS, FEATURE_COLUMNS


@pytest.fixture
def trained_pipeline(tmp_path):
    """Creates a minimal trained model-scaler-threshold bundle for testing."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    # Train a minimal model
    np.random.seed(42)
    X = np.random.randn(50, 30)
    y = np.random.choice([0, 1], size=50, p=[0.9, 0.1])

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # Fit scalers
    df = pd.DataFrame(X, columns=FEATURE_COLUMNS)
    amount_scaler = StandardScaler()
    time_scaler = StandardScaler()
    amount_scaler.fit(df[["Amount"]].values.astype(float))
    time_scaler.fit(df[["Time"]].values.astype(float))

    # Store artifacts
    model_path = tmp_path / "best_model.pkl"
    scalers_path = tmp_path / "scalers.pkl"
    metadata_path = tmp_path / "pipeline_metadata.pkl"

    joblib.dump(model, model_path)
    joblib.dump({"amount_scaler": amount_scaler, "time_scaler": time_scaler}, scalers_path)
    joblib.dump({
        "champion_model": {"name": "Logistic Regression", "threshold": 0.45}
    }, metadata_path)

    return {
        "model_path": str(model_path),
        "scalers_path": str(scalers_path),
        "metadata_path": str(metadata_path)
    }


def test_inference_pipeline_loads_artifacts(trained_pipeline):
    """Pipeline successfully loads model, scalers, and metadata."""
    pipeline = InferencePipeline(
        model_path=trained_pipeline["model_path"],
        scalers_path=trained_pipeline["scalers_path"],
        metadata_path=trained_pipeline["metadata_path"]
    )

    assert pipeline.is_ready is True
    assert pipeline.model is not None
    assert pipeline.scalers is not None
    assert pipeline.threshold is not None


def test_validate_input_rejects_missing_features(trained_pipeline):
    """Input validation raises for missing required features."""
    pipeline = InferencePipeline(
        model_path=trained_pipeline["model_path"],
        scalers_path=trained_pipeline["scalers_path"],
        metadata_path=trained_pipeline["metadata_path"]
    )

    with pytest.raises(FeatureValidationError):
        pipeline.validate_and_parse_input({"amount": 100})


def test_validate_input_accepts_lowercase_keys(trained_pipeline):
    """Input validation accepts lowercase field names."""
    pipeline = InferencePipeline(
        model_path=trained_pipeline["model_path"],
        scalers_path=trained_pipeline["scalers_path"],
        metadata_path=trained_pipeline["metadata_path"]
    )

    df = pipeline.validate_and_parse_input({"amount": 100, "time": 3600})
    assert "Time" in df.columns
    assert "Amount" in df.columns


def test_predict_returns_structured_response(trained_pipeline):
    """Predict returns all expected keys."""
    pipeline = InferencePipeline(
        model_path=trained_pipeline["model_path"],
        scalers_path=trained_pipeline["scalers_path"],
        metadata_path=trained_pipeline["metadata_path"]
    )

    payload = {"amount": 2500, "time": 7200}
    for i in range(1, 29):
        payload[f"v{i}"] = 0.1

    result = pipeline.predict(payload)

    expected_keys = ["prediction", "verdict", "fraud_probability", "threshold_used", "risk_level"]
    for key in expected_keys:
        assert key in result


def test_predict_batch_returns_multiple_results(trained_pipeline):
    """Batch prediction returns a list with correct length."""
    pipeline = InferencePipeline(
        model_path=trained_pipeline["model_path"],
        scalers_path=trained_pipeline["scalers_path"],
        metadata_path=trained_pipeline["metadata_path"]
    )

    transactions = [
        {"amount": 100, "time": 100},
        {"amount": 50000, "time": 86400}
    ]

    for i, tx in enumerate(transactions):
        for j in range(1, 29):
            tx[f"v{j}"] = 0.0

    results = pipeline.predict_batch(transactions)
    assert len(results) == 2


def test_risk_level_calculation(trained_pipeline):
    """Risk level thresholds map correctly to probability ranges."""
    pipeline = InferencePipeline(
        model_path=trained_pipeline["model_path"],
        scalers_path=trained_pipeline["scalers_path"],
        metadata_path=trained_pipeline["metadata_path"]
    )

    assert pipeline.calculate_risk_level(95) == "CRITICAL"
    assert pipeline.calculate_risk_level(75) == "HIGH"
    assert pipeline.calculate_risk_level(50) == "MEDIUM"
    assert pipeline.calculate_risk_level(25) == "LOW"