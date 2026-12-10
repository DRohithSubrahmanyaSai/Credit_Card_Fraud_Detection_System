import os
from typing import Dict, Any, Optional

try:
    import mlflow
    import mlflow.sklearn
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False


def log_experiment_run(
    experiment_name: str,
    run_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    model: Optional[Any] = None,
    artifacts: Optional[Dict[str, str]] = None
) -> Optional[str]:
    """
    Logs parameters, metrics, model artifacts, and evaluation reports to MLflow.
    """
    if not HAS_MLFLOW:
        print("[Tracking] MLflow not installed. Skipping MLflow logging.")
        return None

    try:
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            # Log hyperparameters
            for k, v in params.items():
                mlflow.log_param(k, v)

            # Log evaluation metrics
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))

            # Log model artifact if provided
            if model is not None:
                mlflow.sklearn.log_model(model, artifact_path="model")

            # Log any file artifacts
            if artifacts:
                for art_name, art_path in artifacts.items():
                    if os.path.exists(art_path):
                        mlflow.log_artifact(art_path, artifact_path=art_name)

            print(f"[Tracking] MLflow run '{run_name}' logged successfully. Run ID: {run.info.run_id}")
            return run.info.run_id
    except Exception as e:
        print(f"[Tracking] Warning: MLflow logging failed: {e}")
        return None
