import os
import pandas as pd
from typing import Dict, Any, Optional

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset, ClassificationPreset
    HAS_EVIDENTLY = True
except ImportError:
    HAS_EVIDENTLY = False


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_path: str = os.path.join("outputs", "reports", "data_drift_report.html")
) -> bool:
    """
    Generates an HTML data drift report using Evidently AI.
    Compares reference baseline distribution against current inference batch.

    Returns True if report was generated successfully, False otherwise.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if not HAS_EVIDENTLY:
        print("[Monitoring] Evidently AI library not installed. Generating simplified summary report.")
        return _generate_fallback_report(reference_df, current_df, output_path)

    try:
        report = Report(metrics=[
            DataDriftPreset(),
            TargetDriftPreset()
        ])
        report.run(reference_data=reference_df, current_data=current_df)
        report.save_html(output_path)
        print(f"[Monitoring] Data drift report saved to {output_path}")
        return True
    except Exception as e:
        print(f"[Monitoring] Failed to generate Evidently report: {e}")
        return _generate_fallback_report(reference_df, current_df, output_path)


def _generate_fallback_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_path: str
) -> bool:
    """Fallback HTML drift summary when Evidently engine is unavailable."""
    try:
        ref_cols = set(reference_df.columns)
        curr_cols = set(current_df.columns)

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>FraudSense AI - Data Drift Summary</title>
            <style>
                body {{ font-family: sans-serif; margin: 20px; background: #0f172a; color: #f8fafc; }}
                h1 {{ color: #38bdf8; }}
                .card {{ background: #1e293b; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
            </style>
        </head>
        <body>
            <h1>FraudSense AI - Data Drift Summary Report</h1>
            <div class="card">
                <h3>Dataset Dimensions</h3>
                <p>Reference Sample Rows: {len(reference_df)}</p>
                <p>Current Sample Rows: {len(current_df)}</p>
                <p>Schema Match: {ref_cols == curr_cols}</p>
            </div>
        </body>
        </html>
        """
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return True
    except Exception as e:
        print(f"[Monitoring] Fallback report failed: {e}")
        return False
