import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    brier_score_loss,
)

# -------------------------------------------------
# Comprehensive Model Evaluation
# -------------------------------------------------

def evaluate_model(
    model,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    model_name: str,
    output_dir: str,
    threshold: float = 0.5,
    dataset_type: str = "Validation"
) -> dict:
    """
    Evaluates model performance on validation or untouched test data.
    Computes all essential imbalanced classification metrics.
    """
    os.makedirs(output_dir, exist_ok=True)

    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y_eval, y_prob)
    avg_precision = average_precision_score(y_eval, y_prob)
    precision = precision_score(y_eval, y_pred, zero_division=0)
    recall = recall_score(y_eval, y_pred, zero_division=0)
    f1 = f1_score(y_eval, y_pred, zero_division=0)
    f2 = fbeta_score(y_eval, y_pred, beta=2.0, zero_division=0)
    brier = brier_score_loss(y_eval, y_prob)

    cm = confusion_matrix(y_eval, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"  Evaluation Report ({dataset_type}) — {model_name} [Threshold={threshold:.2f}]")
    print(f"{'='*60}")
    print(classification_report(y_eval, y_pred, target_names=["Normal", "Fraud"], digits=4, zero_division=0))
    print(f"  ROC-AUC Score         : {roc_auc:.4f}")
    print(f"  Avg Precision (PR-AUC): {avg_precision:.4f}")
    print(f"  F1-Score / F2-Score   : {f1:.4f} / {f2:.4f}")
    print(f"  Specificity / FPR     : {specificity:.4f} / {fpr:.4f}")
    print(f"  Brier Score           : {brier:.4f}")
    print(f"{'='*60}")

    safe_name = f"{dataset_type.lower()}_{model_name.lower().replace(' ', '_')}"
    plot_confusion_matrix(y_eval, y_pred, model_name, output_dir, safe_name)
    plot_roc_curve(y_eval, y_prob, model_name, output_dir, safe_name)
    plot_precision_recall_curve(y_eval, y_prob, model_name, output_dir, safe_name)

    return {
        "Model": model_name,
        "Dataset": dataset_type,
        "Threshold": round(threshold, 2),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4),
        "F2-Score": round(f2, 4),
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC": round(avg_precision, 4),
        "Specificity": round(specificity, 4),
        "FPR": round(fpr, 4),
        "Brier-Score": round(brier, 4)
    }


# -------------------------------------------------
# Threshold Selection (VALIDATION DATA ONLY)
# -------------------------------------------------

def find_optimal_threshold(model, X_val, y_val, metric="f2") -> float:
    """
    Selects optimal decision threshold using VALIDATION predictions ONLY.
    Prevents test set contamination.
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 100)
    scores = []

    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        if metric == "f2":
            score = fbeta_score(y_val, y_pred_t, beta=2.0, zero_division=0)
        elif metric == "f1":
            score = f1_score(y_val, y_pred_t, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_val, y_pred_t, zero_division=0)
        else:
            score = recall_score(y_val, y_pred_t, zero_division=0)
        scores.append(score)

    best_idx = np.argmax(scores)
    best_threshold = thresholds[best_idx]
    return float(best_threshold)


def plot_threshold_analysis(model, X_val, y_val, model_name: str, output_dir: str):
    """
    Plots threshold analysis curve on validation data.
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.01, 0.99, 200)
    precisions, recalls, f1s, f2s = [], [], [], []

    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_val, y_pred_t, zero_division=0))
        recalls.append(recall_score(y_val, y_pred_t, zero_division=0))
        f1s.append(f1_score(y_val, y_pred_t, zero_division=0))
        f2s.append(fbeta_score(y_val, y_pred_t, beta=2.0, zero_division=0))

    best_idx = np.argmax(f2s)
    best_threshold = thresholds[best_idx]

    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precisions, label="Precision", color="#2196F3", lw=2)
    plt.plot(thresholds, recalls, label="Recall", color="#4CAF50", lw=2)
    plt.plot(thresholds, f1s, label="F1 Score", color="#F44336", lw=2)
    plt.plot(thresholds, f2s, label="F2 Score (Recall-weighted)", color="#9C27B0", lw=2, linestyle="--")
    plt.axvline(best_threshold, color="black", linestyle="--", lw=1.5, label=f"Optimal Validation Threshold = {best_threshold:.2f}")
    plt.xlabel("Decision Threshold", fontsize=12)
    plt.ylabel("Score", fontsize=12)
    plt.title(f"Validation Threshold Analysis — {model_name}", fontsize=13, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")
    plt.savefig(os.path.join(output_dir, f"09_threshold_analysis_{safe_name}.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  Optimal Validation Threshold: {best_threshold:.2f} (Best F2 = {f2s[best_idx]:.4f})")
    return best_threshold


# -------------------------------------------------
# Visualization Helpers
# -------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, model_name: str, output_dir: str, safe_name: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)

    tn, fp, fn, tp = cm.ravel()
    ax.text(
        0.5,
        -0.18,
        f"TN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color="dimgray",
    )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"06_confusion_matrix_{safe_name}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curve(y_true, y_prob, model_name: str, output_dir: str, safe_name: str):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="#E91E63", lw=2.5, label=f"ROC Curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#9E9E9E", lw=1.5, linestyle="--", label="Random Classifier")
    plt.fill_between(fpr, tpr, alpha=0.08, color="#E91E63")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)", fontsize=12)
    plt.ylabel("True Positive Rate (TPR)", fontsize=12)
    plt.title(f"ROC Curve — {model_name}", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"07_roc_curve_{safe_name}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_precision_recall_curve(y_true, y_prob, model_name: str, output_dir: str, safe_name: str):
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    baseline = y_true.sum() / len(y_true)

    plt.figure(figsize=(8, 6))
    plt.plot(recall_vals, precision_vals, color="#3F51B5", lw=2.5, label=f"PR Curve (AP = {ap:.4f})")
    plt.axhline(y=baseline, color="#9E9E9E", linestyle="--", lw=1.5, label=f"Baseline (= {baseline:.4f})")
    plt.fill_between(recall_vals, precision_vals, alpha=0.08, color="#3F51B5")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title(f"Precision-Recall Curve — {model_name}", fontsize=13, fontweight="bold")
    plt.legend(loc="upper right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"08_precision_recall_{safe_name}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def compare_models(results: list, output_dir: str):
    df = pd.DataFrame(results).set_index("Model")
    metrics = ["Precision", "Recall", "F1-Score", "F2-Score", "ROC-AUC", "PR-AUC"]
    available_metrics = [m for m in metrics if m in df.columns]

    print(f"\n{'='*60}")
    print("  Final Model Comparison")
    print(f"{'='*60}")
    print(df[available_metrics].to_string())
    print(f"{'='*60}")

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(available_metrics))
    width = 0.2
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FFC107"]

    for i, (model_name, row) in enumerate(df.iterrows()):
        color = colors[i % len(colors)]
        bars = ax.bar(x + i * width, [row[m] for m in available_metrics], width, label=model_name, color=color, alpha=0.85, edgecolor="black", linewidth=0.6)

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels(available_metrics, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "10_model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    df[available_metrics].to_csv(os.path.join(output_dir, "../reports/model_comparison.csv"))
    print("Model comparison chart and CSV saved.")
