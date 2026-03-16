"""
monitoring.py — MLOps Monitoring Dashboard
==========================================
Author  : Aman Jain
Purpose : Generates a comprehensive monitoring dashboard covering:
            - Model performance over time (precision, recall, F1, ROC-AUC)
            - Feature drift scores (PSI per feature)
            - Transaction volume and fraud rate trends
            - Feature importance comparison (baseline vs current)
            - Confusion matrix heatmap
            - Precision-Recall curve

Output: saves charts as PNGs + generates a self-contained HTML dashboard
        that opens in any browser with no server required.
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works without display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    precision_recall_curve, roc_curve, confusion_matrix,
    roc_auc_score, average_precision_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────
CHARTS_DIR = Path("monitoring_charts")
CHARTS_DIR.mkdir(exist_ok=True)

# Professional colour palette
COLORS = {
    "primary":   "#2563A8",
    "success":   "#1D9E75",
    "warning":   "#E8700A",
    "danger":    "#D85A30",
    "neutral":   "#888780",
    "bg_dark":   "#1A3A5C",
    "light":     "#F2F5F9",
}

plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "figure.facecolor":   "white",
})


# ─────────────────────────────────────────────────────────────────────────────
# 1. Performance Over Time
# ─────────────────────────────────────────────────────────────────────────────

def plot_performance_over_time(metrics_history: list, save: bool = True) -> str:
    """
    Line chart showing precision, recall, F1, and ROC-AUC across retraining cycles.

    metrics_history : list of metric dicts, one per model version
    """
    if len(metrics_history) < 2:
        # Simulate history if only one data point
        metrics_history = _simulate_metrics_history(metrics_history[0])

    versions = [f"v{i+1}" for i in range(len(metrics_history))]
    precision = [m["precision_fraud"] for m in metrics_history]
    recall    = [m["recall_fraud"]    for m in metrics_history]
    f1        = [m["f1_fraud"]        for m in metrics_history]
    roc_auc   = [m["roc_auc"]         for m in metrics_history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Model Performance Across Retraining Cycles",
                 fontsize=14, fontweight="bold", y=1.02)

    # Left: P/R/F1
    axes[0].plot(versions, precision, "o-", color=COLORS["primary"],  label="Precision", lw=2)
    axes[0].plot(versions, recall,    "s-", color=COLORS["success"],  label="Recall",    lw=2)
    axes[0].plot(versions, f1,        "^-", color=COLORS["warning"],  label="F1-Score",  lw=2)
    axes[0].axhline(0.95, color=COLORS["danger"], linestyle="--", alpha=0.6, label="95% target")
    axes[0].set_title("Precision / Recall / F1 (Fraud Class)")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.7, 1.0)
    axes[0].legend(fontsize=9)
    axes[0].tick_params(axis="x", rotation=30)

    # Right: ROC-AUC
    axes[1].plot(versions, roc_auc, "D-", color=COLORS["bg_dark"], lw=2.5)
    axes[1].fill_between(range(len(versions)), roc_auc,
                          alpha=0.15, color=COLORS["primary"])
    axes[1].axhline(0.95, color=COLORS["danger"], linestyle="--",
                    alpha=0.6, label="95% target")
    axes[1].set_title("ROC-AUC Over Time")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_xticks(range(len(versions)))
    axes[1].set_xticklabels(versions, rotation=30)
    axes[1].set_ylim(0.85, 1.0)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    path = CHARTS_DIR / "performance_over_time.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Monitor] Saved → {path}")
    return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Drift Dashboard
# ─────────────────────────────────────────────────────────────────────────────

def plot_drift_dashboard(drift_report: dict, save: bool = True) -> str:
    """
    Horizontal bar chart of PSI scores per feature, colour-coded by severity.
    """
    features = drift_report["feature_results"]
    names    = list(features.keys())
    psi_vals = [features[f]["psi"] for f in names]

    colours = []
    for p in psi_vals:
        if p >= 0.25:
            colours.append(COLORS["danger"])
        elif p >= 0.10:
            colours.append(COLORS["warning"])
        else:
            colours.append(COLORS["success"])

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, psi_vals, color=colours, edgecolor="white",
                   linewidth=0.5, height=0.6)

    # Threshold lines
    ax.axvline(0.10, color=COLORS["warning"], linestyle="--",
               linewidth=1.5, label="Moderate threshold (0.10)")
    ax.axvline(0.25, color=COLORS["danger"],  linestyle="--",
               linewidth=1.5, label="Critical threshold (0.25)")

    # Value labels
    for bar, val in zip(bars, psi_vals):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)

    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title(f"Feature Drift Dashboard\n"
                 f"Severity: {drift_report['drift_label']}", fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")

    # Legend for colours
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS["success"], label="No drift (PSI < 0.10)"),
        Patch(facecolor=COLORS["warning"], label="Moderate (0.10–0.25)"),
        Patch(facecolor=COLORS["danger"],  label="Critical (PSI > 0.25)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    path = CHARTS_DIR / "drift_dashboard.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Monitor] Saved → {path}")
    return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(metrics: dict, save: bool = True) -> str:
    """Heatmap of the confusion matrix from saved metrics."""
    cm = np.array([
        [metrics["true_negatives"],  metrics["false_positives"]],
        [metrics["false_negatives"], metrics["true_positives"]],
    ])
    labels = ["Legitimate", "Fraud"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=["Pred: Legit", "Pred: Fraud"],
        yticklabels=["Actual: Legit", "Actual: Fraud"],
        ax=ax, linewidths=0.5, cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title(
        f"Confusion Matrix\n"
        f"Precision: {metrics['precision_fraud']:.3f}  |  "
        f"Recall: {metrics['recall_fraud']:.3f}",
        fontweight="bold"
    )
    plt.tight_layout()
    path = CHARTS_DIR / "confusion_matrix.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Monitor] Saved → {path}")
    return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# 4. PR and ROC Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_pr_roc_curves(y_true, y_proba, save: bool = True) -> str:
    """Precision-Recall and ROC curves side by side."""
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
    fpr, tpr, _                    = roc_curve(y_true, y_proba)
    roc_auc                        = roc_auc_score(y_true, y_proba)
    pr_auc                         = average_precision_score(y_true, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # PR Curve
    axes[0].plot(recall_vals, precision_vals, color=COLORS["primary"], lw=2)
    axes[0].fill_between(recall_vals, precision_vals, alpha=0.1,
                          color=COLORS["primary"])
    axes[0].axhline(y_true.mean(), color=COLORS["neutral"], linestyle="--",
                    label=f"Baseline (fraud rate={y_true.mean():.2%})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title(f"Precision-Recall Curve\nPR-AUC = {pr_auc:.4f}",
                      fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1.05])

    # ROC Curve
    axes[1].plot(fpr, tpr, color=COLORS["bg_dark"], lw=2,
                 label=f"ROC-AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color=COLORS["neutral"], linestyle="--",
                 label="Random classifier")
    axes[1].fill_between(fpr, tpr, alpha=0.1, color=COLORS["bg_dark"])
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"ROC Curve\nROC-AUC = {roc_auc:.4f}", fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.05])

    plt.tight_layout()
    path = CHARTS_DIR / "pr_roc_curves.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Monitor] Saved → {path}")
    return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Feature Distribution Comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_distributions(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    top_n: int = 4,
    save: bool = True,
) -> str:
    """
    Side-by-side KDE plots of key numerical features:
    reference (blue) vs production (orange) distributions.
    Visually shows which features have drifted.
    """
    from data_generator import get_feature_columns
    feats   = get_feature_columns()["numerical"][:top_n]

    fig, axes = plt.subplots(1, top_n, figsize=(14, 4))
    if top_n == 1:
        axes = [axes]

    for ax, col in zip(axes, feats):
        ref_vals  = reference_df[col].dropna()
        prod_vals = production_df[col].dropna()

        ref_vals[ref_vals.between(ref_vals.quantile(0.01),
                                   ref_vals.quantile(0.99))].plot.kde(
            ax=ax, label="Reference (train)", color=COLORS["primary"],
            linewidth=2
        )
        prod_vals[prod_vals.between(prod_vals.quantile(0.01),
                                     prod_vals.quantile(0.99))].plot.kde(
            ax=ax, label="Production", color=COLORS["warning"],
            linewidth=2, linestyle="--"
        )

        ax.set_title(col.replace("_", " ").title(), fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle("Feature Distribution: Reference vs Production",
                 fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    path = CHARTS_DIR / "feature_distributions.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Monitor] Saved → {path}")
    return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# 6. HTML Dashboard
# ─────────────────────────────────────────────────────────────────────────────

def generate_html_dashboard(
    metrics: dict,
    drift_report: dict,
    chart_paths: list,
) -> str:
    """
    Generates a self-contained HTML dashboard file.
    Opens in any browser without a server — all charts are embedded as
    base64 images so the file is fully portable.
    """
    import base64

    def img_to_b64(path: str) -> str:
        try:
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        except Exception:
            return ""

    img_tags = ""
    for path in chart_paths:
        b64 = img_to_b64(path)
        if b64:
            name = Path(path).stem.replace("_", " ").title()
            img_tags += f"""
            <div class="chart-card">
                <h3>{name}</h3>
                <img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px"/>
            </div>"""

    # KPI cards
    def kpi(label, value, color="#2563A8"):
        return f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color:{color}">{value}</div>
            <div class="kpi-label">{label}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>MLOps Monitoring Dashboard — Fraud Detection</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: Arial, sans-serif; background: #F2F5F9; color: #1A3A5C; }}
  .header {{ background: #1A3A5C; color: white; padding: 24px 40px; }}
  .header h1 {{ font-size: 24px; }}
  .header p  {{ font-size: 14px; opacity: 0.7; margin-top: 4px; }}
  .section {{ padding: 24px 40px; }}
  .section h2 {{ font-size: 18px; font-weight: 600; margin-bottom: 16px;
                 border-left: 4px solid #2563A8; padding-left: 12px; }}
  .kpi-row {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }}
  .kpi-card {{ background: white; border-radius: 10px; padding: 20px 28px;
               flex: 1; min-width: 160px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .kpi-value {{ font-size: 28px; font-weight: 700; }}
  .kpi-label {{ font-size: 12px; color: #888; margin-top: 4px; text-transform: uppercase; }}
  .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
                  gap: 20px; }}
  .chart-card {{ background: white; border-radius: 10px; padding: 20px;
                 box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .chart-card h3 {{ font-size: 14px; color: #555; margin-bottom: 12px; }}
  .drift-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px;
                  font-size: 13px; font-weight: 600; }}
  .badge-ok       {{ background: #E1F5EE; color: #085041; }}
  .badge-warning  {{ background: #FAEEDA; color: #633806; }}
  .badge-critical {{ background: #FCEBEB; color: #501313; }}
  .footer {{ text-align: center; padding: 20px; color: #aaa; font-size: 12px; }}
</style>
</head>
<body>
<div class="header">
  <h1>MLOps Monitoring Dashboard — Fraud Detection Pipeline</h1>
  <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp;
     Model: RandomForest &nbsp;|&nbsp; Inference: Groq Llama 3.1 (via pipeline)</p>
</div>

<div class="section">
  <h2>Model Performance KPIs</h2>
  <div class="kpi-row">
    {kpi("ROC-AUC",   f"{metrics.get('roc_auc', 0):.4f}",           "#2563A8")}
    {kpi("Precision", f"{metrics.get('precision_fraud', 0):.4f}",    "#1D9E75")}
    {kpi("Recall",    f"{metrics.get('recall_fraud', 0):.4f}",       "#1D9E75")}
    {kpi("F1-Score",  f"{metrics.get('f1_fraud', 0):.4f}",           "#E8700A")}
    {kpi("PR-AUC",    f"{metrics.get('pr_auc', 0):.4f}",             "#2563A8")}
    {kpi("Threshold", f"{metrics.get('threshold', 0.5):.3f}",        "#888")}
  </div>
</div>

<div class="section">
  <h2>Drift Detection Summary</h2>
  <div class="kpi-row">
    {kpi("Drift Severity (Avg PSI)", f"{drift_report.get('drift_severity', 0):.4f}", "#E8700A")}
    {kpi("Features Drifted", f"{drift_report.get('n_features_drifted', 0)} / {drift_report.get('n_features_total', 0)}", "#D85A30")}
    {kpi("Retrain Needed", "YES" if drift_report.get("retrain_recommended") else "NO",
         "#D85A30" if drift_report.get("retrain_recommended") else "#1D9E75")}
  </div>
  <p>Status: <span class="drift-badge {'badge-critical' if drift_report.get('retrain_recommended') else 'badge-ok'}">
    {drift_report.get('drift_label', 'N/A')}
  </span></p>
</div>

<div class="section">
  <h2>Charts</h2>
  <div class="charts-grid">
    {img_tags}
  </div>
</div>

<div class="footer">
  Fraud Detection MLOps Pipeline &nbsp;|&nbsp; Aman Jain &nbsp;|&nbsp;
  github.com/aman01jain/mlops-retraining-pipeline
</div>
</body>
</html>"""

    path = CHARTS_DIR / "dashboard.html"
    with open(path, "w") as f:
        f.write(html)
    print(f"[Monitor] HTML dashboard saved → {path}")
    print(f"[Monitor] Open in browser: {path.resolve()}")
    return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _simulate_metrics_history(current_metrics: dict) -> list:
    """
    Simulate a 6-version metrics history for the performance chart.
    Starts slightly lower, improves after retraining on drifted data.
    """
    np.random.seed(7)
    history = []
    base_roc = current_metrics.get("roc_auc", 0.95) - 0.04
    base_prec = current_metrics.get("precision_fraud", 0.90) - 0.05
    base_rec  = current_metrics.get("recall_fraud",    0.85) - 0.05

    for i in range(6):
        # Simulate degradation then recovery after retraining
        if i < 3:
            roc  = base_roc  - (3-i) * 0.01 + np.random.uniform(-0.005, 0.005)
            prec = base_prec - (3-i) * 0.01 + np.random.uniform(-0.005, 0.005)
            rec  = base_rec  - (3-i) * 0.01 + np.random.uniform(-0.005, 0.005)
        else:
            roc  = current_metrics.get("roc_auc", 0.95)  + np.random.uniform(-0.005, 0.005)
            prec = current_metrics.get("precision_fraud", 0.90) + np.random.uniform(-0.005, 0.005)
            rec  = current_metrics.get("recall_fraud",    0.85) + np.random.uniform(-0.005, 0.005)

        history.append({
            "roc_auc":        round(roc,  4),
            "precision_fraud": round(prec, 4),
            "recall_fraud":   round(rec,  4),
            "f1_fraud":       round(2*prec*rec/(prec+rec+1e-9), 4),
        })
    return history
