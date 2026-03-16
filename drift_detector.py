"""
drift_detector.py — Statistical Data Drift Detection
=====================================================
Author  : Aman Jain
Purpose : Detects when production data has drifted significantly from the
          training distribution, triggering automated model retraining.

Two types of drift detected:
  1. Covariate shift  — input feature distributions change
                        (e.g. avg transaction amount increases after Christmas)
  2. Concept drift    — relationship between features and target changes
                        (e.g. new fraud pattern emerges; model accuracy drops)

Statistical tests used:
  Kolmogorov-Smirnov (KS) test  — continuous numerical features
    H0: both samples drawn from same distribution
    Reject H0 (drift detected) if p-value < significance threshold

  Chi-squared test              — categorical features
    H0: observed category proportions match reference proportions
    Reject H0 (drift detected) if p-value < significance threshold

  Population Stability Index (PSI) — composite drift magnitude score
    PSI < 0.10  : no significant drift
    PSI 0.10-0.25: moderate drift — monitor closely
    PSI > 0.25  : significant drift — retrain recommended

Why PSI in addition to KS/Chi2?
  KS and Chi2 are hypothesis tests — they give binary pass/fail.
  PSI gives a continuous magnitude score that lets you track drift
  over time and set graduated alert thresholds.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats
from typing import Optional

from data_generator import get_feature_columns

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
DRIFT_RESULTS_DIR = Path("drift_reports")
DRIFT_RESULTS_DIR.mkdir(exist_ok=True)

ALPHA             = 0.05     # significance level for hypothesis tests
PSI_THRESHOLD     = 0.10     # PSI above this → flag as drifted
PSI_CRITICAL      = 0.25     # PSI above this → critical drift → retrain NOW
N_BINS_PSI        = 10       # number of bins for PSI calculation


# ─────────────────────────────────────────────────────────────────────────────
# 1. Main Drift Detection Function
# ─────────────────────────────────────────────────────────────────────────────

def detect_drift(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    significance: float = ALPHA,
    psi_threshold: float = PSI_THRESHOLD,
    save_report: bool = True,
) -> dict:
    """
    Compare production data distribution against training reference data.

    Parameters
    ----------
    reference_df  : training data (baseline distribution)
    production_df : recent production data to check for drift
    significance  : p-value threshold for KS/Chi2 tests
    psi_threshold : PSI threshold to flag a feature as drifted
    save_report   : whether to save a JSON drift report to disk

    Returns
    -------
    dict with keys:
      overall_drift_detected : bool — True if any feature has significant drift
      retrain_recommended    : bool — True if PSI > PSI_CRITICAL on any feature
      drift_severity         : float — weighted average PSI across all features
      feature_results        : per-feature test results
      summary                : human-readable summary
    """
    feats = get_feature_columns()
    results = {}

    print("\n" + "═" * 60)
    print("  DATA DRIFT DETECTION REPORT")
    print(f"  Reference: {len(reference_df):,} samples | "
          f"Production: {len(production_df):,} samples")
    print("═" * 60)

    # ── Numerical features: KS test + PSI ────────────────────────────────
    print("\n── Numerical Features (KS Test + PSI) ──")
    for col in feats["numerical"]:
        ref_vals  = reference_df[col].dropna().values
        prod_vals = production_df[col].dropna().values

        ks_stat, ks_pval = stats.ks_2samp(ref_vals, prod_vals)
        psi_score        = calculate_psi(ref_vals, prod_vals)

        drifted  = (ks_pval < significance) or (psi_score > psi_threshold)
        critical = psi_score > PSI_CRITICAL

        results[col] = {
            "type":      "numerical",
            "test":      "ks_2samp",
            "statistic": round(ks_stat,   4),
            "p_value":   round(ks_pval,   4),
            "psi":       round(psi_score, 4),
            "drifted":   drifted,
            "critical":  critical,
            "ref_mean":  round(float(ref_vals.mean()),  2),
            "prod_mean": round(float(prod_vals.mean()), 2),
            "mean_shift_%": round((prod_vals.mean() - ref_vals.mean())
                                  / (ref_vals.mean() + 1e-9) * 100, 1),
        }

        status = "🔴 CRITICAL" if critical else ("🟡 DRIFT" if drifted else "🟢 OK")
        print(f"  {col:<30} PSI={psi_score:.3f}  KS_p={ks_pval:.4f}  {status}")

    # ── Categorical features: Chi-squared test + PSI ─────────────────────
    print("\n── Categorical Features (Chi-Squared Test) ──")
    for col in feats["categorical"]:
        ref_counts  = reference_df[col].value_counts(normalize=True)
        prod_counts = production_df[col].value_counts(normalize=True)

        # Align categories — some may be missing in production
        all_cats   = list(set(ref_counts.index) | set(prod_counts.index))
        ref_freq   = np.array([ref_counts.get(c,  1e-6) for c in all_cats])
        prod_freq  = np.array([prod_counts.get(c, 1e-6) for c in all_cats])

        # Chi-squared: scale to observed counts
        n_prod     = len(production_df)
        expected   = ref_freq * n_prod
        observed   = prod_freq * n_prod

        chi2_stat, chi2_pval = stats.chisquare(observed, f_exp=expected)
        psi_score            = calculate_psi_categorical(ref_counts, prod_counts)

        drifted  = (chi2_pval < significance) or (psi_score > psi_threshold)
        critical = psi_score > PSI_CRITICAL

        results[col] = {
            "type":      "categorical",
            "test":      "chisquare",
            "statistic": round(chi2_stat,  4),
            "p_value":   round(chi2_pval,  4),
            "psi":       round(psi_score,  4),
            "drifted":   drifted,
            "critical":  critical,
            "top_ref_category":  ref_counts.index[0],
            "top_prod_category": prod_counts.index[0],
        }

        status = "🔴 CRITICAL" if critical else ("🟡 DRIFT" if drifted else "🟢 OK")
        print(f"  {col:<30} PSI={psi_score:.3f}  χ²_p={chi2_pval:.4f}  {status}")

    # ── Aggregate drift summary ───────────────────────────────────────────
    all_psi              = [r["psi"]      for r in results.values()]
    n_drifted            = sum(r["drifted"]  for r in results.values())
    n_critical           = sum(r["critical"] for r in results.values())
    overall_drift        = n_drifted > 0
    retrain_recommended  = n_critical > 0
    drift_severity       = round(float(np.mean(all_psi)), 4)

    # Drift magnitude label
    if drift_severity >= PSI_CRITICAL:
        drift_label = "CRITICAL — Retrain immediately"
    elif drift_severity >= PSI_THRESHOLD:
        drift_label = "MODERATE — Monitor closely, schedule retrain"
    else:
        drift_label = "MINIMAL — No action required"

    report = {
        "timestamp":              datetime.now().isoformat(),
        "overall_drift_detected": overall_drift,
        "retrain_recommended":    retrain_recommended,
        "drift_severity":         drift_severity,
        "drift_label":            drift_label,
        "n_features_drifted":     n_drifted,
        "n_features_critical":    n_critical,
        "n_features_total":       len(results),
        "feature_results":        results,
        "reference_size":         len(reference_df),
        "production_size":        len(production_df),
    }

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  SUMMARY")
    print(f"  Features drifted   : {n_drifted} / {len(results)}")
    print(f"  Critical features  : {n_critical}")
    print(f"  Avg PSI (severity) : {drift_severity:.4f}")
    print(f"  Drift label        : {drift_label}")
    print(f"  Retrain recommended: {'YES ✅' if retrain_recommended else 'NO'}")
    print(f"{'═'*60}\n")

    # ── Save report ───────────────────────────────────────────────────────
    if save_report:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = DRIFT_RESULTS_DIR / f"drift_report_{ts}.json"

        class _NumpyEncoder(json.JSONEncoder):
            """Convert numpy scalars to native Python types before serializing."""
            def default(self, obj):
                if isinstance(obj, np.bool_):    return bool(obj)
                if isinstance(obj, np.integer):  return int(obj)
                if isinstance(obj, np.floating): return float(obj)
                if isinstance(obj, np.ndarray):  return obj.tolist()
                return super().default(obj)

        with open(path, "w") as f:
            json.dump(report, f, indent=2, cls=_NumpyEncoder)
        print(f"[Drift] Report saved to {path}")

    return report


# ─────────────────────────────────────────────────────────────────────────────
# 2. PSI Calculation
# ─────────────────────────────────────────────────────────────────────────────

def calculate_psi(
    reference: np.ndarray,
    production: np.ndarray,
    n_bins: int = N_BINS_PSI,
) -> float:
    """
    Population Stability Index for continuous features.

    PSI = Σ (actual% - expected%) × ln(actual% / expected%)

    Interpretation:
      PSI < 0.10  : no significant change
      PSI 0.10-0.25: moderate change
      PSI > 0.25  : major change — model likely degraded

    Reference distribution sets the bin edges; production
    values are then counted against those same bins.
    """
    # Use reference distribution to define bins
    breakpoints = np.linspace(
        min(reference.min(), production.min()),
        max(reference.max(), production.max()),
        n_bins + 1
    )

    ref_counts  = np.histogram(reference,  bins=breakpoints)[0]
    prod_counts = np.histogram(production, bins=breakpoints)[0]

    # Replace zeros to avoid log(0)
    ref_pct  = np.where(ref_counts  == 0, 1e-6, ref_counts  / len(reference))
    prod_pct = np.where(prod_counts == 0, 1e-6, prod_counts / len(production))

    psi = np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct))
    return float(psi)


def calculate_psi_categorical(
    ref_dist: pd.Series,
    prod_dist: pd.Series,
) -> float:
    """PSI for categorical features using value_counts proportions."""
    all_cats = list(set(ref_dist.index) | set(prod_dist.index))
    ref_pct  = np.array([ref_dist.get(c,  1e-6) for c in all_cats])
    prod_pct = np.array([prod_dist.get(c, 1e-6) for c in all_cats])

    # Normalise
    ref_pct  = ref_pct  / ref_pct.sum()
    prod_pct = prod_pct / prod_pct.sum()

    psi = np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct))
    return float(psi)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Performance Drift Detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_performance_drift(
    baseline_metrics: dict,
    current_metrics: dict,
    precision_threshold: float = 0.05,
    recall_threshold: float    = 0.05,
) -> dict:
    """
    Compare current model performance against baseline.
    Flags degradation if precision or recall drops more than the threshold.

    This is concept drift detection via outcome monitoring —
    distinct from covariate drift in feature distributions.
    """
    baseline_prec = baseline_metrics.get("precision_fraud", 0)
    baseline_rec  = baseline_metrics.get("recall_fraud",    0)
    current_prec  = current_metrics.get("precision_fraud",  0)
    current_rec   = current_metrics.get("recall_fraud",     0)

    prec_drop  = baseline_prec - current_prec
    rec_drop   = baseline_rec  - current_rec
    perf_drift = (prec_drop > precision_threshold) or \
                 (rec_drop  > recall_threshold)

    result = {
        "baseline_precision":  baseline_prec,
        "current_precision":   current_prec,
        "precision_drop":      round(prec_drop, 4),
        "baseline_recall":     baseline_rec,
        "current_recall":      current_rec,
        "recall_drop":         round(rec_drop, 4),
        "performance_drift":   perf_drift,
        "retrain_recommended": perf_drift,
    }

    print("\n── Performance Drift ──")
    print(f"  Precision: {baseline_prec:.4f} → {current_prec:.4f}  "
          f"(drop: {prec_drop:+.4f}) {'🔴' if prec_drop > precision_threshold else '🟢'}")
    print(f"  Recall   : {baseline_rec:.4f}  → {current_rec:.4f}  "
          f"(drop: {rec_drop:+.4f}) {'🔴' if rec_drop > recall_threshold else '🟢'}")
    print(f"  Performance drift: {'YES — retrain recommended' if perf_drift else 'NO'}")

    return result


if __name__ == "__main__":
    from data_generator import generate_transactions

    print("Generating reference (training) and production (drifted) data...")
    ref_df  = generate_transactions(n_samples=10_000, seed=42)
    prod_df = generate_transactions(n_samples=5_000,  seed=99,
                                     drift_mode=True, drift_severity=0.7)

    report = detect_drift(ref_df, prod_df)
    print(f"\nRetrain recommended: {report['retrain_recommended']}")