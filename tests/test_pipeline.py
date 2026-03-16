"""
tests/test_pipeline.py — Unit Tests
=====================================
Author  : Aman Jain
Purpose : Tests for all pipeline components.
          Run with: pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data_generator import generate_transactions, get_feature_columns
from drift_detector import calculate_psi, detect_drift, calculate_psi_categorical


# ─────────────────────────────────────────────────────────────────────────────
# Data Generator Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataGenerator:

    def test_basic_generation(self):
        df = generate_transactions(n_samples=1000)
        assert len(df) == 1000

    def test_fraud_rate(self):
        df = generate_transactions(n_samples=5000, fraud_rate=0.05, seed=1)
        actual = df["is_fraud"].mean()
        assert 0.02 < actual < 0.10, f"Fraud rate {actual:.3f} out of range"

    def test_required_columns(self):
        df   = generate_transactions(n_samples=500)
        feats = get_feature_columns()
        required = (feats["numerical"] + feats["categorical"] +
                    feats["binary"] + [feats["target"], "transaction_id", "timestamp"])
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_nulls(self):
        df = generate_transactions(n_samples=500)
        assert df.isnull().sum().sum() == 0

    def test_amount_positive(self):
        df = generate_transactions(n_samples=500)
        assert (df["amount"] > 0).all()

    def test_drift_increases_amounts(self):
        df_clean = generate_transactions(n_samples=2000, drift_mode=False, seed=42)
        df_drift = generate_transactions(n_samples=2000, drift_mode=True,
                                          drift_severity=0.8, seed=42)
        assert df_drift["amount"].mean() > df_clean["amount"].mean()

    def test_drift_increases_fraud_rate(self):
        df_clean = generate_transactions(n_samples=3000, fraud_rate=0.02,
                                          drift_mode=False, seed=42)
        df_drift = generate_transactions(n_samples=3000, fraud_rate=0.02,
                                          drift_mode=True, drift_severity=0.8, seed=42)
        assert df_drift["is_fraud"].mean() > df_clean["is_fraud"].mean()

    def test_sorted_by_timestamp(self):
        df = generate_transactions(n_samples=500)
        ts = pd.to_datetime(df["timestamp"])
        assert ts.is_monotonic_increasing


# ─────────────────────────────────────────────────────────────────────────────
# Drift Detector Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDriftDetector:

    def test_psi_identical_distributions(self):
        """Identical distributions should have PSI near zero."""
        data = np.random.normal(0, 1, 1000)
        psi  = calculate_psi(data, data)
        assert psi < 0.01, f"PSI for identical data should be ~0, got {psi}"

    def test_psi_very_different_distributions(self):
        """Heavily shifted distributions should have high PSI."""
        ref  = np.random.normal(0,  1, 1000)
        prod = np.random.normal(10, 1, 1000)  # mean shifted by 10 std devs
        psi  = calculate_psi(ref, prod)
        assert psi > 0.25, f"PSI for very different distributions should be >0.25, got {psi}"

    def test_psi_non_negative(self):
        ref  = np.random.normal(0, 1, 500)
        prod = np.random.normal(1, 1, 500)
        psi  = calculate_psi(ref, prod)
        assert psi >= 0

    def test_detect_drift_no_drift(self):
        """Same seed → same distribution → no drift."""
        ref_df  = generate_transactions(n_samples=2000, seed=42)
        prod_df = generate_transactions(n_samples=1000, seed=42)
        report  = detect_drift(ref_df, prod_df, save_report=False)
        assert report["drift_severity"] < 0.10

    def test_detect_drift_with_heavy_drift(self):
        """Heavily drifted data should trigger retrain recommendation."""
        ref_df  = generate_transactions(n_samples=2000, drift_mode=False, seed=42)
        prod_df = generate_transactions(n_samples=1000, drift_mode=True,
                                         drift_severity=0.9, seed=99)
        report  = detect_drift(ref_df, prod_df, save_report=False)
        assert report["overall_drift_detected"]

    def test_detect_drift_report_structure(self):
        """Drift report should contain all required keys."""
        ref_df = generate_transactions(n_samples=500, seed=1)
        prd_df = generate_transactions(n_samples=500, seed=2)
        report = detect_drift(ref_df, prd_df, save_report=False)

        required_keys = [
            "overall_drift_detected", "retrain_recommended",
            "drift_severity", "feature_results", "n_features_total",
        ]
        for key in required_keys:
            assert key in report, f"Missing key: {key}"

    def test_all_features_tested(self):
        """Drift report should have results for all features."""
        feats  = get_feature_columns()
        n_expected = len(feats["numerical"]) + len(feats["categorical"])
        ref_df = generate_transactions(n_samples=500, seed=1)
        prd_df = generate_transactions(n_samples=500, seed=2)
        report = detect_drift(ref_df, prd_df, save_report=False)
        assert report["n_features_total"] == n_expected


# ─────────────────────────────────────────────────────────────────────────────
# Model Tests (lightweight — no full training)
# ─────────────────────────────────────────────────────────────────────────────

class TestModel:

    def test_feature_columns_consistent(self):
        feats = get_feature_columns()
        assert "numerical"   in feats
        assert "categorical" in feats
        assert "binary"      in feats
        assert "target"      in feats
        assert feats["target"] == "is_fraud"

    def test_train_predict_cycle(self):
        """Quick smoke test: train on tiny dataset, check predictions shape."""
        from model import train_model, predict

        df     = generate_transactions(n_samples=500, seed=7)
        result = train_model(df, n_estimators=10, use_smote=False,
                             experiment_name="test_experiment")
        preds  = predict(df.head(50), result["model"], result["threshold"])

        assert "fraud_probability" in preds.columns
        assert "fraud_predicted"   in preds.columns
        assert len(preds) == 50
        assert preds["fraud_probability"].between(0, 1).all()
        assert preds["fraud_predicted"].isin([0, 1]).all()

    def test_threshold_between_0_and_1(self):
        from model import train_model
        df     = generate_transactions(n_samples=500, seed=7)
        result = train_model(df, n_estimators=10, use_smote=False,
                             experiment_name="test_experiment")
        assert 0.0 < result["threshold"] < 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
