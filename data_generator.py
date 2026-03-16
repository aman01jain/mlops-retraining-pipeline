"""
data_generator.py — Synthetic Fraud Detection Dataset
======================================================
Author  : Aman Jain
Purpose : Generates realistic synthetic transaction data for training and
          simulating production drift.  Mirrors real-world fraud datasets:
            - Class imbalance: ~2% fraud rate
            - Mixed feature types: numerical + categorical
            - Temporal patterns: fraud rates spike at night
            - Feature correlations: high-amount transactions more likely fraudulent

Two dataset modes:
  1. Training data   — clean baseline distribution
  2. Drifted data    — simulates production shift after model deployment
                       (used to trigger automated retraining)

Drift types simulated:
  - Covariate shift  : input feature distributions change (e.g. avg amount increases)
  - Prior shift      : fraud rate changes (e.g. new fraud pattern emerges)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)


# ─────────────────────────────────────────────────────────────────────────────
# Feature definitions
# ─────────────────────────────────────────────────────────────────────────────

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "restaurant", "gas_station",
    "online_retail", "travel", "entertainment", "pharmacy",
]

CARD_TYPES = ["credit", "debit", "prepaid"]


def generate_transactions(
    n_samples: int = 10_000,
    fraud_rate: float = 0.02,
    drift_mode: bool = False,
    drift_severity: float = 0.0,
    start_date: str = "2024-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic transaction dataset.

    Parameters
    ----------
    n_samples      : number of transactions to generate
    fraud_rate     : base fraud rate (0.02 = 2%)
    drift_mode     : if True, apply distributional shifts to simulate production drift
    drift_severity : 0.0 = no drift, 1.0 = maximum drift
    start_date     : first transaction date
    seed           : random seed for reproducibility

    Returns
    -------
    pd.DataFrame with columns:
      transaction_id, timestamp, amount, merchant_category, card_type,
      hour_of_day, day_of_week, is_weekend, distance_from_home_km,
      transactions_last_24h, avg_amount_last_7d, velocity_score,
      is_international, is_fraud (target)
    """
    rng = np.random.RandomState(seed)
    base_date = pd.Timestamp(start_date)

    # ── Fraud labels ──────────────────────────────────────────────────────
    # In drift mode, fraud rate can increase (simulates new attack pattern)
    effective_fraud_rate = fraud_rate + drift_severity * 0.03
    is_fraud = (rng.random(n_samples) < effective_fraud_rate).astype(int)
    n_fraud  = is_fraud.sum()
    n_legit  = n_samples - n_fraud

    # ── Timestamps ────────────────────────────────────────────────────────
    # Fraud skews toward late night (22:00-04:00)
    hours_legit = rng.choice(range(24), size=n_legit,
                              p=_hour_weights(fraud=False))
    hours_fraud = rng.choice(range(24), size=n_fraud,
                              p=_hour_weights(fraud=True))
    hours = np.empty(n_samples, dtype=int)
    hours[is_fraud == 0] = hours_legit
    hours[is_fraud == 1] = hours_fraud

    day_offsets = rng.randint(0, 365, size=n_samples)
    timestamps  = [
        base_date + timedelta(days=int(d), hours=int(h))
        for d, h in zip(day_offsets, hours)
    ]

    # ── Transaction amount ────────────────────────────────────────────────
    # Legit: log-normal centered around $85
    # Fraud: bimodal — small (card testing) or large (account takeover)
    # Drift: shift mean upward (e.g. inflation or new high-value fraud pattern)
    if not drift_mode:
        amount_legit = rng.lognormal(mean=4.4, sigma=0.8, size=n_legit)
        amount_fraud = np.where(
            rng.random(n_fraud) < 0.4,
            rng.uniform(1, 15, size=n_fraud),     # small card-testing transactions
            rng.lognormal(mean=5.5, sigma=0.7, size=n_fraud),  # large takeover
        )
    else:
        # Drift: mean amount increases by drift_severity * 30%
        shift = 1.0 + drift_severity * 0.30
        amount_legit = rng.lognormal(mean=4.4 + drift_severity*0.5,
                                      sigma=0.8, size=n_legit) * shift
        amount_fraud = rng.lognormal(mean=5.8, sigma=0.9, size=n_fraud)

    amount = np.empty(n_samples)
    amount[is_fraud == 0] = amount_legit
    amount[is_fraud == 1] = amount_fraud
    amount = np.clip(amount, 0.50, 15_000).round(2)

    # ── Merchant category ─────────────────────────────────────────────────
    # Fraud concentrates in electronics/online_retail
    # Drift: shift toward travel (new fraud vector)
    legit_probs  = [0.25, 0.08, 0.20, 0.12, 0.15, 0.08, 0.07, 0.05]
    fraud_probs  = [0.10, 0.25, 0.10, 0.05, 0.30, 0.08, 0.07, 0.05]
    drift_probs  = [0.15, 0.12, 0.15, 0.08, 0.20, 0.20, 0.05, 0.05]

    merchant = np.where(
        is_fraud == 0,
        rng.choice(MERCHANT_CATEGORIES, size=n_samples,
                   p=legit_probs if not drift_mode else drift_probs),
        rng.choice(MERCHANT_CATEGORIES, size=n_samples, p=fraud_probs),
    )

    # ── Card type ─────────────────────────────────────────────────────────
    card_type = np.where(
        is_fraud == 0,
        rng.choice(CARD_TYPES, size=n_samples, p=[0.55, 0.40, 0.05]),
        rng.choice(CARD_TYPES, size=n_samples, p=[0.30, 0.25, 0.45]),  # prepaid fraud
    )

    # ── Behavioural features ──────────────────────────────────────────────
    # distance_from_home: fraud = much farther
    dist_legit = rng.exponential(scale=15, size=n_legit)
    dist_fraud  = rng.exponential(scale=80 + drift_severity*40, size=n_fraud)
    distance    = np.empty(n_samples)
    distance[is_fraud == 0] = dist_legit
    distance[is_fraud == 1] = dist_fraud
    distance = np.clip(distance, 0, 2000).round(1)

    # transactions in last 24 hours: fraud = high velocity
    vel_legit = rng.poisson(lam=2.5, size=n_legit)
    vel_fraud  = rng.poisson(lam=8.0 + drift_severity*3, size=n_fraud)
    velocity   = np.empty(n_samples, dtype=int)
    velocity[is_fraud == 0] = vel_legit
    velocity[is_fraud == 1] = vel_fraud

    # avg_amount_last_7d: fraud deviates more from personal baseline
    avg7d_legit = rng.lognormal(mean=4.3, sigma=0.6, size=n_legit)
    avg7d_fraud  = rng.lognormal(mean=3.5, sigma=1.2, size=n_fraud)  # inconsistent
    avg_7d       = np.empty(n_samples)
    avg_7d[is_fraud == 0] = avg7d_legit
    avg_7d[is_fraud == 1] = avg7d_fraud
    avg_7d = avg_7d.round(2)

    # velocity_score: composite risk signal (0-100)
    velocity_score = np.clip(
        (velocity * 8 + distance / 20 + amount / 200).round(1), 0, 100
    )

    # is_international
    intl_legit = (rng.random(n_legit) < 0.05).astype(int)
    intl_fraud  = (rng.random(n_fraud) <
                   0.35 + drift_severity * 0.20).astype(int)
    is_international = np.empty(n_samples, dtype=int)
    is_international[is_fraud == 0] = intl_legit
    is_international[is_fraud == 1] = intl_fraud

    # ── Derived temporal features ─────────────────────────────────────────
    ts_series   = pd.Series(timestamps)
    day_of_week = ts_series.dt.dayofweek.values    # 0=Mon, 6=Sun
    is_weekend  = (day_of_week >= 5).astype(int)

    # ── Assemble DataFrame ────────────────────────────────────────────────
    df = pd.DataFrame({
        "transaction_id":      [f"TXN_{i:08d}" for i in range(n_samples)],
        "timestamp":           timestamps,
        "amount":              amount,
        "merchant_category":   merchant,
        "card_type":           card_type,
        "hour_of_day":         hours,
        "day_of_week":         day_of_week,
        "is_weekend":          is_weekend,
        "distance_from_home_km": distance,
        "transactions_last_24h": velocity,
        "avg_amount_last_7d":  avg_7d,
        "velocity_score":      velocity_score,
        "is_international":    is_international,
        "is_fraud":            is_fraud,
    })

    # Sort by timestamp to simulate streaming data
    df = df.sort_values("timestamp").reset_index(drop=True)

    fraud_pct = df["is_fraud"].mean() * 100
    print(f"[Data] Generated {n_samples:,} transactions | "
          f"Fraud rate: {fraud_pct:.2f}% | "
          f"Drift mode: {'ON (severity=' + str(drift_severity) + ')' if drift_mode else 'OFF'}")
    return df


def _hour_weights(fraud: bool) -> list:
    """Hour-of-day probability weights. Fraud skews to late night."""
    if fraud:
        # Peak at 22:00-04:00
        w = [3, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1,
             1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4]
    else:
        # Peak at 10:00-20:00
        w = [1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6,
             6, 6, 5, 5, 5, 5, 4, 4, 3, 2, 2, 1]
    total = sum(w)
    return [x / total for x in w]


def get_feature_columns() -> dict:
    """Returns feature column lists by type — used by all other modules."""
    return {
        "numerical": [
            "amount", "hour_of_day", "day_of_week",
            "distance_from_home_km", "transactions_last_24h",
            "avg_amount_last_7d", "velocity_score",
        ],
        "categorical": ["merchant_category", "card_type"],
        "binary":      ["is_weekend", "is_international"],
        "target":      "is_fraud",
    }


if __name__ == "__main__":
    # Quick sanity check
    df_train = generate_transactions(n_samples=10_000, fraud_rate=0.02)
    df_drift = generate_transactions(n_samples=5_000,  fraud_rate=0.02,
                                      drift_mode=True, drift_severity=0.6)

    print(f"\nTraining set fraud rate : {df_train['is_fraud'].mean():.3%}")
    print(f"Drifted  set fraud rate : {df_drift['is_fraud'].mean():.3%}")
    print(f"\nTraining amount stats:\n{df_train['amount'].describe().round(2)}")
    print(f"\nDrifted  amount stats:\n{df_drift['amount'].describe().round(2)}")
    print(f"\nMerchant category distribution (train):\n"
          f"{df_train['merchant_category'].value_counts(normalize=True).round(3)}")
