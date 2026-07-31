"""
Synthetic customer churn dataset generator.

Real per-customer usage/support data for a named company is private — the
exact privacy point raised earlier in this project (SEC filings give us
company-level aggregates, never individual customer records). So this
generates a business-realistic synthetic dataset instead: each feature is
given a deliberate, signed relationship to churn (not random), so the
model trained on it has genuine signal to learn and SHAP has something
real to explain — rather than just fitting noise.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_CUSTOMERS = 2000


def generate_synthetic_churn_data(n: int = N_CUSTOMERS) -> pd.DataFrame:
    tenure_months = RNG.integers(1, 60, n)
    days_since_last_order = RNG.exponential(scale=25, size=n).clip(0, 200).astype(int)
    support_tickets_30d = RNG.poisson(lam=0.6, size=n)
    monthly_sessions = RNG.normal(loc=8, scale=3, size=n).clip(0, None)
    item_return_rate = RNG.beta(2, 8, size=n)  # mostly low, occasionally high
    is_annual_plan = RNG.binomial(1, 0.3, size=n)

    # Deliberate log-odds signal: recency and returns raise churn risk,
    # engagement/tenure/annual-plan lower it. Noise on top keeps it realistic
    # rather than a rule the model could trivially memorize.
    logit = (
        -2.0
        + 0.04 * days_since_last_order
        + 0.9 * support_tickets_30d
        + 3.0 * item_return_rate
        - 0.15 * monthly_sessions
        - 0.02 * tenure_months
        - 0.6 * is_annual_plan
    )
    churn_prob = 1 / (1 + np.exp(-(logit + RNG.normal(0, 1.0, size=n))))
    churned = RNG.binomial(1, churn_prob)

    return pd.DataFrame({
        "tenure_months": tenure_months,
        "days_since_last_order": days_since_last_order,
        "support_tickets_30d": support_tickets_30d,
        "monthly_sessions": monthly_sessions.round(1),
        "item_return_rate": item_return_rate.round(3),
        "is_annual_plan": is_annual_plan,
        "churned": churned,
    })


if __name__ == "__main__":
    df = generate_synthetic_churn_data()
    out_path = "data/fixtures/synthetic_churn_customers.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} synthetic customer records -> {out_path}")
    print(f"Overall churn rate: {df['churned'].mean():.1%}")
