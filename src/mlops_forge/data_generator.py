# src/mlops_forge/data_generator.py
"""Generate a realistic, slightly messy customer churn dataset.

Real raw data is never clean, so the generator deliberately adds the kind of
problems the processing step has to fix: inconsistent casing, missing values,
invalid rows and duplicates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTRACT_SPELLINGS = {
    "month_to_month": ["Month-to-month", "month to month", "MONTH-TO-MONTH"],
    "one_year": ["One year", "one-year", "1 Year"],
    "two_year": ["Two year", "two-year", "2 Year"],
}


def generate_customers(n_rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Return a raw customer table with a `churned` column of 'Yes'/'No'."""
    rng = np.random.default_rng(seed)

    contract = rng.choice(list(CONTRACT_SPELLINGS), n_rows, p=[0.55, 0.25, 0.20])
    tenure = np.where(
        contract == "month_to_month",
        rng.integers(1, 36, n_rows),
        rng.integers(6, 73, n_rows),
    )
    internet = rng.choice(["fiber", "dsl", "none"], n_rows, p=[0.45, 0.40, 0.15])
    base_price = np.select([internet == "fiber", internet == "dsl"], [75.0, 50.0], 20.0)
    monthly = np.round(base_price + rng.normal(0, 12, n_rows), 2)
    gb = np.where(internet == "none", 0.0, np.round(rng.gamma(2.0, 60.0, n_rows), 1))
    support_calls = rng.poisson(1.2, n_rows)
    tech_support = rng.choice(["Yes", "No"], n_rows, p=[0.35, 0.65])
    senior = rng.choice([0, 1], n_rows, p=[0.84, 0.16])
    payment = rng.choice(
        ["electronic_check", "credit_card", "bank_transfer", "mailed_check"],
        n_rows,
        p=[0.35, 0.25, 0.25, 0.15],
    )
    region = rng.choice(["north", "south", "east", "west"], n_rows)

    # Churn probability from a simple logistic model, so there is real signal to learn.
    logit = (
        -1.2
        + 1.4 * (contract == "month_to_month")
        - 0.9 * (contract == "two_year")
        - 0.035 * tenure
        + 0.018 * (monthly - 60)
        + 0.35 * support_calls
        - 0.6 * (tech_support == "Yes")
        + 0.5 * (payment == "electronic_check")
        + 0.3 * senior
        + 0.4 * (internet == "fiber")
    )
    churned = rng.random(n_rows) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n_rows)],
            "tenure_months": tenure,
            "contract_type": [rng.choice(CONTRACT_SPELLINGS[c]) for c in contract],
            "monthly_charges": monthly,
            "total_charges": np.round(monthly * tenure * rng.uniform(0.95, 1.05, n_rows), 2),
            "internet_service": internet,
            "avg_monthly_gb": gb,
            "support_calls": support_calls,
            "has_tech_support": tech_support,
            "is_senior": senior,
            "payment_method": payment,
            "region": region,
            "churned": np.where(churned, "Yes", "No"),
        }
    )
    return _add_noise(df, rng)


def _add_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n_rows = len(df)
    df = df.astype({"total_charges": "float64", "payment_method": "object", "has_tech_support": "object"})

    df.loc[rng.random(n_rows) < 0.02, "total_charges"] = np.nan
    df.loc[rng.random(n_rows) < 0.03, "payment_method"] = None
    df.loc[rng.random(n_rows) < 0.02, "has_tech_support"] = None
    df.loc[rng.random(n_rows) < 0.05, "region"] = df["region"].str.upper()
    df.loc[rng.random(n_rows) < 0.003, "monthly_charges"] = -1.0  # billing glitch
    df.loc[rng.random(n_rows) < 0.002, "churned"] = "unknown"

    duplicates = df.sample(frac=0.01, random_state=int(rng.integers(1_000_000)))
    return pd.concat([df, duplicates], ignore_index=True).sample(frac=1.0, random_state=7)
