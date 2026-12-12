# src/mlops_forge/data_processor.py
"""Clean raw customer data and split it into train and test sets.

This module is pure pandas on purpose: it runs anywhere (laptop, CI, Databricks)
and can be unit tested without a Spark session.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from mlops_forge.config import ProjectConfig

CONTRACT_MAP = {
    "month-to-month": "month_to_month",
    "month to month": "month_to_month",
    "one year": "one_year",
    "one-year": "one_year",
    "1 year": "one_year",
    "two year": "two_year",
    "two-year": "two_year",
    "2 year": "two_year",
}
TARGET_MAP = {"yes": 1, "no": 0}


class DataProcessor:
    """Turn the raw customer table into model-ready data."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned copy of `raw` with only id, features and target."""
        cfg = self.config
        df = raw.copy()
        start = len(df)

        df = df.drop_duplicates(subset=cfg.id_column, keep="first")

        text_cols = ["contract_type", "payment_method", "internet_service", "region", "has_tech_support"]
        for col in text_cols:
            df[col] = df[col].astype("string").str.strip().str.lower()

        df["contract_type"] = df["contract_type"].map(CONTRACT_MAP)
        df["payment_method"] = df["payment_method"].fillna("unknown")
        df["has_tech_support"] = df["has_tech_support"].fillna("no")

        # Rows that cannot be trusted are dropped rather than guessed.
        df = df[df["monthly_charges"] > 0]
        df = df[df["contract_type"].notna()]

        # Missing totals can be reconstructed from tenure and monthly price.
        estimated_total = (df["tenure_months"] * df["monthly_charges"]).round(2)
        df["total_charges"] = df["total_charges"].fillna(estimated_total)

        df[cfg.target] = df[cfg.target].astype("string").str.lower().map(TARGET_MAP)
        df = df[df[cfg.target].notna()]
        df[cfg.target] = df[cfg.target].astype("int64")

        df = df[[cfg.id_column, *cfg.features, cfg.target]]
        df[cfg.cat_features] = df[cfg.cat_features].astype(str)

        logger.info(f"Cleaned data: {start} -> {len(df)} rows ({start - len(df)} removed)")
        return df.reset_index(drop=True)

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Stratified train/test split, so both sets keep the same churn rate."""
        train, test = train_test_split(
            df,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=df[self.config.target],
        )
        logger.info(f"Split: {len(train)} train rows, {len(test)} test rows")
        return train.reset_index(drop=True), test.reset_index(drop=True)
