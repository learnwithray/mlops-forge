# scripts/generate_data.py
"""Create data/customer_churn.csv with synthetic raw customer data."""

import argparse
from pathlib import Path

from loguru import logger

from mlops_forge.data_generator import generate_customers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/customer_churn.csv"))
    args = parser.parse_args()

    df = generate_customers(n_rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info(f"Wrote {len(df)} rows to {args.output} (churn rate {df['churned'].eq('Yes').mean():.1%})")


if __name__ == "__main__":
    main()
