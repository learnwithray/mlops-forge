# scripts/process_data.py
"""Data preparation as a script: the same steps as the notebook, ready to run as a job."""

import argparse
from pathlib import Path

import pandas as pd

from mlops_forge.catalog import enable_change_data_feed, write_table
from mlops_forge.config import ProjectConfig
from mlops_forge.data_processor import DataProcessor
from mlops_forge.spark import get_spark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["dev", "sit", "prd"], default="dev")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root folder")
    args = parser.parse_args()

    config = ProjectConfig.load(args.root / "project_config.yml", env=args.env)
    raw = pd.read_csv(args.root / "data" / "customer_churn.csv")

    processor = DataProcessor(config)
    train, test = processor.split(processor.clean(raw))

    spark = get_spark()
    for name, frame in {"train_set": train, "test_set": test}.items():
        table = config.table(name)
        write_table(spark, frame, table)
        enable_change_data_feed(spark, table)


if __name__ == "__main__":
    main()
