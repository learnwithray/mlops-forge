# src/mlops_forge/catalog.py
"""Read and write Unity Catalog tables.

Spark lives only at the edges of the project, in this module, so the rest of the
code stays testable without a cluster.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    import pandas as pd
    from pyspark.sql import SparkSession


def write_table(spark: SparkSession, pdf: pd.DataFrame, table: str, mode: str = "overwrite") -> None:
    """Save a pandas DataFrame as a Delta table, stamped with the load time in UTC."""
    from pyspark.sql import functions as F

    (
        spark.createDataFrame(pdf)
        .withColumn("ingested_at_utc", F.to_utc_timestamp(F.current_timestamp(), "UTC"))
        .write.mode(mode)
        .option("overwriteSchema", "true")
        .saveAsTable(table)
    )
    logger.info(f"Wrote {len(pdf)} rows to {table}")


def enable_change_data_feed(spark: SparkSession, table: str) -> None:
    """Turn on Delta Change Data Feed, which later parts use for monitoring."""
    spark.sql(f"ALTER TABLE {table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    logger.info(f"Change Data Feed enabled on {table}")
