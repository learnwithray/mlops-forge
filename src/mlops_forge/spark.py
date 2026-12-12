# src/mlops_forge/spark.py
"""Get a Spark session that works both locally and inside Databricks."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


def running_on_databricks() -> bool:
    """Return True when the code runs on Databricks compute."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark() -> SparkSession:
    """Return the notebook's session on Databricks, or a serverless session via Databricks Connect."""
    if running_on_databricks():
        from pyspark.sql import SparkSession

        return SparkSession.builder.getOrCreate()

    from databricks.connect import DatabricksSession

    return DatabricksSession.builder.serverless(True).getOrCreate()
