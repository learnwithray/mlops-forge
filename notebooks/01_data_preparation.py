# notebooks/01_data_preparation.py
# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Data preparation
# MAGIC Load raw customer data, clean it, split it and publish train/test tables to Unity Catalog.
# MAGIC
# MAGIC **Inside Databricks:** run the install cell below first.
# MAGIC **In VS Code:** skip it, your `.venv` already has everything.

# COMMAND ----------

# MAGIC %pip install -e ..
# MAGIC %restart_python

# COMMAND ----------

import pandas as pd
from loguru import logger

from mlops_forge.catalog import enable_change_data_feed, write_table
from mlops_forge.config import ProjectConfig
from mlops_forge.data_processor import DataProcessor
from mlops_forge.spark import get_spark

ENV = "dev"
config = ProjectConfig.load("../project_config.yml", env=ENV)
logger.info(f"Environment: {config.env} -> writing to {config.full_schema}")

# COMMAND ----------

raw = pd.read_csv("../data/customer_churn.csv")
logger.info(f"Raw data: {raw.shape[0]} rows, {raw.shape[1]} columns")
raw.head()

# COMMAND ----------

processor = DataProcessor(config)
clean = processor.clean(raw)
train, test = processor.split(clean)

logger.info(f"Churn rate  train={train[config.target].mean():.1%}  test={test[config.target].mean():.1%}")

# COMMAND ----------

spark = get_spark()

for name, frame in {"train_set": train, "test_set": test}.items():
    table = config.table(name)
    write_table(spark, frame, table)
    enable_change_data_feed(spark, table)

# COMMAND ----------

spark.table(config.table("train_set")).limit(5).toPandas()
# COMMAND ----------
