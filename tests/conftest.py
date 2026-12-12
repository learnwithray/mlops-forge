# tests/conftest.py
from pathlib import Path

import pandas as pd
import pytest

from mlops_forge.config import ProjectConfig
from mlops_forge.data_generator import generate_customers

CONFIG_PATH = Path(__file__).resolve().parents[1] / "project_config.yml"


@pytest.fixture(scope="session")
def config_path() -> Path:
    return CONFIG_PATH


@pytest.fixture(scope="session")
def config() -> ProjectConfig:
    return ProjectConfig.load(CONFIG_PATH, env="dev")


@pytest.fixture()
def raw_df() -> pd.DataFrame:
    return generate_customers(n_rows=2_000, seed=123)
