# tests/test_config.py
import pytest
import yaml
from pydantic import ValidationError

from mlops_forge.config import ProjectConfig


@pytest.mark.parametrize("env", ["dev", "sit", "prd"])
def test_each_environment_points_to_its_own_catalog(config_path, env):
    cfg = ProjectConfig.load(config_path, env=env)
    assert cfg.catalog == f"mlops_{env}"
    assert cfg.table("train_set") == f"mlops_{env}.customer_churn.train_set"


def test_unknown_environment_is_rejected(config_path):
    with pytest.raises(ValueError, match="Unknown environment"):
        ProjectConfig.load(config_path, env="staging")


def test_feature_in_both_lists_is_rejected(config_path, tmp_path):
    raw = yaml.safe_load(config_path.read_text())
    raw["cat_features"].append("tenure_months")
    bad = tmp_path / "bad.yml"
    bad.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValidationError, match="both numeric and categorical"):
        ProjectConfig.load(bad, env="dev")


def test_test_size_must_be_a_fraction(config_path, tmp_path):
    raw = yaml.safe_load(config_path.read_text())
    raw["test_size"] = 20
    bad = tmp_path / "bad.yml"
    bad.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValidationError):
        ProjectConfig.load(bad, env="dev")
