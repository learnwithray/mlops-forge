# src/mlops_forge/config.py
"""Typed, validated project configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Environment = Literal["dev", "sit", "prd"]


class ProjectConfig(BaseModel):
    """All settings the pipeline needs, resolved for one environment."""

    env: Environment
    catalog: str
    schema_name: str
    experiment_name: str
    id_column: str
    target: str
    num_features: list[str]
    cat_features: list[str]
    model_params: dict[str, Any] = Field(default_factory=dict)
    test_size: float = Field(default=0.2, gt=0, lt=1)
    random_state: int = 42

    @model_validator(mode="after")
    def _check_columns(self) -> ProjectConfig:
        overlap = set(self.num_features) & set(self.cat_features)
        if overlap:
            raise ValueError(f"Features listed as both numeric and categorical: {sorted(overlap)}")
        if self.target in self.features:
            raise ValueError(f"Target '{self.target}' must not be listed as a feature")
        return self

    @property
    def features(self) -> list[str]:
        """Numeric and categorical features, in a stable order."""
        return [*self.num_features, *self.cat_features]

    @property
    def full_schema(self) -> str:
        """Unity Catalog schema as `catalog.schema`."""
        return f"{self.catalog}.{self.schema_name}"

    def table(self, name: str) -> str:
        """Return the fully qualified name of a table in this environment's schema."""
        return f"{self.full_schema}.{name}"

    @classmethod
    def load(cls, path: str | Path, env: Environment = "dev") -> ProjectConfig:
        """Read the YAML file and merge shared settings with the chosen environment."""
        raw = yaml.safe_load(Path(path).read_text())
        environments = raw.pop("environments")
        if env not in environments:
            raise ValueError(f"Unknown environment '{env}'. Expected one of {sorted(environments)}")
        return cls(env=env, **environments[env], **raw)
