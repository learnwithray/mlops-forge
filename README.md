# mlops-forge

Customer churn prediction, built as an end-to-end MLOps project on Databricks.

## Quick start

```bash
uv sync --extra dev --extra test      # create .venv with dev and test tools
uv run pre-commit install             # code-quality hooks on every commit
uv run python scripts/generate_data.py
uv run pytest                         # unit tests, no Spark needed
uv run python scripts/check_connection.py   # needs a Databricks CLI profile
```

## Layout

| Path | What it holds |
|---|---|
| `src/mlops_forge/` | The installable package |
| `notebooks/` | Thin notebooks that call the package |
| `scripts/` | Command-line entry points (jobs) |
| `sql/` | One-off Unity Catalog setup |
| `tests/` | pytest unit tests |
| `project_config.yml` | Settings for `dev`, `sit` and `prd` |
| `databricks.yml` | Asset Bundle targets |

## Environments

| Env | Catalog | Purpose |
|---|---|---|
| `dev` | `mlops_dev` | Development |
| `sit` | `mlops_sit` | System integration testing |
| `prd` | `mlops_prd` | Production |
