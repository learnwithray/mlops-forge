# scripts/check_connection.py
"""Smoke test: can this machine reach Databricks serverless and Unity Catalog?"""

from mlops_forge.spark import get_spark


def main() -> None:
    spark = get_spark()
    me = spark.sql("SELECT current_user() AS user").first()["user"]
    catalogs = [row["catalog"] for row in spark.sql("SHOW CATALOGS").collect()]

    print(f"Connected as: {me}")
    for env in ("dev", "sit", "prd"):
        name = f"mlops_{env}"
        print(f"  {'OK     ' if name in catalogs else 'MISSING'} {name}")


if __name__ == "__main__":
    main()
