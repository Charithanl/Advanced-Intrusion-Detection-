from __future__ import annotations


def describe_spark_path() -> str:
    """
    Keep Spark optional for the MVP.
    This function gives you a clean talking point for the report and future work.
    """

    return (
        "Spark preprocessing is optional in this MVP. When PySpark is installed, "
        "the data cleaning, feature engineering, and distributed batch scoring "
        "steps can be migrated from pandas to Spark DataFrames."
    )
