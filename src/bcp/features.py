"""Feature list shared by training, batch scoring, the API and monitoring (single source of truth)."""
import duckdb
import pandas as pd

from bcp import config

CATEGORICAL = ["segment", "city"]
NUMERIC = [
    "age", "tenure_months", "n_products", "has_salary_account", "monthly_income_try",
    "complaints_last_6m", "recency_days", "frequency_total", "monetary_total",
    "tx_last_3m", "tx_prev_3m", "tx_trend_ratio", "volume_trend_ratio",
    "mobile_share", "n_channels", "n_tx_types", "salary_tx_count", "activity_slope",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def load_table(table: str) -> pd.DataFrame:
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        return con.sql(f"select * from {table}").df()
