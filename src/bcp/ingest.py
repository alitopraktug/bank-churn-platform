"""Landing (CSV) -> Bronze (typed, de-duplicated, month-partitioned parquet) with a quality gate."""
from __future__ import annotations

import shutil

import pandas as pd

from bcp import config
from bcp.generate import CHANNELS, SEGMENTS, TX_TYPES
from bcp.quality import (
    expect_between,
    expect_columns,
    expect_in_set,
    expect_not_null,
    expect_unique,
    raise_on_hard_failures,
)

CUSTOMER_COLS = ["customer_id", "birth_year", "city", "segment", "tenure_months", "n_products",
                 "has_salary_account", "monthly_income_try", "complaints_last_6m"]
TX_COLS = ["tx_id", "customer_id", "tx_date", "amount_try", "channel", "tx_type"]


def ingest_customers() -> pd.DataFrame:
    df = pd.read_csv(config.LANDING / "customers.csv")
    raise_on_hard_failures([
        expect_columns(df, CUSTOMER_COLS, "customers"),
        expect_unique(df, "customer_id"),
        expect_not_null(df, "customer_id"),
        expect_in_set(df, "segment", set(SEGMENTS)),
        expect_between(df, "birth_year", 1900, 2010),
    ])
    out = config.BRONZE / "customers"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    df.to_parquet(out / "customers.parquet", index=False)
    return df


def ingest_transactions() -> pd.DataFrame:
    df = pd.read_csv(config.LANDING / "transactions.csv", parse_dates=["tx_date"])
    results = [
        expect_columns(df, TX_COLS, "transactions"),
        expect_not_null(df, "customer_id"),
        expect_in_set(df, "tx_type", set(TX_TYPES)),
        # duplicates and missing channels are expected in real exports: warn + fix, don't stop
        expect_unique(df, "tx_id", hard=False),
        expect_not_null(df, "channel", hard=False),
        expect_in_set(df, "channel", set(CHANNELS), hard=False),
    ]
    raise_on_hard_failures(results)

    before = len(df)
    df = df.drop_duplicates(subset="tx_id")
    df["channel"] = df["channel"].fillna("unknown")
    print(f"bronze: removed {before - len(df)} duplicate rows, filled missing channels")

    df["tx_month"] = df["tx_date"].dt.strftime("%Y-%m")
    out = config.BRONZE / "transactions"
    shutil.rmtree(out, ignore_errors=True)
    df.to_parquet(out, partition_cols=["tx_month"], index=False)  # hive-style partitions
    return df


def main() -> None:
    config.ensure_dirs()
    c = ingest_customers()
    t = ingest_transactions()
    print(f"bronze: {len(c):,} customers, {len(t):,} transactions -> {config.BRONZE}")


if __name__ == "__main__":
    main()
