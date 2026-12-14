"""Lightweight data-quality checks (same idea as Great Expectations, no extra dependency).

Each check returns a CheckResult; `hard` failures stop the pipeline, soft ones are
logged and the bad rows quarantined.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class CheckResult:
    name: str
    passed: bool
    failed_rows: int
    hard: bool = True

    def __str__(self) -> str:
        status = "PASS" if self.passed else ("FAIL" if self.hard else "WARN")
        return f"[{status}] {self.name} (failed rows: {self.failed_rows})"


def expect_columns(df: pd.DataFrame, cols: list[str], name: str) -> CheckResult:
    missing = [c for c in cols if c not in df.columns]
    return CheckResult(f"{name}: required columns {missing or 'ok'}", not missing, len(missing))


def expect_unique(df: pd.DataFrame, col: str, hard: bool = True) -> CheckResult:
    n = int(df[col].duplicated().sum())
    return CheckResult(f"{col} unique", n == 0, n, hard)


def expect_not_null(df: pd.DataFrame, col: str, hard: bool = True) -> CheckResult:
    n = int(df[col].isna().sum())
    return CheckResult(f"{col} not null", n == 0, n, hard)


def expect_in_set(df: pd.DataFrame, col: str, allowed: set, hard: bool = True) -> CheckResult:
    n = int((~df[col].dropna().isin(allowed)).sum())
    return CheckResult(f"{col} in {sorted(allowed)}", n == 0, n, hard)


def expect_between(df: pd.DataFrame, col: str, lo, hi, hard: bool = True) -> CheckResult:
    n = int((~df[col].between(lo, hi)).sum())
    return CheckResult(f"{col} between {lo} and {hi}", n == 0, n, hard)


def raise_on_hard_failures(results: list[CheckResult]) -> None:
    for r in results:
        print(r)
    bad = [r for r in results if not r.passed and r.hard]
    if bad:
        raise ValueError("Data quality gate failed: " + "; ".join(r.name for r in bad))
