"""Synthetic core-banking export.

Simulates what a bank would hand over on a project: a customer master table and
12 months of transaction-level history. A hidden churn propensity drives
behaviour (declining activity, digital usage, complaints), so the signal must
be *engineered* from transactions rather than read off a column.
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from bcp import config

CITIES = ["Istanbul", "Ankara", "Izmir", "Adana", "Bursa", "Antalya", "Konya"]
SEGMENTS = ["mass", "affluent", "private", "sme"]
CHANNELS = ["mobile", "internet", "atm", "branch", "pos"]
TX_TYPES = ["card_spend", "transfer_out", "transfer_in", "salary", "bill_payment", "cash_withdrawal"]


def generate(n_customers: int = 5000, seed: int = config.SEED, drift: float = 0.0):
    """Return (customers, transactions). `drift` > 0 shifts behaviour to simulate a new month's data."""
    rng = np.random.default_rng(seed)
    ids = np.arange(100000, 100000 + n_customers)

    age = np.clip(rng.normal(41 + 6 * drift, 12, n_customers), 18, 85).astype(int)
    segment = rng.choice(SEGMENTS, n_customers, p=[0.62, 0.22, 0.04, 0.12])
    tenure = rng.integers(1, 240, n_customers)
    n_products = rng.choice([1, 2, 3, 4, 5], n_customers, p=[0.35, 0.3, 0.2, 0.1, 0.05])
    has_salary = rng.random(n_customers) < 0.45
    income = np.round(rng.lognormal(10.2, 0.55, n_customers) * (1 + 1.5 * (segment == "private")), -2)

    # Hidden churn propensity (logit). Short tenure, few products, no salary => higher risk.
    z = (-1.3 - 0.006 * tenure - 0.45 * (n_products - 1) - 1.0 * has_salary
         + 0.25 * (segment == "mass") + 0.4 * drift + rng.normal(0, 0.9, n_customers))
    churn_p = 1 / (1 + np.exp(-z))
    will_churn = rng.random(n_customers) < churn_p

    customers = pd.DataFrame({
        "customer_id": ids,
        "birth_year": 2026 - age,
        "city": rng.choice(CITIES, n_customers, p=[0.38, 0.14, 0.12, 0.08, 0.1, 0.1, 0.08]),
        "segment": segment,
        "tenure_months": tenure,
        "n_products": n_products,
        "has_salary_account": has_salary,
        "monthly_income_try": income,
        "complaints_last_6m": rng.poisson(0.4 + 0.5 * will_churn),
    })

    # Only some churners show a visible fade-out before leaving (realistic: many leave "suddenly"),
    # and some loyal customers have temporary dips that look like churn but aren't.
    visible_fade = will_churn & (rng.random(n_customers) < 0.55)
    fake_dip = ~will_churn & (rng.random(n_customers) < 0.12)
    rows = []
    base_rate = rng.gamma(2.0, 6.0, n_customers) + 3 * n_products
    mobile_pref = np.clip(rng.beta(2, 2, n_customers) + 0.2 * (age < 35) - 0.15 * will_churn, 0, 1)
    for m in range(1, config.N_MONTHS + 1):
        decay = np.ones(n_customers)
        # churners fade out from month 7 and stop entirely after the cutoff
        start = config.CUTOFF_MONTH - 3
        if m > start:
            decay[visible_fade] = np.maximum(0.15, 1 - 0.22 * (m - start))
            decay[fake_dip & (m <= config.CUTOFF_MONTH)] = rng.uniform(0.3, 0.8)
        decay[will_churn & (m > config.CUTOFF_MONTH)] = 0.0
        counts = rng.poisson(base_rate * decay)
        total = counts.sum()
        if total == 0:
            continue
        cust = np.repeat(ids, counts)
        idx = np.repeat(np.arange(n_customers), counts)
        day = rng.integers(1, 29, total)
        mob = rng.random(total) < mobile_pref[idx]
        channel = np.where(mob, "mobile", rng.choice(CHANNELS[1:], total))
        tx_type = rng.choice(TX_TYPES, total, p=[0.42, 0.18, 0.12, 0.05, 0.13, 0.10])
        amount = np.round(rng.lognormal(6.0, 1.1, total) * (1 + income[idx] / 60000), 2)
        amount = np.where(tx_type == "salary", np.round(income[idx], 2), amount)
        sign = np.where(np.isin(tx_type, ["transfer_in", "salary"]), 1, -1)
        rows.append(pd.DataFrame({
            "customer_id": cust,
            "tx_date": [date(2026, m, int(d)) for d in day],
            "amount_try": amount * sign,
            "channel": channel,
            "tx_type": tx_type,
        }))
    tx = pd.concat(rows, ignore_index=True)
    tx.insert(0, "tx_id", np.arange(1, len(tx) + 1))

    # Real exports are dirty: inject a few duplicates and nulls for the quality layer to catch.
    dup = tx.sample(frac=0.001, random_state=seed)
    tx = pd.concat([tx, dup], ignore_index=True)
    tx.loc[tx.sample(frac=0.0005, random_state=seed + 1).index, "channel"] = None
    return customers, tx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=5000)
    ap.add_argument("--drift", type=float, default=0.0)
    args = ap.parse_args()
    config.ensure_dirs()
    customers, tx = generate(args.customers, drift=args.drift)
    customers.to_csv(config.LANDING / "customers.csv", index=False)
    tx.to_csv(config.LANDING / "transactions.csv", index=False)
    print(f"landing: {len(customers):,} customers, {len(tx):,} transactions")


if __name__ == "__main__":
    main()
