"""Batch inference: score every customer, write results back to the warehouse (gold.churn_scores)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import duckdb
import joblib
import pandas as pd

from bcp import config
from bcp.features import FEATURES, load_table


def risk_band(p: float) -> str:
    return "high" if p >= 0.5 else "medium" if p >= 0.2 else "low"


def main() -> pd.DataFrame:
    model = joblib.load(config.ARTIFACTS / "model.joblib")
    meta = json.loads((config.ARTIFACTS / "model_meta.json").read_text())
    feats = load_table("gold.customer_features")
    feats = feats[feats["frequency_total"] > 0]

    out = feats[["customer_id", "segment", "city"]].copy()
    out["churn_probability"] = model.predict_proba(feats[FEATURES])[:, 1].round(4)
    out["risk_band"] = out["churn_probability"].map(risk_band)
    out["model_version"] = meta["version"]
    out["scored_at"] = datetime.now(timezone.utc).replace(tzinfo=None)

    with duckdb.connect(str(config.WAREHOUSE)) as con:
        con.register("scores", out)
        con.execute("create or replace table gold.churn_scores as select * from scores")
    # Keep the scored feature snapshot for drift monitoring.
    feats[FEATURES].to_parquet(config.ARTIFACTS / "current_features.parquet", index=False)
    print(out["risk_band"].value_counts().to_string())
    return out


if __name__ == "__main__":
    main()
