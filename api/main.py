"""Real-time inference service. Run: uvicorn api.main:app --port 8000  (docs at /docs)."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bcp import config
from bcp.features import FEATURES
from bcp.score import risk_band

app = FastAPI(title="Bank Churn Scoring API", version="1.0")


class CustomerFeatures(BaseModel):
    age: int = Field(ge=18, le=100)
    segment: Literal["mass", "affluent", "private", "sme"]
    city: str
    tenure_months: int = Field(ge=0)
    n_products: int = Field(ge=1)
    has_salary_account: int = Field(ge=0, le=1)
    monthly_income_try: float = Field(ge=0)
    complaints_last_6m: int = Field(ge=0)
    recency_days: int = Field(ge=0)
    frequency_total: int = Field(ge=0)
    monetary_total: float = Field(ge=0)
    tx_last_3m: int = Field(ge=0)
    tx_prev_3m: int = Field(ge=0)
    tx_trend_ratio: float
    volume_trend_ratio: float
    mobile_share: float = Field(ge=0, le=1)
    n_channels: int = Field(ge=0)
    n_tx_types: int = Field(ge=0)
    salary_tx_count: int = Field(ge=0)
    activity_slope: float


class Prediction(BaseModel):
    churn_probability: float
    risk_band: str
    model_version: int


@lru_cache
def _model():
    return joblib.load(config.ARTIFACTS / "model.joblib")


@lru_cache
def _meta() -> dict:
    return json.loads((config.ARTIFACTS / "model_meta.json").read_text())


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": _meta()["model"], "version": _meta()["version"]}


@app.post("/predict", response_model=Prediction)
def predict(c: CustomerFeatures) -> Prediction:
    p = float(_model().predict_proba(pd.DataFrame([c.model_dump()])[FEATURES])[0, 1])
    return Prediction(churn_probability=round(p, 4), risk_band=risk_band(p), model_version=_meta()["version"])


@app.get("/customers/{customer_id}/score")
def customer_score(customer_id: int) -> dict:
    """Latest batch score for a customer (what a CRM screen would call)."""
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        row = con.execute("select * from gold.churn_scores where customer_id = ?", [customer_id]).df()
    if row.empty:
        raise HTTPException(404, "customer not scored")
    rec = row.iloc[0].to_dict()
    rec["scored_at"] = str(rec["scored_at"])
    return rec
