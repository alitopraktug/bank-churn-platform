"""End-to-end: pipeline output, API and RAG on a freshly built small warehouse."""
import json

import duckdb


def test_warehouse_and_model(pipeline):
    from bcp import config
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        n, rate = con.execute("select count(*), avg(churned) from gold.training_set").fetchone()
        scored = con.execute("select count(*) from gold.churn_scores").fetchone()[0]
    assert n > 1000 and 0.02 < rate < 0.4
    assert scored == n
    meta = json.loads((config.ARTIFACTS / "model_meta.json").read_text())
    assert meta["metrics"]["auc"] > 0.7  # model must beat random by a wide margin


def test_api(pipeline):
    from fastapi.testclient import TestClient

    from api.main import app
    from bcp import config
    from bcp.features import FEATURES
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    with duckdb.connect(str(config.WAREHOUSE), read_only=True) as con:
        row = con.sql("select * from gold.customer_features where frequency_total > 0 limit 1").df()
    payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in row[FEATURES].iloc[0].items()}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200 and 0 <= r.json()["churn_probability"] <= 1
    cid = int(row["customer_id"].iloc[0])
    assert client.get(f"/customers/{cid}/score").status_code == 200
    assert client.get("/customers/1/score").status_code == 404
    bad = {**payload, "segment": "vip"}
    assert client.post("/predict", json=bad).status_code == 422


def test_rag_retrieval(pipeline):
    from bcp.genai import rag
    assert rag.hit_rate(rag.EVAL_SET, k=3) >= 0.75
