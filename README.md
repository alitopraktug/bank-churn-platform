# Bank Churn & Retention Platform

[![CI](https://github.com/alitopraktug/bank-churn-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/alitopraktug/bank-churn-platform/actions/workflows/ci.yml)

End-to-end **data + AI platform** for a retail bank: transaction-level data goes in, a monitored
churn model, a scoring API and GenAI assistants come out. Built to mirror a real analytics
consulting engagement (banking / telco / retail) and to run **on-prem** (Docker, DuckDB, no
external services required) or in the cloud.

```
 Core banking export (CSV)                                  ┌──────────────────────────┐
        │                                                   │  Airflow (monthly DAG)   │
        ▼                                                   └──────────────────────────┘
 [Landing] ──quality gate──▶ [Bronze] parquet, partitioned by month
                                │
                     dbt (DuckDB lakehouse) + 15 data tests
                                ▼
        [Silver] stg_customers, stg_transactions (typed, clean)
                                ▼
        [Gold]  dim_customer, fct_monthly_activity  (star schema)
                customer_features (point-in-time RFM, trends, window functions)
                churn_labels, training_set
                                ▼
        Train: LogReg baseline vs XGBoost ─▶ MLflow (tracking, registry, "champion" alias)
                                ▼
        Batch scoring ─▶ gold.churn_scores        Real-time: FastAPI /predict
                                ▼
        Monitoring: PSI per feature + score ─▶ retrain branch in Airflow
                                ▼
        GenAI: Text-to-SQL over gold (guarded, read-only) + RAG over policy docs
        UI: Streamlit (portfolio, ask-your-data, policy assistant, monitoring)
```

![UI](docs/screenshot.png)

## Results (synthetic data, 5,000 customers, ~1.07M transactions)

| Model | Holdout AUC | Gini | KS | PR-AUC | Lift @ top 10% | 5-fold CV AUC |
|---|---|---|---|---|---|---|
| **Logistic regression (champion)** | **0.840** | 0.68 | 0.54 | 0.41 | 4.6x | 0.830 ± 0.007 |
| XGBoost | 0.814 | 0.63 | 0.48 | 0.42 | 4.6x | 0.829 ± 0.019 |

The simpler model won: same lift, more stable across folds, easier to explain to model risk.
Calling the top 10% of scored customers finds **4.6x more churners than random targeting**.
RAG retrieval hit@3 on the evaluation set: **100% (8/8)**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest httpx ruff

make all        # generate → ingest → dbt build → train → score → monitor
make kb         # index the knowledge base for RAG
make test       # 15 tests, incl. an end-to-end pipeline run
make api        # http://localhost:8000/docs
make app        # http://localhost:8501
make drift-demo # simulate a shifted month → monitoring recommends retraining
mlflow ui --backend-store-uri sqlite:///data/mlflow.db   # experiment tracking
```

Full stack with Airflow + MLflow server + API + UI:

```bash
docker compose up --build
```

Set `ANTHROPIC_API_KEY` to enable the LLM parts (text-to-SQL answers, RAG answers).
Without it, retrieval and everything else still works.

## Design decisions

- **Point-in-time features, no leakage.** Features use only data before the cutoff; the label is
  "no transactions in the following 3 months".
- **Quality gate in two levels.** Hard failures (schema, unknown segment) stop the pipeline;
  soft ones (duplicate tx_id, missing channel) are fixed and logged, as real exports are dirty.
- **Calibrated probabilities.** No class re-weighting, so scores can be used as real probabilities
  for risk bands and campaign ROI.
- **PSI monitoring.** The standard metric used by bank model-validation teams; Airflow branches
  to retraining when any feature or the score exceeds PSI 0.2.
- **Safe text-to-SQL.** Single SELECT only, gold schema only, no file-reading functions,
  read-only connection, automatic LIMIT. Covered by tests.
- **On-prem friendly RAG.** Embeddings (LSA) and the vector search (DuckDB `array_cosine_similarity`)
  run locally, so no customer or policy text leaves the bank. A neural embedding model can be
  swapped in by replacing one class.

## Project layout

```
src/bcp/        generate, ingest (+quality), features, train, score, monitor, genai/
dbt/            silver + gold models, tests
dags/           Airflow DAG with drift-based retrain branch
api/            FastAPI scoring service
app/            Streamlit UI
docs/kb/        documents indexed for RAG
tests/          unit + end-to-end tests
```

## License

Released under the [MIT License](LICENSE).
