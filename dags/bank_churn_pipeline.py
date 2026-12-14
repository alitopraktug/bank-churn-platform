"""Airflow DAG: monthly end-to-end run.

ingest (quality gate) -> dbt build (silver/gold + tests) -> batch score -> monitor drift
-> retrain only if drift is detected (branching), then re-score with the new model.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.operators.bash import BashOperator

PROJECT = os.getenv("BCP_ROOT", "/opt/project")
ENV = {"PYTHONPATH": f"{PROJECT}/src", "BCP_ROOT": PROJECT, "BCP_DATA": f"{PROJECT}/data",
       "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
       "PATH": os.environ.get("PATH", "")}

default_args = {"owner": "data-eng", "retries": 2, "retry_delay": timedelta(minutes=5)}


@dag(schedule="0 6 1 * *", start_date=datetime(2026, 1, 1), catchup=False,
     default_args=default_args, tags=["churn", "mlops"], max_active_runs=1)
def bank_churn_pipeline():
    ingest = BashOperator(task_id="ingest_bronze", bash_command=f"cd {PROJECT} && python -m bcp.ingest", env=ENV)
    transform = BashOperator(task_id="dbt_build",
                             bash_command=f"cd {PROJECT}/dbt && dbt build --profiles-dir .", env=ENV)
    score = BashOperator(task_id="batch_score", bash_command=f"cd {PROJECT} && python -m bcp.score", env=ENV)
    monitor = BashOperator(task_id="monitor_drift", bash_command=f"cd {PROJECT} && python -m bcp.monitor", env=ENV)

    @task.branch
    def needs_retrain() -> str:
        report = json.loads(open(f"{PROJECT}/data/reports/drift_report.json").read())
        return "retrain" if report["retrain_recommended"] else "no_retrain"

    retrain = BashOperator(task_id="retrain",
                           bash_command=f"cd {PROJECT} && python -m bcp.train && python -m bcp.score", env=ENV)
    no_retrain = BashOperator(task_id="no_retrain", bash_command="echo 'model stable, nothing to do'")

    ingest >> transform >> score >> monitor >> needs_retrain() >> [retrain, no_retrain]


bank_churn_pipeline()
