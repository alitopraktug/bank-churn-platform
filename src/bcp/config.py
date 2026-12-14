"""Central paths and settings. Everything can be overridden with env vars."""
import os
from pathlib import Path

ROOT = Path(os.getenv("BCP_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.getenv("BCP_DATA", ROOT / "data"))

LANDING = DATA / "landing"      # raw exports from the core banking system (CSV)
BRONZE = DATA / "bronze"        # raw but typed, partitioned parquet
WAREHOUSE = DATA / "warehouse.duckdb"  # silver / gold built by dbt
ARTIFACTS = DATA / "artifacts"  # model + reference data for monitoring
REPORTS = DATA / "reports"

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{DATA / 'mlflow.db'}")
MODEL_NAME = "bank_churn_model"

# Observation window ends at CUTOFF; churn = no activity in the 3 months after.
N_MONTHS = 12
CUTOFF_MONTH = 9
SEED = int(os.getenv("BCP_SEED", "42"))

PSI_ALERT = 0.2  # industry rule of thumb: >0.2 = significant shift


def ensure_dirs() -> None:
    for p in (LANDING, BRONZE, ARTIFACTS, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
