"""Run the whole pipeline once on a small dataset in a temp dir; tests share it."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    env = {**os.environ, "BCP_DATA": str(data), "PYTHONPATH": str(ROOT / "src"),
           "MLFLOW_TRACKING_URI": f"sqlite:///{data}/mlflow.db",
           "MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "true"}
    py = sys.executable
    steps = [[py, "-m", "bcp.generate", "--customers", "1500"], [py, "-m", "bcp.ingest"],
             ["dbt", "build", "--profiles-dir", "."], [py, "-m", "bcp.train"],
             [py, "-m", "bcp.score"], [py, "-m", "bcp.monitor"], [py, "-m", "bcp.genai.rag", "--build"]]
    for cmd in steps:
        cwd = ROOT / "dbt" if cmd[0] == "dbt" else ROOT
        subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True)
    os.environ.update({k: env[k] for k in ("BCP_DATA", "MLFLOW_TRACKING_URI")})
    # config reads env at import time: reload so in-process tests point at the temp data
    import importlib

    import bcp.config
    importlib.reload(bcp.config)
    return data
