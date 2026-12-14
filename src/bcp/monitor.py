"""Model monitoring: Population Stability Index (PSI) per feature + score drift.

PSI < 0.1 stable | 0.1-0.2 moderate shift | > 0.2 significant shift -> retrain.
This is the standard metric in bank model-risk / validation teams.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from bcp import config
from bcp.features import CATEGORICAL, FEATURES, NUMERIC


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, c)


def _psi(r: np.ndarray, c: np.ndarray, eps: float = 1e-4) -> float:
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(psi: float) -> str:
    return "stable" if psi < 0.1 else "moderate" if psi < config.PSI_ALERT else "ALERT"


def main() -> dict:
    ref = pd.read_parquet(config.ARTIFACTS / "reference_features.parquet")
    cur = pd.read_parquet(config.ARTIFACTS / "current_features.parquet")
    model = joblib.load(config.ARTIFACTS / "model.joblib")

    features = {}
    for f in NUMERIC:
        features[f] = round(psi_numeric(ref[f], cur[f]), 4)
    for f in CATEGORICAL:
        features[f] = round(psi_categorical(ref[f], cur[f]), 4)
    score_psi = psi_numeric(pd.Series(model.predict_proba(ref[FEATURES])[:, 1]),
                            pd.Series(model.predict_proba(cur[FEATURES])[:, 1]))

    drifted = sorted([f for f, v in features.items() if v >= config.PSI_ALERT], key=lambda f: -features[f])
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_reference": len(ref), "n_current": len(cur),
        "score_psi": round(score_psi, 4), "score_status": status(score_psi),
        "drifted_features": drifted,
        "retrain_recommended": bool(drifted) or score_psi >= config.PSI_ALERT,
        "feature_psi": dict(sorted(features.items(), key=lambda kv: -kv[1])),
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS / "drift_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"score PSI={report['score_psi']} ({report['score_status']}), drifted={drifted}, "
          f"retrain={report['retrain_recommended']} -> {path}")
    return report


if __name__ == "__main__":
    main()
