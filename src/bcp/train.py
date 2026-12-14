"""Train baseline + XGBoost, track everything in MLflow, register the winner."""
from __future__ import annotations

import json

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from bcp import config
from bcp.features import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_table
from bcp.metrics import evaluate

# xgboost classes are safe to deserialize; mlflow (skops format) needs them whitelisted
TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


def build_pipeline(model, scale: bool = False) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def main() -> dict:
    config.ensure_dirs()
    df = load_table("gold.training_set")
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=config.SEED)
    # No class re-weighting on purpose: we want calibrated probabilities, because the business
    # uses them as real churn likelihoods (risk bands, expected-loss calculations).

    candidates = {
        "logreg_baseline": build_pipeline(
            LogisticRegression(max_iter=2000), scale=True),
        "xgboost": build_pipeline(XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="auc",
            random_state=config.SEED)),
    }

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment("bank_churn")
    results = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    for name, pipe in candidates.items():
        with mlflow.start_run(run_name=name):
            cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
            pipe.fit(X_tr, y_tr)
            m = evaluate(y_te, pipe.predict_proba(X_te)[:, 1])
            m["cv_auc_mean"] = round(float(cv_auc.mean()), 4)
            m["cv_auc_std"] = round(float(cv_auc.std()), 4)
            mlflow.log_params({"model": name, "n_train": len(X_tr),
                               **{k: v for k, v in pipe.named_steps["model"].get_params().items()
                                  if isinstance(v, (int, float, str)) and v is not None}})
            mlflow.log_metrics(m)
            info = mlflow.sklearn.log_model(pipe, name="model", input_example=X_te.head(3),
                                     skops_trusted_types=TRUSTED_TYPES)
            results[name] = {"metrics": m, "model_uri": info.model_uri, "pipe": pipe}
            print(f"{name:16s} {m}")

    best_name = max(results, key=lambda k: results[k]["metrics"]["auc"])
    best = results[best_name]
    mv = mlflow.register_model(best["model_uri"], config.MODEL_NAME)
    mlflow.MlflowClient().set_registered_model_alias(config.MODEL_NAME, "champion", mv.version)
    print(f"champion: {best_name} -> {config.MODEL_NAME} v{mv.version}")

    # Local copies so the API / monitoring work without an MLflow server.
    joblib.dump(best["pipe"], config.ARTIFACTS / "model.joblib")
    X_tr.to_parquet(config.ARTIFACTS / "reference_features.parquet", index=False)
    importances = _feature_importance(best["pipe"])
    meta = {"model": best_name, "version": int(mv.version), "metrics": best["metrics"],
            "features": FEATURES, "top_features": importances[:10]}
    (config.ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _feature_importance(pipe: Pipeline) -> list[list]:
    names = pipe.named_steps["pre"].get_feature_names_out()
    model = pipe.named_steps["model"]
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        imp = np.abs(model.coef_[0])
    order = np.argsort(-imp)
    return [[str(names[i]).split("__", 1)[1], round(float(imp[i]), 4)] for i in order]


if __name__ == "__main__":
    main()
