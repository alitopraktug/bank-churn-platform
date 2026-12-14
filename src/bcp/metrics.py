"""Credit-risk / marketing style metrics that banks actually ask for."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov: max distance between the score CDFs of the two classes."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def lift_at(y_true, y_score, top_frac: float = 0.1) -> float:
    """How many times more churners we find in the top X% than by random targeting."""
    y_true = np.asarray(y_true)
    n = max(1, int(len(y_true) * top_frac))
    top = np.argsort(-np.asarray(y_score))[:n]
    return float(y_true[top].mean() / max(y_true.mean(), 1e-9))


def evaluate(y_true, y_score) -> dict:
    auc = roc_auc_score(y_true, y_score)
    return {
        "auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "ks": round(ks_statistic(y_true, y_score), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "lift_top10": round(lift_at(y_true, y_score, 0.1), 2),
    }
