import numpy as np
import pandas as pd
import pytest

from bcp.metrics import evaluate, ks_statistic, lift_at
from bcp.monitor import psi_categorical, psi_numeric
from bcp.quality import expect_in_set, expect_unique, raise_on_hard_failures


def test_quality_gate_blocks_hard_failures():
    df = pd.DataFrame({"id": [1, 1, 2], "seg": ["a", "b", "zzz"]})
    assert not expect_unique(df, "id").passed
    with pytest.raises(ValueError):
        raise_on_hard_failures([expect_in_set(df, "seg", {"a", "b"})])
    raise_on_hard_failures([expect_unique(df, "id", hard=False)])  # soft: must not raise


def test_metrics_perfect_and_random():
    y = np.array([0] * 90 + [1] * 10)
    perfect = y.astype(float)
    m = evaluate(y, perfect)
    assert m["auc"] == 1.0 and m["gini"] == 1.0
    assert ks_statistic(y, perfect) == pytest.approx(1.0)
    assert lift_at(y, perfect, 0.1) == pytest.approx(10.0)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(ref, pd.Series(rng.normal(0, 1, 5000))) < 0.1
    assert psi_numeric(ref, pd.Series(rng.normal(1, 1, 5000))) > 0.2
    a = pd.Series(["x"] * 50 + ["y"] * 50)
    assert psi_categorical(a, pd.Series(["x"] * 90 + ["y"] * 10)) > 0.2
