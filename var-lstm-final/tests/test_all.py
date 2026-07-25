"""
test_all.py — quick sanity tests for the project.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classical_var import historical_var, ewma_volatility, parametric_var_ewma, expected_shortfall
from src.backtest import kupiec_test, christoffersen_test


def _toy_returns(n=1500, sigma=0.012, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(rng.normal(0, sigma, n), index=dates)


def test_historical_var_positive():
    r = _toy_returns()
    v = historical_var(r, 0.99, 250).dropna()
    assert (v > 0).all()


def test_var99_greater_than_var95():
    r = _toy_returns()
    v99 = historical_var(r, 0.99, 250).dropna()
    v95 = historical_var(r, 0.95, 250).dropna()
    assert (v99 > v95).mean() > 0.95


def test_ewma_recovers_constant_sigma():
    true_sigma = 0.02
    r = _toy_returns(n=3000, sigma=true_sigma)
    e = ewma_volatility(r, 0.94).tail(500).mean()
    assert abs(e - true_sigma) / true_sigma < 0.15


def test_parametric_breach_rate_reasonable():
    r = _toy_returns(n=5000, sigma=0.015)
    v = parametric_var_ewma(r, 0.99, 0.94).dropna()
    a = pd.concat([v.rename("v"), r.rename("r")], axis=1).dropna()
    rate = ((-a["r"]) > a["v"]).mean()
    assert 0.005 < rate < 0.025


def test_es_at_least_var():
    r = _toy_returns(n=2000)
    v = historical_var(r, 0.99, 250).dropna()
    e = expected_shortfall(r, 0.99, 250).dropna()
    common = v.index.intersection(e.index)
    assert (e.loc[common] >= v.loc[common]).mean() > 0.95


def test_kupiec_well_calibrated_passes():
    rng = np.random.default_rng(42)
    breaches = (rng.random(2000) < 0.01).astype(int)
    _, p = kupiec_test(breaches, 0.99)
    assert p > 0.05


def test_kupiec_under_conservative_fails():
    rng = np.random.default_rng(42)
    breaches = (rng.random(2000) < 0.05).astype(int)
    _, p = kupiec_test(breaches, 0.99)
    assert p < 0.05


def test_christoffersen_clustering_fails():
    breaches = np.zeros(2000, dtype=int)
    breaches[300:320] = 1     # 20 consecutive breaches → clustering
    _, p_ind, _, _ = christoffersen_test(breaches, 0.99)
    assert p_ind < 0.05


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
