"""
classical_var.py
=================
Three classical VaR estimators:
  1. Historical VaR — empirical quantile
  2. Parametric VaR with EWMA volatility
  3. Expected Shortfall (CVaR)

All return POSITIVE loss magnitudes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# -----------------------------------------------------------------------------
# 1. Historical VaR
# -----------------------------------------------------------------------------
def historical_var(returns: pd.Series, confidence: float = 0.99, window: int = 250) -> pd.Series:
    """Empirical (1-confidence) quantile over a rolling window."""
    alpha = 1.0 - confidence
    return (-returns.shift(1).rolling(window).quantile(alpha)).rename(f"hist_var_{int(confidence * 100)}")


# -----------------------------------------------------------------------------
# 2. EWMA volatility + Parametric VaR
# -----------------------------------------------------------------------------
def ewma_volatility(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA volatility: σ²_t = λ σ²_{t-1} + (1-λ) r²_{t-1}."""
    r2 = returns.fillna(0.0).pow(2).values
    var = np.zeros_like(r2)
    var[0] = r2[:30].mean() if len(r2) >= 30 else r2.mean()
    for i in range(1, len(r2)):
        var[i] = lam * var[i - 1] + (1 - lam) * r2[i]
    return pd.Series(np.sqrt(var), index=returns.index, name="ewma_vol")


def parametric_var_ewma(returns: pd.Series, confidence: float = 0.99, lam: float = 0.94) -> pd.Series:
    """VaR = z × σ_EWMA, assuming Normal returns."""
    z = stats.norm.ppf(confidence)
    sigma = ewma_volatility(returns, lam=lam).shift(1)
    return (z * sigma).rename(f"param_var_{int(confidence * 100)}")


# -----------------------------------------------------------------------------
# 3. Expected Shortfall (CVaR)
# -----------------------------------------------------------------------------
def expected_shortfall(returns: pd.Series, confidence: float = 0.99, window: int = 250) -> pd.Series:
    """Mean of historical losses in the (1-confidence) tail, rolling."""
    alpha = 1.0 - confidence

    def _es(w):
        if len(w) == 0 or np.all(np.isnan(w)):
            return np.nan
        cutoff = np.quantile(w, alpha)
        tail = w[w <= cutoff]
        return -tail.mean() if len(tail) else np.nan

    return returns.shift(1).rolling(window).apply(_es, raw=True).rename(
        f"es_{int(confidence * 100)}"
    )


# -----------------------------------------------------------------------------
# Convenience: all three at once
# -----------------------------------------------------------------------------
def all_classical_baselines(returns: pd.Series, confidence: float = 0.99,
                             window: int = 250, ewma_lam: float = 0.94) -> pd.DataFrame:
    return pd.concat([
        historical_var(returns, confidence=confidence, window=window),
        parametric_var_ewma(returns, confidence=confidence, lam=ewma_lam),
        expected_shortfall(returns, confidence=confidence, window=window),
    ], axis=1)
