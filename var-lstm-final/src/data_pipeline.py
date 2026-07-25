"""
data_pipeline.py
=================
Fetches NIFTY 50 + India VIX + constituent prices. Caches as parquet.
Falls back to realistic synthetic data when yfinance is unavailable
(sandbox / offline environments) so the rest of the pipeline remains runnable.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s"
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# -----------------------------------------------------------------------------
# Real fetch (yfinance)
# -----------------------------------------------------------------------------
def _try_yfinance_fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Attempt yfinance download; raises on any failure for the caller to handle."""
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise ValueError(f"yfinance returned empty for {ticker}")
    return df


# -----------------------------------------------------------------------------
# Synthetic fallback — produces realistic NIFTY-50-like statistical properties
# -----------------------------------------------------------------------------
def _synthetic_nifty(start: str, end: str, seed: int = 42) -> pd.DataFrame:
    """
    Generates a NIFTY-50-like price series with:
      - GARCH(1,1)-style volatility clustering
      - A regime shift (mock COVID) and a smaller spike (mock 2024 election)
      - Annualised volatility around 16% and slight upward drift
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    # GARCH(1,1) parameters approximating Indian equity returns
    omega, alpha, beta = 0.00000080, 0.08, 0.91
    sigma2 = np.zeros(n)
    sigma2[0] = omega / max(1e-9, (1 - alpha - beta))
    eps = rng.standard_normal(n)
    rets = np.zeros(n)
    drift = 0.0004     # ~10% annualised drift
    for t in range(1, n):
        sigma2[t] = omega + alpha * (rets[t - 1] - drift) ** 2 + beta * sigma2[t - 1]
        rets[t] = drift + np.sqrt(sigma2[t]) * eps[t]

    # Inject a COVID-like crash window if 2020-Mar in range
    covid_start = pd.Timestamp("2020-02-20")
    covid_end = pd.Timestamp("2020-04-10")
    mask = (dates >= covid_start) & (dates <= covid_end)
    if mask.any():
        rets[mask] = rets[mask] + rng.normal(-0.012, 0.020, mask.sum())

    # Inject a smaller 2024 election spike
    elec_start = pd.Timestamp("2024-06-03")
    elec_end = pd.Timestamp("2024-06-07")
    mask = (dates >= elec_start) & (dates <= elec_end)
    if mask.any():
        rets[mask] = rets[mask] + rng.normal(-0.005, 0.015, mask.sum())

    # Build OHLCV
    close = 10000 * np.exp(np.cumsum(rets))
    intraday = rng.uniform(0.003, 0.012, n)
    high = close * (1 + intraday)
    low = close * (1 - intraday)
    openp = close * (1 + rng.normal(0, 0.002, n))
    vol = rng.integers(1_000_000, 5_000_000, n)

    return pd.DataFrame(
        {"Open": openp, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def _synthetic_vix(nifty_close: pd.Series, seed: int = 43) -> pd.DataFrame:
    """
    Generates a synthetic India VIX correlated with NIFTY drawdowns:
      - Base level around 16
      - Spikes when NIFTY has recent negative returns
    """
    rng = np.random.default_rng(seed)
    returns = nifty_close.pct_change().fillna(0)
    rolling_neg = returns.rolling(10, min_periods=1).apply(
        lambda x: -x[x < 0].sum() * 100, raw=True
    ).fillna(0)
    vix = 14 + 1.8 * rolling_neg + rng.normal(0, 1.5, len(nifty_close))
    vix = vix.clip(lower=10, upper=90)
    return pd.DataFrame({"Close": vix.values}, index=nifty_close.index)


def _synthetic_constituent(base_price: float, dates: pd.DatetimeIndex,
                           nifty_returns: pd.Series, beta: float, seed: int) -> pd.Series:
    """A single-stock series with given beta to NIFTY and idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    idio = rng.normal(0, 0.012, len(dates))
    stock_rets = beta * nifty_returns.values + idio
    price = base_price * np.exp(np.cumsum(stock_rets))
    return pd.Series(price, index=dates)


# -----------------------------------------------------------------------------
# Cache helpers
# -----------------------------------------------------------------------------
def _cache_path(cache_dir: Path, ticker: str) -> Path:
    safe = ticker.replace("^", "").replace(".", "_").replace("&", "and")
    return cache_dir / f"{safe}.parquet"


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------
def fetch_index_and_vix(config: dict, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
    cache_dir = PROJECT_ROOT / config["data"]["cache_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    use_synth = config["data"].get("use_synthetic_on_failure", True)

    out: Dict[str, pd.DataFrame] = {}

    # ---- NIFTY 50
    nifty_file = _cache_path(cache_dir, config["data"]["index_ticker"])
    if nifty_file.exists() and not force_refresh:
        log.info("Loading NIFTY 50 from cache")
        out["nifty"] = pd.read_parquet(nifty_file)
    else:
        try:
            log.info("Fetching NIFTY 50 from yfinance ...")
            out["nifty"] = _try_yfinance_fetch(
                config["data"]["index_ticker"],
                config["data"]["start_date"], config["data"]["end_date"],
            )
            out["nifty"].to_parquet(nifty_file)
        except Exception as e:    # noqa: BLE001
            log.warning("yfinance failed (%s).", e)
            if not use_synth:
                raise
            log.warning("Falling back to SYNTHETIC NIFTY 50 data.")
            out["nifty"] = _synthetic_nifty(
                config["data"]["start_date"], config["data"]["end_date"]
            )
            out["nifty"].to_parquet(nifty_file)

    # ---- India VIX
    vix_file = _cache_path(cache_dir, config["data"]["vix_ticker"])
    if vix_file.exists() and not force_refresh:
        log.info("Loading India VIX from cache")
        out["vix"] = pd.read_parquet(vix_file)
    else:
        try:
            log.info("Fetching India VIX from yfinance ...")
            out["vix"] = _try_yfinance_fetch(
                config["data"]["vix_ticker"],
                config["data"]["start_date"], config["data"]["end_date"],
            )
            out["vix"].to_parquet(vix_file)
        except Exception as e:    # noqa: BLE001
            log.warning("yfinance failed (%s).", e)
            if not use_synth:
                raise
            log.warning("Falling back to SYNTHETIC India VIX data.")
            out["vix"] = _synthetic_vix(out["nifty"]["Close"])
            out["vix"].to_parquet(vix_file)

    return out


def fetch_constituents(config: dict, nifty: pd.DataFrame, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch (or synthesize) constituent close prices."""
    cache_dir = PROJECT_ROOT / config["data"]["cache_dir"]
    cache_file = cache_dir / "constituents_close.parquet"
    use_synth = config["data"].get("use_synthetic_on_failure", True)

    if cache_file.exists() and not force_refresh:
        log.info("Loading constituents from cache")
        return pd.read_parquet(cache_file)

    tickers = config["data"]["constituents"]
    series_list = []
    failed = []

    for t in tickers:
        try:
            df = _try_yfinance_fetch(t, config["data"]["start_date"], config["data"]["end_date"])
            series_list.append(df["Close"].rename(t))
        except Exception as e:    # noqa: BLE001
            log.warning("Skipping %s: %s", t, e)
            failed.append(t)

    if not series_list and use_synth:
        log.warning("yfinance unavailable. Generating SYNTHETIC constituents from NIFTY 50.")
        nifty_returns = nifty["Close"].pct_change().fillna(0)
        # Each ticker gets a different beta and base price for realism
        rng = np.random.default_rng(100)
        betas = rng.uniform(0.6, 1.4, len(tickers))
        bases = rng.uniform(500, 4000, len(tickers))
        for i, t in enumerate(tickers):
            series_list.append(
                _synthetic_constituent(bases[i], nifty.index, nifty_returns, betas[i], seed=200 + i).rename(t)
            )

    combined = pd.concat(series_list, axis=1).sort_index()
    combined.to_parquet(cache_file)
    log.info("Constituents ready: %d tickers, %d days", combined.shape[1], combined.shape[0])
    return combined


def load_data(force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
    """Convenience: returns dict with keys nifty, vix, constituents."""
    config = load_config()
    iv = fetch_index_and_vix(config, force_refresh=force_refresh)
    constituents = fetch_constituents(config, iv["nifty"], force_refresh=force_refresh)
    return {**iv, "constituents": constituents}


if __name__ == "__main__":
    data = load_data()
    log.info("NIFTY 50: %d rows, %s -> %s",
             len(data["nifty"]), data["nifty"].index[0].date(), data["nifty"].index[-1].date())
    log.info("India VIX: %d rows", len(data["vix"]))
    log.info("Constituents: %d tickers", data["constituents"].shape[1])
