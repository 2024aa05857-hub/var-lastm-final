"""
portfolios.py
==============
Generates synthetic portfolios from NIFTY 50 constituents.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SECTOR_MAP = {
    "RELIANCE.NS": "Energy", "TCS.NS": "IT", "HDFCBANK.NS": "Financials",
    "INFY.NS": "IT", "ICICIBANK.NS": "Financials", "HINDUNILVR.NS": "Consumer",
    "ITC.NS": "Consumer", "LT.NS": "Industrials", "SBIN.NS": "Financials",
    "BHARTIARTL.NS": "Telecom",
}


@dataclass
class Portfolio:
    name: str
    scheme: str
    weights: pd.Series
    initial_value: float = 10_000_000.0

    def returns(self, prices: pd.DataFrame) -> pd.Series:
        common = self.weights.index.intersection(prices.columns)
        w = self.weights[common] / self.weights[common].sum()
        return prices[common].pct_change().fillna(0.0).dot(w).rename(self.name)

    def value_series(self, prices: pd.DataFrame) -> pd.Series:
        return self.initial_value * (1 + self.returns(prices)).cumprod()


def generate_portfolios(prices: pd.DataFrame, config: dict, seed: int = 42) -> List[Portfolio]:
    rng = np.random.default_rng(seed)
    schemes = config["portfolios"]["schemes"]
    count_per_scheme = max(1, config["portfolios"]["count"] // len(schemes))
    initial = config["portfolios"]["initial_value"]
    available = [t for t in config["data"]["constituents"] if t in prices.columns]

    portfolios: List[Portfolio] = []
    for scheme in schemes:
        for i in range(count_per_scheme):
            n_holdings = rng.integers(5, min(11, len(available) + 1))
            chosen = sorted(rng.choice(available, size=n_holdings, replace=False).tolist())

            if scheme == "equal_weight":
                w = pd.Series([1.0 / n_holdings] * n_holdings, index=chosen)
            elif scheme == "market_cap_weight":
                # Use recent average price as a cap proxy (documented approximation)
                recent = prices[chosen].tail(60).mean()
                w = recent / recent.sum()
            elif scheme == "sector_tilted":
                tilt_sectors = ["Financials", "IT", "Consumer", "Energy"]
                tilt = tilt_sectors[i % len(tilt_sectors)]
                sectors = pd.Series({t: SECTOR_MAP.get(t, "Other") for t in chosen})
                raw = pd.Series(1.0, index=chosen)
                raw[sectors == tilt] *= 2.0
                w = raw / raw.sum()
            else:
                raise ValueError(f"Unknown scheme: {scheme}")

            portfolios.append(Portfolio(
                name=f"{scheme}_{i + 1:02d}", scheme=scheme,
                weights=w, initial_value=initial,
            ))
    log.info("Generated %d portfolios across %d schemes", len(portfolios), len(schemes))
    return portfolios
