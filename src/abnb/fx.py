"""Exchange rates (ECB reference rates, data/fx_ecb.csv) and FX-move helpers.

Sign convention: a POSITIVE FX move means foreign currencies gained against the USD (the
dollar weakened), which raises Airbnb's USD-reported revenue (a tailwind).
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import DATA

# Two measures. The BASKET is the base case: an equal-weight basket of the main non-USD
# currencies (equal weights because Airbnb does not disclose its currency mix). It explains the
# FX effect Airbnb reports (revenue growth minus ex-FX growth) far better than EUR/USD alone:
# R^2 0.65 vs 0.15 over Q1'24-Q3'26 (see outside_view.pass_through). EUR/USD alone is kept as
# a robustness check and for readable trigger levels.
BASKET = {"EUR": 1, "GBP": 1, "CAD": 1, "AUD": 1, "MXN": 1, "JPY": 1, "BRL": 1}


@lru_cache(maxsize=1)
def usd_per_unit() -> pd.DataFrame:
    """Daily USD value of one unit of each currency (columns), business days."""
    d = pd.read_csv(DATA / "fx_ecb.csv", parse_dates=["date"])
    w = d.pivot(index="date", columns="ccy", values="per_eur")
    out = pd.DataFrame({c: w["USD"] / w[c] for c in w.columns if c != "USD"})
    out["EUR"] = w["USD"]
    return out.dropna()


def index(measure: str = "eur") -> pd.Series:
    """Log FX index: EUR/USD, or the equal-weight basket of USD values."""
    u = np.log(usd_per_unit())
    if measure == "eur":
        return u["EUR"].rename("eur")
    w = pd.Series(BASKET, dtype=float)
    return (u[w.index] @ (w / w.sum())).rename("basket")


def level_at(ix: pd.Series, date) -> float:
    """Last observation on or before date."""
    return float(ix.loc[:pd.Timestamp(date)].iloc[-1])


def window_move(start, end, measure: str = "eur") -> float:
    """FX move relevant for a guidance surprise: average log level over (start, end] minus the
    level at the guidance date. Revenue accrues through the quarter, so the AVERAGE rate over the
    rest of the quarter, not the end-point, is what differs from the rate the guidance assumed.
    """
    ix = index(measure)
    s = level_at(ix, start)
    window = ix.loc[pd.Timestamp(start) + pd.Timedelta(days=1): pd.Timestamp(end)]
    return float(window.mean() - s)


def daily_vol(measure: str = "eur", lookback_days: int = 750) -> float:
    """Standard deviation of daily log changes over roughly the last three years."""
    ix = index(measure)
    return float(ix.diff().iloc[-lookback_days:].std())
