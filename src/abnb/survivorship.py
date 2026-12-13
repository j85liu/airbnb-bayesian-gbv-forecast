"""Measure and correct survivorship bias in a single-snapshot review panel.

The problem. A snapshot lists only listings that are active on the scrape date. Past reviews
of listings that have since been delisted are gone. A review written tau months before the
snapshot is still visible with probability S(tau), which falls as tau grows. So the observed
count for month m is  true(m) * S(T - m), and a quarter of age tau shows Y/Y growth that is
too high by
    log S(tau) - log S(tau + 12).
If the hazard were constant, this bias would be the same for every quarter. If young listings
churn faster, it is largest for the most recent quarters, which are the ones that matter most.

The measurement. Inside Airbnb keeps quarterly snapshots for about 12 months. For the same
calendar month m, a later snapshot s2 shows fewer reviews than an earlier one s1, because
listings were delisted in between:
    -log( count(m, s2) / count(m, s1) ) = integral of h(age) over [age_1, age_1 + gap]
where age_1 is m's age at s1. With h piecewise constant in age buckets, this is LINEAR in the
bucket hazards, so non-negative least squares gives h(age) directly. One 9-month window
contains reviews of every age, from 2 months to 16 years, so the whole curve is identified.

Assumptions:
  1. Between snapshots that pass the coverage test (coverage.py), count changes are delisting.
  2. The hazard depends on review age only and is stable over time, so a curve measured in
     2025-26 applies to reviews written in 2024.
  3. One pooled curve applies to every city. City curves differ; the leave-one-city-out
     curves show how much (validation.py).
  4. Months younger than MIN_AGE_MONTHS at the earlier snapshot are skipped (reviews still
     arriving for them).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .config import CURRENT_SNAPSHOT, DATA, HAZARD_AGE_EDGES, MIN_AGE_MONTHS, MIN_MONTH_COUNT

DAYS_PER_MONTH = 30.44


@dataclass
class HazardCurve:
    edges: np.ndarray  # bucket lower edges in months; the last bucket is open-ended
    h: np.ndarray  # monthly hazard in each bucket
    cities: tuple

    def cum_hazard(self, age) -> np.ndarray:
        age = np.asarray(age, dtype=float)
        upper = np.append(self.edges[1:], np.inf)
        return sum(hi * np.clip(np.minimum(age, up) - lo, 0, None)
                   for lo, up, hi in zip(self.edges, upper, self.h))

    def survival(self, age) -> np.ndarray:
        return np.exp(-self.cum_hazard(age))

    def yoy_bias(self, age) -> np.ndarray:
        """Upward bias in observed Y/Y log growth for a period of the given age (months)."""
        return self.cum_hazard(np.asarray(age) + 12) - self.cum_hazard(age)

    def table(self) -> pd.DataFrame:
        upper = list(self.edges[1:]) + [None]
        return pd.DataFrame({
            "age_months": [f"{lo:g}-{up:g}" if up else f"{lo:g}+" for lo, up in zip(self.edges, upper)],
            "monthly_hazard": self.h, "annual_loss": 1 - np.exp(-12 * self.h)})


@lru_cache(maxsize=1)
def snapshot_counts() -> pd.DataFrame:
    """Monthly review counts per (city, snapshot): archived snapshots plus the current one."""
    arch = pd.read_parquet(DATA / "archive_monthly.parquet")
    arch["month"] = pd.to_datetime(arch["month"])
    cur = pd.read_csv(DATA / "monthly_by_city.csv", parse_dates=["month"])[["city", "month", "reviews"]]
    cur["snapshot"] = pd.to_datetime(cur["city"].map(CURRENT_SNAPSHOT))
    return pd.concat([arch, cur], ignore_index=True).sort_values(["city", "snapshot", "month"])


def pair_ratios(city: str, drop=()) -> pd.DataFrame:
    """For consecutive snapshots of a city (skipping dropped ones): per month, its age at the
    earlier snapshot, the gap between snapshots, and both counts."""
    d = snapshot_counts()
    dc = d[(d["city"] == city) & ~d["snapshot"].isin(pd.to_datetime(list(drop)))]
    snaps = sorted(dc["snapshot"].unique())
    rows = []
    for s1, s2 in zip(snaps[:-1], snaps[1:]):
        p = (dc[dc["snapshot"] == s1].set_index("month")["reviews"].rename("c1").to_frame()
             .join(dc[dc["snapshot"] == s2].set_index("month")["reviews"].rename("c2"), how="inner"))
        p["age"] = (pd.Timestamp(s1) - (p.index + pd.Timedelta(days=15))).days / DAYS_PER_MONTH
        p["gap"] = (pd.Timestamp(s2) - pd.Timestamp(s1)).days / DAYS_PER_MONTH
        p["city"], p["s1"], p["s2"] = city, pd.Timestamp(s1), pd.Timestamp(s2)
        rows.append(p[(p["age"] >= MIN_AGE_MONTHS) & (p["c1"] >= MIN_MONTH_COUNT)])
    return pd.concat(rows) if rows else pd.DataFrame()


def fit_hazard(cities, drop_snapshots: dict | None = None) -> HazardCurve:
    """Non-negative weighted least squares of -log(c2/c1) on time spent in each age bucket.

    drop_snapshots: {city: [dates]} of partial scrapes to skip (from the coverage test).
    """
    drop_snapshots = drop_snapshots or {}
    r = pd.concat([pair_ratios(c, drop_snapshots.get(c, ())) for c in cities])
    edges = np.asarray(HAZARD_AGE_EDGES, dtype=float)
    upper = np.append(edges[1:], np.inf)
    X = np.column_stack([np.clip(np.minimum(r["age"] + r["gap"], up) - np.maximum(r["age"], lo), 0, None)
                         for lo, up in zip(edges, upper)])
    y = -np.log(r["c2"] / r["c1"]).to_numpy()
    w = np.sqrt(r["c1"].to_numpy())  # larger months are measured more precisely
    h, _ = nnls(X * w[:, None], y * w)
    return HazardCurve(edges, h, tuple(cities))


def correct(monthly: pd.DataFrame, curve: HazardCurve, snapshot_dates: dict | None = None) -> pd.DataFrame:
    """Add 'survival' and survivorship-corrected 'reviews_adj' to a monthly city panel.

    snapshot_dates: city -> scrape date that ages are measured from (default: current snapshot).
    """
    out = monthly.copy()
    snap = pd.to_datetime(out["city"].map(snapshot_dates or CURRENT_SNAPSHOT))
    age = (snap - (out["month"] + pd.Timedelta(days=15))).dt.days / DAYS_PER_MONTH
    out["survival"] = curve.survival(age.clip(lower=0))
    out["reviews_adj"] = out["reviews"] / out["survival"]
    return out
