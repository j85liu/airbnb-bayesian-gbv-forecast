"""Survivorship correction for a single-snapshot review panel.

The problem: a snapshot lists only listings that are active on the scrape date. Reviews
written in the past for listings that have since been delisted are missing. A review
written tau months before the snapshot survives with probability S(tau), where S falls
with tau. The observed count for month m is therefore  true(m) * S(T - m), and the
observed Y/Y growth for a quarter of age tau is biased upward by
    log S(tau) - log S(tau + 12).

Option B: assume a CONSTANT delisting hazard h. Then log S(tau) = -h * tau and the bias
is the same h for every quarter: a constant that the calibration drift absorbs. From one
snapshot h cannot be separated from review-rate drift or from growth in listing inflow (a
cohort's observed size is inflow x survival, and only the product is seen).
Weakness: if young listings churn faster, the bias is larger for the latest quarters and
Option B overstates recent growth.

Option A (default): MEASURE S from archived snapshots. Inside Airbnb keeps quarterly
snapshots for ~12 months. For the same calendar month m, a later snapshot s2 shows fewer
reviews than an earlier s1 because listings were delisted in between:
    -log( count(m, s2) / count(m, s1) ) = integral of h(age) over [age_1, age_1 + gap]
where age_1 is m's age at s1. With h piecewise constant in age buckets this is LINEAR in
the bucket hazards, so a non-negative least-squares fit gives h(age) directly. One 9-month
window shows reviews of every age from 2 months to 16 years, so the whole curve is
identified from ~1 year of archives.

Assumptions (Option A):
  1. Count changes between snapshots are delisting, not scrape coverage. Cities and
     snapshots where coverage visibly changes are excluded (config.ARCHIVE_EXCLUDE).
  2. The hazard depends on review age only, and is stable over time, so the curve measured
     in 2025-26 applies to reviews of 2023-24.
  3. One pooled curve (Lisbon, London, LA) applies to all 11 panel cities. City curves differ
     (Lisbon ~10%/yr, London ~20-30%/yr); that range is used in the sensitivity analysis.
  4. Months less than 2 months old at the earlier snapshot are dropped (reviews are still
     arriving for them).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .config import (ARCHIVE_EXCLUDE, CURRENT_SNAPSHOT, DATA, HAZARD_AGE_EDGES,
                     SURVIVAL_FIT_CITIES, SURVIVORSHIP_METHOD)

DAYS_PER_MONTH = 30.44
MIN_AGE_MONTHS = 2.0
MIN_COUNT = 50  # skip tiny early months: their ratios are pure noise


@dataclass
class HazardCurve:
    edges: np.ndarray  # bucket lower edges in months, last bucket open-ended
    h: np.ndarray  # monthly hazard in each bucket
    cities: list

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
            "monthly_hazard": self.h, "annualised_loss": 1 - np.exp(-12 * self.h)})


@lru_cache(maxsize=2)
def snapshot_counts(apply_exclusions: bool = True) -> pd.DataFrame:
    """Monthly review counts per (city, snapshot): archived snapshots plus the current one."""
    arch = pd.read_parquet(DATA / "archive_monthly.parquet")
    arch["month"] = pd.to_datetime(arch["month"])
    cur = pd.read_csv(DATA / "monthly_by_city.csv", parse_dates=["month"])
    cur = cur[cur["city"].isin(arch["city"].unique())][["city", "month", "reviews"]]
    cur["snapshot"] = pd.to_datetime(cur["city"].map(CURRENT_SNAPSHOT))
    d = pd.concat([arch, cur], ignore_index=True)
    if not apply_exclusions:
        return d
    keep = pd.Series(True, index=d.index)
    for (city, snap) in ARCHIVE_EXCLUDE:
        hit = d["city"] == city
        if snap != "*":
            hit &= d["snapshot"] == pd.Timestamp(snap)
        keep &= ~hit
    return d[keep]


def pair_ratios(cities, apply_exclusions: bool = True) -> pd.DataFrame:
    """For consecutive snapshots of each city: per month, its age at s1, the gap, and counts."""
    d = snapshot_counts(apply_exclusions)
    rows = []
    for c in cities:
        dc = d[d["city"] == c]
        snaps = sorted(dc["snapshot"].unique())
        for s1, s2 in zip(snaps[:-1], snaps[1:]):
            p = (dc[dc["snapshot"] == s1].set_index("month")["reviews"].rename("c1").to_frame()
                 .join(dc[dc["snapshot"] == s2].set_index("month")["reviews"].rename("c2"), how="inner"))
            mid = p.index + pd.Timedelta(days=15)
            p["age"] = (pd.Timestamp(s1) - mid).days / DAYS_PER_MONTH
            p["gap"] = (pd.Timestamp(s2) - pd.Timestamp(s1)).days / DAYS_PER_MONTH
            p["city"], p["s1"], p["s2"] = c, s1, s2
            rows.append(p[(p["age"] >= MIN_AGE_MONTHS) & (p["c1"] >= MIN_COUNT)])
    return pd.concat(rows)


def fit_hazard(cities=tuple(SURVIVAL_FIT_CITIES), apply_exclusions: bool = True) -> HazardCurve:
    """Non-negative weighted least squares of -log(c2/c1) on time spent in each age bucket.

    apply_exclusions=False fits excluded cities too (diagnostics only)."""
    r = pair_ratios(cities, apply_exclusions)
    edges = np.asarray(HAZARD_AGE_EDGES, dtype=float)
    upper = np.append(edges[1:], np.inf)
    X = np.column_stack([np.clip(np.minimum(r["age"] + r["gap"], up) - np.maximum(r["age"], lo), 0, None)
                         for lo, up in zip(edges, upper)])
    y = -np.log(r["c2"] / r["c1"]).to_numpy()
    w = np.sqrt(r["c1"].to_numpy())  # larger months are measured more precisely
    h, _ = nnls(X * w[:, None], y * w)
    return HazardCurve(edges, h, list(cities))


def correct(monthly: pd.DataFrame, method: str = SURVIVORSHIP_METHOD,
            curve: HazardCurve | None = None) -> pd.DataFrame:
    """Return the monthly city panel with a survivorship-corrected 'reviews_adj' column."""
    out = monthly.copy()
    if method == "B":
        out["reviews_adj"] = out["reviews"].astype(float)
        return out
    if method == "A":
        curve = curve or fit_hazard()
        snap = pd.to_datetime(out["city"].map(CURRENT_SNAPSHOT))
        age = (snap - (out["month"] + pd.Timedelta(days=15))).dt.days / DAYS_PER_MONTH
        out["survival"] = curve.survival(age.clip(lower=0))
        out["reviews_adj"] = out["reviews"] / out["survival"]
        return out
    raise ValueError(f"unknown survivorship method {method!r}")
