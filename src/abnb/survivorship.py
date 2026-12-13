"""Survivorship correction for a single-snapshot review panel.

The problem: a snapshot lists only listings that are active on the scrape date. Reviews
written in the past for listings that have since been delisted are missing. A review
written tau months before the snapshot survives with probability S(tau), where S falls
with tau. The observed count for month m is therefore  true(m) * S(T - m), and the
observed Y/Y growth for a quarter of age tau is biased upward by
    log S(tau) - log S(tau + 12).

Two ways to deal with it:

Option B (this module's default): assume a CONSTANT delisting hazard h. Then
log S(tau) = -h * tau and the bias is the same h for every quarter: a constant that the
calibration drift term absorbs (calibration.py, bayes.py). From one snapshot h cannot be
separated from review-rate drift or from growth in listing inflow (a cohort's observed size
is inflow x survival, and only the product is seen), so we do not try to.
Weakness: if the hazard is higher for recent reviews (young, marginal listings churn
fastest), the bias is larger for the latest quarters and Option B overstates recent growth.

Option A (survival curve from archived snapshots) is added in a later step.
"""
import pandas as pd

from .config import SURVIVORSHIP_METHOD


def correct(monthly: pd.DataFrame, method: str = SURVIVORSHIP_METHOD) -> pd.DataFrame:
    """Return the monthly city panel with a survivorship-corrected 'reviews_adj' column."""
    out = monthly.copy()
    if method == "B":
        # Constant hazard: the correction is a constant in Y/Y growth, left to the calibration.
        out["reviews_adj"] = out["reviews"].astype(float)
        return out
    raise ValueError(f"unknown survivorship method {method!r}")
