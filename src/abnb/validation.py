"""Does the corrected panel track reported nights?

Benchmark: Y/Y log growth of reported nights booked, VALIDATION_START..LAST_FULL_QUARTER.
Reviews follow stays, and nights are counted at booking, so even a perfect panel would lag
by a few weeks and sit at a level set by its city mix. The error statistics therefore show
both the mean gap (bias) and the scatter around it (residual sd).

Two checks:
  1. Full history from the current snapshot: raw vs corrected panel, per quarter.
  2. Point-in-time (vintages): each archived snapshot is used as if it were the latest data,
     and gives growth for its most recent complete quarter, the number a forecaster would
     have had at the time. Corrections use leave-one-city-out curves, so no city is
     corrected with a curve it helped fit. The curve itself is fitted on all snapshot pairs,
     including later ones; this is a stated look-ahead (assumption: the curve is stable).
"""
import numpy as np
import pandas as pd

from . import kpis
from .config import CURRENT_SNAPSHOT, LAST_FULL_QUARTER, VALIDATION_START
from .panel import quarterly, yoy_log
from .survivorship import correct, fit_hazard, snapshot_counts

# Archived snapshots are grouped into vintages by scrape month.
VINTAGES = {"Dec 2025": "2025-12", "Mar 2026": "2026-03", "Jun 2026": "2026-06", "Sep 2026": "2026-09"}


def error_stats(panel: pd.Series, nights: pd.Series) -> dict:
    e = (panel - nights).dropna()
    return {"quarters": len(e), "bias": e.mean(), "mae": e.abs().mean(),
            "rmse": float(np.sqrt((e ** 2).mean())), "resid_sd": e.std(),
            "corr": panel.loc[e.index].corr(nights.loc[e.index])}


def loco_corrected(monthly: pd.DataFrame, cities, fit_cities, drops, snapshot_dates=None) -> pd.DataFrame:
    """Correct each city with a curve fitted WITHOUT that city."""
    out = []
    for c in cities:
        curve = fit_hazard([f for f in fit_cities if f != c], drops)
        out.append(correct(monthly[monthly["city"] == c], curve, snapshot_dates))
    return pd.concat(out)


def series(monthly, curve, cov) -> pd.DataFrame:
    """Quarterly Y/Y of each panel version, next to reported nights."""
    adj = correct(monthly, curve)
    loco = loco_corrected(monthly, cov["panel_cities"], cov["fit_cities"], cov["drop_snapshots"])
    s = pd.DataFrame({
        "raw_all": yoy_log(quarterly(monthly, "reviews")),
        "raw_panel": yoy_log(quarterly(monthly, "reviews", cov["panel_cities"])),
        "corrected": yoy_log(quarterly(adj, "reviews_adj", cov["panel_cities"])),
        "corrected_loco": yoy_log(quarterly(loco, "reviews_adj", cov["panel_cities"])),
        "nights": kpis.nights_yoy(),
    })
    return s.loc[:LAST_FULL_QUARTER]


def stats_table(s: pd.DataFrame) -> pd.DataFrame:
    """Error statistics vs reported nights. 'naive' is the bar any panel has to clear: last
    quarter's reported nights growth, which is known before the panel is read."""
    s = s.assign(naive=s["nights"].shift(1))
    w = s.loc[VALIDATION_START:]
    return pd.DataFrame({c: error_stats(w[c], w["nights"])
                         for c in ["raw_all", "raw_panel", "corrected", "corrected_loco", "naive"]}).T


def latest_full_quarter(snapshot) -> pd.Period:
    """Most recent quarter that ended at least ~2 months before the scrape (reviews can be
    left up to 14 days after check-out, and long stays check out late)."""
    return (pd.Timestamp(snapshot) - pd.Timedelta(days=60)).to_period("Q") - 1


def vintages(cov) -> pd.DataFrame:
    """Point-in-time check: one row per (vintage, city set).

    For each vintage, the city set is the panel cities with a valid snapshot in that month
    (partial snapshots dropped by Rule 3 are excluded). The same quarter is then measured
    again from the current snapshot on the same city set, to show how a raw number drifts
    as it ages and whether the corrected number holds still.
    """
    snaps = snapshot_counts()
    drops = cov["drop_snapshots"]
    nights = kpis.nights_yoy()
    current = snaps[snaps["snapshot"] == snaps["city"].map(pd.to_datetime(pd.Series(CURRENT_SNAPSHOT)))]
    rows = []
    for name, ym in VINTAGES.items():
        v = snaps[snaps["snapshot"].dt.strftime("%Y-%m") == ym]
        v = v[v["city"].isin(cov["panel_cities"])]
        v = v[~v.apply(lambda r: r["snapshot"] in drops.get(r["city"], []), axis=1)]
        cities = sorted(v["city"].unique())
        dates = v.groupby("city")["snapshot"].first().to_dict()
        q = latest_full_quarter(max(dates.values()))
        mv = v[["city", "month", "reviews"]]
        adj = loco_corrected(mv, cities, cov["fit_cities"], drops, dates)
        cur = loco_corrected(current[current["city"].isin(cities)][["city", "month", "reviews"]],
                             cities, cov["fit_cities"], drops)
        rows.append({
            "vintage": name, "quarter": str(q), "cities": len(cities), "city_list": ", ".join(cities),
            "raw": yoy_log(quarterly(mv, "reviews", cities)).get(q),
            "corrected": yoy_log(quarterly(adj, "reviews_adj", cities)).get(q),
            "raw_now": yoy_log(quarterly(cur, "reviews", cities)).get(q),
            "corrected_now": yoy_log(quarterly(cur, "reviews_adj", cities)).get(q),
            "nights": nights.get(q),
        })
    return pd.DataFrame(rows)
