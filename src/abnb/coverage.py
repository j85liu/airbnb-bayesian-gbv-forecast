"""Rule-based coverage test: which cities and which snapshots can be trusted.

A scraped panel can change for reasons that have nothing to do with demand: a regulation
removes most listings (New York, Local Law 18, Sep 2023), a scrape finds listings it had
missed before (coverage expansion), or a scrape stops early (partial snapshot). Each is
tested with a fixed rule, applied the same way to every city. Thresholds are in config.py
and were set before the test was run.

Rule 1, structural break (current snapshot only). A city's raw Y/Y review growth differs from
    the median of the other 11 cities by more than BREAK_PP in at least BREAK_MIN_QUARTERS
    consecutive quarters of the validation window. Survivorship bias is similar across
    cities, so the deviation is measured on RAW growth: no circularity with the correction.
    Fail -> city excluded from the panel and from the survival fit.

Rule 2, coverage expansion (archived snapshots). For months older than OLD_MONTH_AGE, the
    review count can only fall between snapshots: reviews are not back-dated, and listings
    leave. If the median old-month count RISES by more than EXPANSION_TOL, the later scrape
    found listings missing from the earlier one. Then count changes are not delisting.
    Fail -> city excluded from the survival fit (its changes would bias the hazard).
    If the CURRENT snapshot shows a fall larger than PARTIAL_DROP, it cannot be dropped
    (it is the panel), so that also counts as a coverage change under this rule.

Rule 3, partial scrape (archived snapshots). If the median old-month count FALLS by more
    than PARTIAL_DROP from one snapshot to the next, the later archived snapshot is treated
    as incomplete and dropped; the comparison then runs from the previous snapshot to the
    one after. This removes a snapshot, not a city.
"""
import numpy as np
import pandas as pd

from .config import (BREAK_MIN_QUARTERS, BREAK_PP, CITIES, CURRENT_SNAPSHOT, EXPANSION_TOL,
                     LAST_FULL_QUARTER, OLD_MONTH_AGE, PARTIAL_DROP, VALIDATION_START,
                     MIN_MONTH_COUNT)
from .panel import monthly_by_city, quarterly, yoy_log
from .survivorship import DAYS_PER_MONTH, snapshot_counts


def old_month_change(dc: pd.DataFrame, s1, s2) -> float:
    """Median ratio - 1 of review counts, snapshot s2 vs s1, for months older than OLD_MONTH_AGE."""
    a = dc[dc["snapshot"] == s1].set_index("month")["reviews"]
    b = dc[dc["snapshot"] == s2].set_index("month")["reviews"]
    j = pd.concat([a.rename("c1"), b.rename("c2")], axis=1, join="inner")
    age = (pd.Timestamp(s1) - j.index).days / DAYS_PER_MONTH
    j = j[(age >= OLD_MONTH_AGE) & (j["c1"] >= MIN_MONTH_COUNT)]
    return float(np.median(j["c2"] / j["c1"]) - 1)


def snapshot_rules(city: str) -> dict:
    """Rules 2 and 3 for one city. Returns the pair-by-pair changes, dropped snapshots and flags."""
    dc = snapshot_counts()
    dc = dc[dc["city"] == city]
    current = pd.Timestamp(CURRENT_SNAPSHOT[city])
    snaps = sorted(pd.to_datetime(dc["snapshot"].unique()))
    # Rule 3: walk forward; a partial archived snapshot is dropped and the walk continues
    # from the last kept snapshot.
    kept, dropped, pairs = [snaps[0]], [], []
    for s in snaps[1:]:
        chg = old_month_change(dc, kept[-1], s)
        pairs.append({"city": city, "s1": kept[-1], "s2": s, "old_month_change": chg})
        if chg < -PARTIAL_DROP and s != current:
            dropped.append(s)
            pairs[-1]["result"] = "partial scrape: s2 dropped"
            continue
        pairs[-1]["result"] = ("expansion" if chg > EXPANSION_TOL
                               else "contraction (current snapshot)" if chg < -PARTIAL_DROP
                               else "ok")
        kept.append(s)
    expansion = any(p["result"].startswith(("expansion", "contraction")) for p in pairs)
    return {"pairs": pairs, "dropped": dropped, "rule2_fail": expansion}


def break_test(monthly: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rule 1. Each city's raw Y/Y minus the median Y/Y of the other cities, by quarter."""
    monthly = monthly_by_city() if monthly is None else monthly
    y = pd.DataFrame({c: yoy_log(quarterly(monthly, "reviews", [c])) for c in CITIES})
    y = y.loc[VALIDATION_START:LAST_FULL_QUARTER]
    return pd.DataFrame({c: y[c] - y.drop(columns=c).median(axis=1) for c in CITIES})


def longest_run(mask: pd.Series) -> int:
    run = best = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def run() -> dict:
    """Apply all three rules to every city.

    Returns:
      table          one row per city with each rule's evidence and outcome
      pairs          snapshot-pair changes behind Rules 2 and 3
      deviation      quarter x city deviations behind Rule 1
      panel_cities   cities that pass Rule 1 (used for the corrected panel)
      fit_cities     cities that pass Rules 1 and 2 (used to fit the survival curve)
      drop_snapshots {city: [partial snapshots]} from Rule 3
    """
    dev = break_test()
    rows, pairs, drops = [], [], {}
    for c in CITIES:
        s = snapshot_rules(c)
        pairs += s["pairs"]
        if s["dropped"]:
            drops[c] = s["dropped"]
        breach = dev[c].abs() > BREAK_PP
        rows.append({
            "city": c,
            "max_abs_deviation": dev[c].abs().max(),
            "quarters_over_break": int(breach.sum()),
            "rule1_break": longest_run(breach) >= BREAK_MIN_QUARTERS,
            "max_old_month_change": max(p["old_month_change"] for p in s["pairs"]),
            "rule2_coverage_change": s["rule2_fail"],
            "rule3_dropped": ", ".join(f"{d:%b %y}" for d in s["dropped"]),
        })
    t = pd.DataFrame(rows).set_index("city")
    t["in_panel"] = ~t["rule1_break"]
    t["in_fit"] = t["in_panel"] & ~t["rule2_coverage_change"]
    return {"table": t, "pairs": pd.DataFrame(pairs), "deviation": dev,
            "panel_cities": list(t.index[t["in_panel"]]),
            "fit_cities": list(t.index[t["in_fit"]]),
            "drop_snapshots": drops}
