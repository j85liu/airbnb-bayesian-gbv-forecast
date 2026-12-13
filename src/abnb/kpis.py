"""Reported quarterly KPIs (data/reported_kpis.csv) and the Y/Y series derived from them.

All growth rates are Y/Y LOG growth, comparing a quarter with the same quarter a year earlier.
Comparing like-for-like quarters removes seasonality without a seasonal model, and that
matters here because the take rate swings from ~9% in Q1 to ~18% in Q3: revenue is
recognised at check-in, while GBV and nights are counted at booking.
"""
import numpy as np
import pandas as pd

from .config import DATA


def load() -> pd.DataFrame:
    k = pd.read_csv(DATA / "reported_kpis.csv", parse_dates=["quarter_start"])
    k.index = k["quarter_start"].dt.to_period("Q")
    k.index.name = "quarter"
    return k.drop(columns=["quarter_start"])


def growth(k: pd.DataFrame | None = None) -> pd.DataFrame:
    """Quarterly Y/Y log growth of each reported metric, plus derived components.

    Derived series (each is an assumption, stated next to it):
      fx        FX effect on growth = reported growth - reported ex-FX growth (revenue).
                Assumed to hit GBV and ADR by the same amount (same currency mix).
                The printed ex-FX growth is rounded to 1pp, so fx carries +/-0.5pp noise.
      adr_x     ADR growth ex-FX = ADR growth - fx.
      take      change in log take rate (revenue / GBV) vs the same quarter last year.
      stays     revenue-implied growth of nights STAYED = ex-FX revenue growth minus ex-FX
                ADR growth, where ADR is averaged over this and the previous quarter as a
                proxy for the price of stays checking in this quarter (most stays are
                booked 0-3 months ahead). Assumes fees as a % of stayed GBV are stable Y/Y.
                That assumption fails in Q3'25-Q4'25, when the take rate fell 3-4% Y/Y.
      stays_bk  booking-implied growth of nights stayed = average of nights-booked growth in
                this and the previous quarter (a stay checking in this quarter was booked in
                this or the previous quarter). No fee assumption; assumes stable lead times
                (RNPL may have lengthened them in 2026).
    """
    k = load() if k is None else k
    g = pd.DataFrame(index=k.index)
    g["nights"] = np.log(k["nights_booked_mm"]).diff(4)
    g["gbv"] = np.log(k["gbv_bn"]).diff(4)
    g["adr"] = np.log(k["adr_usd"]).diff(4)
    g["revenue"] = np.log(k["revenue_mm"]).diff(4)
    g["revenue_x"] = np.log1p(k["revenue_yoy_exfx"])  # printed Y/Y, so available from Q1'23
    g["fx"] = g["revenue"] - g["revenue_x"]
    g["adr_x"] = g["adr"] - g["fx"]
    g["take"] = g["revenue"] - g["gbv"]
    adr_x_stay = g["adr_x"].rolling(2, min_periods=1).mean()
    g["stays"] = g["revenue_x"] - adr_x_stay
    g["stays_bk"] = g["nights"].rolling(2).mean()
    return g


def fy2026_base(k: pd.DataFrame | None = None) -> pd.Series:
    """FY2026 Q1-Q3 reported totals (Q4'26 is simulated around guidance)."""
    k = load() if k is None else k
    ytd = k.loc["2026Q1":"2026Q3"]
    return pd.Series({
        "revenue_q1q3": ytd["revenue_mm"].sum(),
        "gbv_q1q3": ytd["gbv_bn"].sum(),
        "nights_q1q3": ytd["nights_booked_mm"].sum(),
        "revenue_q4_25": k.loc["2025Q4", "revenue_mm"],
        "gbv_q4_25": k.loc["2025Q4", "gbv_bn"],
        "nights_q4_25": k.loc["2025Q4", "nights_booked_mm"],
    })
