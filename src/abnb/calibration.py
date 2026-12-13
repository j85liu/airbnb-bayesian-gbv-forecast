"""Map the review panel to reported KPIs.

Model:   reviews_t = r_t * share_t * S_t * stays_t
  r_t      share of stays that get a review (review rate)
  share_t  panel cities' share of Airbnb's global stays
  S_t      survivorship (fraction of the period's reviews still visible in the snapshot)
Taking Y/Y logs:   panel_growth_t = stays_growth_t + drift_t,
where drift_t = Y/Y change in log(r * share * S): the "latent ratio" drift.

Specifications (all on QUARTERLY Y/Y log growth, not TTM: overlapping TTM windows have
autocorrelated residuals and overstate precision):
  ratio   y = x + c          slope fixed at 1 by the identity above; one parameter (c = -drift)
  ols     y = a + b x        free slope; two parameters from ~10-14 points
  levels  log Y = a + b log X + quarter dummies, shown only to illustrate spurious regression
          on two trending series (high R^2, autocorrelated residuals).
Targets:
  revenue_x  ex-FX revenue growth (primary: revenue is recognised at check-in, like reviews)
  stays      revenue-implied stays growth (revenue ex-FX minus ADR ex-FX)
  stays_bk   booking-implied stays growth (nights booked averaged over t and t-1)
  nights     nights BOOKED growth (secondary: counted at booking, so it leads stays)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import kpis, panel, survivorship
from .config import LAST_FULL_QUARTER, NAIVE_CITIES, PANEL_CITIES, SURVIVORSHIP_METHOD


def frame(method: str = SURVIVORSHIP_METHOD, curve=None, cities=PANEL_CITIES) -> pd.DataFrame:
    """Quarterly frame: panel Y/Y growth next to reported KPI growth.

    panel_raw is the naive signal (11 cities ex-NYC, uncorrected); panel is the corrected
    signal for `cities` (base: also ex-Tokyo, see config.PANEL_CITIES).
    """
    m = survivorship.correct(panel.monthly_by_city(), method, curve)
    q_raw = panel.quarterly(m, "reviews", NAIVE_CITIES)
    q_adj = panel.quarterly(m, "reviews_adj", cities)
    f = pd.DataFrame({"panel_raw": panel.yoy_log(q_raw), "panel": panel.yoy_log(q_adj),
                      "panel_level": q_adj})
    f.loc[f.index > pd.Period(LAST_FULL_QUARTER), ["panel_raw", "panel", "panel_level"]] = np.nan
    out = f.join(kpis.growth(), how="right")
    out.attrs["survivorship"] = method
    return out


def _fit(y, x, spec):
    if spec == "ratio":
        c = float(np.mean(y - x))
        return lambda xn: xn + c, {"c": c}
    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit()
    return lambda xn: res.params.iloc[0] + res.params.iloc[1] * xn, {"a": res.params.iloc[0],
                                                                    "b": res.params.iloc[1]}


def in_sample(f: pd.DataFrame, target: str) -> pd.DataFrame:
    """In-sample fit of both growth specifications, with OLS and HAC (Newey-West) errors."""
    d = f[["panel", target]].dropna()
    y, x = d[target], d["panel"]
    rows = []
    # ratio: y - x = c + e
    r = sm.OLS((y - x).to_numpy(), np.ones(len(d))).fit()
    rh = r.get_robustcov_results("HAC", maxlags=4)
    c = float(r.params[0])
    rows.append({"spec": "ratio (slope=1)", "n": len(d), "const": c, "se": float(r.bse[0]),
                 "se_hac": float(np.asarray(rh.bse)[0]), "slope": 1.0, "slope_se": np.nan,
                 "resid_sd": np.sqrt(r.scale), "r2_of_y": 1 - np.var(y - (x + c)) / np.var(y)})
    o = sm.OLS(y, sm.add_constant(x)).fit()
    oh = o.get_robustcov_results("HAC", maxlags=4)
    rows.append({"spec": "ols", "n": len(d), "const": o.params.iloc[0], "se": o.bse.iloc[0],
                 "se_hac": np.asarray(oh.bse)[0], "slope": o.params.iloc[1], "slope_se": o.bse.iloc[1],
                 "slope_se_hac": np.asarray(oh.bse)[1], "resid_sd": np.sqrt(o.scale), "r2_of_y": o.rsquared})
    out = pd.DataFrame(rows)
    out.insert(0, "target", target)
    return out


def expanding_oos(f: pd.DataFrame, target: str, min_train: int = 4) -> pd.DataFrame:
    """Expanding-window out-of-sample predictions of the target from the panel.

    At quarter t we fit on quarters < t only and predict y_t from the panel at t. Two naive
    benchmarks use no panel at all: the previous quarter's reported growth (what you know
    before the print) and the mean of all past reported growth.
    """
    d = f[["panel", target]].dropna()
    rows = []
    for i in range(min_train, len(d)):
        tr, te = d.iloc[:i], d.iloc[i]
        row = {"quarter": d.index[i], "actual": te[target]}
        for spec in ("ratio", "ols"):
            if spec == "ols" and i < min_train + 1:
                row[spec] = np.nan
                continue
            pred, _ = _fit(tr[target], tr["panel"], spec)
            row[spec] = pred(te["panel"])
        row["naive_last"] = tr[target].iloc[-1]
        row["naive_mean"] = tr[target].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("quarter")


def oos_rmse(oos: pd.DataFrame) -> pd.Series:
    """Root mean squared error of each method, on the quarters where all methods predict."""
    err = oos.drop(columns="actual").sub(oos["actual"], axis=0).dropna()
    out = np.sqrt((err ** 2).mean())
    out.attrs["n"] = len(err)
    return out


def levels_regression(f: pd.DataFrame, target_level: pd.Series) -> dict:
    """Levels regression with quarter dummies: shown to illustrate the spurious-regression trap."""
    d = pd.DataFrame({"y": np.log(target_level), "x": np.log(f["panel_level"])}).dropna()
    X = pd.get_dummies(d.index.quarter, prefix="q", drop_first=True, dtype=float)
    X.index = d.index
    X = sm.add_constant(pd.concat([d[["x"]], X], axis=1))
    res = sm.OLS(d["y"], X).fit()
    dw = sm.stats.stattools.durbin_watson(res.resid)
    return {"n": len(d), "slope": res.params["x"], "r2": res.rsquared, "durbin_watson": dw}


def lead_lag(f: pd.DataFrame, target: str = "nights") -> pd.Series:
    """Correlation of target growth with panel growth at different leads.

    Bookings lead stays: nights booked in quarter t mostly check in during t and t+1. If the
    panel tracks stays, nights-booked growth in t should line up with panel growth in t+1.
    """
    out = {}
    for k in (-1, 0, 1):
        out[f"panel(t{k:+d})"] = f[target].corr(f["panel"].shift(-k))
    return pd.Series(out, name=f"corr with {target}(t)")
