"""Driver base case per quarter, Q4'26-Q4'27: nights, ADR ex-FX, FX, take rate.

    GBV growth_t      = nights growth_t + ADR ex-FX growth_t + FX effect_t          (Y/Y logs)
    revenue growth_t  = c + w * GBV growth_{t-1} + (1 - w) * GBV growth_t            (check-in lag)

All growth rates are Y/Y log growth against the same quarter a year earlier, so the strongly
seasonal take rate (~9% in Q1, ~18% in Q3) cancels out. What remains is the check-in lag:
revenue is recognised when guests check in, GBV when they book, so a quarter's revenue partly
reflects bookings made in the previous quarter. Section A estimates that lag and tests it.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from . import bayes, fx, kpis
from . import outside_view as ov
from .config import QuarterlyAssumptions

QUARTERS = pd.period_range("2026Q4", "2027Q4", freq="Q")


def qlabel(p) -> str:
    return f"Q{p.quarter}'{str(p.year)[2:]}"


# --------------------------------------------------------------------------------------------
# A. Check-in lag
# --------------------------------------------------------------------------------------------
def lag_frame() -> pd.DataFrame:
    g = kpis.growth()
    return pd.DataFrame({"rev": g["revenue"], "gbv": g["gbv"], "gbv1": g["gbv"].shift(1),
                         "gbv2": g["gbv"].shift(2)})


def fit_lag1(d: pd.DataFrame) -> tuple[float, float]:
    """w (share of revenue growth from last quarter's GBV growth) and c, by least squares."""
    d = d[["rev", "gbv", "gbv1"]].dropna()

    def c_of(w):
        return float(np.mean(d["rev"] - w * d["gbv1"] - (1 - w) * d["gbv"]))

    def sse(w):
        return float(((d["rev"] - c_of(w) - w * d["gbv1"] - (1 - w) * d["gbv"]) ** 2).sum())

    w = minimize_scalar(sse, bounds=(0, 1), method="bounded").x
    return float(w), c_of(w)


def fit_lag2(d: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Weights on GBV growth at t, t-1, t-2 (non-negative, summing to 1) and c."""
    d = d.dropna()
    X = d[["gbv", "gbv1", "gbv2"]].to_numpy()

    def unpack(p):
        return np.abs(p) / np.abs(p).sum()

    def sse(p):
        x = X @ unpack(p)
        return float(((d["rev"] - x - np.mean(d["rev"] - x)) ** 2).sum())

    best = min((minimize(sse, p0, method="Nelder-Mead") for p0 in ([1, 1, 1], [3, 1, .1], [.1, 1, 3])),
               key=lambda r: r.fun)
    w = unpack(best.x)
    return w, float(np.mean(d["rev"] - X @ w))


def lag_oos(min_train: int = 4) -> pd.DataFrame:
    """Expanding-window test of the lag model.

    Structural test: predict revenue growth in t from ACTUAL GBV growth in t and t-1 (does the
    lag improve on 'revenue grows with same-quarter GBV'?). Benchmarks: no-lag (w = 0), the
    two-lag fit, and the outside view (guidance midpoint growth + average past surprise), which
    uses no GBV data at all.
    """
    d = lag_frame().dropna(subset=["rev", "gbv", "gbv1"])
    g = ov.guidance()
    rev = kpis.load()["revenue_mm"]
    rows = []
    for i in range(min_train, len(d)):
        tr, te = d.iloc[:i], d.iloc[i]
        q = d.index[i]
        w, c = fit_lag1(tr)
        nolag_c = float((tr["rev"] - tr["gbv"]).mean())
        row = {"quarter": qlabel(q), "actual": te["rev"], "w_fitted": w,
               "lag1": c + w * te["gbv1"] + (1 - w) * te["gbv"],
               "no_lag": nolag_c + te["gbv"]}
        tr2 = tr.dropna()
        if len(tr2) >= 4 and not np.isnan(te["gbv2"]):
            w2, c2 = fit_lag2(tr2)
            row["lag2"] = c2 + w2 @ te[["gbv", "gbv1", "gbv2"]].to_numpy()
        gq = g.loc[qlabel(q)]
        past = g[g["period"] < q].dropna(subset=["actual_mm"])
        mean_s = (past["actual_mm"] / past["guide_mid_mm"] - 1).mean()
        row["outside_view"] = np.log(gq["guide_mid_mm"] * (1 + mean_s) / rev[q - 4])
        rows.append(row)
    return pd.DataFrame(rows).set_index("quarter")


def lag_oos_rmse(o: pd.DataFrame) -> pd.DataFrame:
    e = o.drop(columns=["actual", "w_fitted"]).sub(o["actual"], axis=0)
    return pd.DataFrame({"rmse": np.sqrt((e ** 2).mean()), "bias": e.mean(), "n": e.notna().sum()})


# --------------------------------------------------------------------------------------------
# B. FX path
# --------------------------------------------------------------------------------------------
def fx_path(qa: QuarterlyAssumptions, measure: str = "basket") -> pd.DataFrame:
    """FX effect on Y/Y growth per forecast quarter, holding today's spot rate flat.

    Q4'26: company's guided tailwind (at Nov 5 rates) + b0 x basket move since Nov 5.
    2027: distributed-lag pass-through b0 * fx_yoy_t + b1 * fx_yoy_{t-1}.
    """
    pt = ov.pass_through(measure)
    ix = fx.index(measure)
    last = ix.index.max()
    future = pd.bdate_range(last + pd.Timedelta(days=1), "2027-12-31")
    ext = pd.concat([ix, pd.Series(ix.iloc[-1], index=future)])
    q = ext.groupby(ext.index.to_period("Q")).mean()
    yoy = q.diff(4)
    move_q4 = ov.fx_move_q4_26(measure, n=20_000)["draws"].mean()
    rows = []
    for p in QUARTERS:
        model = pt["b"] * yoy[p] + pt["b1"] * yoy[p - 1]
        if p == QUARTERS[0]:
            eff, how = qa.q4_26_fx_guided + pt["b"] * move_q4, "guided +2pp, adjusted by b0 x move since Nov 5"
        else:
            eff, how = model, "distributed-lag pass-through at today's spot"
        rows.append({"quarter": qlabel(p), "basket_yoy": yoy[p], "model_effect": model,
                     "fx_effect": eff, "basis": how})
    out = pd.DataFrame(rows).set_index("quarter")
    out.attrs.update(asof=str(last.date()), pass_through=pt, move_q4=move_q4)
    return out


# --------------------------------------------------------------------------------------------
# C. Nights and ADR
# --------------------------------------------------------------------------------------------
def nights_path(qa: QuarterlyAssumptions) -> pd.Series:
    """Reported nights growth: AR(1) toward the target from Q3'26 ex-RNPL."""
    g = kpis.growth()["nights"]
    start = g["2026Q3"] - qa.rnpl_boost_q3_26
    out, x = {}, start
    for i, p in enumerate(QUARTERS):
        x = qa.nights_target + qa.nights_phi * (x - qa.nights_target)
        boost = qa.rnpl_boost_q3_26 if (qa.rnpl_persists and p <= pd.Period("2027Q2")) else 0.0
        out[qlabel(p)] = x + boost
    s = pd.Series(out, name="nights")
    s.attrs["start_ex_rnpl"] = start
    return s


def adr_path() -> tuple[pd.Series, dict]:
    """ADR ex-FX growth: local-level posterior at Q3'26, held flat (random walk)."""
    y = kpis.growth()["adr_x"].dropna()
    f = bayes.local_level(y, prior_mean=0.02, prior_sd=0.03, process_sd=0.01, obs_sd=0.015)
    level = float(f.last_mean[0])
    return pd.Series({qlabel(p): level for p in QUARTERS}, name="adr_x"), {
        "level": level, "sd": float(np.sqrt(f.last_cov[0, 0])), "last_obs": float(y.iloc[-1])}


# --------------------------------------------------------------------------------------------
# D. Base case
# --------------------------------------------------------------------------------------------
@dataclass
class BaseCase:
    table: pd.DataFrame
    w: float
    c: float
    fx: pd.DataFrame
    adr_info: dict


def base_case(qa: QuarterlyAssumptions | None = None, w: float | None = None) -> BaseCase:
    qa = qa or QuarterlyAssumptions()
    k = kpis.load()
    w_fit, c_fit = fit_lag1(lag_frame())
    w = qa.checkin_w if w is None and qa.checkin_w is not None else (w_fit if w is None else w)
    c = float(np.mean((lag_frame()["rev"] - w * lag_frame()["gbv1"]
                       - (1 - w) * lag_frame()["gbv"]).dropna()))
    n = nights_path(qa)
    a, a_info = adr_path()
    f = fx_path(qa)
    levels = {"nights": k["nights_booked_mm"].copy(), "gbv": k["gbv_bn"].copy(),
              "rev": k["revenue_mm"].copy()}
    gbv_g_prev = kpis.growth()["gbv"]["2026Q3"]
    rows = []
    for p in QUARTERS:
        ql = qlabel(p)
        g_n, g_a, g_fx = n[ql], a[ql], f.loc[ql, "fx_effect"]
        g_gbv = g_n + g_a + g_fx
        g_rev = c + w * gbv_g_prev + (1 - w) * g_gbv
        for key, gr in (("nights", g_n), ("gbv", g_gbv), ("rev", g_rev)):
            levels[key][p] = levels[key][p - 4] * np.exp(gr)
        rows.append({"quarter": ql, "nights_growth": g_n, "adr_x_growth": g_a, "fx_effect": g_fx,
                     "gbv_growth": g_gbv, "revenue_growth": g_rev,
                     "nights_mm": levels["nights"][p], "gbv_bn": levels["gbv"][p],
                     "revenue_mm": levels["rev"][p],
                     "take_rate": levels["rev"][p] / (levels["gbv"][p] * 1000),
                     "take_rate_year_ago": levels["rev"][p - 4] / (levels["gbv"][p - 4] * 1000)})
        gbv_g_prev = g_gbv
    t = pd.DataFrame(rows).set_index("quarter")
    return BaseCase(t, w, c, f, a_info)


def q4_lag_scenarios(qa: QuarterlyAssumptions | None = None) -> pd.DataFrame:
    """Q4'26 revenue under different check-in lag weights (how much Q3'26 GBV feeds Q4)."""
    qa = qa or QuarterlyAssumptions()
    k = kpis.load()
    g = kpis.growth()["gbv"]
    w_fit, _ = fit_lag1(lag_frame())
    w2, c2 = fit_lag2(lag_frame())
    base = base_case(qa)
    g_q4 = base.table.loc["Q4'26", "gbv_growth"]
    rows = {}
    for label, w in [("no lag (w = 0)", 0.0), (f"fitted (w = {w_fit:.2f}, base)", w_fit),
                     ("structural guess (w = 0.5)", 0.5)]:
        b = base_case(qa, w=w)
        rows[label] = {"w_on_Q3_GBV": w, "revenue_growth": b.table.loc["Q4'26", "revenue_growth"],
                       "revenue_mm": b.table.loc["Q4'26", "revenue_mm"]}
    g_rev2 = c2 + w2 @ np.array([g_q4, g["2026Q3"], g["2026Q2"]])
    rows[f"two-lag fit (t {w2[0]:.2f} / t-1 {w2[1]:.2f} / t-2 {w2[2]:.2f})"] = {
        "w_on_Q3_GBV": w2[1], "revenue_growth": g_rev2,
        "revenue_mm": k.loc["2025Q4", "revenue_mm"] * np.exp(g_rev2)}
    out = pd.DataFrame(rows).T
    out.attrs.update(q3_gbv_growth=float(np.expm1(g["2026Q3"])), q4_gbv_growth=float(np.expm1(g_q4)))
    return out


# --------------------------------------------------------------------------------------------
# E. What a revenue target requires (Q4'26)
# --------------------------------------------------------------------------------------------
def required_nights(target_mm: float, adr_x: float, take_change: float, b: BaseCase) -> float:
    """Q4'26 nights growth (simple %) needed to hit a revenue target.

    Q4'26 revenue = Q4'25 revenue * exp(take_change + w * GBV growth(Q3'26)
                                         + (1 - w) * (nights + ADR ex-FX + FX)),   all logs.
    take_change replaces the fitted constant c (c = the model's average take-rate drift).
    """
    k = kpis.load()
    g3 = kpis.growth()["gbv"]["2026Q3"]
    fx_q4 = b.fx.loc["Q4'26", "fx_effect"]
    need = np.log(target_mm / k.loc["2025Q4", "revenue_mm"])
    g_n = (need - take_change - b.w * g3) / (1 - b.w) - np.log1p(adr_x) - fx_q4
    return float(np.expm1(g_n))


def requirement_grid(target_mm: float, b: BaseCase,
                     adr_rows=(0.01, 0.02, None, 0.04),
                     take_cols=(None, 0.0, 0.005, 0.01)) -> pd.DataFrame:
    """Rows: ADR ex-FX growth; columns: take-rate change Y/Y; cells: nights growth required.
    None = the model's base value (ADR level; take drift c)."""
    adr_base = float(np.expm1(b.adr_info["level"]))
    rows = {}
    for a in adr_rows:
        a_val = adr_base if a is None else a
        r_label = f"ADR ex-FX {a_val:+.1%}" + (" (model)" if a is None else "")
        rows[r_label] = {}
        for t in take_cols:
            t_val = b.c if t is None else t
            c_label = f"take {t_val:+.1%}" + (" (model drift)" if t is None else
                                              " (guided 'up slightly')" if t == 0.005 else "")
            rows[r_label][c_label] = required_nights(target_mm, a_val, t_val, b)
    return pd.DataFrame(rows).T


def requirement_summary(b: BaseCase, targets: dict) -> pd.DataFrame:
    """For each target: nights needed at model ADR/take, and take change needed at model nights."""
    k = kpis.load()
    g3 = kpis.growth()["gbv"]["2026Q3"]
    t = b.table.loc["Q4'26"]
    adr = b.adr_info["level"]
    out = {}
    for name, x in targets.items():
        need = np.log(x / k.loc["2025Q4", "revenue_mm"])
        take_needed = need - b.w * g3 - (1 - b.w) * t["gbv_growth"]
        out[name] = {"target_mm": x, "revenue_growth_needed": float(np.expm1(need)),
                     "nights_needed_at_model_adr_take": required_nights(x, float(np.expm1(adr)), b.c, b),
                     "nights_needed_at_guided_take": required_nights(x, float(np.expm1(adr)), 0.005, b),
                     "take_change_needed_at_model_nights": float(take_needed),
                     "model_nights": float(np.expm1(t["nights_growth"]))}
    return pd.DataFrame(out).T
