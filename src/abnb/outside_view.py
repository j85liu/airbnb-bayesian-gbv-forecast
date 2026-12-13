"""Outside view: how Airbnb's actual revenue has landed relative to its own guidance.

This replaces "analog launches" in a launch forecast. A mature, guided company's best
reference class is its own guidance record: 16 quarters (Q4'22-Q3'26) of guided range vs actual.

Surprise is measured as a SIZE, not only a beat/miss:
    s_mid  = actual / guidance midpoint - 1
    s_high = actual / guidance high end - 1
and modelled as
    s_mid = a + b * fx + e,     e ~ Student-t(df = 4, scale sigma)
where fx is the move in the currency basket between the guidance date and the end of the
quarter (see fx.window_move). Guidance is set at the rates prevailing when the letter is
written, so a dollar that weakens afterwards should add to the beat, and one that strengthens
should cut it.

The FX slope b is NOT estimated from the 16 surprises: FX moves after guidance are small
(+/-4%) and the free estimate is noise (90% interval about -0.2 to +0.5). Instead b is
BORROWED from a better-identified source: the FX effect Airbnb reports every quarter (revenue
growth minus ex-FX growth), regressed on the Y/Y basket move as a distributed lag. Its
contemporaneous coefficient b0 = 0.16 (se 0.09) is the sensitivity of the CURRENT quarter to
a move within it; the lagged term (0.17) reflects hedging that delays the rest. A single-term
fit (0.28) would overstate the within-quarter effect. The uncertainty in b0 is carried into
the prior. The free-b fit and the 0.28 slope are shown as alternatives.
Student-t errors: with n = 16, one unusual quarter should not dominate the fit. The df is FIXED
at 4 by assumption (it cannot be estimated from 16 points). Uncertainty in a and sigma comes
from a residual bootstrap.

The fitted model, evaluated at the FX move since the Q4'26 guidance (Nov 5, 2026) plus a
random walk for the rest of the quarter, is the PRIOR for Q4'26 revenue in the Bayesian update.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import fx
from .config import DATA

T_DF = 4.0


@lru_cache(maxsize=1)
def guidance() -> pd.DataFrame:
    g = pd.read_csv(DATA / "guidance.csv")
    q = g["quarter"].str.extract(r"Q(\d)'(\d\d)").astype(int)
    g["period"] = pd.PeriodIndex.from_fields(year=2000 + q[1], quarter=q[0], freq="Q")
    g["quarter_end"] = g["period"].dt.end_time.dt.normalize()
    return g.set_index("quarter")


def history(measure: str = "basket") -> pd.DataFrame:
    """Quarters with an actual: surprises and the FX move since the guidance date."""
    g = guidance().dropna(subset=["actual_mm"]).copy()
    g["s_mid"] = g["actual_mm"] / g["guide_mid_mm"] - 1
    g["s_high"] = g["actual_mm"] / g["guide_high_mm"] - 1
    g["half_width"] = g["guide_high_mm"] / g["guide_mid_mm"] - 1
    g["fx"] = [fx.window_move(d, e, measure) for d, e in zip(g["letter_date"], g["quarter_end"])]
    return g


def beat_rates(h: pd.DataFrame) -> pd.DataFrame:
    """Beat rates with a Jeffreys Beta(0.5, 0.5) posterior (sensible with n = 16)."""
    rows = {}
    for name, hit in {"> midpoint": h["s_mid"] > 0, "> high end": h["s_high"] > 0}.items():
        k, n = int(hit.sum()), len(hit)
        post = stats.beta(k + 0.5, n - k + 0.5)
        rows[name] = {"beats": k, "n": n, "rate": k / n, "posterior_mean": post.mean(),
                      "p05": post.ppf(0.05), "p95": post.ppf(0.95)}
    return pd.DataFrame(rows).T


def surprise_stats(h: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: {"mean": h[c].mean(), "sd": h[c].std(), "min": h[c].min(),
                             "max": h[c].max()} for c in ("s_mid", "s_high")}).T


@dataclass
class TFit:
    a: float
    b: float
    sigma: float
    df: float
    boot: np.ndarray  # bootstrap draws of (a, b, sigma)

    def predict_draws(self, x0, n: int, rng) -> np.ndarray:
        """Predictive draws of s_mid at FX move(s) x0, including parameter uncertainty."""
        i = rng.integers(0, len(self.boot), n)
        a, b, s = self.boot[i].T
        return a + b * x0 + s * rng.standard_t(self.df, n)


def pass_through(measure: str = "basket") -> dict:
    """Revenue FX pass-through, as a distributed lag (Q1'24-Q3'26, through the origin):

        fx_effect_t = b0 * fx_yoy_t + b1 * fx_yoy_{t-1} + e
    fx_effect_t = log(1 + reported growth) - log(1 + reported ex-FX growth)   (kpis.growth)
    fx_yoy_t    = Y/Y change in the quarterly-average log basket.

    The lag term captures Airbnb's hedging program, which delays the effect of currency moves.
    For a move AFTER guidance, within the same quarter, the relevant sensitivity is b0. No
    intercept: with no currency move there should be no FX effect. Also reported: the single-
    term fit (b = 0.28), used before this distinction was made.
    """
    import statsmodels.api as sm

    from . import kpis
    ix = fx.index(measure)
    q = ix.groupby(ix.index.to_period("Q")).mean()
    y = q.diff(4)
    d = pd.DataFrame({"fx_effect": kpis.growth()["fx"], "x0": y, "x1": y.shift(1)}).dropna()
    lag = sm.OLS(d["fx_effect"], d[["x0", "x1"]]).fit()
    one = sm.OLS(d["fx_effect"], d[["x0"]]).fit()
    return {"b": float(lag.params["x0"]), "se": float(lag.bse["x0"]),
            "b1": float(lag.params["x1"]), "b1_se": float(lag.bse["x1"]),
            "rmse": float(np.sqrt(lag.mse_resid)), "single_b": float(one.params["x0"]),
            "single_se": float(one.bse["x0"]), "r2": float(lag.rsquared), "n": len(d), "data": d}


def fit_t(y: np.ndarray, x: np.ndarray, df: float = T_DF, n_boot: int = 2000, seed: int = 7,
          fixed_b: tuple | None = None) -> TFit:
    """Maximum-likelihood regression with Student-t errors, and a residual bootstrap.

    fixed_b = (mean, sd): b is not estimated; the fit is on y - b_mean * x, and each bootstrap
    draw takes its b from N(mean, sd).
    """
    def nll(p, yy, b_fixed):
        if b_fixed is None:
            a, b, log_s = p
        else:
            (a, log_s), b = p, b_fixed
        return -stats.t.logpdf(yy - a - b * x, df, scale=np.exp(log_s)).sum()

    def mle(yy, b_fixed):
        b0, a0 = np.polyfit(x, yy, 1) if b_fixed is None else (b_fixed, np.mean(yy - b_fixed * x))
        s0 = np.log(np.std(yy - a0 - b0 * x) + 1e-4)
        p0 = [a0, b0, s0] if b_fixed is None else [a0, s0]
        r = optimize.minimize(nll, p0, args=(yy, b_fixed), method="Nelder-Mead",
                              options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
        if b_fixed is None:
            return r.x[0], r.x[1], np.exp(r.x[2])
        return r.x[0], b_fixed, np.exp(r.x[1])

    rng = np.random.default_rng(seed)
    b_fix = None if fixed_b is None else fixed_b[0]
    a, b, s = mle(y, b_fix)
    resid = y - a - b * x
    boot = []
    for _ in range(n_boot):
        bb = None if fixed_b is None else rng.normal(*fixed_b)
        yy = a + b * x + rng.choice(resid, len(y), replace=True)
        boot.append(mle(yy, bb))
    return TFit(a, b, s, df, np.array(boot))


def fx_move_q4_26(measure: str = "basket", asof=None, n: int = 100_000, seed: int = 11) -> dict:
    """FX move for Q4'26 so far (Nov 5 to the latest fix), plus simulated rest of the quarter.

    The rest of the quarter is a driftless random walk in the log rate, with the recent daily
    volatility. The quantity needed is the AVERAGE over the whole window minus the Nov 5 level.
    """
    g = guidance().loc["Q4'26"]
    ix = fx.index(measure)
    start, end = pd.Timestamp(g["letter_date"]), g["quarter_end"]
    asof = pd.Timestamp(asof) if asof is not None else ix.index.max()
    s0 = fx.level_at(ix, start)
    known = ix.loc[start + pd.Timedelta(days=1): min(asof, end)] - s0
    remaining = pd.bdate_range(asof + pd.Timedelta(days=1), end)
    total = len(known) + len(remaining)
    rng = np.random.default_rng(seed)
    if len(remaining):
        steps = rng.normal(0, fx.daily_vol(measure), (n, len(remaining)))
        path = known.iloc[-1] + steps.cumsum(axis=1)
        avg = (known.sum() + path.sum(axis=1)) / total
    else:
        avg = np.full(n, known.mean())
    return {"draws": avg, "known_days": len(known), "remaining_days": len(remaining),
            "move_to_date": float(known.iloc[-1]), "avg_so_far": float(known.mean()),
            "asof": asof.date().isoformat()}


def q4_26_prior(measure: str = "basket", n: int = 200_000, seed: int = 20261105,
                borrow_b: str = "b0") -> dict:
    """Prior draws of Q4'26 revenue ($mm) from the outside view, conditional on FX.

    borrow_b: "b0" (base) within-quarter pass-through; "single" the one-term 0.28 slope;
    "free" estimated from the 16 surprises.
    """
    h = history(measure)
    pt = pass_through(measure)
    fixed = {"b0": (pt["b"], pt["se"]), "single": (pt["single_b"], pt["single_se"]),
             "free": None}[borrow_b]
    fit = fit_t(h["s_mid"].to_numpy(), h["fx"].to_numpy(), fixed_b=fixed)
    fxq = fx_move_q4_26(measure, n=n)
    rng = np.random.default_rng(seed)
    s = fit.predict_draws(fxq["draws"], n, rng)
    g = guidance().loc["Q4'26"]
    rev = g["guide_mid_mm"] * (1 + s)
    return {"revenue": rev, "s_mid": s, "fit": fit, "fx": fxq, "guide": g, "pass_through": pt,
            "p_above_high": float((rev > g["guide_high_mm"]).mean()),
            "p_above_mid": float((rev > g["guide_mid_mm"]).mean())}


def ols_comparison(h: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    r = sm.OLS(h["s_mid"], sm.add_constant(h["fx"])).fit()
    return {"a": r.params["const"], "b": r.params["fx"], "b_se": r.bse["fx"],
            "resid_sd": np.sqrt(r.scale), "r2": r.rsquared}
