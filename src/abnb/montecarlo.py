"""Monte Carlo simulation of FY2027 nights, GBV and revenue.

    Nights_27  = Nights_26 * exp(g_nights)
    GBV_27     = GBV_26    * exp(g_nights + g_adr_x + g_fx)
    Revenue_27 = Rev_26    * exp(g_nights + g_adr_x + g_fx + g_take)

g_* are FY2027 log growth rates. Working on annual totals sidesteps take-rate seasonality
(revenue is recognised at check-in, so Q1 take rate is ~9% and Q3 ~18%): the annual ratio is
stable at ~13.4-13.6%, and g_take is its change. g_nights is STAYS growth from the filter; at
an annual level booked and stayed nights grow alike except for booking-timing shifts
(Reserve Now Pay Later), handled by `nights_booked_adj`, which affects reported nights only.

FY2026 base = Q1-Q3 reported + simulated Q4'26 around guidance.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import bayes, kpis
from .config import Assumptions


@dataclass
class Drivers:
    """Posterior predictive (mean, sd) of each FY2027 log-growth driver."""
    nights: tuple
    adr_x: tuple
    take: tuple
    fx: tuple
    rho: float
    filters: dict


def drivers(f: pd.DataFrame, a: Assumptions, use_panel: bool = True) -> Drivers:
    fit_window = f.loc["2023Q1":]
    st = bayes.stays_filter(fit_window, a, use_panel=use_panel)
    mu, mu_var = st.last_mean[0], st.last_cov[0, 0]
    n_m, n_v = bayes.forecast_average(mu, mu_var, a.stays_process_sd ** 2, a.horizons,
                                      a.stays_phi, a.stays_long_run)

    adr = bayes.local_level(f["adr_x"].dropna(), 0.02, 0.03, a.adr_process_sd, a.adr_obs_sd)
    a_m, a_v = bayes.forecast_average(adr.last_mean[0], adr.last_cov[0, 0],
                                      a.adr_process_sd ** 2, a.horizons)
    tk = bayes.local_level(f["take"].dropna(), 0.0, 0.01, a.take_process_sd, a.take_obs_sd)
    t_m, t_v = bayes.forecast_average(tk.last_mean[0], tk.last_cov[0, 0],
                                      a.take_process_sd ** 2, a.horizons)
    return Drivers(nights=(n_m, np.sqrt(n_v)), adr_x=(a_m, np.sqrt(a_v)), take=(t_m, np.sqrt(t_v)),
                   fx=(a.fx_mean, a.fx_sd), rho=a.rho_nights_adr,
                   filters={"stays": st, "adr_x": adr, "take": tk})


def simulate(d: Drivers, a: Assumptions, z: dict | None = None) -> pd.DataFrame:
    """Draw FY2027 outcomes. Pass `z` (standard normals) to reuse draws across scenarios."""
    if z is None:
        z = standard_normals(a.n_draws, a.seed)
    base = kpis.fy2026_base()
    # Correlated nights / ADR shocks (Cholesky of a 2x2 correlation matrix).
    zn = z["nights"]
    za = d.rho * z["nights"] + np.sqrt(1 - d.rho ** 2) * z["adr"]
    g_n = d.nights[0] + d.nights[1] * zn
    g_a = d.adr_x[0] + d.adr_x[1] * za
    g_fx = d.fx[0] + d.fx[1] * z["fx"]
    g_t = d.take[0] + d.take[1] * z["take"]

    rev26 = base["revenue_q1q3"] + a.q4_26_revenue_mean_mm + a.q4_26_revenue_sd_mm * z["q4_rev"]
    gbv26 = base["gbv_q1q3"] + base["gbv_q4_25"] * np.exp(
        np.log1p(a.q4_26_gbv_growth) + a.q4_26_gbv_growth_sd * z["q4_gbv"])
    n26 = base["nights_q1q3"] + base["nights_q4_25"] * np.exp(
        np.log1p(a.q4_26_nights_growth) + a.q4_26_nights_growth_sd * z["q4_nights"])

    return pd.DataFrame({
        "g_nights": g_n, "g_adr_x": g_a, "g_fx": g_fx, "g_take": g_t,
        "revenue_26": rev26, "gbv_26": gbv26, "nights_26": n26,
        "nights_27": n26 * np.exp(g_n + a.nights_booked_adj),
        "gbv_27": gbv26 * np.exp(g_n + g_a + g_fx),
        "revenue_27": rev26 * np.exp(g_n + g_a + g_fx + g_t),
    })


def standard_normals(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    keys = ["nights", "adr", "fx", "take", "q4_rev", "q4_gbv", "q4_nights"]
    return {k: rng.standard_normal(n) for k in keys}


def summarize(sim: pd.DataFrame, a: Assumptions) -> dict:
    pct = [5, 10, 25, 50, 75, 90, 95]
    out = {}
    for col in ["nights_27", "gbv_27", "revenue_27"]:
        out[col] = {f"p{p}": float(np.percentile(sim[col], p)) for p in pct}
        out[col]["mean"] = float(sim[col].mean())
    out["revenue_growth_27"] = {f"p{p}": float(np.percentile(sim["revenue_27"] / sim["revenue_26"] - 1, p))
                                for p in pct}
    out["p_revenue_above_consensus"] = float((sim["revenue_27"] > a.fy27_revenue_consensus_mm).mean())
    out["consensus_mm"] = a.fy27_revenue_consensus_mm
    return out


def drivers_table(d: Drivers) -> pd.DataFrame:
    rows = {k: {"mean": getattr(d, k)[0], "sd": getattr(d, k)[1]}
            for k in ("nights", "adr_x", "fx", "take")}
    return pd.DataFrame(rows).T
