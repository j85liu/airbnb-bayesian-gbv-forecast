"""Which assumptions and drivers matter most.

Two complementary views:
1. Variance decomposition of the OUTCOME. log Revenue_27 is a sum of independent pieces
   (base year, nights, ADR, FX, take rate), so its variance splits exactly into each piece's
   variance, plus the nights x ADR covariance (assigned half to each of the two).
2. Tornado over ASSUMPTIONS. Each assumption is swung across its range (config.TORNADO_RANGES)
   with everything else at base. We rerun the whole model with the same random draws
   (common random numbers, so differences are not simulation noise) and record the change
   in P(revenue > consensus) and in median revenue.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from . import montecarlo
from .config import TORNADO_RANGES, Assumptions


def variance_decomposition(sim: pd.DataFrame) -> pd.Series:
    parts = {
        "FY2026 base (Q4'26)": np.log(sim["revenue_26"]),
        "Nights growth": sim["g_nights"],
        "ADR growth ex-FX": sim["g_adr_x"],
        "FX": sim["g_fx"],
        "Take rate": sim["g_take"],
    }
    var = {k: np.var(v) for k, v in parts.items()}
    cov_na = np.cov(sim["g_nights"], sim["g_adr_x"])[0, 1]
    var["Nights growth"] += cov_na
    var["ADR growth ex-FX"] += cov_na
    total = np.var(np.log(sim["revenue_27"]))
    s = pd.Series(var) / total
    s["(check: sum)"] = s.sum()
    return s


def tornado(f: pd.DataFrame, a: Assumptions, ranges: dict = TORNADO_RANGES) -> pd.DataFrame:
    z = montecarlo.standard_normals(a.n_draws, a.seed)

    def run(assump):
        d = montecarlo.drivers(f, assump)
        s = montecarlo.simulate(d, assump, z)
        return (float((s["revenue_27"] > assump.fy27_revenue_consensus_mm).mean()),
                float(np.median(s["revenue_27"])))

    base_p, base_med = run(a)
    rows = []
    for name, (lo, hi) in ranges.items():
        p_lo, m_lo = run(replace(a, **{name: lo}))
        p_hi, m_hi = run(replace(a, **{name: hi}))
        rows.append({"assumption": name, "low": lo, "high": hi, "base": getattr(a, name),
                     "p_low": p_lo, "p_high": p_hi, "median_low": m_lo, "median_high": m_hi,
                     "swing_p": abs(p_hi - p_lo), "swing_median": abs(m_hi - m_lo)})
    # The panel itself, as an on/off switch.
    d = montecarlo.drivers(f, a, use_panel=False)
    s = montecarlo.simulate(d, a, z)
    p_off = float((s["revenue_27"] > a.fy27_revenue_consensus_mm).mean())
    rows.append({"assumption": "use_panel", "low": "off", "high": "on", "base": "on",
                 "p_low": p_off, "p_high": base_p, "median_low": float(np.median(s["revenue_27"])),
                 "median_high": base_med, "swing_p": abs(base_p - p_off),
                 "swing_median": abs(base_med - float(np.median(s["revenue_27"])))})
    out = pd.DataFrame(rows).sort_values("swing_p", ascending=False).reset_index(drop=True)
    out.attrs.update(base_p=base_p, base_median=base_med)
    return out
