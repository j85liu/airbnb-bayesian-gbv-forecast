"""Quarterly forecast pipeline (Q4'26 headline, Q4'26-Q4'27), built step by step.

Usage:  uv run python scripts/run_q4.py
Writes outputs/q4/*.csv, outputs/q4/results.json and outputs/figures/fig_q4_*.png.
"""
import json

import numpy as np
import pandas as pd

from abnb import outside_view as ov
from abnb import plots
from abnb.config import OUTPUTS

OUT = OUTPUTS / "q4"


def step2_outside_view(res: dict) -> dict:
    h = ov.history("basket")
    h[["guide_low_mm", "guide_high_mm", "guide_mid_mm", "actual_mm", "s_mid", "s_high", "fx",
       "letter_date"]].to_csv(OUT / "outside_view_history.csv")
    br = ov.beat_rates(h)
    br.to_csv(OUT / "outside_view_beat_rates.csv")
    ss = ov.surprise_stats(h)
    base = ov.q4_26_prior("basket", borrow_b=True)
    variants = {}
    for meas in ("basket", "eur"):
        for borrow in (True, False):
            p = base if (meas, borrow) == ("basket", True) else ov.q4_26_prior(meas, borrow_b=borrow)
            r = p["revenue"]
            variants[f"{meas}, {'b from pass-through' if borrow else 'b fitted freely'}"] = {
                "b": p["fit"].b, "a": p["fit"].a, "sigma": p["fit"].sigma,
                "fx_move_mean": float(p["fx"]["draws"].mean()),
                "p10": np.percentile(r, 10), "p50": np.percentile(r, 50), "p90": np.percentile(r, 90),
                "p_above_high": p["p_above_high"], "p_above_mid": p["p_above_mid"]}
    var = pd.DataFrame(variants).T
    var.to_csv(OUT / "outside_view_prior_variants.csv")
    free = ov.fit_t(h["s_mid"].to_numpy(), h["fx"].to_numpy())
    plots.outside_view(h, base["fit"], free, base)
    np.save(OUT / "prior_q4_26_revenue.npy", base["revenue"])
    pt = base["pass_through"]
    res["step2_outside_view"] = {
        "beat_rates": br.round(4).to_dict(orient="index"),
        "surprise_stats": ss.round(5).to_dict(orient="index"),
        "fx_pass_through": {k: pt[k] for k in ("b", "se", "r2", "n")},
        "q4_26_fx": {k: v for k, v in base["fx"].items() if k != "draws"},
        "prior_variants": var.round(4).to_dict(orient="index"),
    }
    print(h[["guide_mid_mm", "guide_high_mm", "actual_mm", "s_mid", "s_high", "fx"]].round(4).to_string())
    print(br.round(3).to_string())
    print(ss.round(4).to_string())
    print(f"pass-through b={pt['b']:.3f} se={pt['se']:.3f} R2={pt['r2']:.2f} n={pt['n']}")
    print("Q4'26 FX:", {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in res["step2_outside_view"]["q4_26_fx"].items()})
    print(var.round(4).to_string())
    return base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    step2_outside_view(res)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
