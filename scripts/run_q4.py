"""Quarterly forecast pipeline (Q4'26 headline, Q4'26-Q4'27), built step by step.

Usage:  uv run python scripts/run_q4.py
Writes outputs/q4/*.csv, outputs/q4/results.json and outputs/figures/fig_q4_*.png.
"""
import json

import numpy as np
import pandas as pd

from abnb import drivers as dr
from abnb import kpis
from abnb import outside_view as ov
from abnb import plots
from abnb.config import OUTPUTS, QuarterlyAssumptions

OUT = OUTPUTS / "q4"


def step2_outside_view(res: dict) -> dict:
    h = ov.history("basket")
    h[["guide_low_mm", "guide_high_mm", "guide_mid_mm", "actual_mm", "s_mid", "s_high", "fx",
       "letter_date"]].to_csv(OUT / "outside_view_history.csv")
    br = ov.beat_rates(h)
    br.to_csv(OUT / "outside_view_beat_rates.csv")
    ss = ov.surprise_stats(h)
    base = ov.q4_26_prior("basket", borrow_b="b0")
    variants = {}
    labels = {"b0": "b = within-quarter pass-through (base)", "single": "b = single-term pass-through",
              "free": "b fitted freely"}
    for meas in ("basket", "eur"):
        for borrow in ("b0", "single", "free"):
            p = base if (meas, borrow) == ("basket", "b0") else ov.q4_26_prior(meas, borrow_b=borrow)
            r = p["revenue"]
            variants[f"{meas}, {labels[borrow]}"] = {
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
        "fx_pass_through": {k: pt[k] for k in ("b", "se", "b1", "b1_se", "single_b", "single_se",
                                                "rmse", "n")},
        "q4_26_fx": {k: v for k, v in base["fx"].items() if k != "draws"},
        "prior_variants": var.round(4).to_dict(orient="index"),
    }
    print(h[["guide_mid_mm", "guide_high_mm", "actual_mm", "s_mid", "s_high", "fx"]].round(4).to_string())
    print(br.round(3).to_string())
    print(ss.round(4).to_string())
    print(f"pass-through b0={pt['b']:.3f} (se {pt['se']:.3f}) b1={pt['b1']:.3f} (se {pt['b1_se']:.3f}); "
          f"single-term {pt['single_b']:.3f}; n={pt['n']}")
    print("Q4'26 FX:", {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in res["step2_outside_view"]["q4_26_fx"].items()})
    print(var.round(4).to_string())
    return base


def step3_drivers(res: dict, qa: QuarterlyAssumptions) -> dr.BaseCase:
    # 3a. Check-in lag (highlighted): fit, out-of-sample test, Q4'26 scenarios.
    o = dr.lag_oos()
    rm = dr.lag_oos_rmse(o)
    o.to_csv(OUT / "checkin_lag_oos.csv")
    rm.to_csv(OUT / "checkin_lag_oos_rmse.csv")
    scen = dr.q4_lag_scenarios(qa)
    scen.to_csv(OUT / "checkin_lag_q4_scenarios.csv")
    w2, c2 = dr.fit_lag2(dr.lag_frame())
    plots.checkin_lag(o, rm, scen, ov.guidance().loc["Q4'26"])
    # 3b. Driver base case per quarter.
    b = dr.base_case(qa)
    b.table.to_csv(OUT / "driver_base_case.csv")
    b.fx.to_csv(OUT / "fx_path.csv")
    res["step3_drivers"] = {
        "checkin_lag": {"w": b.w, "c": b.c, "two_lag_weights": w2.tolist(), "two_lag_c": c2,
                        "oos_rmse": rm.round(5).to_dict(orient="index"),
                        "q4_scenarios": scen.round(4).to_dict(orient="index"), **scen.attrs},
        "fx": {"asof": b.fx.attrs["asof"], "q4_move_since_guidance": b.fx.attrs["move_q4"],
               "path": b.fx[["basket_yoy", "model_effect", "fx_effect"]].round(5).to_dict(orient="index")},
        "adr": b.adr_info,
        "nights_start_ex_rnpl": float(dr.nights_path(qa).attrs["start_ex_rnpl"]),
        "base_case": b.table.round(5).to_dict(orient="index"),
    }
    pd.set_option("display.width", 200)
    print(o.round(4).to_string()); print(rm.round(4).to_string())
    print(f"w = {b.w:.3f}, c = {b.c:.4f}; two-lag weights {np.round(w2, 2)}")
    print(scen.round(4).to_string())
    print(b.fx.round(4).to_string())
    print(b.table.round(4).T.to_string())
    return b


def step4_requirements(res: dict, b: dr.BaseCase, qa: QuarterlyAssumptions):
    g = ov.guidance().loc["Q4'26"]
    targets = {"guidance high end": g["guide_high_mm"], "guidance midpoint": g["guide_mid_mm"]}
    if qa.q4_26_consensus_mm is not None:
        targets["consensus (user-verified)"] = qa.q4_26_consensus_mm
    else:
        for c, lbl in zip(qa.q4_26_consensus_candidates, ("pre-guidance", "early Dec")):
            targets[f"consensus? ({lbl}, unverified)"] = c
    summ = dr.requirement_summary(b, targets)
    summ.to_csv(OUT / "requirements_summary.csv")
    grids = {}
    md = []
    for name in ("guidance high end", "guidance midpoint"):
        grid = dr.requirement_grid(targets[name], b)
        grid.to_csv(OUT / f"requirements_grid_{name.replace(' ', '_')}.csv")
        grids[name] = grid.round(4).to_dict(orient="index")
        md.append(f"Q4'26 nights growth needed for the {name} (${targets[name]:,.0f}mm)\n\n"
                  + (grid * 100).round(1).astype(str).add("%").to_markdown() + "\n")
    (OUT / "requirements_grid.md").write_text("\n".join(md))
    gq = kpis.growth()["nights"]["2026Q3"]
    plots.requirements(summ, float(np.expm1(gq)), float(np.expm1(gq - qa.rnpl_boost_q3_26)))
    res["step4_requirements"] = {"summary": summ.round(5).to_dict(orient="index"), "grids": grids}
    print(summ.round(4).to_string())
    print("\n".join(md))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    qa = QuarterlyAssumptions()
    step2_outside_view(res)
    b = step3_drivers(res, qa)
    step4_requirements(res, b, qa)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
