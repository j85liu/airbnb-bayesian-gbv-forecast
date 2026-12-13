"""Run the whole analysis end to end: calibration, Bayesian drivers, Monte Carlo, sensitivity.

Writes outputs/results.json, outputs/tables/*.csv and outputs/figures/*.png.
Usage:  uv run python scripts/run_pipeline.py [--survivorship A|B] [--consensus 16000]
"""
import argparse
import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from abnb import calibration, kpis, montecarlo, panel, plots, sensitivity, survivorship
from abnb.config import (NAIVE_CITIES, OUTPUTS, SURVIVAL_RANGE_CITIES, SURVIVORSHIP_METHOD,
                         Assumptions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--survivorship", default=SURVIVORSHIP_METHOD, choices=["A", "B"])
    ap.add_argument("--consensus", type=float, default=None, help="FY2027 revenue consensus, $mm")
    ap.add_argument("--skip-cohorts", action="store_true", help="skip the slow cohort chart")
    args = ap.parse_args()

    a = Assumptions()
    if args.consensus:
        a = replace(a, fy27_revenue_consensus_mm=args.consensus)
    tables = OUTPUTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    # 1. Calibration
    f = calibration.frame(args.survivorship)
    f.to_csv(tables / "calibration_frame.csv")
    insample = pd.concat([calibration.in_sample(f, t) for t in ("revenue_x", "stays", "stays_bk", "nights")])
    insample.to_csv(tables / "calibration_in_sample.csv", index=False)
    oos_all, rmse = {}, {}
    for t in ("revenue_x", "stays_bk", "nights"):
        oos_all[t] = calibration.expanding_oos(f, t)
        r = calibration.oos_rmse(oos_all[t])
        rmse[t] = {**r.round(4).to_dict(), "n": r.attrs["n"]}
        oos_all[t].to_csv(tables / f"oos_{t}.csv")
    levels = calibration.levels_regression(f, kpis.load()["revenue_mm"])

    # 2-3. Bayesian drivers and Monte Carlo
    d = montecarlo.drivers(f, a)
    sim = montecarlo.simulate(d, a)
    summary = montecarlo.summarize(sim, a)
    drivers = montecarlo.drivers_table(d)
    drivers.to_csv(tables / "drivers.csv")
    d.filters["stays"].mean.to_csv(tables / "stays_filter.csv")

    # 4. Sensitivity (for Option A, also swing the survival curve: flattest vs steepest city)
    vd = sensitivity.variance_decomposition(sim)
    alt = {"panel_cities": (calibration.frame(args.survivorship, cities=NAIVE_CITIES), f,
                            "11 cities (with Tokyo)", "10 cities (base)")}
    if args.survivorship == "A":
        curve = survivorship.fit_hazard()
        curve.table().to_csv(tables / "hazard_curve.csv", index=False)
        lo, hi = (survivorship.fit_hazard(tuple(SURVIVAL_RANGE_CITIES[k])) for k in ("low", "high"))
        alt["survivorship"] = (calibration.frame("A", lo), calibration.frame("A", hi),
                               "Lisbon curve", "London curve")
        print(curve.table().round(4).to_string(index=False))
    tor = sensitivity.tornado(f, a, alt_frames=alt)
    tor.to_csv(tables / "tornado.csv", index=False)

    # 5. Charts
    plots.naive_vs_reported(f)
    if args.survivorship == "A":
        plots.naive_vs_reported(f, corrected=True)
        plots.hazard(survivorship.fit_hazard(), lo, hi)
    if not args.skip_cohorts:
        plots.cohorts(panel.cohort_reviews())
    plots.oos(oos_all["revenue_x"], "panel vs reported revenue growth ex-FX")
    plots.distribution(sim, a.fy27_revenue_consensus_mm, summary["p_revenue_above_consensus"])
    plots.tornado(tor, tor.attrs["base_p"])
    plots.variance_shares(vd)

    results = {
        "survivorship_method": args.survivorship,
        "assumptions": {k: v for k, v in asdict(a).items() if k != "extra"},
        "calibration_in_sample": insample.round(4).to_dict(orient="records"),
        "oos_rmse": rmse,
        "levels_regression": {k: float(v) for k, v in levels.items()},
        "drivers_fy27_log_growth": drivers.round(4).to_dict(orient="index"),
        "forecast": summary,
        "variance_shares": vd.round(4).to_dict(),
        "tornado": tor.round(4).to_dict(orient="records"),
    }
    (OUTPUTS / "results.json").write_text(json.dumps(results, indent=2, default=float))

    pd.set_option("display.width", 200)
    print(insample.round(3).to_string(index=False))
    print("OOS RMSE:", json.dumps(rmse))
    print("Levels regression (spurious):", {k: round(float(v), 3) for k, v in levels.items()})
    print(drivers.round(4))
    rv = summary["revenue_27"]
    print(f"FY2027 revenue $mm: P10 {rv['p10']:,.0f}  P50 {rv['p50']:,.0f}  P90 {rv['p90']:,.0f}")
    print(f"P(revenue > {a.fy27_revenue_consensus_mm:,.0f}) = {summary['p_revenue_above_consensus']:.1%}")
    print(vd.round(3).to_string())
    print(tor[["assumption", "low", "high", "p_low", "p_high", "swing_p"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
