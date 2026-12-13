"""Run the analysis end to end: coverage test -> survival curve -> corrected panel -> validation.

Writes outputs/results.json, outputs/tables/*.csv and outputs/figures/*.png.
Usage:  uv run python scripts/run_pipeline.py [--skip-cohorts]
"""
import argparse
import json

from abnb import coverage, panel, plots, survivorship, validation
from abnb.config import CITIES, OUTPUTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cohorts", action="store_true", help="skip the slow cohort chart")
    args = ap.parse_args()
    tables = OUTPUTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    # 1. Coverage test (all 12 cities): which cities enter the panel and the survival fit.
    cov = coverage.run()
    cov["table"].to_csv(tables / "coverage_test.csv")
    cov["pairs"].to_csv(tables / "snapshot_pairs.csv", index=False)

    # 2. Survival curve from archived snapshots, plus leave-one-city-out curves.
    curve = survivorship.fit_hazard(cov["fit_cities"], cov["drop_snapshots"])
    loco = {c: survivorship.fit_hazard([f for f in cov["fit_cities"] if f != c], cov["drop_snapshots"])
            for c in cov["fit_cities"]}
    curve.table().to_csv(tables / "hazard_curve.csv", index=False)

    # 3. Corrected panel and validation against reported nights.
    monthly = panel.monthly_by_city()
    s = validation.series(monthly, curve, cov)
    s.to_csv(tables / "panel_vs_nights.csv")
    stats = validation.stats_table(s)
    stats.to_csv(tables / "error_stats.csv")
    vint = validation.vintages(cov)
    vint.to_csv(tables / "vintages.csv", index=False)

    # 4. Figures.
    n_all, n_panel = len(CITIES), len(cov["panel_cities"])
    plots.headline(s, n_all, n_panel)
    plots.raw_signal(s, n_all)
    if not args.skip_cohorts:
        plots.cohorts(panel.cohort_reviews())
    flagged = list(cov["table"].index[cov["table"]["rule1_break"]])
    plots.break_test(cov["deviation"], flagged)
    plots.snapshot_test(cov["pairs"])
    plots.survival(curve, loco)
    plots.vintages(vint)

    results = {
        "panel_cities": cov["panel_cities"],
        "fit_cities": cov["fit_cities"],
        "dropped_snapshots": {c: [f"{d:%Y-%m-%d}" for d in v] for c, v in cov["drop_snapshots"].items()},
        "hazard": curve.table().round(4).to_dict("records"),
        "yoy_bias_by_age": {a: round(float(curve.yoy_bias(a)), 4) for a in (3, 6, 12, 24, 36)},
        "error_stats": stats.round(4).to_dict("index"),
        "vintages": vint.drop(columns="city_list").round(4).to_dict("records"),
    }
    (OUTPUTS / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(stats.round(4))
    print(vint.drop(columns="city_list").round(4))


if __name__ == "__main__":
    main()
