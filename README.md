# airbnb-bayesian-gbv-forecast

An independent research project that forecasts Airbnb's (ABNB) FY2027 nights & seats booked, gross booking value (GBV) and revenue from a free alternative-data panel: [Inside Airbnb](https://insideairbnb.com) guest reviews. The output is a probability distribution rather than a point estimate. It comes from a bias-corrected and calibrated review signal, conjugate Bayesian updating and Monte Carlo simulation, and ends with **P(FY2027 revenue > consensus)** and a breakdown of what drives the answer.

The emphasis is on **transparent reasoning about data bias**. Taken at face value, the raw panel overstates Airbnb's growth by 2–3×.

- **Story notebook:** [notebooks/01_story.ipynb](notebooks/01_story.ipynb)
- **One-page summary:** [outputs/summary.md](outputs/summary.md)

## Results

| FY2027 | P10 | P50 | P90 |
|---|---|---|---|
| Revenue ($bn) | 15.4 | **16.2** (+13% Y/Y) | 17.1 |
| GBV ($bn) | 116 | 123 | 129 |
| Nights & seats booked (mm) | 642 | 659 | 678 |

**P(FY2027 revenue > $16.0bn placeholder consensus) ≈ 64%.** The exceedance curve gives the probability for any other consensus figure. The answer is driven mostly by FX and by how long the 2026 nights acceleration lasts. The review panel itself moves it by less than one point (details below).

![Panel vs reported](outputs/figures/fig1_panel_vs_reported_corrected.png)

## The problem, and what was done about it

Review counts in 11 cities (ex-NYC) grow 24–44% Y/Y in 2024–Q2'26, while reported nights grow 7–16%. There are three reasons:

1. **Survivorship.** A snapshot contains only listings active today, so the reviews of delisted listings are missing.
   - *Measured* from archived snapshots: comparing the same past months across quarterly scrapes gives the review loss by age. About 22% of recent reviews disappear within a year, falling to about 11% a year for old ones. This inflates Y/Y growth by 13–21pp, most for the latest quarters, so a constant-hazard assumption would not remove it.
   - The correction brings 2024–25 panel growth to 5–11%, against reported 7–12%.
2. **Review-rate drift.** The share of stays that get reviewed changes over time. It is left in a calibrated drift term, which ends up at about −2pp and is stable.
3. **Panel skew.** The panel is big tourist cities, not Airbnb's global mix.
   - In 2026 the corrected panel *slows* to ~6% while Airbnb *accelerates*, consistent with the reported regional commentary that growth is coming from expansion markets.
   - **Tokyo is dropped** from the base panel: archived snapshots show its coverage expanding.
   - **NYC is excluded** because of Local Law 18 (Sep 2023), a regulatory break, and is kept in the data as a worked example.

![Survival curve](outputs/figures/fig_survival.png)

## Method

| Step | What | Code |
|---|---|---|
| Panel | Monthly review counts by city, summed to calendar quarters | [`panel.py`](src/abnb/panel.py) |
| Survivorship | Piecewise-constant hazard by review age, fitted by non-negative least squares on count changes across archived snapshots. Each month is divided by its survival probability. | [`survivorship.py`](src/abnb/survivorship.py) |
| Targets | Reported KPIs as **quarterly** Y/Y log growth. Ex-FX revenue is primary (recognised at check-in, like reviews). Nights booked is secondary (counted at booking). Two stays proxies. | [`kpis.py`](src/abnb/kpis.py) |
| Calibration | `panel growth = stays growth + drift`. Ratio (slope 1) and OLS on growth; levels shown only as the spurious-regression contrast; Newey-West SEs; expanding-window out-of-sample vs naive benchmarks. | [`calibration.py`](src/abnb/calibration.py) |
| Bayes | Local-level models (conjugate normal updates, written as a Kalman filter) for stays growth + panel drift, ADR ex-FX and take-rate change | [`bayes.py`](src/abnb/bayes.py) |
| Monte Carlo | FY2027 = FY2026 (Q4 at guidance) × exp(nights + ADR + FX + take), 200k draws. Nights growth mean-reverts; the nights–ADR correlation is an assumption. | [`montecarlo.py`](src/abnb/montecarlo.py) |
| Sensitivity | Tornado over assumptions and data choices; exact variance decomposition | [`sensitivity.py`](src/abnb/sensitivity.py) |

Every assumption is set, with a comment explaining it, in [`config.py`](src/abnb/config.py).

![Tornado](outputs/figures/fig5_tornado.png)

## Honest caveats

- **Small sample.** Only 10–14 quarters are available. Out of sample, the panel beats naive benchmarks for ex-FX revenue (RMSE 2.7pp vs 3.3pp) but not for nights.
- **Timing.** The Sep 2026 snapshot ends *before* the Q3'26 print, so as of December 2026 it adds little beyond reported data. Its practical use is nowcasting from the next snapshot ahead of an earnings release.
- **Survival curve.** It comes from 3 cities and 9 months of archives, and assumes attrition depends only on review age.

The notebook closes with a full limitations section and a list of what richer data would add.

## Reproduce

```bash
uv sync
uv run python scripts/build_panel.py --download   # review panel, ~3 GB raw (see data/README.md)
uv run python scripts/fetch_archive.py            # archived snapshots for the survival curve, ~0.5 GB
uv run python scripts/run_pipeline.py --consensus 16000   # tables, figures, outputs/results.json
uv run jupyter lab notebooks/01_story.ipynb
```

`data/reported_kpis.csv` (reported quarterly KPIs) is tracked in git, so no spreadsheet is needed. Use `--survivorship B` to run the constant-hazard alternative.

```
src/abnb/      config, panel, kpis, survivorship, calibration, bayes, montecarlo, sensitivity, plots
scripts/       build_panel, fetch_archive, export_kpis, run_pipeline
notebooks/     01_story.ipynb
outputs/       summary.md, results.json, tables/, figures/
data/          gitignored except README.md and reported_kpis.csv
```

## Disclaimer

This is independent research for educational purposes. It is **not investment advice**. It uses public data only. The FY2027 consensus figure is a configurable placeholder, not a sourced estimate.

## Data credit

Review and listing data: [Inside Airbnb](https://insideairbnb.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reported KPIs: Airbnb shareholder letters (public SEC filings).

## License

MIT, see [LICENSE](LICENSE).
