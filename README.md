# airbnb-bayesian-gbv-forecast

An independent research project that forecasts Airbnb's (ABNB) FY2027 nights & seats booked, gross booking value (GBV) and revenue from a free alternative-data panel: [Inside Airbnb](https://insideairbnb.com) guest reviews for 12 cities. The output is a probability distribution rather than a point estimate. It comes from a calibrated review signal, conjugate Bayesian updating and Monte Carlo simulation, and ends with **P(FY2027 revenue > consensus)** and a breakdown of which assumptions drive the answer.

The emphasis is on **reasoning about data bias**. Taken at face value, the raw panel overstates Airbnb's growth by 2–3×.

> **Status:** end-to-end v2. Survivorship is now measured directly from archived snapshots ("Option A"); the constant-hazard "Option B" remains available with `--survivorship B`. Next: the story notebook and a one-page summary.

![Panel vs reported](outputs/figures/fig1_panel_vs_reported_corrected.png)

## The problem in one paragraph

Review counts in 11 cities (ex-NYC) grow 24–44% Y/Y in 2024–Q2'26, while reported nights grow 7–16%. There are three reasons:

- **Survivorship.** A snapshot only contains listings that are active today, so the reviews of delisted listings are missing and older periods are undercounted.
- **Review-rate drift.** The share of stays that get a review changes over time.
- **Panel skew.** The panel is 11 large, tourist-heavy cities, not Airbnb's global mix.

New York is excluded: Local Law 18 (Sep 2023) removed most short-term listings, a regulatory break unrelated to demand.

## Method (v1)

| Step | What | Where |
|---|---|---|
| Panel | Monthly review counts by city, summed to calendar quarters | [`panel.py`](src/abnb/panel.py) |
| Targets | Reported KPIs as Y/Y log growth. Revenue ex-FX is the **primary** target: revenue is recognised at check-in, and reviews follow stays. Nights booked is secondary, because it is counted at booking and leads stays. | [`kpis.py`](src/abnb/kpis.py) |
| Calibration | `panel growth = stays growth + drift`. Quarterly Y/Y growth regressions, with levels shown only as a spurious-regression contrast. Expanding-window out-of-sample tests against naive benchmarks. | [`calibration.py`](src/abnb/calibration.py) |
| Bayes | Local-level models (conjugate normal updates, written as a Kalman filter) for underlying stays growth, panel drift, ADR growth ex-FX and take-rate change | [`bayes.py`](src/abnb/bayes.py) |
| Monte Carlo | FY2027 = FY2026 base × exp(nights + ADR + FX + take), with correlated nights/ADR shocks | [`montecarlo.py`](src/abnb/montecarlo.py) |
| Sensitivity | Tornado over assumptions; exact variance decomposition of log revenue | [`sensitivity.py`](src/abnb/sensitivity.py) |

Every assumption is set, with a comment explaining it, in [`config.py`](src/abnb/config.py).

## Quickstart

```bash
uv sync
# data: see data/README.md (reported_kpis.csv is in git; the review panel must be rebuilt)
uv run python scripts/run_pipeline.py --consensus 16000
```

## Disclaimer

This is independent research for educational purposes. It is **not investment advice**. It uses public data only. The FY2027 consensus figure is a configurable placeholder, not a sourced estimate.

## Data credit

Review and listing data: [Inside Airbnb](https://insideairbnb.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reported KPIs: Airbnb shareholder letters (public SEC filings).

## License

MIT, see [LICENSE](LICENSE).
