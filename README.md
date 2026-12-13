# Measuring and correcting bias in a scraped alt-data panel

An independent research project. [Inside Airbnb](https://insideairbnb.com) publishes free scrapes of Airbnb listings and their guest reviews. Counted naively, those reviews say Airbnb grows 20–45% a year, while Airbnb reports 7–12% growth in nights booked. This project measures where the gap comes from, corrects it using public data only, and checks the corrected panel against the reported numbers.

![Raw vs corrected review panel vs reported nights](outputs/figures/fig1_headline.png)

**Story notebook:** [notebooks/01_story.ipynb](notebooks/01_story.ipynb)

## Result

Y/Y growth vs reported nights booked, Q1'24–Q2'26 (10 quarters):

| Panel | Mean error | MAE | Correlation |
|---|---|---|---|
| Raw, 12 cities | +17.5pp | 17.5pp | 0.40 |
| Raw, 10 cities that pass the coverage test | +14.0pp | 14.0pp | 0.64 |
| **Corrected, 10 cities** | **−0.7pp** | **0.8pp** | **0.81** |
| *Naive benchmark: last quarter's reported growth* | −0.1pp | 1.4pp | −0.20 |

The corrected panel tracks the direction of growth (correlation 0.81, vs −0.20 for the naive benchmark), even though under alternative modelling choices its average miss is comparable to the naive benchmark's (see limitations).

**Point in time.** Each archived snapshot (Dec 2025, Mar 2026, Jun 2026, Sep 2026) is read as if it were the latest data, for its newest complete quarter:

- The raw panel reads 29–30% each time.
- The corrected panel reads 8.2–9.1%, against reported nights of 8.8–10.3%.

## What goes wrong, and how it is measured

1. **Survivorship.** A snapshot contains only listings that are active on the scrape date. Delisted listings take their whole review history with them, so older quarters are undercounted and Y/Y growth is overstated.
   - *Measurement:* the same past month shows fewer reviews in each later archived snapshot. With a delisting hazard that is piecewise constant in review age, the log of that decline is linear in the hazards, so non-negative least squares fits the survival curve directly.
   - *Result:* about 17% of recent reviews disappear within a year, falling to 10% a year for reviews older than four years. That inflates Y/Y growth by about 17pp for the newest quarter and 13pp for old ones.
2. **Coverage changes.** Three rules, with thresholds fixed before the test was run, are applied to all 12 cities:
   - *Rule 1, structural break:* a city's Y/Y differs from the other cities' median by more than 25pp for at least two quarters. This flags **New York** (Local Law 18, Sep 2023) and **Tokyo**. Both are dropped from the panel.
   - *Rule 2, coverage expansion:* old months *gain* reviews between snapshots, which is impossible without new coverage. This flags **Mexico City** and **Tokyo**, which are kept out of the survival fit.
   - *Rule 3, partial scrape:* old months fall more than 15% in a quarter. This drops the **Mar 2026** snapshots of London, Paris, Rome, Toronto and Sydney.
3. **Panel mix.** Twelve large tourist cities are not Airbnb's global mix. This is not corrected (see limitations).

| Step | Code |
|---|---|
| Monthly review counts by city | [`panel.py`](src/abnb/panel.py) |
| Coverage test, Rules 1–3 | [`coverage.py`](src/abnb/coverage.py) |
| Survival curve and correction | [`survivorship.py`](src/abnb/survivorship.py) |
| Error statistics and point-in-time check | [`validation.py`](src/abnb/validation.py) |
| Every threshold and assumption, with its reason | [`config.py`](src/abnb/config.py) |

## Limitations

- **The method is less precise than the fit suggests.** The correction removes about 15pp, so it depends on the hazard being right to within about 10%. Leaving one city out of the curve, using a constant hazard, or dropping Mexico City moves the mean error between −2.2pp and +0.3pp.
- **Rule 1 can drop real signal.** A city that genuinely grows faster or slower than the rest would also be flagged. Here, no city was excluded on divergence alone: New York's break has an external cause (Local Law 18), and Tokyo also fails Rule 2 (coverage expansion).
- **Two biases are not corrected and could offset each other:** the review rate (the share of stays that get reviewed) and the panel mix. In 2026 the corrected panel runs about 1pp below reported nights, which is consistent with growth coming from markets outside the panel.
- **The panel and the benchmark measure different things:** reviews follow stays, while nights are counted at booking.
- **The survival curve rests on assumptions and a short archive:**
  - the hazard depends only on review age;
  - it is stable over time;
  - one curve fits every city;
  - the archive covers 9 months.
- **The sample is small:** 10 quarters, with the benchmark staying between 7% and 12% growth.

## Reproduce

```bash
uv sync
uv run python scripts/build_panel.py --download   # Sep 2026 review panel, ~3 GB raw (see data/README.md)
uv run python scripts/fetch_archive.py            # archived snapshots, 12 cities, ~1.1 GB raw
uv run python scripts/run_pipeline.py             # outputs/tables, outputs/figures, outputs/results.json
uv run jupyter lab notebooks/01_story.ipynb
```

```
src/abnb/    config, panel, kpis, coverage, survivorship, validation, plots
scripts/     build_panel, fetch_archive, export_kpis, run_pipeline
notebooks/   01_story.ipynb
outputs/     results.json, tables/, figures/
data/        gitignored except README.md and reported_kpis.csv
```

## Disclaimer

This is independent research for educational purposes. It is **not investment advice**. It uses public data only.

## Data credits

Review and listing data: [Inside Airbnb](https://insideairbnb.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reported KPIs: Airbnb shareholder letters (public SEC filings).

## License

MIT, see [LICENSE](LICENSE).
