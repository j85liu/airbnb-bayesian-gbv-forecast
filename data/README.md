# Data

Everything in this folder except this README and `reported_kpis.csv` is gitignored: the files are too large for GitHub. All of it can be rebuilt from public sources.

## Inside Airbnb review panel

Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Snapshots dated 13 Sep – 3 Oct 2026, for 12 cities: London, Paris, Rome, Madrid, Lisbon, Los Angeles, San Francisco, New York City, Toronto, Mexico City, Sydney and Tokyo.

| File | Rows | Contents |
|---|---|---|
| `reviews.parquet` | 19.3M | `city, listing_id, review_id, review_date, reviewer_id`. Every review for listings present in the Sep 2026 snapshots. Review text and reviewer names are dropped. |
| `listings.parquet` | 445k | One row per listing with ~60 typed columns. `price_local` is in **local currency**. |
| `monthly_by_city.csv` | 2.4k | City × month: `reviews`, `listings_with_review`, `new_listings_first_review`. |

Rebuild:

```bash
uv run python scripts/build_panel.py --download   # downloads to data/raw/<city>/ (~3 GB), then builds
```

The snapshot dates are listed in `URLS` in [`scripts/build_panel.py`](../scripts/build_panel.py). Inside Airbnb keeps only about the last 12 months of snapshots online, so once these dates roll off you'll need a newer snapshot or an archive request on their site.

## Archived snapshots (survival curve and coverage test)

`archive_monthly.parquet` holds monthly review counts for all 12 cities, taken from the Dec 2025, Mar 2026 and Jun 2026 snapshots (Mar and Jun only for Los Angeles, San Francisco and New York). These feed the survival curve and the coverage test (Rules 2 and 3). Each count comes from that snapshot's `visualisations/reviews.csv`, which has one row per review (`listing_id, date`).

```bash
uv run python scripts/fetch_archive.py   # ~1.1 GB into data/archive/
```

## Reported KPIs

`reported_kpis.csv` is tracked in git. It holds quarterly reported figures for Q1'23–Q3'26 from Airbnb's shareholder letters (SEC Form 8-K, Exhibit 99.1): nights & seats booked, GBV, ADR, revenue, revenue growth ex-FX as printed, net income, adjusted EBITDA and free cash flow. It was exported from a hand-built workbook with:

```bash
uv run python scripts/export_kpis.py path/to/ABNB_KPIs_Q1-23_to_Q3-26.xlsx
```

The analysis uses only `nights_booked_mm` (nights & experiences booked), as Y/Y log growth.
