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

## Archived snapshots (survivorship check)

`archive_monthly.parquet` holds monthly review counts for London, Lisbon, Mexico City, Tokyo and Los Angeles, taken from the Dec 2025, Mar 2026 and Jun 2026 snapshots. Each count comes from that snapshot's `visualisations/reviews.csv`, which has one row per review (`listing_id, date`).

```bash
uv run python scripts/fetch_archive.py   # ~0.5 GB into data/archive/
```

## Reported KPIs

`reported_kpis.csv` is tracked in git. It holds quarterly reported figures for Q1'23–Q3'26 from Airbnb's shareholder letters (SEC Form 8-K, Exhibit 99.1): nights & seats booked, GBV, ADR, revenue, revenue growth ex-FX as printed, net income, adjusted EBITDA and free cash flow. It was exported from a hand-built workbook with:

```bash
uv run python scripts/export_kpis.py path/to/ABNB_KPIs_Q1-23_to_Q3-26.xlsx
```

Q4'26 guidance comes from the Q3'26 letter and is set in [`src/abnb/config.py`](../src/abnb/config.py). The FY2027 consensus is a **placeholder**; set your own with `--consensus` or in the config.

## Revenue guidance vs actual

`guidance.csv` is tracked in git. It holds one row per quarter, Q4'22 to Q4'26:

- **Guidance:** the revenue range and guided Y/Y growth from the *previous* quarter's shareholder letter (Exhibit 99.1 to the Form 8-K, SEC EDGAR).
- **Actual:** the revenue the company then reported.
- **Source text:** the letter's URL, and the exact sentence each figure was parsed from.

Rebuild it with:

```bash
uv run python scripts/build_guidance.py   # caches the letters in data/raw/sec/
```

**Q4'26 consensus is a required, user-verified input** (`consensus_status = verify`). I couldn't find a dated consensus from a free source published after the Nov 5, 2026 guidance. The candidates I found, neither verified, are about $3.16bn (pre-guidance) and $3.226bn (a free estimates page, early Dec 2026). Set the value you trust in `src/abnb/config.py`.

## Exchange rates

`fx_ecb.csv` is tracked in git. It holds daily euro reference rates for USD, GBP, CAD, AUD, MXN, JPY and BRL from the [ECB Data Portal](https://data.ecb.europa.eu/) (series `EXR.D.<CCY>.EUR.SP00.A`), from Jan 2022 to the latest fix. USD crosses are derived from these. Refresh with `uv run python scripts/fetch_fx.py`.
