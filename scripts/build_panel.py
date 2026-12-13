"""Rebuild data/reviews.parquet, data/listings.parquet and data/monthly_by_city.csv
from raw Inside Airbnb downloads.

Expected layout (one folder per city, files as downloaded from insideairbnb.com/get-the-data):
    data/raw/<city>/reviews.csv.gz      full reviews file (id, listing_id, date, reviewer_id, ...)
    data/raw/<city>/listings.csv.gz     detailed listings file
<city> uses the slugs in src/abnb/config.py (london, paris, ..., new-york-city).

What is kept: review ids, dates and reviewer ids, without review text or reviewer names.
For listings, ~60 typed columns (prices stay in LOCAL currency and are renamed price_local).

Usage:  uv run python scripts/build_panel.py [--download]
        --download fetches the current snapshot for each city first (see URLS below).
"""
import argparse
import urllib.request
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"

# Current snapshots used in this project (Sep 2026). Update the dates for a newer snapshot.
URLS = {
    "london": "united-kingdom/england/london/2026-09-17",
    "paris": "france/ile-de-france/paris/2026-09-16",
    "rome": "italy/lazio/rome/2026-09-17",
    "madrid": "spain/comunidad-de-madrid/madrid/2026-09-17",
    "lisbon": "portugal/lisbon/lisbon/2026-09-19",
    "los-angeles": "united-states/ca/los-angeles/2026-09-14",
    "san-francisco": "united-states/ca/san-francisco/2026-09-14",
    "new-york-city": "united-states/ny/new-york-city/2026-09-14",
    "toronto": "canada/on/toronto/2026-09-16",
    "mexico-city": "mexico/df/mexico-city/2026-09-23",
    "sydney": "australia/nsw/sydney/2026-09-16",
    "tokyo": "japan/kant%C5%8D/tokyo/2026-09-25",
}

LISTING_NUMERIC = [
    "host_listings_count", "host_total_listings_count", "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights", "maximum_nights", "minimum_nights_avg_ntm",
    "maximum_nights_avg_ntm", "availability_30", "availability_60", "availability_90",
    "availability_365", "availability_eoy", "number_of_reviews", "number_of_reviews_ltm",
    "number_of_reviews_l30d", "number_of_reviews_ly", "estimated_occupancy_l365d",
    "estimated_revenue_l365d", "review_scores_rating", "review_scores_accuracy",
    "review_scores_cleanliness", "review_scores_checkin", "review_scores_communication",
    "review_scores_location", "review_scores_value", "calculated_host_listings_count",
    "calculated_host_listings_count_entire_homes", "calculated_host_listings_count_private_rooms",
    "calculated_host_listings_count_shared_rooms", "reviews_per_month",
]
LISTING_DATES = ["last_scraped", "host_since", "first_review", "last_review", "calendar_last_scraped"]
LISTING_TEXT = [
    "source", "name", "host_is_superhost", "host_response_time", "host_identity_verified",
    "neighbourhood_cleansed", "neighbourhood_group_cleansed", "property_type", "room_type",
    "bathrooms_text", "has_availability", "license", "instant_bookable", "amenities",
]


def download():
    for city, path in URLS.items():
        for f in ("reviews.csv.gz", "listings.csv.gz"):
            dest = RAW / city / f
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://data.insideairbnb.com/{path}/data/{f}"
            print("downloading", url)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
            with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as out:
                while chunk := r.read(1 << 20):
                    out.write(chunk)


def num(col):  # tolerant numeric cast ("$1,234.00", "95%", "N/A" -> number or NULL)
    return f"TRY_CAST(regexp_replace(CAST({col} AS VARCHAR), '[$,%]', '', 'g') AS DOUBLE)"


def build():
    con = duckdb.connect()
    cities = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    rev_sql, lst_sql = [], []
    for c in cities:
        rv, ls = RAW / c / "reviews.csv.gz", RAW / c / "listings.csv.gz"
        rev_sql.append(f"""SELECT '{c}' AS city, CAST(listing_id AS BIGINT) AS listing_id,
            CAST(id AS BIGINT) AS review_id, CAST(date AS DATE) AS review_date,
            CAST(reviewer_id AS BIGINT) AS reviewer_id
            FROM read_csv('{rv}', header=true, all_varchar=true)""")
        cols = [f"'{c}' AS city", "CAST(id AS BIGINT) AS listing_id", "CAST(host_id AS BIGINT) AS host_id",
                f"{num('price')} AS price_local",
                f"{num('host_response_rate')} / 100 AS host_response_rate",
                f"{num('host_acceptance_rate')} / 100 AS host_acceptance_rate"]
        cols += [f"TRY_CAST({d} AS DATE) AS {d}" for d in LISTING_DATES]
        cols += [f"{num(n)} AS {n}" for n in LISTING_NUMERIC]
        cols += [f"CAST({t} AS VARCHAR) AS {t}" for t in LISTING_TEXT]
        lst_sql.append(f"SELECT {', '.join(cols)} FROM read_csv('{ls}', header=true, all_varchar=true)")

    con.execute(f"COPY ({' UNION ALL '.join(rev_sql)}) TO '{DATA / 'reviews.parquet'}' (FORMAT parquet)")
    con.execute(f"COPY ({' UNION ALL '.join(lst_sql)}) TO '{DATA / 'listings.parquet'}' (FORMAT parquet)")
    # Monthly panel: reviews, listings reviewed that month, listings with their first review that month.
    con.execute(f"""COPY (
        WITH r AS (SELECT city, listing_id, date_trunc('month', review_date) AS month
                   FROM '{DATA / 'reviews.parquet'}'),
             f AS (SELECT city, listing_id, min(month) AS first_month FROM r GROUP BY ALL)
        SELECT r.city, CAST(r.month AS DATE) AS month, count(*) AS reviews,
               count(DISTINCT r.listing_id) AS listings_with_review,
               count(DISTINCT CASE WHEN r.month = f.first_month THEN r.listing_id END)
                   AS new_listings_first_review
        FROM r JOIN f USING (city, listing_id) GROUP BY ALL ORDER BY 1, 2
    ) TO '{DATA / 'monthly_by_city.csv'}' (HEADER)""")
    print("built reviews.parquet, listings.parquet, monthly_by_city.csv for", cities)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    if ap.parse_args().download:
        download()
    build()
