"""
Starter loader for the Inside Airbnb panel (12 cities, Sep 2026 snapshots).

Files (in data/, see data/README.md):
  reviews.parquet        19.3M rows: city, listing_id, review_id, review_date, reviewer_id
  listings.parquet       445k rows: one row per listing, ~60 cleaned columns (prices in LOCAL currency)
  monthly_by_city.csv    city x month: reviews, listings_with_review, new_listings_first_review

Setup:  pip install pandas pyarrow duckdb matplotlib
Source: Inside Airbnb (insideairbnb.com), CC BY 4.0. Review text and reviewer names were dropped.
"""
from pathlib import Path

import duckdb
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
PANEL_EX_NYC = ["london", "paris", "rome", "madrid", "lisbon", "los-angeles", "san-francisco",
                "toronto", "mexico-city", "sydney", "tokyo"]  # NYC excluded: Local Law 18 (Sep 2023)

# Small files: plain pandas is fine.
monthly = pd.read_csv(DATA / "monthly_by_city.csv", parse_dates=["month"])
listings = pd.read_parquet(DATA / "listings.parquet")

# Reviews (19M rows): pandas works with ~2-3 GB of RAM; DuckDB queries the file without loading it.
con = duckdb.connect()
REVIEWS = str(DATA / "reviews.parquet")


def quarterly_panel(cities=PANEL_EX_NYC, start="2018-01-01", end="2026-07-01") -> pd.DataFrame:
    """Quarterly review counts for the chosen cities, with Y/Y growth."""
    q = con.execute(
        f"""SELECT date_trunc('quarter', review_date) AS quarter, count(*) AS reviews
            FROM '{REVIEWS}'
            WHERE city IN ({",".join("'" + c + "'" for c in cities)})
              AND review_date >= DATE '{start}' AND review_date < DATE '{end}'
            GROUP BY 1 ORDER BY 1"""
    ).df()
    q["yoy"] = q["reviews"].pct_change(4)
    return q


def cohort_reviews(city: str) -> pd.DataFrame:
    """Reviews by month and by listing cohort (year of first review): a start on survivorship analysis."""
    return con.execute(
        f"""WITH r AS (SELECT listing_id, review_date FROM '{REVIEWS}' WHERE city = '{city}'),
                 c AS (SELECT listing_id, year(min(review_date)) AS cohort FROM r GROUP BY 1)
            SELECT date_trunc('month', review_date) AS month, cohort, count(*) AS reviews
            FROM r JOIN c USING (listing_id) GROUP BY 1, 2 ORDER BY 1, 2"""
    ).df()


if __name__ == "__main__":
    print(monthly.head())
    print(listings[["city", "room_type", "price_local", "minimum_nights", "number_of_reviews_ltm",
                    "estimated_occupancy_l365d"]].describe(include="all").T)
    print(quarterly_panel().tail(10))
