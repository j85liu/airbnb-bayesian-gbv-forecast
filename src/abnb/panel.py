"""Loaders for the Inside Airbnb review panel (12 cities, Sep 2026 snapshots).

Files (in data/, see data/README.md):
  reviews.parquet        19.3M rows: city, listing_id, review_id, review_date, reviewer_id
  listings.parquet       445k rows: one row per listing, ~60 columns (prices in LOCAL currency)
  monthly_by_city.csv    city x month: reviews, listings_with_review, new_listings_first_review

Source: Inside Airbnb (insideairbnb.com), CC BY 4.0. Review text and reviewer names dropped.
"""
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from .config import DATA, NAIVE_CITIES, PANEL_CITIES

REVIEWS = str(DATA / "reviews.parquet")


@lru_cache(maxsize=1)
def monthly_by_city() -> pd.DataFrame:
    """City x month review counts (from monthly_by_city.csv, built by scripts/build_panel.py)."""
    m = pd.read_csv(DATA / "monthly_by_city.csv", parse_dates=["month"])
    return m.sort_values(["city", "month"]).reset_index(drop=True)


def quarterly(monthly: pd.DataFrame, value: str = "reviews", cities=PANEL_CITIES) -> pd.Series:
    """Sum a monthly city panel to calendar quarters for the chosen cities."""
    m = monthly[monthly["city"].isin(cities)]
    q = m.groupby(m["month"].dt.to_period("Q"))[value].sum()
    q.index.name = "quarter"
    return q


def yoy_log(s: pd.Series) -> pd.Series:
    """Y/Y log growth of a quarterly series: log(x_t / x_{t-4})."""
    return np.log(s).diff(4)


def cohort_reviews(cities=NAIVE_CITIES) -> pd.DataFrame:
    """Reviews by quarter and by listing cohort (year of the listing's first review).

    In a single snapshot every cohort is made only of listings that SURVIVED to Sep 2026,
    so old periods are missing the reviews of listings that have since been delisted.
    """
    city_list = ",".join(f"'{c}'" for c in cities)
    return duckdb.execute(
        f"""WITH r AS (SELECT listing_id, review_date FROM '{REVIEWS}' WHERE city IN ({city_list})),
                 c AS (SELECT listing_id, year(min(review_date)) AS cohort FROM r GROUP BY 1)
            SELECT date_trunc('quarter', review_date) AS quarter, cohort, count(*) AS reviews
            FROM r JOIN c USING (listing_id) GROUP BY 1, 2 ORDER BY 1, 2"""
    ).df()
