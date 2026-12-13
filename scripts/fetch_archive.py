"""Download archived Inside Airbnb review files for the survivorship check (Option A).

Inside Airbnb keeps roughly the last 12 months of quarterly snapshots online. For each
(city, snapshot) we download `visualisations/reviews.csv` (listing_id, date: the same review
set as the full `data/reviews.csv.gz`, without text) and reduce it to monthly review counts.

Why this identifies survivorship: a review written in month m appears in every later snapshot
as long as its listing is still active. Comparing the count for the same month m across two
snapshots taken months apart measures how many reviews disappeared with delisted listings.

Output: data/archive_monthly.parquet with columns city, snapshot, month, reviews.
The raw CSVs are kept under data/archive/ (gitignored) so the step can be re-run offline.

Usage:  uv run python scripts/fetch_archive.py
"""
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "archive"
OUT = ROOT / "data" / "archive_monthly.parquet"

# Snapshot publish dates taken from insideairbnb.com/get-the-data (archived data, Dec 2026).
# Cities chosen to span regions: EMEA (London, Lisbon), LatAm (Mexico City), APAC (Tokyo), NA (LA).
SNAPSHOTS = {
    "london": ("united-kingdom/england/london", ["2025-12-13", "2026-03-21", "2026-06-19"]),
    "lisbon": ("portugal/lisbon/lisbon", ["2025-12-25", "2026-03-26", "2026-06-23"]),
    "mexico-city": ("mexico/df/mexico-city", ["2025-12-29", "2026-03-30", "2026-06-15"]),
    "tokyo": ("japan/kant%C5%8D/tokyo", ["2025-12-29", "2026-03-30", "2026-06-30"]),
    "los-angeles": ("united-states/ca/los-angeles", ["2026-03-16", "2026-06-15"]),
}
BASE = "https://data.insideairbnb.com"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def main() -> None:
    con = duckdb.connect()
    frames = []
    for city, (path, dates) in SNAPSHOTS.items():
        for snap in dates:
            dest = ARCHIVE / city / snap / "reviews.csv"
            download(f"{BASE}/{path}/{snap}/visualisations/reviews.csv", dest)
            # The file is treated purely as data: DuckDB parses two typed columns from it.
            df = con.execute(
                """SELECT date_trunc('month', CAST(date AS DATE)) AS month, count(*) AS reviews
                   FROM read_csv(?, header=true, columns={'listing_id': 'BIGINT', 'date': 'VARCHAR'})
                   WHERE date IS NOT NULL GROUP BY 1""",
                [str(dest)],
            ).df()
            df.insert(0, "snapshot", pd.Timestamp(snap))
            df.insert(0, "city", city)
            frames.append(df)
            print(f"{city:12s} {snap}  {df['reviews'].sum():>10,} reviews")
    pd.concat(frames).sort_values(["city", "snapshot", "month"]).to_parquet(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
