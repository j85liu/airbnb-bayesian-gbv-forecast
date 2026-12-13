"""Every assumption in one place. Each value is a choice, with the reason next to it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

# --- Panel ------------------------------------------------------------------------------------
CITIES = ["london", "paris", "rome", "madrid", "lisbon", "los-angeles", "san-francisco",
          "new-york-city", "toronto", "mexico-city", "sydney", "tokyo"]
REGION = {"london": "EMEA", "paris": "EMEA", "rome": "EMEA", "madrid": "EMEA", "lisbon": "EMEA",
          "los-angeles": "NA", "san-francisco": "NA", "new-york-city": "NA", "toronto": "NA",
          "mexico-city": "LatAm", "sydney": "APAC", "tokyo": "APAC"}
# Scrape date of each city's current snapshot (Sep 2026). Review ages are measured from it.
CURRENT_SNAPSHOT = {
    "london": "2026-09-17", "paris": "2026-09-16", "rome": "2026-09-17", "madrid": "2026-09-17",
    "lisbon": "2026-09-19", "los-angeles": "2026-09-14", "san-francisco": "2026-09-14",
    "new-york-city": "2026-09-14", "toronto": "2026-09-16", "mexico-city": "2026-09-23",
    "sydney": "2026-09-16", "tokyo": "2026-09-25",
}
# Guests can review up to 14 days after check-out and the snapshots end mid/late September, so
# Q3'26 is incomplete. The last quarter used is Q2'26.
LAST_FULL_QUARTER = "2026Q2"
# Comparison window with reported nights. 2023 is excluded: its Y/Y growth compares with 2022,
# when the panel cities were still recovering from COVID at very different speeds.
VALIDATION_START = "2024Q1"

# --- Survivorship (survivorship.py) -----------------------------------------------------------
# Delisting hazard is piecewise constant in review age (months): [0,6), [6,12), [12,24), [24,48), 48+.
HAZARD_AGE_EDGES = (0, 6, 12, 24, 48)
# Months younger than this at the earlier snapshot are skipped: reviews are still arriving.
MIN_AGE_MONTHS = 2.0
# Skip tiny early months: their ratios are noise.
MIN_MONTH_COUNT = 50

# --- Coverage test (coverage.py). Thresholds were set BEFORE running the test. ---------------
# Rule 1, structural break: a city's Y/Y review growth differs from the rest of the panel by
# more than this, in at least BREAK_MIN_QUARTERS consecutive quarters of the validation window.
# 25pp is far outside normal city-to-city spread (most cities sit within +/-15pp of the rest).
BREAK_PP = 0.25
BREAK_MIN_QUARTERS = 2
# Rule 2, coverage expansion: in a clean panel, the review count for a PAST month can only fall
# between snapshots (listings leave; reviews are not back-dated). If the median count of months
# older than 12 months RISES between two snapshots by more than this, the scrape found listings
# it had missed before.
EXPANSION_TOL = 0.01
OLD_MONTH_AGE = 12.0
# Rule 3, partial scrape: if that median FALLS by more than this between consecutive snapshots
# (about 5x the normal 3-month loss), the later snapshot is treated as incomplete and dropped;
# the test is rerun without it. This removes the snapshot, not the city.
PARTIAL_DROP = 0.15
