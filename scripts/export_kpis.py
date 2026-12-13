"""Export the reported inputs from the "Quarterly KPIs" sheet to data/reported_kpis.csv.

Only reported figures are exported (no derived ratios): derived metrics such as take rate
and Y/Y growth are recomputed in src/abnb/kpis.py so that every number has one definition.

Usage:  uv run python scripts/export_kpis.py [path/to/ABNB_KPIs_Q1-23_to_Q3-26.xlsx]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XLSX = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "ABNB_KPIs_Q1-23_to_Q3-26.xlsx"
OUT = ROOT / "data" / "reported_kpis.csv"

# Sheet row label -> output column. Units: nights in millions, GBV in $bn, everything else $mm.
ROWS = {
    "Nights & Seats Booked": "nights_booked_mm",
    "Gross Booking Value (GBV)": "gbv_bn",
    "ADR (GBV per night, reported)": "adr_usd",
    "Revenue": "revenue_mm",
    "Y/Y growth ex-FX (reported)": "revenue_yoy_exfx",
    "Net income (loss)": "net_income_mm",
    "Adjusted EBITDA": "adj_ebitda_mm",
    "Free cash flow": "fcf_mm",
}

raw = pd.read_excel(XLSX, sheet_name="Quarterly KPIs", header=None)
header_row = raw.index[raw[0] == "Metric"][0]
quarters = raw.iloc[header_row, 2:].dropna().tolist()  # e.g. "Q1'23"

out = {}
for i in range(header_row + 1, len(raw)):
    label = str(raw.iat[i, 0]).strip()
    if label in ROWS and ROWS[label] not in out and raw.iat[i, 1] != "TTM":
        out[ROWS[label]] = pd.to_numeric(raw.iloc[i, 2 : 2 + len(quarters)], errors="coerce").to_numpy()

df = pd.DataFrame(out)
df.insert(0, "quarter", quarters)
q = df["quarter"].str.extract(r"Q(\d)'(\d\d)").astype(int)
df.insert(1, "quarter_start", pd.PeriodIndex.from_fields(year=2000 + q[1], quarter=q[0], freq="Q").start_time.date)
df.to_csv(OUT, index=False)
print(f"wrote {OUT} ({len(df)} quarters)")
print(df.to_string(index=False))
