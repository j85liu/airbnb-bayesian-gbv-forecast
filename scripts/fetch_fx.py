"""Download ECB euro reference exchange rates to data/fx_ecb.csv (tracked in git, small).

Source: European Central Bank Data Portal, series EXR.D.<CCY>.EUR.SP00.A (daily reference
rates, units of currency per euro). Re-use of ECB statistics is permitted with attribution.
USD crosses are derived in src/abnb/fx.py: USD per unit of X = (USD per EUR) / (X per EUR).

Usage:  uv run python scripts/fetch_fx.py
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CCYS = ["USD", "GBP", "CAD", "AUD", "MXN", "JPY", "BRL"]
URL = ("https://data-api.ecb.europa.eu/service/data/EXR/D.{ccys}.EUR.SP00.A"
       "?startPeriod=2022-01-01&format=csvdata")


def main():
    raw = urllib.request.urlopen(URL.format(ccys="+".join(CCYS)), timeout=120).read().decode()
    df = pd.read_csv(io.StringIO(raw), usecols=["CURRENCY", "TIME_PERIOD", "OBS_VALUE"])
    df = df.rename(columns={"CURRENCY": "ccy", "TIME_PERIOD": "date", "OBS_VALUE": "per_eur"})
    df = df.dropna().sort_values(["ccy", "date"])
    out = ROOT / "data" / "fx_ecb.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows, {df['date'].min()} to {df['date'].max()}")
    print(df.groupby("ccy")["date"].max())


if __name__ == "__main__":
    main()
