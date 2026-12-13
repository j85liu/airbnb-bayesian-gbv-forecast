"""Reported quarterly KPIs (data/reported_kpis.csv, from Airbnb's shareholder letters).

The benchmark is nights & experiences booked: it is reported every quarter, it is a count
(no price or FX in it), and it is the closest reported metric to a count of stays.
Growth is Y/Y LOG growth, comparing a quarter with the same quarter a year earlier, which
removes seasonality without a seasonal model.
"""
import numpy as np
import pandas as pd

from .config import DATA


def load() -> pd.DataFrame:
    k = pd.read_csv(DATA / "reported_kpis.csv", parse_dates=["quarter_start"])
    k.index = k["quarter_start"].dt.to_period("Q")
    k.index.name = "quarter"
    return k.drop(columns=["quarter_start"])


def nights_yoy(k: pd.DataFrame | None = None) -> pd.Series:
    """Y/Y log growth of reported nights booked."""
    k = load() if k is None else k
    return np.log(k["nights_booked_mm"]).diff(4).rename("nights")
