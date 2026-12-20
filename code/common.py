"""Shared data, splits, features and metrics for *Time-Series Forecasting: Tomorrow's Number*.

Every chapter script imports from here. Nothing in this file is tuned on the test periods.

The running example: hourly ride demand in New York City (yellow taxi, green taxi and
high-volume for-hire vehicles such as Uber and Lyft), from NYC TLC trip records.
Hours are local wall-clock time, as TLC records them (see DATA.md on clock changes).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "code" / "out"

# ---------------------------------------------------------------------------
# Periods (fixed for the whole book)
# ---------------------------------------------------------------------------
FIRST_HOUR = pd.Timestamp("2019-02-01 00:00")   # first month with Uber/Lyft records
LAST_HOUR = pd.Timestamp("2026-10-31 23:00")    # last month published when the data was frozen
TRAIN = (pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31 23:00"))   # after COVID
TEST = (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31 23:00"))
NEWEST = (pd.Timestamp("2026-01-01"), LAST_HOUR)   # drift period; clean test for models with earlier cutoffs

# The forecast: issued at 18:00 on day D-1 for each hour of day D (6 to 29 hours ahead).
ISSUE_HOUR = 18
LAST_KNOWN_HOUR = ISSUE_HOUR - 1   # 17:00 on D-1 is the last complete hour at issue time

# Congestion pricing in Manhattan started on this date (a step change in the taxi series).
CONGESTION_PRICING = pd.Timestamp("2025-01-05")

# LightGBM settings used for the first-pass model (Chapters 1, 4, 6, 8)
LGBM_PARAMS = dict(n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1, random_state=0)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_zone_hourly() -> pd.DataFrame:
    """Hourly pickups per taxi zone: columns hour_local, zone, taxi, app (int counts).

    Only zone-hours with at least one pickup are stored; missing rows mean zero."""
    return pd.read_parquet(DATA / "rides_zone_hourly.parquet")


def load_zones() -> pd.DataFrame:
    """TLC zone lookup: LocationID -> Borough, Zone, service_zone."""
    return pd.read_csv(DATA / "taxi_zone_lookup.csv").set_index("LocationID")


def full_hours(start=FIRST_HOUR, end=LAST_HOUR) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h")


def city_hourly(zh: pd.DataFrame | None = None) -> pd.DataFrame:
    """Citywide hourly series: taxi, app and rides (= taxi + app), zeros filled for empty hours."""
    zh = load_zone_hourly() if zh is None else zh
    g = zh.groupby("hour_local")[["taxi", "app"]].sum().reindex(full_hours(), fill_value=0)
    g["rides"] = g.taxi + g.app
    g.index.name = "hour_local"
    return g.astype("int64")


def borough_hourly(zh: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly rides by borough (columns), zeros filled."""
    zh = load_zone_hourly() if zh is None else zh
    b = load_zones().Borough
    z = zh.assign(borough=zh.zone.map(b), rides=zh.taxi + zh.app)
    return z.pivot_table(index="hour_local", columns="borough", values="rides", aggfunc="sum")\
            .reindex(full_hours(), fill_value=0).fillna(0).astype("int64")


def load_weather() -> pd.DataFrame:
    """Hourly New York weather (Central Park point), local time: actuals (ERA5 reanalysis) and the
    forecast issued the day before (from 2022). Run code/get_data.py first."""
    p = DATA / "weather_nyc.parquet"
    if not p.exists():
        raise FileNotFoundError("data/weather_nyc.parquet missing: run  python code/get_data.py")
    return pd.read_parquet(p).set_index("time")


def in_period(index: pd.DatetimeIndex, period) -> np.ndarray:
    return (index >= period[0]) & (index <= period[1])


# ---------------------------------------------------------------------------
# Features known at issue time (18:00 on D-1)
# ---------------------------------------------------------------------------
def us_holidays(years=range(2019, 2028)):
    import holidays
    return holidays.US(state="NY", years=years)


def issue_time_features(y: pd.Series, weather: pd.DataFrame | None = None,
                        actual_weather: bool = False) -> pd.DataFrame:
    """Features for target hour t, using only what is known at 18:00 on the day before t.

    lag168, lag336: same hour 1 and 2 weeks earlier (always known).
    lag_d2: same hour two days earlier (known for every hour of D at 18:00 on D-1).
    last_known: the 17:00 value on D-1.
    temp_fc, rain_fc: the day-before weather forecast (actual_weather=True swaps in actuals: a leak,
    used only in Chapter 4 to measure it)."""
    idx = y.index
    hol = us_holidays()
    F = pd.DataFrame(index=idx)
    F["hour"] = idx.hour
    F["dow"] = idx.dayofweek
    F["doy"] = idx.dayofyear
    F["hol"] = np.array([d in hol for d in idx.date])
    F["lag168"] = y.shift(168)
    F["lag336"] = y.shift(336)
    F["lag_d2"] = y.shift(48)
    day = pd.Series(idx.normalize(), index=idx)
    F["last_known"] = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=LAST_KNOWN_HOUR)).map(y).values
    if weather is not None:
        t, r = (("temperature_2m", "precipitation") if actual_weather
                else ("temperature_2m_previous_day1", "precipitation_previous_day1"))
        F["temp_fc"] = weather[t].reindex(idx).values
        F["rain_fc"] = weather[r].reindex(idx).values
    return F


# ---------------------------------------------------------------------------
# Baselines and metrics
# ---------------------------------------------------------------------------
def seasonal_naive(y: pd.Series, lag: int = 168) -> pd.Series:
    return y.shift(lag)


def mean_of_weeks(y: pd.Series, k: int = 4) -> pd.Series:
    return sum(y.shift(168 * i) for i in range(1, k + 1)) / k


def _aligned(a, b):
    a, b = pd.Series(a), pd.Series(b)
    m = a.notna() & b.notna()
    return a[m].astype(float), b[m].astype(float)


def mae(actual, pred) -> float:
    a, p = _aligned(actual, pred)
    return float((a - p).abs().mean())


def rmse(actual, pred) -> float:
    a, p = _aligned(actual, pred)
    return float(np.sqrt(((a - p) ** 2).mean()))


def mape(actual, pred) -> float:
    """Mean absolute percentage error in %, over hours with actual > 0 (undefined at zero)."""
    a, p = _aligned(actual, pred)
    m = a > 0
    return float(((a[m] - p[m]).abs() / a[m]).mean() * 100)


def mase_scale(y: pd.Series, period=TRAIN, lag: int = 168) -> float:
    """MAE of the seasonal naive forecast on the training period: the MASE denominator."""
    e = (y - y.shift(lag))[in_period(y.index, period)]
    return float(e.abs().mean())


def mase(actual, pred, scale: float) -> float:
    return mae(actual, pred) / scale


def coverage(actual, lo, hi) -> float:
    a = pd.Series(actual).astype(float)
    return float(((a >= pd.Series(lo)) & (a <= pd.Series(hi))).mean())
