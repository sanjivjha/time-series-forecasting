"""Chapter 1. Frame the forecast

Every number and figure in Chapter 1: the target, the issue time and horizon, what is known at 18:00 the
day before, what an error costs, and the yardsticks the book uses. Runs in about 30 seconds on a CPU.
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (LAST_KNOWN_HOUR, LGBM_PARAMS, TEST, TRAIN, city_hourly, in_period,  # noqa: E402
                    issue_time_features, load_weather, mae, mape, mase, mase_scale, mean_of_weeks, rmse,
                    seasonal_naive)

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
city = city_hourly()
y = city.rides.astype(float)

# ---------- 1.1 The target: rides per hour
print("== 1.1 The target ==")
y25 = city.loc["2025"]
print(f"2025: {y25.rides.sum():,} rides = {y25.taxi.sum():,} taxi + {y25.app.sum():,} app;"
      f" mean {y25.rides.mean():,.0f} rides per hour")
for ts in ["2025-10-14 04:00", "2025-10-14 08:00", "2025-10-14 18:00"]:
    r = city.loc[ts]
    print(f"  {pd.Timestamp(ts):%a %d %b %Y %H:%M}: {r.rides:,} rides ({r.taxi:,} taxi, {r.app:,} app)")
week = city.loc["2025-10-13":"2025-10-19"]
print(f"  week of 13-19 Oct 2025: {week.rides.sum():,} rides; busiest hour {week.rides.max():,}"
      f" ({week.rides.idxmax():%a %H:%M}); quietest {week.rides.min():,} ({week.rides.idxmin():%a %H:%M})")

fig, ax = new_fig()
ax.fill_between(week.index, 0, week.app, color=BLUE, alpha=0.85, label="Uber/Lyft", step="post")
ax.fill_between(week.index, week.app, week.rides, color=ORANGE, alpha=0.9, label="Taxi", step="post")
ax.set_ylabel("Rides per hour")
ax.set_xlim(week.index[0], week.index[-1] + pd.Timedelta(hours=1))
ax.xaxis.set_major_formatter(__import__("matplotlib").dates.DateFormatter("%a\n%d %b"))
ax.yaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
ax.legend(loc="upper left", ncols=2)
finish(fig, ax, "Two peaks on weekdays, one long evening at weekends",
       "Hourly pickups in New York City, Monday 13 to Sunday 19 October 2025",
       os.path.join(IMG, "ch01_fig_01.png"))

# ---------- 1.2 Issue time, horizon and lead time
print("\n== 1.2 Issue time and horizon ==")
t0 = pd.Timestamp("2025-10-13 18:00")
targets = pd.date_range("2025-10-14 00:00", periods=24, freq="h")
h = ((targets - t0) / pd.Timedelta(hours=1)).astype(int)
print(f"issued {t0:%a %d %b %H:%M}; target hours {targets[0]:%a %H:%M} to {targets[-1]:%H:%M};"
      f" horizon (to the start of each hour) {h.min()} to {h.max()} hours")

# ---------- 1.3 The information set: what is known at 18:00
print("\n== 1.3 Information set ==")
tgt = pd.Timestamp("2025-10-14 20:00")
cands = {"same hour yesterday (Mon 20:00)": tgt - pd.Timedelta(hours=24),
         "same hour two days earlier (Sun 20:00)": tgt - pd.Timedelta(hours=48),
         "same hour last week (Tue 7 Oct 20:00)": tgt - pd.Timedelta(hours=168),
         "last complete hour (Mon 17:00)": t0 - pd.Timedelta(hours=1)}
last_known = t0 - pd.Timedelta(hours=1)
print(f"target {tgt:%a %d %b %H:%M}, actual {y[tgt]:,.0f} rides; last hour known at issue {last_known:%a %H:%M}")
for k, ts in cands.items():
    print(f"  {k:42s} {y[ts]:>8,.0f}  {'known' if ts <= last_known else 'NOT known at 18:00'}")
unknown = sum(1 for t in targets if t - pd.Timedelta(hours=24) > last_known)
print(f"hours of day D whose 'same hour yesterday' is unknown at issue: {unknown} of 24 ({targets[24 - unknown]:%H:%M}-23:00)")

fig, ax = new_fig(h=3.4)
day0, day1 = pd.Timestamp("2025-10-13"), pd.Timestamp("2025-10-14")
ax.axvspan(day0, t0, color=BLUE, alpha=0.18)
ax.axvspan(t0, day1, color=LIGHT, alpha=0.6)
ax.axvspan(day1, day1 + pd.Timedelta(days=1), color=ORANGE, alpha=0.22)
ax.axvline(t0, color="black", lw=1.6)
ax.text(t0, 1.02, "issue: Mon 18:00", ha="center", va="bottom", fontsize=10, transform=ax.get_xaxis_transform())
ax.text(day0 + pd.Timedelta(hours=9), 0.5, "known", ha="center", va="center", fontsize=11, color=BLUE)
ax.text(t0 + pd.Timedelta(hours=3), 0.5, "not\nyet\nknown", ha="center", va="center", fontsize=9, color=GREY)
ax.text(day1 + pd.Timedelta(hours=12), 0.5, "forecast: Tue 00:00 to 23:00\n(6 to 29 hours ahead)",
        ha="center", va="center", fontsize=11, color="#a3401c")
ax.set_yticks([])
ax.grid(False)
ax.set_xlim(day0, day1 + pd.Timedelta(days=1))
ax.xaxis.set_major_locator(__import__("matplotlib").dates.HourLocator(byhour=[0, 12]))
ax.xaxis.set_major_formatter(__import__("matplotlib").dates.DateFormatter("%a\n%H:%M"))
finish(fig, ax, "At 18:00 on Monday, Monday evening is still in the future",
       "Forecast of Tuesday 14 October 2025, issued at 18:00 the day before",
       os.path.join(IMG, "ch01_fig_02.png"))

# ---------- 1.4 What an error costs
print("\n== 1.4 Cost of error ==")
tue18 = y[(y.index.year == 2025) & (y.index.dayofweek == 1) & (y.index.hour == 18)]
med, mean_ = tue18.median(), tue18.mean()
print(f"Tuesdays 18:00 in 2025: n={len(tue18)}, median {med:,.0f}, mean {mean_:,.0f},"
      f" min {tue18.min():,.0f}, max {tue18.max():,.0f}")
for name, c in [("median", med), ("mean", mean_)]:
    print(f"  constant forecast = {name} {c:,.0f}: MAE {mae(tue18, pd.Series(c, index=tue18.index)):,.1f},"
          f" RMSE {rmse(tue18, pd.Series(c, index=tue18.index)):,.1f}")
c_under, c_over = 6.0, 2.0   # teaching values: dollars per ride short, dollars per ride of idle supply
tau = c_under / (c_under + c_over)
q = tue18.quantile(tau)


def cost(plan):
    short = (tue18 - plan).clip(lower=0)
    spare = (plan - tue18).clip(lower=0)
    return float((c_under * short + c_over * spare).mean())


print(f"  teaching values: ${c_under:.0f} per ride short, ${c_over:.0f} per ride of idle supply ->"
      f" plan to the {tau:.2f} quantile = {q:,.0f}")
print(f"  average cost per Tuesday 18:00: plan to median ${cost(med):,.0f}, to mean ${cost(mean_):,.0f},"
      f" to {tau:.2f} quantile ${cost(q):,.0f}")

# ---------- 1.5 The yardsticks for the whole book
print("\n== 1.5 Yardsticks, 2025 ==")
w = load_weather()
te, tr = in_period(y.index, TEST), in_period(y.index, TRAIN)
F = issue_time_features(y, w)
m = lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[tr], y[tr])
p = pd.Series(m.predict(F[te]), index=y.index[te])
scale = mase_scale(y)
rows = [("Same hour yesterday (a leak)", y.shift(24)[te]),
        ("Same hour last week", seasonal_naive(y)[te]),
        ("Mean of last 4 weeks", mean_of_weeks(y)[te]),
        ("First-pass LightGBM", p)]
for k, f in rows:
    print(f"  {k:30s} MAE {mae(y[te], f):7,.0f}  RMSE {rmse(y[te], f):7,.0f}  MAPE {mape(y[te], f):5.1f}%"
          f"  MASE {mase(y[te], f, scale):.2f}")
print(f"  LightGBM error vs same hour last week: {100 * (1 - mae(y[te], p) / mae(y[te], seasonal_naive(y)[te])):.0f}% lower MAE")

fig, ax = new_fig(h=3.6)
names = [r[0] for r in rows][::-1]
vals = [mae(y[te], f) for _, f in rows][::-1]
cols = [ORANGE, GREY, GREY, BLUE][::-1]
bars = ax.barh(names, vals, color=cols)
for b, v in zip(bars, vals):
    ax.text(v + 60, b.get_y() + b.get_height() / 2, f"{v:,.0f}", va="center", fontsize=10)
ax.set_xlabel("Mean absolute error, rides per hour (2025)")
ax.grid(axis="y", visible=False)
finish(fig, ax, "A quick LightGBM beats copying last week by a third",
       "Hourly NYC rides, 2025, issued 18:00 the day before; orange uses unknown data",
       os.path.join(IMG, "ch01_fig_03.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch01")))
