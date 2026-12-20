"""Chapter 4. Backtest honestly

Hold-out vs rolling-origin backtests, expanding vs sliding windows, refit cadence, leakage by time and by
preprocessing, and comparing two forecasts with the Diebold-Mariano test. Runs in about 4 minutes on a CPU.
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (LGBM_PARAMS, TEST, TRAIN, city_hourly, in_period, issue_time_features, load_weather,  # noqa: E402
                    mae, mean_of_weeks, seasonal_naive)

import matplotlib.pyplot as plt  # noqa: E402

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
y = city_hourly().rides.astype(float)
w = load_weather()
F = issue_time_features(y, w)
idx = y.index
te = in_period(idx, TEST)
yt = y[te]


def fit(train_mask):
    return lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[train_mask], y[train_mask])


# ---------- 4.1 Hold-out vs rolling origin; 4.2 windows; 4.3 refit cadence
print("== 4.1-4.3 Backtests over 2025 ==")
t0 = time.time()
frozen = pd.Series(fit(in_period(idx, TRAIN)).predict(F[te]), index=idx[te])
print(f"  hold-out (fit once on 2022-24): MAE {mae(yt, frozen):,.0f}")


def rolling(freq, window_days=None, start="2022-01-01"):
    out = pd.Series(np.nan, index=idx[te])
    origins = pd.date_range("2025-01-01", "2025-12-31", freq=freq)
    if origins[0] > pd.Timestamp("2025-01-01"):          # weekly origins fall on Mondays: add 1 January
        origins = origins.insert(0, pd.Timestamp("2025-01-01"))
    for i, o in enumerate(origins):
        end = origins[i + 1] if i + 1 < len(origins) else pd.Timestamp("2026-01-01")
        cut = o - pd.Timedelta(hours=7)   # last hour known at 18:00 on the day before the first forecast day
        lo = pd.Timestamp(start) if window_days is None else cut - pd.Timedelta(days=window_days)
        trm = (idx >= lo) & (idx <= cut)
        pm = (idx >= o) & (idx < end)
        out[idx[pm]] = fit(trm).predict(F[pm])
    return out, len(origins)


variants = {}
for name, args in [("expanding, refit monthly", ("MS",)), ("expanding, refit weekly", ("W-MON",)),
                   ("sliding 365 days, refit monthly", ("MS", 365))]:
    p, n = rolling(*args)
    variants[name] = p
    print(f"  rolling origin, {name:32s} ({n:2d} fits): MAE {mae(yt, p):,.0f}")
p19, _ = rolling("MS", None, "2019-02-01")
print(f"  rolling origin, expanding from Feb 2019 incl. COVID, monthly: MAE {mae(yt, p19):,.0f}")
print(f"  backtests took {time.time()-t0:.0f} s")
byq = pd.DataFrame({"hold-out": (yt - frozen).abs(), "weekly": (yt - variants["expanding, refit weekly"]).abs()})
print("  MAE by quarter, hold-out vs weekly refit:", byq.groupby(byq.index.quarter).mean().round(0).astype(int).to_dict("list"))
print(f"  bias over 2025: hold-out {float((yt-frozen).mean()):+,.0f}, weekly refit {float((yt-variants['expanding, refit weekly']).mean()):+,.0f}")

fig, ax = new_fig(h=3.6)
for i in range(5):
    tr_end = 6 + 2 * i
    ax.barh(i, tr_end, left=0, color=BLUE, alpha=0.75, height=0.6)
    ax.barh(i, 2, left=tr_end, color=ORANGE, alpha=0.9, height=0.6)
    ax.barh(i, 16 - tr_end - 2, left=tr_end + 2, color=LIGHT, alpha=0.6, height=0.6)
ax.set_yticks(range(5), [f"origin {i+1}" for i in range(5)])
ax.invert_yaxis()
ax.set_xticks([])
ax.grid(False)
ax.text(1, 5.2, "blue: train on all data before the origin    orange: forecast the next block    gray: not yet seen",
        fontsize=9, color=GREY)
finish(fig, ax, "A rolling-origin backtest replays the past one block at a time",
       "Expanding window; the model is refit at each origin before forecasting",
       os.path.join(IMG, "ch04_fig_01.png"))

fig, ax = new_fig()
mm = pd.DataFrame({"Fit once on 2022-24": (yt - frozen), "Refit weekly": (yt - variants["expanding, refit weekly"])})
mon = mm.groupby(mm.index.month).apply(lambda d: d.abs().mean())
print("  MAE by month (hold-out, weekly):", [(int(a), int(b)) for a, b in mon.values])
ax.plot(mon.index, mon["Fit once on 2022-24"], color=GREY, marker="o", label="Fit once on 2022-24")
ax.plot(mon.index, mon["Refit weekly"], color=BLUE, marker="o", label="Refit weekly (expanding)")
ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.set_ylabel("MAE, rides per hour")
ax.legend()
finish(fig, ax, "Refitting changes the error little, month by month",
       "LightGBM day-ahead forecasts of hourly NYC rides, MAE by month, 2025",
       os.path.join(IMG, "ch04_fig_02.png"))

# ---------- 4.4 Leakage by time
print("\n== 4.4 Leakage ==")
tr = in_period(idx, TRAIN)
honest = mae(yt, frozen)
cases = {}
F_l24 = F.assign(lag24=y.shift(24))
F_wx = issue_time_features(y, w, actual_weather=True)
F_both = F_wx.assign(lag24=y.shift(24))
# honest version of the lag: same hour yesterday only for target hours 00-17 (known at 18:00 on D-1)
F_l24h = F.assign(lag24=y.shift(24).where(idx.hour < 18))
# actual weather only where a day-before forecast exists (rain forecasts start in January 2024)
F_wxm = F_wx.copy()
for c_act, c_fc in [("temp_fc", "temperature_2m_previous_day1"), ("rain_fc", "precipitation_previous_day1")]:
    F_wxm[c_act] = F_wx[c_act].where(w[c_fc].reindex(idx).notna().values)
print(f"  share of 2022-24 training rows with a rain forecast: {100*F.rain_fc[tr].notna().mean():.1f}%; "
      f"first rain forecast {w['precipitation_previous_day1'].first_valid_index()}")
for name, X in [("+ same hour yesterday", F_l24), ("+ same hour yesterday, only where known", F_l24h),
                ("+ actual weather instead of forecast", F_wx),
                ("+ actual weather, only where a forecast exists", F_wxm), ("both leaks", F_both)]:
    p = pd.Series(lgb.LGBMRegressor(**LGBM_PARAMS).fit(X[tr], y[tr]).predict(X[te]), index=idx[te])
    cases[name] = p
    print(f"  {name:40s} MAE {mae(yt, p):6,.0f}  ({100*(1-mae(yt,p)/honest):+.1f}% vs honest {honest:,.0f})")
wr = w.dropna(subset=["precipitation_previous_day1"])
wet = wr.precipitation > 0.1
print(f"  rain: of {int(wet.sum()):,} hours with more than 0.1 mm since 2024, {100*(wr.precipitation_previous_day1[wet] <= 0.1).mean():.0f}% had a day-before forecast of 0.1 mm or less")
m = w.dropna(subset=["temperature_2m_previous_day1"])
print(f"  day-before temperature forecast error: MAE {float((m.temperature_2m-m.temperature_2m_previous_day1).abs().mean()):.2f} C over {len(m):,} hours")
hh = pd.DataFrame({"honest": (yt - frozen).abs(), "leak": (yt - cases["+ same hour yesterday"]).abs()}).groupby(idx[te].hour).mean()
print(f"  same-hour-yesterday leak by hour: 00-17 honest {hh.honest[:18].mean():,.0f} vs leaky {hh.leak[:18].mean():,.0f};"
      f" 18-23 honest {hh.honest[18:].mean():,.0f} vs leaky {hh.leak[18:].mean():,.0f}")
fig, ax = new_fig()
ax.plot(hh.index, hh.honest, color=BLUE, marker="o", label="Honest (known at 18:00)")
ax.plot(hh.index, hh.leak, color=ORANGE, marker="o", label="With same hour yesterday")
ax.axvspan(17.5, 23.5, color=LIGHT, alpha=0.5)
ax.text(20.5, ax.get_ylim()[0] + 0.03 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "yesterday not\nknown at 18:00", ha="center", va="bottom", fontsize=9, color=GREY)
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("Hour of day")
ax.set_ylabel("MAE, rides per hour")
ax.legend(loc="upper left", fontsize=9)
finish(fig, ax, "From the scores alone, the leak looks like a good feature",
       "LightGBM with and without the same hour yesterday, MAE by target hour, 2025",
       os.path.join(IMG, "ch04_fig_03.png"))

# ---------- 4.6 Leakage by preprocessing
print("\n== 4.6 Preprocessing leak ==")
roll_trail = y.shift(168).rolling(168).mean()          # mean of the week ending a week ago: known
roll_center = y.rolling(169, center=True).mean()       # centered week: uses 84 future hours
for name, col in [("trailing 7-day mean (lagged a week)", roll_trail), ("centered 7-day mean (uses the future)", roll_center)]:
    X = F.assign(roll=col)
    p = lgb.LGBMRegressor(**LGBM_PARAMS).fit(X[tr], y[tr]).predict(X[te])
    print(f"  + {name:40s} MAE {mae(yt, pd.Series(p, index=idx[te])):6,.0f}")

# ---------- 4.7 Comparing two forecasts: Diebold-Mariano
print("\n== 4.7 Diebold-Mariano ==")


def dm_test(e1, e2, lag=7):
    """DM test on daily mean absolute errors with a Newey-West variance (lag in days)."""
    d = (e1.abs() - e2.abs()).groupby(e1.index.normalize()).mean()
    d = d.dropna()
    n = len(d)
    dc = d - d.mean()
    gamma = [float((dc[k:] * dc.shift(k)[k:]).sum() / n) for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(var / n)
    return float(d.mean()), float(stat), float(2 * (1 - stats.norm.cdf(abs(stat)))), n


sn = seasonal_naive(y)[te]
m4 = mean_of_weeks(y, 4)[te]
for a_name, a, b_name, b in [("same hour last week", sn, "LightGBM (hold-out)", frozen),
                             ("same hour last week", sn, "mean of 4 weeks", m4),
                             ("LightGBM hold-out", frozen, "LightGBM weekly refit", variants["expanding, refit weekly"]),
                             ("LightGBM monthly refit", variants["expanding, refit monthly"], "LightGBM weekly refit", variants["expanding, refit weekly"])]:
    md, st, pv, n = dm_test(yt - a, yt - b)
    print(f"  {a_name} vs {b_name}: mean daily MAE difference {md:+,.0f} rides/h, DM = {st:.2f}, p = {pv:.4f} (n = {n} days)")
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch04")))
