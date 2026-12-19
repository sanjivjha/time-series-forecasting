"""Chapter 2. Baselines first

Naive, seasonal naive, mean of k weeks and climatology; MAE, RMSE, MAPE, MASE and skill scores worked by hand;
where MAPE misleads; and baselines for sparse demand (zero, mean, Croston, TSB) on taxi pickups by zone.
Runs in about a minute on a CPU.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (LAST_KNOWN_HOUR, TEST, TRAIN, city_hourly, in_period, load_zone_hourly, load_zones,  # noqa: E402
                    mae, mape, mase_scale, mean_of_weeks, rmse, seasonal_naive)

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
city = city_hourly()
y = city.rides.astype(float)
te = in_period(y.index, TEST)
yt = y[te]
idx = y.index

# ---------- 2.1 Four baselines
print("== 2.1 Baselines, 2025 ==")
day = pd.Series(idx.normalize(), index=idx)
last_known = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=LAST_KNOWN_HOUR)).map(y)
naive_flat = pd.Series(last_known.values, index=idx)                        # last value known at 18:00, held flat
daily_sn = pd.Series(np.where(idx.hour <= LAST_KNOWN_HOUR, y.shift(24), y.shift(48)), index=idx)  # D-1 if known, else D-2
how = idx.dayofweek * 24 + idx.hour
tr = in_period(idx, TRAIN)
clim_profile = y[tr].groupby(how[tr]).mean()
climatology = pd.Series(clim_profile.reindex(how).values, index=idx)
base = {"naive (17:00 value, held flat)": naive_flat,
        "seasonal naive, daily (D-1 if known, else D-2)": daily_sn,
        "seasonal naive, weekly (same hour last week)": seasonal_naive(y),
        "mean of last 4 weeks": mean_of_weeks(y, 4),
        "climatology (2022-24 hour-of-week mean)": climatology}
for k, f in base.items():
    print(f"  {k:48s} MAE {mae(yt, f[te]):7,.0f}  RMSE {rmse(yt, f[te]):7,.0f}")
val = (idx >= "2024-01-01") & (idx <= "2024-12-31 23:00")
print("  mean of k weeks, chosen on 2024 (validation):")
kres = {}
for k in range(1, 9):
    f = mean_of_weeks(y, k)
    kres[k] = (mae(y[val], f[val]), mae(yt, f[te]))
    print(f"    k={k}: 2024 MAE {kres[k][0]:6,.0f}   2025 MAE {kres[k][1]:6,.0f}")
best_k = min(kres, key=lambda k: kres[k][0])
print(f"  best k on 2024: {best_k} (2025 MAE {kres[best_k][1]:,.0f})")
med_k = pd.concat([y.shift(168 * i) for i in range(1, 5)], axis=1).median(axis=1)
print(f"  median of last 4 weeks: 2025 MAE {mae(yt, med_k[te]):,.0f}; 2024 MAE {mae(y[val], med_k[val]):,.0f} (mean of 4: {kres[4][0]:,.0f})")

fig, ax = new_fig()
for (k, f), c in zip([("Same hour last week", seasonal_naive(y)), ("Mean of last 4 weeks", mean_of_weeks(y, 4)),
                      ("Daily seasonal naive", daily_sn), ("Climatology 2022-24", climatology)],
                     [GREY, BLUE, ORANGE, GREEN]):
    e = (yt - f[te]).abs().groupby(idx[te].hour).mean()
    ax.plot(e.index, e.values, label=k, color=c)
ax.set_xlabel("Hour of day")
ax.set_ylabel("MAE, rides per hour")
ax.set_xticks(range(0, 24, 3))
ax.legend(ncols=2, fontsize=9, loc="upper left")
finish(fig, ax, "Baselines differ most in the busy evening hours",
       "Mean absolute error by hour of day, NYC rides, 2025, issued 18:00 the day before",
       os.path.join(IMG, "ch02_fig_01.png"))

# ---------- 2.2 Metrics worked by hand
print("\n== 2.2 Metrics by hand ==")
hrs = pd.to_datetime(["2025-10-14 04:00", "2025-10-14 08:00", "2025-10-14 13:00", "2025-10-14 18:00"])
f_sn = seasonal_naive(y)
print("  hour   actual  forecast(last week)  error  |error|  error^2  |error|/actual")
for t in hrs:
    a, f = y[t], f_sn[t]
    e = a - f
    print(f"  {t:%H:%M} {a:8,.0f} {f:10,.0f} {e:+10,.0f} {abs(e):8,.0f} {e*e:12,.0f}  {abs(e)/a:.3f}")
a, f = y[hrs], f_sn[hrs]
print(f"  MAE {mae(a, f):,.1f}  RMSE {rmse(a, f):,.1f}  MAPE {mape(a, f):.1f}%")
scale = mase_scale(y)
print(f"  MASE scale = MAE of same-hour-last-week on 2022-24 = {scale:,.1f}; MASE of these 4 errors = {mae(a, f)/scale:.2f}")
m_ref = mae(yt, f_sn[te])
m_k4 = mae(yt, mean_of_weeks(y, 4)[te])
print(f"  skill score of mean-of-4-weeks vs same-hour-last-week, 2025: 1 - {m_k4:,.0f}/{m_ref:,.0f} = {1 - m_k4/m_ref:.3f}")

# ---------- 2.3 Where MAPE misleads
print("\n== 2.3 MAPE ==")
f4 = mean_of_weeks(y, 4)
ape = (yt - f4[te]).abs() / yt
by_h = pd.DataFrame({"mae": (yt - f4[te]).abs(), "ape": ape, "y": yt}).groupby(idx[te].hour).mean()
worst = ape.idxmax()
print(f"  mean of 4 weeks, 2025: MAPE {mape(yt, f4[te]):.2f}%; worst hour {worst:%d %b %H:%M}: actual {yt[worst]:,.0f},"
      f" forecast {f4[te][worst]:,.0f}, APE {ape[worst]*100:,.0f}%")
keep = yt.index != worst
print(f"  MAPE without that one hour: {mape(yt[keep], f4[te][keep]):.2f}% (MAE {mae(yt, f4[te]):,.1f} -> {mae(yt[keep], f4[te][keep]):,.1f})")
print(f"  MAPE by hour of day: 02:00 {by_h.ape[2]*100:.1f}%, 13:00 {by_h.ape[13]*100:.1f}%, 18:00 {by_h.ape[18]*100:.1f}%;"
      f" hours with APE over 100%: {int((ape > 1).sum())}")
for s in (0.90, 0.95, 1.00, 1.05, 1.10):
    g = f4[te] * s
    print(f"  forecast x {s:.2f}: MAE {mae(yt, g):6,.0f}  MAPE {mape(yt, g):5.2f}%  bias {float((yt - g).mean()):+7,.0f}")
fig, ax = new_fig()
ax2 = ax.twinx()
ax.bar(by_h.index, by_h.mae, color=BLUE, alpha=0.75, label="MAE (left)")
ax2.plot(by_h.index, by_h.ape * 100, color=ORANGE, marker="o", label="MAPE (right)")
ax.set_xlabel("Hour of day")
ax.set_ylabel("MAE, rides per hour")
ax2.set_ylabel("MAPE, %")
ax2.grid(False)
ax2.spines["right"].set_visible(True)
ax.set_xticks(range(0, 24, 3))
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=9, ncols=2)
finish(fig, ax, "One impossible hour drives the 02:00 MAPE to 109%",
       "Mean of last 4 weeks, NYC rides by hour of day, 2025",
       os.path.join(IMG, "ch02_fig_02.png"))

# ---------- 2.4 Sparse demand: taxi pickups by zone
print("\n== 2.4 Sparse demand ==")
zh = load_zone_hourly()
zones = load_zones()
td = zh[zh.taxi > 0].assign(d=zh.hour_local.dt.normalize()).groupby(["zone", "d"]).taxi.sum().unstack(0)
dates = pd.date_range("2022-01-01", "2025-12-31", freq="D")
td = td.reindex(dates).fillna(0)
d25 = td.index.year == 2025
zero_share = (td[d25] == 0).mean()
sparse = zero_share[(zero_share > 0.5) & (zero_share < 0.95)].index
zh25 = zh[(zh.hour_local.dt.year == 2025) & (zh.taxi > 0)]
nzt = zh25.zone.nunique()
cnt = zh25.groupby("zone").size()
print(f"  taxi zone-hours with no pickup in 2025: {1 - len(zh25) / (nzt * 8760):.3f}; zones empty in >90% of hours: {int(((1 - cnt / 8760) > 0.9).sum())}")
print(f"  taxi pickups per day, 2025: zones with 50-95% zero days: {len(sparse)}")


def croston(x, alpha=0.1, tsb=False, beta=0.1):
    """One-step-ahead forecasts for each day from data up to the day before."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    nz = np.flatnonzero(x > 0)
    if len(nz) == 0:
        return np.zeros(len(x))
    z, p, q = x[nz[0]], (nz[0] + 1.0), 0
    prob = 1.0 / p
    for t in range(nz[0] + 1, len(x)):
        out[t] = z * prob if tsb else z / p
        q += 1
        if x[t] > 0:
            z = z + alpha * (x[t] - z)
            if tsb:
                prob = prob + beta * (1 - prob)
            else:
                p = p + alpha * (q - p)
            q = 0
        elif tsb:
            prob = prob + beta * (0 - prob)
    return out


res = {"zero": [], "mean of last 28 days": [], "Croston": [], "TSB": []}
bias = {k: [] for k in res}
rmse_ = {k: [] for k in res}
for zid in sparse:
    s = td[zid]
    yy = s[d25].values
    fc = {"zero": np.zeros(d25.sum()),
          "mean of last 28 days": s.shift(1).rolling(28).mean()[d25].values,
          "Croston": croston(s.values)[d25],
          "TSB": croston(s.values, tsb=True)[d25]}
    for k, f in fc.items():
        res[k].append(np.mean(np.abs(yy - f)))
        bias[k].append(np.mean(yy - f))
        rmse_[k].append(np.sqrt(np.mean((yy - f) ** 2)))
for k in res:
    print(f"  {k:22s} mean MAE {np.mean(res[k]):.3f} pickups/day   mean bias {np.mean(bias[k]):+.3f}   mean RMSE {np.mean(rmse_[k]):.3f}")
yy_all = td[sparse][d25]
print(f"  average pickups per zone-day in these zones: {yy_all.values.mean():.3f}; median 0 share of zone-days {(yy_all.values == 0).mean():.2f}")
ex = (zero_share[sparse] - 0.6).abs().idxmin()
print(f"  example zone {ex}: {zones.Zone[ex]} ({zones.Borough[ex]}), zero days in 2025 {zero_share[ex]:.0%},"
      f" 2025 total {td[ex][d25].sum():.0f} pickups")
s = td[ex]
win = s.loc["2025-09-01":"2025-11-30"]
fig, ax = new_fig()
ax.bar(win.index, win.values, color=GREY, width=0.9, label="Taxi pickups per day")
ax.plot(win.index, croston(s.values, tsb=True)[s.index.get_indexer(win.index)], color=BLUE, label="TSB forecast")
ax.plot(win.index, s.shift(1).rolling(28).mean().loc[win.index], color=ORANGE, label="Mean of last 28 days")
ax.axhline(0, color=GREEN, lw=1.2, label="Zero forecast")
ax.set_ylabel("Pickups per day")
ax.xaxis.set_major_formatter(__import__("matplotlib").dates.DateFormatter("%d %b"))
ax.legend(fontsize=9, loc="upper left")
finish(fig, ax, "For sparse demand, zero wins on MAE and helps no one",
       f"Taxi pickups per day in {zones.Zone[ex]}, {zones.Borough[ex]}, Sep to Nov 2025",
       os.path.join(IMG, "ch02_fig_03.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch02")))
