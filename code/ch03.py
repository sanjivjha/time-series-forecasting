"""Chapter 3. Read the series

Daily, weekly and yearly cycles (MSTL); the moving taxi/app mix (COVID, congestion pricing); holidays and events;
clock changes in local-time records; outliers; and geography. Runs in about a minute on a CPU.
"""
import os
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (CONGESTION_PRICING, city_hourly, load_weather, load_zone_hourly, load_zones,  # noqa: E402
                    us_holidays)

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
city = city_hourly()
y = city.rides.astype(float)

# ---------- 3.1 Three cycles: MSTL
print("== 3.1 Cycles ==")
s = y["2024-01-01":"2025-12-31"]
res = MSTL(s, periods=(24, 168), stl_kwargs={"seasonal_deg": 0}).fit()
comp = pd.DataFrame({"trend": res.trend, "daily": res.seasonal["seasonal_24"],
                     "weekly": res.seasonal["seasonal_168"], "remainder": res.resid})
var = comp.var()
tot = var.sum()
print("variance share 2024-25:", {k: round(v / tot, 3) for k, v in var.items()})
print(f"daily component range {comp.daily.min():,.0f} to {comp.daily.max():,.0f};"
      f" weekly component range {comp.weekly.min():,.0f} to {comp.weekly.max():,.0f}")
dow = y["2025"].groupby(y["2025"].index.dayofweek).sum() / 52
print("2025 rides per weekday (average day):", {d: f"{v:,.0f}" for d, v in zip("Mon Tue Wed Thu Fri Sat Sun".split(), dow)})
mon = y["2025"].resample("MS").sum() / y["2025"].resample("MS").size() * 24
print(f"2025 rides per day by month: lowest {mon.min():,.0f} ({mon.idxmin():%b}), highest {mon.max():,.0f} ({mon.idxmax():%b})")
w4 = comp.loc["2025-10-06":"2025-11-02"]
fig, axes = plt.subplots(4, 1, figsize=(6.9, 6.4), sharex=True)
for ax, (k, c) in zip(axes, [("trend", BLUE), ("weekly", GREEN), ("daily", ORANGE), ("remainder", GREY)]):
    ax.plot(w4.index, w4[k], color=c, lw=1.4)
    ax.set_ylabel(k, fontsize=10)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
finish(fig, axes[0], "Rides = trend + weekly + daily cycles + what is left",
       "MSTL decomposition of hourly NYC rides, 6 Oct to 2 Nov 2025 (fit on 2024-25)",
       os.path.join(IMG, "ch03_fig_01.png"))

# ---------- 3.2 A mix that moves
print("\n== 3.2 Mix ==")
yr = city.groupby(city.index.year)[["taxi", "app"]].sum() / 1e6
yr["app_share"] = yr.app / (yr.app + yr.taxi)
print(yr.round(3).to_string())
m = city.resample("MS")[["taxi", "app"]].sum()
print(f"COVID: taxi {m.loc['2019-02-01','taxi']:,} (Feb 2019) -> {m.loc['2020-04-01','taxi']:,} (Apr 2020), "
      f"{100*(m.loc['2020-04-01','taxi']/m.loc['2019-02-01','taxi']-1):.1f}%; app {m.loc['2020-02-01','app']:,} (Feb 2020) -> "
      f"{m.loc['2020-04-01','app']:,} (Apr 2020), {100*(m.loc['2020-04-01','app']/m.loc['2020-02-01','app']-1):.1f}%")
def jan_oct(col, yv): return city[col][(city.index.year == yv) & (city.index.month <= 10)].sum()
for col in ["taxi", "app", "rides"]:
    print(f"{col}: Jan-Oct 2025 vs 2024 {100*(jan_oct(col,2025)/jan_oct(col,2024)-1):+.1f}%; 2026 vs 2025 {100*(jan_oct(col,2026)/jan_oct(col,2025)-1):+.1f}%")
print(f"COVID from Feb 2020: taxi {m.loc['2020-02-01','taxi']:,} -> {m.loc['2020-04-01','taxi']:,} ({100*(m.loc['2020-04-01','taxi']/m.loc['2020-02-01','taxi']-1):.1f}%)")
dpd = city[["taxi", "app"]].resample("D").sum()
for col in ["taxi", "app"]:
    a19 = dpd[col]["2019-02-01":"2019-10-31"]; a26 = dpd[col]["2026-02-01":"2026-10-31"]
    print(f"{col} Feb-Oct: 2019 {a19.sum()/1e6:.1f}M ({a19.mean():,.0f}/day), 2026 {a26.sum()/1e6:.1f}M ({a26.mean():,.0f}/day)")
mt = dpd.taxi.resample("MS").mean()
yoy = (mt / mt.shift(12) - 1) * 100
print("taxi rides per day, change on the same month a year earlier (%):",
      {f"{t:%b %Y}": round(v, 1) for t, v in yoy["2024-10-01":"2025-12-01"].items()})
pre = city.loc["2024-12-05":"2025-01-04"]
post = city.loc["2025-01-05":"2025-02-04"]
print(f"taxi share of rides, 31 days before vs after congestion pricing ({CONGESTION_PRICING.date()}): "
      f"{pre.taxi.sum()/pre.rides.sum():.3f} -> {post.taxi.sum()/post.rides.sum():.3f}")
fig, ax = new_fig()
ax.plot(m.index, m.app / 1e6, color=BLUE, label="Uber/Lyft")
ax.plot(m.index, m.taxi / 1e6, color=ORANGE, label="Taxi")
ax.axvline(CONGESTION_PRICING, color=GREY, lw=1, ls="--")
ax.text(CONGESTION_PRICING, 23, " congestion\n pricing", fontsize=9, color=GREY, va="top")
ax.set_ylabel("Rides per month (millions)")
ax.legend(loc="center left")
finish(fig, ax, "A collapse, a slow climb and a policy shift",
       "Monthly pickups in New York City, Feb 2019 to Oct 2026",
       os.path.join(IMG, "ch03_fig_02.png"))

# ---------- 3.3 Holidays and events
print("\n== 3.3 Holidays and events ==")
d = y.resample("D").sum()
events = [("New Year's Day", "2025-01-01"), ("Memorial Day", "2025-05-26"), ("Independence Day", "2025-07-04"),
          ("Marathon Sunday", "2025-11-02"), ("Thanksgiving", "2025-11-27"), ("Christmas Day", "2025-12-25"),
          ("New Year's Eve", "2025-12-31")]
med4 = pd.concat([d.shift(7 * i) for i in range(1, 5)], axis=1).median(axis=1)   # same weekday, 4 prior weeks
rows = []
for lab, dt in events:
    a, b = d[dt], med4[dt]
    rows.append((lab, a, b))
    print(f"  {lab:18s} {pd.Timestamp(dt):%a %d %b}: {a:9,.0f} vs {b:9,.0f} median of 4 prior same weekdays ({100*(a/b-1):+.1f}%)")
hol = us_holidays()
print(f"  NY holidays in 2025 (holidays package): {sum(1 for x in hol if x.year == 2025)}")
extra = y["2025-11-02 01:00"] - y["2025-10-26 01:00"]   # the repeated hour, estimated by the previous Sunday's 01:00
mar = d["2025-11-02"] - extra
print(f"  Marathon Sunday was also the autumn clock change: without the repeated hour (~{extra:,.0f} rides) it had"
      f" {mar:,.0f} rides ({100*(mar/med4['2025-11-02']-1):+.1f}% vs median of 4 prior Sundays)")
fig, ax = new_fig()
labs = [r[0] for r in rows]
pct = [100 * (r[1] / r[2] - 1) for r in rows]
ax.barh(labs[::-1], pct[::-1], color=[ORANGE if p < 0 else BLUE for p in pct[::-1]])
for i, p in enumerate(pct[::-1]):
    ax.text(p + (1 if p >= 0 else -1), i, f"{p:+.0f}%", va="center", ha="left" if p >= 0 else "right", fontsize=10)
ax.axvline(0, color=GREY, lw=1)
ax.set_xlabel("Daily rides vs median of the 4 prior same weekdays, %")
ax.grid(axis="y", visible=False)
ax.set_xlim(min(pct) - 12, max(pct) + 12)
finish(fig, ax, "Christmas Day loses a third of a normal Thursday",
       "Daily NYC rides on holidays and events in 2025",
       os.path.join(IMG, "ch03_fig_03.png"))

# ---------- 3.4 Clock changes
print("\n== 3.4 Clock changes ==")
spring = city.loc["2025-03-09 00:00":"2025-03-09 04:00"]
autumn = city.loc["2025-11-02 00:00":"2025-11-02 03:00"]
print("  9 Mar 2025:", [(f"{t:%H:%M}", int(r.rides), int(r.taxi), int(r.app)) for t, r in spring.iterrows()])
print("  2 Nov 2025:", [(f"{t:%H:%M}", int(r.rides), int(r.taxi), int(r.app)) for t, r in autumn.iterrows()])
y25 = y["2025"]
clock = [pd.Timestamp("2025-03-09 02:00"), pd.Timestamp("2025-11-02 01:00")]
c = y25.drop(clock)
print(f"  raw 2025 peak {y25.max():,.0f} at {y25.idxmax():%d %b %H:%M}; low {y25.min():,.0f} at {y25.idxmin():%d %b %H:%M}")
print(f"  without the two clock-change hours: peak {c.max():,.0f} at {c.idxmax():%d %b %H:%M}; low {c.min():,.0f} at {c.idxmin():%d %b %H:%M}")
prev_sun = y["2025-10-26 01:00"]
print(f"  01:00 on the Sunday before (26 Oct): {prev_sun:,.0f}; doubled hour / that = {y['2025-11-02 01:00']/prev_sun:.2f}")
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.6), sharey=True)
for ax, (lab, a, b) in zip(axes, [("Spring forward, 9 Mar 2025", "2025-03-08 22:00", "2025-03-09 06:00"),
                                  ("Fall back, 2 Nov 2025", "2025-11-01 22:00", "2025-11-02 06:00")]):
    seg = y[a:b]
    ax.bar(seg.index.hour.astype(str), seg.values / 1000, color=[ORANGE if t in clock else BLUE for t in seg.index])
    ax.set_title(lab, fontsize=11)
    ax.set_xlabel("Hour (local time)")
axes[0].set_ylabel("Rides (thousands)")
finish(fig, axes[0], "One hour that never existed, one that happened twice",
       "Hourly NYC rides around the 2025 clock changes; orange = the affected hour",
       os.path.join(IMG, "ch03_fig_04.png"))

# ---------- 3.5 Outliers
print("\n== 3.5 Outliers ==")
ratio = (d / med4)["2025"]
wx = load_weather()
wd = wx.set_index(pd.to_datetime(wx.index)).resample("D").agg({"precipitation": "sum", "snowfall": "sum", "temperature_2m": "mean"})
hols = {pd.Timestamp(x) for x in hol if x.year == 2025}
low = ratio[~ratio.index.isin(hols)].nsmallest(6)
for t, r in low.items():
    print(f"  {t:%a %d %b}: {d[t]:,.0f} rides = {r:.2f} x median of 4 prior same weekdays; precip {wd.precipitation.get(t, np.nan):.1f} mm,"
          f" snow {wd.snowfall.get(t, np.nan):.1f} cm, mean temp {wd.temperature_2m.get(t, np.nan):.1f} C")

# ---------- 3.6 Geography
print("\n== 3.6 Geography ==")
zh = load_zone_hourly()
zones = load_zones()
z25 = zh[zh.hour_local.dt.year == 2025].assign(r=lambda x: x.taxi + x.app)
tot = z25.groupby("zone").r.sum()
b = tot.groupby(zones.Borough.reindex(tot.index)).sum()
print("  borough shares:", (b / b.sum()).round(3).to_dict())
print(f"  busiest zone {zones.Zone[tot.idxmax()]}: {tot.max()/8760:,.0f} rides/h; zones {z25.zone.nunique()}")
bt = z25.assign(b=z25.zone.map(zones.Borough))
tb = bt[bt.b.isin(["Manhattan", "Brooklyn", "Queens", "Bronx"])].groupby(["b", "zone"]).agg(taxi=("taxi", "sum"), r=("r", "sum")).groupby("b").sum()
print("  taxi share of rides by borough:", (tb.taxi / tb.r).round(3).to_dict())
qt = bt[(bt.b == "Queens")].groupby("zone").taxi.sum()
print("  Queens taxi pickups at the airports:", {zones.Zone[z]: round(float(qt[z] / qt.sum()), 3) for z in (132, 138)})
td = city.taxi.resample("D").sum()["2023-09-15":"2023-09-30"]
print("  taxi pickups per day, 15-30 Sep 2023:", {f"{t:%d}": int(v) for t, v in td.items()})
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch03")))
