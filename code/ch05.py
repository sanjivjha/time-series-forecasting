"""Chapter 5. Classical models

ETS and SARIMA on daily rides, regression on Fourier terms for the hourly series, SARIMAX with weather and
holidays, and congestion pricing as an intervention in the taxi series. Runs in about 3 minutes on a CPU.
"""
import os
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (CONGESTION_PRICING, LGBM_PARAMS, TEST, TRAIN, city_hourly, in_period,  # noqa: E402
                    issue_time_features, load_weather, mae, us_holidays)

import matplotlib.dates as mdates  # noqa: E402

warnings.filterwarnings("ignore")
IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
H = city_hourly()
y = H.rides.astype(float)
w = load_weather()
hol = us_holidays()
idx = y.index
te = in_period(idx, TEST)

# daily totals (wall-clock days; the two clock-change days have 23 and 25 hours)
d = y.resample("D").sum()
d_tr = d["2022-01-01":"2024-12-31"]
days25 = pd.date_range("2025-01-01", "2025-12-31", freq="D")
dhol = pd.Series([x in hol for x in d.index.date], index=d.index).astype(float)

# hourly LightGBM (hold-out, fit on 2022-24) summed to days: the yardstick from Chapter 2
F = issue_time_features(y, w)
gbm_h = pd.Series(lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[in_period(idx, TRAIN)], y[in_period(idx, TRAIN)])
                  .predict(F[te]), index=idx[te])
gbm_d = gbm_h.resample("D").sum()
snaive_d = d.shift(7)[days25]
print("== Yardsticks for daily totals, 2025 (forecast at 18:00 on D-1, last full day D-2) ==")
print(f"  mean day {d[days25].mean():,.0f} rides")
print(f"  same day last week: MAE {mae(d[days25], snaive_d):,.0f} rides/day")
print(f"  LightGBM hourly forecasts summed: MAE {mae(d[days25], gbm_d):,.0f} rides/day")

# ---------- 5.1 ETS on daily totals
print("\n== 5.1 ETS ==")
t0 = time.time()
fits = {}


def pdict(r):
    return dict(zip(r.model.param_names, np.asarray(r.params)))


for name, kw in [("ETS(A,N,A)", dict(error="add", trend=None, seasonal="add")),
                 ("ETS(A,Ad,A)", dict(error="add", trend="add", damped_trend=True, seasonal="add")),
                 ("ETS(M,N,M)", dict(error="mul", trend=None, seasonal="mul"))]:
    m = ETSModel(d_tr, seasonal_periods=7, **kw)
    r = m.fit(disp=False)
    fits[name] = (m, r)
    print(f"  {name:12s} AIC {r.aic:9.1f}  params " +
          ", ".join(f"{k}={v:.3f}" for k, v in pdict(r).items() if k.startswith(("smoothing", "damping"))))
best = min(fits, key=lambda k: fits[k][1].aic)
print(f"  lowest AIC: {best}")


def ets_rolling(name):
    m0, r0 = fits[name]
    out = {}
    for D in days25:
        hist = d[:D - pd.Timedelta(days=2)]["2022-01-01":]
        mm = ETSModel(hist, seasonal_periods=7, error=m0.error, trend=m0.trend, damped_trend=m0.damped_trend, seasonal=m0.seasonal)
        rr = mm.smooth(r0.params)
        out[D] = float(rr.forecast(2).iloc[-1])
    return pd.Series(out)


ets_d = {}
for name in fits:
    ets_d[name] = ets_rolling(name)
    print(f"  {name:12s} 2-day-ahead, parameters fixed from 2022-24: MAE {mae(d[days25], ets_d[name]):,.0f} rides/day")
print(f"  ETS rolling took {time.time()-t0:.0f} s")
e = ets_d[best]
holmask = dhol[days25].astype(bool)
print(f"  {best}: holidays MAE {mae(d[days25][holmask], e[holmask]):,.0f}, other days {mae(d[days25][~holmask], e[~holmask]):,.0f}")
print(f"  LightGBM:      holidays MAE {mae(d[days25][holmask], gbm_d[holmask]):,.0f}, other days {mae(d[days25][~holmask], gbm_d[~holmask]):,.0f}")

# a level is all ETS carries: worked example of one update (teaching: alpha from the fit)
m0, r0 = fits["ETS(A,N,A)"]
al = pdict(r0)["smoothing_level"]
print(f"  ETS(A,N,A) alpha = {al:.3f}, gamma = {pdict(r0)['smoothing_seasonal']:.3f}")

# top-down: daily ETS forecast spread over hours with the hour-of-week profile of the last 4 weeks
prof_rows = []
for D in days25:
    past = [D - pd.Timedelta(days=7 * k) for k in range(1, 5)]
    shares = np.mean([y[p:p + pd.Timedelta(hours=23)].values / d[p] for p in past
                      if len(y[p:p + pd.Timedelta(hours=23)]) == 24], axis=0)
    hrs = y[D:D + pd.Timedelta(hours=23)].index
    if len(hrs) == 24:
        prof_rows.append(pd.Series(e[D] * shares, index=hrs))
td = pd.concat(prof_rows)
print(f"  top-down hourly (ETS day x 4-week hour profile): MAE {mae(y[td.index], td):,.0f} rides/h vs LightGBM {mae(y[td.index], gbm_h[td.index]):,.0f} (same {len(td)} hours)")

fig, ax = new_fig()
win = slice("2025-11-01", "2025-12-31")
ax.plot(d[win].index, d[win] / 1e3, color="black", lw=1.6, label="Actual")
ax.plot(e[win].index, e[win] / 1e3, color=BLUE, lw=1.3, label=f"{best}, 2 days ahead")
ax.plot(gbm_d[win].index, gbm_d[win] / 1e3, color=ORANGE, lw=1.3, ls="--", label="LightGBM, summed")
for D, lab in [("2025-11-27", "Thanksgiving"), ("2025-12-25", "Christmas")]:
    ax.annotate(lab, (pd.Timestamp(D), d[D] / 1e3), xytext=(0, -26), textcoords="offset points", ha="center",
                fontsize=9, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.set_ylabel("Rides per day, thousands")
ax.legend(loc="lower left", fontsize=9)
finish(fig, ax, "ETS misses each holiday, then carries it into the next days",
       "Daily NYC rides and two forecasts issued at 18:00 the day before, Nov-Dec 2025",
       os.path.join(IMG, "ch05_fig_01.png"))

# ---------- 5.2 ARIMA and SARIMA
print("\n== 5.2 ARIMA ==")
ac = acf(d_tr, nlags=14)
ac7 = acf(d_tr.diff(7).dropna(), nlags=14)
print("  ACF of daily totals 2022-24, lags 1, 2, 7, 14:", [round(ac[k], 2) for k in (1, 2, 7, 14)])
print("  ACF after weekly differencing, lags 1, 2, 7, 14:", [round(ac7[k], 2) for k in (1, 2, 7, 14)])
sar = SARIMAX(d_tr, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
print("  SARIMA(1,0,1)(0,1,1)7 on 2022-24:", ", ".join(f"{k}={v:.3f}" for k, v in sar.params.items() if k != "sigma2"),
      f"AIC {sar.aic:.1f}")
# worked example: one 1-step forecast by hand from the fitted equation
ph, th, Th = sar.params["ar.L1"], sar.params["ma.L1"], sar.params["ma.S.L7"]
z = d_tr.diff(7)
res = sar.resid
T = d_tr.index[-1]
hand = d_tr[T - pd.Timedelta(days=6)] + ph * z[T] + th * res[T] + Th * res[T - pd.Timedelta(days=6)] + \
    th * Th * res[T - pd.Timedelta(days=7)]
print(f"  by hand for {(T+pd.Timedelta(days=1)).date()}: {hand:,.0f}; statsmodels: {float(sar.forecast(1).iloc[0]):,.0f}; actual {d[T+pd.Timedelta(days=1)]:,.0f}")
print(f"    pieces: same day last week {d_tr[T-pd.Timedelta(days=6)]:,.0f}, phi*z_T {ph*z[T]:+,.0f}, theta*e_T {th*res[T]:+,.0f}, "
      f"Theta*e_(T-6) {Th*res[T-pd.Timedelta(days=6)]:+,.0f}, cross {th*Th*res[T-pd.Timedelta(days=7)]:+,.0f}")
full = SARIMAX(d["2022-01-01":"2025-12-31"], order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).filter(sar.params)
sar_d = {}
for D in days25:
    # two-step forecast: the last observed day is D-2, so D-1 and D are both predicted
    sar_d[D] = float(full.get_prediction(start=D - pd.Timedelta(days=1), end=D, dynamic=True).predicted_mean.iloc[-1])
sar_d = pd.Series(sar_d)
print(f"  SARIMA 2-day-ahead, parameters fixed from 2022-24: MAE {mae(d[days25], sar_d):,.0f} rides/day")

# ---------- 5.3 Fourier terms for the hourly series
print("\n== 5.3 Fourier terms ==")


def fourier(index, period_h, K, name):
    t = (index - pd.Timestamp("2019-01-01")) / pd.Timedelta(hours=1)
    cols = {}
    for k in range(1, K + 1):
        cols[f"{name}s{k}"] = np.sin(2 * np.pi * k * t / period_h)
        cols[f"{name}c{k}"] = np.cos(2 * np.pi * k * t / period_h)
    return pd.DataFrame(cols, index=index)


trm = in_period(idx, TRAIN)
hol_h = pd.Series([x in hol for x in idx.date], index=idx).astype(float)
level = y.shift(168).rolling(168).mean()       # mean of the week that ended a week ago: known at issue time
rows = []
for Kd, Kw, Ky in [(3, 3, 0), (6, 6, 0), (10, 10, 0), (10, 20, 0), (10, 20, 3), (12, 40, 3)]:
    X = pd.concat([fourier(idx, 24, Kd, "d"), fourier(idx, 168, Kw, "w")] +
                  ([fourier(idx, 24 * 365.25, Ky, "y")] if Ky else []), axis=1)
    X["hol"] = hol_h
    X["level"] = level
    X = X.loc[:, X.std() > 1e-9]                               # drop the all-zero sine at k = 12
    X = X.loc[:, ~X.round(9).T.duplicated()]                   # weekly harmonic 7j equals daily harmonic j
    X = sm.add_constant(X)
    ok = trm & X.notna().all(axis=1).values
    ols = sm.OLS(y[ok], X[ok]).fit()
    p = ols.predict(X[te])
    rows.append((Kd, Kw, Ky, X.shape[1] - 1, mae(y[te], p)))
    print(f"  daily K={Kd:2d}, weekly K={Kw:2d}, yearly K={Ky}: {X.shape[1]-1:3d} regressors, 2025 MAE {mae(y[te], p):,.0f} rides/h")
four_best = min(rows, key=lambda r: r[4])
print(f"  dummy check: one dummy per hour of week would need 167 regressors")

fig, ax = new_fig()
ax.plot([r[3] for r in rows], [r[4] for r in rows], color=BLUE, marker="o")
for i, r in enumerate(rows):
    ax.annotate(f"{r[0]}/{r[1]}/{r[2]}", (r[3], r[4]), xytext=(4, 6 if i != 4 else -14), textcoords="offset points", fontsize=8, color=GREY)
ax.axhline(2833, color=GREY, ls=":", lw=1)
ax.text(rows[-1][3], 2833, "same hour last week", va="bottom", ha="right", fontsize=9, color=GREY)
ax.set_xlabel("Regressors (labels: daily / weekly / yearly harmonics)")
ax.set_ylabel("2025 MAE, rides per hour")
finish(fig, ax, "Harmonics help, but sine waves alone trail last week",
       "Regression on Fourier terms, a holiday flag and last week's level, hourly rides",
       os.path.join(IMG, "ch05_fig_02.png"))

# ---------- 5.4 SARIMAX with weather and holidays (daily)
print("\n== 5.4 SARIMAX ==")
wd = pd.DataFrame({
    "temp_fc": w["temperature_2m_previous_day1"].resample("D").mean(),
    "rain_fc": w["precipitation_previous_day1"].resample("D").sum(min_count=1),   # NaN, not 0, before 2024
})
wd["cold_fc"] = np.maximum(10 - wd.temp_fc, 0)   # degrees below 10 C
wd["heat_fc"] = np.maximum(wd.temp_fc - 24, 0)   # degrees above 24 C
exog = pd.DataFrame({"hol": dhol}).join(wd)


def first_full(cols):
    ok = exog[cols].notna().all(axis=1) & (exog.index >= "2022-01-01")
    return ok[ok].index[0] + pd.Timedelta(days=1)


print(f"  temperature forecasts from {first_full(['temp_fc']).date()}, rain forecasts from {first_full(['rain_fc']).date()}")
gaps = {c: int(exog[c][first_full([c]):"2025-12-31"].isna().sum()) for c in ["temp_fc", "rain_fc"]}
print(f"  missing days after the start, carried forward: {gaps}")
exog = exog.ffill()
specs = [("holiday only", ["hol"], first_full(["temp_fc"])),
         ("holiday + temperature", ["hol", "cold_fc", "heat_fc"], first_full(["temp_fc"])),
         ("holiday + temperature (2024 window)", ["hol", "cold_fc", "heat_fc"], first_full(["rain_fc"])),
         ("holiday + temperature + rain (2024 window)", ["hol", "rain_fc", "cold_fc", "heat_fc"], first_full(["rain_fc"]))]
sx_fc, sx_par = {}, {}
for name, cols, st in specs:
    X = exog[cols]
    r = SARIMAX(d[st:"2024-12-31"], exog=X.loc[st:"2024-12-31"], order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    fl = SARIMAX(d[st:"2025-12-31"], exog=X.loc[st:"2025-12-31"], order=(1, 0, 1),
                 seasonal_order=(0, 1, 1, 7)).filter(r.params)
    pr = {D: float(fl.get_prediction(start=D - pd.Timedelta(days=1), end=D, dynamic=True).predicted_mean.iloc[-1]) for D in days25}
    sx_fc[name] = pd.Series(pr)
    sx_par[name] = r.params
    coefs = ", ".join(f"{c}={r.params[c]:,.0f} (se {r.bse[c]:,.0f})" for c in cols)
    print(f"  {name:44s} from {st.date()}: MAE {mae(d[days25], sx_fc[name]):,.0f} rides/day; {coefs}")
print(f"  holiday coefficient as share of an average 2025 day: {-sx_par['holiday only']['hol']/d[days25].mean():.3f}")
print(f"  holidays: SARIMA {mae(d[days25][holmask], sar_d[holmask]):,.0f} -> with holiday dummy {mae(d[days25][holmask], sx_fc['holiday only'][holmask]):,.0f}")
rainy = (wd.rain_fc[days25] >= 10)
print(f"  days with >= 10 mm forecast rain in 2025: {int(rainy.sum())}; MAE there: temperature only (2024 window) "
      f"{mae(d[days25][rainy], sx_fc['holiday + temperature (2024 window)'][rainy]):,.0f}, + rain {mae(d[days25][rainy], sx_fc['holiday + temperature + rain (2024 window)'][rainy]):,.0f}")
xm = pd.Timestamp("2024-12-25")
ref = np.median([d[xm - pd.Timedelta(days=7 * k)] for k in range(1, 5)])
print(f"  Christmas 2024 (Wed): {d[xm]:,.0f} vs median of 4 prior Wednesdays {ref:,.0f} ({100*(d[xm]/ref-1):+.1f}%)")

fig, ax = new_fig()
names = ["Same day\nlast week", "ETS", "SARIMA", "SARIMAX\n+holiday", "SARIMAX\n+holiday\n+temperature", "LightGBM\nhourly,\nsummed"]
vals = [mae(d[days25], snaive_d), mae(d[days25], e), mae(d[days25], sar_d), mae(d[days25], sx_fc["holiday only"]),
        mae(d[days25], sx_fc["holiday + temperature"]), mae(d[days25], gbm_d)]
cols = [GREY, BLUE, BLUE, BLUE, BLUE, ORANGE]
ax.bar(range(len(vals)), np.array(vals) / 1e3, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v / 1e3, f"{v/1e3:.1f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(vals)), names, fontsize=8)
ax.set_ylabel("2025 MAE, thousand rides per day")
ax.grid(axis="x", visible=False)
finish(fig, ax, "Temperature helps the daily model more than a holiday flag",
       "Daily NYC rides, forecasts issued at 18:00 on the day before, 2025",
       os.path.join(IMG, "ch05_fig_03.png"))

# ---------- 5.5 Intervention: congestion pricing in the taxi series
print("\n== 5.5 Intervention ==")
dt = H.taxi.astype(float).resample("D").sum()
da = H.app.astype(float).resample("D").sum()
win = slice("2023-07-01", "2025-06-30")
step = (dt.index >= CONGESTION_PRICING).astype(float)
for name, s in [("taxi", dt), ("app", da)]:
    X = pd.DataFrame({"step": step, "hol": dhol.reindex(dt.index)}, index=dt.index)[win]
    r = SARIMAX(s[win], exog=X, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=False)
    b, se = r.params["step"], r.bse["step"]
    base = s["2024-10-01":"2024-12-31"].mean()
    print(f"  {name}: step at 5 Jan 2025 = {b:+,.0f} rides/day (95% CI {b-1.96*se:+,.0f} to {b+1.96*se:+,.0f}); "
          f"{100*b/base:+.1f}% of the Oct-Dec 2024 mean ({base:,.0f})")
    if name == "taxi":
        r_taxi = r
yo = dt["2024-01-06":"2024-03-31"].mean(), dt["2025-01-06":"2025-03-31"].mean()
print(f"  taxi, 6 Jan-31 Mar: 2024 {yo[0]:,.0f}/day, 2025 {yo[1]:,.0f}/day ({100*(yo[1]/yo[0]-1):+.1f}%)")
ya = da["2024-01-06":"2024-03-31"].mean(), da["2025-01-06":"2025-03-31"].mean()
print(f"  app,  6 Jan-31 Mar: 2024 {ya[0]:,.0f}/day, 2025 {ya[1]:,.0f}/day ({100*(ya[1]/ya[0]-1):+.1f}%)")

fig, ax = new_fig()
wk = dt["2023-07-03":"2025-06-29"].resample("W-SUN").mean()
ax.plot(wk.index, wk / 1e3, color=BLUE, lw=1.4, label="Taxi rides per day, weekly mean")
ax.axvline(CONGESTION_PRICING, color=ORANGE, lw=1.2)
ax.text(CONGESTION_PRICING, ax.get_ylim()[1] * 0.98, " congestion pricing", color=ORANGE, va="top", fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_ylabel("Thousand rides per day")
ax.legend(loc="lower left", fontsize=9)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
finish(fig, ax, "Taxi demand climbed through the toll's first months",
       "Yellow and green taxi pickups, weekly mean of daily totals, Jul 2023 - Jun 2025",
       os.path.join(IMG, "ch05_fig_04.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch05")))
