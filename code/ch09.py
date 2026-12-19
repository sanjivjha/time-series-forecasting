"""Chapter 9. Uncertainty and operation

Quantile forecasts and pinball loss, the newsvendor rule, CRPS, calibration, split and adaptive conformal
intervals through the congestion-pricing change, reconciliation of borough and city forecasts, and drift in the
taxi series. About 4 minutes on a laptop CPU.
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (CONGESTION_PRICING, LGBM_PARAMS, TEST, TRAIN, borough_hourly, city_hourly, in_period,  # noqa: E402
                    issue_time_features, load_weather, mae)

import matplotlib.dates as mdates  # noqa: E402

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
H = city_hourly()
y = H.rides.astype(float)
w = load_weather()
idx = y.index
tr, te = in_period(idx, TRAIN), in_period(idx, TEST)
yt = y[te]
F = issue_time_features(y, w)


def pinball(a, q, tau):
    e = np.asarray(a) - np.asarray(q)
    return float(np.mean(np.maximum(tau * e, (tau - 1) * e)))


# ---------- 9.1 quantile forecasts
print("== 9.1 Quantiles ==")
LEVELS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]
Q = {}
for tau in LEVELS:
    m = lgb.LGBMRegressor(**{**LGBM_PARAMS, "objective": "quantile", "alpha": tau}).fit(F[tr], y[tr])
    Q[tau] = pd.Series(m.predict(F[te]), index=idx[te])
Qdf = pd.DataFrame(Q)
srt = np.sort(Qdf.values, axis=1)                         # rearrange: quantile models can cross
cross = float((np.diff(Qdf.values, axis=1) < 0).any(axis=1).mean())
Qdf = pd.DataFrame(srt, index=Qdf.index, columns=Qdf.columns)
print(f"  12 LightGBM quantile models; hours with crossing quantiles before sorting: {100*cross:.1f}%")
mean_model = pd.Series(lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[tr], y[tr]).predict(F[te]), index=idx[te])
print(f"  median model MAE {mae(yt, Qdf[0.5]):,.0f}; squared-error model MAE {mae(yt, mean_model):,.0f}")
for tau in (0.1, 0.5, 0.9):
    print(f"  tau {tau}: pinball loss {pinball(yt, Qdf[tau], tau):,.1f}; share of hours below the quantile {100*(yt < Qdf[tau]).mean():.1f}%")
t0 = pd.Timestamp("2025-10-14 18:00")
a0 = y[t0]
print(f"  worked hour {t0}: actual {a0:,.0f}; q0.1 {Qdf.loc[t0,0.1]:,.0f}, q0.5 {Qdf.loc[t0,0.5]:,.0f}, q0.9 {Qdf.loc[t0,0.9]:,.0f}")
for tau in (0.1, 0.5, 0.9):
    print(f"    pinball at tau {tau}: {pinball([a0], [Qdf.loc[t0, tau]], tau):,.1f}")

# ---------- 9.2 newsvendor
print("\n== 9.2 Newsvendor (teaching values: a lost ride costs $6, an idle driver-slot $2) ==")
cu, co = 6.0, 2.0
tau_star = cu / (cu + co)


def cost(a, q):
    e = np.asarray(a) - np.asarray(q)
    return float(np.sum(np.where(e > 0, cu * e, -co * e)))


plans = {"mean forecast (squared error)": mean_model, "median forecast": Qdf[0.5], f"{tau_star} quantile": Qdf[0.75]}
base = cost(yt, Qdf[0.75])
for k, v in plans.items():
    c = cost(yt, v)
    print(f"  staff to the {k:32s}: cost ${c/1e6:,.2f}M in 2025 ({100*(c/base-1):+.1f}% vs the 0.75 quantile)")
print(f"  newsvendor level tau* = {cu}/({cu}+{co}) = {tau_star}")
taus = np.array(LEVELS)
costs = [cost(yt, Qdf[t]) / 1e6 for t in taus]
fig, ax = new_fig()
ax.plot(taus, costs, color=BLUE, marker="o")
ax.axvline(tau_star, color=ORANGE, ls="--", lw=1)
ax.text(tau_star, max(costs), f" τ* = {tau_star}", color=ORANGE, va="top", fontsize=9)
ax.axhline(cost(yt, mean_model) / 1e6, color=GREY, ls=":", lw=1)
ax.text(0.06, cost(yt, mean_model) / 1e6, "staffing to the mean", va="bottom", fontsize=9, color=GREY)
ax.set_xlabel("Quantile level staffed to")
ax.set_ylabel("Cost in 2025, $ million (teaching values)")
finish(fig, ax, "The cheapest plan staffs to the newsvendor quantile",
       "Cost of under- and over-supply, $6 per lost ride and $2 per idle slot, 2025",
       os.path.join(IMG, "ch09_fig_01.png"))

# ---------- 9.3 CRPS and 9.4 calibration
print("\n== 9.3-9.4 CRPS and calibration ==")
crps_q = 2 * np.mean([pinball(yt, Qdf[t], t) for t in LEVELS])
# a simple alternative: seasonal naive plus empirical residual quantiles from 2024
res24 = (y - y.shift(168))[in_period(idx, (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31 23:00")))]
snq = {t: y.shift(168)[te] + np.quantile(res24, t) for t in LEVELS}
crps_sn = 2 * np.mean([pinball(yt, snq[t], t) for t in LEVELS])
print(f"  CRPS (approx., 12 quantiles): LightGBM quantiles {crps_q:,.0f}; seasonal naive + 2024 residual quantiles {crps_sn:,.0f}")
print(f"  for reference, MAE of the medians: {mae(yt, Qdf[0.5]):,.0f} and {mae(yt, snq[0.5]):,.0f}")
obs = {t: float((yt <= Qdf[t]).mean()) for t in LEVELS}
obs_sn = {t: float((yt <= snq[t]).mean()) for t in LEVELS}
print("  reliability, nominal -> observed share below:", {t: round(v, 3) for t, v in obs.items()})
print("  seasonal naive + residuals:", {t: round(v, 3) for t, v in obs_sn.items()})
pit = (yt.values[:, None] > Qdf.values).sum(axis=1)       # bin index 0..12
print("  PIT bin counts (below q0.05 ... above q0.95):", np.bincount(pit, minlength=13).tolist())
fig, ax = new_fig()
ax.plot([0, 1], [0, 1], color=GREY, ls=":", lw=1)
ax.plot(list(obs), list(obs.values()), color=BLUE, marker="o", label="LightGBM quantile models")
ax.plot(list(obs_sn), list(obs_sn.values()), color=ORANGE, marker="o", label="Seasonal naive + 2024 residuals")
ax.set_xlabel("Nominal quantile level")
ax.set_ylabel("Observed share of hours below it, 2025")
ax.legend(fontsize=9)
finish(fig, ax, "Both forecasts are close to calibrated; one is far sharper",
       "Reliability of 12 quantile forecasts for hourly NYC rides, 2025",
       os.path.join(IMG, "ch09_fig_02.png"))
width_q = float((Qdf[0.9] - Qdf[0.1]).mean())
width_sn = float((snq[0.9] - snq[0.1]).mean())
print(f"  mean width of the 10-90% band: LightGBM {width_q:,.0f}; seasonal naive + residuals {width_sn:,.0f}")

# ---------- 9.5 conformal intervals
print("\n== 9.5 Conformal ==")
tr2 = in_period(idx, (pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31 23:00")))
cal = in_period(idx, (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31 23:00")))
m2 = lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[tr2], y[tr2])
p_cal = pd.Series(m2.predict(F[cal]), index=idx[cal])
p_te = pd.Series(m2.predict(F[te]), index=idx[te])
r_cal = (y[cal] - p_cal).abs()
alpha = 0.2
qhat = float(np.quantile(r_cal, np.ceil((len(r_cal) + 1) * (1 - alpha)) / len(r_cal)))
inside = (yt - p_te).abs() <= qhat
print(f"  split conformal 80%: half-width {qhat:,.0f} rides/h; 2025 coverage {100*inside.mean():.1f}%")
byh = inside.groupby(idx[te].hour).mean()
print(f"  coverage by hour: lowest {100*byh.min():.1f}% at {byh.idxmin():02d}:00, highest {100*byh.max():.1f}% at {byh.idxmax():02d}:00")
qh_h = r_cal.groupby(idx[cal].hour).quantile(1 - alpha)
ins_h = (yt - p_te).abs() <= qh_h.reindex(idx[te].hour).values
print(f"  per-hour conformal: coverage {100*ins_h.mean():.1f}%; by hour {100*ins_h.groupby(idx[te].hour).mean().min():.1f}% to "
      f"{100*ins_h.groupby(idx[te].hour).mean().max():.1f}%; mean half-width {qh_h.reindex(idx[te].hour).mean():,.0f}")
# adaptive conformal inference (Gibbs and Candes 2021) for the taxi series, updated once a day with the errors known at issue time
T = H.taxi.astype(float)
FT = issue_time_features(T, w)
mt = lgb.LGBMRegressor(**LGBM_PARAMS).fit(FT[tr2], T[tr2])
pt_cal = pd.Series(mt.predict(FT[cal]), index=idx[cal])
pt_te = pd.Series(mt.predict(FT[te]), index=idx[te])
rt_cal = (T[cal] - pt_cal).abs().values
qt_split = float(np.quantile(rt_cal, 1 - alpha))
err_te = (T[te] - pt_te).abs()
days25 = pd.date_range("2025-01-01", "2025-12-31", freq="D")
gamma = 0.02
a_t = alpha
scores = list(rt_cal[-24 * 28:])                           # a rolling window of recent absolute errors
cov_aci, cov_split, widths = [], [], []
for D in days25:
    hrs = err_te[D:D + pd.Timedelta(hours=23)]
    q = float(np.quantile(scores, min(max(1 - a_t, 0), 1))) if a_t > 0 else np.inf
    hit = (hrs <= q).mean()
    cov_aci.append(hit)
    cov_split.append((hrs <= qt_split).mean())
    widths.append(q)
    # at 18:00 on D+1's issue day, D's 24 errors are known: update
    a_t = a_t + gamma * (alpha - (1 - hit))
    scores = (scores + list(hrs.values))[-24 * 28:]
cov_aci = pd.Series(cov_aci, index=days25)
cov_split = pd.Series(cov_split, index=days25)
print(f"  taxi series, 80% intervals in 2025: split conformal coverage {100*cov_split.mean():.1f}%, ACI {100*cov_aci.mean():.1f}%")
print(f"  January 2025: split {100*cov_split['2025-01'].mean():.1f}%, ACI {100*cov_aci['2025-01'].mean():.1f}%")
mq = pd.DataFrame({"split": cov_split, "aci": cov_aci}).groupby(days25.quarter).mean()
print("  by quarter (split, ACI):", [(round(100*a, 1), round(100*b, 1)) for a, b in mq.values])
print(f"  ACI half-width: start {widths[0]:,.0f}, end {widths[-1]:,.0f}; split {qt_split:,.0f} rides/h")
fig, ax = new_fig()
r30s = cov_split.rolling(28).mean() * 100
r30a = cov_aci.rolling(28).mean() * 100
ax.plot(r30s.index, r30s, color=GREY, lw=1.4, label="Split conformal (calibrated on 2024)")
ax.plot(r30a.index, r30a, color=BLUE, lw=1.4, label="Adaptive conformal (ACI)")
ax.axhline(80, color=ORANGE, ls=":", lw=1)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_ylabel("Coverage of 80% interval, %\n(28-day rolling)")
ax.legend(fontsize=9, loc="lower right")
finish(fig, ax, "Adaptive intervals recover after the toll shifted taxi demand",
       "Taxi pickups per hour, LightGBM trained on 2022-23, intervals in 2025",
       os.path.join(IMG, "ch09_fig_03.png"))

# ---------- 9.6 reconciliation
print("\n== 9.6 Reconciliation ==")
B = borough_hourly()
B = B[[c for c in B.columns if B[c].sum() > 0]]
cols = list(B.columns)
print("  boroughs:", cols, "; share of 2025 rides:", {c: round(float(B[c][te].sum() / y[te].sum()), 3) for c in cols})
base_cal, base_te = {}, {}
for c in cols + ["City"]:
    s = y if c == "City" else B[c].astype(float)
    Fc = issue_time_features(s, w)
    mc = lgb.LGBMRegressor(**LGBM_PARAMS).fit(Fc[tr2], s[tr2])
    base_cal[c] = pd.Series(mc.predict(Fc[cal]), index=idx[cal])
    base_te[c] = pd.Series(mc.predict(Fc[te]), index=idx[te])
names = ["City"] + cols
Ycal = pd.DataFrame({c: (y if c == "City" else B[c].astype(float))[cal] for c in names})
Yte = pd.DataFrame({c: (y if c == "City" else B[c].astype(float))[te] for c in names})
Pcal = pd.DataFrame(base_cal)[names]
Pte = pd.DataFrame(base_te)[names]
nb = len(cols)
S = np.vstack([np.ones((1, nb)), np.eye(nb)])
E = (Ycal - Pcal).values
Wsam = np.cov(E.T)
lam = 0.5
Wsh = lam * np.diag(np.diag(Wsam)) + (1 - lam) * Wsam
Winv = np.linalg.inv(Wsh)
G = np.linalg.inv(S.T @ Winv @ S) @ S.T @ Winv
recs = {
    "base (independent)": Pte.values,
    "bottom-up": (S @ Pte[cols].values.T).T,
    "MinT (shrink)": (S @ G @ Pte.values.T).T,
}
incoh = float(np.abs(Pte["City"] - Pte[cols].sum(axis=1)).mean())
print(f"  base forecasts: city forecast minus sum of borough forecasts, mean absolute gap {incoh:,.0f} rides/h")
tab = {}
for k, v in recs.items():
    errs = np.abs(Yte.values - v).mean(axis=0)
    tab[k] = dict(zip(names, errs))
T9 = pd.DataFrame(tab).T.round(0)
print(T9.to_string())

# ---------- 9.7 drift
print("\n== 9.7 Drift ==")
mt3 = lgb.LGBMRegressor(**LGBM_PARAMS).fit(FT[tr], T[tr])
pt3 = pd.Series(mt3.predict(FT[te]), index=idx[te])
bias = T[te] - pt3
print(f"  taxi, fit on 2022-24: 2025 MAE {mae(T[te], pt3):,.0f}, bias (actual - forecast) {bias.mean():+.0f}/h, "
      f"seasonal naive MAE {mae(T[te], T.shift(168)[te]):,.0f}")
print("  monthly bias:", bias.groupby(idx[te].month).mean().round(0).astype(int).tolist())
print(f"  months with positive bias: {int((bias.groupby(idx[te].month).mean() > 0).sum())} of 12")
pm = pd.Series(np.nan, index=idx[te])
for i, o in enumerate(pd.date_range("2025-01-01", "2025-12-01", freq="MS")):
    end = o + pd.offsets.MonthBegin(1)
    trm = (idx >= pd.Timestamp("2022-01-01")) & (idx <= o - pd.Timedelta(hours=7))
    pmask = (idx >= o) & (idx < end)
    pm[idx[pmask]] = lgb.LGBMRegressor(**LGBM_PARAMS).fit(FT[trm], T[trm]).predict(FT[pmask])
bm = T[te] - pm
print(f"  taxi, refit monthly: MAE {mae(T[te], pm):,.0f}, bias {bm.mean():+.0f}/h; monthly bias:",
      bm.groupby(idx[te].month).mean().round(0).astype(int).tolist())
cus = bias.cumsum()
fig, ax = new_fig()
ax.plot(bias.resample("W").mean().index, bias.resample("W").mean(), color=GREY, lw=1.4, label="Fit once on 2022-24")
ax.plot(bm.resample("W").mean().index, bm.resample("W").mean(), color=BLUE, lw=1.4, label="Refit monthly")
ax.axhline(0, color="black", lw=0.8)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_ylabel("Weekly mean of actual − forecast,\ntaxi rides per hour")
ax.legend(fontsize=9)
finish(fig, ax, "A frozen taxi model ran short all year",
       "LightGBM day-ahead forecasts of hourly taxi pickups, weekly bias, 2025",
       os.path.join(IMG, "ch09_fig_04.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch09")))
