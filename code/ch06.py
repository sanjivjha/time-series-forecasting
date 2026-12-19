"""Chapter 6. Machine-learning forecasts

The series as a table, three multi-step strategies, count losses, one global model for 263 zones against
per-zone models, feature importance, and tuning without touching the test year. About 4 minutes on a CPU.
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (LAST_KNOWN_HOUR, LGBM_PARAMS, TEST, TRAIN, city_hourly, full_hours, in_period,  # noqa: E402
                    issue_time_features, load_weather, load_zone_hourly, load_zones, mae, mase_scale,
                    mean_of_weeks, seasonal_naive, us_holidays)

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
y = city_hourly().rides.astype(float)
w = load_weather()
idx = y.index
tr, te = in_period(idx, TRAIN), in_period(idx, TEST)
yt = y[te]
F = issue_time_features(y, w)
hol = us_holidays()

# ---------- 6.1 the table, and the yardstick with three seeds
print("== 6.1 The table ==")
print("  one row per target hour; columns:", list(F.columns))
row = F.loc["2025-10-14 20:00"]
print("  row for Tue 14 Oct 2025 20:00:", {k: (round(float(v), 1) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
print(f"  training rows 2022-24: {int(tr.sum()):,}; test rows 2025: {int(te.sum()):,}")
seed_mae = []
for s in (0, 1, 2):
    m = lgb.LGBMRegressor(**{**LGBM_PARAMS, "random_state": s}).fit(F[tr], y[tr])
    seed_mae.append(mae(yt, pd.Series(m.predict(F[te]), index=idx[te])))
    if s == 0:
        gbm = m
        p_gbm = pd.Series(m.predict(F[te]), index=idx[te])
print(f"  first-pass LightGBM, seeds 0/1/2: MAE {', '.join(f'{v:,.0f}' for v in seed_mae)} (spread {max(seed_mae)-min(seed_mae):,.0f})")
scale = mase_scale(y)
print(f"  vs seasonal naive {mae(yt, seasonal_naive(y)[te]):,.0f}, mean of 4 weeks {mae(yt, mean_of_weeks(y,4)[te]):,.0f}; MASE {seed_mae[0]/scale:.2f}")

# rolling statistics that are known at 18:00
F2 = F.copy()
F2["mean_7d_lagged"] = y.shift(168).rolling(168).mean()        # the week ending one week before t
day = pd.Series(idx.normalize(), index=idx)
daily = y.resample("D").sum()
F2["day_d2"] = (day - pd.Timedelta(days=2)).map(daily).values   # total of D-2, complete at issue time
F2["same_hour_mean4"] = mean_of_weeks(y, 4)
m2 = lgb.LGBMRegressor(**LGBM_PARAMS).fit(F2[tr], y[tr])
p2 = pd.Series(m2.predict(F2[te]), index=idx[te])
print(f"  + rolling stats (7-day mean a week back, D-2 total, mean of 4 weeks): MAE {mae(yt, p2):,.0f}")

# ---------- 6.2 three multi-step strategies
print("\n== 6.2 Strategies ==")
t0 = time.time()
# (a) one direct model for all 24 hours of D: the first-pass LightGBM
# (b) direct, one model per target hour
p_per_hour = pd.Series(np.nan, index=idx[te])
for h in range(24):
    mh_tr = tr & (idx.hour == h)
    mh_te = te & (idx.hour == h)
    mh = lgb.LGBMRegressor(**{**LGBM_PARAMS, "n_estimators": 400}).fit(F[mh_tr].drop(columns="hour"), y[mh_tr])
    p_per_hour[idx[mh_te]] = mh.predict(F[mh_te].drop(columns="hour"))
print(f"  direct, one model per hour of day (24 models): MAE {mae(yt, p_per_hour):,.0f}  ({time.time()-t0:.0f} s)")
# (c) recursive: a one-hour-ahead model run forward 30 steps from 17:00 on D-1
t0 = time.time()
cal = pd.DataFrame({"hour": idx.hour, "dow": idx.dayofweek, "doy": idx.dayofyear,
                    "hol": np.array([x in hol for x in idx.date]),
                    "temp_fc": w["temperature_2m_previous_day1"].reindex(idx).values,
                    "rain_fc": w["precipitation_previous_day1"].reindex(idx).values}, index=idx)
R = cal.assign(lag1=y.shift(1), lag2=y.shift(2), lag24=y.shift(24), lag168=y.shift(168))
one = lgb.LGBMRegressor(**LGBM_PARAMS).fit(R[tr], y[tr])
one_step_mae = mae(yt, pd.Series(one.predict(R[te]), index=idx[te]))
pos = {t: i for i, t in enumerate(idx)}
yv = y.values.copy()
days25 = pd.date_range("2025-01-01", "2025-12-31", freq="D")
starts = np.array([pos[D - pd.Timedelta(hours=6)] for D in days25])   # 18:00 on D-1
cols = list(R.columns)
calv = cal.values.astype(float)
pred = np.full((len(starts), 30), np.nan)
for k in range(30):
    t = starts + k
    def val(lag):
        j = k - lag
        out = yv[t - lag].copy()
        if j >= 0:
            out = pred[:, j]
        return out
    X = np.column_stack([calv[t], val(1), val(2), val(24), yv[t - 168]])
    pred[:, k] = one.predict(pd.DataFrame(X, columns=cols))
rec = pd.Series(pred[:, 6:].ravel(), index=np.concatenate([idx[s + 6:s + 30] for s in starts]))
rec = rec[~rec.index.duplicated()]
print(f"  recursive one-hour model run 30 steps from 17:00: MAE {mae(y[rec.index], rec):,.0f}  ({time.time()-t0:.0f} s)")
print(f"  (the same one-hour model scored on true lags, i.e. 1 hour ahead: MAE {one_step_mae:,.0f})")
# error by horizon for recursive vs direct
err_rec = np.abs(y.values[np.add.outer(starts, np.arange(30))] - pred)
dir_pred = p_gbm.reindex(idx[np.add.outer(starts, np.arange(6, 30)).ravel()]).values.reshape(len(starts), 24)
err_dir = np.abs(y.values[np.add.outer(starts, np.arange(6, 30))] - dir_pred)
hz_rec = np.nanmean(err_rec, axis=0)
hz_dir = np.nanmean(err_dir, axis=0)
print("  recursive MAE at horizons 1, 6, 12, 24, 30 h:", [f"{hz_rec[h-1]:,.0f}" for h in (1, 6, 12, 24, 30)])
by_hour_rec = hz_rec[6:]          # steps 7-30 are hours 00-23 of D
print(f"  recursive worse than direct in {int((by_hour_rec > hz_dir).sum())} of 24 target hours; "
      f"mean gap {np.mean(by_hour_rec - hz_dir):+,.0f}; gap at 00:00 {by_hour_rec[0]-hz_dir[0]:+,.0f}, at 23:00 {by_hour_rec[-1]-hz_dir[-1]:+,.0f}")
fig, ax = new_fig()
ax.plot(range(24), by_hour_rec, color=ORANGE, marker="o", ms=3, label="Recursive (one-hour model, run forward)")
ax.plot(range(24), hz_dir, color=BLUE, marker="o", ms=3, label="Direct (one model, issue-time features)")
ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00\n{h+7} steps" for h in range(0, 24, 3)], fontsize=8)
ax.set_xlabel("Target hour of day D, and steps after the last known hour")
ax.set_ylabel("MAE, rides per hour")
ax.legend(loc="lower right", fontsize=9)
finish(fig, ax, "Running a one-hour model forward loses to a direct model",
       "Day-ahead forecasts of hourly NYC rides in 2025, MAE by target hour",
       os.path.join(IMG, "ch06_fig_01.png"))

# ---------- 6.5 feature importance
print("\n== 6.5 Importance ==")
gain = pd.Series(gbm.booster_.feature_importance("gain"), index=F.columns)
gain = (gain / gain.sum()).sort_values(ascending=False)
split = pd.Series(gbm.booster_.feature_importance("split"), index=F.columns)
split = (split / split.sum())
sub = np.where(te)[0][::4]
pi = permutation_importance(gbm, F.iloc[sub], y.iloc[sub], scoring="neg_mean_absolute_error", n_repeats=3, random_state=0)
perm = pd.Series(pi.importances_mean, index=F.columns).sort_values(ascending=False)
print("  gain share:", {k: round(v, 3) for k, v in gain.items()})
print("  split share:", {k: round(split[k], 3) for k in gain.index})
print("  permutation on 2025 (MAE increase, rides/h):", {k: round(v, 0) for k, v in perm.items()})
drop = {}
for c in ["lag336", "lag168", "last_known", "temp_fc"]:
    mm = lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[tr].drop(columns=c), y[tr])
    drop[c] = mae(yt, pd.Series(mm.predict(F[te].drop(columns=c)), index=idx[te]))
    print(f"  refit without {c:10s}: MAE {drop[c]:,.0f} ({drop[c]-seed_mae[0]:+,.0f})")
fig, ax = new_fig()
order = perm.index[::-1]
yy = np.arange(len(order))
ax.barh(yy + 0.2, gain[order] * 100, height=0.4, color=GREY, label="Share of split gain, %")
ax.barh(yy - 0.2, perm[order] / perm.max() * 100, height=0.4, color=BLUE, label="Permutation MAE increase, % of largest")
ax.set_yticks(yy, order)
ax.legend(loc="lower right", fontsize=9)
ax.grid(axis="y", visible=False)
finish(fig, ax, "Two importance measures, two different stories",
       "First-pass LightGBM for hourly NYC rides; permutation measured on 2025",
       os.path.join(IMG, "ch06_fig_03.png"))

# ---------- 6.6 tuning without leakage
print("\n== 6.6 Tuning ==")
val_tr = in_period(idx, (pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-31 23:00")))
val = in_period(idx, (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31 23:00")))
grid = []
for nl in (7, 31, 127):
    for mcs in (20, 200):
        for lr in (0.02, 0.1):
            p = {**LGBM_PARAMS, "num_leaves": nl, "min_child_samples": mcs, "learning_rate": lr}
            mv = mae(y[val], pd.Series(lgb.LGBMRegressor(**p).fit(F[val_tr], y[val_tr]).predict(F[val]), index=idx[val]))
            mt = mae(yt, pd.Series(lgb.LGBMRegressor(**p).fit(F[tr], y[tr]).predict(F[te]), index=idx[te]))
            grid.append((nl, mcs, lr, mv, mt))
G = pd.DataFrame(grid, columns=["num_leaves", "min_child", "lr", "val2024", "test2025"])
print(G.assign(lr=G.lr.map(lambda v: f"{v:.2f}")).round(0).to_string(index=False))
bv, bt = G.loc[G.val2024.idxmin()], G.loc[G.test2025.idxmin()]
print(f"  chosen on 2024 validation: leaves {bv.num_leaves:.0f}, min_child {bv.min_child:.0f}, lr {bv.lr} -> 2025 MAE {bv.test2025:,.0f}")
print(f"  best if you peek at 2025:  leaves {bt.num_leaves:.0f}, min_child {bt.min_child:.0f}, lr {bt.lr} -> 2025 MAE {bt.test2025:,.0f}")
print(f"  spread of 2025 MAE over the grid: {G.test2025.min():,.0f} to {G.test2025.max():,.0f}")

# ---------- 6.3 / 6.4 zones: count losses, global vs local
print("\n== 6.3-6.4 Zones ==")
t0 = time.time()
zh = load_zone_hourly()
zh["rides"] = (zh.taxi + zh.app).astype("float32")
hrs = full_hours(pd.Timestamp("2023-06-01"), pd.Timestamp("2025-12-31 23:00"))
Z = zh[(zh.hour_local >= hrs[0]) & (zh.hour_local <= hrs[-1])].pivot(index="hour_local", columns="zone", values="rides")
Z = Z.reindex(hrs).fillna(0).astype("float32")
zones = Z.columns
zi = Z.index
dayz = pd.Series(zi.normalize(), index=zi)
lk = (dayz - pd.Timedelta(days=1) + pd.Timedelta(hours=LAST_KNOWN_HOUR))
lk_pos = zi.get_indexer(lk)


def zfeat(M):
    A = M.values
    n = len(zi)
    def sh(k):
        out = np.full_like(A, np.nan)
        out[k:] = A[:-k]
        return out
    lkv = np.where(lk_pos[:, None] >= 0, A[np.clip(lk_pos, 0, n - 1)], np.nan)
    mean28 = sum(sh(168 * i) for i in range(1, 5)) / 4
    cal_ = np.column_stack([zi.hour, zi.dayofweek, zi.dayofyear, [x in hol for x in zi.date]])
    nz = A.shape[1]
    out = {
        "zone": np.tile(np.arange(nz), n), "hour": np.repeat(cal_[:, 0], nz), "dow": np.repeat(cal_[:, 1], nz),
        "doy": np.repeat(cal_[:, 2], nz), "hol": np.repeat(cal_[:, 3], nz),
        "lag168": sh(168).ravel(), "lag336": sh(336).ravel(), "lag_d2": sh(48).ravel(),
        "last_known": lkv.ravel(), "mean4w": mean28.ravel(),
    }
    return pd.DataFrame(out), A.ravel()


XZ, yz = zfeat(Z)
tz = np.repeat(zi.values, len(zones))
ztr = (tz >= np.datetime64("2024-01-01")) & (tz <= np.datetime64("2024-12-31T23:00"))
zte = (tz >= np.datetime64("2025-01-01"))
XZ["zone"] = XZ["zone"].astype("category")
print(f"  zone rows: train 2024 {int(ztr.sum()):,}, test 2025 {int(zte.sum()):,}; features built in {time.time()-t0:.0f} s")
zp = dict(n_estimators=300, learning_rate=0.1, num_leaves=127, min_child_samples=100, subsample=0.5, subsample_freq=1,
          colsample_bytree=0.9, random_state=0, verbose=-1)
zone_mean = Z.loc["2024"].mean()
sparse = zone_mean.index[zone_mean < 5]
sp_mask = np.isin(XZ.zone.cat.codes.values if hasattr(XZ.zone, "cat") else XZ.zone.values,
                  [list(zones).index(z) for z in sparse])
res = {}
for obj in ["regression", "poisson", "tweedie"]:
    t1 = time.time()
    kw = {"objective": obj}
    if obj == "tweedie":
        kw["tweedie_variance_power"] = 1.2
    m = lgb.LGBMRegressor(**zp, **kw).fit(XZ[ztr], yz[ztr])
    p = m.predict(XZ[zte])
    a = yz[zte]
    city_p = pd.Series(p).groupby(np.arange(len(p)) // len(zones)).sum().values
    city_a = pd.Series(a).groupby(np.arange(len(a)) // len(zones)).sum().values
    neg = float((p < 0).mean())
    res[obj] = p
    s_ = sp_mask[zte]
    print(f"  global {obj:10s}: zone MAE {np.mean(np.abs(a-p)):.2f}, sparse-zone MAE {np.mean(np.abs(a[s_]-p[s_])):.3f}, "
          f"negative forecasts {100*neg:.1f}%, summed-to-city MAE {np.mean(np.abs(city_a-city_p)):,.0f} ({time.time()-t1:.0f} s)")
print(f"  zones with mean < 5 rides/h in 2024: {len(sparse)}")
sn = XZ.lag168.values[zte]
print(f"  seasonal naive by zone: zone MAE {np.nanmean(np.abs(yz[zte]-sn)):.2f}")

# local models for 20 zones spread across volume, against the global model on the same zones
rank = zone_mean.sort_values(ascending=False)
pick = rank.index[np.linspace(0, len(rank) - 1, 20).astype(int)]
codes = XZ.zone.cat.codes.values
g_err, l_err, rows6 = [], [], []
pg = res["poisson"]
zte_idx = np.where(zte)[0]
code_te = codes[zte]
t1 = time.time()
for z in pick:
    c = list(zones).index(z)
    mtr = ztr & (codes == c)
    mte_local = zte & (codes == c)
    ml = lgb.LGBMRegressor(**{**zp, "num_leaves": 31, "min_child_samples": 20}, objective="poisson").fit(
        XZ[mtr].drop(columns="zone"), yz[mtr])
    pl = ml.predict(XZ[mte_local].drop(columns="zone"))
    a = yz[mte_local]
    gz = pg[code_te == c]
    rows6.append((z, zone_mean[z], np.mean(np.abs(a - gz)), np.mean(np.abs(a - pl))))
L = pd.DataFrame(rows6, columns=["zone", "mean2024", "global", "local"])
print(f"  20 zones, local Poisson models fitted in {time.time()-t1:.0f} s")
print(f"  global better in {int((L['global'] < L['local']).sum())} of 20 zones; mean MAE global {L['global'].mean():.2f} vs local {L['local'].mean():.2f}")
L["ratio"] = L["global"] / L["local"]
print(L.round(2).to_string(index=False))
zl = load_zones()
top = rank.index[0]
print(f"  busiest zone 2024: {zl.loc[top, 'Zone']} ({zl.loc[top, 'Borough']}), {zone_mean[top]:.0f} rides/h")

fig, ax = new_fig()
Lp = L[L.mean2024 >= 1]
ax.scatter(Lp.mean2024, Lp.ratio, color=BLUE, s=24, zorder=3)
ax.axhline(1, color=GREY, lw=1, ls=":")
ax.set_xscale("log")
ax.set_xlabel("Zone's mean rides per hour in 2024 (log scale)")
ax.set_ylabel("MAE global / MAE local")
ax.text(Lp.mean2024.min(), 1, " below 1: the global model wins", va="bottom", fontsize=9, color=GREY)
ax.set_ylim(0.85, 1.15)
ax.text(Lp.mean2024.min(), 1.13, f" not shown: zone 105, {L.mean2024.min():.2f} rides/h, ratio {L.ratio.iloc[-1]:.1f}", fontsize=8, color=GREY)
finish(fig, ax, "A model per zone edges out one model for all, by a little",
       "Poisson LightGBM, 2025 MAE by zone for 20 zones spread across volume",
       os.path.join(IMG, "ch06_fig_02.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch06")))
