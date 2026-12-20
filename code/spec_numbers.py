"""Recompute every number quoted in the book's plan (research_notes/SPEC.md in the manuscript repo).

    python code/spec_numbers.py          # about 30 s on a laptop CPU
    python code/spec_numbers.py --fm     # adds the Chronos-3 runs of Chapter 8 (about 3 minutes on CPU)

Output goes to the screen and to code/out/spec_numbers_output.txt. Chapter scripts recompute the
numbers they print; this script is the cross-check for the plan.
"""
import argparse
import io
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (CONGESTION_PRICING, LAST_KNOWN_HOUR, LGBM_PARAMS, NEWEST, OUT, TEST, TRAIN, city_hourly, coverage,
                    in_period, issue_time_features, load_weather, load_zone_hourly, load_zones, mae,
                    mape, mase, mase_scale, mean_of_weeks, seasonal_naive, us_holidays)

buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    buf.write(s + "\n")


def fit_predict(y, F, train_mask, pred_mask):
    m = lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[train_mask], y[train_mask])
    return pd.Series(m.predict(F[pred_mask]), index=y.index[pred_mask])


def main(run_fm: bool):
    zh = load_zone_hourly()
    city = city_hourly(zh)
    y, T, A = city.rides.astype(float), city.taxi.astype(float), city.app.astype(float)
    w = load_weather()
    idx = y.index
    hol = us_holidays()

    say("== 1. Totals and the taxi/app mix ==")
    yr = city.groupby(idx.year)[["taxi", "app"]].sum() / 1e6
    yr["app_share"] = yr.app / (yr.app + yr.taxi)
    say(yr.round(3).to_string())

    def jan_oct(s, year):
        return s[(idx.year == year) & (idx.month <= 10)].sum()

    for name, s in [("taxi", T), ("app", A), ("total", y)]:
        say(f"{name}: Jan-Oct 2025 vs 2024 {100 * (jan_oct(s, 2025) / jan_oct(s, 2024) - 1):+.1f}%,"
            f" Jan-Oct 2026 vs 2025 {100 * (jan_oct(s, 2026) / jan_oct(s, 2025) - 1):+.1f}%")
    mon = city.resample("MS")[["taxi", "app"]].sum()
    say(f"COVID: taxi trips {mon.loc['2019-02-01', 'taxi']:,} (Feb 2019) -> {mon.loc['2020-04-01', 'taxi']:,} (Apr 2020);"
        f" app trips {mon.loc['2020-02-01', 'app']:,} (Feb 2020) -> {mon.loc['2020-04-01', 'app']:,} (Apr 2020)")
    say(f"congestion pricing start: {CONGESTION_PRICING.date()}")

    say("\n== 2. 2025 yardsticks: all rides, issued 18:00 the day before ==")
    te = in_period(idx, TEST)
    tr = in_period(idx, TRAIN)
    scale = mase_scale(y)
    say(f"2025 rides: {y[te].sum() / 1e6:.1f}M, mean {y[te].mean():,.0f}/h, peak {y[te].max():,.0f},"
        f" low {y[te].min():,.0f}; MASE scale (2022-24) {scale:,.0f}")
    clock = [pd.Timestamp("2025-03-09 02:00"), pd.Timestamp("2025-11-02 01:00")]  # missing and doubled hours
    c = y[te].drop(clock)
    say(f"  raw peak and low are clock-change artifacts; without those two hours: peak {c.max():,.0f}"
        f" ({c.idxmax():%d %b %H:%M}), low {c.min():,.0f} ({c.idxmin():%d %b %H:%M})")
    F = issue_time_features(y, w)
    t0 = time.time()
    p = fit_predict(y, F, tr, te)
    fit_s = time.time() - t0
    rows = {"same hour yesterday (leak after 17:00)": y.shift(24)[te],
            "seasonal naive (same hour last week)": seasonal_naive(y)[te],
            "mean of last 4 weeks": mean_of_weeks(y)[te],
            "LightGBM first pass": p}
    for k, f in rows.items():
        say(f"  {k:40s} MAE {mae(y[te], f):7,.0f}  MAPE {mape(y[te], f):5.1f}%  MASE {mase(y[te], f, scale):.2f}")
    say(f"  LightGBM fit time {fit_s:.1f} s; bias (actual - forecast) {float((y[te] - p).mean()):+.0f}")
    ishol = np.array([d in hol for d in idx[te].date])
    e = (y[te] - p).abs()
    say(f"  LightGBM MAE on holidays {e[ishol].mean():,.0f}, other days {e[~ishol].mean():,.0f}")
    F_leak = issue_time_features(y, w, actual_weather=True)
    F_leak["lag24"] = y.shift(24)
    say(f"  leaky model (yesterday's same hour + actual weather) MAE {mae(y[te], fit_predict(y, F_leak, tr, te)):,.0f}")
    m = w.dropna(subset=["temperature_2m_previous_day1"])
    say(f"  day-ahead temperature forecast MAE {float((m.temperature_2m - m.temperature_2m_previous_day1).abs().mean()):.2f} C"
        f" over {len(m):,} hours (2022-)")

    new = (idx >= pd.Timestamp("2026-01-02")) & (idx <= NEWEST[1])
    tr6 = (idx >= TRAIN[0]) & (idx <= TEST[1])
    p6 = fit_predict(y, F, tr6, new)
    hol6 = np.array([d in hol for d in idx[new].date])
    preds = {"seasonal naive": seasonal_naive(y)[new], "LightGBM": p6}

    say("\n== 3. Taxi-only model through congestion pricing (2025) ==")
    FT = issue_time_features(T, w)
    pt = fit_predict(T, FT, tr, te)
    say(f"  taxi 2025: LightGBM MAE {mae(T[te], pt):,.0f}, bias {float((T[te] - pt).mean()):+.0f}/h;"
        f" seasonal naive MAE {mae(T[te], seasonal_naive(T)[te]):,.0f}")
    say("  monthly bias:", (T[te] - pt).groupby(idx[te].month).mean().round(0).astype(int).tolist())

    say("\n== 4. Zones, boroughs, sparse series (2025) ==")
    z25 = zh[(zh.hour_local >= TEST[0]) & (zh.hour_local <= TEST[1])]
    tz = z25[z25.taxi > 0]
    nzt = tz.zone.nunique()
    cnt = tz.groupby("zone").size()
    say(f"  taxi: zones with a pickup {nzt}; zone-hours with none {1 - len(tz) / (nzt * 8760):.3f};"
        f" zones empty >50% of hours {int(((1 - cnt / 8760) > 0.5).sum())}, >90% {int(((1 - cnt / 8760) > 0.9).sum())}")
    rz = z25[(z25.taxi + z25.app) > 0]
    nz = rz.zone.nunique()
    say(f"  all rides: zones {nz}; zone-hours with none {1 - len(rz) / (nz * 8760):.3f}")
    zones = load_zones()
    tot = z25.assign(r=z25.taxi + z25.app).groupby("zone").r.sum()
    b = tot.groupby(zones.Borough.reindex(tot.index)).sum()
    say("  borough shares:", (b / b.sum()).round(3).to_dict())
    say(f"  busiest zone: {zones.Zone.get(tot.idxmax())}, {tot.max() / 8760:,.0f} rides/h")

    say("\n== 5. Holidays, events, clock changes ==")
    d = y.resample("D").sum()
    for lab, dt in [("Thanksgiving 2025", "2025-11-27"), ("Christmas 2025", "2025-12-25"),
                    ("New Year's Eve 2025", "2025-12-31"), ("Marathon Sunday 2025", "2025-11-02")]:
        say(f"  {lab}: {d[dt]:,.0f} rides vs {d[pd.Timestamp(dt) - pd.Timedelta(days=7)]:,.0f} a week earlier")
    say("  9 Mar 2025 01:00-04:00 rides:", y["2025-03-09 01:00":"2025-03-09 04:00"].astype(int).tolist(),
        "(02:00 does not exist in local time)")
    say("  2 Nov 2025 00:00-03:00 rides:", y["2025-11-02 00:00":"2025-11-02 03:00"].astype(int).tolist(),
        "(01:00 happens twice)")

    say("\n== 6. Newest period: 2 Jan - 31 Oct 2026, LightGBM refit on 2022-2025; Chronos-3 zero-shot with --fm ==")
    if run_fm:
        import torch
        from chronos import Chronos3Pipeline
        days = pd.date_range("2026-01-02", "2026-10-31", freq="D")
        ctx_len = 24 * 7 * 12
        ctx = pd.concat([pd.DataFrame({"id": str(dd.date()), "timestamp": c.index, "target": c.values})
                         for dd in days
                         for c in [y[:dd - pd.Timedelta(days=1) + pd.Timedelta(hours=LAST_KNOWN_HOUR)].iloc[-ctx_len:]]])
        for name in ["amazon/chronos-3-tiny", "amazon/chronos-3-small"]:
            pipe = Chronos3Pipeline.from_pretrained(name, device_map="cpu")
            t0 = time.time()
            pr = pipe.predict_df(ctx, prediction_length=30, quantile_levels=[0.1, 0.5, 0.9],
                                 id_column="id", timestamp_column="timestamp", target="target")
            secs = time.time() - t0
            pr["timestamp"] = pd.to_datetime(pr["timestamp"])
            pr = pr[pr.timestamp >= pd.to_datetime(pr["id"])].set_index("timestamp")
            k = name.split("/")[1]
            preds[k] = pr["0.5"].reindex(idx[new])
            say(f"  {k}: {len(pr):,} hours forecast in {secs:.1f} s on CPU ({torch.get_num_threads()} threads);"
                f" 10-90% band covers {100 * coverage(y[new].values, pr['0.1'].reindex(idx[new]).values, pr['0.9'].reindex(idx[new]).values):.1f}%")
        preds["average of LightGBM and chronos-3-small"] = (preds["LightGBM"] + preds["chronos-3-small"]) / 2

    say(f"  hours {int(new.sum()):,}, mean rides/h {y[new].mean():,.0f}")
    for k, f in preds.items():
        e = (y[new] - f).abs()
        say(f"  {k:40s} MAE {e.mean():6,.0f}  holidays {e[hol6].mean():6,.0f}  other {e[~hol6].mean():6,.0f}"
            f"  MAPE {mape(y[new], f):5.1f}%")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spec_numbers_output.txt").write_text(buf.getvalue())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", action="store_true", help="also run Chronos-3 tiny and small (CPU, ~3 min)")
    main(ap.parse_args().fm)
