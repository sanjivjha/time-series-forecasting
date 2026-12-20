"""Chapter 8. Foundation models in use

Chronos-3 Tiny, Mini and Small on 2 Jan - 31 Oct 2026, scored by hour and on holidays against a LightGBM refit
on 2022-25; context length; the calendar as a covariate and as hand-written text statements; combining with the
GBM; interval coverage. About 12 minutes on a laptop CPU, plus a one-time download of the models and, for the
text steering, of Qwen3-Embedding-0.6B (about 1.2 GB).
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import (LAST_KNOWN_HOUR, LGBM_PARAMS, city_hourly, coverage, in_period, issue_time_features,  # noqa: E402
                    load_weather, mae, mape, seasonal_naive, us_holidays)
from chronos import Chronos3Pipeline  # noqa: E402
from chronos.chronos3.text.translation import ForecastTexts, ItemTranslation, Statement  # noqa: E402
from chronos.chronos3.text._prompt import context_frame  # noqa: E402

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
y = city_hourly().rides.astype(float)
w = load_weather()
idx = y.index
hol = us_holidays()
days = pd.date_range("2026-01-02", "2026-10-31", freq="D")
pos = {t: i for i, t in enumerate(idx)}
ends = {D: pos[D - pd.Timedelta(days=1) + pd.Timedelta(hours=LAST_KNOWN_HOUR)] for D in days}
new = in_period(idx, (days[0], pd.Timestamp("2026-10-31 23:00")))
tgt = idx[new]
yt = y[tgt]
holm = np.array([d in hol for d in tgt.date])
hol_days = [D for D in days if D.date() in hol]
print("holidays in the window:", [(str(D.date()), hol.get(D.date())) for D in hol_days])

# LightGBM refit on 2022-25 (Chapter 6 features), the yardstick for 2026
F = issue_time_features(y, w)
trm = in_period(idx, (pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31 23:00")))
gbm = pd.Series(lgb.LGBMRegressor(**LGBM_PARAMS).fit(F[trm], y[trm]).predict(F[new]), index=tgt)
sn = seasonal_naive(y)[tgt]
print(f"hours {len(tgt):,}, mean {yt.mean():,.0f}")
print(f"  seasonal naive  MAE {mae(yt, sn):,.0f}  holidays {mae(yt[holm], sn[holm]):,.0f}")
print(f"  LightGBM        MAE {mae(yt, gbm):,.0f}  holidays {mae(yt[holm], gbm[holm]):,.0f}  other {mae(yt[~holm], gbm[~holm]):,.0f}")


def ctx_df(day_list, weeks, covariates=False):
    L = 24 * 7 * weeks
    parts, fut = [], []
    for D in day_list:
        e = ends[D]
        sl = idx[e - L + 1:e + 1]
        part = pd.DataFrame({"id": str(D.date()), "timestamp": sl, "target": y.values[e - L + 1:e + 1]})
        if covariates:
            part["holiday"] = [float(x in hol) for x in sl.date]
            part["temp_fc"] = w["temperature_2m_previous_day1"].reindex(sl).ffill().bfill().values
            fsl = idx[e + 1:e + 31]
            fut.append(pd.DataFrame({"id": str(D.date()), "timestamp": fsl, "holiday": [float(x in hol) for x in fsl.date],
                                     "temp_fc": w["temperature_2m_previous_day1"].reindex(fsl).ffill().bfill().values}))
        parts.append(part)
    return pd.concat(parts), (pd.concat(fut) if covariates else None)


def run(pipe, day_list, weeks=12, covariates=False, text=None, like_text=False):
    """cross_learning=False always: the items of one batch are other forecast days of the same series, and
    sharing across them would let a forecast read later days' contexts (a look-ahead leak). like_text=True also
    switches off the averaging tricks that the pipeline turns off whenever text is given, for a fair baseline."""
    df, fut = ctx_df(day_list, weeks, covariates)
    t0 = time.time()
    kw = dict(prediction_length=30, quantile_levels=[0.1, 0.5, 0.9], id_column="id", timestamp_column="timestamp",
              target="target", cross_learning=False)
    if like_text:
        kw.update(symmetric_averaging=False, context_upsampling=False, trend_differencing=False)
    pr = pipe.predict_df(df, fut, text=text, **kw) if (fut is not None or text is not None) else pipe.predict_df(df, **kw)
    secs = time.time() - t0
    pr["timestamp"] = pd.to_datetime(pr["timestamp"])
    pr = pr[pr.timestamp >= pd.to_datetime(pr["id"])].set_index("timestamp")
    return pr, secs


def score(pr, name, secs, hours=None):
    hours = tgt if hours is None else hours
    a = y[hours]
    p = pr["0.5"].reindex(hours)
    hm = np.array([d in hol for d in hours.date])
    cov = coverage(a.values, pr["0.1"].reindex(hours).values, pr["0.9"].reindex(hours).values)
    print(f"  {name:44s} MAE {mae(a, p):6,.0f}  holidays {mae(a[hm], p[hm]) if hm.any() else float('nan'):6,.0f}  "
          f"other {mae(a[~hm], p[~hm]) if (~hm).any() else float('nan'):6,.0f}  10-90% coverage {100*cov:5.1f}%  ({secs:.1f} s)")
    return p


print(f"\n== 8.1 Sizes, 12 weeks of context, {len(days)} forecasts, {torch.get_num_threads()} CPU threads, cross_learning=False ==")
pipes, preds, prs = {}, {}, {}
for size in ["tiny", "mini", "small"]:
    pipes[size] = Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{size}", device_map="cpu")
    n = sum(p.numel() for p in pipes[size].model.parameters())
    pr, secs = run(pipes[size], days)
    prs[size] = pr
    preds[size] = score(pr, f"Chronos-3 {size} ({n/1e6:.0f}M parameters counted)", secs)
small = preds["small"]
print(f"  MAPE: LightGBM {mape(yt, gbm):.1f}%, Chronos-3 small {mape(yt, small):.1f}%")

# ---------- 8.2 scoring by hour and by holiday
print("\n== 8.2 By hour and by holiday ==")
eh = pd.DataFrame({"LightGBM": (yt - gbm).abs(), "Chronos-3 Small": (yt - small).abs()}).groupby(tgt.hour).mean()
print("  MAE by hour (LightGBM / small):", {h: (int(eh.iloc[h, 0]), int(eh.iloc[h, 1])) for h in (0, 4, 8, 12, 17, 19, 22)})
print(f"  hours where Chronos-3 small beats LightGBM: {int((eh['Chronos-3 Small'] < eh['LightGBM']).sum())} of 24")
rows = []
for D in hol_days:
    hrs = y[D:D + pd.Timedelta(hours=23)].index
    rows.append((str(D.date()), hol.get(D.date()), y[hrs].sum(), gbm[hrs].sum(), small[hrs].sum(), sn[hrs].sum()))
Hd = pd.DataFrame(rows, columns=["date", "holiday", "actual", "lightgbm", "small", "last_week"])
for c in ["lightgbm", "small", "last_week"]:
    Hd[c + "_err%"] = 100 * (Hd[c] / Hd.actual - 1)
print(Hd[["date", "holiday", "actual", "lightgbm_err%", "small_err%", "last_week_err%"]].round(1).to_string(index=False))

fig, ax = new_fig()
ax.plot(eh.index, eh["LightGBM"], color=BLUE, marker="o", ms=3, label="LightGBM (refit on 2022-25)")
ax.plot(eh.index, eh["Chronos-3 Small"], color=ORANGE, marker="o", ms=3, label="Chronos-3 Small (zero-shot)")
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("Hour of day")
ax.set_ylabel("MAE, rides per hour")
ax.legend(fontsize=9)
finish(fig, ax, "Chronos-3 Small wins most hours of the day",
       "Day-ahead forecasts of hourly NYC rides, MAE by hour, 2 Jan - 31 Oct 2026",
       os.path.join(IMG, "ch08_fig_01.png"))

# ---------- context length (tiny)
print("\n== 8.1b Context length (Chronos-3 tiny) ==")
for wk in (4, 53):
    pr, secs = run(pipes["tiny"], days, weeks=wk)
    score(pr, f"tiny, {wk} weeks of context", secs)

# ---------- 8.3 calendar: covariates and text, on the holiday days
print(f"\n== 8.3 The calendar, on the {len(hol_days)} holiday days (Chronos-3 small) ==")
hol_hours = pd.DatetimeIndex(np.concatenate([y[D:D + pd.Timedelta(hours=23)].index for D in hol_days]))
print(f"  LightGBM on these days: MAE {mae(y[hol_hours], gbm[hol_hours]):,.0f}")
res83 = {}
pr, s_ = run(pipes["small"], hol_days)
res83["no calendar, 12 weeks"] = score(pr, "small, no calendar, 12 weeks", s_, hol_hours)
pr, s_ = run(pipes["small"], hol_days, weeks=53)
res83["no calendar, 53 weeks"] = score(pr, "small, no calendar, 53 weeks", s_, hol_hours)
pr, s_ = run(pipes["small"], hol_days, covariates=True)
res83["holiday + temperature covariates, 12 weeks"] = score(pr, "small, holiday + temp covariates, 12 weeks", s_, hol_hours)
pr, s_ = run(pipes["small"], hol_days, weeks=53, covariates=True)
res83["holiday + temperature covariates, 53 weeks"] = score(pr, "small, holiday + temp covariates, 53 weeks", s_, hol_hours)

# text: one hand-written statement per holiday, sized by the same holiday's effect a year earlier
daily = y.resample("D").sum()


def last_year_effect(D):
    name = hol.get(D.date())
    prev = [d for d, n in hol.items() if n == name and d.year == D.year - 1]
    if not prev:
        return None
    p = pd.Timestamp(prev[0])
    ref = np.median([daily[p - pd.Timedelta(days=7 * k)] for k in range(1, 5)])
    return daily[p] / ref - 1, p


items, texts_out = {}, []
for D in hol_days:
    eff = last_year_effect(D)
    if eff is None:
        continue
    frac, p = eff
    e = ends[D]
    ctxv = y.values[e - 2016 + 1:e + 1]
    fr = context_frame(ctxv)
    size = abs(frac) * ctxv.mean() / fr["recent"] * 100           # the prompt's SIZE rule: pct of the recent level
    sign = "negative" if frac < 0 else "positive"
    sentence = (f"a temporary {sign} level shift, occurring at 6 steps into the forecast window, returning to the "
                f"previous baseline 30 steps into the forecast window, with a height about {size:.0f}% of its recent level.")
    hint = fr["last"] + (-1 if frac < 0 else 1) * size / 100 * fr["recent"]
    st = Statement(sentence=sentence, type="level_shift", variate="target", episodes=((6, 29),), value_hints=(hint,))
    items[str(D.date())] = ItemTranslation(cutoff=idx[e], statements=(st,))
    texts_out.append((str(D.date()), hol.get(D.date()), round(100 * frac, 1), str(p.date()), sentence))
ft = ForecastTexts(freq="h", prediction_length=30, text_version=1, items=items)
os.makedirs(os.path.join(ROOT, "code", "out"), exist_ok=True)
ft.save(os.path.join(ROOT, "code", "out", "ch08_holiday_texts.json"))
for r in texts_out:
    print(f"  {r[0]} {r[1]}: a year earlier ({r[3]}) {r[2]:+.1f}% -> \"{r[4]}\"")
print(f"  statements for {len(items)} of {len(hol_days)} holidays (the others had no same-named holiday a year earlier)")
text_days = [D for D in hol_days if str(D.date()) in items]
text_hours = pd.DatetimeIndex(np.concatenate([y[D:D + pd.Timedelta(hours=23)].index for D in text_days]))
pr_nt, s_ = run(pipes["small"], text_days, like_text=True)
p_nt = score(pr_nt, "small, no text (same days, same settings as with text)", s_, text_hours)
try:
    pr_t, s_ = run(pipes["small"], text_days, text=ft)
    p_t = score(pr_t, "small, with one text statement per holiday", s_, text_hours)
    # the same statements without their level hints, to separate the hint from the statement itself
    ft_nh = ForecastTexts(freq="h", prediction_length=30, text_version=1,
                          items={k: ItemTranslation(cutoff=v.cutoff, statements=tuple(
                              Statement(sentence=st.sentence, type=st.type, variate=st.variate, episodes=st.episodes)
                              for st in v.statements)) for k, v in items.items()})
    pr_nh, s_ = run(pipes["small"], text_days, text=ft_nh)
    p_nh = score(pr_nh, "small, same statements without level hints", s_, text_hours)
    for D in text_days:
        hrs = y[D:D + pd.Timedelta(hours=23)].index
        print(f"    {D.date()} hint {items[str(D.date())].statements[0].value_hints[0]:,.0f}/h; day mean actual {y[hrs].mean():,.0f}; "
              f"no text {p_nt[hrs].sum():,.0f}, text {p_t[hrs].sum():,.0f}, text without hint {p_nh[hrs].sum():,.0f}")
    res83["text statement, 12 weeks"] = p_t
    print(f"  LightGBM on the same days: MAE {mae(y[text_hours], gbm[text_hours]):,.0f}")
    for D in text_days:
        hrs = y[D:D + pd.Timedelta(hours=23)].index
        print(f"    {D.date()} {hol.get(D.date())[:24]:24s} actual {y[hrs].sum():>9,.0f}  no text {p_nt[hrs].sum():>9,.0f}  "
              f"text {p_t[hrs].sum():>9,.0f}  LightGBM {gbm[hrs].sum():>9,.0f}")
    # statements only where last year's effect was at least 5%: a near-zero statement is not neutral
    big = {k: v for k, v in items.items() if abs([r for r in texts_out if r[0] == k][0][2]) >= 5}
    ft_big = ForecastTexts(freq="h", prediction_length=30, text_version=1, items=big)
    pr_b, s_ = run(pipes["small"], text_days, text=ft_big)
    p_b = score(pr_b, f"small, text only where last year's effect >= 5% ({len(big)} days)", s_, text_hours)
    big_hours = pd.DatetimeIndex(np.concatenate([y[pd.Timestamp(k):pd.Timestamp(k) + pd.Timedelta(hours=23)].index for k in big]))
    print(f"  on those {len(big)} days: no text {mae(y[big_hours], p_nt[big_hours]):,.0f}, text {mae(y[big_hours], p_t[big_hours]):,.0f}, "
          f"LightGBM {mae(y[big_hours], gbm[big_hours]):,.0f}")
except Exception as ex:  # the text encoder needs its embedding model; report and go on
    print(f"  text steering failed: {type(ex).__name__}: {str(ex)[:200]}")
    p_t = None

fig, ax = new_fig()
labels, vals, cols = ["LightGBM"], [mae(y[hol_hours], gbm[hol_hours])], [BLUE]
for k, c in [("no calendar, 12 weeks", ORANGE), ("no calendar, 53 weeks", ORANGE),
             ("holiday + temperature covariates, 12 weeks", GREEN), ("holiday + temperature covariates, 53 weeks", GREEN)]:
    labels.append(k.replace("holiday + temperature covariates", "covariates").replace(", ", "\n"))
    vals.append(mae(y[hol_hours], res83[k]))
    cols.append(c)
ax.bar(range(len(vals)), vals, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(vals)), labels, fontsize=8)
ax.set_ylabel("MAE on holiday days, rides per hour")
ax.grid(axis="x", visible=False)
finish(fig, ax, "Covariates help only with a year of context; LightGBM still leads",
       "Chronos-3 Small on the 2026 holidays to 31 Oct, against LightGBM",
       os.path.join(IMG, "ch08_fig_02.png"))

# ---------- 8.4 combining; 8.5 intervals
print("\n== 8.4 Combining ==")
avg = (gbm + small) / 2
print(f"  average of LightGBM and small: MAE {mae(yt, avg):,.0f}  holidays {mae(yt[holm], avg[holm]):,.0f}  other {mae(yt[~holm], avg[~holm]):,.0f}")
switch = pd.Series(np.where(holm, gbm, avg), index=tgt)
print(f"  LightGBM on holidays, average otherwise: MAE {mae(yt, switch):,.0f}")
for wgt in (0.25, 0.5, 0.75):
    print(f"    weight {wgt} on small: MAE {mae(yt, wgt*small + (1-wgt)*gbm):,.0f}")
print("\n== 8.5 Intervals ==")
prs_small = prs["small"]
lo, hi = prs_small["0.1"].reindex(tgt), prs_small["0.9"].reindex(tgt)
inside = (yt >= lo) & (yt <= hi)
print(f"  small 10-90%: coverage {100*inside.mean():.1f}%; below {100*(yt<lo).mean():.1f}%, above {100*(yt>hi).mean():.1f}%; "
      f"mean width {(hi-lo).mean():,.0f} rides/h")
print(f"  coverage on holidays {100*inside[holm].mean():.1f}%, other days {100*inside[~holm].mean():.1f}%")
cov_m = inside.groupby(tgt.month).mean()
print("  coverage by month (Jan-Oct):", ", ".join(f"{100*v:.1f}%" for v in cov_m.values))
fig, ax = new_fig()
ax.bar(cov_m.index, cov_m.values * 100, color=ORANGE)
ax.axhline(80, color=GREY, ls=":", lw=1, label="nominal 80%")
ax.legend(loc="upper right", fontsize=9)
ax.set_xticks(range(1, 11), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O"])
ax.set_ylabel("Share of hours inside the 10-90% band, %")
ax.set_ylim(0, 112)
ax.set_yticks(range(0, 101, 20))
ax.grid(axis="x", visible=False)
finish(fig, ax, "Chronos-3 Small's 80% band runs a little wide, month by month",
       "Chronos-3 Small, zero-shot, hourly NYC rides, coverage by month, 2026",
       os.path.join(IMG, "ch08_fig_03.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch08")))
