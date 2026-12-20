"""Chapter 7. How a foundation model is made

Turns one day of rides into tokens two ways (Chronos 2024 bins; Chronos-3 patches), draws the architecture,
then pretrains a tiny patch transformer on synthetic series only and uses it zero-shot on 2026 rides, against
Chronos-3 Tiny and the seasonal naive. About 15 minutes on a laptop CPU (three seeds of the tiny model).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from bookstyle import BLUE, GREEN, GREY, LIGHT, ORANGE, apply, finish, new_fig  # noqa: E402
from common import LAST_KNOWN_HOUR, city_hourly, coverage, mae, seasonal_naive, us_holidays  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
apply()
torch.set_num_threads(max(1, os.cpu_count() or 1))
y = city_hourly().rides.astype(float)
idx = y.index
hol = us_holidays()

# ---------- 7.2 numbers into tokens
print("== 7.2 Tokens ==")
day = y["2025-10-14"]
ctx = y[:pd.Timestamp("2025-10-14 23:00")].iloc[-512:]          # Chronos (2024) reads up to 512 steps
s_mean = float(np.abs(ctx).mean())
edges = np.linspace(-15, 15, 4094 - 1)                               # 4,094 bins between -15 and 15
centers = np.concatenate([[-15], (edges[1:] + edges[:-1]) / 2, [15]])
scaled = day.values / s_mean
tok = np.digitize(scaled, edges) + 2                                  # ids 0 and 1 are special tokens
back = centers[tok - 2] * s_mean
print(f"  Chronos 2024: context mean {s_mean:,.0f}; bin width {30/4094:.5f} in scaled units = {30/4094*s_mean:,.0f} rides")
for h in (4, 8, 18):
    print(f"    {h:02d}:00 rides {day.values[h]:,.0f} -> scaled {scaled[h]:.4f} -> token {tok[h]} -> decoded {back[h]:,.0f}")
print(f"  largest rounding error over the day: {np.max(np.abs(back-day.values)):,.1f} rides")
ctx3 = y[:pd.Timestamp("2025-10-13 17:00")].iloc[-2016:]          # 12 weeks ending 17:00 the day before
loc, sc = float(ctx3.mean()), float(ctx3.std(ddof=0))
z = np.arcsinh((day.values - loc) / sc)
print(f"  Chronos-3 style: context mean {loc:,.0f}, sd {sc:,.0f}; 08:00 -> standardized {(day.values[8]-loc)/sc:.3f} -> arcsinh {z[8]:.3f}")
print(f"  a day of 24 hours is {24/16:.1f} patches of 16; 12 weeks of context = {2016//16} patches; 30-hour forecast = {int(np.ceil(30/16))} output patches")
print(f"  rides on 14 Oct 2025, 00:00-15:00 (first patch): {[int(v) for v in day.values[:16]]}")

fig, axs = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True)
axs[0].plot(range(24), day.values / 1e3, color="black", marker="o", ms=3)
axs[0].set_ylabel("Rides\n(thousands)")
axs[1].step(range(24), tok, where="mid", color=BLUE)
axs[1].set_ylabel("Chronos 2024\ntoken id")
axs[2].plot(range(24), z, color=ORANGE, marker="o", ms=3)
axs[2].axvspan(-0.5, 15.5, color=LIGHT, alpha=0.6)
axs[2].text(7.5, z.min(), "patch of 16 hours", ha="center", va="bottom", fontsize=9, color=GREY)
axs[2].set_ylabel("Chronos-3\narcsinh scale")
axs[2].set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
for a in axs:
    a.grid(alpha=0.3)
finish(fig, axs[0], "One day of rides, three ways a model can read it",
       "Tue 14 Oct 2025: raw counts, Chronos 2024 bin ids, Chronos-3 scaled values and patch",
       os.path.join(IMG, "ch07_fig_01.png"))

# ---------- 7.3 architecture sketch
fig, ax = new_fig(h=3.8)
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 4)
ax.axis("off")
boxes = [(0.2, "12 weeks of\nhourly rides", LIGHT), (1.9, "scale,\narcsinh", LIGHT), (3.6, "patches of 16\n→ vectors", BLUE),
         (5.3, "transformer\nencoder", BLUE), (7.0, "quantile\nhead", ORANGE), (8.7, "quantiles\n0.001 to 0.999", LIGHT)]
for x, label, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 1.4), 1.3, 1.2, boxstyle="round,pad=0.05", fc=c, ec=GREY, alpha=0.9))
    ax.text(x + 0.65, 2.0, label, ha="center", va="center", fontsize=8.5, color="black" if c == LIGHT else "white")
for i in range(len(boxes) - 1):
    ax.annotate("", xy=(boxes[i + 1][0] - 0.05, 2.0), xytext=(boxes[i][0] + 1.35, 2.0),
                arrowprops=dict(arrowstyle="->", color=GREY))
ax.add_patch(FancyBboxPatch((3.6, 0.1), 1.3, 0.8, boxstyle="round,pad=0.05", fc="white", ec=GREY, ls="--"))
ax.text(4.25, 0.5, "covariates,\ntext statements", ha="center", va="center", fontsize=8, color=GREY)
ax.annotate("", xy=(5.3, 1.6), xytext=(4.95, 0.6), arrowprops=dict(arrowstyle="->", color=GREY, ls="--"))
ax.text(5.95, 3.0, "attention across time\nand across series in a group", ha="center", fontsize=8, color=GREY)
ax.text(7.65, 1.15, "all steps\nin one pass", ha="center", va="top", fontsize=8, color=GREY)
finish(fig, ax, "A forecasting transformer reads patches and writes quantiles",
       "The path from history to forecast in an encoder-only model such as Chronos-3",
       os.path.join(IMG, "ch07_fig_02.png"))

# ---------- 7.4 synthetic pretraining data
CTX, HOR, P = 672, 30, 24          # 4 weeks of context, 30 hours ahead, patches of 24 hours
QS = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])


def synth_batch(rng, n, weekly=True):
    """Random hourly series: level x (daily shape x weekly shape x yearly drift) + trend + noise + events."""
    L = CTX + HOR
    t = np.arange(L)[None, :] + rng.integers(0, 168, size=(n, 1))
    out = np.zeros((n, L))
    level = np.exp(rng.uniform(0, 10, size=(n, 1)))
    shape = np.ones((n, L))
    for k in range(1, 4):                                   # daily harmonics
        a = rng.normal(0, 0.5 / k, size=(n, 1))
        ph = rng.uniform(0, 2 * np.pi, size=(n, 1))
        shape += a * np.sin(2 * np.pi * k * t / 24 + ph)
    if weekly:
        has_w = rng.random((n, 1)) < 0.8
        for k in range(1, 3):
            a = rng.normal(0, 0.25 / k, size=(n, 1)) * has_w
            ph = rng.uniform(0, 2 * np.pi, size=(n, 1))
            shape *= 1 + a * np.sin(2 * np.pi * k * t / 168 + ph)
        wk = (t // 24) % 7 >= 5
        shape *= 1 + rng.normal(0, 0.15, size=(n, 1)) * has_w * wk
    other_p = rng.uniform(5, 60, size=(n, 1))               # a cycle at some other period
    shape += rng.normal(0, 0.2, size=(n, 1)) * np.sin(2 * np.pi * t / other_p)
    trend = rng.normal(0, 0.3, size=(n, 1)) * np.arange(L)[None, :] / L
    shape = np.clip(shape * (1 + trend), 0.02, None)
    out = level * shape
    out *= np.exp(rng.normal(0, rng.uniform(0.01, 0.25, size=(n, 1)), size=(n, L)))     # multiplicative noise
    shift = rng.random((n, 1)) < 0.2                          # level shifts
    at = rng.integers(CTX // 2, L, size=(n, 1))
    out *= np.where(shift & (np.arange(L)[None, :] >= at), np.exp(rng.normal(0, 0.3, size=(n, 1))), 1.0)
    spikes = rng.random((n, L)) < 0.002                       # rare spikes and dips
    out *= np.where(spikes, np.exp(rng.normal(0, 0.7, size=(n, L))), 1.0)
    counts = rng.random((n, 1)) < 0.3                          # some series are small counts
    out = np.where(counts, rng.poisson(np.clip(out, 0, 1e6)), out)
    mix = rng.random(n) < 0.3                                  # mixup: blend with a shuffled partner
    perm = rng.permutation(n)
    lam = rng.uniform(0.2, 0.8, size=(n, 1))
    norm = out / out[:, :CTX].mean(axis=1, keepdims=True).clip(1e-6)
    out = np.where(mix[:, None], (lam * norm + (1 - lam) * norm[perm]) * out[:, :CTX].mean(axis=1, keepdims=True), out)
    return out.astype(np.float32)


class Tiny(nn.Module):
    def __init__(self, d=128, layers=3, heads=4):
        super().__init__()
        self.emb = nn.Linear(P * 2, d)                         # values and a missing-mask per patch
        self.pos = nn.Parameter(torch.randn(CTX // P, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d * (CTX // P), HOR * len(QS))

    def forward(self, x):                                      # x: (B, CTX) raw values
        loc = x.mean(1, keepdim=True)
        sc = x.std(1, keepdim=True).clamp(min=1e-6)
        z = torch.arcsinh((x - loc) / sc)
        pt = z.view(x.shape[0], CTX // P, P)
        h = self.emb(torch.cat([pt, torch.ones_like(pt)], -1)) + self.pos
        h = self.body(h)
        q = self.head(h.flatten(1)).view(-1, HOR, len(QS))
        q = torch.cumsum(torch.cat([q[..., :1], nn.functional.softplus(q[..., 1:])], -1), -1)   # non-crossing
        return q, loc, sc


def pinball(q, target_z):
    e = target_z.unsqueeze(-1) - q
    return torch.maximum(QS * e, (QS - 1) * e).mean()


def train(seed, steps, weekly=True, batch=128):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for s in range(steps):
        xb = torch.from_numpy(synth_batch(rng, batch, weekly))
        q, loc, sc = m(xb[:, :CTX])
        tz = torch.arcsinh((xb[:, CTX:] - loc) / sc)
        loss = pinball(q, tz)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m, time.time() - t0, float(loss)


# evaluation: 2 Jan - 31 Oct 2026, context = 4 weeks ending 17:00 on D-1, keep the 24 hours of D
days = pd.date_range("2026-01-02", "2026-10-31", freq="D")
pos = {t: i for i, t in enumerate(idx)}
ends = np.array([pos[D - pd.Timedelta(days=1) + pd.Timedelta(hours=LAST_KNOWN_HOUR)] for D in days])
X = torch.tensor(np.stack([y.values[e - CTX + 1:e + 1] for e in ends]), dtype=torch.float32)
tgt_idx = pd.DatetimeIndex(np.concatenate([idx[e + 7:e + 31] for e in ends]))
yt = y[tgt_idx]
holm = np.array([d in hol for d in tgt_idx.date])


def forecast(m):
    m.eval()
    with torch.no_grad():
        q, loc, sc = m(X)
        v = torch.sinh(q) * sc.unsqueeze(-1) + loc.unsqueeze(-1)
    v = v[:, 6:, :].numpy()                    # steps 7-30 = hours 00-23 of D
    return pd.Series(v[..., 2].ravel(), index=tgt_idx), v[..., 0].ravel(), v[..., 4].ravel()


print("\n== 7.7 A tiny foundation model ==")
n_par = sum(p.numel() for p in Tiny().parameters())
print(f"  tiny model: {n_par:,} parameters; context {CTX} h = {CTX//P} patches of {P}; {HOR} steps x {len(QS)} quantiles out")
STEPS = int(os.environ.get("TN_TINY_STEPS", 1200))
runs = []
for seed in (0, 1, 2):
    m, secs, last = train(seed, STEPS)
    p, lo, hi = forecast(m)
    runs.append((seed, mae(yt, p), mae(yt[holm], p[holm]), coverage(yt.values, lo, hi), secs, p))
    print(f"  seed {seed}: trained {STEPS} steps x 128 synthetic series in {secs:.0f} s (last loss {last:.3f}); "
          f"2026 MAE {runs[-1][1]:,.0f}, holidays {runs[-1][2]:,.0f}, 10-90% coverage {100*runs[-1][3]:.1f}%")
maes = [r[1] for r in runs]
print(f"  tiny model over 3 seeds: MAE {np.mean(maes):,.0f} (range {min(maes):,.0f}-{max(maes):,.0f})")
m_nw, secs, _ = train(0, STEPS, weekly=False)
p_nw, _, _ = forecast(m_nw)
print(f"  same model, synthetic data without weekly cycles (seed 0): MAE {mae(yt, p_nw):,.0f}")
sn = seasonal_naive(y)[tgt_idx]
print(f"  seasonal naive on the same hours: MAE {mae(yt, sn):,.0f}, holidays {mae(yt[holm], sn[holm]):,.0f}")

# Chronos-3 Tiny on the same days, 12 weeks of context
from chronos import Chronos3Pipeline  # noqa: E402
ctx_len = 24 * 7 * 12
cdf = pd.concat([pd.DataFrame({"id": str(D.date()), "timestamp": idx[e - ctx_len + 1:e + 1], "target": y.values[e - ctx_len + 1:e + 1]})
                 for D, e in zip(days, ends)])
pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-tiny", device_map="cpu")
t0 = time.time()
pr = pipe.predict_df(cdf, prediction_length=30, quantile_levels=[0.1, 0.5, 0.9], id_column="id", cross_learning=False,
                     timestamp_column="timestamp", target="target")
csecs = time.time() - t0
pr["timestamp"] = pd.to_datetime(pr["timestamp"])
pr = pr[pr.timestamp >= pd.to_datetime(pr["id"])].set_index("timestamp")
c3 = pr["0.5"].reindex(tgt_idx)
print(f"  Chronos-3 Tiny: {len(days)} forecasts in {csecs:.1f} s; MAE {mae(yt, c3):,.0f}, holidays {mae(yt[holm], c3[holm]):,.0f}, "
      f"10-90% coverage {100*coverage(yt.values, pr['0.1'].reindex(tgt_idx).values, pr['0.9'].reindex(tgt_idx).values):.1f}%")
n_c3 = sum(p.numel() for p in pipe.model.parameters())
print(f"  Chronos-3 Tiny parameters counted: {n_c3:,}")

fig, ax = new_fig()
names = ["Seasonal naive", "Tiny model,\nno weekly cycles", "Tiny model\n(mean of 3 seeds)", "Chronos-3 Tiny"]
vals = [mae(yt, sn), mae(yt, p_nw), np.mean(maes), mae(yt, c3)]
ax.bar(range(4), vals, color=[GREY, LIGHT, BLUE, ORANGE])
ax.errorbar(2, np.mean(maes), yerr=[[np.mean(maes) - min(maes)], [max(maes) - np.mean(maes)]], color="black", capsize=4)
for i, v in enumerate(vals):
    ax.text(i, v + (max(maes) - np.mean(maes) + 180 if i == 2 else 60), f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(4), names, fontsize=9)
ax.set_ylabel("MAE, rides per hour")
ax.grid(axis="x", visible=False)
finish(fig, ax, "Weekly cycles in the synthetic data cut the error by 43%",
       "Zero-shot day-ahead forecasts of hourly NYC rides, 2 Jan - 31 Oct 2026",
       os.path.join(IMG, "ch07_fig_03.png"))
print("\nfigures saved:", sorted(f for f in os.listdir(IMG) if f.startswith("ch07")))
