#!/usr/bin/env python3
"""Time-binned speed analysis for the DeepLabCut open-field clip (NP5102 Part I.2).
Input: coordinates CSV with snout/tailbase x, y, likelihood per frame.
Speed = distance moved by the snout-tailbase midpoint between adjacent valid frames x fps."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

CSV = "mouse_tracking_coordinates_and_speed.csv"
FPS, PCUT, JUMP, BIN_S, SEED = 30.0, 0.4, 500.0, 10.0, 1
df = pd.read_csv(CSV)

def speed_series(df, pcut, jump=JUMP):
    ok = (df.snout_likelihood >= pcut) & (df.tailbase_likelihood >= pcut)
    mx = ((df.snout_x + df.tailbase_x) / 2).where(ok)
    my = ((df.snout_y + df.tailbase_y) / 2).where(ok)
    sp = np.hypot(mx.diff(), my.diff()) * FPS          # NaN if either frame invalid
    raw = sp.copy()
    sp[sp > jump] = np.nan
    return sp, raw, ok

sp, raw, ok = speed_series(df, PCUT)
df["speed"] = sp
t = df.time_s.to_numpy()

# ---- tracking quality
print("frames:", len(df), " duration (s): %.2f" % (len(df) / FPS))
for p in ["snout", "leftear", "rightear", "tailbase"]:
    print(f"{p}: % frames below {PCUT}: {100*(df[p+'_likelihood']<PCUT).mean():.2f}")
print(f"% frames with snout or tailbase below cutoff: {100*(~ok).mean():.2f}")
jumps = df[raw > JUMP][["frame", "time_s"]].assign(raw_speed=raw[raw > JUMP])
print("\nJumps removed (> %g px/s):\n" % JUMP, jumps.to_string(index=False))
print(f"max cleaned speed: {sp.max():.1f} px/s")

# ---- sensitivity to likelihood cutoff
print("\nSensitivity to likelihood cutoff (jump threshold fixed):")
for pc in [0.4, 0.6, 0.9]:
    s, r, o = speed_series(df, pc)
    print(f"  pcutoff {pc}: valid speed frames {s.notna().sum()}, mean {s.mean():.1f}, median {s.median():.1f} px/s")

# ---- body length (calibration-free unit)
bl = np.hypot(df.snout_x - df.tailbase_x, df.snout_y - df.tailbase_y)[ok]
print("\nmedian snout-tailbase length: %.1f px (IQR %.1f-%.1f)" % (bl.median(), bl.quantile(.25), bl.quantile(.75)))
print("mean speed in body lengths/s: %.2f ; median: %.2f" % (sp.mean() / bl.median(), sp.median() / bl.median()))
print("speed IQR: %.1f - %.1f px/s ; SD %.1f" % (sp.quantile(.25), sp.quantile(.75), sp.std()))
for th in [25, 50]:
    print(f"% of valid frames with speed > {th} px/s: {100*(sp[sp.notna()]>th).mean():.1f}")

# ---- 10-s bins
bins = np.arange(0, t.max() + BIN_S, BIN_S)
df["bin"] = np.digitize(t, bins) - 1
bt = df.groupby("bin").speed.agg(["mean", "sem", "count"])
bt["start_s"] = bins[bt.index]; bt["end_s"] = np.minimum(bins[bt.index] + BIN_S, t.max() + 1 / FPS)
print("\n10-s bin means:\n", bt.round(1).to_string())
lr = stats.linregress(bt.start_s + (bt.end_s - bt.start_s) / 2, bt["mean"])
rho, prho = stats.spearmanr(bt.start_s, bt["mean"])
print(f"\nTrend over bins (n={len(bt)}): slope {lr.slope:.2f} px/s per s (95% CI {lr.slope-2.447*lr.stderr:.2f} to {lr.slope+2.447*lr.stderr:.2f}), p={lr.pvalue:.3f}; Spearman rho={rho:.2f}, p={prho:.3f}")

# ---- first vs last third
T = t.max() + 1 / FPS
first = df[(t < T / 3)].speed.dropna(); last = df[(t >= 2 * T / 3)].speed.dropna()
print(f"\nFirst third (0-{T/3:.1f}s): mean {first.mean():.1f}, median {first.median():.1f}, n={len(first)}")
print(f"Last third ({2*T/3:.1f}-{T:.1f}s): mean {last.mean():.1f}, median {last.median():.1f}, n={len(last)}")
# block bootstrap (5-s blocks) for the difference in means; blocks respect autocorrelation
rng = np.random.default_rng(SEED); BLK = 5.0
def blocks(mask):
    sub = df[mask]; b = ((sub.time_s - sub.time_s.min()) // BLK).astype(int)
    return [g.speed.dropna().to_numpy() for _, g in sub.groupby(b)]
b1, b3 = blocks(t < T / 3), blocks(t >= 2 * T / 3)
diffs = []
for _ in range(10000):
    s1 = np.concatenate([b1[i] for i in rng.integers(0, len(b1), len(b1))])
    s3 = np.concatenate([b3[i] for i in rng.integers(0, len(b3), len(b3))])
    diffs.append(s3.mean() - s1.mean())
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"Last minus first third: {last.mean()-first.mean():.1f} px/s; 5-s block-bootstrap 95% CI {lo:.1f} to {hi:.1f}")
print(f"Bootstrap two-sided p approx: {2*min((np.array(diffs)>=0).mean(), (np.array(diffs)<=0).mean()):.3f}")
# 1-s bin means, Mann-Whitney (ignores autocorrelation; for reference)
one = df.assign(sec=np.floor(t).astype(int)).groupby("sec").speed.mean()
u = stats.mannwhitneyu(one[one.index < T/3], one[one.index >= 2*T/3])
print(f"Mann-Whitney on 1-s means (reference only): U={u.statistic:.0f}, p={u.pvalue:.3f}")

bt.to_csv("speed_binned_results.csv")

# ---- figure
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(t, df.speed, lw=0.5, color="#9db7e0", label="Speed (per frame)")
mid = bt.start_s + (bt.end_s - bt.start_s) / 2
ax.errorbar(mid, bt["mean"], yerr=bt["sem"], fmt="o-", color="#d9480f", capsize=3, lw=1.5, label="10-s bin mean ± SEM")
ax.axvspan(0, T / 3, color="#e5e7eb", alpha=0.6, lw=0); ax.axvspan(2 * T / 3, T, color="#e5e7eb", alpha=0.6, lw=0)
ax.text(T / 6, ax.get_ylim()[1] * 0.93, "first third", ha="center", fontsize=8)
ax.text(5 * T / 6, ax.get_ylim()[1] * 0.93, "last third", ha="center", fontsize=8)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Movement speed (pixels/s)"); ax.set_xlim(0, T)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.22))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figure_speed_binned.png", dpi=200)
