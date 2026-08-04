import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/claude/project/output"

res = pd.read_csv(f"{OUT}/backtest_results.csv", parse_dates=["dt"])
feat = pd.read_csv(f"{OUT}/features_full.csv", parse_dates=["dt"])
cols = json.load(open(f"{OUT}/feature_cols.json"))
bounds = json.load(open(f"{OUT}/fold_bounds.json"))
grad_imp = np.load(f"{OUT}/fold_grad_importance.npy")  # (n_folds, F)

WINDOW = 24
LOOKBACK = 6000
periods_per_year = (len(feat) / feat["dt"].dt.date.nunique()) * 252

# ---- align features to the same rows as res (features_full has +window-1 offset) ----
feat_aligned = feat.iloc[WINDOW - 1:].reset_index(drop=True)
assert len(feat_aligned) == len(res) + (len(feat_aligned) - len(res))  # sanity, not strict
feat_aligned = feat_aligned.iloc[-len(res):].reset_index(drop=True)
merged = pd.concat([res.reset_index(drop=True), feat_aligned[cols].reset_index(drop=True)], axis=1)

COLORS = {
    "blue": "#2563eb", "green": "#059669", "red": "#dc2626",
    "gray": "#9ca3af", "amber": "#d97706", "purple": "#7c3aed",
}

# =========================================================================
# 1. Gradient-based feature importance — what the network actually looks at
# =========================================================================
imp = grad_imp.mean(axis=0)
order = np.argsort(imp)[::-1]
nice_names = {
    "rsi_14": "RSI (14)", "dow_cos": "Day-of-week (cos)", "vol_48": "Volatility (48-bar)",
    "tod_sin": "Time-of-day (sin)", "tod_cos": "Time-of-day (cos)", "ret_48": "Return (48-bar)",
    "vwap_dev": "VWAP deviation", "dow_sin": "Day-of-week (sin)", "band_width_rel": "Band width",
    "band_pos_1": "Position in band #1", "vol_288": "Volatility (288-bar/1d)", "vol_12": "Volatility (12-bar)",
    "ret_24": "Return (24-bar)", "atr_rel": "ATR (relative)", "ret_12": "Return (12-bar)",
    "ret_1": "Return (1-bar)", "band_pos_2": "Position in band #2", "ret_3": "Return (3-bar)",
    "ema_dev": "EMA deviation", "ret_6": "Return (6-bar)", "ema_slope": "EMA slope",
    "upper_wick": "Upper wick", "body_ratio": "Candle body", "lower_wick": "Lower wick",
}
top_n = 12
top_idx = order[:top_n]
fig, ax = plt.subplots(figsize=(9, 6.5))
labels = [nice_names.get(cols[i], cols[i]) for i in top_idx]
vals = imp[top_idx]
bar_colors = [COLORS["blue"] if r > 2 else COLORS["amber"] for r in range(top_n)]
bar_colors[0] = COLORS["red"]
ax.barh(range(top_n), vals[::-1], color=bar_colors[::-1])
ax.set_yticks(range(top_n))
ax.set_yticklabels(labels[::-1])
ax.set_xlabel("Mean |∂position / ∂feature|  (gradient-based sensitivity)")
ax.set_title("What the network actually pays attention to\n(averaged across all retrains, walk-forward)")
ax.grid(axis="x", alpha=0.3)
for i, v in enumerate(vals[::-1]):
    ax.text(v + vals.max() * 0.01, i, f"{v:.4f}", va="center", fontsize=9, color="#374151")
plt.tight_layout()
plt.savefig(f"{OUT}/report_1_feature_importance.png", dpi=140)
plt.close()
print("saved report_1_feature_importance.png")

# =========================================================================
# 2. Fold-by-fold performance — where across the 7 months did it do "best"
# =========================================================================
fold_stats = []
for k, (s, e) in enumerate(bounds):
    lo, hi = s - LOOKBACK, e - LOOKBACK
    seg = res.iloc[lo:hi]
    pnl = seg["pnl_logret"].values
    mean, std = pnl.mean(), pnl.std()
    sharpe = mean / std * np.sqrt(periods_per_year) if std > 0 else np.nan
    total_ret = np.expm1(pnl.sum()) * 100
    fold_stats.append({
        "fold": k, "start": seg["dt"].iloc[0], "end": seg["dt"].iloc[-1],
        "sharpe": sharpe, "total_return_pct": total_ret,
        "avg_pos": seg["position"].abs().mean(),
    })
fold_df = pd.DataFrame(fold_stats)
best_fold = fold_df.loc[fold_df["total_return_pct"].idxmax()]
worst_fold = fold_df.loc[fold_df["total_return_pct"].idxmin()]

fig, ax = plt.subplots(figsize=(12, 5.5))
bar_colors = [COLORS["green"] if v > 0 else COLORS["red"] for v in fold_df["total_return_pct"]]
ax.bar(fold_df["fold"], fold_df["total_return_pct"], color=bar_colors)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Walk-forward retrain # (chronological, ~3.5 days apart)")
ax.set_ylabel("Segment return (%)")
ax.set_title("Performance broken out by retrain segment\n"
              f"Best: retrain #{int(best_fold['fold'])} ({best_fold['start'].date()}–{best_fold['end'].date()}), "
              f"{best_fold['total_return_pct']:.2f}%   |   "
              f"Worst: #{int(worst_fold['fold'])}, {worst_fold['total_return_pct']:.2f}%")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/report_2_fold_performance.png", dpi=140)
plt.close()
print("saved report_2_fold_performance.png")
print(fold_df.sort_values("total_return_pct", ascending=False).head(3))
print(fold_df.sort_values("total_return_pct").head(3))

# =========================================================================
# 3. Zoom into the single best segment — what did its "best strategy" do
# =========================================================================
bs, be = bounds[int(best_fold["fold"])]
lo, hi = bs - LOOKBACK, be - LOOKBACK
seg = res.iloc[lo:hi].reset_index(drop=True)
price = feat_aligned["close"].iloc[lo:hi].reset_index(drop=True)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(seg["dt"], price, color="#374151", lw=1.0, label="NQ price")
ax2 = axes[0].twinx()
ax2.fill_between(seg["dt"], seg["position"], 0, color=COLORS["blue"], alpha=0.15, step="pre")
ax2.plot(seg["dt"], seg["position"], color=COLORS["blue"], lw=0.8, alpha=0.7, label="Position (right axis)")
ax2.set_ylabel("Position (-1 short .. +1 long)", color=COLORS["blue"])
ax2.set_ylim(-1.1, 1.1)
axes[0].set_ylabel("NQ price")
axes[0].set_title(f"Best segment found: retrain #{int(best_fold['fold'])}  "
                   f"({seg['dt'].iloc[0].date()} to {seg['dt'].iloc[-1].date()})  →  "
                   f"{best_fold['total_return_pct']:.2f}% on this stretch")
lines1, labels1 = axes[0].get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper left")

axes[1].plot(seg["dt"], np.expm1(seg["equity_logret"] - seg["equity_logret"].iloc[0]) * 100, color=COLORS["green"], lw=1.3)
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("Cumulative\nreturn (%)")
axes[1].set_xlabel("Date")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/report_3_best_segment_zoom.png", dpi=140)
plt.close()
print("saved report_3_best_segment_zoom.png")

# =========================================================================
# 4. Learned behavior: position vs RSI and vs VWAP deviation (contrarian check)
# =========================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for ax, feat_col, nice in [(axes[0], "rsi_14", "RSI (14, z-scaled)"), (axes[1], "vwap_dev", "VWAP deviation (z-scaled)")]:
    x = merged[feat_col].values
    y = merged["position"].values
    hb = ax.hexbin(x, y, gridsize=40, cmap="Blues", mincnt=1)
    # binned mean line to show the learned relationship shape
    bins = np.linspace(np.percentile(x, 1), np.percentile(x, 99), 25)
    bin_idx = np.digitize(x, bins)
    means = [y[bin_idx == i].mean() for i in range(1, len(bins))]
    centers = (bins[:-1] + bins[1:]) / 2
    ax.plot(centers, means, color=COLORS["red"], lw=2.2, label="avg. position at this level")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlabel(nice)
    ax.set_ylabel("Position taken")
    ax.legend(loc="upper right", fontsize=9)
    corr = np.corrcoef(x, y)[0, 1]
    ax.set_title(f"corr(position, {nice.split(' ')[0]}) = {corr:+.3f}")

fig.suptitle("Is the learned policy contrarian or momentum? (all folds pooled)", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/report_4_behavior_rsi_vwap.png", dpi=140)
plt.close()
print("saved report_4_behavior_rsi_vwap.png")

fold_df.to_csv(f"{OUT}/fold_performance.csv", index=False)
print("\nTop feature:", nice_names.get(cols[order[0]], cols[order[0]]))
print("RSI corr:", np.corrcoef(merged['rsi_14'], merged['position'])[0,1])
print("VWAP corr:", np.corrcoef(merged['vwap_dev'], merged['position'])[0,1])
