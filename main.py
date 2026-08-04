"""
Adaptive neural-network trading strategy for CME NQ (5-min bars).

The network is not a price predictor bolted onto hand-written entry/exit
rules. It is trained end-to-end, via gradient descent on a differentiable
Sharpe-ratio objective (net of transaction costs), to output its own
continuous position (-1 = full short ... 0 = flat ... +1 = full long) for
every bar. It re-trains on a rolling window as new data arrives (walk-
forward), so the "strategy" it discovers keeps adapting to the latest
regime rather than being fixed at a single point in time.

Run: python3 main.py
Outputs go to ./output/
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import load_raw, add_derived_indicators, build_features
from engine import walk_forward
from metrics import performance_report

DATA_PATH = "/mnt/user-data/uploads/CME_MINI_NQ1___5.csv"
OUT_DIR = "/home/claude/project/output"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- hyperparameters (adaptive walk-forward config) ----
WINDOW = 24              # bars of history the GRU sees per decision (~2 hours)
TRAIN_LOOKBACK = 6000    # bars used to retrain each time (~3 weeks of data)
RETRAIN_EVERY = 1000     # retrain cadence -> how often the strategy adapts (~3.5 days)
EPOCHS = 25              # gradient steps per retrain
COST_PER_TURN = 0.0002   # ~2 bp per unit of turnover -> realistic round-trip friction (commission+slippage)
MULT_MNQ = 2.0           # $ per point, Micro NQ
MULT_NQ = 20.0           # $ per point, full-size NQ


def main():
    print("Loading data...")
    df = load_raw(DATA_PATH)
    print(f"  {len(df)} raw bars: {df['dt'].min()} -> {df['dt'].max()}")

    print("Deriving VWAP / EMA / bands from raw OHLC...")
    df = add_derived_indicators(df)

    print("Building causal features...")
    out, feat_cols = build_features(df)
    print(f"  {len(out)} usable bars, {len(feat_cols)} features")

    # saved for the interpretability report (report.py) — same features the
    # network was trained on, kept alongside the backtest results
    out[["dt", "close"] + feat_cols].to_csv(os.path.join(OUT_DIR, "features_full.csv"), index=False)
    with open(os.path.join(OUT_DIR, "feature_cols.json"), "w") as f:
        json.dump(feat_cols, f)

    X = out[feat_cols].values.astype("float32")
    fwd_ret = out["fwd_ret_1"].values.astype("float32")

    print(f"Running adaptive walk-forward training/backtest "
          f"(window={WINDOW}, lookback={TRAIN_LOOKBACK}, retrain_every={RETRAIN_EVERY})...")
    positions, pnl, window, n_retrains, fold_bounds, fold_grad_importance = walk_forward(
        X, fwd_ret,
        window=WINDOW,
        train_lookback=TRAIN_LOOKBACK,
        retrain_every=RETRAIN_EVERY,
        epochs=EPOCHS,
        cost_per_turn=COST_PER_TURN,
        verbose=True,
    )

    with open(os.path.join(OUT_DIR, "fold_bounds.json"), "w") as f:
        json.dump(fold_bounds, f)
    np.save(os.path.join(OUT_DIR, "fold_grad_importance.npy"), np.array(fold_grad_importance))

    dt_aligned = out["dt"].iloc[window - 1:].reset_index(drop=True)
    price_aligned = out["close"].iloc[window - 1:].reset_index(drop=True)

    # annualization factor from actual bar density
    n_days = out["dt"].dt.date.nunique()
    bars_per_day = len(out) / n_days
    periods_per_year = bars_per_day * 252

    rep = performance_report(dt_aligned, pnl, positions, periods_per_year)

    # --- buy & hold benchmark over the same out-of-sample window ---
    valid = ~np.isnan(pnl)
    bh_price = price_aligned[valid].reset_index(drop=True)
    bh_ret = np.log(bh_price / bh_price.iloc[0])
    bh_total_pct = (np.exp(bh_ret.iloc[-1]) - 1) * 100

    # --- dollar P&L reconstruction (MNQ, 1 contract max size) ---
    price_diff = price_aligned.diff().shift(-1).values  # price move bar->bar+1
    pos_change = np.abs(np.diff(positions, prepend=0))
    cost_pts = COST_PER_TURN * price_aligned.values  # approx cost in points
    dollar_pnl = positions * price_diff * MULT_MNQ - pos_change * cost_pts * MULT_MNQ
    dollar_pnl = dollar_pnl[valid]
    dollar_pnl = np.nan_to_num(dollar_pnl, nan=0.0)  # last bar has no forward price diff
    dollar_equity = np.cumsum(dollar_pnl)

    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY (out-of-sample, walk-forward)")
    print("=" * 60)
    for k in ["total_return_pct", "cagr_pct", "sharpe", "sortino",
              "max_drawdown_pct", "win_rate_pct", "profit_factor",
              "n_bars", "n_trades", "avg_position_abs"]:
        print(f"  {k:22s}: {rep[k]:.4f}" if isinstance(rep[k], float) else f"  {k:22s}: {rep[k]}")
    print(f"  buy_and_hold_pct      : {bh_total_pct:.4f}")
    print(f"  final $ P&L (1 MNQ)   : ${dollar_equity[-1]:,.2f}")
    print(f"  n_retrains            : {n_retrains}")

    # ---------------- plots ----------------
    dtv = rep["dt"]

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True,
                              gridspec_kw={"height_ratios": [2, 1, 1]})

    axes[0].plot(dtv, (np.exp(rep["equity"]) - 1) * 100, label="Adaptive NN strategy", color="#2563eb", lw=1.3)
    axes[0].plot(dtv, (np.exp(bh_ret) - 1).values * 100, label="Buy & hold NQ", color="#9ca3af", lw=1.0, ls="--")
    axes[0].set_ylabel("Cumulative return (%)")
    axes[0].set_title("Adaptive NN Strategy vs Buy & Hold — NQ 5-min, walk-forward out-of-sample")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(dtv, (np.exp(rep["drawdown"]) - 1) * 100, 0, color="#dc2626", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(dtv, positions[valid], color="#059669", lw=0.6)
    axes[2].axhline(0, color="black", lw=0.5)
    axes[2].set_ylabel("Position\n(-1 short..+1 long)")
    axes[2].set_xlabel("Date")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "equity_curve.png")
    plt.savefig(fig_path, dpi=140)
    plt.close(fig)
    print(f"\nSaved chart: {fig_path}")

    # save raw results for reproducibility
    results_df = pd.DataFrame({
        "dt": dtv,
        "position": positions[valid],
        "pnl_logret": pnl[valid],
        "equity_logret": rep["equity"],
        "dollar_pnl": dollar_pnl,
        "dollar_equity": dollar_equity,
    })
    results_path = os.path.join(OUT_DIR, "backtest_results.csv")
    results_df.to_csv(results_path, index=False)

    summary = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
               for k, v in rep.items() if k not in ("dt", "equity", "drawdown")}
    summary["buy_and_hold_pct"] = float(bh_total_pct)
    summary["final_dollar_pnl_1_MNQ"] = float(dollar_equity[-1])
    summary["n_retrains"] = n_retrains
    summary["periods_per_year"] = periods_per_year
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Saved results: {results_path}")
    print(f"Saved summary: {os.path.join(OUT_DIR, 'summary.json')}")
    return summary


if __name__ == "__main__":
    main()
