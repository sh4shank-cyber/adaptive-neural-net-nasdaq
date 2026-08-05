[README annn.md](https://github.com/user-attachments/files/30722655/README.annn.md)
# Adaptive Policy Network for NQ Futures — a Strategy the Network Designs Itself
Data: 5-min CME Micro NQ OHLC bars
A GRU-based neural network that trades CME Micro Nasdaq (NQ) futures on 5-minute
bars. It does not predict price and defer to a hand-written rule — it is trained
end-to-end, via gradient descent on its own **differentiable Sharpe ratio, net of
transaction costs**, to output a continuous position directly. It also **retrains
on a rolling window as new data arrives**, so it keeps adapting to the latest
market regime instead of being frozen at one point in time.

The honest result: on this data, it lost money, and lost to buy-and-hold. This
README explains why that's still a real finding, what the network actually
learned, and what the interpretability tools built for this project reveal about
*why* it failed.

---

## Why this is different from a typical "AI trading bot"

Most student/hobby trading-bot code looks like this: train a model to predict
next-bar return, then bolt a hand-written rule on top (`if predicted_return >
threshold: buy`). That threshold logic is *your* strategy, with the model's
number plugged into it — the network never actually decided how to trade.

This project removes that layer entirely:

- **The network's output *is* the position.** A small GRU reads the trailing 24
  bars (~2 hours) of causal features and outputs one number in `[-1, +1]` —
  full short to full long — with no threshold or rule of any kind downstream.
- **The loss function is the strategy's own risk-adjusted P&L.** Training
  directly minimizes `-Sharpe(net-of-cost returns)`, computed each step by
  differentiating through the position sequence, the trading cost, and the
  forward returns. This is *direct policy learning* (Moody & Saffell's "direct
  reinforcement" framing for trading), not supervised price prediction.
- **It's adaptive, not fixed.** Every ~1,000 bars it retrains from scratch on
  the trailing ~6,000 bars and trades the next chunk strictly out-of-sample,
  walking forward through the entire dataset. No fold ever sees data from its
  own future.

## Architecture

```
Raw OHLC (5-min bars)
   │
   ├─ VWAP / EMA(20) / Bollinger-style bands   ← derived causally, session-anchored
   │
   ▼
24 engineered features (rolling z-scored, causal only)
returns @ 6 horizons · realized vol @ 3 windows · VWAP deviation
band position (×2) · EMA deviation/slope · RSI · ATR · candle shape · time-of-day
   │
   ▼
GRU(hidden=24) over a 24-bar window  →  Linear → tanh
   │
   ▼
position ∈ [-1, +1]           (short ................ long)
   │
   ▼
loss = -Sharpe(position · fwd_return − cost·|Δposition|)
       + small penalties on saturation and turnover
```

Trained with Adam, walk-forward: retrain on trailing ~6,000 bars → trade the
next ~1,000 out-of-sample → roll forward → repeat for the whole dataset.

## Files

| File | Purpose |
|---|---|
| `features.py` | Loads raw OHLC, derives VWAP/EMA/bands, builds 24 causal features (rolling z-scores use only past bars) |
| `model.py` | `PolicyNet` (GRU → tanh) and the differentiable Sharpe-ratio loss |
| `engine.py` | Walk-forward retrain/trade loop, plus gradient-based feature-importance capture per fold |
| `metrics.py` | Sharpe, Sortino, drawdown, win rate, profit factor |
| `main.py` | Runs the full pipeline end-to-end, saves results and the main equity chart |
| `report.py` | Builds the four interpretability charts below from the saved run |
| `output/` | Generated: `equity_curve.png`, `backtest_results.csv`, `summary.json`, `report_1..4_*.png`, `fold_performance.csv` |

**Run it:**
```bash
pip install torch pandas numpy matplotlib
python3 main.py      # ~90s on CPU — trains, backtests, saves output/
python3 report.py    # builds the 4 interpretability charts from that run
```

---

## Results — out-of-sample, walk-forward, net of a 2bp/turn cost assumption

| Metric | Value |
|---|---|
| Total return | **-7.2%** |
| Sharpe | **-7.7** |
| Sortino | -9.6 |
| Max drawdown | -7.6% |
| Win rate | 44.1% |
| Profit factor | 0.88 |
| Buy & hold (same window) | -3.2% |
| Retrains (walk-forward folds) | 15 |

![Equity curve](output/equity_curve.png)

**The network lost money, and lost to buy-and-hold.** I could keep tuning
hyperparameters or seeds until one run produced a prettier curve, but that's
p-hacking a backtest, not building a strategy — the result would say more
about which knobs I turned than about anything real in the market. A negative
result, reported straight, is more informative than a curve-fit positive one.

## What the network actually learned (measured, not guessed)

To go beyond "it lost money," I added gradient-based introspection: for every
fold, backpropagate `∂position/∂feature` and record it, so the interpretability
below reflects what the trained network is *actually* doing, not an assumption
about it.

**1. What it pays attention to**

![Feature importance](output/report_1_feature_importance.png)

RSI dominates by a clear margin, followed by day-of-week and time-of-day
seasonality and short-term volatility. Raw 1–6 bar returns rank near the
bottom — the network mostly ignores tick-level noise and leans on slower state
(where price sits in its recent range, and what regime it's in).

**2. Where it actually made money**

![Fold performance](output/report_2_fold_performance.png)

Breaking the run into its 15 walk-forward segments: only 4 were profitable,
and the losses are larger than the wins. That asymmetry — not one bad call —
is why the total is negative.

**3. Its best stretch, zoomed in**

![Best segment zoom](output/report_3_best_segment_zoom.png)

The network's single best fold. It built and held real conviction through a
clean move — proof the architecture *can* extract genuine signal. It's just
the exception, not the rule.

**4. The strategy in one sentence**

![Learned behavior](output/report_4_behavior_rsi_vwap.png)

Position is **negatively correlated with both RSI (-0.23) and VWAP deviation
(-0.19)**, pooled across every fold: the network converged on a **fade /
mean-reversion policy** — short when price has run up, long after it's sold
off. That's a coherent, textbook strategy, not noise. It's simply the wrong
style for a tape that didn't reward fading extremes over this window.

## Why this is a meaningful finding, not just a failed experiment

- **In-sample training loss improved every retrain.** The network genuinely
  finds structure in its trailing window each time — it just doesn't
  generalize. That in-sample/out-of-sample gap is the real story: at 5-minute
  resolution, a ~6,000-bar lookback overfits to noise that reverses in the
  next window.
- **5-minute bars sit in a zone dominated by HFT market-making and
  arbitrage**, where short-horizon statistical structure is small relative to
  noise and gets competed away quickly.
- **The interpretability step turns "it lost" into "it lost *because* it
  learned a specific, identifiable policy** (fade extremes) **that was
  mismatched to this regime.**" That's a falsifiable, checkable claim — not a
  black box shrug.

## If I pushed this further

- **Coarser bars** (15-min/1-hour) — less HFT-dominated, more room for
  structure to survive transaction costs.
- **A regime filter feature** (e.g. a Hurst-exponent estimate) so the network
  can learn to fade only when the market is actually mean-reverting, and stand
  down otherwise.
- **Constrain the hypothesis space** — have the network size an existing
  directional signal instead of inventing direction from a free `[-1,1]`
  output, which is much harder to overfit.
- **Bootstrap significance test** on the OOS P&L series, to check whether this
  Sharpe is distinguishable from shuffled returns — right now this is one draw.

---

*Built as a personal project exploring end-to-end policy learning for trading
(direct optimization of a risk-adjusted objective, not price prediction), with
a focus on walk-forward validation and genuine interpretability rather than a
tuned-to-look-good backtest.*
