import numpy as np
import pandas as pd


def performance_report(dt: pd.Series, pnl: np.ndarray, positions: np.ndarray, periods_per_year: float):
    valid = ~np.isnan(pnl)
    pnl = pnl[valid]
    pos = positions[valid]
    dt = dt.reset_index(drop=True)[valid].reset_index(drop=True)

    equity = np.cumsum(pnl)  # cumulative log return
    running_max = np.maximum.accumulate(equity)
    drawdown = equity - running_max
    max_dd = drawdown.min()

    mean = pnl.mean()
    std = pnl.std()
    sharpe = mean / std * np.sqrt(periods_per_year) if std > 0 else np.nan

    downside = pnl[pnl < 0]
    sortino = mean / downside.std() * np.sqrt(periods_per_year) if len(downside) > 1 and downside.std() > 0 else np.nan

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    win_rate = len(wins) / len(pnl) if len(pnl) else np.nan
    profit_factor = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.nan

    pos_change = np.abs(np.diff(pos, prepend=0))
    n_trades = int((pos_change > 0.1).sum())  # meaningful position changes

    total_return = equity[-1]
    n_years = len(pnl) / periods_per_year
    cagr = np.expm1(total_return / n_years) if n_years > 0 else np.nan

    return {
        "dt": dt,
        "equity": equity,
        "drawdown": drawdown,
        "total_return_pct": np.expm1(total_return) * 100,
        "cagr_pct": cagr * 100,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": (np.expm1(max_dd)) * 100,
        "win_rate_pct": win_rate * 100,
        "profit_factor": profit_factor,
        "n_bars": len(pnl),
        "n_trades": n_trades,
        "avg_position_abs": np.mean(np.abs(pos)),
    }
