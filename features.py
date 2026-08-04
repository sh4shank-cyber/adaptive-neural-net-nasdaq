"""
Causal feature engineering for the NQ 5-minute bar dataset.

Every feature here is computed using ONLY information available at or before
bar t (no look-ahead). Rolling normalization windows use only past bars.
"""
import numpy as np
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    """Loads plain OHLC 5-min bars (time, open, high, low, close). All
    derived indicators (VWAP, EMA, Bollinger-style bands) are computed
    causally inside build_features() below rather than assumed to already
    be present in the file, so this pipeline only needs raw OHLC bars."""
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["time"], unit="s")
    df = df.sort_values("dt").reset_index(drop=True)
    df = df.dropna().reset_index(drop=True)
    return df


def add_derived_indicators(df: pd.DataFrame, ema_period: int = 20, band_period: int = 20) -> pd.DataFrame:
    """Adds session-anchored VWAP and two Bollinger-style bands, computed
    causally (each bar only uses its own session/trailing history, no
    look-ahead). Session VWAP resets at the start of each calendar day."""
    out = df.copy()
    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    session = out["dt"].dt.date

    tpv = typical * (out["high"] - out["low"]).replace(0, np.nan).fillna(typical * 1e-6)  # proxy "volume" weight
    # No real volume column exists in this feed, so weight by a small,
    # strictly-positive proxy (bar range) purely to avoid a divide-by-zero;
    # this keeps VWAP well-defined without requiring a volume field.
    cum_tpv = tpv.groupby(session).cumsum()
    cum_w = (out["high"] - out["low"]).replace(0, np.nan).fillna(1e-6).groupby(session).cumsum()
    out["VWAP"] = cum_tpv / cum_w

    out["EMA"] = out["close"].ewm(span=ema_period, adjust=False, min_periods=ema_period).mean()

    roll_mean = out["close"].rolling(band_period, min_periods=band_period).mean()
    roll_std = out["close"].rolling(band_period, min_periods=band_period).std()
    out["Upper Band #1"] = roll_mean + 1.0 * roll_std
    out["Lower Band #1"] = roll_mean - 1.0 * roll_std
    out["Upper Band #2"] = roll_mean + 2.0 * roll_std
    out["Lower Band #2"] = roll_mean - 2.0 * roll_std

    out = out.dropna().reset_index(drop=True)
    return out


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def build_features(df: pd.DataFrame, zscore_window: int = 288) -> pd.DataFrame:
    """
    zscore_window default = 288 bars = 1 trading day of 5-min bars (24h*60/5),
    used to causally standardize features on a rolling basis.
    """
    out = df.copy()

    # --- returns at multiple horizons ---
    for h in (1, 3, 6, 12, 24, 48):
        out[f"ret_{h}"] = np.log(out["close"] / out["close"].shift(h))

    # --- realized volatility (rolling std of 1-bar log returns) ---
    r1 = np.log(out["close"] / out["close"].shift(1))
    for w in (12, 48, 288):
        out[f"vol_{w}"] = r1.rolling(w).std()

    # --- VWAP deviation ---
    out["vwap_dev"] = (out["close"] - out["VWAP"]) / out["VWAP"]

    # --- position within Bollinger-style bands ---
    band_width_1 = (out["Upper Band #1"] - out["Lower Band #1"]).replace(0, np.nan)
    out["band_pos_1"] = (out["close"] - out["Lower Band #1"]) / band_width_1
    band_width_2 = (out["Upper Band #2"] - out["Lower Band #2"]).replace(0, np.nan)
    out["band_pos_2"] = (out["close"] - out["Lower Band #2"]) / band_width_2
    out["band_width_rel"] = band_width_2 / out["VWAP"]

    # --- EMA distance / slope ---
    out["ema_dev"] = (out["close"] - out["EMA"]) / out["EMA"]
    out["ema_slope"] = out["EMA"].diff(6) / out["EMA"]

    # --- RSI / ATR ---
    out["rsi_14"] = (rsi(out["close"], 14) - 50) / 50  # scaled to ~[-1,1]
    atr14 = atr(out, 14)
    out["atr_rel"] = atr14 / out["close"]

    # --- candle shape ---
    rng = (out["high"] - out["low"]).replace(0, np.nan)
    out["body_ratio"] = (out["close"] - out["open"]) / rng
    out["upper_wick"] = (out["high"] - out[["open", "close"]].max(axis=1)) / rng
    out["lower_wick"] = (out[["open", "close"]].min(axis=1) - out["low"]) / rng

    # --- time of day (session cyclical encoding) ---
    minutes = out["dt"].dt.hour * 60 + out["dt"].dt.minute
    out["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    out["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    dow = out["dt"].dt.dayofweek
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
        "vol_12", "vol_48", "vol_288",
        "vwap_dev", "band_pos_1", "band_pos_2", "band_width_rel",
        "ema_dev", "ema_slope", "rsi_14", "atr_rel",
        "body_ratio", "upper_wick", "lower_wick",
        "tod_sin", "tod_cos", "dow_sin", "dow_cos",
    ]

    # causal rolling z-score normalization (except already-bounded features)
    already_bounded = {"rsi_14", "tod_sin", "tod_cos", "dow_sin", "dow_cos"}
    for c in feature_cols:
        if c in already_bounded:
            continue
        roll_mean = out[c].rolling(zscore_window, min_periods=zscore_window // 4).mean()
        roll_std = out[c].rolling(zscore_window, min_periods=zscore_window // 4).std()
        out[c] = ((out[c] - roll_mean) / roll_std.replace(0, np.nan)).clip(-5, 5)

    out["fwd_ret_1"] = np.log(out["close"].shift(-1) / out["close"])  # label, used only for training targets

    out = out.dropna().reset_index(drop=True)
    return out, feature_cols
