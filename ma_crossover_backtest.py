"""
MA4/5 Crossover Backtest — XAUUSD 5M
Replicates MQL5 logic exactly for independent verification.

Usage:
    python ma_crossover_backtest.py --data /home/abduselam/trading/data/xauusd/5m/xauusd_5m_1y.csv

Columns expected: datetime, open, high, low, close, volume  (any order, case-insensitive)
"""

import argparse
import sys
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------

def run_backtest(df: pd.DataFrame, trail_activation: float, tp_atr: float | None) -> dict:
    """
    Parameters
    ----------
    trail_activation : float
        ATR multiplier at which trailing stop activates (0.5, 0.7, 1.0 …)
    tp_atr : float | None
        ATR multiplier for TP, or None to disable TP entirely.
    """
    LOT = 0.01
    CONTRACT = 100.0   # $100 per oz per lot for XAUUSD mini (0.01 lot → $1/pip if pip=0.01)
    # For XAUUSD: 1 lot = 100 oz, 0.01 lot = 1 oz → P&L = price_diff * 1 * 100 * LOT
    # i.e.  pnl_per_point = LOT * CONTRACT = 0.01 * 100 = $1 per $1 price move
    PNL_FACTOR = LOT * CONTRACT   # = 1.0 USD per $1 price move

    SL_ATR   = 1.0
    TRAIL_ATR = 0.3

    close = df["close"]
    high  = df["high"]
    low   = df["low"]
    open_ = df["open"]

    ma4 = sma(close, 4)
    ma5 = sma(close, 5)
    atr_ = atr(high, low, close, 14)

    # Signal: bar[1] crosses bar[2] — use index i-1 vs i-2 when deciding at bar i
    # Entry: open of bar[0] = open_[i]

    n = len(df)
    trades = []

    i = 16   # warm-up
    while i < n:
        # ---- check for entry signal at bar i ----
        # bar[1] = i-1, bar[2] = i-2
        b1_ma4, b1_ma5 = ma4.iat[i-1], ma5.iat[i-1]
        b2_ma4, b2_ma5 = ma4.iat[i-2], ma5.iat[i-2]

        if np.isnan(b1_ma4) or np.isnan(b2_ma4):
            i += 1
            continue

        # Crossover detection
        bull_cross = (b2_ma4 <= b2_ma5) and (b1_ma4 > b1_ma5)
        bear_cross = (b2_ma4 >= b2_ma5) and (b1_ma4 < b1_ma5)

        if not (bull_cross or bear_cross):
            i += 1
            continue

        direction = 1 if bull_cross else -1
        entry_price = open_.iat[i]
        entry_atr   = atr_.iat[i-1]   # ATR known at signal bar (bar[1])

        if np.isnan(entry_atr) or entry_atr == 0:
            i += 1
            continue

        sl_dist    = SL_ATR * entry_atr
        trail_dist = TRAIL_ATR * entry_atr
        ta_dist    = trail_activation * entry_atr

        if direction == 1:   # LONG
            initial_sl = entry_price - sl_dist
            tp_price   = (entry_price + tp_atr * entry_atr) if tp_atr else None
        else:                # SHORT
            initial_sl = entry_price + sl_dist
            tp_price   = (entry_price - tp_atr * entry_atr) if tp_atr else None

        # ---- simulate trade bar by bar ----
        current_sl = initial_sl
        trailing   = False
        exit_price = None
        exit_type  = None

        j = i + 1
        while j < n:
            bar_high  = high.iat[j]
            bar_low   = low.iat[j]
            bar_open  = open_.iat[j]

            # Check SL hit first (gap open through SL)
            if direction == 1:
                if bar_open <= current_sl:
                    exit_price = bar_open
                    exit_type  = "SL" if not trailing else "Trail"
                    break
                if bar_low <= current_sl:
                    exit_price = current_sl
                    exit_type  = "SL" if not trailing else "Trail"
                    break
            else:
                if bar_open >= current_sl:
                    exit_price = bar_open
                    exit_type  = "SL" if not trailing else "Trail"
                    break
                if bar_high >= current_sl:
                    exit_price = current_sl
                    exit_type  = "SL" if not trailing else "Trail"
                    break

            # Check TP hit
            if tp_price is not None:
                if direction == 1 and bar_high >= tp_price:
                    exit_price = tp_price
                    exit_type  = "TP"
                    break
                if direction == -1 and bar_low <= tp_price:
                    exit_price = tp_price
                    exit_type  = "TP"
                    break

            # Update trailing stop
            if direction == 1:
                peak = bar_high
                profit_pts = peak - entry_price
                if profit_pts >= ta_dist:
                    trailing = True
                if trailing:
                    new_sl = peak - trail_dist
                    if new_sl > current_sl:
                        current_sl = new_sl
            else:
                trough = bar_low
                profit_pts = entry_price - trough
                if profit_pts >= ta_dist:
                    trailing = True
                if trailing:
                    new_sl = trough + trail_dist
                    if new_sl < current_sl:
                        current_sl = new_sl

            j += 1
        else:
            # End of data — close at last close
            exit_price = close.iat[-1]
            exit_type  = "EOD"

        pnl = direction * (exit_price - entry_price) * PNL_FACTOR
        trades.append({
            "entry_i":     i,
            "entry_time":  df.index[i],
            "direction":   "BUY" if direction == 1 else "SELL",
            "entry_price": entry_price,
            "exit_price":  exit_price,
            "exit_type":   exit_type,
            "pnl":         pnl,
            "entry_atr":   entry_atr,
        })

        # Advance past this trade
        i = j + 1

    return trades


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(trades: list, label: str):
    if not trades:
        print(f"\n{label}: NO TRADES")
        return

    df = pd.DataFrame(trades)
    total  = len(df)
    wins   = (df["pnl"] > 0).sum()
    losses = (df["pnl"] <= 0).sum()
    wr     = wins / total * 100

    gross_profit = df[df["pnl"] > 0]["pnl"].sum()
    gross_loss   = df[df["pnl"] < 0]["pnl"].sum().abs()
    pf           = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    total_pnl    = df["pnl"].sum()

    # Max drawdown
    equity = df["pnl"].cumsum()
    peak   = equity.cummax()
    dd     = (equity - peak)
    max_dd = dd.min()

    # Daily PnL
    df["date"] = pd.to_datetime(df["entry_time"]).dt.date
    days = df.groupby("date")["pnl"].sum()
    daily_avg = days.mean()

    # Exit breakdown
    exits = df["exit_type"].value_counts().to_dict()

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Trades       : {total}")
    print(f"  Win Rate     : {wr:.1f}%  ({wins}W / {losses}L)")
    print(f"  Profit Factor: {pf:.3f}")
    print(f"  Total PnL    : ${total_pnl:,.2f}")
    print(f"  Daily Avg PnL: ${daily_avg:,.2f}")
    print(f"  Max Drawdown : ${max_dd:,.2f}")
    print(f"  Exit Breakdown:")
    for k, v in sorted(exits.items()):
        print(f"    {k:8s}: {v}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()

    # Detect datetime column
    dt_col = next((c for c in df.columns if "time" in c or "date" in c or c == "dt"), None)
    if dt_col is None:
        dt_col = df.columns[0]
    df[dt_col] = pd.to_datetime(df[dt_col])
    df = df.set_index(dt_col).sort_index()

    # Normalise OHLCV column names
    rename = {}
    for c in df.columns:
        if c in ("o", "op", "open"):
            rename[c] = "open"
        elif c in ("h", "hi", "high"):
            rename[c] = "high"
        elif c in ("l", "lo", "low"):
            rename[c] = "low"
        elif c in ("c", "cl", "close"):
            rename[c] = "close"
        elif c in ("v", "vol", "volume", "tick_volume"):
            rename[c] = "volume"
    df = df.rename(columns=rename)

    required = {"open", "high", "low", "close"}
    missing  = required - set(df.columns)
    if missing:
        sys.exit(f"ERROR: CSV missing columns: {missing}\nFound: {list(df.columns)}")

    df = df[["open", "high", "low", "close"]].dropna().astype(float)
    print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                        help="Path to XAUUSD 5m CSV file")
    args = parser.parse_args()

    df = load_csv(args.data)

    # ---- Part 1: Trail Activation sweep, TP=OFF ----
    print("\n" + "="*60)
    print("  PART 1 — Trail Activation sweep (TP=OFF)")
    print("="*60)

    for ta in [0.5, 0.7, 1.0]:
        trades = run_backtest(df, trail_activation=ta, tp_atr=None)
        report(trades, f"TA={ta}  TP=OFF")

    # ---- Part 2: TA=0.7, TP variants ----
    print("\n" + "="*60)
    print("  PART 2 — TA=0.7, TP variants")
    print("="*60)

    for tp in [None, 2.0, 1.5, 1.0]:
        label = f"TA=0.7  TP={'OFF' if tp is None else tp}"
        trades = run_backtest(df, trail_activation=0.7, tp_atr=tp)
        report(trades, label)


if __name__ == "__main__":
    main()
