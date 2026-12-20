"""Daily stock returns: same-day reaction and next-day (tradable) return."""

import pandas as pd


def daily_returns_long(prices: pd.DataFrame) -> pd.DataFrame:
    """prices: closing prices, one column per ticker, one row per trading day.
    Returns one row per (day, ticker) with same-day and next-day returns."""
    same_day = prices.pct_change()   # close(d-1) -> close(d)
    next_day = same_day.shift(-1)    # close(d)   -> close(d+1)
    out = pd.concat({"ret_same": same_day.stack(), "ret_next": next_day.stack()}, axis=1)
    out.index.names = ["day", "ticker"]
    return out.reset_index().dropna()