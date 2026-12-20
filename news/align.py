"""Match each headline to the first trading day it could affect."""

import numpy as np
import pandas as pd

MARKET_CLOSE_HOUR = 16  # 4:00 pm Eastern


def assign_trading_day(published: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """News after 4pm Eastern, or on a weekend/holiday, rolls forward to the next trading day."""
    eastern = pd.to_datetime(published, utc=True).dt.tz_convert("America/New_York")
    after_close = (eastern.dt.hour >= MARKET_CLOSE_HOUR).astype(int)
    day = eastern.dt.normalize().dt.tz_localize(None) + pd.to_timedelta(after_close, unit="D")

    positions = trading_days.searchsorted(day.to_numpy())  # first trading day >= day
    valid = positions < len(trading_days)
    result = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    result[valid] = trading_days[positions[valid]].to_numpy()
    return result


def daily_sentiment(news: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Average sentiment per ticker per trading day, plus how many headlines it's based on."""
    news = news.copy()
    news["day"] = assign_trading_day(news["published"], trading_days)
    news = news.dropna(subset=["day"])
    return (
        news.groupby(["ticker", "day"])
        .agg(
            finbert=("finbert", "mean"),
            vader=("vader", "mean"),
            n_headlines=("headline", "size"),
        )
        .reset_index()
    )