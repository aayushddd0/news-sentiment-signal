"""Does sentiment line up with returns? Correlation plus a significance test."""

import pandas as pd
from scipy import stats


def join_sentiment_returns(daily: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Keep only (ticker, day) pairs that have both sentiment and returns."""
    return daily.merge(returns, on=["ticker", "day"], how="inner")


def correlation_table(data: pd.DataFrame, min_headlines: int = 1) -> pd.DataFrame:
    """Correlation of each model's sentiment with same-day and next-day returns."""
    data = data[data["n_headlines"] >= min_headlines]
    rows = []
    for model in ["finbert", "vader"]:
        for target in ["ret_same", "ret_next"]:
            r, p = stats.pearsonr(data[model], data[target])
            rows.append({
                "model": model,
                "return": target,
                "correlation": round(float(r), 4),
                "p_value": round(float(p), 4),
                "days": len(data),
            })
    return pd.DataFrame(rows)