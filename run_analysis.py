"""Does news sentiment line up with stock returns? Usage: python run_analysis.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

from news.align import daily_sentiment
from news.analysis import correlation_table, join_sentiment_returns
from news.relevance import filter_relevant
from news.returns import daily_returns_long

DATA = Path("data") / "scored_news.csv"
RESULTS = Path("results")
MIN_HEADLINES = 5


def download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close.dropna(how="all")


def quintile_returns(data: pd.DataFrame, model: str) -> pd.DataFrame:
    """Split days into 5 equal groups by sentiment, then average the returns in each."""
    buckets = pd.qcut(data[model], 5, labels=False, duplicates="drop") + 1
    return data.groupby(buckets)[["ret_same", "ret_next"]].mean() * 100


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    news = pd.read_csv(DATA)
    print(f"All headlines: {len(news)}")
    news = filter_relevant(news)
    print(f"About their own company: {len(news)}")

    tickers = sorted(news["ticker"].unique())
    first = pd.to_datetime(news["published"], utc=True).min() - pd.Timedelta(days=10)
    print("Downloading prices...")
    prices = download_prices(tickers, first.strftime("%Y-%m-%d"))

    daily = daily_sentiment(news, prices.index)
    data = join_sentiment_returns(daily, daily_returns_long(prices))
    print(f"Stock-days with both news and returns: {len(data)}")

    all_days = correlation_table(data)
    all_days.insert(0, "days_used", "all")
    busy = correlation_table(data, MIN_HEADLINES)
    busy.insert(0, "days_used", f"{MIN_HEADLINES}+ headlines")
    table = pd.concat([all_days, busy], ignore_index=True)
    print("\nCorrelations:\n" + table.to_string(index=False))
    table.to_csv(RESULTS / "correlations.csv", index=False)

    quintiles = pd.concat(
        {model: quintile_returns(data, model) for model in ["finbert", "vader"]}, axis=1
    ).round(3)
    print("\nAverage return (%) by sentiment quintile (1 = most negative):\n" + quintiles.to_string())
    quintiles.to_csv(RESULTS / "quintile_returns.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    titles = {"ret_same": "Same-day return (reaction)", "ret_next": "Next-day return (prediction)"}
    for ax, target in zip(axes, ["ret_same", "ret_next"]):
        for offset, model in [(-0.2, "finbert"), (0.2, "vader")]:
            q = quintile_returns(data, model)[target]
            ax.bar(q.index + offset, q.values, width=0.4, label=model.upper())
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(titles[target])
        ax.set_xlabel("Sentiment quintile (1 = most negative, 5 = most positive)")
        ax.set_ylabel("Average return (%)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "quintile_returns.png", dpi=150)
    print("\nSaved results/ (correlations.csv, quintile_returns.csv, quintile_returns.png)")


if __name__ == "__main__":
    main()