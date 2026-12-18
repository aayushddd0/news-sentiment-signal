"""Download company news headlines from Finnhub and save them to CSV."""

import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import finnhub
import pandas as pd
from dotenv import load_dotenv

DATA_DIR = Path("data")


def get_client() -> finnhub.Client:
    """Create a Finnhub client using the key stored in .env (never in code)."""
    load_dotenv()
    key = os.getenv("FINNHUB_API_KEY")
    if not key:
        raise RuntimeError("FINNHUB_API_KEY is missing. Add it to your .env file.")
    return finnhub.Client(api_key=key)


def fetch_headlines(
    client, ticker: str, start: date, end: date, chunk_days: int = 7, pause: float = 1.1
) -> pd.DataFrame:
    """Get all headlines for one ticker, one week at a time."""
    rows = []
    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=chunk_days - 1), end)
        articles = client.company_news(
            ticker, _from=current.isoformat(), to=chunk_end.isoformat()
        )
        for article in articles:
            rows.append({
                "id": article.get("id"),
                "ticker": ticker,
                "published": datetime.fromtimestamp(article["datetime"], tz=timezone.utc),
                "headline": article.get("headline", ""),
                "summary": article.get("summary", ""),
                "source": article.get("source", ""),
            })
        current = chunk_end + timedelta(days=1)
        time.sleep(pause)  # stay under the 60 calls/minute limit

    news = pd.DataFrame(rows)
    if news.empty:
        return news
    return news.drop_duplicates(subset="id").sort_values("published").reset_index(drop=True)


def fetch_and_save(client, tickers: list[str], start: date, end: date) -> None:
    """Download each ticker's news to data/news_TICKER.csv, skipping ones already saved."""
    DATA_DIR.mkdir(exist_ok=True)
    for ticker in tickers:
        path = DATA_DIR / f"news_{ticker}.csv"
        if path.exists():
            print(f"{ticker}: already downloaded, skipping")
            continue
        print(f"{ticker}: downloading...")
        news = fetch_headlines(client, ticker, start, end)
        news.to_csv(path, index=False)
        print(f"{ticker}: saved {len(news)} headlines")