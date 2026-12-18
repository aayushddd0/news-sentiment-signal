"""Download one year of headlines. Usage: python fetch_news.py"""

from datetime import date, timedelta

from news.fetch import fetch_and_save, get_client

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]

if __name__ == "__main__":
    end = date.today()
    start = end - timedelta(days=365)
    fetch_and_save(get_client(), TICKERS, start, end)