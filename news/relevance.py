"""Keep only headlines that actually mention the company they're filed under."""

import re

import pandas as pd

COMPANY_NAMES = {
    "AAPL": ["apple", "aapl", "iphone", "tim cook"],
    "MSFT": ["microsoft", "msft", "azure", "xbox", "satya nadella"],
    "NVDA": ["nvidia", "nvda", "jensen huang", "geforce"],
    "AMZN": ["amazon", "amzn", "aws", "andy jassy"],
    "TSLA": ["tesla", "tsla", "cybertruck"],
}


def mentions_company(ticker: str, headline: str) -> bool:
    """True if the headline contains one of the company's names as a whole word."""
    names = COMPANY_NAMES.get(ticker, [ticker.lower()])
    text = str(headline).lower()
    return any(re.search(rf"\b{re.escape(name)}\b", text) for name in names)


def filter_relevant(news: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose headline doesn't mention its own company."""
    keep = [mentions_company(t, h) for t, h in zip(news["ticker"], news["headline"])]
    return news[keep].reset_index(drop=True)