import pandas as pd
import pytest

from news.sentiment import load_news, vader_scores


def test_load_news_combines_files_and_drops_empty(tmp_path):
    pd.DataFrame({"ticker": ["AAPL", "AAPL"], "headline": ["Apple beats estimates", ""]}).to_csv(
        tmp_path / "news_AAPL.csv", index=False
    )
    pd.DataFrame({"ticker": ["MSFT"], "headline": ["Microsoft cuts jobs"]}).to_csv(
        tmp_path / "news_MSFT.csv", index=False
    )
    news = load_news(tmp_path)
    assert len(news) == 2
    assert set(news["ticker"]) == {"AAPL", "MSFT"}


def test_load_news_with_no_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_news(tmp_path)


def test_vader_gets_obvious_cases_right():
    good, bad = vader_scores(["Great amazing wonderful results", "Terrible awful disaster"])
    assert good > 0
    assert bad < 0