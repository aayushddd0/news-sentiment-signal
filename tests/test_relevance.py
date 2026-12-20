import pandas as pd

from news.relevance import filter_relevant, mentions_company


def test_matches_company_name():
    assert mentions_company("AAPL", "Apple's iPhone sales rise")


def test_ignores_word_inside_another_word():
    assert not mentions_company("AAPL", "Pineapple prices jump")


def test_rejects_unrelated_headline():
    assert not mentions_company("AMZN", "Netflix stock is down 25% in 2026")


def test_filter_keeps_only_relevant_rows():
    news = pd.DataFrame({
        "ticker": ["AAPL", "AAPL", "TSLA"],
        "headline": ["Apple beats estimates", "Berkshire earnings fell", "Tesla deliveries drop"],
    })
    assert filter_relevant(news)["headline"].tolist() == [
        "Apple beats estimates",
        "Tesla deliveries drop",
    ]