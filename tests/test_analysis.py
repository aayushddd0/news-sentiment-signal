import pandas as pd

from news.analysis import correlation_table, join_sentiment_returns


def test_join_keeps_only_matching_days():
    daily = pd.DataFrame({"ticker": ["AAPL", "AAPL"], "day": pd.to_datetime(["2026-12-17", "2026-12-18"])})
    returns = pd.DataFrame({"ticker": ["AAPL"], "day": pd.to_datetime(["2026-12-17"]), "ret_next": [0.01]})
    assert len(join_sentiment_returns(daily, returns)) == 1


def test_perfect_relationship_gives_correlation_one():
    data = pd.DataFrame({
        "finbert": [0.1, 0.2, 0.3, 0.4],
        "vader": [0.1, 0.2, 0.3, 0.4],
        "ret_same": [0.01, 0.02, 0.03, 0.04],
        "ret_next": [0.01, 0.02, 0.03, 0.04],
        "n_headlines": [5, 5, 5, 5],
    })
    table = correlation_table(data)
    assert (table["correlation"] == 1.0).all()