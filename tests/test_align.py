import pandas as pd

from news.align import assign_trading_day

DAYS = pd.DatetimeIndex(["2026-12-17", "2026-12-18", "2026-12-21"])  # Thu, Fri, Mon


def test_news_before_close_counts_same_day():
    published = pd.Series(["2026-12-18 20:00:00+00:00"])  # 3pm Eastern Friday
    assert assign_trading_day(published, DAYS)[0] == pd.Timestamp("2026-12-18")


def test_news_after_close_rolls_to_next_trading_day():
    published = pd.Series(["2026-12-18 22:00:00+00:00"])  # 5pm Eastern Friday -> Monday
    assert assign_trading_day(published, DAYS)[0] == pd.Timestamp("2026-12-21")


def test_weekend_news_rolls_to_monday():
    published = pd.Series(["2026-12-19 15:00:00+00:00"])  # Saturday
    assert assign_trading_day(published, DAYS)[0] == pd.Timestamp("2026-12-21")


def test_daily_sentiment_averages_same_day_headlines():
    from news.align import daily_sentiment

    news = pd.DataFrame({
        "ticker": ["AAPL", "AAPL", "AAPL"],
        "published": [
            "2026-12-18 14:00:00+00:00",  # Friday morning
            "2026-12-18 18:00:00+00:00",  # Friday afternoon
            "2026-12-18 23:00:00+00:00",  # Friday evening -> Monday
        ],
        "headline": ["a", "b", "c"],
        "finbert": [0.8, 0.2, -0.6],
        "vader": [0.4, 0.0, -0.2],
    })
    daily = daily_sentiment(news, DAYS)
    friday = daily[daily["day"] == pd.Timestamp("2026-12-18")].iloc[0]
    assert friday["finbert"] == 0.5
    assert friday["n_headlines"] == 2
    assert len(daily) == 2  # Friday and Monday