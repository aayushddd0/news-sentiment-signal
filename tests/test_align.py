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