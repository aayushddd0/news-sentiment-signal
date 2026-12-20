import pandas as pd
import pytest

from news.returns import daily_returns_long


def test_same_day_and_next_day_returns():
    prices = pd.DataFrame(
        {"AAPL": [100.0, 110.0, 99.0]},
        index=pd.DatetimeIndex(["2026-12-16", "2026-12-17", "2026-12-18"]),
    )
    returns = daily_returns_long(prices)
    row = returns.iloc[0]
    assert len(returns) == 1                      # first and last days have a missing return
    assert row["day"] == pd.Timestamp("2026-12-17")
    assert row["ret_same"] == pytest.approx(0.10)   # 100 -> 110
    assert row["ret_next"] == pytest.approx(-0.10)  # 110 -> 99