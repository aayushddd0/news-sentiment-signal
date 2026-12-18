from datetime import date

from news.fetch import fetch_headlines


class FakeClient:
    """Pretends to be Finnhub so tests run instantly, offline, with no key."""

    def __init__(self):
        self.calls = 0

    def company_news(self, ticker, _from, to):
        self.calls += 1
        return [
            {"id": 1, "datetime": 1765000000, "headline": "Same story", "summary": "", "source": "X"},
            {"id": self.calls + 100, "datetime": 1765000000 + self.calls, "headline": "New", "summary": "", "source": "Y"},
        ]


def test_fetches_one_call_per_week():
    client = FakeClient()
    fetch_headlines(client, "AAPL", date(2026, 1, 1), date(2026, 1, 21), pause=0)
    assert client.calls == 3  # 21 days = 3 weeks


def test_removes_duplicate_articles():
    news = fetch_headlines(FakeClient(), "AAPL", date(2026, 1, 1), date(2026, 1, 21), pause=0)
    assert (news["id"] == 1).sum() == 1  # same article from 3 calls kept once
    assert len(news) == 4                # 1 shared + 3 unique


def test_results_are_sorted_by_time():
    news = fetch_headlines(FakeClient(), "AAPL", date(2026, 1, 1), date(2026, 1, 21), pause=0)
    assert news["published"].is_monotonic_increasing