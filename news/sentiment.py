"""Score headlines with FinBERT (finance-trained AI) and VADER (general word-list baseline)."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")


def load_news(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Combine every data/news_TICKER.csv into one table, dropping empty headlines."""
    files = sorted(data_dir.glob("news_*.csv"))
    if not files:
        raise FileNotFoundError("No news files found. Run fetch_news.py first.")
    news = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    news["headline"] = news["headline"].fillna("").astype(str)
    news = news[news["headline"].str.strip() != ""]
    return news.reset_index(drop=True)


def vader_scores(texts: list[str]) -> list[float]:
    """Score from -1 (negative) to +1 (positive) using VADER."""
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer

    nltk.download("vader_lexicon", quiet=True)
    analyzer = SentimentIntensityAnalyzer()
    return [analyzer.polarity_scores(t)["compound"] for t in texts]


def finbert_scores(texts: list[str], batch_size: int = 32) -> list[float]:
    """Score from -1 to +1 as P(positive) - P(negative), using FinBERT."""
    from transformers import pipeline

    classifier = pipeline(
        "text-classification", model="ProsusAI/finbert", top_k=None, truncation=True
    )
    scores = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for result in classifier(batch):
            probs = {r["label"].lower(): r["score"] for r in result}
            scores.append(probs.get("positive", 0.0) - probs.get("negative", 0.0))
        done = min(start + batch_size, len(texts))
        if done % 1000 < batch_size or done == len(texts):
            print(f"  FinBERT: {done}/{len(texts)} headlines scored")
    return scores