"""Score all headlines and save to data/scored_news.csv. Usage: python score_news.py"""

from news.sentiment import DATA_DIR, finbert_scores, load_news, vader_scores

OUTPUT = DATA_DIR / "scored_news.csv"

if __name__ == "__main__":
    news = load_news()
    headlines = news["headline"].tolist()
    print(f"Loaded {len(news)} headlines")

    print("Scoring with VADER...")
    news["vader"] = vader_scores(headlines)
    print("Scoring with FinBERT (first run downloads the model, about 400 MB)...")
    news["finbert"] = finbert_scores(headlines)
    news.to_csv(OUTPUT, index=False)
    print(f"\nSaved to {OUTPUT}")

    # Sanity check: do the two models agree?
    same_sign = ((news["vader"] > 0.05) == (news["finbert"] > 0.05)).mean()
    print(f"Correlation between models: {news['vader'].corr(news['finbert']):.2f}")
    print(f"Agree on positive vs. not: {same_sign:.0%}")

    
    print("\nMost POSITIVE headlines (FinBERT):")
    for _, row in news.nlargest(5, "finbert").iterrows():
        print(f"  {row['finbert']:+.2f}  {row['ticker']}  {row['headline'][:90]}")
    print("\nMost NEGATIVE headlines (FinBERT):")
    for _, row in news.nsmallest(5, "finbert").iterrows():
        print(f"  {row['finbert']:+.2f}  {row['ticker']}  {row['headline'][:90]}")

    disagree = news[(news["finbert"] < -0.5) & (news["vader"] > 0.3)]
    print(f"\nFinBERT says negative but VADER says positive ({len(disagree)} headlines). Examples:")
    for _, row in disagree.head(5).iterrows():
        print(f"  FinBERT {row['finbert']:+.2f} | VADER {row['vader']:+.2f} | {row['headline'][:80]}")