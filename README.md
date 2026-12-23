# News Sentiment Signal

**Question:** Does the sentiment of financial news headlines line up with stock returns,
and can it predict the next day's return?

**Short answer:** Prices react to news the same day, and a finance-trained AI model (FinBERT)
captures that while a general-purpose one (VADER) doesn't. But sentiment does **not** predict
next-day returns: the news is already priced in.

## Pipeline
1. **Fetch:** 1 year of company news for AAPL, MSFT, NVDA, AMZN, TSLA from the Finnhub API
   (week-by-week requests, rate limiting, caching, deduplication)
2. **Score:** every headline with FinBERT (finance-trained BERT) and VADER (general word-list baseline),
   each mapped to a -1 to +1 scale
3. **Filter:** keep only headlines that actually name the company (whole-word regex match)
4. **Align:** move news published after the 4pm Eastern close, or on weekends/holidays, to the next
   trading day (prevents look-ahead bias; uses binary search over trading days)
5. **Aggregate:** average sentiment per stock per trading day
6. **Test:** correlate with same-day and next-day returns, with p-values and quintile analysis

## Data quality finding
Of **61,681** headlines Finnhub returned, only **22,359 (36%)** actually mention the company they're
filed under. The rest are related-market news (e.g. "Netflix stock is down 25%" filed under AMZN).
Without this filter, two-thirds of the data would be noise.

## FinBERT vs. VADER
The two models correlate only **0.35** and agree on positive vs. not just **62%** of the time.
VADER reacts to individual words, while FinBERT understands financial context:

| Headline | FinBERT | VADER |
|---|---|---|
| Apple's Rival Masimo Sees Quality Score Plummet Despite $634 Million Patent Win | -0.96 | +0.59 |
| QQQ: Ignore The Strong GDP Print, Sales Growth Is Falling Fast | -0.96 | +0.42 |
| Stocks Pull Back Early Gains. S&P 500 Slips Below Record Level. | -0.90 | +0.34 |

## Results (1,015 stock-days)

| Days used | Model | Same-day correlation | p-value | Next-day correlation | p-value |
|---|---|---|---|---|---|
| All | **FinBERT** | **0.149** | **< 0.0001** | 0.009 | 0.77 |
| All | VADER | 0.012 | 0.71 | 0.059 | 0.06 |
| 5+ headlines | **FinBERT** | **0.195** | **< 0.0001** | 0.015 | 0.66 |
| 5+ headlines | VADER | 0.045 | 0.19 | 0.033 | 0.35 |

Average return by FinBERT sentiment quintile:

| Quintile | Same-day return | Next-day return |
|---|---|---|
| 1 (most negative) | -0.60% | -0.02% |
| 2 | -0.08% | -0.21% |
| 3 | +0.26% | +0.32% |
| 4 | +0.08% | -0.27% |
| 5 (most positive) | +0.47% | -0.02% |

![Quintile returns](results/quintile_returns.png)

## What I learned
- **Domain-specific models matter.** FinBERT's sentiment clearly lines up with same-day price moves
  (stronger on busy news days, 0.20), while VADER's barely does. General sentiment tools misread
  finance language like "fell," "beats," or "slips."
- **Reacting is not predicting.** The same-day link is strong, but next-day returns show no pattern,
  consistent with markets pricing news in quickly. A strategy that trades on yesterday's headlines
  wouldn't have worked here.
- **Be careful with "significant" results.** VADER's next-day p-value of 0.06 looks tempting, but
  with 8 tests, one borderline result is expected by chance.
- **Correlation isn't causation.** Some same-day correlation is reverse causality: many headlines
  describe a price move that already happened ("shares fall 3%").

## Limitations and next steps
- Only 5 large, heavily covered stocks over 1 year. Smaller companies may react more slowly to news.
- Daily data hides intraday timing. Minute-level prices could show how fast news is priced in.
- Next: filter out headlines that just report price moves, test smaller stocks, and try
  intraday returns.

## Run it
pip install -r requirements.txt
Add FINNHUB_API_KEY=your_key to a .env file
python fetch_news.py      # download headlines (~10 min)
python score_news.py      # FinBERT + VADER scoring
python run_analysis.py    # results and chart
python -m pytest          # 17 tests, run offline with a mocked API