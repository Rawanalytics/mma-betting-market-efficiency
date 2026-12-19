# The Favorite-Longshot Bias in UFC Betting Odds

**Research question:** Do UFC closing odds misprice heavy favorites and longshots? And if they do, can a simple betting rule make money from it after the bookmaker's margin?

The favorite-longshot bias is a known pattern in betting markets: longshots win less often than their odds imply, and favorites win more often. I test for it in 6,904 UFC fights from March 2010 to March 2026 with closing moneyline odds. Then I test whether a rule built on it would have made money, first at the sportsbook and then under the fees of Kalshi, a prediction market.

## Result in brief

- **The odds are right in the middle and off at the tails.** I regress the outcome on the implied probability with the bookmaker's margin removed. If the odds were right the slope would be 1. It is 1.114 (standard error 0.035, p = 0.001). With Shin's method of removing the margin, which takes more of it out of longshots, the slope is 1.068 (p = 0.046).
- **Heavy underdogs lose far more than the margin.** Underdogs at +300 or longer were priced at 19.1% after removing the margin and won 14.0% of 1,219 bets. A flat bet lost 26.8% per bet at +300 to +499 (95% interval -37.4% to -15.3%) and 37.0% at +500 or longer (-59.7% to -12.4%). The margin alone costs about 3.4% per bet.
- **Heavy favorites do better than the margin implies.** Favorites at -300 or shorter returned +1.5% per bet over 1,804 bets (95% interval -0.7% to +3.6%).
- **A rule chosen on the early years made money on the later years, but not significantly.** On 2010 to 2017 I chose among eight cutoffs, and the choice was to bet every favorite at -300 or shorter. On 2018 to 2026 that rule returned +1.9% per bet over 975 bets (95% interval -1.2% to +4.7%, one-sided p = 0.11). With efficient odds it would have lost 4.0%. So the rule avoids the margin, but I cannot show that it makes a profit.
- **Public fighter statistics do not beat the closing odds.** On 1,882 fights from 2022 to 2026, a model with 17 career statistics and the market's probability has a log loss 0.003 below the market's own (95% interval -0.008 to +0.002). The statistics without the market are worse than the market.
- **Under Kalshi's fees the same bets look better, if Kalshi's price equals the sportsbooks' price without the margin.** In that case the 975 bets return +4.5% per bet (p = 0.002), and +3.3% at one cent above that price (p = 0.019). At the sportsbook's own price they return +0.6% (p = 0.35). These are scenarios. The dataset has no Kalshi prices.
- **Quotes on four cards put the real price in between.** For 49 fights on four UFC cards in 2026, the Kalshi ask for heavy favorites was 2.2 cents above the sportsbooks' price without the margin at midweek (8 fights) and 0.9 cents above it at the close (10 fights). Four cards are too few for an estimate.

The full write-up is in [`reports/report.md`](reports/report.md).

![Calibration by decile of implied probability](figures/calibration.png)

![Flat-bet return by odds band](figures/returns_by_band.png)

## Data

The fights come from the [Ultimate UFC Dataset](https://www.kaggle.com/datasets/mdabbert/ultimate-ufc-dataset) (Apache-2.0, also on [GitHub](https://github.com/shortlikeafox/ultimate_ufc_dataset)): UFC fights with closing American moneyline odds and each fighter's career statistics before the fight. I keep a fight if both sides have odds and the two implied probabilities sum to more than 1 and less than 1.25. That leaves 6,904 fights from 2010-03-21 to 2026-03-28. The 8 draws and no-contests among them are left out of the tests. The sample is UFC only.

The file is downloaded by `run_analysis.py` and is not in this repository. The source file is updated over time, so a new download can give slightly different numbers.

The second dataset is small: `data/live_quotes.csv` holds Kalshi's bid and ask and the best and worst sportsbook odds for 49 fights on four UFC cards in 2026. For two cards the quotes are a snapshot from midweek, a few days before the fights. For the other two the Kalshi price is the last hourly candle before the fight, taken from Kalshi's public price history, and the sportsbook odds are the closing ones.

## How the tests are set up

- **Probabilities.** American odds give an implied probability for each side. The two sum to more than 1, and the excess is the bookmaker's margin, 3.6% on average here. A flat bet at efficient odds then loses about 3.4%. I remove the margin in two ways: by dividing each side by the sum, and by Shin's (1993) method.
- **One fight, two prices.** Each fight gives two prices that are mirror images of each other. So the standard errors of the calibration test are clustered by fight, and every confidence interval for a return comes from a bootstrap that resamples whole fights (4,000 resamples).
- **The benchmark for a return.** With efficient odds a flat bet loses the margin and nothing more, at every price. A band of odds that loses much more or much less than that is mispriced.
- **The p-value of a return.** It comes from a simulation and not from the bootstrap. I draw the result of every fight 100,000 times under the null and count how often the simulated return is at least as extreme as the real one. For a band of odds the null is that the probabilities without the margin are the true ones. For the betting rule the null is that every bet wins with its break-even probability, so that its expected return is zero.
- **The betting rule.** The rule is chosen on fights before 2018 and scored on fights from 2018 on. Among eight cutoffs I take the one with the highest lower bound of the bootstrap interval.
- **Kalshi.** The fee per contract is 0.07 x P x (1 - P) for a taker, where P is the price. I apply it to the out-of-sample bets under several assumptions about the price.

## Repository structure

```
run_analysis.py      runs everything: download, tests, tables in results/, figures in figures/
src/mma_efficiency/  odds.py (odds and removing the margin), data.py (download and cleaning),
                     calibration.py, returns.py, exploit.py (the cutoffs and the walk-forward test),
                     costs.py (Kalshi fees), field.py (Kalshi quotes against sportsbook odds),
                     models.py (fighter statistics against the closing odds), plots.py
data/                live_quotes.csv, the quotes on four cards
results/             the tables and summary.json that run_analysis.py writes
figures/             the figures that run_analysis.py writes
reports/             report.md, the write-up
tests/               unit tests
```

## Setup

```
git clone https://github.com/Rawanalytics/mma-betting-market-efficiency.git
cd mma-betting-market-efficiency
pip install -r requirements.txt
python run_analysis.py
pytest
```

Python 3.10 or later. This is a study of historical closing odds. It is not betting advice.

## License

MIT, see [LICENSE](LICENSE). The dataset belongs to its authors and is under Apache-2.0.
