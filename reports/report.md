# The Favorite-Longshot Bias in UFC Betting Odds

## Summary

**Question.** Do UFC closing odds misprice heavy favorites and longshots? And if they do, can a simple betting rule make money from it?

**Answer.** The odds are mispriced at the tails, and the mispricing is large for longshots. A simple rule that bets heavy favorites did not lose the bookmaker's margin on later data, but I cannot show that it makes a profit.

- In 6,904 UFC fights from March 2010 to March 2026, longshots won less often than their odds implied and heavy favorites won more often. The slope of a calibration regression is 1.114 where correct odds would give 1 (p = 0.001).
- A flat bet on underdogs at +300 or longer lost 29.1% per bet. The bookmaker's margin alone explains a loss of about 3.4%.
- A rule chosen on 2010 to 2017 (bet every favorite at -300 or shorter) returned +1.9% per bet on 2018 to 2026. The 95% interval is -1.2% to +4.7%, so the profit is not statistically different from zero.
- A model with public fighter statistics did not predict better than the closing odds.
- Under the fees of Kalshi, a prediction market, the same bets would return +4.5% per bet if Kalshi's price equaled the sportsbooks' price without the margin. The data has no Kalshi prices for these fights, so this is a scenario. Quotes that were recorded on four cards in 2026 put Kalshi's price about 1 to 2 cents above that level for heavy favorites.

## 1. Question

The favorite-longshot bias is an old finding in betting markets. Griffith (1949) saw it in horse racing: bets on longshots lose more than bets on favorites. Thaler and Ziemba (1988) review the evidence. Snowberg and Wolfers (2010) compare two explanations, a taste for risk and a misjudgment of small probabilities, and find that the data favor the second. Shin (1993) gives a third: a bookmaker who faces bettors with inside information protects himself by shortening the odds on longshots.

I ask three things about UFC odds:

1. Is the bias there, and how large is it?
2. Does a rule built on it make money after the bookmaker's margin, on data the rule was not chosen on?
3. Would the answer change on a prediction market, where the cost is a fee and a spread in place of a margin?

## 2. Data

The fights come from the Ultimate UFC Dataset. It has UFC fights with the closing American moneyline odds of both fighters and each fighter's career statistics before the fight.

I keep a fight if both fighters have odds and the two implied probabilities sum to more than 1 and less than 1.25. The second condition removes rows where the odds look like an entry error. This leaves 6,904 fights from 2010-03-21 to 2026-03-28. Of these, 8 ended in a draw or a no-contest. They stay out of every test, so the tests use 6,896 fights.

Each fight gives two possible bets, one on each fighter. So the tests use 13,792 bets. The two bets on one fight are not independent: if one wins, the other loses. I account for this everywhere. Standard errors are clustered by fight, and every bootstrap resamples whole fights (4,000 resamples). The confidence interval of a return comes from that bootstrap. The p-value of a return comes from a simulation of the fights (Sections 5 and 8).

The second dataset is small. `data/live_quotes.csv` has quotes for 49 fights on four UFC cards in 2026: Kalshi's bid and ask for each fighter and the best and worst sportsbook odds for each fighter. Section 10 uses it.

## 3. From odds to probabilities

American odds of -300 mean a bet of 300 wins 100. Odds of +250 mean a bet of 100 wins 250. Each price has a break-even probability: 75.0% for -300 and 28.6% for +250.

The break-even probabilities of the two fighters sum to more than 1. The excess is the bookmaker's margin. In this sample the sum averages 1.036, a margin of 3.6%.

To compare prices with outcomes I first remove the margin. I do it in two ways.

- **Proportional.** Divide each side by the sum of the two. This is the usual method.
- **Shin (1993).** This method comes from a model where some bettors have inside information. It takes more of the margin out of the longshot's price than out of the favorite's. So it gives the favorite a higher probability than the proportional method does. If the bias is still there after Shin's method, it does not come from the way I removed the margin. I solve for Shin's parameter fight by fight. Its mean is 0.036.

If the odds were correct apart from a proportional margin, a flat bet on any fighter would lose the same amount on average: 1 divided by the sum, minus 1. That is about -3.4% here. This is the benchmark for the returns in Section 5.

## 4. Calibration

**The test.** I fit a logistic regression of the outcome (the fighter won or lost) on the log-odds of the implied probability. If the implied probabilities were correct, the slope would be 1. A slope above 1 means that outcomes are more extreme than prices: favorites win more often than priced, and longshots less often.

| Implied probability | Slope | Standard error | p-value for slope = 1 |
|---|---|---|---|
| Margin removed, proportional | 1.114 | 0.035 | 0.0012 |
| Margin removed, Shin | 1.068 | 0.034 | 0.046 |
| Margin left in | 1.063 | 0.034 | 0.061 |

The slope is above 1 in all three rows. It is clearly significant with the proportional method. With Shin's method it is smaller and close to the 5% line. That is what I expected, because Shin's method already moves the probabilities toward the favorite. With the margin left in, the slope is not significant at 5%.

**By decile.** The table groups the bets by implied probability (proportional method) and compares it with how often the bets won. When both fighters of an even fight fall in the same group, I keep one of them, so the groups hold 13,672 bets. The last column is the p-value of an exact binomial test, adjusted for the ten tests with the Benjamini-Hochberg method.

| Implied probability | Bets | Mean implied | Won | Adjusted p-value |
|---|---|---|---|---|
| 0.0 to 0.1 | 20 | 8.8% | 0.0% | 0.314 |
| 0.1 to 0.2 | 601 | 16.3% | 12.8% | 0.051 |
| 0.2 to 0.3 | 1,616 | 25.4% | 22.0% | 0.009 |
| 0.3 to 0.4 | 2,341 | 35.1% | 35.5% | 0.697 |
| 0.4 to 0.5 | 2,198 | 44.3% | 45.6% | 0.314 |
| 0.5 to 0.6 | 2,318 | 55.4% | 54.1% | 0.314 |
| 0.6 to 0.7 | 2,341 | 64.9% | 64.5% | 0.697 |
| 0.7 to 0.8 | 1,622 | 74.6% | 77.9% | 0.009 |
| 0.8 to 0.9 | 595 | 83.7% | 87.6% | 0.035 |
| 0.9 to 1.0 | 20 | 91.2% | 100.0% | 0.314 |

Between 0.3 and 0.7 the odds are close to the outcomes. Below 0.3 the fighters won 3 to 4 points less often than priced, and above 0.7 they won 3 to 4 points more often. The two outer groups have 20 bets each and say little.

![Calibration by decile of implied probability](../figures/calibration.png)

A second table with groups of equal size (`results/calibration_buckets_equal_count.csv`) shows the same pattern.

## 5. Returns by odds band

Calibration is in probabilities. A bettor cares about returns. The table gives the return of a flat bet of one unit on every fighter in a band of odds. The benchmark is the return that the margin alone would give in that band. The p-value tests the return against that benchmark.

The p-value comes from a simulation. I assume that the probabilities with the margin removed (proportional method) are the true ones. Then every band is expected to return its benchmark. I draw the winner of every fight 100,000 times and compute the return of the band in each draw. The p-value is two-sided. I take the share of draws with a return at or above the real one and the share with a return at or below it, and I double the smaller of the two. A longshot bet loses most of the time and wins a large amount, so its return is far from a normal distribution. The simulation does not assume one.

| Odds | Bets | Won | Return per bet | 95% interval | Margin only | p-value |
|---|---|---|---|---|---|---|
| -800 or shorter | 175 | 90.9% | -0.3% | -5.2% to +4.2% | -3.7% | 0.23 |
| -799 to -500 | 408 | 88.0% | +2.8% | -0.8% to +6.5% | -3.5% | 0.003 |
| -499 to -300 | 1,221 | 79.5% | +1.2% | -1.6% to +4.2% | -3.3% | 0.003 |
| -299 to -200 | 1,806 | 68.6% | -2.5% | -5.5% to +0.6% | -3.5% | 0.54 |
| -199 to -140 | 2,050 | 58.5% | -5.6% | -8.9% to -2.3% | -3.2% | 0.17 |
| -139 to +99 | 1,576 | 51.1% | -5.9% | -9.3% to -2.6% | -3.9% | 0.24 |
| +100 to +139 | 1,746 | 45.8% | -0.4% | -5.5% to +4.6% | -3.6% | 0.22 |
| +140 to +199 | 2,054 | 37.0% | -2.5% | -8.1% to +3.2% | -3.2% | 0.78 |
| +200 to +299 | 1,537 | 28.1% | -5.4% | -13.0% to +2.4% | -3.3% | 0.59 |
| +300 to +499 | 937 | 15.6% | -26.8% | -37.4% to -15.3% | -3.2% | below 0.001 |
| +500 or longer | 282 | 8.9% | -37.0% | -59.7% to -12.4% | -3.5% | 0.017 |

The middle bands lose about what the margin costs. The two longshot bands lose 27% and 37% per bet, far more than the margin. Two of the three favorite bands at -300 or shorter return more than the margin implies, and their returns are a little above zero. The p-values are not adjusted for the eleven bands. A Bonferroni adjustment for eleven tests puts the limit at 0.05 / 11 = 0.0045. The +300 to +499 band and the two favorite bands pass it. The +500 or longer band does not: it has 282 bets and a p-value of 0.017.

A regression of the return on the implied probability, over all 13,792 bets, has a slope of 0.258 (standard error 0.068, p = 0.0002). So a price that is 10 points more likely returns about 2.6 points more per bet.

![Flat-bet return by odds band](../figures/returns_by_band.png)

Grouped more coarsely, over the whole sample:

| Rule | Bets | Return per bet | 95% interval | Won |
|---|---|---|---|---|
| All favorites | 6,776 | -2.9% | -4.5% to -1.2% | 66.6% |
| All underdogs | 6,776 | -7.6% | -10.9% to -4.3% | 33.4% |
| Heavy favorites (-300 or shorter) | 1,804 | +1.5% | -0.7% to +3.6% | 82.5% |
| Heavy underdogs (+300 or longer) | 1,219 | -29.1% | -39.0% to -18.9% | 14.0% |

The heavy underdogs were priced at 19.1% after removing the margin and won 14.0% of the time.

These are returns on the whole sample, and I looked at the whole sample to find them. Section 8 tests a rule on data it was not chosen on.

## 6. Is the bias going away?

If bettors or bookmakers had learned, the slope of Section 4 would move toward 1 over time. It does not.

| Period | Fights | Slope | Standard error | p-value for slope = 1 |
|---|---|---|---|---|
| 2010 to 2015 | 2,171 | 1.027 | 0.058 | 0.645 |
| 2016 to 2020 | 2,352 | 1.114 | 0.064 | 0.076 |
| 2021 to 2026 | 2,373 | 1.206 | 0.061 | 0.0008 |

The estimate is largest in the latest period. I did not test whether the periods differ from each other, so I only say that the bias has not faded.

## 7. Do public fighter statistics beat the closing odds?

A second form of the question: is there public information that the odds leave out? I test this with the career statistics in the dataset.

**Setup.** One row per fight, with the favorite as the reference. The features are 17 differences between the favorite and the underdog (age, height, reach, wins, losses, current win and losing streaks, longest win streak, rounds fought, title bouts, wins by knockout and by submission, significant strikes landed and their accuracy, takedowns landed and their accuracy, submission attempts) and a flag for title bouts. I fit on fights before 2022 and score on the 1,882 fights from 2022 on. The measure is the log loss, compared with the log loss of the market's own probability (proportional method). The interval comes from a paired bootstrap over the test fights.

| Model | Log loss | Brier score | AUC | Log loss minus market | 95% interval |
|---|---|---|---|---|---|
| Market probability | 0.5878 | 0.2013 | 0.642 | | |
| Statistics only, logistic regression | 0.6056 | 0.2081 | 0.583 | +0.0178 | +0.0090 to +0.0266 |
| Statistics and market, logistic regression | 0.5851 | 0.2006 | 0.645 | -0.0027 | -0.0075 to +0.0021 |
| Statistics and market, gradient boosting | 0.5978 | 0.2062 | 0.634 | +0.0100 | -0.0004 to +0.0202 |

The statistics alone are worse than the market. Adding them to the market's probability lowers the log loss by 0.003 in the logistic model, and the interval includes zero. Boosting is worse than the market.

I also bet with the logistic model that has both inputs: one unit on a fighter whenever the model's probability gives a positive expected value at the real price, for several minimum sizes of that expected value.

| Minimum expected value | Bets | Return per bet | 95% interval |
|---|---|---|---|
| above 0 | 1,220 | -0.8% | -6.2% to +4.7% |
| above 2% | 911 | +0.5% | -6.0% to +7.1% |
| above 5% | 565 | +0.2% | -8.5% to +9.4% |
| above 10% | 251 | +1.8% | -12.2% to +16.1% |

None of these differs from zero. This tests 17 career statistics, not all public information. A model with more detailed data could do better.

## 8. A betting rule, tested forward

Sections 4 and 5 suggest one rule: bet heavy favorites. To test it without choosing the rule on the data that scores it, I split the sample at 2018-01-01.

**Choosing the rule.** The candidates are "bet one unit on every favorite at this price or shorter" for eight cutoffs: -150, -200, -250, -300, -400, -500, -600 and -800. On the fights before 2018 I compute the return of each and its 95% bootstrap interval. I take the cutoff with the highest lower bound of the interval. That favors a rule with a steady return over one with a high return on few bets. The choice is -300: 829 bets, a return of +1.0% per bet, interval -2.3% to +4.2%.

**The test.** On the fights from 2018 to March 2026 the rule makes 975 bets.

| | Bets | Return per bet | 95% interval | One-sided p-value | Margin only |
|---|---|---|---|---|---|
| 2010 to 2017 (rule chosen here) | 829 | +1.0% | -2.3% to +4.2% | | |
| 2018 to 2026 (test) | 975 | +1.9% | -1.2% to +4.7% | 0.11 | -4.0% |

The one-sided p-value asks how often bets with no edge would do this well. I simulate the 975 bets 100,000 times. In the simulation each bet wins with its break-even probability, so its expected return is zero. The p-value is the share of simulations with a return at least as high as the real one.

The rule won 18.1 units on 975 bets of one unit. With correct odds these bets would have lost 4.0% each. So the rule did much better than the margin implies, in the direction the bias predicts. But the interval includes zero and the p-value is 0.11. I cannot say that the rule makes money.

For reference, the same eight cutoffs on the whole sample:

| Rule | Bets | Return per bet | 95% interval | One-sided p-value |
|---|---|---|---|---|
| -150 or shorter | 5,240 | -2.1% | -3.8% to -0.4% | 0.99 |
| -200 or shorter | 3,610 | -0.5% | -2.4% to +1.3% | 0.71 |
| -250 or shorter | 2,499 | +0.4% | -1.7% to +2.4% | 0.36 |
| -300 or shorter | 1,804 | +1.5% | -0.7% to +3.6% | 0.10 |
| -400 or shorter | 1,008 | +1.5% | -1.1% to +4.0% | 0.13 |
| -500 or shorter | 583 | +1.9% | -1.1% to +4.9% | 0.11 |
| -600 or shorter | 375 | +1.5% | -2.0% to +4.7% | 0.21 |
| -800 or shorter | 175 | -0.3% | -5.3% to +4.3% | 0.59 |

No cutoff has a return above zero at the 5% level. The -150 rule has a return below zero, and its interval does not include zero. The mirror rules for underdogs all lose, for example -11.5% per bet at +150 or longer and -37.0% at +500 or longer (`results/threshold_sweep.csv`).

## 9. The same bets under Kalshi's fees

At a sportsbook the cost of a bet is the margin inside the price. On Kalshi a contract on a fighter pays 1 dollar if he wins. The cost is a fee on each trade and the spread between bid and ask. Kalshi's fee schedule (the version effective 2026-07-07) charges a taker 0.07 x P x (1 - P) per contract, where P is the price in dollars. A maker pays 0.0175 x P x (1 - P). The fee is highest at a price of 50 cents and small for heavy favorites.

The dataset has no Kalshi prices for these fights. So I cannot test the rule on Kalshi. I can only ask what the 975 test bets of Section 8 would have returned under an assumed price. Each scenario stakes one dollar per bet: it buys 1 / (price + fee) contracts.

| Assumed price | Mean price | Fee, share of stake | Return per bet | 95% interval | One-sided p-value |
|---|---|---|---|---|---|
| Sportsbook closing price, no fee (Section 8) | 81.6 cents | 0.0% | +1.9% | -1.2% to +4.7% | 0.11 |
| Taker at the sportsbooks' price without the margin | 78.3 cents | 1.5% | +4.5% | +1.4% to +7.4% | 0.002 |
| Taker, 1 cent above it | 79.3 cents | 1.4% | +3.3% | +0.2% to +6.1% | 0.019 |
| Taker, 2 cents above it | 80.3 cents | 1.4% | +2.1% | -1.0% to +4.9% | 0.091 |
| Maker at the sportsbooks' price without the margin | 78.3 cents | 0.4% | +5.7% | +2.5% to +8.6% | below 0.001 |
| Taker at the sportsbook's price | 81.6 cents | 1.3% | +0.6% | -2.4% to +3.3% | 0.35 |

The first row repeats Section 8. The p-values are simulated as in Section 8. Here a bet with no edge wins with a probability equal to its cost per contract, the price plus the fee.

Everything depends on the assumed price. If Kalshi traded at the sportsbooks' price without the margin, the rule would return +4.5% per bet after the fee. Each cent above that price takes away about 1.2 points. At the sportsbook's own price nothing significant is left.

The break-even point says the same in one number. The 975 favorites won 83.2% of the time. Their mean price without the margin is 78.3 cents, and their mean sportsbook price is 81.6 cents. So they won 4.9 points more often than the price without the margin implies. The taker fee at that price is 1.2 cents per contract. That leaves 3.7 cents per contract for the spread and for any distance between Kalshi's price and the sportsbooks' price without the margin.

The maker row assumes that every resting order is filled at its price. Resting orders tend to be filled when the price is about to move against them, and I did not model that. So the maker row is the most optimistic one.

## 10. Kalshi quotes on four cards

Section 9 needs one number that the historical data cannot give: where Kalshi's price sits relative to the sportsbooks' price without the margin. `data/live_quotes.csv` has quotes for 49 fights on four UFC cards in 2026.

- **Two cards at midweek** (UFC Fight Night Shanghai and UFC Vegas 123). Each row is a snapshot of Kalshi's bid and ask and of the sportsbook odds, dated a few days before the fights (2026-08-24 and 2026-10-28).
- **Two cards at the close** (UFC 331 and UFC Fight Night Edmonton). The Kalshi price is the last hourly candle before the fight, from Kalshi's public price history. The sportsbook odds are the closing ones.

For each fighter the file has the best and the worst sportsbook price. I take the midpoint of the two in probability as the sportsbooks' price and remove the margin proportionally. The gap is the Kalshi ask for the favorite minus that probability, in cents. A heavy favorite is one with a sportsbook price of -300 or shorter, as in the rule of Section 8.

| | Midweek | Close |
|---|---|---|
| Fights | 24 | 25 |
| Heavy favorites | 8 | 10 |
| Ask above the price without the margin, heavy favorites | 2.2 cents | 0.9 cents |
| Mid above the price without the margin, heavy favorites | 1.6 cents | 0.4 cents |
| Ask above the price without the margin, all fights | 1.7 cents | 0.9 cents |
| Kalshi spread, all fights | 1.2 cents | 1.0 cents |
| Sum of the sportsbooks' implied probabilities | 1.046 | 1.048 |

At the close a taker paid about 0.9 cents above the price without the margin for a heavy favorite. That is near the "1 cent above" row of Section 9. At midweek the gap was 2.2 cents, near the "2 cents above" row, which is not significant.

This is 18 heavy favorites on four cards. It shows where the real price may sit, and it is not an estimate. Four more cautions:

- The sportsbooks' price is the midpoint of the best and worst price, not an average over all books.
- The closing Kalshi quote is an hourly candle, not the last trade before the fight.
- The midweek cards and the closing cards are different cards. So the difference between the two columns can come from the cards and not from the timing.
- I checked the Kalshi quotes against Kalshi's public hourly price history on 2026-12-16. All 49 fights agree to within 1 cent. I did not check the sportsbook odds against a second source.

## 11. Limitations

- **One promotion and one source of odds.** The sample is UFC only. I did not check the closing odds against a second source.
- **One price per fighter.** The returns assume that the closing price was available for the full stake. Real bettors face limits. They can also shop for the best price across books, which would raise the returns, and I did not model either.
- **The profit of the rule is not significant.** The rule beat the margin on the test years, but its return is not statistically above zero (Section 8).
- **One split.** I chose 2018-01-01 as the split date and did not try other dates.
- **The Kalshi results are scenarios.** They price historical bets at assumed prices. The quotes of Section 10 cover 49 fights.
- **Many tests.** The report has several tables of tests. The result for longshots at +300 to +499 is too strong to be an accident of that. The result for +500 or longer rests on 282 bets and does not pass an adjustment for the eleven bands of Section 5. The results for favorites are small.
- **The statistics model is simple.** Section 7 tests 17 career statistics. It does not show that no public information beats the odds.
- **The data file changes.** The source file is updated over time. A new download can give slightly different numbers from the ones here. The numbers in this report are the ones in `results/`.

## 12. References

- Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*.
- Griffith, R. M. (1949). Odds adjustments by American horse-race bettors. *American Journal of Psychology*.
- Kalshi. Fee schedule, effective 2026-07-07. kalshi.com/docs/kalshi-fee-schedule.pdf
- Shin, H. S. (1993). Measuring the incidence of insider trading in a market for state-contingent claims. *Economic Journal*.
- Snowberg, E., and Wolfers, J. (2010). Explaining the favorite-long shot bias: is it risk-love or misperceptions? *Journal of Political Economy*.
- Thaler, R. H., and Ziemba, W. T. (1988). Anomalies: parimutuel betting markets: racetracks and lotteries. *Journal of Economic Perspectives*.
- Ultimate UFC Dataset. kaggle.com/datasets/mdabbert/ultimate-ufc-dataset (Apache-2.0).
