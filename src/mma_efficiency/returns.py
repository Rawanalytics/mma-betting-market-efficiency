"""Flat-bet returns by odds band and simple strategy backtests.

If de-vigged prices are true probabilities and the margin is proportional, a
flat 1-unit bet on any side has expected return 1/r - 1 (r = overround).
Confidence intervals resample whole fights (cluster bootstrap). The p-value of
a return comes from simulating the fights under the null (simulated_p_value).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

__all__ = [
    "ODDS_BANDS",
    "N_SIM",
    "simulated_p_value",
    "returns_by_band",
    "returns_trend_test",
    "backtest_rules",
    "cumulative_pnl",
]

# American-odds bands, favorites -> underdogs. The cut points are at
# half-integers so integer odds fall in the band that the label names.
ODDS_BANDS = [
    (-np.inf, -799.5, "-800 or shorter"),
    (-799.5, -499.5, "-799 to -500"),
    (-499.5, -299.5, "-499 to -300"),
    (-299.5, -199.5, "-299 to -200"),
    (-199.5, -139.5, "-199 to -140"),
    (-139.5, 99.5, "-139 to +99"),
    (99.5, 139.5, "+100 to +139"),
    (139.5, 199.5, "+140 to +199"),
    (199.5, 299.5, "+200 to +299"),
    (299.5, 499.5, "+300 to +499"),
    (499.5, np.inf, "+500 or longer"),
]


def band_label(odds: pd.Series) -> pd.Series:
    """Name of the ODDS_BANDS interval that contains each American price."""
    lab = pd.Series(pd.NA, index=odds.index, dtype="object")
    for lo, hi, name in ODDS_BANDS:
        lab[(odds >= lo) & (odds < hi)] = name
    return lab


def _cluster_bootstrap_mean(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 4000,
    seed: int = 7,
    alpha: float = 0.05,
):
    """Bootstrap CI for the mean of `values`, resampling cluster ids.
    Returns (lo, hi, boot_means)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    # sum and count of values per cluster
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), boot_means


# Number of simulated sets of fight results behind each p-value of a return.
N_SIM = 100_000


def simulated_p_value(
    win_return: np.ndarray,
    p_null: np.ndarray,
    fight_id: np.ndarray,
    observed: float,
    alternative: str = "two-sided",
    n_sim: int = N_SIM,
    seed: int = 23,
) -> float:
    """P-value for the mean return of a set of flat bets, simulated under the null.

    The null gives each bet a probability of winning, `p_null`. A bet returns
    `win_return` if it wins and -1 if it loses. Each simulation draws the result
    of every fight once. Fights are independent, and two bets on the same fight
    cannot both win. The p-value is the share of simulations whose mean return
    is at least as extreme as `observed`: at least as high for "greater", and
    for "two-sided" twice the smaller of the two tail shares, capped at 1. One
    is added to each count, so a p-value is never exactly zero.
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError("alternative must be 'two-sided' or 'greater'")
    win_return = np.asarray(win_return, dtype=float)
    p_null = np.asarray(p_null, dtype=float)
    n = len(win_return)
    uniq, inv = np.unique(np.asarray(fight_id), return_inverse=True)
    # The result of a fight is one uniform draw u. The bets on that fight take
    # consecutive slices [start, start + p) of the unit interval, so at most
    # one of them wins.
    start = pd.Series(p_null).groupby(inv).cumsum().to_numpy() - p_null
    if np.any(start + p_null > 1.0 + 1e-9):
        raise ValueError("the null probabilities of the bets on one fight sum to more than 1")
    payoff = win_return + 1.0
    rng = np.random.default_rng(seed)
    tol = 1e-9  # two simulations with the same winners must count as a tie
    n_low = n_high = done = 0
    chunk = max(1, min(n_sim, 4_000_000 // max(n, 1)))
    while done < n_sim:
        m = min(chunk, n_sim - done)
        u = rng.random((m, len(uniq)))[:, inv]
        wins = (u >= start) & (u < start + p_null)
        sim = wins.astype(float) @ payoff / n - 1.0
        n_low += int((sim <= observed + tol).sum())
        n_high += int((sim >= observed - tol).sum())
        done += m
    p_low = (n_low + 1) / (n_sim + 1)
    p_high = (n_high + 1) / (n_sim + 1)
    if alternative == "greater":
        return float(min(1.0, p_high))
    return float(min(1.0, 2 * min(p_low, p_high)))


def returns_by_band(
    sides: pd.DataFrame, n_boot: int = 4000, seed: int = 7, n_sim: int = N_SIM
) -> pd.DataFrame:
    """Mean flat-bet return per odds band with cluster-bootstrap CIs, the
    efficient-market benchmark 1/r - 1 for that band, and a two-sided p-value
    of the return against that benchmark."""
    d = sides.copy()
    d["band"] = band_label(d["odds"])

    rows = []
    for _, _, name in ODDS_BANDS:
        sub = d[d["band"] == name]
        if len(sub) == 0:
            continue
        lo, hi, _ = _cluster_bootstrap_mean(
            sub["ret"].to_numpy(), sub["fight_id"].to_numpy(), n_boot=n_boot, seed=seed
        )
        null_ret = float((1.0 / sub["overround"]).mean() - 1.0)
        mean_ret = float(sub["ret"].mean())
        # Two-sided p-value for H0: the de-vigged probabilities are the true
        # ones. Under H0 the expected return of the band is null_ret.
        p_null = simulated_p_value(
            sub["dec"].to_numpy() - 1.0,
            sub["p_basic"].to_numpy(),
            sub["fight_id"].to_numpy(),
            mean_ret,
            n_sim=n_sim,
        )
        rows.append(
            {
                "band": name,
                "n_bets": int(len(sub)),
                "mean_odds": float(sub["odds"].mean()),
                "implied_raw": float(sub["p_raw"].mean()),
                "implied_devig": float(sub["p_basic"].mean()),
                "win_rate": float(sub["won"].mean()),
                "mean_return": mean_ret,
                "ci_lo": lo,
                "ci_hi": hi,
                "vig_null_return": null_ret,
                "p_vs_vig_null": p_null,
            }
        )
    return pd.DataFrame(rows)


def returns_trend_test(sides: pd.DataFrame) -> dict:
    """OLS of flat-bet return on raw implied probability, SEs clustered by fight.
    A positive slope means shorter prices are better bets (favorite-longshot bias)."""
    X = sm.add_constant(sides[["p_raw"]].rename(columns={"p_raw": "implied_prob"}))
    res = sm.OLS(sides["ret"].to_numpy(), X).fit(
        cov_type="cluster", cov_kwds={"groups": sides["fight_id"].to_numpy()}
    )
    return {
        "slope": float(res.params["implied_prob"]),
        "slope_se": float(res.bse["implied_prob"]),
        "t_stat": float(res.tvalues["implied_prob"]),
        "p_value": float(res.pvalues["implied_prob"]),
        "n_sides": int(res.nobs),
    }


# Strategy backtests

def backtest_rules(sides: pd.DataFrame, n_boot: int = 4000, seed: int = 11) -> pd.DataFrame:
    """Flat 1-unit stake on every side that matches each rule, in date order: ROI,
    bootstrap CI, win rate and max drawdown. Closing lines; no bet limits or fees."""
    rules = {
        "All favorites": sides["is_favorite"],
        "All underdogs": sides["is_underdog"],
        "Heavy favorites (-300 or shorter)": sides["odds"] <= -300,
        "Moderate favorites (-299 to -105)": (sides["odds"] > -300) & (sides["odds"] < -100),
        "Moderate underdogs (+100 to +299)": (sides["odds"] >= 100) & (sides["odds"] < 300),
        "Heavy underdogs (+300 or longer)": sides["odds"] >= 300,
        "Extreme underdogs (+500 or longer)": sides["odds"] >= 500,
    }
    rows = []
    for name, mask in rules.items():
        sub = sides[mask].sort_values("date")
        if len(sub) == 0:
            continue
        lo, hi, _ = _cluster_bootstrap_mean(
            sub["ret"].to_numpy(), sub["fight_id"].to_numpy(), n_boot=n_boot, seed=seed
        )
        pnl = sub["ret"].cumsum()
        peak = pnl.cummax()
        rows.append(
            {
                "strategy": name,
                "n_bets": int(len(sub)),
                "total_staked": float(len(sub)),
                "total_profit": float(sub["ret"].sum()),
                "roi": float(sub["ret"].mean()),
                "roi_ci_lo": lo,
                "roi_ci_hi": hi,
                "win_rate": float(sub["won"].mean()),
                "max_drawdown": float((pnl - peak).min()),
            }
        )
    return pd.DataFrame(rows)


def cumulative_pnl(sides: pd.DataFrame, rules: dict[str, pd.Series]) -> pd.DataFrame:
    """Cumulative profit of 1-unit flat stakes for each rule, by bet number,
    with the date of each bet for plotting."""
    frames = []
    for name, mask in rules.items():
        sub = sides[mask].sort_values("date")
        frames.append(
            pd.DataFrame(
                {
                    "strategy": name,
                    "date": sub["date"].to_numpy(),
                    "bet_number": np.arange(1, len(sub) + 1),
                    "cum_profit": sub["ret"].cumsum().to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
