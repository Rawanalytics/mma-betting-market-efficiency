"""Returns of the same bets under Kalshi's fees.

Kalshi charges per contract on execution: taker 0.07 * P * (1 - P), maker
0.0175 * P * (1 - P) (fee schedule effective 2026-07-07). There are no Kalshi
prices for 2010-2026, so each scenario in EXECUTION_SCENARIOS assumes a price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .returns import N_SIM, _cluster_bootstrap_mean, simulated_p_value

__all__ = [
    "KALSHI_TAKER_RATE",
    "KALSHI_MAKER_RATE",
    "kalshi_fee",
    "EXECUTION_SCENARIOS",
    "scenario_cost",
    "scenario_returns",
    "fee_scenario_table",
    "breakeven_friction",
]

KALSHI_TAKER_RATE = 0.07     # kalshi.com/docs/kalshi-fee-schedule.pdf, effective 2026-07-07
KALSHI_MAKER_RATE = 0.0175


def kalshi_fee(price, rate: float = KALSHI_TAKER_RATE, multiplier: float = 1.0):
    """Kalshi trading fee per contract at `price` dollars (exact formula,
    no per-order rounding). Charged on execution; settlement is free."""
    price = np.asarray(price, dtype=float)
    return rate * multiplier * price * (1.0 - price)


# Each scenario has a label, a function from the bets table to the contract
# price, and a fee rate. p_basic is the de-vigged book probability (the "mid"),
# p_raw is the book price with the vig.
EXECUTION_SCENARIOS: dict[str, dict] = {
    "book_close": dict(
        label="Sportsbook, closing line (baseline)",
        price=lambda d: d["p_raw"].to_numpy(),
        fee_rate=0.0,
    ),
    "kalshi_mid_taker": dict(
        label="Kalshi taker at de-vigged mid",
        price=lambda d: d["p_basic"].to_numpy(),
        fee_rate=KALSHI_TAKER_RATE,
    ),
    "kalshi_spread1_taker": dict(
        label="Kalshi taker, mid + 1c half-spread",
        price=lambda d: np.minimum(d["p_basic"].to_numpy() + 0.01, 0.99),
        fee_rate=KALSHI_TAKER_RATE,
    ),
    "kalshi_spread2_taker": dict(
        label="Kalshi taker, mid + 2c half-spread",
        price=lambda d: np.minimum(d["p_basic"].to_numpy() + 0.02, 0.99),
        fee_rate=KALSHI_TAKER_RATE,
    ),
    "kalshi_mid_maker": dict(
        label="Kalshi maker at de-vigged mid",
        price=lambda d: d["p_basic"].to_numpy(),
        fee_rate=KALSHI_MAKER_RATE,
    ),
    "kalshi_raw_taker": dict(
        label="Kalshi taker at book price (worst case)",
        price=lambda d: d["p_raw"].to_numpy(),
        fee_rate=KALSHI_TAKER_RATE,
    ),
}


def scenario_cost(bets: pd.DataFrame, scenario: str) -> np.ndarray:
    """Cost of one contract under an execution scenario: the price plus the fee.
    A contract pays 1, so this is also the break-even probability of the bet."""
    spec = EXECUTION_SCENARIOS[scenario]
    price = np.asarray(spec["price"](bets), dtype=float)
    fee = kalshi_fee(price, rate=spec["fee_rate"]) if spec["fee_rate"] else 0.0
    return price + fee


def scenario_returns(bets: pd.DataFrame, scenario: str) -> np.ndarray:
    """Per-dollar return of staking $1 per bet under an execution scenario.
    Buy N = 1/(pi + fee) contracts at price pi and collect N if the side wins."""
    cost = scenario_cost(bets, scenario)
    won = bets["won"].to_numpy().astype(float)
    return won / cost - 1.0


def fee_scenario_table(
    bets: pd.DataFrame,
    scenarios=tuple(EXECUTION_SCENARIOS),
    n_boot: int = 4000,
    seed: int = 17,
    n_sim: int = N_SIM,
) -> pd.DataFrame:
    """ROI (mean per-dollar return) of the given bets under each execution scenario,
    with a fight-cluster bootstrap 95% CI and a one-sided p-value against ROI <= 0.
    The p-value is simulated under the null that every bet wins with probability
    equal to its cost per contract, so that the ROI is zero."""
    rows = []
    for name in scenarios:
        spec = EXECUTION_SCENARIOS[name]
        ret = scenario_returns(bets, name)
        lo, hi, _ = _cluster_bootstrap_mean(
            ret, bets["fight_id"].to_numpy(), n_boot=n_boot, seed=seed
        )
        roi = float(ret.mean())
        cost = scenario_cost(bets, name)
        # one independent draw per bet, as in exploit._p_roi_gt0
        p_gt0 = simulated_p_value(
            1.0 / cost - 1.0, cost, np.arange(len(bets)), roi,
            alternative="greater", n_sim=n_sim,
        )
        price = np.asarray(spec["price"](bets), dtype=float)
        fee = kalshi_fee(price, rate=spec["fee_rate"]) if spec["fee_rate"] else np.zeros_like(price)
        rows.append(
            {
                "scenario": name,
                "label": spec["label"],
                "n_bets": int(len(bets)),
                "mean_price": float(price.mean()),
                "mean_fee_per_contract": float(np.mean(fee)),
                "mean_fee_pct_of_stake": float(np.mean(fee / (price + fee))),
                "roi": roi,
                "ci_lo": lo,
                "ci_hi": hi,
                "p_roi_gt0": p_gt0,
                "total_profit_per_unit": float(ret.sum()),
            }
        )
    return pd.DataFrame(rows)


def breakeven_friction(bets: pd.DataFrame) -> dict:
    """Total friction (spread + fee, as a fraction of the de-vigged mid) that would erase
    the edge. With win rate q and cost c per contract, ROI = q/c - 1 is zero at c = q."""
    q_hat = float(bets["won"].mean())
    mid = float(bets["p_basic"].mean())
    raw = float(bets["p_raw"].mean())
    fee_at_mid = float(kalshi_fee(bets["p_basic"].to_numpy()).mean())
    return {
        "n_bets": int(len(bets)),
        "win_rate": q_hat,
        "mean_mid": mid,
        "mean_raw": raw,
        "edge_vs_mid": q_hat - mid,
        "edge_vs_raw": q_hat - raw,
        "breakeven_total_friction_pct_of_mid": q_hat / mid - 1.0,
        "kalshi_taker_fee_at_mid": fee_at_mid,
        "kalshi_taker_fee_at_mid_pct": fee_at_mid / mid,
        "residual_for_spread_cents": (q_hat - mid - fee_at_mid) * 100.0,
    }
