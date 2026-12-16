"""Compares Kalshi quotes with sportsbook odds for the fights in data/live_quotes.csv.

Each row is one fight: Kalshi bid and ask and the best and worst sportsbook
price, for both sides. "midweek" rows are snapshots taken several days before
the card. "close" rows use the last hourly Kalshi candle before the fight.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .odds import american_to_prob

__all__ = [
    "HEAVY_FAVORITE_CUTOFF",
    "load_quotes",
    "quote_gap_table",
    "summarize_gaps",
]

# Same cutoff as the walk-forward rule: a consensus price of -300 or shorter
# is a heavy favorite.
HEAVY_FAVORITE_CUTOFF = -300.0


def load_quotes(path: str | Path = "data/live_quotes.csv") -> pd.DataFrame:
    """Load the quotes file and check its columns and price ranges."""
    df = pd.read_csv(path, parse_dates=["snapshot_date", "card_date"])
    required = {
        "favorite", "underdog",
        "kalshi_fav_bid", "kalshi_fav_ask", "kalshi_dog_bid", "kalshi_dog_ask",
        "book_fav_best", "book_fav_worst", "book_dog_best", "book_dog_worst",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"live_quotes.csv is missing columns: {missing}")
    prices = df[["kalshi_fav_bid", "kalshi_fav_ask", "kalshi_dog_bid", "kalshi_dog_ask"]]
    if ((prices <= 0) | (prices >= 1)).any().any():
        raise ValueError("Kalshi prices must lie strictly inside (0, 1) dollars")
    # If the file has no horizon column, treat every row as midweek.
    if "horizon" not in df.columns:
        df["horizon"] = "midweek"
    bad = set(df["horizon"].unique()) - {"midweek", "close"}
    if bad:
        raise ValueError(f"unknown horizon labels: {bad}")
    return df


def _consensus_prob(best: pd.Series, worst: pd.Series) -> np.ndarray:
    """Raw implied probability of the consensus book price for one side: the midpoint
    of the implied probabilities of the best and worst price across books."""
    # Averaging probabilities avoids the jump in American odds at +100/-100.
    return 0.5 * (american_to_prob(best) + american_to_prob(worst))


def quote_gap_table(quotes: pd.DataFrame) -> pd.DataFrame:
    """Per-fight comparison of Kalshi prices with the de-vigged consensus. Adds
    gap_ask_cents and gap_mid_cents (Kalshi ask and mid minus the consensus, in cents)."""
    q = quotes.copy()

    fav_raw = _consensus_prob(q["book_fav_best"], q["book_fav_worst"])
    dog_raw = _consensus_prob(q["book_dog_best"], q["book_dog_worst"])
    booksum = fav_raw + dog_raw
    fav_devig = fav_raw / booksum  # proportional de-vig, as everywhere else

    kalshi_mid = 0.5 * (q["kalshi_fav_bid"] + q["kalshi_fav_ask"])

    q["consensus_fav_raw"] = fav_raw
    q["consensus_booksum"] = booksum
    q["consensus_fav_devig"] = fav_devig
    q["kalshi_fav_mid"] = kalshi_mid
    q["kalshi_spread_cents"] = 100 * (q["kalshi_fav_ask"] - q["kalshi_fav_bid"])
    q["gap_ask_cents"] = 100 * (q["kalshi_fav_ask"] - fav_devig)
    q["gap_mid_cents"] = 100 * (kalshi_mid - fav_devig)
    # Heavy favorite: the consensus raw probability is at least that of -300.
    # These are the fights the walk-forward rule would bet.
    q["is_heavy_favorite"] = fav_raw >= american_to_prob(HEAVY_FAVORITE_CUTOFF)
    return q


def summarize_gaps(gaps: pd.DataFrame) -> dict:
    """Mean gaps and spread for all fights and for the heavy favorites. If the table
    has more than one horizon, the same numbers are also given per horizon."""
    heavy = gaps[gaps["is_heavy_favorite"]]
    out = {
        "n_fights": int(len(gaps)),
        "n_cards": int(gaps["card_date"].nunique()),
        "n_heavy_favorites": int(len(heavy)),
        "mean_gap_ask_cents_all": float(gaps["gap_ask_cents"].mean()),
        "mean_gap_mid_cents_all": float(gaps["gap_mid_cents"].mean()),
        "mean_gap_ask_cents_heavy": float(heavy["gap_ask_cents"].mean()) if len(heavy) else float("nan"),
        "mean_gap_mid_cents_heavy": float(heavy["gap_mid_cents"].mean()) if len(heavy) else float("nan"),
        "mean_spread_cents": float(gaps["kalshi_spread_cents"].mean()),
        "mean_booksum": float(gaps["consensus_booksum"].mean()),
    }
    if "horizon" in gaps.columns and gaps["horizon"].nunique() > 1:
        out["by_horizon"] = {
            h: summarize_gaps(sub.drop(columns=["horizon"]))
            for h, sub in gaps.groupby("horizon", sort=True)
        }
    return out
