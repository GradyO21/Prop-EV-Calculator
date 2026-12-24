"""Odds conversion, vig removal, Kelly sizing and the bet tracker."""

import os
import json
import time
import unicodedata
import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.optimize as opt
import scipy.special as sp
from typing import Dict, Any, Tuple, Optional, List, Union

from .players import normalize_pid_str


def validate_american_odds(odds, label="Odds") -> float:
    odds_val = float(odds)
    if abs(odds_val) < 100.0 or np.isnan(odds_val) or np.isinf(odds_val):
        raise ValueError(f"{label} ({odds}) is invalid: American odds must be finite and <= -100 or >= +100.")
    return odds_val


def american_to_implied_prob(odds) -> float:
    odds_val = validate_american_odds(odds)
    if odds_val < 0:
        return abs(odds_val) / (abs(odds_val) + 100.0)
    return 100.0 / (odds_val + 100.0)


def prob_to_american_odds(prob) -> str:
    p = float(np.clip(prob, 1e-4, 1.0 - 1e-4))
    if abs(p - 0.5) < 1e-6:
        return "+100"
    if p > 0.5:
        amer = -100.0 * (p / (1.0 - p))
        return f"{int(round(amer))}"
    amer = 100.0 * ((1.0 - p) / p)
    return f"+{int(round(amer))}"


def compute_market_overround(over_odds, under_odds) -> float:
    """
    Returns the sportsbook overround (vigorish margin = raw_prob_over + raw_prob_under - 1.0).
    Used to weight market efficiency dynamically by market liquidity/tightness.
    """
    raw_o = american_to_implied_prob(over_odds)
    raw_u = american_to_implied_prob(under_odds)
    return float(max(0.0, (raw_o + raw_u) - 1.0))


def devig_market(over_odds, under_odds, method="shin_power") -> Tuple[float, float]:
    """
    Removes sportsbook vigorish from a two-way market.
    Supports 'shin_power' (hybrid blend of exact Shin, power, & probit devigging that
    minimizes two-way prop tail & recreational-Over shading bias), 'shin', 'power',
    'probit', 'additive', and 'multiplicative'.
    """
    valid_methods = {"shin_power", "shin", "power", "probit", "multiplicative", "additive"}
    if method not in valid_methods:
        raise ValueError(f"Unsupported devig method '{method}'. Choose from {sorted(valid_methods)}.")

    raw_o = american_to_implied_prob(over_odds)
    raw_u = american_to_implied_prob(under_odds)
    book_sum = raw_o + raw_u
    if book_sum <= 1.0 + 1e-6 or method == "multiplicative":
        return raw_o / book_sum, raw_u / book_sum

    if method == "additive":
        overround = book_sum - 1.0
        p_o = float(np.clip(raw_o - 0.5 * overround, 1e-4, 1.0 - 1e-4))
        return p_o, 1.0 - p_o

    overround = book_sum - 1.0
    diff_p = raw_o - raw_u
    denom_shin = max(1e-6, 4.0 * overround * (1.0 + overround) - (diff_p ** 2) * ((1.0 + overround) ** 2))
    z_shin = float(np.clip((overround - 1.0 + np.sqrt(max(0.0, (1.0 - overround) ** 2 + 0.25 * denom_shin))) / max(1e-6, book_sum), 0.0, 0.25))
    p_shin_o = (np.sqrt(z_shin ** 2 + 4.0 * (1.0 - z_shin) * (raw_o ** 2) / book_sum) - z_shin) / (2.0 * (1.0 - z_shin))
    p_shin_u = (np.sqrt(z_shin ** 2 + 4.0 * (1.0 - z_shin) * (raw_u ** 2) / book_sum) - z_shin) / (2.0 * (1.0 - z_shin))
    p_shin = float(p_shin_o / max(1e-6, p_shin_o + p_shin_u))
    if method == "shin":
        return p_shin, 1.0 - p_shin

    z_o = stats.norm.ppf(np.clip(raw_o, 1e-6, 1.0 - 1e-6))
    z_u = stats.norm.ppf(np.clip(raw_u, 1e-6, 1.0 - 1e-6))
    shift = 0.5 * (z_o + z_u)
    p_probit = float(stats.norm.cdf(z_o - shift))

    if method == "probit":
        return p_probit, 1.0 - p_probit

    try:
        k = opt.brentq(lambda exp_k: (raw_o ** exp_k) + (raw_u ** exp_k) - 1.0, 1.0, 100.0, xtol=1e-8)
        p_power = float(raw_o ** k)
    except Exception:
        p_power = raw_o / book_sum

    if method == "power":
        return p_power, 1.0 - p_power

    p_o = 0.40 * p_power + 0.35 * p_probit + 0.25 * p_shin
    return float(p_o), float(1.0 - p_o)


def exact_kelly_fraction(
    p_win: float,
    p_push: float,
    decimal_net_odds: float,
    fraction: float = 0.25,
    prob_std_error: float = 0.0
) -> float:
    """
    Computes exact Baker-McHale (2013) epistemic-uncertainty-shrunk Kelly fraction
    for a push-capable wager WITHOUT double-penalizing sigma_ev in the numerator:
      f* = fraction * (ev / (b * (1 - p_push))) * (ev^2 / (ev^2 + (b + 1)^2 * sigma_p^2))
    gated by a positive conservative lower-bound EV check (ev - 0.50 * sigma_ev > 0).
    """
    p_loss = max(0.0, 1.0 - p_win - p_push)
    denom = decimal_net_odds * max(1e-6, 1.0 - p_push)
    ev = (p_win * decimal_net_odds) - p_loss
    sigma_ev = float(prob_std_error) * (decimal_net_odds + 1.0)
    conservative_ev = ev - 0.50 * sigma_ev
    if conservative_ev <= 0.0 or ev <= 0.0:
        return 0.0
    baker_mchale_shrinkage = (ev ** 2) / ((ev ** 2) + (sigma_ev ** 2) + 1e-12)
    gate_ramp = float(np.clip(conservative_ev / max(1e-6, ev), 0.25, 1.0))
    return max(0.0, (ev / denom) * fraction * baker_mchale_shrinkage * (0.50 + 0.50 * gate_ramp))


def build_bet_key(player_id, game_date, book="DEFAULT", prop_line=None) -> str:
    pid_clean = normalize_pid_str(player_id)
    date_clean = str(pd.Timestamp(game_date).date()) if pd.notna(game_date) and str(game_date) != "N/A" else "UNKNOWN_DATE"
    book_clean = str(book).strip().upper() if book else "DEFAULT"
    if prop_line is not None:
        return f"{pid_clean}|{date_clean}|{book_clean}|{float(prop_line):.1f}"
    return f"{pid_clean}|{date_clean}|{book_clean}"


def clv_logger(result_dict, filepath="bet_tracker.csv") -> None:
    """
    Logs or updates a bet evaluation record keyed by BET_KEY while preserving
    any previously settled closing-line or actual-points fields on upsert.
    """
    # Underscore keys (distribution arrays, driver dicts) are display-only.
    record = {k: v for k, v in dict(result_dict).items() if not str(k).startswith('_')}
    record.setdefault('BOOK', 'DEFAULT')
    record.setdefault('GAME_DATE', str(pd.Timestamp.now().date()))
    record['BET_KEY'] = build_bet_key(
        record.get('PLAYER_ID', ''),
        record.get('GAME_DATE', ''),
        record.get('BOOK', 'DEFAULT'),
        record.get('PROP_LINE', 0.0)
    )
    settlement_cols = [
        'CLOSING_LINE', 'CLOSING_OVER_ODDS', 'CLOSING_UNDER_ODDS',
        'ACTUAL_PTS', 'REALIZED_PNL', 'CLV_YIELD_PCT'
    ]
    for clv_col in settlement_cols:
        record.setdefault(clv_col, np.nan)

    df_row = pd.DataFrame([record])
    if os.path.exists(filepath):
        df_existing = pd.read_csv(filepath)
        for c in df_row.columns:
            if c not in df_existing.columns:
                df_existing[c] = np.nan
        for c in df_existing.columns:
            if c not in df_row.columns:
                df_row[c] = np.nan
        df_row = df_row[df_existing.columns]
        if 'BET_KEY' in df_existing.columns:
            prev_match = df_existing[df_existing['BET_KEY'] == record['BET_KEY']]
            if not prev_match.empty:
                for col in settlement_cols:
                    if pd.isna(df_row[col].iloc[0]) and pd.notna(prev_match[col].iloc[-1]):
                        df_row[col] = prev_match[col].iloc[-1]
            df_existing = df_existing[df_existing['BET_KEY'] != record['BET_KEY']]
        df_combined = pd.concat([df_existing, df_row], ignore_index=True)
        df_combined.to_csv(filepath, index=False)
    else:
        df_row.to_csv(filepath, mode='w', header=True, index=False)
