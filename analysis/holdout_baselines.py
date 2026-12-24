"""
Held-out season check against fair baselines (no sportsbook odds involved).

    python analysis/holdout_baselines.py             # the model as it is
    python analysis/holdout_baselines.py --neutral   # without the hand-set ratings in propev/config.py

Trains on 2023-24 and 2024-25, then forecasts every 2025-26 game for the core players and compares CRPS
(lower is better) with two baselines: recent minutes multiplied by the player's own recent, or career,
scoring rate. The baselines' spread is tuned on training games only. Needs the game logs in nba_cache/
(run train_model.py first).
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.stats as stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import propev.config as cfg

NEUTRAL = "--neutral" in sys.argv
if NEUTRAL:  # clear before the other modules use them, so only past games inform a forecast
    cfg.DEFAULT_PLAYER_PROFILES.clear()
    cfg.DEFAULT_PLAYER_ARCHETYPES.clear()
    cfg.DEFAULT_TEAM_DEFENSE_ZONES.clear()

from propev.data import fetch_player_data, fetch_team_data
from propev.distribution import (
    build_minutes_distribution, compute_minutes_mean_std_error, compute_mixture_pmf, inflate_alpha_for_param_uncertainty,
)
from propev.engines import adjust_minutes_for_foul_trouble, calculate_crps_discrete
from propev.model import (
    apply_empirical_bayes_player_shrinkage, apply_scaling, compute_linear_predictor_std_vec, compute_scaler_params,
    estimate_player_alphas, fit_empirical_minutes_model, fit_nb_glm, merge_player_and_team_features,
)
from propev.players import normalize_pid_series, normalize_pid_str

TRAIN, TEST = ["2023-24", "2024-25"], "2025-26"
REQUIRED = ["LOG_BASE_PPM", "GAME_PACE_PROXY", "OPP_ROLLING_DEF", "REL_FORM_PPM", "REL_FORM_USAGE", "ROLLING_MIN_15",
            "ROLLING_MIN_STD_15", "ABS_MARGIN_DEV", "ROLLING_PPM_15", "BASE_PPM_EXP", "PTS", "MINUTES"]
FORMULA = ("PTS ~ PACE_SCALED + DEF_SCALED + ZONE_MATCHUP_SCALED + FORM_PPM_SCALED + FORM_USAGE_SCALED + MARGIN_SCALED "
           "+ ABS_MARGIN_SCALED + LOG_MIN_DEV + HOME_GAME + IS_B2B + C(SEASON) + C(PLAYER_ID)")
MINUTES_GRID = np.arange(4.0, 50.0, 1.0)


def load_games():
    pids = [p for p in cfg.DEFAULT_TARGET_PIDS
            if os.path.exists(os.path.join(cfg.CACHE_DIR, f"player_{p}_{TEST}.csv"))]
    seasons = TRAIN + [TEST]
    players = fetch_player_data(pids, seasons=seasons, allow_synthetic_fallback=False)
    teams = fetch_team_data(seasons=seasons, allow_synthetic_fallback=False)
    games = merge_player_and_team_features(players, teams).dropna(subset=REQUIRED)
    games["PLAYER_ID"] = normalize_pid_series(games["PLAYER_ID"])
    games["ROLLING_MIN_ANCHOR"] = 0.65 * games["ROLLING_MIN_15"] + 0.35 * games["ROLLING_MIN_40"]
    train = games[games["SEASON"].isin(TRAIN)].reset_index(drop=True)
    test = games[(games["SEASON"] == TEST) & games["PLAYER_ID"].isin(set(train["PLAYER_ID"]))]
    test = test.sort_values(["GAME_DATE", "PLAYER_ID"]).reset_index(drop=True)
    scaler = compute_scaler_params(train)
    return apply_scaling(train, scaler), apply_scaling(test, scaler)


def model_crps(train, test):
    """CRPS of the points model for every test game."""
    train["LOG_MIN_DEV"] = np.log(train["MINUTES"].clip(lower=4.0) / train["ROLLING_MIN_ANCHOR"].clip(lower=10.0)).clip(-1.2, 0.6)
    offset = np.log(train["MINUTES"].clip(lower=1.0)) + train["LOG_BASE_PPM"]
    model = fit_nb_glm(FORMULA, train, offset=offset)
    apply_empirical_bayes_player_shrinkage(train.assign(GLM_OFFSET=offset), model)
    alphas = estimate_player_alphas(train.assign(GLM_OFFSET=offset), model)
    minutes_model = fit_empirical_minutes_model(train)
    gamma = float(model.params.get("LOG_MIN_DEV", 0.0))

    test = test.assign(SEASON=TRAIN[-1], LOG_MIN_DEV=0.0)  # the new season has no fitted effect of its own
    points_per_min = model.predict(test, offset=test["LOG_BASE_PPM"])
    eta_std = compute_linear_predictor_std_vec(model, test)
    scores = []
    for i, g in test.iterrows():
        m15, m40 = max(10.0, g["ROLLING_MIN_15"]), max(10.0, g["ROLLING_MIN_40"])
        anchor = 0.65 * m15 + 0.35 * m40
        context = (int(g["IS_B2B"]), int(g["HOME_GAME"]), float(g["ABS_MARGIN_DEV"]), minutes_model)
        rel_std = compute_minutes_mean_std_error(m15, *context, rolling_min_40=m40) / anchor
        alpha = inflate_alpha_for_param_uncertainty(
            float(alphas.get(normalize_pid_str(g["PLAYER_ID"]), model.params["alpha"])), float(eta_std[i]),
            min_mean_rel_std=rel_std, market_blend_weight=0.0)
        _, drag, risk = adjust_minutes_for_foul_trouble(m15, float(g["ROLLING_PF_PER_36"]), float(g["OPP_FTA_RATE_REL"]))
        grid, weights, _ = build_minutes_distribution(
            m15, float(g["ROLLING_MIN_STD_15"]), *context, foul_trouble_drag=drag, foul_risk_factor=risk,
            rolling_min_40=m40, expected_margin=float(g["EXPECTED_MARGIN"]))
        dev = np.clip(np.log(np.clip(grid, 4.0, None) / anchor), -1.2, 0.6)
        cdf = compute_mixture_pmf(points_per_min[i] * grid * np.exp(gamma * dev), weights, alpha)[2]
        scores.append(calculate_crps_discrete(int(g["PTS"]), cdf))
    return np.array(scores)


def baseline_crps(games, rate_col, alpha, minutes_sd):
    """Scoring rate x recent minutes, with a fixed spread."""
    scores = []
    for g in games.itertuples():
        weights = stats.norm.pdf(MINUTES_GRID, loc=max(10.0, g.ROLLING_MIN_ANCHOR), scale=minutes_sd)
        cdf = compute_mixture_pmf(getattr(g, rate_col) * MINUTES_GRID, weights / weights.sum(), alpha)[2]
        scores.append(calculate_crps_discrete(int(g.PTS), cdf))
    return np.array(scores)


def main():
    train, test = load_games()
    model = model_crps(train, test)
    print(f"{'Without' if NEUTRAL else 'With'} hand-set ratings: {len(train)} training games, {len(test)} test games, "
          f"{test['PLAYER_ID'].nunique()} players")
    print(f"{'Model':<34}{model.mean():.3f}")

    sample = train.sample(1200, random_state=1)
    dates = list(test.groupby("GAME_DATE").indices.values())
    rng = np.random.default_rng(0)
    for label, col in (("Recent scoring rate x minutes", "BASE_PPM_EXP"), ("Career scoring rate x minutes", "CAREER_PPM_EXP")):
        alpha, sd = min(((a, s) for a in (0.03, 0.05, 0.07, 0.09, 0.11) for s in (5.0, 6.5, 8.0)),
                        key=lambda p: baseline_crps(sample, col, *p).mean())
        base = baseline_crps(test, col, alpha, sd)
        diff = model - base
        boot = [diff[np.concatenate([dates[k] for k in rng.integers(0, len(dates), len(dates))])].mean() for _ in range(1000)]
        low, high = np.percentile(boot, [2.5, 97.5])
        print(f"{label:<34}{base.mean():.3f}   model is {-100 * diff.mean() / base.mean():.1f}% better "
              f"(difference {diff.mean():+.3f}, 95% CI {low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
