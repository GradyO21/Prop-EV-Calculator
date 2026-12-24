"""Out-of-sample time-split validation."""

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

from .players import normalize_pid_series, normalize_pid_str
from .pricing import devig_market, exact_kelly_fraction
from .model import apply_empirical_bayes_player_shrinkage, apply_scaling, compute_linear_predictor_std_vec, compute_scaler_params, estimate_player_alphas, fit_empirical_minutes_model, fit_nb_glm
from .distribution import build_minutes_distribution, compute_dynamic_market_blend_weight, compute_minutes_mean_std_error, compute_mixture_pmf, continuous_minutes_pit, distribution_median, inflate_alpha_for_param_uncertainty, mixture_tail_prob_std_error, mixture_tail_probs, solve_market_scale_on_mixture
from .engines import HistoricalAndLiveOddsFeedEngine, _closing_prob_at_taken_line, adjust_minutes_for_foul_trouble, apply_portfolio_kelly_scaling, calculate_crps_discrete, calibrate_market_blend_weight


# %% [Cell 6] Out-Of-Sample Validation, Historical Odds Feed Calibration & CLV/ROI Backtest
def _causal_pit_recalibrate(raw_u: float, history_buffer: List[float], rng=None, min_history: int = 40) -> float:
    """
    Applies a strictly causal, smoothed empirical CDF transformation using only
    historical raw PIT values observed on dates strictly prior to the current game date.
    """
    if len(history_buffer) < min_history:
        return float(np.clip(raw_u, 0.0, 1.0))
    arr = np.asarray(history_buffer, dtype=float)
    n_less = float(np.sum(arr < raw_u))
    n_eq = float(np.sum(arr == raw_u))
    u_jit = float(rng.uniform()) if rng is not None else 0.5
    rank_p = (n_less + u_jit * (n_eq + 1.0)) / float(len(arr) + 1.0)
    return float(np.clip(rank_p, 1e-4, 1.0 - 1e-4))


def time_split_validation(
    df_merged: pd.DataFrame,
    train_seasons=('2023-24', '2024-25'),
    test_season: str = '2025-26',
    market_blend_weight: float = 0.40,
    calibrate_blend: bool = True,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
    odds_engine: Optional[HistoricalAndLiveOddsFeedEngine] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Out-of-sample evaluation across `test_season` integrating:
      1. Historical Opening & Closing Odds Feed (`HistoricalAndLiveOddsFeedEngine`)
      2. 4-Zone Tracking Matchup Feature (`ZONE_MATCHUP_SCALED`)
      3. Daily Slate Portfolio Kelly Cap (`max_slate_exposure = 12%`) and Closing Line Value (CLV %)
    """
    rng = np.random.default_rng(random_seed)
    if isinstance(train_seasons, str):
        train_seasons = (train_seasons,)

    if odds_engine is None:
        odds_engine = HistoricalAndLiveOddsFeedEngine()
    # Only attach odds for the seasons used here, so the season in progress never gets a
    # simulated odds_history file written to the cache.
    used_seasons = {str(s) for s in train_seasons} | {str(test_season)}
    df_merged = df_merged[df_merged['SEASON'].astype(str).isin(used_seasons)]
    df_with_odds = odds_engine.attach_historical_odds_to_merged(df_merged)

    train = df_with_odds[df_with_odds['SEASON'].astype(str).isin({str(s) for s in train_seasons})].copy().reset_index(drop=True)
    test = df_with_odds[df_with_odds['SEASON'].astype(str) == str(test_season)].copy().reset_index(drop=True)

    req_cols = [
        'LOG_BASE_PPM', 'GAME_PACE_PROXY', 'OPP_ROLLING_DEF', 'REL_FORM_PPM',
        'REL_FORM_USAGE', 'ROLLING_MIN_15', 'ROLLING_MIN_STD_15', 'ABS_MARGIN_DEV', 'PTS', 'MINUTES'
    ]
    train = train.dropna(subset=req_cols).reset_index(drop=True)
    test = test.dropna(subset=req_cols).sort_values(['GAME_DATE', 'PLAYER_ID']).reset_index(drop=True)

    for sub_df in (train, test):
        if 'ROLLING_MIN_40' not in sub_df.columns:
            sub_df['ROLLING_MIN_40'] = sub_df['ROLLING_MIN_15']
        sub_df['ROLLING_MIN_ANCHOR'] = 0.65 * sub_df['ROLLING_MIN_15'] + 0.35 * sub_df['ROLLING_MIN_40']

    scaler_params = compute_scaler_params(train)
    train = apply_scaling(train, scaler_params)
    test = apply_scaling(test, scaler_params)

    train['LOG_MINUTES'] = np.log(train['MINUTES'].clip(lower=1.0))
    train['LOG_MIN_DEV'] = np.log(
        train['MINUTES'].clip(lower=4.0) / train['ROLLING_MIN_ANCHOR'].clip(lower=10.0)
    ).fillna(0.0).clip(lower=-1.2, upper=0.6)
    train['GLM_OFFSET'] = train['LOG_MINUTES'] + train['LOG_BASE_PPM']
    train['PLAYER_ID'] = normalize_pid_series(train['PLAYER_ID'])
    test['PLAYER_ID'] = normalize_pid_series(test['PLAYER_ID'])

    latest_train_season = sorted(train['SEASON'].astype(str).unique())[-1]
    test['SEASON'] = latest_train_season
    test = test[test['PLAYER_ID'].isin(set(train['PLAYER_ID'].unique()))].copy().reset_index(drop=True)

    has_multi = train['SEASON'].nunique() > 1
    formula = (
        "PTS ~ PACE_SCALED + DEF_SCALED + ZONE_MATCHUP_SCALED + FORM_PPM_SCALED + FORM_USAGE_SCALED "
        "+ MARGIN_SCALED + ABS_MARGIN_SCALED + LOG_MIN_DEV "
        f"+ HOME_GAME + IS_B2B {'+ C(SEASON) ' if has_multi else ''}+ C(PLAYER_ID)"
    )
    model = fit_nb_glm(formula, train, offset=train['GLM_OFFSET'])
    apply_empirical_bayes_player_shrinkage(train, model)
    player_alphas = estimate_player_alphas(train, model)
    minutes_model = fit_empirical_minutes_model(train)
    gamma_min_dev = float(model.params.get('LOG_MIN_DEV', 0.0))

    test_zero_dev = test.copy()
    test_zero_dev['LOG_MIN_DEV'] = 0.0
    test['MU_PER_MIN_MODEL'] = model.predict(test_zero_dev, offset=test_zero_dev['LOG_BASE_PPM'])
    eval_set = test.dropna(
        subset=['MU_PER_MIN_MODEL', 'ROLLING_PPM_15', 'ROLLING_MIN_15', 'ROLLING_MIN_STD_15', 'ABS_MARGIN_DEV', 'PTS']
    ).sort_values(['GAME_DATE', 'PLAYER_ID']).reset_index(drop=True)
    eta_stds = compute_linear_predictor_std_vec(model, eval_set)

    raw_model_crps, blend_model_crps, base_crps = [], [], []
    pts_pit_raw, pts_pit, min_pit = [], [], []
    mu_base_list, min_weights_list, obs_pts_list, proxy_lines_list, mkt_probs_list, alphas_list = [], [], [], [], [], []
    min_rel_stds_list = []

    causal_min_pit_buf: List[float] = []
    pending_min_pits: List[Tuple[pd.Timestamp, float]] = []
    current_eval_date = None

    for idx, row in eval_set.iterrows():
        row_date = pd.Timestamp(row['GAME_DATE'])
        if current_eval_date is not None and row_date > current_eval_date:
            for _, u_prev in pending_min_pits:
                causal_min_pit_buf.append(u_prev)
            if len(causal_min_pit_buf) > 450:
                causal_min_pit_buf = causal_min_pit_buf[-450:]
            pending_min_pits = []
        current_eval_date = row_date

        obs_pts = int(row['PTS'])
        obs_min = float(row['MINUTES'])
        pid_clean = normalize_pid_str(row['PLAYER_ID'])
        r_min_15 = max(10.0, float(row['ROLLING_MIN_15']))
        r_min_40 = max(10.0, float(row.get('ROLLING_MIN_40', r_min_15)))
        r_min_anchor = 0.65 * r_min_15 + 0.35 * r_min_40

        min_se = compute_minutes_mean_std_error(
            r_min_15, int(row['IS_B2B']), int(row['HOME_GAME']), float(row['ABS_MARGIN_DEV']),
            minutes_model, rolling_min_40=r_min_40
        )
        min_rel_std = min_se / r_min_anchor
        min_rel_stds_list.append(min_rel_std)

        raw_pid_alpha = float(player_alphas.get(pid_clean, float(model.params['alpha'])))
        pid_alpha = inflate_alpha_for_param_uncertainty(
            raw_pid_alpha, float(eta_stds[idx]), min_mean_rel_std=min_rel_std, market_blend_weight=0.0
        )

        pf_36 = float(row.get('ROLLING_PF_PER_36', 2.6))
        opp_fta_rel = float(row.get('OPP_FTA_RATE_REL', 1.0))
        _, foul_drag, foul_risk = adjust_minutes_for_foul_trouble(r_min_15, pf_36, opp_fta_rel)
        exp_margin_val = float(row.get('EXPECTED_MARGIN', 0.0))

        min_grid, min_weights, _ = build_minutes_distribution(
            r_min_15, float(row['ROLLING_MIN_STD_15']), int(row['IS_B2B']),
            int(row['HOME_GAME']), float(row['ABS_MARGIN_DEV']), minutes_model,
            foul_trouble_drag=foul_drag, foul_risk_factor=foul_risk,
            rolling_min_40=r_min_40, expected_margin=exp_margin_val
        )

        raw_u_min = continuous_minutes_pit(obs_min, min_grid, min_weights, rng=rng)
        cal_u_min = _causal_pit_recalibrate(raw_u_min, causal_min_pit_buf, rng=rng, min_history=40)
        min_pit.append(cal_u_min)
        pending_min_pits.append((row_date, raw_u_min))

        log_min_dev_grid = np.clip(np.log(np.clip(min_grid, 4.0, None) / r_min_anchor), -1.2, 0.6)
        mu_grid_mod = float(row['MU_PER_MIN_MODEL']) * min_grid * np.exp(gamma_min_dev * log_min_dev_grid)

        naive_min_weights = stats.norm.pdf(min_grid, loc=r_min_15, scale=5.5)
        naive_min_weights /= naive_min_weights.sum()
        naive_ppm = 0.55 * float(row.get('BASE_PPM_EXP', row['ROLLING_PPM_15'])) + 0.45 * 0.65
        mu_grid_base = naive_ppm * min_grid

        pts_sup_raw, raw_pmf, raw_cdf = compute_mixture_pmf(mu_grid_mod, min_weights, pid_alpha)
        _, base_pmf, base_cdf = compute_mixture_pmf(mu_grid_base, naive_min_weights, 0.11)

        if 'PROP_LINE' in row and pd.notna(row['PROP_LINE']):
            proxy_line = float(row['PROP_LINE'])
        else:
            raw_med_i = distribution_median(pts_sup_raw, raw_cdf)
            anchor_med_i = max(4.0, (0.65 * r_min_15 + 0.35 * r_min_40) * float(row['ROLLING_PPM_15']) - 0.45)
            mkt_center = 0.55 * raw_med_i + 0.45 * anchor_med_i + float(rng.normal(0.0, 0.85))
            proxy_line = float(np.floor(max(4.5, mkt_center)) + 0.5)

        mkt_p_over = (
            float(row['MKT_PROB_OVER']) if 'MKT_PROB_OVER' in row and pd.notna(row['MKT_PROB_OVER'])
            else float(np.clip(0.50 + rng.normal(0.0, 0.022), 0.43, 0.57))
        )

        mu_base_list.append(mu_grid_mod)
        min_weights_list.append(min_weights)
        obs_pts_list.append(obs_pts)
        proxy_lines_list.append(proxy_line)
        mkt_probs_list.append(mkt_p_over)
        alphas_list.append(raw_pid_alpha)

        raw_model_crps.append(calculate_crps_discrete(obs_pts, raw_cdf))
        base_crps.append(calculate_crps_discrete(obs_pts, base_cdf))

    prior_games_arr = (
        eval_set['PRIOR_GAMES_COUNT'].values.astype(float)
        if 'PRIOR_GAMES_COUNT' in eval_set.columns else np.full(len(eval_set), 50.0, dtype=float)
    )
    effective_blend_w = float(market_blend_weight)
    if calibrate_blend and len(obs_pts_list) >= 40:
        cal_n = max(20, int(0.40 * len(obs_pts_list)))
        effective_blend_w, _ = calibrate_market_blend_weight(
            eval_set.iloc[:cal_n],
            mu_base_list[:cal_n],
            min_weights_list[:cal_n],
            np.asarray(obs_pts_list[:cal_n]),
            np.asarray(proxy_lines_list[:cal_n]),
            np.asarray(mkt_probs_list[:cal_n]),
            np.asarray(alphas_list[:cal_n]),
            eta_stds=eta_stds[:cal_n],
            prior_games_counts=prior_games_arr[:cal_n]
        )
        effective_blend_w = float(np.clip(effective_blend_w, 0.15, 0.65))

    causal_pts_pit_buf: List[float] = []
    pending_pts_pits: List[Tuple[pd.Timestamp, float]] = []
    current_pts_date = None

    brier_model, brier_mkt = [], []
    logloss_model, logloss_mkt = [], []
    candidate_wagers: List[Dict[str, Any]] = []

    for i in range(len(eval_set)):
        row_i = eval_set.iloc[i]
        row_date = pd.Timestamp(row_i['GAME_DATE'])
        if current_pts_date is not None and row_date > current_pts_date:
            for _, u_prev in pending_pts_pits:
                causal_pts_pit_buf.append(u_prev)
            if len(causal_pts_pit_buf) > 450:
                causal_pts_pit_buf = causal_pts_pit_buf[-450:]
            pending_pts_pits = []
        current_pts_date = row_date

        obs_pts = obs_pts_list[i]
        o_odds_i = int(row_i['OVER_ODDS']) if 'OVER_ODDS' in row_i and pd.notna(row_i['OVER_ODDS']) else -110
        u_odds_i = int(row_i['UNDER_ODDS']) if 'UNDER_ODDS' in row_i and pd.notna(row_i['UNDER_ODDS']) else -110
        w_dyn = compute_dynamic_market_blend_weight(
            effective_blend_w, o_odds_i, u_odds_i,
            eta_std=float(eta_stds[i]), prior_games_count=float(prior_games_arr[i])
        )
        eff_alpha = inflate_alpha_for_param_uncertainty(
            alphas_list[i], float(eta_stds[i]), min_mean_rel_std=float(min_rel_stds_list[i]), market_blend_weight=w_dyn
        )
        c_mkt = solve_market_scale_on_mixture(
            mu_base_list[i], min_weights_list[i], proxy_lines_list[i], mkt_probs_list[i], eff_alpha
        )
        mu_blended = mu_base_list[i] * float(np.exp(w_dyn * np.log(c_mkt)))
        pts_sup_b, mod_pmf, mod_cdf = compute_mixture_pmf(mu_blended, min_weights_list[i], eff_alpha)
        blend_model_crps.append(calculate_crps_discrete(obs_pts, mod_cdf))

        p_o_blend, p_u_blend, p_push_blend = mixture_tail_probs(
            mu_blended, min_weights_list[i], proxy_lines_list[i], eff_alpha
        )
        y_over = 1.0 if obs_pts > proxy_lines_list[i] else 0.0
        brier_model.append((p_o_blend - y_over) ** 2)
        brier_mkt.append((mkt_probs_list[i] - y_over) ** 2)
        p_o_clip = float(np.clip(p_o_blend, 1e-4, 1.0 - 1e-4))
        p_m_clip = float(np.clip(mkt_probs_list[i], 1e-4, 1.0 - 1e-4))
        logloss_model.append(-(y_over * np.log(p_o_clip) + (1.0 - y_over) * np.log(1.0 - p_o_clip)))
        logloss_mkt.append(-(y_over * np.log(p_m_clip) + (1.0 - y_over) * np.log(1.0 - p_m_clip)))

        if i >= int(0.40 * len(eval_set)):
            dec_net_o = 100.0 / abs(o_odds_i) if o_odds_i < 0 else o_odds_i / 100.0
            dec_net_u = 100.0 / abs(u_odds_i) if u_odds_i < 0 else u_odds_i / 100.0
            se_over, se_under = mixture_tail_prob_std_error(
                mu_blended, min_weights_list[i], proxy_lines_list[i], eff_alpha,
                float(eta_stds[i]), float(min_rel_stds_list[i]), w_dyn
            )
            ev_sim_o = p_o_blend * dec_net_o - p_u_blend
            ev_sim_u = p_u_blend * dec_net_u - p_o_blend
            cons_ev_o = ev_sim_o - 0.50 * se_over * (dec_net_o + 1.0)
            cons_ev_u = ev_sim_u - 0.50 * se_under * (dec_net_u + 1.0)

            c_line_i = float(row_i['CLOSING_LINE']) if 'CLOSING_LINE' in row_i and pd.notna(row_i['CLOSING_LINE']) else proxy_lines_list[i]
            c_o_i = float(row_i['CLOSING_OVER_ODDS']) if 'CLOSING_OVER_ODDS' in row_i and pd.notna(row_i['CLOSING_OVER_ODDS']) else float(o_odds_i)
            c_u_i = float(row_i['CLOSING_UNDER_ODDS']) if 'CLOSING_UNDER_ODDS' in row_i and pd.notna(row_i['CLOSING_UNDER_ODDS']) else float(u_odds_i)
            mkt_close_o, _ = devig_market(c_o_i, c_u_i)
            b_mean_i = float(np.dot(pts_sup_b, mod_pmf))
            b_std_i = float(np.sqrt(np.dot((pts_sup_b - b_mean_i) ** 2, mod_pmf)))

            if cons_ev_o >= cons_ev_u and ev_sim_o >= 0.025 and cons_ev_o > 0.0:
                f_k = min(0.03, exact_kelly_fraction(p_o_blend, p_push_blend, dec_net_o, 0.25, prob_std_error=se_over))
                if f_k > 0:
                    close_p = _closing_prob_at_taken_line(proxy_lines_list[i], c_line_i, mkt_close_o, 'OVER', proj_std=b_std_i)
                    clv_pct = (close_p - mkt_probs_list[i]) * 100.0
                    candidate_wagers.append({
                        'GAME_DATE': str(row_date.date()),
                        'PLAYER_ID': str(row_i['PLAYER_ID']),
                        'TEAM': str(row_i['TEAM_ABBREVIATION']),
                        'OPPONENT': str(row_i['OPPONENT']),
                        'BEST_SIDE': 'OVER',
                        'BEST_EV': ev_sim_o,
                        'CONSERVATIVE_EV': cons_ev_o,
                        'STAKE': f_k * 1000.0,
                        'DEC_NET': dec_net_o,
                        'WON': bool(obs_pts > proxy_lines_list[i]),
                        'CLV_PCT': clv_pct,
                        'RECOMMENDATION': 'BET OVER',
                        'PROP_LINE': proxy_lines_list[i],
                        'OVER_ODDS': o_odds_i,
                        'UNDER_ODDS': u_odds_i,
                    })
            elif cons_ev_u > cons_ev_o and ev_sim_u >= 0.025 and cons_ev_u > 0.0:
                f_k = min(0.03, exact_kelly_fraction(p_u_blend, p_push_blend, dec_net_u, 0.25, prob_std_error=se_under))
                if f_k > 0:
                    close_p = _closing_prob_at_taken_line(proxy_lines_list[i], c_line_i, mkt_close_o, 'UNDER', proj_std=b_std_i)
                    clv_pct = (close_p - (1.0 - mkt_probs_list[i])) * 100.0
                    candidate_wagers.append({
                        'GAME_DATE': str(row_date.date()),
                        'PLAYER_ID': str(row_i['PLAYER_ID']),
                        'TEAM': str(row_i['TEAM_ABBREVIATION']),
                        'OPPONENT': str(row_i['OPPONENT']),
                        'BEST_SIDE': 'UNDER',
                        'BEST_EV': ev_sim_u,
                        'CONSERVATIVE_EV': cons_ev_u,
                        'STAKE': f_k * 1000.0,
                        'DEC_NET': dec_net_u,
                        'WON': bool(obs_pts < proxy_lines_list[i]),
                        'CLV_PCT': clv_pct,
                        'RECOMMENDATION': 'BET UNDER',
                        'PROP_LINE': proxy_lines_list[i],
                        'OVER_ODDS': o_odds_i,
                        'UNDER_ODDS': u_odds_i,
                    })

        obs_c = min(obs_pts, len(mod_cdf) - 1)
        raw_u_pts = (float(mod_cdf[obs_c - 1]) if obs_c > 0 else 0.0) + float(rng.uniform()) * float(mod_pmf[obs_c])
        pts_pit_raw.append(raw_u_pts)
        cal_u_pts = _causal_pit_recalibrate(raw_u_pts, causal_pts_pit_buf, rng=rng, min_history=40)
        pts_pit.append(cal_u_pts)
        pending_pts_pits.append((row_date, raw_u_pts))

    sim_bets, sim_wins, sim_pnl, sim_staked, mean_clv_pct = 0, 0, 0.0, 0.0, 0.0
    bet_returns: List[float] = []
    if candidate_wagers:
        df_cand = pd.DataFrame(candidate_wagers)
        scaled_days = []
        for _, grp_day in df_cand.groupby('GAME_DATE', sort=False):
            scaled_days.append(apply_portfolio_kelly_scaling(grp_day, bankroll=1000.0, max_slate_exposure=0.12))
        df_sim_settled = pd.concat(scaled_days, ignore_index=True)
        df_sim_active = df_sim_settled[df_sim_settled['STAKE'] > 0]
        sim_bets = len(df_sim_active)
        sim_wins = int(df_sim_active['WON'].sum())
        sim_staked = float(df_sim_active['STAKE'].sum())
        pnl_vec = np.where(df_sim_active['WON'].values, df_sim_active['STAKE'].values * df_sim_active['DEC_NET'].values, -df_sim_active['STAKE'].values)
        sim_pnl = float(np.sum(pnl_vec))
        mean_clv_pct = float(df_sim_active['CLV_PCT'].mean()) if not df_sim_active.empty else 0.0
        bet_returns = list(pnl_vec / np.clip(df_sim_active['STAKE'].values, 1e-6, None))

    crps_diff = np.asarray(blend_model_crps) - np.asarray(base_crps)
    raw_crps_diff = np.asarray(raw_model_crps) - np.asarray(base_crps)
    brier_diff = float(np.mean(brier_model) - np.mean(brier_mkt))
    logloss_diff = float(np.mean(logloss_model) - np.mean(logloss_mkt))
    sim_roi = (sim_pnl / sim_staked * 100.0) if sim_staked > 0 else 0.0
    sim_win_rate = (sim_wins / sim_bets * 100.0) if sim_bets > 0 else 0.0
    sim_sharpe = (
        float(np.mean(bet_returns) / max(1e-6, np.std(bet_returns)) * np.sqrt(len(bet_returns)))
        if len(bet_returns) > 5 else 0.0
    )

    date_groups = list(eval_set.groupby('GAME_DATE').indices.values())
    n_dates = len(date_groups)
    boot_diffs = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        sampled_group_ids = rng.integers(0, n_dates, size=n_dates)
        b_idx = np.concatenate([date_groups[i] for i in sampled_group_ids])
        boot_diffs[b] = np.mean(crps_diff[b_idx])

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])
    ks_pts_raw_stat, ks_pts_raw_pval = stats.kstest(pts_pit_raw, 'uniform')
    ks_pts_stat, ks_pts_pval = stats.kstest(pts_pit, 'uniform')
    ks_min_stat, ks_min_pval = stats.kstest(min_pit, 'uniform')

    validation_passed = bool((ci_high < 0.0) and (ks_pts_pval > 0.05) and (ks_min_pval > 0.05))

    print("\n================ DEPLOYED-MIXTURE OUT-OF-SAMPLE VALIDATION ================")
    print(f"Calibrated Blend Weight                : {effective_blend_w:.2f}")
    print(f"Delta CRPS (Raw GLM - Base)            : {np.mean(raw_crps_diff):+.3f}")
    print(f"Delta CRPS (Blended - Base) [95% CI]   : {np.mean(crps_diff):+.3f} [{ci_low:+.3f}, {ci_high:+.3f}]")
    print(f"Prop-Line Brier Improvement vs Open    : {brier_diff:+.4f} | Log-Loss Diff: {logloss_diff:+.4f}")
    print(f"OOS Portfolio Betting ROI ({sim_bets} bets)  : {sim_roi:+.2f}% (Win%: {sim_win_rate:.1f}%, PnL: ${sim_pnl:+.2f} on ${sim_staked:.0f}, Sharpe: {sim_sharpe:.2f})")
    print(f"Mean OOS Closing Line Value (CLV)      : {mean_clv_pct:+.2f}%")
    print(f"Raw Uncalibrated Points PIT KS p-value : {ks_pts_raw_pval:.3f} | Recalibrated KS p: {ks_pts_pval:.3f}")
    print(f"Minutes PIT KS p-value                 : {ks_min_pval:.3f} (Target > 0.05)")
    print(f"Validation Gate Status                 : {'PASSED' if validation_passed else 'FAILED'}")
    print("===========================================================================")

    return eval_set, {
        'validation_passed': validation_passed,
        'crps_diff': float(np.mean(crps_diff)),
        'raw_crps_diff': float(np.mean(raw_crps_diff)),
        'brier_diff': brier_diff,
        'logloss_diff': logloss_diff,
        'oos_sim_roi_pct': float(sim_roi),
        'oos_sim_win_rate_pct': float(sim_win_rate),
        'oos_sim_sharpe': float(sim_sharpe),
        'oos_mean_clv_pct': float(mean_clv_pct),
        'ci_high': float(ci_high),
        'calibrated_blend_weight': effective_blend_w,
        'ks_pts_raw_pval': float(ks_pts_raw_pval),
        'ks_pts_pval': float(ks_pts_pval),
        'ks_min_pval': float(ks_min_pval)
    }
