"""Single-prop and slate evaluation, report formatting and the logged-lines feed."""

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

from .config import DEFAULT_PLAYER_ARCHETYPES, DEFAULT_PLAYER_TEAMS, DEFAULT_TEAM_DEFENSE_ZONES, TEAM_ALIASES, VALID_NBA_TEAMS
from .players import get_player_id_by_name, get_player_name_by_id, normalize_pid_series, normalize_pid_str, resolve_team_abbrev
from .pricing import clv_logger
from .data import engineer_player_features, fetch_player_data
from .model import apply_scaling, compute_linear_predictor_std, compute_scaler_params, fit_empirical_minutes_model, merge_player_and_team_features, prepare_and_train
from .distribution import build_minutes_distribution, check_data_staleness, compute_minutes_mean_std_error, compute_mixture_pmf, distribution_median, inflate_alpha_for_param_uncertainty
from .engines import HistoricalAndLiveOddsFeedEngine, PreTipInjuryLineupScraper, TeammateAvailabilityEngine, _price_quote_from_cached_dist, adjust_minutes_for_foul_trouble, apply_portfolio_kelly_scaling, compute_shot_zone_matchup_scalar, run_postgame_clv_audit, shop_multi_book_props


# %% [Cell 7] Prop Evaluator with Tracking Defense, Pre-Tip Injury Wiring & Exact Tail Uncertainty
def evaluate_prop_deterministic(
    player_id: str,
    opponent: str,
    is_home: int,
    is_b2b: int = 0,
    vegas_spread: Optional[float] = None,
    current_season: Optional[str] = None,
    prop_line: float = 25.5,
    over_odds: int = -110,
    under_odds: int = -110,
    model: Any = None,
    df_players: Optional[pd.DataFrame] = None,
    df_teams: Optional[pd.DataFrame] = None,
    df_train: Optional[pd.DataFrame] = None,
    scaler_params: Optional[Dict] = None,
    player_alphas: Optional[Dict] = None,
    minutes_model: Optional[Dict] = None,
    market_blend_weight: float = 0.40,
    use_dynamic_blend: bool = True,
    max_median_divergence: float = 6.0,
    min_ev_threshold: float = 0.025,
    strict_sanity_gate: bool = True,
    strict_staleness_gate: bool = True,
    reference_date: Optional[str] = None,
    max_staleness_days: int = 14,
    bankroll: float = 1000.0,
    usage_multiplier: float = 1.0,
    teammate_min_bonus: float = 0.0,
    matchup_multiplier: float = 1.0,
    player_team: Optional[str] = None,
    book: str = "DEFAULT",
    player_archetype: Optional[Dict[str, float]] = None,
    opponent_defense_zones: Optional[Dict[str, float]] = None
) -> Tuple[Dict[str, Any], Dict[str, Any]]:

    if df_train is None or 'ABS_MARGIN_PROXY' not in df_train.columns:
        df_train = merge_player_and_team_features(df_players, df_teams)
    if scaler_params is None:
        scaler_params = compute_scaler_params(df_train)
    if minutes_model is None:
        minutes_model = fit_empirical_minutes_model(df_train)

    opponent = resolve_team_abbrev(opponent)
    pid_str = normalize_pid_str(player_id)
    pid_int = int(pid_str) if pid_str.isdigit() else -1
    trained_pids = set(normalize_pid_series(df_train['PLAYER_ID']).unique())

    if player_archetype is None and pid_int in DEFAULT_PLAYER_ARCHETYPES:
        player_archetype = DEFAULT_PLAYER_ARCHETYPES[pid_int]

    state = {
        'df_players': df_players,
        'df_teams': df_teams,
        'df_train': df_train,
        'model': model,
        'scaler_params': scaler_params,
        'player_alphas': player_alphas,
        'minutes_model': minutes_model,
        'last_dist': None
    }

    p_all = df_players[normalize_pid_series(df_players['PLAYER_ID']) == pid_str].copy()
    if not p_all.empty:
        p_all['GAME_DATE'] = pd.to_datetime(p_all['GAME_DATE'], format="mixed").dt.tz_localize(None)

    t_all = df_teams.copy()
    t_all['GAME_DATE'] = pd.to_datetime(t_all['GAME_DATE'], format="mixed").dt.tz_localize(None)

    if reference_date is not None:
        ref_ts = pd.Timestamp(reference_date).tz_localize(None)
        p_sub = p_all[p_all['GAME_DATE'] < ref_ts].sort_values('GAME_DATE')
        t_hist = t_all[t_all['GAME_DATE'] < ref_ts].sort_values('GAME_DATE')
    else:
        p_sub = p_all.sort_values('GAME_DATE')
        t_hist = t_all.sort_values('GAME_DATE')
        max_p_date = p_sub['GAME_DATE'].max() if not p_sub.empty else pd.Timestamp.now().tz_localize(None)
        ref_ts = max_p_date + pd.Timedelta(days=1) if int(is_b2b) == 1 else max_p_date + pd.Timedelta(days=2)

    if pid_str not in trained_pids or len(p_sub) < 3:
        return {
            "PLAYER_NAME": get_player_name_by_id(pid_str),
            "RECOMMENDED_ACTION": "PASS / NO BET — NO MODEL (Player not in cache)",
            "BEST_SIDE": "N/A",
            "BEST_EV": 0.0,
            "CONSERVATIVE_EV": 0.0,
            "STAKE": 0.0,
            "RECOMMENDATION": "PASS"
        }, state

    available_seasons = sorted(df_train['SEASON'].astype(str).unique())
    model_season = str(current_season) if str(current_season) in available_seasons else available_seasons[-1]

    t_opp_sub = t_hist[(t_hist['TEAM_ABBREVIATION'] == opponent) & (t_hist['SEASON'].astype(str) == model_season)].dropna(
        subset=['ROLLING_PACE', 'ROLLING_DEF', 'ROLLING_NET']
    )
    if t_opp_sub.empty:
        t_opp_sub = t_hist[t_hist['TEAM_ABBREVIATION'] == opponent].dropna(subset=['ROLLING_PACE', 'ROLLING_DEF', 'ROLLING_NET'])

    is_stale, p_age, t_age, p_last, t_last = check_data_staleness(
        p_sub, t_opp_sub, reference_date=reference_date, max_age_days=max_staleness_days
    )

    latest_team = resolve_team_abbrev(player_team) if player_team else str(p_sub.iloc[-1]['TEAM_ABBREVIATION'])
    t_own_sub = t_hist[(t_hist['TEAM_ABBREVIATION'] == latest_team) & (t_hist['SEASON'].astype(str) == model_season)].dropna(
        subset=['ROLLING_PACE', 'ROLLING_NET']
    )
    if t_own_sub.empty:
        t_own_sub = t_hist[t_hist['TEAM_ABBREVIATION'] == latest_team].dropna(subset=['ROLLING_PACE', 'ROLLING_NET'])

    latest_opp = t_opp_sub.iloc[-1]
    latest_own = t_own_sub.iloc[-1] if not t_own_sub.empty else t_opp_sub.iloc[-1]
    game_pace_proxy = 0.5 * (float(latest_own['ROLLING_PACE']) + float(latest_opp['ROLLING_PACE']))

    # Resolve 4-zone opponent defense profile automatically from OpponentZoneDefenseEngine if not explicitly passed
    custom_zones_passed = opponent_defense_zones is not None
    if opponent_defense_zones is None:
        opponent_defense_zones = {
            'rim_def_mult': float(latest_opp.get('OPP_RIM_DEF_MULT', DEFAULT_TEAM_DEFENSE_ZONES.get(opponent, {}).get('rim_def_mult', 1.0))),
            'mid_def_mult': float(latest_opp.get('OPP_MID_DEF_MULT', DEFAULT_TEAM_DEFENSE_ZONES.get(opponent, {}).get('mid_def_mult', 1.0))),
            'three_def_mult': float(latest_opp.get('OPP_THREE_DEF_MULT', DEFAULT_TEAM_DEFENSE_ZONES.get(opponent, {}).get('three_def_mult', 1.0))),
            'pullup_three_def_mult': float(latest_opp.get('OPP_PULLUP3_DEF_MULT', DEFAULT_TEAM_DEFENSE_ZONES.get(opponent, {}).get('pullup_three_def_mult', 1.0))),
            'catch_shoot_three_def_mult': float(latest_opp.get('OPP_CS3_DEF_MULT', DEFAULT_TEAM_DEFENSE_ZONES.get(opponent, {}).get('catch_shoot_three_def_mult', 1.0))),
        }

    inferred_margin = (float(latest_own['ROLLING_NET']) - float(latest_opp['ROLLING_NET'])) + (2.5 if int(is_home) == 1 else -2.5)
    if vegas_spread is not None:
        expected_margin_val = float(np.clip(-float(vegas_spread), -18.0, 18.0))
        abs_margin_model_input = abs(float(vegas_spread))
    else:
        expected_margin_val = float(np.clip(inferred_margin, -18.0, 18.0))
        abs_margin_model_input = abs(inferred_margin)

    p_train_sub = df_train[
        (normalize_pid_series(df_train['PLAYER_ID']) == pid_str)
        & (pd.to_datetime(df_train['GAME_DATE']).dt.tz_localize(None) <= p_sub['GAME_DATE'].max())
    ]
    recent_abs_margin_base = float(p_train_sub['ABS_MARGIN_PROXY'].tail(15).mean()) if not p_train_sub.empty else 6.0
    abs_margin_dev = abs_margin_model_input - recent_abs_margin_base

    synthetic_row = pd.DataFrame([{
        'PLAYER_ID': pid_str,
        'SEASON': model_season if current_season is not None else p_sub.iloc[-1]['SEASON'],
        'GAME_DATE': ref_ts,
        'MATCHUP': f"{latest_team} {'vs.' if int(is_home) == 1 else '@'} {opponent}",
        'OPPONENT': opponent,
        'TEAM_ABBREVIATION': latest_team,
        'MINUTES': np.nan,
        'PTS': np.nan,
        'FGA': np.nan,
        'FTA': np.nan,
        'TOV': np.nan,
        'PF': np.nan
    }])
    p_with_next = engineer_player_features(pd.concat([p_sub, synthetic_row], ignore_index=True))
    next_feat = p_with_next.iloc[-1]

    r_min_15 = max(10.0, float(next_feat['ROLLING_MIN_15']))
    r_min_40 = max(10.0, float(next_feat.get('ROLLING_MIN_40', r_min_15)))
    r_min_anchor = 0.65 * r_min_15 + 0.35 * r_min_40

    pf_per_36 = float(next_feat.get('ROLLING_PF_PER_36', 2.6))
    opp_fta_rel = float(latest_opp.get('OPP_FTA_RATE_REL', 1.0))
    _, foul_drag, foul_risk = adjust_minutes_for_foul_trouble(r_min_15, pf_per_36, opp_fta_rel)
    zone_scalar = compute_shot_zone_matchup_scalar(player_archetype, opponent_defense_zones)
    log_zone_matchup = float(np.log(max(0.5, zone_scalar)))

    # If the GLM already contains ZONE_MATCHUP_SCALED, only apply extra multiplier when custom zone overrides are passed
    has_glm_zone_term = hasattr(model, 'params') and ('ZONE_MATCHUP_SCALED' in model.params.index)
    effective_matchup_mult = float(matchup_multiplier) * (zone_scalar if (custom_zones_passed or not has_glm_zone_term) else 1.0)
    reported_matchup_mult = float(matchup_multiplier) * zone_scalar

    min_grid, min_weights, proj_mins = build_minutes_distribution(
        r_min_15, float(next_feat['ROLLING_MIN_STD_15']),
        int(is_b2b), int(is_home), abs_margin_dev, minutes_model,
        foul_trouble_drag=foul_drag, foul_risk_factor=foul_risk,
        teammate_min_bonus=float(teammate_min_bonus),
        rolling_min_40=r_min_40, expected_margin=expected_margin_val
    )

    log_min_dev_grid = np.clip(np.log(np.clip(min_grid, 4.0, None) / r_min_anchor), -1.2, 0.6)
    df_grid = pd.DataFrame({
        'LOG_BASE_PPM': np.full(len(min_grid), float(next_feat['LOG_BASE_PPM'])),
        'GAME_PACE_PROXY': np.full(len(min_grid), game_pace_proxy),
        'OPP_ROLLING_DEF': np.full(len(min_grid), float(latest_opp['ROLLING_DEF'])),
        'LOG_ZONE_MATCHUP': np.full(len(min_grid), log_zone_matchup),
        'REL_FORM_PPM': np.full(len(min_grid), float(next_feat['REL_FORM_PPM'])),
        'REL_FORM_USAGE': np.full(len(min_grid), float(next_feat['REL_FORM_USAGE'])),
        'EXPECTED_MARGIN': np.full(len(min_grid), expected_margin_val),
        'ABS_MARGIN_PROXY': np.full(len(min_grid), abs_margin_model_input),
        'LOG_MIN_DEV': log_min_dev_grid,
        'HOME_GAME': np.full(len(min_grid), int(is_home)),
        'IS_B2B': np.full(len(min_grid), int(is_b2b)),
        'SEASON': np.full(len(min_grid), model_season),
        'PLAYER_ID': np.full(len(min_grid), pid_str),
        'LOG_MINUTES': np.log(min_grid)
    })
    df_grid['GLM_OFFSET'] = df_grid['LOG_MINUTES'] + df_grid['LOG_BASE_PPM']

    scaled_grid = apply_scaling(df_grid, scaler_params)
    mu_base = np.asarray(model.predict(scaled_grid, offset=df_grid['GLM_OFFSET']), dtype=float)
    mu_base = mu_base * float(usage_multiplier) * effective_matchup_mult

    eta_std = compute_linear_predictor_std(model, scaled_grid, weights=min_weights)
    min_se = compute_minutes_mean_std_error(
        r_min_15, int(is_b2b), int(is_home), abs_margin_dev, minutes_model, rolling_min_40=r_min_40
    )
    min_mean_rel_std = min_se / max(10.0, proj_mins)
    raw_alpha = float(player_alphas.get(pid_str, model.params['alpha']))
    unblended_alpha = inflate_alpha_for_param_uncertainty(raw_alpha, eta_std, min_mean_rel_std=min_mean_rel_std, market_blend_weight=0.0)

    pts_support, raw_pmf, raw_cdf = compute_mixture_pmf(mu_base, min_weights, unblended_alpha)
    raw_model_mean = float(np.dot(pts_support, raw_pmf))
    raw_model_median = distribution_median(pts_support, raw_cdf)
    raw_model_std = float(np.sqrt(np.dot((pts_support - raw_model_mean) ** 2, raw_pmf)))

    # Approximate per-factor effect in points: each GLM term's pull on the projection
    # relative to an average game (scaled features are centered at 0; home is
    # measured against a 50/50 home-away baseline). Shown on the website only.
    drivers = {}
    try:
        params = model.params
        w_min = np.asarray(min_weights, dtype=float)
        w_min = w_min / max(1e-12, w_min.sum())
        driver_terms = {
            "Recent scoring form": ["FORM_PPM_SCALED"],
            "Usage rate": ["FORM_USAGE_SCALED"],
            "Opponent defense & matchup": ["DEF_SCALED", "ZONE_MATCHUP_SCALED"],
            "Game pace": ["PACE_SCALED"],
            "Spread / game script": ["MARGIN_SCALED", "ABS_MARGIN_SCALED"],
            "Home / away": ["HOME_GAME"],
            "Rest and back-to-back": ["IS_B2B"],
        }
        for label, terms in driver_terms.items():
            lin = 0.0
            for term in terms:
                if term in params.index and term in scaled_grid.columns:
                    x = float(np.dot(w_min, scaled_grid[term].to_numpy(dtype=float)))
                    if term == "HOME_GAME":
                        x -= 0.5
                    lin += float(params[term]) * x
            drivers[label] = round(raw_model_mean * (1.0 - float(np.exp(-lin))), 2)
        if abs(float(usage_multiplier) - 1.0) > 1e-6 or abs(float(teammate_min_bonus)) > 1e-6:
            drivers["Injuries / minutes adjustment"] = round(
                raw_model_mean * (1.0 - 1.0 / float(usage_multiplier)), 2)
    except Exception:
        drivers = {}

    cached_dist = {
        'mu_base': mu_base,
        'min_weights': min_weights,
        'raw_alpha': raw_alpha,
        'alpha': unblended_alpha,
        'eta_std': eta_std,
        'min_mean_rel_std': min_mean_rel_std,
        'prior_games_count': float(len(p_sub)),
        'raw_model_mean': raw_model_mean,
        'raw_model_median': raw_model_median,
        'raw_model_std': raw_model_std,
        'has_injury_catalyst': bool((float(usage_multiplier) > 1.01) or (float(teammate_min_bonus) > 0.1)),
        'is_stale': is_stale,
        'p_last': p_last,
        'p_age': p_age,
        't_last': t_last
    }
    state['last_dist'] = cached_dist

    base_res = {
        "PLAYER_ID": pid_str,
        "PLAYER_NAME": get_player_name_by_id(pid_str),
        "TEAM": latest_team,
        "OPPONENT": opponent,
        "GAME_DATE": str(ref_ts.date()),
        "BOOK": str(book),
        "IS_HOME": int(is_home),
        "IS_B2B": int(is_b2b),
        "VEGAS_SPREAD": round(abs_margin_model_input, 2),
        "PROJ_MINUTES": round(proj_mins, 2),
        "FOUL_RISK_FACTOR": round(foul_risk, 2),
        "USAGE_MULT": round(float(usage_multiplier), 3),
        "MATCHUP_MULT": round(reported_matchup_mult, 3),
        "RAW_MODEL_MEAN": round(raw_model_mean, 2),
        "RAW_MODEL_MEDIAN": round(raw_model_median, 2),
        "BANKROLL": round(bankroll, 2),
        "LAST_PLAYER_GAME": p_last,
        "MODEL_VERSION": "v4.0_60p_phase123_deployed",
        "_DRIVERS": drivers,
        "PRIOR_GAMES": int(len(p_sub)),
    }

    res = _price_quote_from_cached_dist(
        base_result=base_res,
        cached_dist=cached_dist,
        book=book,
        prop_line=prop_line,
        over_odds=over_odds,
        under_odds=under_odds,
        market_blend_weight=market_blend_weight,
        use_dynamic_blend=use_dynamic_blend,
        max_median_divergence=max_median_divergence,
        min_ev_threshold=min_ev_threshold,
        strict_sanity_gate=strict_sanity_gate,
        strict_staleness_gate=strict_staleness_gate,
        bankroll=bankroll
    )
    return res, state


def format_prop_report(result: Dict[str, Any]) -> str:
    r = dict(result)

    if "NO MODEL" in r.get('RECOMMENDED_ACTION', ''):
        return (f"\n{'='*78}\n  PLAYER PROP EVALUATION: {r.get('PLAYER_NAME', 'Unknown').upper()}\n{'='*78}\n"
                f"  >>> RECOMMENDED ACTION: {r['RECOMMENDED_ACTION']}\n{'='*78}")

    for key in ['VEGAS_SPREAD', 'PROJ_MINUTES', 'PROP_LINE', 'BLENDED_PROJ_MEAN',
                'BLENDED_PROJ_MEDIAN', 'BLENDED_PROJ_STD', 'RAW_MODEL_MEAN',
                'RAW_MODEL_MEDIAN', 'MKT_PROB_OVER', 'MKT_PROB_UNDER',
                'BLENDED_PROB_OVER', 'BLENDED_PROB_UNDER', 'PUSH_PROB',
                'RAW_MODEL_PROB_OVER', 'EV_OVER', 'EV_UNDER', 'BEST_EV',
                'CONSERVATIVE_EV', 'STAKE', 'BANKROLL']:
        if r.get(key) is None:
            r[key] = 0.0

    matchup_loc = "vs." if r.get("IS_HOME", 1) == 1 else "@"
    b2b_tag = "Yes (2nd night of B2B)" if r.get("IS_B2B", 0) == 1 else "No (Rested)"

    over_odds = r.get('OVER_ODDS', -110)
    under_odds = r.get('UNDER_ODDS', -110)
    over_odds_str = f"+{over_odds}" if over_odds > 0 else f"{over_odds}"
    under_odds_str = f"+{under_odds}" if under_odds > 0 else f"{under_odds}"
    ev_o_pct = r['EV_OVER'] * 100.0
    ev_u_pct = r['EV_UNDER'] * 100.0

    over_marker = " <-- BEST SIDE" if r.get('BEST_SIDE') == 'OVER' else ""
    under_marker = " <-- BEST SIDE" if r.get('BEST_SIDE') == 'UNDER' else ""

    lines = [
        "",
        "=" * 78,
        f"  PLAYER PROP EVALUATION: {r.get('PLAYER_NAME', '')[:20].upper()} ({r.get('TEAM', '')} {matchup_loc} {r.get('OPPONENT', '')})",
        "=" * 78,
        f"  >>> RECOMMENDED ACTION: {r.get('RECOMMENDED_ACTION', '')}",
        "-" * 78,
        "  1. GAME & ROTATION CONTEXT",
        f"     Matchup          : {r.get('TEAM', '')} {matchup_loc} {r.get('OPPONENT', '')} | Back-to-Back: {b2b_tag}",
        f"     Projected Mins   : {r['PROJ_MINUTES']:.1f} min | Expected Abs Margin: {r['VEGAS_SPREAD']:.1f} pts",
        f"     Context Scalars  : Usage x{r.get('USAGE_MULT', 1.0):.2f} | Zone Matchup x{r.get('MATCHUP_MULT', 1.0):.2f} | Foul Risk {r.get('FOUL_RISK_FACTOR', 1.0):.2f}",
        f"     Last Logged Game : {r.get('LAST_PLAYER_GAME', 'N/A')} | Book: {r.get('BOOK', 'DEFAULT')} (Blend w={r.get('EFFECTIVE_BLEND_WEIGHT', 0.40):.2f})",
        "",
        "  2. POINTS DISTRIBUTION PROJECTION (vs. Prop Line " + f"{r['PROP_LINE']})",
        f"     Blended Projection: {r['BLENDED_PROJ_MEAN']:.2f} Mean | {r['BLENDED_PROJ_MEDIAN']:.2f} Median "
        f"(SD: +/-{r['BLENDED_PROJ_STD']:.2f} pts | 50% Range: {r.get('BLENDED_IQR_25_75', '')})",
        f"     Raw GLM Projection: {r['RAW_MODEL_MEAN']:.2f} Mean | {r['RAW_MODEL_MEDIAN']:.2f} Median "
        f"(Raw P(Over): {r['RAW_MODEL_PROB_OVER'] * 100:.1f}%)",
        "",
        "  3. MARKET VS. MODEL PRICING & EXPECTED VALUE (EV)",
        "     Side    Book Odds   Mkt Prob (No-Vig)   Model Win%   Model Fair Odds   Expected Value",
        "     -----   ---------   -----------------   ----------   ---------------   --------------",
        f"     OVER    {over_odds_str:>9}   {r['MKT_PROB_OVER'] * 100:>16.1f}%   "
        f"{r['BLENDED_PROB_OVER'] * 100:>9.1f}%   {r.get('FAIR_OVER_ODDS', ''):>15}   "
        f"{ev_o_pct:>+13.2f}%{over_marker}",
        f"     UNDER   {under_odds_str:>9}   {r['MKT_PROB_UNDER'] * 100:>16.1f}%   "
        f"{r['BLENDED_PROB_UNDER'] * 100:>9.1f}%   {r.get('FAIR_UNDER_ODDS', ''):>15}   "
        f"{ev_u_pct:>+13.2f}%{under_marker}",
    ]
    if r['PUSH_PROB'] > 0:
        lines.append(f"     PUSH         N/A                 0.0%   {r['PUSH_PROB'] * 100:>9.1f}%               N/A            0.00%")

    lines.extend([
        "-" * 78,
        "  4. DECISION SUMMARY & STAKING",
        f"     Verdict          : {r.get('RECOMMENDATION', '')} (Conservative Lower-Bound EV: {r['CONSERVATIVE_EV'] * 100:+.2f}%, SE: {r.get('PROB_STD_ERROR', 0.0) * 100:.2f}%)",
        f"     Suggested Stake  : ${r['STAKE']:.2f} (on ${r['BANKROLL']:.0f} bankroll; Baker-McHale Shrunk Quarter-Kelly)",
        f"     Gating / Notes   : {r.get('PASS_REASON', '')}",
        "=" * 78,
    ])
    return "\n".join(lines)


def print_prop_report(result: Dict[str, Any]) -> None:
    print(format_prop_report(result))


def evaluate_prop_slate(
    slate_props: List[Dict[str, Any]],
    model,
    df_players: pd.DataFrame,
    df_teams: pd.DataFrame,
    df_train: pd.DataFrame,
    scaler_params: Dict,
    player_alphas: Dict,
    minutes_model: Dict,
    bankroll: float = 1000.0,
    pretip_scraper: Optional[PreTipInjuryLineupScraper] = None,
    **kwargs
) -> pd.DataFrame:
    if pretip_scraper is not None:
        slate_props = pretip_scraper.enrich_slate_with_pretip_context(
            slate_props, as_of_date=kwargs.get('reference_date')
        )

    rows = []
    current_state = {
        'df_players': df_players, 'df_teams': df_teams, 'df_train': df_train,
        'model': model, 'scaler_params': scaler_params,
        'player_alphas': player_alphas, 'minutes_model': minutes_model
    }

    for item in slate_props:
        try:
            if 'player_id' in item and item['player_id'] is not None:
                pid = normalize_pid_str(item['player_id'])
            else:
                pid_int, _ = get_player_id_by_name(item['player_name'])
                pid = normalize_pid_str(pid_int)

            item_kwargs = dict(kwargs)
            for opt_k in [
                'usage_multiplier', 'teammate_min_bonus', 'matchup_multiplier',
                'player_team', 'book', 'player_archetype', 'opponent_defense_zones', 'use_dynamic_blend'
            ]:
                if opt_k in item:
                    item_kwargs[opt_k] = item[opt_k]

            res, current_state = evaluate_prop_deterministic(
                player_id=pid, opponent=item['opponent'], is_home=item.get('is_home', 1),
                is_b2b=item.get('is_b2b', 0), vegas_spread=item.get('vegas_spread', None),
                prop_line=item['prop_line'], over_odds=item.get('over_odds', -110), under_odds=item.get('under_odds', -110),
                model=current_state['model'], df_players=current_state['df_players'],
                df_teams=current_state['df_teams'], df_train=current_state['df_train'],
                scaler_params=current_state['scaler_params'], player_alphas=current_state['player_alphas'],
                minutes_model=current_state['minutes_model'], bankroll=bankroll, **item_kwargs
            )
            rows.append(res)
        except Exception as e:
            name = item.get('player_name', item.get('player_id', 'Unknown'))
            print(f"Skipping {name} due to error: {e}")

    valid_rows = [r for r in rows if "NO MODEL" not in r.get("RECOMMENDED_ACTION", "")]
    df_slate = pd.DataFrame(valid_rows)

    if df_slate.empty:
        print("\n[WARNING] All slate items failed or hit 'NO MODEL'. No valid predictions generated.")
        return df_slate

    df_slate = apply_portfolio_kelly_scaling(df_slate, bankroll=bankroll)
    df_slate['_IS_BET'] = df_slate['RECOMMENDATION'].astype(str).str.startswith('BET').astype(int)
    df_slate['_IS_UNGATED'] = (
        ~df_slate['PASS_REASON'].astype(str).str.startswith(('STALE_DATA', 'SANITY_GATE'))
    ).astype(int)
    df_slate = (
        df_slate.sort_values(by=['_IS_BET', '_IS_UNGATED', 'CONSERVATIVE_EV', 'BEST_EV'], ascending=[False, False, False, False])
        .drop(columns=['_IS_BET', '_IS_UNGATED'])
        .reset_index(drop=True)
    )

    print("\n" + "=" * 112)
    print("  NBA PROP SLATE SUMMARY — RANKED BY ACTIONABILITY & CONSERVATIVE EXPECTED VALUE (EV)")
    print("=" * 112)
    header = (
        f"  {'PLAYER':<24} {'MATCHUP':<10} {'LINE':>6} {'PROJ(MED)':>10} "
        f"{'BEST SIDE':<12} {'WIN%':>6} {'FAIR':>6} {'BEST EV':>8}  {'RECOMMENDED ACTION'}"
    )
    print(header)
    print("  " + "-" * 108)
    for _, r in df_slate.iterrows():
        if "NO MODEL" in r.get('RECOMMENDED_ACTION', ''):
            print(f"  {r['PLAYER_NAME'][:24]:<24} {'N/A':<10} {r.get('PROP_LINE', 0):>6.1f} {'N/A':>10} {'N/A':<12} {'N/A':>6} {'N/A':>6} {0.0:>+7.2f}%  PASS (No Model)")
            continue

        m_str = f"{'vs' if r['IS_HOME'] == 1 else '@'} {r['OPPONENT']}"
        win_p = r['BLENDED_PROB_OVER'] if r['BEST_SIDE'] == 'OVER' else r['BLENDED_PROB_UNDER']
        fair_o = r['FAIR_OVER_ODDS'] if r['BEST_SIDE'] == 'OVER' else r['FAIR_UNDER_ODDS']
        odds_used = r['OVER_ODDS'] if r['BEST_SIDE'] == 'OVER' else r['UNDER_ODDS']
        odds_s = f"+{odds_used}" if odds_used > 0 else f"{odds_used}"
        side_s = f"{r['BEST_SIDE']} ({odds_s})"
        pass_r = str(r.get('PASS_REASON', 'NONE'))
        if r['RECOMMENDATION'].startswith("BET"):
            action_short = f"{r['RECOMMENDATION']} {r['PROP_LINE']} (${r['STAKE']:.2f})"
        elif pass_r.startswith("STALE_DATA") or pass_r.startswith("SANITY_GATE") or pass_r.startswith("DUPLICATE"):
            action_short = f"PASS — {pass_r}"
        else:
            action_short = f"PASS (Lean {r['BEST_SIDE']} {r['BEST_EV'] * 100:+.1f}% EV)"
        print(
            f"  {r['PLAYER_NAME'][:24]:<24} {m_str:<10} {r['PROP_LINE']:>6.1f} "
            f"{r['BLENDED_PROJ_MEAN']:>4.1f}({r['BLENDED_PROJ_MEDIAN']:>4.1f}) "
            f"{side_s:<12} {win_p * 100:>5.1f}% {fair_o:>6} {r['BEST_EV'] * 100:>+7.2f}%  {action_short}"
        )
    print("=" * 112)
    return df_slate


def build_default_sample_slate(df_train: pd.DataFrame) -> List[Dict[str, Any]]:
    available_pids = list(normalize_pid_series(df_train['PLAYER_ID']).unique())
    preferred_specs = [
        ("1628983", {"opponent": "DEN", "is_home": 1, "is_b2b": 0, "prop_line": 28.5, "over_odds": -110, "under_odds": -110}),
        ("203999",  {"opponent": "OKC", "is_home": 0, "is_b2b": 0, "prop_line": 26.5, "over_odds": -115, "under_odds": -105}),
        ("201939",  {"opponent": "LAL", "is_home": 1, "is_b2b": 1, "prop_line": 25.5, "over_odds": -105, "under_odds": -115}),
        ("1641705", {"opponent": "HOU", "is_home": 1, "is_b2b": 0, "prop_line": 22.5, "over_odds": -110, "under_odds": -110}),
        ("1630169", {"opponent": "MIL", "is_home": 0, "is_b2b": 0, "prop_line": 19.5, "over_odds": -112, "under_odds": -108}),
        ("1629675", {"opponent": "DEN", "is_home": 1, "is_b2b": 0, "prop_line": 14.5, "over_odds": -110, "under_odds": -110}),
    ]
    slate = []
    used_pids = set()
    for pid_str, spec in preferred_specs:
        if pid_str in available_pids:
            entry = dict(spec)
            entry["player_id"] = int(pid_str)
            slate.append(entry)
            used_pids.add(pid_str)

    fallback_opps = [("BOS", 1, -110, -110), ("DEN", 0, -115, -105), ("LAL", 1, -105, -115)]
    for pid_str in available_pids:
        if len(slate) >= 6:
            break
        if pid_str in used_pids:
            continue
        p_rows = df_train[normalize_pid_series(df_train['PLAYER_ID']) == pid_str]
        recent_pts = float(p_rows['PTS'].tail(15).mean()) if not p_rows.empty else 22.5
        half_line = np.floor(recent_pts) + 0.5
        opp, is_h, o_odds, u_odds = fallback_opps[len(slate) % len(fallback_opps)]
        if not p_rows.empty and str(p_rows.iloc[-1]['TEAM_ABBREVIATION']) == opp:
            opp = "NYK" if opp != "NYK" else "DAL"
        slate.append({
            "player_id": int(pid_str),
            "opponent": opp,
            "is_home": is_h,
            "is_b2b": 0,
            "prop_line": half_line,
            "over_odds": o_odds,
            "under_odds": u_odds,
        })
        used_pids.add(pid_str)

    return slate


def _infer_missing_opponent_for_quote(
    quote: Dict[str, Any], df_players: pd.DataFrame, df_teams: pd.DataFrame
) -> Dict[str, Any]:
  q = dict(quote)
  opp_str = str(q.get('opponent', '')).strip().upper()
  if opp_str in VALID_NBA_TEAMS or opp_str in TEAM_ALIASES:
    q['opponent'] = resolve_team_abbrev(opp_str)
    return q

  raw_pid = q.get('player_id')
  if raw_pid is None and 'player_name' in q:
    pid_int, _ = get_player_id_by_name(q['player_name'])
    pid_str = normalize_pid_str(pid_int)
  else:
    pid_str = normalize_pid_str(raw_pid)

  # The opponent is never guessed: the old code picked an arbitrary team (or
  # 'DEN'/'OKC'), which priced the prop against the wrong defense.
  raise ValueError(
      f"Quote for player {q.get('player_name') or pid_str} has no valid opponent"
      f" ('{opp_str}'). Add an OPP column to the lines file."
  )


def evaluate_logged_daily_lines(
    model,
    df_players: pd.DataFrame,
    df_teams: pd.DataFrame,
    df_train: pd.DataFrame,
    scaler_params: Dict,
    player_alphas: Dict,
    minutes_model: Dict,
    today_csv: str = 'data/lines/lines_today.csv',
    log_csv: str = 'data/lines/lines_log.csv',
    game_date: Optional[str] = None,
    bankroll: float = 1000.0,
    market_blend_weight: float = 0.40,
    pretip_scraper: Optional[PreTipInjuryLineupScraper] = None,
    auto_log_bets: bool = True,
    tracker_filepath: str = 'bet_tracker.csv',
    **kwargs,
) -> pd.DataFrame:
  """Loads daily prop lines logged by `logger1.py` and runs EV evaluation."""
  quotes = HistoricalAndLiveOddsFeedEngine.load_logged_lines_slate(
      today_csv=today_csv,
      log_csv=log_csv,
      game_date=game_date,
      snapshot_type='pre_tip',
  )
  if not quotes:
    print(f'[Info] No logged daily lines found in {today_csv} or {log_csv}.')
    return pd.DataFrame()

  # Lines for games already played are skipped unless a game_date was asked for
  # explicitly: the model is trained on games up to today, so pricing an old line
  # would use results it already knows and log a meaningless "bet".
  if game_date is None:
    today_str = str(pd.Timestamp.now().date())
    past = [q for q in quotes if q.get('game_date') and str(q['game_date']) < today_str]
    if past:
      dates = sorted({str(q['game_date']) for q in past})
      print(
          f'[Skip] {len(past)} line(s) are for past game date(s) {dates}.'
          ' Log fresh lines with logger1.py, or pass game_date= to re-run them.'
      )
      quotes = [q for q in quotes if q not in past]
    if not quotes:
      return pd.DataFrame()
  else:
    auto_log_bets = False  # re-running an old slate never writes to the tracker

  enriched_quotes = []
  for q in quotes:
    try:
      enriched_quotes.append(
          _infer_missing_opponent_for_quote(q, df_players, df_teams)
      )
    except ValueError as err:
      print(f'[Skip] {err}')
  if not enriched_quotes:
    print('[Info] No quotes with a valid opponent to evaluate.')
    return pd.DataFrame()
  books_present = {
      str(q.get('book', 'DEFAULT')).upper() for q in enriched_quotes
  }
  print(
      f'\n[Daily Lines Feed] Loaded {len(enriched_quotes)} prop quote(s) across'
      f' {len(books_present)} book(s): {sorted(books_present)}'
  )

  if len(books_present) > 1:
    eval_kwargs = dict(kwargs)
    eval_kwargs.update({
        'model': model,
        'df_players': df_players,
        'df_teams': df_teams,
        'df_train': df_train,
        'scaler_params': scaler_params,
        'player_alphas': player_alphas,
        'minutes_model': minutes_model,
        'bankroll': bankroll,
        'market_blend_weight': market_blend_weight,
    })
    df_slate = shop_multi_book_props(
        enriched_quotes, eval_kwargs, pretip_scraper=pretip_scraper
    )
  else:
    df_slate = evaluate_prop_slate(
        enriched_quotes,
        model=model,
        df_players=df_players,
        df_teams=df_teams,
        df_train=df_train,
        scaler_params=scaler_params,
        player_alphas=player_alphas,
        minutes_model=minutes_model,
        bankroll=bankroll,
        market_blend_weight=market_blend_weight,
        pretip_scraper=pretip_scraper,
        **kwargs,
    )

  date_by_pid = {
      normalize_pid_str(q.get('player_id', '')): q['game_date']
      for q in enriched_quotes
      if q.get('game_date') and q.get('player_id') is not None
  }
  if not df_slate.empty and date_by_pid:
    for idx_s, row_s in df_slate.iterrows():
      pid_s = normalize_pid_str(row_s.get('PLAYER_ID', ''))
      if pid_s in date_by_pid:
        df_slate.at[idx_s, 'GAME_DATE'] = date_by_pid[pid_s]

  if not df_slate.empty and auto_log_bets:
    logged_cnt = 0
    for _, row in df_slate.iterrows():
      if str(row.get('RECOMMENDATION', '')).startswith('BET'):
        rec_dict = row.to_dict()
        rec_dict['TIMESTAMP'] = pd.Timestamp.now().isoformat()
        clv_logger(rec_dict, filepath=tracker_filepath)
        logged_cnt += 1
    if logged_cnt > 0:
      print(
          f'[Tracker] Auto-logged {logged_cnt} actionable BET recommendation(s)'
          f' to {tracker_filepath}.'
      )

  return df_slate


def _parse_yes_no_flag(prompt_text: str, default: int = 0) -> int:
  raw = input(prompt_text).strip().lower()
  if not raw:
    return int(default)
  if raw in ('1', 'y', 'yes', 'true', 'home', 'h'):
    return 1
  if raw in ('0', 'n', 'no', 'false', 'away', 'a'):
    return 0
  raise ValueError(f"Expected 1/0 or y/n, got '{raw}'.")


def interactive_evaluator(
    model,
    df_players: pd.DataFrame,
    df_teams: pd.DataFrame,
    df_train: pd.DataFrame,
    scaler_params: Dict,
    player_alphas: Dict,
    minutes_model: Dict,
    validation_passed: bool = True,
    force_launch: bool = False,
    bankroll: float = 1000.0,
    injury_engine: Optional[TeammateAvailabilityEngine] = None,
    pretip_scraper: Optional[PreTipInjuryLineupScraper] = None,
    market_blend_weight: float = 0.40,
) -> None:
  if not validation_passed and not force_launch:
    print(
        '\n[WARNING] Out-of-sample validation did not pass all calibration'
        ' gates. Proceeding in advisory mode.'
    )

  active_seasons = sorted(df_players['SEASON'].astype(str).unique())
  print('\n--- NBA Prop Evaluator (Interactive Mode) ---')
  print(
      "Commands: Player Name/ID | 'slate' (evaluate data/lines/lines_today.csv)"
      " | 'audit' | 'q'"
  )
  while True:
    try:
      name_input = input(
          "\nEnter Player Name/ID, 'slate', 'audit', or 'q': "
      ).strip()
    except EOFError:
      break
    if not name_input or name_input.lower() == 'q':
      break
    if name_input.lower() == 'audit':
      run_postgame_clv_audit()
      continue
    if name_input.lower() in ('slate', 'lines', 'today'):
      df_logged_slate = evaluate_logged_daily_lines(
          model=model,
          df_players=df_players,
          df_teams=df_teams,
          df_train=df_train,
          scaler_params=scaler_params,
          player_alphas=player_alphas,
          minutes_model=minutes_model,
          bankroll=bankroll,
          market_blend_weight=market_blend_weight,
          pretip_scraper=pretip_scraper,
      )
      if not df_logged_slate.empty:
        print_prop_report(df_logged_slate.iloc[0].to_dict())
      continue

    try:
      player_id, full_name = get_player_id_by_name(name_input)
      pid_str = normalize_pid_str(player_id)
      print(f"--> Matched '{name_input}' to {full_name} (ID: {pid_str})")

      if pid_str not in set(normalize_pid_series(df_train['PLAYER_ID']).unique()):
        print(
            f"--> '{full_name}' is not in the trained dataset. Fetching data"
            ' and retraining model...'
        )
        try:
          df_new_player = fetch_player_data([pid_str], seasons=active_seasons)
          df_players = pd.concat(
              [
                  df_players[
                      normalize_pid_series(df_players['PLAYER_ID']) != pid_str
                  ],
                  df_new_player,
              ],
              ignore_index=True,
          )
          df_train, model, scaler_params, player_alphas, minutes_model = (
              prepare_and_train(df_players, df_teams)
          )
          if injury_engine is not None:
            injury_engine = TeammateAvailabilityEngine(df_players)
            if pretip_scraper is not None:
              pretip_scraper.injury_engine = injury_engine
          print(f'--> Successfully integrated {full_name} into the model.')
        except Exception as fetch_err:
          print(
              f'Warning: Could not fetch full history for {full_name}'
              f' ({fetch_err}); using prior fallback.'
          )

      opp_raw = input('Opponent Team (e.g., DEN or Nuggets): ').strip()
      opp = resolve_team_abbrev(opp_raw)
      is_home = _parse_yes_no_flag(
          'Home Game? (1/y=Yes, 0/n=No) [default 1]: ', default=1
      )
      is_b2b = _parse_yes_no_flag(
          'Second Night of Back-to-Back? (1/y=Yes, 0/n=No) [default 0]: ',
          default=0,
      )
      spread_str = input(
          'Vegas Point Spread (e.g., -6.5, or Enter to infer from Net Rating): '
      ).strip()
      spread = float(spread_str) if spread_str else None

      usg_mult = 1.0
      tm_min_bonus = 0.0
      if pretip_scraper is not None:
        usg_mult, tm_min_bonus = (
            pretip_scraper.compute_player_pretip_adjustments(pid_str)
        )
      if injury_engine:
        inactive_raw = input(
            'Additional Inactive Teammate Names or IDs (comma separated, or'
            ' Enter for Pre-Tip Default): '
        ).strip()
        if inactive_raw:
          inactive_items = [
              i.strip() for i in inactive_raw.split(',') if i.strip()
          ]
          if pretip_scraper is not None:
            usg_mult, tm_min_bonus = (
                pretip_scraper.compute_player_pretip_adjustments(
                    pid_str, extra_inactive_teammates=inactive_items
                )
            )
          else:
            usg_mult, tm_min_bonus = injury_engine.get_inactive_impact(
                pid_str, inactive_items
            )

      line = float(input('Prop Line (e.g., 27.5): ').strip())
      odds_o_str = input('Over Odds (e.g., -115) [default -110]: ').strip()
      odds_u_str = input('Under Odds (e.g., -105) [default -110]: ').strip()
      book_str = (
          input('Sportsbook Name [default DEFAULT]: ').strip() or 'DEFAULT'
      )
      odds_o = int(odds_o_str) if odds_o_str else -110
      odds_u = int(odds_u_str) if odds_u_str else -110

      result, state = evaluate_prop_deterministic(
          player_id=pid_str,
          opponent=opp,
          is_home=is_home,
          is_b2b=is_b2b,
          vegas_spread=spread,
          prop_line=line,
          over_odds=odds_o,
          under_odds=odds_u,
          model=model,
          df_players=df_players,
          df_teams=df_teams,
          df_train=df_train,
          scaler_params=scaler_params,
          player_alphas=player_alphas,
          minutes_model=minutes_model,
          market_blend_weight=market_blend_weight,
          bankroll=bankroll,
          usage_multiplier=usg_mult,
          teammate_min_bonus=tm_min_bonus,
          book=book_str,
      )

      df_players, df_train, model = (
          state['df_players'],
          state['df_train'],
          state['model'],
      )
      scaler_params, player_alphas, minutes_model = (
          state['scaler_params'],
          state['player_alphas'],
          state['minutes_model'],
      )

      print_prop_report(result)

      if 'NO MODEL' not in result.get('RECOMMENDED_ACTION', ''):
        log = (
            input('\nLog this evaluation to bet_tracker.csv? (y/n): ')
            .strip()
            .lower()
        )
        if log == 'y':
          result['TIMESTAMP'] = pd.Timestamp.now().isoformat()
          clv_logger(result)
          print('Saved to bet_tracker.csv.')

    except Exception as e:
      print(f'\n[Input/Evaluation Error]: {e}')
