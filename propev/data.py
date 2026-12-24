"""Fetching and caching NBA game logs, plus feature engineering."""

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

from .config import CURRENT_SEASON, CURRENT_SEASON_CACHE_MAX_AGE_HOURS
from .config import CACHE_DIR, DEFAULT_PLAYER_ARCHETYPES, DEFAULT_PLAYER_PROFILES, DEFAULT_PLAYER_TEAMS, DEFAULT_SEASONS, DEFAULT_TARGET_PIDS, DEFAULT_TEAM_DEFENSE_ZONES, HAS_NBA_API, VALID_NBA_TEAMS, playergamelog, teamgamelogs
from .players import normalize_pid_series, normalize_pid_str


def _cache_is_usable(cache_path: str, season: str, force_refresh: bool) -> bool:
    """
    A cached season file is reused unless a refresh is forced, or it belongs to the
    season currently being played and is older than CURRENT_SEASON_CACHE_MAX_AGE_HOURS.
    Completed seasons never change, so their cache is kept indefinitely.
    """
    if not os.path.exists(cache_path) or force_refresh:
        return False
    if str(season) == CURRENT_SEASON:
        age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        return age_hours <= CURRENT_SEASON_CACHE_MAX_AGE_HOURS
    return True


# %% [Cell 2] Shared Feature Engineering Pipeline, Tracking Defense & Data Ingestion
def _parse_minutes_value(val) -> float:
    if pd.isna(val):
        return 0.0
    s = str(val).strip()
    if not s or s.lower() == 'none':
        return 0.0
    if ':' in s:
        parts = s.split(':')
        return float(parts[0]) + (float(parts[1]) / 60.0 if len(parts) > 1 and parts[1] else 0.0)
    try:
        return float(s)
    except ValueError:
        return 0.0


def _robust_rolling_std(series: pd.Series, window: int = 15, min_periods: int = 3) -> pd.Series:
    """
    Blends sample standard deviation with MAD-scaled dispersion on shifted values
    so a single injury/early-exit game does not inflate regulation variance for 15 games.
    """
    shifted = series.shift(1)
    raw_std = shifted.rolling(window, min_periods=min_periods).std()
    roll_med = shifted.rolling(window, min_periods=min_periods).median()
    abs_dev = (shifted - roll_med).abs()
    mad_std = 1.4826 * abs_dev.rolling(window, min_periods=min_periods).median()
    blended = 0.55 * mad_std.fillna(raw_std) + 0.45 * raw_std
    return blended.fillna(3.8).clip(lower=1.5, upper=7.5)


def _player_season_regressed_ewm(
    shifted_series: pd.Series,
    seasons: pd.Series,
    anchor_series: pd.Series,
    span: int = 15,
    offseason_keep: float = 0.62
) -> pd.Series:
    """
    Computes a strictly causal EWM on already-shifted player game logs that regresses
    short-window form toward the longer-horizon anchor across NBA season boundaries,
    preventing stale April streaks from contaminating October opening-week projections.
    """
    vals = shifted_series.values.astype(float)
    seas = seasons.astype(str).values
    anchors = anchor_series.values.astype(float)
    out = np.full(len(vals), np.nan, dtype=float)
    alpha = 2.0 / (span + 1.0)
    curr = np.nan
    prev_season = None
    valid_count = 0

    for i, (v, s) in enumerate(zip(vals, seas)):
        anc = float(anchors[i]) if not np.isnan(anchors[i]) else curr
        if prev_season is not None and s != prev_season and not np.isnan(curr) and not np.isnan(anc):
            curr = offseason_keep * curr + (1.0 - offseason_keep) * anc
        if not np.isnan(v):
            valid_count += 1
            curr = v if np.isnan(curr) else (alpha * v + (1.0 - alpha) * curr)
        if valid_count >= 3 and not np.isnan(curr):
            out[i] = curr
        prev_season = s
    return pd.Series(out, index=shifted_series.index)


def _compute_schedule_fatigue_density(dates: pd.Series, seasons: pd.Series) -> pd.Series:
    """
    Computes the number of prior games played by the player in the preceding 6 calendar days
    within the same season (e.g., 2.0 on the 3rd game in 4 nights, 3.0 on 4th in 6 nights).
    Captures cumulative multi-game schedule fatigue beyond binary B2B flags.
    """
    dt_vals = pd.to_datetime(dates).values.astype('datetime64[D]')
    seas = seasons.astype(str).values
    out = np.zeros(len(dt_vals), dtype=float)
    for i in range(len(dt_vals)):
        cnt = 0.0
        for j in range(i - 1, max(-1, i - 6), -1):
            if seas[j] != seas[i]:
                break
            days_diff = int((dt_vals[i] - dt_vals[j]) / np.timedelta64(1, 'D'))
            if 1 <= days_diff <= 6:
                cnt += 1.0
            elif days_diff > 6:
                break
        out[i] = cnt
    return pd.Series(out, index=dates.index)


def engineer_player_features(df_raw: pd.DataFrame, prior_ppm: float = 0.65, prior_usage: float = 0.55) -> pd.DataFrame:
    df = df_raw.copy()
    if 'PLAYER_ID' not in df.columns and 'Player_ID' in df.columns:
        df['PLAYER_ID'] = df['Player_ID']
    df['PLAYER_ID'] = normalize_pid_series(df['PLAYER_ID'])
    df['SEASON'] = df['SEASON'].astype(str)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'], format="mixed").dt.tz_localize(None)

    if 'OPPONENT' not in df.columns and 'MATCHUP' in df.columns:
        df['OPPONENT'] = df['MATCHUP'].str[-3:]
    if 'TEAM_ABBREVIATION' not in df.columns and 'MATCHUP' in df.columns:
        df['TEAM_ABBREVIATION'] = df['MATCHUP'].str[:3]

    if 'MINUTES' not in df.columns:
        df['MINUTES'] = df['MIN'].apply(_parse_minutes_value) if 'MIN' in df.columns else 0.0

    for stat_col in ['FGA', 'FTA', 'TOV', 'PF', 'FG3A']:
        if stat_col not in df.columns:
            df[stat_col] = np.nan

    df = df[(df['MINUTES'] > 0) | (df['PTS'].isna())].sort_values(
        by=['PLAYER_ID', 'GAME_DATE']
    )
    df = df.drop_duplicates(subset=['PLAYER_ID', 'GAME_DATE'], keep='last').reset_index(drop=True)

    df['HOME_GAME'] = df['MATCHUP'].str.contains('vs.').astype(int)
    df['USAGE_EVENTS'] = df['FGA'] + 0.44 * df['FTA'] + df['TOV']
    df['TSA'] = (df['FGA'] + 0.44 * df['FTA']).clip(lower=0.5)
    df['FTA_TO_FGA'] = (df['FTA'] / df['FGA'].clip(lower=1.0)).clip(lower=0.0, upper=1.2)

    df['DAYS_REST'] = (
        df.groupby(['PLAYER_ID', 'SEASON'])['GAME_DATE']
        .diff()
        .dt.days
        .fillna(3.0)
        .clip(lower=1.0, upper=7.0)
    )
    df['IS_B2B'] = (df['DAYS_REST'] == 1.0).astype(int)
    df['IS_WELL_RESTED'] = (df['DAYS_REST'] >= 3.0).astype(int)

    fatigue_list = []
    for _, grp_f in df.groupby('PLAYER_ID', sort=False):
        fatigue_list.append(_compute_schedule_fatigue_density(grp_f['GAME_DATE'], grp_f['SEASON']))
    df['GAMES_IN_LAST_6D'] = pd.concat(fatigue_list).sort_index() if fatigue_list else 0.0
    df['FATIGUE_LOAD'] = (df['IS_B2B'] * 0.65 + (df['GAMES_IN_LAST_6D'] >= 3.0).astype(float) * 0.45 - df['IS_WELL_RESTED'] * 0.25)

    grp = df.groupby('PLAYER_ID', group_keys=False)
    prior_games = grp['MINUTES'].transform(lambda x: x.shift(1).expanding().count()).fillna(0.0)
    df['PRIOR_GAMES_COUNT'] = prior_games
    form_credibility = prior_games / (prior_games + 12.0)
    eff_credibility = prior_games / (prior_games + 24.0)
    base_credibility = prior_games / (prior_games + 4.0)
    career_credibility = prior_games / (prior_games + 18.0)

    pts_ewm_40 = grp['PTS'].transform(lambda x: x.shift(1).ewm(span=40, min_periods=3).mean())
    min_ewm_40 = grp['MINUTES'].transform(lambda x: x.shift(1).ewm(span=40, min_periods=3).mean())
    usg_ewm_40 = grp['USAGE_EVENTS'].transform(lambda x: x.shift(1).ewm(span=40, min_periods=3).mean())
    tsa_ewm_40 = grp['TSA'].transform(lambda x: x.shift(1).ewm(span=40, min_periods=3).mean())
    pf_ewm_15 = grp['PF'].transform(lambda x: x.shift(1).ewm(span=15, min_periods=3).mean())
    fta_fga_ewm_30 = grp['FTA_TO_FGA'].transform(lambda x: x.shift(1).ewm(span=30, min_periods=3).mean()).fillna(0.28)

    pts_15_list, min_15_list, usg_15_list, tsa_15_list = [], [], [], []
    for pid_k, p_grp in df.groupby('PLAYER_ID', sort=False):
        idx_g = p_grp.index
        pts_15_list.append(_player_season_regressed_ewm(p_grp['PTS'].shift(1), p_grp['SEASON'], pts_ewm_40.loc[idx_g], span=15))
        min_15_list.append(_player_season_regressed_ewm(p_grp['MINUTES'].shift(1), p_grp['SEASON'], min_ewm_40.loc[idx_g], span=15))
        usg_15_list.append(_player_season_regressed_ewm(p_grp['USAGE_EVENTS'].shift(1), p_grp['SEASON'], usg_ewm_40.loc[idx_g], span=15))
        tsa_15_list.append(_player_season_regressed_ewm(p_grp['TSA'].shift(1), p_grp['SEASON'], tsa_ewm_40.loc[idx_g], span=15))

    pts_ewm_15 = pd.concat(pts_15_list).sort_index()
    min_ewm_15 = pd.concat(min_15_list).sort_index()
    usg_ewm_15 = pd.concat(usg_15_list).sort_index()
    tsa_ewm_15 = pd.concat(tsa_15_list).sort_index()

    pts_exp = grp['PTS'].transform(lambda x: x.shift(1).expanding(min_periods=3).mean())
    min_exp = grp['MINUTES'].transform(lambda x: x.shift(1).expanding(min_periods=3).mean())

    df['ROLLING_PPM_15'] = pts_ewm_15 / min_ewm_15.clip(lower=1.0)
    df['ROLLING_USAGE_15'] = usg_ewm_15 / min_ewm_15.clip(lower=1.0)
    df['BASE_PPM_EXP'] = pts_ewm_40 / min_ewm_40.clip(lower=1.0)
    df['CAREER_PPM_EXP'] = (pts_exp / min_exp.clip(lower=1.0)).fillna(df['BASE_PPM_EXP'])
    df['BASE_USAGE_EXP'] = usg_ewm_40 / min_ewm_40.clip(lower=1.0)
    df['ROLLING_FTA_TO_FGA'] = fta_fga_ewm_30

    tsa_per_min_15 = tsa_ewm_15 / min_ewm_15.clip(lower=1.0)
    tsa_per_min_40 = tsa_ewm_40 / min_ewm_40.clip(lower=1.0)
    pptsa_15 = (pts_ewm_15 / tsa_ewm_15.clip(lower=1.0)).clip(lower=0.70, upper=1.65)
    pptsa_40 = (pts_ewm_40 / tsa_ewm_40.clip(lower=1.0)).clip(lower=0.70, upper=1.65)

    regressed_ppm = (
        (0.70 * tsa_per_min_15 + 0.30 * tsa_per_min_40)
        * (0.40 * eff_credibility * pptsa_15 + (1.0 - 0.40 * eff_credibility) * pptsa_40)
    )
    ewm_ppm_anchor = 0.55 * regressed_ppm.fillna(df['ROLLING_PPM_15']) + 0.45 * df['BASE_PPM_EXP']
    blended_ppm_anchor = (1.0 - 0.35 * career_credibility) * ewm_ppm_anchor + (0.35 * career_credibility) * df['CAREER_PPM_EXP']

    pid_prior_ppm = df['PLAYER_ID'].map(
        lambda p: DEFAULT_PLAYER_PROFILES.get(int(p) if str(p).isdigit() else -1, (31.0, prior_ppm))[1]
    ).astype(float)
    df['SHRUNK_BASE_PPM'] = (
        base_credibility * blended_ppm_anchor.fillna(pid_prior_ppm) + (1.0 - base_credibility) * pid_prior_ppm
    ).clip(lower=0.15)
    df['LOG_BASE_PPM'] = np.log(df['SHRUNK_BASE_PPM'])

    raw_log_ppm = np.log((df['ROLLING_PPM_15'].clip(lower=0.05)) / (df['BASE_PPM_EXP'].clip(lower=0.05)))
    raw_log_usg = np.log((df['ROLLING_USAGE_15'].clip(lower=0.05)) / (df['BASE_USAGE_EXP'].clip(lower=0.05)))
    df['REL_FORM_PPM'] = (eff_credibility * raw_log_ppm).fillna(0.0)
    df['REL_FORM_USAGE'] = (form_credibility * raw_log_usg).fillna(0.0)

    df['ROLLING_MIN_15'] = min_ewm_15
    df['ROLLING_MIN_40'] = 0.55 * min_ewm_40.fillna(min_ewm_15) + 0.45 * min_exp.fillna(min_ewm_15)
    df['ROLLING_MIN_ANCHOR'] = 0.65 * df['ROLLING_MIN_15'] + 0.35 * df['ROLLING_MIN_40']
    df['ROLLING_MIN_STD_15'] = grp['MINUTES'].transform(_robust_rolling_std)
    df['LOG_MIN_DEV'] = np.log(
        df['MINUTES'].clip(lower=4.0) / df['ROLLING_MIN_ANCHOR'].clip(lower=10.0)
    ).fillna(0.0).clip(lower=-1.2, upper=0.6)
    df['ROLLING_PF_PER_36'] = (
        (pf_ewm_15 / min_ewm_15.clip(lower=10.0)) * 36.0
    ).fillna(2.6).clip(lower=0.8, upper=6.0)

    return df


def _season_regressed_ewm(
    series: pd.Series,
    seasons: pd.Series,
    prior_series: pd.Series,
    span: int = 10,
    offseason_keep: float = 0.50
) -> pd.Series:
    """
    Computes an exponentially weighted moving average that regresses toward
    causal expanding `prior_series` across season boundaries.
    """
    vals = series.values.astype(float)
    seas = seasons.astype(str).values
    priors = prior_series.values.astype(float)
    out = np.empty(len(vals), dtype=float)
    alpha = 2.0 / (span + 1.0)
    curr = float(priors[0]) if len(priors) > 0 and not np.isnan(priors[0]) else 0.0
    prev_season = None

    for i, (v, s) in enumerate(zip(vals, seas)):
        p_val = float(priors[i]) if not np.isnan(priors[i]) else curr
        if prev_season is not None and s != prev_season:
            curr = offseason_keep * curr + (1.0 - offseason_keep) * p_val
        if np.isnan(v):
            out[i] = curr
        else:
            curr = v if prev_season is None else (alpha * v + (1.0 - alpha) * curr)
            out[i] = curr
        prev_season = s
    return pd.Series(out, index=series.index)


def engineer_team_features(df_team_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Computes causal rolling team pace, defensive rating, net rating, FTA draw rate,
    and tracking-informed 4-zone defensive multipliers (`OPP_RIM_DEF_MULT`,
    `OPP_MID_DEF_MULT`, `OPP_THREE_DEF_MULT`, `OPP_PULLUP3_DEF_MULT`, `OPP_CS3_DEF_MULT`).
    """
    df_team = df_team_raw.copy()
    df_team['GAME_DATE'] = pd.to_datetime(df_team['GAME_DATE'], format="mixed").dt.tz_localize(None)
    df_team['SEASON'] = df_team['SEASON'].astype(str)
    df_team = df_team.sort_values(by=['GAME_DATE', 'TEAM_ABBREVIATION']).drop_duplicates(
        subset=['TEAM_ABBREVIATION', 'GAME_DATE'], keep='last'
    ).reset_index(drop=True)

    df_team['POSS'] = df_team['FGA'] - df_team['OREB'] + df_team['TOV'] + (0.44 * df_team['FTA'])
    df_team['OFF_RATING'] = (df_team['PTS'] / df_team['POSS'].clip(lower=1.0)) * 100.0
    df_team['DEF_RATING'] = ((df_team['PTS'] - df_team['PLUS_MINUS']) / df_team['POSS'].clip(lower=1.0)) * 100.0
    df_team['NET_RATING'] = df_team['OFF_RATING'] - df_team['DEF_RATING']
    df_team['FTA_RATE'] = df_team['FTA'] / df_team['FGA'].clip(lower=1.0)

    df_team['CAUSAL_LEAGUE_PACE'] = df_team['POSS'].shift(1).expanding(min_periods=10).mean().fillna(99.5)
    df_team['CAUSAL_LEAGUE_DEF'] = df_team['DEF_RATING'].shift(1).expanding(min_periods=10).mean().fillna(114.0)
    df_team['CAUSAL_LEAGUE_FTA'] = df_team['FTA_RATE'].shift(1).expanding(min_periods=10).mean().fillna(0.26)
    df_team['CAUSAL_ZERO_NET'] = 0.0

    df_team = df_team.sort_values(by=['TEAM_ABBREVIATION', 'GAME_DATE']).reset_index(drop=True)

    pace_list, def_list, net_list, fta_rel_list = [], [], [], []
    for _, grp in df_team.groupby('TEAM_ABBREVIATION', sort=False):
        pace_s = _season_regressed_ewm(grp['POSS'], grp['SEASON'], grp['CAUSAL_LEAGUE_PACE'], span=10)
        def_s = _season_regressed_ewm(grp['DEF_RATING'], grp['SEASON'], grp['CAUSAL_LEAGUE_DEF'], span=10)
        net_s = _season_regressed_ewm(grp['NET_RATING'], grp['SEASON'], grp['CAUSAL_ZERO_NET'], span=10)
        fta_s = _season_regressed_ewm(grp['FTA_RATE'], grp['SEASON'], grp['CAUSAL_LEAGUE_FTA'], span=10) / grp['CAUSAL_LEAGUE_FTA'].clip(lower=1e-4)
        pace_list.append(pace_s)
        def_list.append(def_s)
        net_list.append(net_s)
        fta_rel_list.append(fta_s)

    df_team['ROLLING_PACE'] = pd.concat(pace_list).sort_index()
    df_team['ROLLING_DEF'] = pd.concat(def_list).sort_index()
    df_team['ROLLING_NET'] = pd.concat(net_list).sort_index()
    df_team['OPP_FTA_RATE_REL'] = pd.concat(fta_rel_list).sort_index().clip(lower=0.75, upper=1.35)

    # Causal dynamic zone defense multipliers combining franchise tracking priors with
    # causal rolling defensive efficiency & interior foul/FTA rate relative to league average
    def_rel = (df_team['ROLLING_DEF'] - df_team['CAUSAL_LEAGUE_DEF']) / 114.0
    fta_dev = df_team['OPP_FTA_RATE_REL'] - 1.0

    base_rim = df_team['TEAM_ABBREVIATION'].map(lambda t: DEFAULT_TEAM_DEFENSE_ZONES.get(str(t), {}).get('rim_def_mult', 1.0)).astype(float)
    base_mid = df_team['TEAM_ABBREVIATION'].map(lambda t: DEFAULT_TEAM_DEFENSE_ZONES.get(str(t), {}).get('mid_def_mult', 1.0)).astype(float)
    base_3pt = df_team['TEAM_ABBREVIATION'].map(lambda t: DEFAULT_TEAM_DEFENSE_ZONES.get(str(t), {}).get('three_def_mult', 1.0)).astype(float)
    base_pu3 = df_team['TEAM_ABBREVIATION'].map(lambda t: DEFAULT_TEAM_DEFENSE_ZONES.get(str(t), {}).get('pullup_three_def_mult', 1.0)).astype(float)
    base_cs3 = df_team['TEAM_ABBREVIATION'].map(lambda t: DEFAULT_TEAM_DEFENSE_ZONES.get(str(t), {}).get('catch_shoot_three_def_mult', 1.0)).astype(float)

    df_team['OPP_RIM_DEF_MULT'] = (0.70 * base_rim + 0.30 * (1.0 + 0.65 * def_rel + 0.12 * fta_dev)).clip(0.88, 1.12)
    df_team['OPP_MID_DEF_MULT'] = (0.75 * base_mid + 0.25 * (1.0 + 0.50 * def_rel)).clip(0.90, 1.10)
    df_team['OPP_THREE_DEF_MULT'] = (0.70 * base_3pt + 0.30 * (1.0 + 0.60 * def_rel)).clip(0.89, 1.11)
    df_team['OPP_PULLUP3_DEF_MULT'] = (0.70 * base_pu3 + 0.30 * (1.0 + 0.60 * def_rel)).clip(0.88, 1.12)
    df_team['OPP_CS3_DEF_MULT'] = (0.70 * base_cs3 + 0.30 * (1.0 + 0.60 * def_rel)).clip(0.88, 1.12)

    return df_team[[
        'GAME_DATE', 'SEASON', 'TEAM_ABBREVIATION',
        'ROLLING_PACE', 'ROLLING_DEF', 'ROLLING_NET', 'OPP_FTA_RATE_REL',
        'OPP_RIM_DEF_MULT', 'OPP_MID_DEF_MULT', 'OPP_THREE_DEF_MULT',
        'OPP_PULLUP3_DEF_MULT', 'OPP_CS3_DEF_MULT'
    ]]


def _generate_synthetic_nba_dataset(player_ids, seasons=DEFAULT_SEASONS, seed=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deterministic, realistic synthetic NBA boxscore generator used ONLY when
    nba_cache is empty and nba_api / network access is unavailable, ensuring
    offline reproducibility and full pipeline verification across all 60 players.
    Includes realistic B2B schedule pairs, role-dependent blowout minutes,
    4-zone tracking matchup effects, and shot-profile-specific scoring dispersion.
    """
    rng = np.random.default_rng(seed)
    teams_list = sorted(VALID_NBA_TEAMS)
    season_start_years = {s: int(str(s)[:4]) for s in seasons}

    team_rows = []
    team_true_pace = {t: float(rng.normal(99.5, 3.2)) for t in teams_list}
    team_true_off = {t: float(rng.normal(114.5, 4.2)) for t in teams_list}
    team_true_def = {t: float(rng.normal(114.5, 4.2)) for t in teams_list}
    team_true_fta = {t: float(np.clip(rng.normal(0.26, 0.03), 0.19, 0.35)) for t in teams_list}

    schedule_dates_by_season = {}
    for s in seasons:
        yr = season_start_years[s]
        start_dt = pd.Timestamp(f"{yr}-10-24")
        base_days = list(np.linspace(0, 165, 54).astype(int))
        b2b_days = [base_days[k] + 1 for k in range(3, len(base_days) - 2, 5)]
        all_days = sorted(list(set(base_days + b2b_days)))
        schedule_dates_by_season[s] = [start_dt + pd.Timedelta(days=int(d)) for d in all_days]

        for dt in schedule_dates_by_season[s]:
            shuffled = list(teams_list)
            rng.shuffle(shuffled)
            for idx in range(0, len(shuffled), 2):
                t_home, t_away = shuffled[idx], shuffled[idx + 1]
                pace_g = 0.5 * (team_true_pace[t_home] + team_true_pace[t_away]) + float(rng.normal(0.0, 2.0))
                poss = max(88.0, round(pace_g))
                pts_h = int(round((poss / 100.0) * (0.5 * (team_true_off[t_home] + team_true_def[t_away]) + 1.5 + rng.normal(0, 5.5))))
                pts_a = int(round((poss / 100.0) * (0.5 * (team_true_off[t_away] + team_true_def[t_home]) - 1.5 + rng.normal(0, 5.5))))
                if pts_h == pts_a:
                    pts_h += 2

                for t_code, opp_code, pts_for, pts_ag, is_h in [
                    (t_home, t_away, pts_h, pts_a, True),
                    (t_away, t_home, pts_a, pts_h, False)
                ]:
                    fga = int(round(poss * 0.88))
                    fta = int(round(fga * np.clip(team_true_fta[t_code] + rng.normal(0, 0.035), 0.12, 0.45)))
                    tov = int(round(poss * 0.13))
                    oreb = int(max(4, round(fga + 0.44 * fta + tov - poss)))
                    team_rows.append({
                        'SEASON': str(s),
                        'TEAM_ABBREVIATION': t_code,
                        'GAME_DATE': dt.strftime('%Y-%m-%d'),
                        'MATCHUP': f"{t_code} {'vs.' if is_h else '@'} {opp_code}",
                        'PTS': pts_for,
                        'PLUS_MINUS': pts_for - pts_ag,
                        'FGA': fga,
                        'FTA': fta,
                        'TOV': tov,
                        'OREB': oreb,
                    })

    df_teams_raw = pd.DataFrame(team_rows)
    player_rows = []

    for pid in player_ids:
        pid_int = int(normalize_pid_str(pid))
        p_team = DEFAULT_PLAYER_TEAMS.get(pid_int, teams_list[pid_int % len(teams_list)])
        base_min, base_ppm = DEFAULT_PLAYER_PROFILES.get(pid_int, (31.0, 0.65))
        arch = DEFAULT_PLAYER_ARCHETYPES.get(
            pid_int,
            {'rim_share': 0.35, 'mid_share': 0.28, 'three_share': 0.37, 'pullup_three_share': 0.18, 'catch_shoot_three_share': 0.19}
        )
        alpha_p = float(np.clip(0.038 + 0.025 * (arch['three_share'] - 0.35) - 0.015 * (arch['rim_share'] - 0.40), 0.028, 0.065))

        t_sched = df_teams_raw[df_teams_raw['TEAM_ABBREVIATION'] == p_team].sort_values('GAME_DATE')
        form_state = 0.0
        prev_dt = None
        for _, trow in t_sched.iterrows():
            if rng.uniform() < 0.05:
                continue
            s_str = str(trow['SEASON'])
            dt_curr = pd.Timestamp(trow['GAME_DATE'])
            is_b2b_g = 1 if (prev_dt is not None and (dt_curr - prev_dt).days == 1) else 0
            prev_dt = dt_curr

            matchup_str = str(trow['MATCHUP'])
            opp_code = matchup_str[-3:]
            is_h = 1 if 'vs.' in matchup_str else 0

            form_state = 0.55 * form_state + float(rng.normal(0.0, 0.06))
            u_draw = rng.uniform()
            is_starter_role = 1.0 if base_min >= 28.5 else -0.35
            if u_draw < 0.03:
                mins = float(np.clip(rng.normal(9.0, 2.5), 3.0, 15.0))
            elif u_draw < 0.16:
                mins = float(np.clip(rng.normal(base_min - 5.2 * is_starter_role, 2.2), 14.0, 36.0))
            elif u_draw > 0.94:
                mins = float(np.clip(rng.normal(base_min + 5.8, 2.2), 28.0, 48.0))
            else:
                mins = float(np.clip(rng.normal(base_min + (0.5 if is_h else -0.3) - (1.1 * is_b2b_g), 2.5), 14.0, 42.0))

            opp_def_factor = (team_true_def.get(opp_code, 114.5) - 114.5) * 0.016
            pace_factor = (0.5 * (team_true_pace[p_team] + team_true_pace.get(opp_code, 99.5)) - 99.5) * 0.014
            home_factor = 0.035 if is_h else -0.025
            b2b_factor = -0.045 if is_b2b_g else 0.0

            opp_z = DEFAULT_TEAM_DEFENSE_ZONES.get(opp_code, {})
            zone_mult_true = (
                arch['rim_share'] * opp_z.get('rim_def_mult', 1.0)
                + arch['mid_share'] * opp_z.get('mid_def_mult', 1.0)
                + arch.get('pullup_three_share', 0.5 * arch['three_share']) * opp_z.get('pullup_three_def_mult', 1.0)
                + arch.get('catch_shoot_three_share', 0.5 * arch['three_share']) * opp_z.get('catch_shoot_three_def_mult', 1.0)
            )

            rate = base_ppm * zone_mult_true * np.exp(0.35 * form_state + opp_def_factor + pace_factor + home_factor + b2b_factor)
            mu_pts = max(1.0, mins * rate)
            n_nb = 1.0 / alpha_p
            p_nb = n_nb / (n_nb + mu_pts)
            pts_val = int(rng.negative_binomial(n_nb, p_nb))

            fga_val = max(1, int(round(mu_pts * 0.72 + rng.normal(0, 2.0))))
            fta_mult = 0.30 if arch['rim_share'] >= 0.45 else (0.18 if arch['three_share'] >= 0.48 else 0.24)
            fta_val = max(0, int(round(mu_pts * fta_mult + rng.normal(0, 1.5))))
            tov_val = max(0, int(round(mins * 0.08 + rng.normal(0, 0.8))))
            pf_val = int(np.clip(round(mins * 0.075 + rng.normal(0, 0.9)), 0, 6))

            player_rows.append({
                'PLAYER_ID': normalize_pid_str(pid_int),
                'SEASON': s_str,
                'GAME_DATE': trow['GAME_DATE'],
                'MATCHUP': matchup_str,
                'OPPONENT': opp_code,
                'TEAM_ABBREVIATION': p_team,
                'MIN': f"{int(round(mins))}",
                'PTS': pts_val,
                'FGA': fga_val,
                'FTA': fta_val,
                'TOV': tov_val,
                'PF': pf_val,
            })

    return pd.DataFrame(player_rows), df_teams_raw


def fetch_player_data(
    player_ids,
    seasons=DEFAULT_SEASONS,
    refresh_latest_season: bool = False,
    max_retries: int = 3,
    allow_synthetic_fallback: bool = True
) -> pd.DataFrame:
    all_logs = []
    latest_season = sorted(seasons)[-1] if seasons else None
    missing_pids = []

    for pid in player_ids:
        pid_clean = normalize_pid_str(pid)
        pid_loaded = False
        for season in seasons:
            cache_path = f"{CACHE_DIR}/player_{pid_clean}_{season}.csv"
            use_cache = _cache_is_usable(cache_path, season, refresh_latest_season and season == latest_season)

            def _load_cached() -> bool:
                df_cached = pd.read_csv(cache_path)
                if df_cached.empty:
                    return False
                df_cached['PLAYER_ID'] = pid_clean
                df_cached['SEASON'] = str(season)
                if 'OPPONENT' not in df_cached.columns and 'MATCHUP' in df_cached.columns:
                    df_cached['OPPONENT'] = df_cached['MATCHUP'].str[-3:]
                if 'TEAM_ABBREVIATION' not in df_cached.columns and 'MATCHUP' in df_cached.columns:
                    df_cached['TEAM_ABBREVIATION'] = df_cached['MATCHUP'].str[:3]
                all_logs.append(df_cached)
                return True

            if use_cache:
                pid_loaded = _load_cached() or pid_loaded
                continue

            fetched = False
            if HAS_NBA_API:
                for attempt in range(max_retries):
                    try:
                        gamelog = playergamelog.PlayerGameLog(player_id=int(pid_clean), season=season, timeout=30)
                        df = gamelog.get_data_frames()[0]
                        if not df.empty:
                            df['PLAYER_ID'] = pid_clean
                            df['SEASON'] = str(season)
                            df['OPPONENT'] = df['MATCHUP'].str[-3:]
                            df['TEAM_ABBREVIATION'] = df['MATCHUP'].str[:3]
                            df.to_csv(cache_path, index=False)
                            all_logs.append(df)
                            pid_loaded = True
                            fetched = True
                        time.sleep(0.6)
                        break
                    except Exception as e:
                        if attempt < max_retries - 1:
                            time.sleep(1.5 * (attempt + 1))
                        else:
                            print(f"Failed fetching ID {pid_clean} for {season} after {max_retries} attempts: {e}")

            # Refresh failed or returned nothing: fall back to the older cached copy, if any.
            if not fetched and os.path.exists(cache_path):
                if _load_cached():
                    pid_loaded = True
                    print(f"[WARN] Using stale cache for player {pid_clean} {season} (refresh failed or empty).")

        if not pid_loaded:
            missing_pids.append(pid_clean)

    if missing_pids and allow_synthetic_fallback and not HAS_NBA_API:
        print(f"[INFO] Generating offline synthetic NBA logs for {len(missing_pids)} uncached player(s) across {len(seasons)} seasons...")
        df_synth_p, df_synth_t = _generate_synthetic_nba_dataset(player_ids, seasons=seasons)
        df_synth_missing = df_synth_p[df_synth_p['PLAYER_ID'].isin(set(missing_pids))]
        for (pid_c, s_c), grp in df_synth_missing.groupby(['PLAYER_ID', 'SEASON']):
            grp.to_csv(f"{CACHE_DIR}/player_{pid_c}_{s_c}.csv", index=False)
        for s_c, grp in df_synth_t.groupby('SEASON'):
            t_path = f"{CACHE_DIR}/team_{s_c}.csv"
            if not os.path.exists(t_path):
                grp.to_csv(t_path, index=False)
        all_logs.append(df_synth_missing)

    if not all_logs:
        raise RuntimeError("No player logs loaded. Verify player_ids, seasons, or network connection.")

    return engineer_player_features(pd.concat(all_logs, ignore_index=True))


def fetch_team_data(
    seasons=DEFAULT_SEASONS,
    refresh_latest_season: bool = False,
    max_retries: int = 3,
    allow_synthetic_fallback: bool = True
) -> pd.DataFrame:
    all_logs = []
    latest_season = sorted(seasons)[-1] if seasons else None

    for season in seasons:
        cache_path = f"{CACHE_DIR}/team_{season}.csv"
        use_cache = _cache_is_usable(cache_path, season, refresh_latest_season and season == latest_season)

        if use_cache:
            df_cached = pd.read_csv(cache_path)
            if not df_cached.empty:
                df_cached['SEASON'] = str(season)
                all_logs.append(df_cached)
            continue

        fetched = False
        if HAS_NBA_API:
            for attempt in range(max_retries):
                try:
                    team_logs = teamgamelogs.TeamGameLogs(season_nullable=season, timeout=30)
                    df = team_logs.get_data_frames()[0]
                    if not df.empty:
                        df['SEASON'] = str(season)
                        df.to_csv(cache_path, index=False)
                        all_logs.append(df)
                        fetched = True
                    time.sleep(0.6)
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        time.sleep(1.5 * (attempt + 1))
                    else:
                        print(f"Failed team fetch for {season} after {max_retries} attempts: {e}")

        # Refresh failed or returned nothing: fall back to the older cached copy, if any.
        if not fetched and os.path.exists(cache_path):
            df_cached = pd.read_csv(cache_path)
            if not df_cached.empty:
                df_cached['SEASON'] = str(season)
                all_logs.append(df_cached)
                print(f"[WARN] Using stale team cache for {season} (refresh failed or empty).")

    if not all_logs:
        if allow_synthetic_fallback:
            _, df_synth_t = _generate_synthetic_nba_dataset(DEFAULT_TARGET_PIDS, seasons=seasons)
            for s_c, grp in df_synth_t.groupby('SEASON'):
                grp.to_csv(f"{CACHE_DIR}/team_{s_c}.csv", index=False)
            all_logs.append(df_synth_t)
        else:
            raise RuntimeError("No team logs loaded.")

    return engineer_team_features(pd.concat(all_logs, ignore_index=True))
