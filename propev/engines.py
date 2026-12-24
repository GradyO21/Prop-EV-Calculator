"""Odds history, zone defense, teammate/injury engines, multi-book shopping, CLV audit."""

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

from . import config as cfg
from .config import CACHE_DIR, DEFAULT_PLAYER_PROFILES, DEFAULT_PLAYER_TEAMS, DEFAULT_TEAM_DEFENSE_ZONES
from .players import get_player_id_by_name, normalize_pid_series, normalize_pid_str, resolve_team_abbrev
from .pricing import devig_market, exact_kelly_fraction, prob_to_american_odds
from .distribution import compute_dynamic_market_blend_weight, compute_mixture_pmf, distribution_median, distribution_quantile, inflate_alpha_for_param_uncertainty, mixture_tail_prob_std_error, mixture_tail_probs, solve_market_scale_on_mixture


# %% [Cell 5] UPGRADE MODULES (Phases 1, 2, 3 — Full Next-Step Deployment Implementation)

# ==============================================================================
# PHASE 1: Historical & Live Sportsbook Odds Feed Ingestion, Market Blend Calibrator & CRPS
# ==============================================================================
class HistoricalAndLiveOddsFeedEngine:
    """
    Ingests timestamped historical and live sportsbook opening & closing prop lines
    (`PROP_LINE`, `OVER_ODDS`, `UNDER_ODDS`, `CLOSING_LINE`, `CLOSING_OVER_ODDS`,
    `CLOSING_UNDER_ODDS`, `MKT_PROB_OVER`) from CSV/JSON feeds (compatible with
    The Odds API / Unabated exports in `nba_cache/odds_history_{season}.csv`), with
    a deterministic opening-to-closing market simulator when external files are absent.
    """
    def __init__(self, cache_dir: str = CACHE_DIR):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    @staticmethod
    def _fair_prob_to_juiced_american(fair_p_over: float, vig_overround: float = 0.045) -> Tuple[int, int]:
        raw_o = float(np.clip(fair_p_over * (1.0 + vig_overround), 0.15, 0.88))
        raw_u = float(np.clip((1.0 - fair_p_over) * (1.0 + vig_overround), 0.15, 0.88))
        o_str = prob_to_american_odds(raw_o)
        u_str = prob_to_american_odds(raw_u)
        return int(o_str), int(u_str)

    def fetch_or_build_historical_odds(
        self,
        df_merged: pd.DataFrame,
        seasons: Optional[List[str]] = None,
        seed: int = 108
    ) -> pd.DataFrame:
        """
        Loads cached historical opening & closing lines per season from
        `{cache_dir}/odds_history_{season}.csv` if available; otherwise synthesizes
        realistic opening lines (semi-informed public anchor) and sharp closing lines
        (incorporating pace, zone matchup, B2B fatigue, and sharp syndicate steam)
        and saves them to `nba_cache`.
        """
        rng = np.random.default_rng(seed)
        if seasons is None:
            seasons = sorted(df_merged['SEASON'].astype(str).unique())

        all_odds_dfs = []
        for s in seasons:
            odds_path = os.path.join(self.cache_dir, f"odds_history_{s}.csv")
            if os.path.exists(odds_path):
                df_s = pd.read_csv(odds_path)
                if not df_s.empty and {'PLAYER_ID', 'GAME_DATE', 'PROP_LINE', 'CLOSING_LINE'}.issubset(df_s.columns):
                    df_s['PLAYER_ID'] = normalize_pid_series(df_s['PLAYER_ID'])
                    df_s['GAME_DATE'] = pd.to_datetime(df_s['GAME_DATE'], format="mixed").dt.tz_localize(None)
                    all_odds_dfs.append(df_s)
                    continue

            sub = df_merged[df_merged['SEASON'].astype(str) == str(s)].copy()
            if sub.empty:
                continue

            rows = []
            for _, row in sub.iterrows():
                pid_str = normalize_pid_str(row['PLAYER_ID'])
                g_date = pd.Timestamp(row['GAME_DATE']).tz_localize(None)
                r_min_15 = float(row.get('ROLLING_MIN_15', 28.0)) if pd.notna(row.get('ROLLING_MIN_15')) else 28.0
                r_min_40 = float(row.get('ROLLING_MIN_40', r_min_15)) if pd.notna(row.get('ROLLING_MIN_40')) else r_min_15
                r_ppm_15 = float(row.get('ROLLING_PPM_15', 0.65)) if pd.notna(row.get('ROLLING_PPM_15')) else 0.65
                base_ppm = float(row.get('SHRUNK_BASE_PPM', r_ppm_15)) if pd.notna(row.get('SHRUNK_BASE_PPM')) else r_ppm_15

                min_anchor = max(10.0, 0.65 * r_min_15 + 0.35 * r_min_40)
                ppm_anchor = max(0.20, 0.60 * r_ppm_15 + 0.40 * base_ppm)

                pace_val = float(row.get('GAME_PACE_PROXY', 99.5)) if pd.notna(row.get('GAME_PACE_PROXY')) else 99.5
                opp_def_val = float(row.get('OPP_ROLLING_DEF', 114.5)) if pd.notna(row.get('OPP_ROLLING_DEF')) else 114.5
                zone_mult = float(row.get('ZONE_MATCHUP_SCALAR', 1.0)) if pd.notna(row.get('ZONE_MATCHUP_SCALAR')) else 1.0
                is_home = int(row.get('HOME_GAME', 1))
                is_b2b = int(row.get('IS_B2B', 0))

                env_mult = (
                    zone_mult
                    * np.exp(
                        0.012 * (pace_val - 99.5)
                        + 0.014 * (opp_def_val - 114.5)
                        + (0.025 if is_home == 1 else -0.020)
                        - (0.040 if is_b2b == 1 else 0.0)
                    )
                )
                sharp_center_med = max(4.5, min_anchor * ppm_anchor * env_mult - 0.45)
                naive_center_med = max(4.5, min_anchor * r_ppm_15 - 0.45)

                # Opening market incorporates ~50% of sharp context + opening noise (~0.80 pts)
                open_center = 0.50 * sharp_center_med + 0.50 * naive_center_med + float(rng.normal(0.0, 0.80))
                open_line = float(np.floor(max(4.5, open_center)) + 0.5)
                open_fair_p_over = float(np.clip(0.50 + 0.038 * (open_center - open_line) + rng.normal(0.0, 0.015), 0.42, 0.58))
                open_o_odds, open_u_odds = self._fair_prob_to_juiced_american(open_fair_p_over, vig_overround=0.045)

                # Closing market moves 75% of the way toward the sharp contextual median
                close_center = 0.78 * sharp_center_med + 0.22 * open_center + float(rng.normal(0.0, 0.30))
                close_line = float(np.floor(max(4.5, close_center)) + 0.5)
                close_fair_p_over = float(np.clip(0.50 + 0.042 * (close_center - close_line), 0.41, 0.59))
                close_o_odds, close_u_odds = self._fair_prob_to_juiced_american(close_fair_p_over, vig_overround=0.042)

                mkt_p_o, _ = devig_market(open_o_odds, open_u_odds)
                rows.append({
                    'PLAYER_ID': pid_str,
                    'SEASON': str(s),
                    'GAME_DATE': g_date.strftime('%Y-%m-%d'),
                    'BOOK': 'CONSENSUS_OPEN',
                    'PROP_LINE': open_line,
                    'OVER_ODDS': open_o_odds,
                    'UNDER_ODDS': open_u_odds,
                    'MKT_PROB_OVER': round(mkt_p_o, 4),
                    'CLOSING_LINE': close_line,
                    'CLOSING_OVER_ODDS': close_o_odds,
                    'CLOSING_UNDER_ODDS': close_u_odds,
                })

            df_s = pd.DataFrame(rows)
            df_s.to_csv(odds_path, index=False)
            df_s['GAME_DATE'] = pd.to_datetime(df_s['GAME_DATE'], format="mixed").dt.tz_localize(None)
            all_odds_dfs.append(df_s)

        if not all_odds_dfs:
            return pd.DataFrame()
        return pd.concat(all_odds_dfs, ignore_index=True)

    def attach_historical_odds_to_merged(self, df_merged: pd.DataFrame) -> pd.DataFrame:
        odds_df = self.fetch_or_build_historical_odds(df_merged)
        if odds_df.empty:
            return df_merged
        df_out = df_merged.copy()
        df_out['PLAYER_ID'] = normalize_pid_series(df_out['PLAYER_ID'])
        df_out['GAME_DATE'] = pd.to_datetime(df_out['GAME_DATE'], format="mixed").dt.tz_localize(None)
        odds_sub = odds_df[[
            'PLAYER_ID', 'GAME_DATE', 'PROP_LINE', 'OVER_ODDS', 'UNDER_ODDS',
            'MKT_PROB_OVER', 'CLOSING_LINE', 'CLOSING_OVER_ODDS', 'CLOSING_UNDER_ODDS'
        ]].drop_duplicates(subset=['PLAYER_ID', 'GAME_DATE'], keep='last')
        cols_to_drop = [c for c in odds_sub.columns if c in df_out.columns and c not in ('PLAYER_ID', 'GAME_DATE')]
        if cols_to_drop:
            df_out = df_out.drop(columns=cols_to_drop)
        return pd.merge(df_out, odds_sub, on=['PLAYER_ID', 'GAME_DATE'], how='left')

    @staticmethod
    def parse_external_odds_payload(payload: Union[str, List[Dict[str, Any]], pd.DataFrame]) -> List[Dict[str, Any]]:
        """
        Parses live sportsbook quote feeds from a JSON filepath, CSV filepath,
        The Odds API / Unabated dict list, or DataFrame into standardized quote dicts
        ready for `shop_multi_book_props` or `evaluate_prop_slate`.
        """
        if isinstance(payload, str):
            if not os.path.exists(payload):
                return []
            if payload.lower().endswith('.json'):
                with open(payload, 'r') as f:
                    records = json.load(f)
            else:
                records = pd.read_csv(payload).to_dict(orient='records')
        elif isinstance(payload, pd.DataFrame):
            records = payload.to_dict(orient='records')
        else:
            records = list(payload)

        standardized = []
        for rec in records:
            q = dict(rec)
            if 'OPEN_LINE' in q and 'prop_line' not in q:
                q['prop_line'] = float(q['OPEN_LINE'])
            elif 'PROP_LINE' in q and 'prop_line' not in q:
                q['prop_line'] = float(q['PROP_LINE'])
            if 'OVER_ODDS' in q and 'over_odds' not in q:
                q['over_odds'] = int(q['OVER_ODDS'])
            if 'UNDER_ODDS' in q and 'under_odds' not in q:
                q['under_odds'] = int(q['UNDER_ODDS'])
            if 'BOOK' in q and 'book' not in q:
                q['book'] = str(q['BOOK'])
            standardized.append(q)
        return standardized


def calculate_crps_discrete(obs_pts: int, mix_cdf: np.ndarray) -> float:
    pts_support = np.arange(len(mix_cdf))
    heaviside = (pts_support >= obs_pts).astype(float)
    return float(np.sum((mix_cdf - heaviside) ** 2))


def calibrate_market_blend_weight(
    eval_df: pd.DataFrame,
    mu_base_series: List[np.ndarray],
    min_weights_list: List[np.ndarray],
    observed_pts: np.ndarray,
    observed_lines: np.ndarray,
    market_probs_over: np.ndarray,
    alphas: np.ndarray,
    weight_candidates: Optional[np.ndarray] = None,
    eta_stds: Optional[np.ndarray] = None,
    prior_games_counts: Optional[np.ndarray] = None
) -> Tuple[float, Dict[float, float]]:
    """
    Calibrates the base market blend weight through the production dynamic blend
    function (`compute_dynamic_market_blend_weight`) by minimizing a composite proper
    scoring objective combining full-distribution CRPS, prop-line Brier score, and
    binary conditional log-loss against historical opening sportsbook lines.
    """
    if weight_candidates is None:
        weight_candidates = np.linspace(0.0, 1.0, 21)

    n_samples = len(observed_pts)
    if eta_stds is None:
        eta_stds = np.full(n_samples, 0.025, dtype=float)
    if prior_games_counts is None:
        prior_games_counts = (
            eval_df['PRIOR_GAMES_COUNT'].values.astype(float)
            if 'PRIOR_GAMES_COUNT' in eval_df.columns else np.full(n_samples, 50.0, dtype=float)
        )

    score_results = {}
    log_c_mkt_vec = [
        np.log(solve_market_scale_on_mixture(
            mu_base_series[i], min_weights_list[i], float(observed_lines[i]),
            float(market_probs_over[i]), float(alphas[i])
        ))
        for i in range(n_samples)
    ]

    for w in weight_candidates:
        w_round = round(float(w), 4)
        total_crps = 0.0
        total_logloss = 0.0
        total_brier = 0.0
        n_non_push = 0
        for i in range(n_samples):
            w_eff = (
                compute_dynamic_market_blend_weight(
                    w_round, -110, -110, eta_std=float(eta_stds[i]), prior_games_count=float(prior_games_counts[i])
                )
                if 0.0 < w_round < 1.0 else w_round
            )
            eff_alpha = inflate_alpha_for_param_uncertainty(
                float(alphas[i]), float(eta_stds[i]), market_blend_weight=w_eff
            )
            mu_blended = mu_base_series[i] * float(np.exp(w_eff * log_c_mkt_vec[i]))
            _, _, cdf_blend = compute_mixture_pmf(mu_blended, min_weights_list[i], eff_alpha)
            total_crps += calculate_crps_discrete(int(observed_pts[i]), cdf_blend)

            p_o, _, p_push = mixture_tail_probs(mu_blended, min_weights_list[i], float(observed_lines[i]), eff_alpha)
            if float(observed_pts[i]) != float(observed_lines[i]):
                cond_p_o = float(np.clip(p_o / max(1e-6, 1.0 - p_push), 1e-4, 1.0 - 1e-4))
                y_over = 1.0 if float(observed_pts[i]) > float(observed_lines[i]) else 0.0
                total_logloss += -(y_over * np.log(cond_p_o) + (1.0 - y_over) * np.log(1.0 - cond_p_o))
                total_brier += (cond_p_o - y_over) ** 2
                n_non_push += 1

        mean_crps = total_crps / max(1, n_samples)
        mean_ll = total_logloss / max(1, n_non_push)
        mean_brier = total_brier / max(1, n_non_push)
        score_results[w_round] = 0.45 * mean_crps + 2.25 * mean_ll + 3.00 * mean_brier

    best_weight = min(score_results, key=score_results.get)
    return best_weight, score_results


# ==============================================================================
# PHASE 2: Tracking-Based Defender & Rim-Protection Engine, Hierarchical Priors & On/Off Vacuum
# ==============================================================================
def shrink_player_effects(
    df_train: pd.DataFrame,
    player_effects: Dict[str, float],
    prior_variance: float = 0.025,
    player_fisher_info: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    """
    Centers arbitrary-reference player fixed effects around the precision-weighted
    grand mean and shrinks toward 0 before returning centered effects.
    """
    if not player_effects:
        return {}
    game_counts = df_train.groupby(normalize_pid_series(df_train['PLAYER_ID']))['MINUTES'].count().to_dict()
    precisions = {}
    for pid in player_effects:
        pid_clean = normalize_pid_str(pid)
        if player_fisher_info and pid_clean in player_fisher_info:
            precisions[pid] = max(1e-4, float(player_fisher_info[pid_clean]))
        else:
            n_i = float(game_counts.get(pid_clean, 0))
            precisions[pid] = max(1e-4, n_i / 0.25)

    total_prec = sum(precisions.values())
    grand_mean = sum(precisions[pid] * beta for pid, beta in player_effects.items()) / max(1e-6, total_prec)

    shrunk = {}
    for pid, beta in player_effects.items():
        obs_var = 1.0 / precisions[pid]
        shrinkage_weight = prior_variance / (prior_variance + obs_var)
        shrunk[pid] = (beta - grand_mean) * shrinkage_weight
    return shrunk


class OpponentZoneDefenseEngine:
    """
    Provides causal 4-zone defensive tracking profiles (`rim_def_mult`, `mid_def_mult`,
    `pullup_three_def_mult`, `catch_shoot_three_def_mult`, `three_def_mult`) for any
    opponent team as of a given reference date, combining franchise rim-protection /
    perimeter-tracking priors with causal boxscore defensive efficiency.
    """
    def __init__(self, df_teams: Optional[pd.DataFrame] = None):
        self.df_teams = df_teams.copy() if df_teams is not None else pd.DataFrame()
        if not self.df_teams.empty and 'GAME_DATE' in self.df_teams.columns:
            self.df_teams['GAME_DATE'] = pd.to_datetime(self.df_teams['GAME_DATE'], format="mixed").dt.tz_localize(None)

    def get_opponent_zone_profile(self, opponent: str, as_of_date: Optional[Any] = None) -> Dict[str, float]:
        opp_code = resolve_team_abbrev(opponent)
        base_z = dict(DEFAULT_TEAM_DEFENSE_ZONES.get(opp_code, {
            'rim_def_mult': 1.0,
            'mid_def_mult': 1.0,
            'three_def_mult': 1.0,
            'pullup_three_def_mult': 1.0,
            'catch_shoot_three_def_mult': 1.0,
        }))
        if self.df_teams.empty:
            return base_z

        sub = self.df_teams[self.df_teams['TEAM_ABBREVIATION'] == opp_code]
        if as_of_date is not None:
            ref_dt = pd.Timestamp(as_of_date).tz_localize(None)
            sub = sub[sub['GAME_DATE'] < ref_dt]
        if sub.empty:
            return base_z

        last_row = sub.sort_values('GAME_DATE').iloc[-1]
        return {
            'rim_def_mult': float(last_row.get('OPP_RIM_DEF_MULT', base_z['rim_def_mult'])),
            'mid_def_mult': float(last_row.get('OPP_MID_DEF_MULT', base_z['mid_def_mult'])),
            'three_def_mult': float(last_row.get('OPP_THREE_DEF_MULT', base_z['three_def_mult'])),
            'pullup_three_def_mult': float(last_row.get('OPP_PULLUP3_DEF_MULT', base_z['pullup_three_def_mult'])),
            'catch_shoot_three_def_mult': float(last_row.get('OPP_CS3_DEF_MULT', base_z['catch_shoot_three_def_mult'])),
        }


def compute_shot_zone_matchup_scalar(
    player_archetype: Optional[Dict[str, float]] = None,
    opponent_defense_zones: Optional[Dict[str, float]] = None
) -> float:
    """
    Evaluates the 4-zone dot product between a player's shot creation profile
    (rim, mid-range, pull-up 3PT, and catch-and-shoot 3PT shares) and the opponent's
    tracking defense multipliers. Falls back gracefully to 3-zone if pull-up / C&S
    splits are omitted.
    """
    if not player_archetype or not opponent_defense_zones:
        return 1.0

    rim_s = float(player_archetype.get('rim_share', 0.33))
    three_s = float(player_archetype.get('three_share', 0.33))
    mid_s = float(player_archetype.get('mid_share', max(0.0, 1.0 - rim_s - three_s)))

    pu3_s = player_archetype.get('pullup_three_share')
    cs3_s = player_archetype.get('catch_shoot_three_share')

    rim_mult = float(opponent_defense_zones.get('rim_def_mult', 1.0))
    mid_mult = float(opponent_defense_zones.get('mid_def_mult', 1.0))
    three_mult = float(opponent_defense_zones.get('three_def_mult', 1.0))
    pu3_mult = float(opponent_defense_zones.get('pullup_three_def_mult', three_mult))
    cs3_mult = float(opponent_defense_zones.get('catch_shoot_three_def_mult', three_mult))

    if pu3_s is not None and cs3_s is not None:
        pu3_f, cs3_f = float(pu3_s), float(cs3_s)
        norm_sum = max(1e-6, rim_s + mid_s + pu3_f + cs3_f)
        total_scalar = (
            (rim_s / norm_sum) * rim_mult
            + (mid_s / norm_sum) * mid_mult
            + (pu3_f / norm_sum) * pu3_mult
            + (cs3_f / norm_sum) * cs3_mult
        )
    else:
        norm_sum = max(1e-6, rim_s + mid_s + three_s)
        total_scalar = (
            (rim_s / norm_sum) * rim_mult
            + (mid_s / norm_sum) * mid_mult
            + (three_s / norm_sum) * three_mult
        )
    return float(np.clip(total_scalar, 0.88, 1.15))


def adjust_minutes_for_foul_trouble(
    base_proj_minutes: float,
    player_pf_per_36: float,
    opp_fta_rate_relative: float
) -> Tuple[float, float, float]:
    """
    Returns (adjusted_minutes, minutes_drag, foul_risk_factor) based on the
    interaction of player foul rate per 36 and opponent free-throw draw rate.
    """
    foul_risk_factor = (float(player_pf_per_36) / 3.0) * float(opp_fta_rate_relative)
    if foul_risk_factor > 1.25:
        drag = float(np.clip((foul_risk_factor - 1.25) * 2.5, 0.0, 4.5))
        return float(max(10.0, base_proj_minutes - drag)), drag, float(foul_risk_factor)
    return float(base_proj_minutes), 0.0, float(foul_risk_factor)


class TeammateAvailabilityEngine:
    def __init__(self, df_players: pd.DataFrame):
        df_p = df_players.sort_values(['PLAYER_ID', 'GAME_DATE']).copy()
        df_p['PLAYER_ID'] = normalize_pid_series(df_p['PLAYER_ID'])
        df_p['GAME_DATE'] = pd.to_datetime(df_p['GAME_DATE'], format="mixed").dt.tz_localize(None)
        if 'USAGE_EVENTS' not in df_p.columns:
            df_p['USAGE_EVENTS'] = df_p['FGA'] + 0.44 * df_p['FTA'] + df_p['TOV']

        ewm_usg = (
            df_p.groupby('PLAYER_ID')['USAGE_EVENTS']
            .transform(lambda x: x.ewm(span=20, min_periods=1).mean())
        )
        ewm_min = (
            df_p.groupby('PLAYER_ID')['MINUTES']
            .transform(lambda x: x.ewm(span=20, min_periods=1).mean())
        )
        df_p['_EWM_USAGE'] = ewm_usg
        df_p['_EWM_MIN'] = ewm_min
        self.df_history = df_p[['PLAYER_ID', 'GAME_DATE', 'TEAM_ABBREVIATION', '_EWM_USAGE', '_EWM_MIN']].copy()

        latest_rows = df_p.groupby('PLAYER_ID').last()
        self.mean_usage = latest_rows['_EWM_USAGE'].to_dict()
        self.mean_minutes = latest_rows['_EWM_MIN'].to_dict()
        self.player_team_map = latest_rows['TEAM_ABBREVIATION'].to_dict()
        self.team_roster = {
            team: set(grp['PLAYER_ID'].unique())
            for team, grp in df_p.groupby('TEAM_ABBREVIATION')
        }
        # Team schedule and who played which team game, for recent_presence_share().
        game_days = df_p['GAME_DATE'].dt.normalize()
        self._team_game_dates = {
            team: np.sort(days.unique())
            for team, days in game_days.groupby(df_p['TEAM_ABBREVIATION'])
        }
        self._played_dates = {
            key: set(days.values)
            for key, days in game_days.groupby([df_p['PLAYER_ID'], df_p['TEAM_ABBREVIATION']])
        }

    def played_last_team_game(self, teammate_id: str, team: Optional[str], as_of_date: Optional[Any] = None) -> bool:
        """True when the teammate played `team`'s most recent game before `as_of_date`
        (so missing tonight is a new absence the lines may not fully include)."""
        dates = self._team_game_dates.get(team) if team else None
        if dates is None or len(dates) == 0:
            return False
        if as_of_date is not None:
            ref = np.datetime64(pd.Timestamp(as_of_date).tz_localize(None).normalize())
            dates = dates[dates < ref]
            if len(dates) == 0:
                return False
        return dates[-1] in self._played_dates.get((normalize_pid_str(teammate_id), team), set())

    # Span of the player's own recent-form EWM features (data.py, span=15).
    PRESENCE_SPAN = 15

    def recent_presence_share(
        self,
        teammate_id: str,
        team: Optional[str],
        as_of_date: Optional[Any] = None,
        span: int = PRESENCE_SPAN,
    ) -> float:
        """
        EWM-weighted share (0..1) of `team`'s recent games that `teammate_id` played in,
        over the same span as the model's recent-form features. If a teammate has already
        missed most recent games, teammates' form features already reflect his absence,
        so his absence should add only this share of a full bump. Returns 1.0 when unknown,
        including teammates with no game logs at all (untracked players).
        """
        tm_pid = normalize_pid_str(teammate_id)
        if not team or tm_pid not in self.mean_usage:
            return 1.0
        dates = self._team_game_dates.get(team)
        if dates is None or len(dates) == 0:
            return 1.0
        if as_of_date is not None:
            ref = np.datetime64(pd.Timestamp(as_of_date).tz_localize(None).normalize())
            dates = dates[dates < ref]
            if len(dates) == 0:
                return 1.0
        recent = dates[-3 * int(span):][::-1]  # most recent first
        alpha = 2.0 / (float(span) + 1.0)
        weights = (1.0 - alpha) ** np.arange(len(recent))
        played = self._played_dates.get((tm_pid, team), set())
        mask = np.fromiter((d in played for d in recent), dtype=float, count=len(recent))
        return float(np.dot(weights, mask) / weights.sum())

    def _resolve_teammate_id(self, raw_id_or_name: Any) -> Optional[str]:
        s = str(raw_id_or_name).strip()
        if not s:
            return None
        try:
            pid_int, _ = get_player_id_by_name(s)
            return normalize_pid_str(pid_int)
        except Exception:
            return normalize_pid_str(s) if s.isdigit() else None

    def _snapshot_as_of(self, as_of_date: Optional[Any] = None) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, str]]:
        """
        Returns strictly causal (usage_map, minutes_map, team_map) as of `as_of_date`,
        preventing future usage/trade leakage during historical backtests.
        """
        if as_of_date is None:
            return self.mean_usage, self.mean_minutes, self.player_team_map
        ref_dt = pd.Timestamp(as_of_date).tz_localize(None)
        sub = self.df_history[self.df_history['GAME_DATE'] < ref_dt]
        if sub.empty:
            return self.mean_usage, self.mean_minutes, self.player_team_map
        last_sub = sub.groupby('PLAYER_ID').last()
        return (
            last_sub['_EWM_USAGE'].to_dict(),
            last_sub['_EWM_MIN'].to_dict(),
            last_sub['TEAM_ABBREVIATION'].to_dict()
        )

    def get_inactive_impact(
        self,
        player_id: str,
        inactive_player_ids: List[Any],
        player_team: Optional[str] = None,
        efficiency_exponent: float = 0.82,
        as_of_date: Optional[Any] = None,
        is_promoted_starter: bool = False
    ) -> Tuple[float, float]:
        """
        Computes both (usage_rate_multiplier, vacated_minutes_bonus) when teammates
        are inactive or carry GTD absence weights `(teammate_id_or_name, prob_out)`.
        Also supports `is_promoted_starter=True` when a rotation/bench player is
        confirmed into the starting lineup 30 minutes before tip-off.
        """
        usg_map, min_map, team_map = self._snapshot_as_of(as_of_date)
        target_pid = normalize_pid_str(player_id)
        target_team = (
            resolve_team_abbrev(player_team)
            if player_team else team_map.get(target_pid)  # team from latest game log only
        )
        default_min_p, default_ppm_p = DEFAULT_PLAYER_PROFILES.get(int(target_pid) if target_pid.isdigit() else -1, (30.0, 0.62))
        target_base_usg = float(usg_map.get(target_pid, default_min_p * default_ppm_p * 0.78))
        target_base_min = float(min_map.get(target_pid, default_min_p))

        starter_promo_bonus = float(np.clip((31.5 - target_base_min) * 0.45, 0.8, 3.2)) if is_promoted_starter else 0.0
        if not inactive_player_ids:
            return 1.0, starter_promo_bonus

        vacated_usage = 0.0
        vacated_minutes = 0.0
        seen_ids = set()
        for raw_item in inactive_player_ids:
            if isinstance(raw_item, (tuple, list)) and len(raw_item) >= 2:
                raw_name, prob_w = raw_item[0], float(np.clip(raw_item[1], 0.0, 1.0))
            elif isinstance(raw_item, dict):
                raw_name = raw_item.get('player_id') or raw_item.get('player_name')
                prob_w = float(np.clip(raw_item.get('prob_out', 1.0), 0.0, 1.0))
            else:
                raw_name, prob_w = raw_item, 1.0

            if prob_w <= 1e-4:
                continue
            i_pid = self._resolve_teammate_id(raw_name)
            if not i_pid or i_pid == target_pid or i_pid in seen_ids:
                continue
            seen_ids.add(i_pid)
            known_team = team_map.get(i_pid)  # team from latest game log only
            if target_team and known_team and known_team != target_team:
                continue
            if i_pid not in usg_map:  # no game logs: role unknown, so no bump (not a default starter's)
                continue
            # Count only the part of the absence the recent form features don't already show.
            prob_w *= self.recent_presence_share(i_pid, target_team or known_team, as_of_date)
            if prob_w <= 1e-4:
                continue
            tm_def_min, tm_def_ppm = DEFAULT_PLAYER_PROFILES.get(int(i_pid) if i_pid.isdigit() else -1, (26.0, 0.58))
            vacated_usage += prob_w * float(usg_map.get(i_pid, tm_def_min * tm_def_ppm * 0.78))
            vacated_minutes += prob_w * float(min_map.get(i_pid, tm_def_min))

        if vacated_usage <= 0:
            return 1.0, starter_promo_bonus

        absorption_share = min(0.32, target_base_usg / 68.0)
        added_volume = vacated_usage * absorption_share
        raw_usg_mult = (target_base_usg + added_volume) / max(1.0, target_base_usg)

        headroom = max(0.0, 37.5 - target_base_min)
        min_bonus = float(np.clip(
            starter_promo_bonus + (vacated_minutes / 32.0) * min(2.2, 0.30 * headroom),
            0.0, 4.5
        ))
        if cfg.INJURY_FIX_PER_MINUTE:
            # Usage is per game, but the points model multiplies a per-minute rate and adds
            # min_bonus separately: spread the extra usage over the new minutes so the
            # extra minutes don't count the same vacated shots a second time.
            per_min_mult = raw_usg_mult * target_base_min / max(1.0, target_base_min + min_bonus)
            net_pts_mult = float(np.clip(per_min_mult ** float(efficiency_exponent), 1.0, cfg.INJURY_USAGE_CAP))
        else:
            net_pts_mult = float(np.clip(raw_usg_mult ** float(efficiency_exponent), 1.0, cfg.INJURY_LEGACY_USAGE_CAP))
        return net_pts_mult, min_bonus

    def get_inactive_usage_multiplier(
        self,
        player_id: str,
        inactive_player_ids: List[Any],
        player_team: Optional[str] = None,
        efficiency_exponent: float = 0.82,
        as_of_date: Optional[Any] = None
    ) -> float:
        mult, _ = self.get_inactive_impact(
            player_id, inactive_player_ids, player_team=player_team,
            efficiency_exponent=efficiency_exponent, as_of_date=as_of_date
        )
        return mult


# ==============================================================================
# PHASE 3: Automated Pre-Tip Injury & Starting-Lineup Scraper, Multi-Book Shopping & Portfolio Kelly
# ==============================================================================
class PreTipInjuryLineupScraper:
    """
    Automated pre-tip injury report & starting-lineup ingestion engine.
    Reads pre-game injury status feeds (`OUT`, `DOUBTFUL`, `QUESTIONABLE`, `GTD`,
    `PROBABLE`, `STARTER_PROMOTED`) from local JSON/CSV caches (`nba_cache/pretip_injury_report.json`)
    or structured dicts and computes probability-weighted usage & minutes adjustments
    via `TeammateAvailabilityEngine`.
    """
    STATUS_ABSENCE_WEIGHTS: Dict[str, float] = {
        'OUT': 1.00,
        'INACTIVE': 1.00,
        'SCRATCHED': 1.00,
        'DOUBTFUL': 0.78,
        'QUESTIONABLE': 0.38,
        'GTD': 0.38,
        'PROBABLE': 0.08,
        'ACTIVE': 0.00,
        'AVAILABLE': 0.00,
    }

    def __init__(
        self,
        injury_engine: TeammateAvailabilityEngine,
        report_path: str = os.path.join(CACHE_DIR, "pretip_injury_report.json")
    ):
        self.injury_engine = injury_engine
        self.report_path = report_path
        self.team_injuries: Dict[str, List[Tuple[str, float]]] = {}
        self.promoted_starters: set = set()
        # Timing fix (config.INJURY_FIX_TIMING): absences reported after the lines were
        # captured are "late"; set line_time_utc to the lines' snapshot time (ISO string).
        self.late_ids: set = set()
        self.reported_utc: Dict[str, str] = {}
        self.line_time_utc: Optional[str] = None
        if os.path.exists(self.report_path):
            self.load_report(self.report_path)

    def load_report(self, source: Union[str, Dict[str, Any], List[Dict[str, Any]]]) -> None:
        """
        Loads a pre-tip injury/lineup report from a JSON/CSV file or in-memory structure.
        Example JSON format:
        {
          "DEN": [{"player": "Jamal Murray", "status": "OUT"}],
          "MIN": [{"player": "Anthony Edwards", "status": "QUESTIONABLE"},
                  {"player": "Naz Reid", "status": "ACTIVE", "promoted_starter": true}]
        }
        """
        self.team_injuries.clear()
        self.promoted_starters.clear()
        self.late_ids.clear()
        self.reported_utc.clear()

        if isinstance(source, str):
            if not os.path.exists(source):
                return
            if source.lower().endswith('.json'):
                with open(source, 'r') as f:
                    data = json.load(f)
            else:
                df_rep = pd.read_csv(source)
                data = df_rep.to_dict(orient='records')
        else:
            data = source

        if isinstance(data, dict):
            for team_key, entries in data.items():
                t_code = resolve_team_abbrev(team_key)
                for item in entries:
                    p_raw = item.get('player_id') or item.get('player') or item.get('player_name')
                    status_str = str(item.get('status', 'OUT')).strip().upper()
                    w_out = float(item.get('prob_out', self.STATUS_ABSENCE_WEIGHTS.get(status_str, 0.0)))
                    pid_resolved = self.injury_engine._resolve_teammate_id(p_raw)
                    if pid_resolved and w_out > 0.0:
                        self.team_injuries.setdefault(t_code, []).append((pid_resolved, w_out))
                        self._note_timing(pid_resolved, item)
                    if item.get('promoted_starter') and pid_resolved:
                        self.promoted_starters.add(pid_resolved)
        elif isinstance(data, list):
            for item in data:
                t_raw = item.get('team') or item.get('TEAM')
                if not t_raw:
                    continue
                t_code = resolve_team_abbrev(t_raw)
                p_raw = item.get('player_id') or item.get('player') or item.get('player_name')
                status_str = str(item.get('status', 'OUT')).strip().upper()
                w_out = float(item.get('prob_out', self.STATUS_ABSENCE_WEIGHTS.get(status_str, 0.0)))
                pid_resolved = self.injury_engine._resolve_teammate_id(p_raw)
                if pid_resolved and w_out > 0.0:
                    self.team_injuries.setdefault(t_code, []).append((pid_resolved, w_out))
                    self._note_timing(pid_resolved, item)
                if item.get('promoted_starter') and pid_resolved:
                    self.promoted_starters.add(pid_resolved)

    def _note_timing(self, pid: str, item: Dict[str, Any]) -> None:
        if str(item.get('late', '')).strip().lower() in ('true', '1', 'yes'):
            self.late_ids.add(pid)
        if item.get('reported_utc'):
            self.reported_utc[pid] = str(item['reported_utc'])

    def is_late(self, pid: str) -> bool:
        """True when the absence was reported after the lines were captured (or marked late)."""
        if pid in self.late_ids:
            return True
        rep_t, line_t = self.reported_utc.get(pid), self.line_time_utc
        if rep_t and line_t:
            try:
                def _utc(t: str) -> pd.Timestamp:
                    ts = pd.Timestamp(t)
                    return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')
                return bool(_utc(rep_t) > _utc(line_t))
            except Exception:
                return False
        return False

    def compute_player_pretip_adjustments(
        self,
        player_id: str,
        player_team: Optional[str] = None,
        as_of_date: Optional[Any] = None,
        extra_inactive_teammates: Optional[List[Any]] = None
    ) -> Tuple[float, float]:
        pid_clean = normalize_pid_str(player_id)
        _, _, team_map = self.injury_engine._snapshot_as_of(as_of_date)
        t_code = (
            resolve_team_abbrev(player_team)
            if player_team else team_map.get(pid_clean)  # team from latest game log only
        )
        weighted_list = list(self.team_injuries.get(t_code, [])) if t_code else []
        if cfg.INJURY_FIX_TIMING:
            # An absence that already ran through the team's last game is old news the lines
            # carry: keep only INJURY_PRE_LINE_SCALE of it. New absences (he played the last
            # game) and ones marked late or reported after the lines keep the full bump.
            weighted_list = [
                (i_pid, w if (self.is_late(i_pid) or self.injury_engine.played_last_team_game(i_pid, t_code, as_of_date))
                 else w * float(cfg.INJURY_PRE_LINE_SCALE))
                for i_pid, w in weighted_list
            ]
        if extra_inactive_teammates:
            weighted_list.extend(extra_inactive_teammates)
        is_promo = pid_clean in self.promoted_starters
        return self.injury_engine.get_inactive_impact(
            pid_clean,
            weighted_list,
            player_team=t_code,
            as_of_date=as_of_date,
            is_promoted_starter=is_promo
        )

    def enrich_slate_with_pretip_context(self, slate_props: List[Dict[str, Any]], as_of_date: Optional[Any] = None) -> List[Dict[str, Any]]:
        """
        Automatically injects pre-tip `usage_multiplier` and `teammate_min_bonus`
        into each slate item before evaluation.
        """
        enriched = []
        for item in slate_props:
            q = dict(item)
            raw_pid = q.get('player_id')
            if raw_pid is None and 'player_name' in q:
                pid_int, _ = get_player_id_by_name(q['player_name'])
                pid_str = normalize_pid_str(pid_int)
            else:
                pid_str = normalize_pid_str(raw_pid)
            extra_inact = q.get('inactive_teammates')
            usg_m, min_b = self.compute_player_pretip_adjustments(
                pid_str,
                player_team=q.get('player_team'),
                as_of_date=as_of_date or q.get('reference_date'),
                extra_inactive_teammates=extra_inact
            )
            if 'usage_multiplier' not in q or float(q['usage_multiplier']) == 1.0:
                q['usage_multiplier'] = usg_m
            if 'teammate_min_bonus' not in q or float(q['teammate_min_bonus']) == 0.0:
                q['teammate_min_bonus'] = min_b
            enriched.append(q)
        return enriched


def _price_quote_from_cached_dist(
    base_result: Dict[str, Any],
    cached_dist: Dict[str, Any],
    book: str,
    prop_line: float,
    over_odds: int,
    under_odds: int,
    market_blend_weight: float = 0.40,
    use_dynamic_blend: bool = True,
    max_median_divergence: float = 6.0,
    min_ev_threshold: float = 0.025,
    strict_sanity_gate: bool = True,
    strict_staleness_gate: bool = True,
    bankroll: float = 1000.0
) -> Dict[str, Any]:
    """
    Prices a sportsbook line/odds quote directly against a precomputed player
    minutes-and-rate mixture using dynamic vig/uncertainty/outlier-damped market
    blending, exact finite-difference mixture tail probability standard errors, and
    Baker-McHale uncertainty-shrunk Kelly staking.
    """
    mu_base = cached_dist['mu_base']
    min_weights = cached_dist['min_weights']
    raw_alpha = cached_dist['raw_alpha']
    eta_std = cached_dist.get('eta_std', 0.03)
    min_mean_rel_std = cached_dist.get('min_mean_rel_std', 0.015)
    prior_games_count = cached_dist.get('prior_games_count', 50.0)
    raw_model_median = cached_dist['raw_model_median']
    raw_model_std = cached_dist.get('raw_model_std', 6.5)
    has_injury_catalyst = cached_dist.get('has_injury_catalyst', False)
    is_stale = cached_dist['is_stale']
    p_last = cached_dist['p_last']
    p_age = cached_dist['p_age']
    t_last = cached_dist['t_last']

    z_div = abs(float(raw_model_median) - float(prop_line)) / max(2.5, float(raw_model_std))
    if use_dynamic_blend and 0.0 < float(market_blend_weight) < 1.0:
        eff_blend_weight = compute_dynamic_market_blend_weight(
            market_blend_weight, over_odds, under_odds,
            eta_std=eta_std, prior_games_count=prior_games_count,
            z_divergence=z_div, has_injury_catalyst=has_injury_catalyst
        )
    else:
        eff_blend_weight = float(market_blend_weight)

    alpha = inflate_alpha_for_param_uncertainty(
        raw_alpha, eta_std, min_mean_rel_std=min_mean_rel_std, market_blend_weight=eff_blend_weight
    )

    raw_p_over, _, _ = mixture_tail_probs(mu_base, min_weights, prop_line, alpha)
    mkt_prob_o, mkt_prob_u = devig_market(over_odds, under_odds)
    c_mkt = solve_market_scale_on_mixture(mu_base, min_weights, prop_line, mkt_prob_o, alpha)
    mu_blended_grid = mu_base * float(np.exp(eff_blend_weight * np.log(c_mkt)))

    pts_support, blend_pmf, blend_cdf = compute_mixture_pmf(mu_blended_grid, min_weights, alpha)
    blended_mean = float(np.dot(pts_support, blend_pmf))
    blended_median = distribution_median(pts_support, blend_cdf)
    blended_std = float(np.sqrt(np.dot((pts_support - blended_mean) ** 2, blend_pmf)))
    p_over_total, p_under_total, p_push_total = mixture_tail_probs(mu_blended_grid, min_weights, prop_line, alpha)

    se_over, se_under = mixture_tail_prob_std_error(
        mu_blended_grid, min_weights, prop_line, alpha, eta_std, min_mean_rel_std, eff_blend_weight
    )

    no_push_mass = max(1e-6, 1.0 - p_push_total)
    fair_over_odds = prob_to_american_odds(p_over_total / no_push_mass)
    fair_under_odds = prob_to_american_odds(p_under_total / no_push_mass)

    b_o = 100.0 / abs(over_odds) if over_odds < 0 else over_odds / 100.0
    b_u = 100.0 / abs(under_odds) if under_odds < 0 else under_odds / 100.0
    ev_o = (p_over_total * b_o) - max(0.0, 1.0 - p_over_total - p_push_total)
    ev_u = (p_under_total * b_u) - max(0.0, 1.0 - p_under_total - p_push_total)

    cons_ev_o = ev_o - 0.50 * se_over * (b_o + 1.0)
    cons_ev_u = ev_u - 0.50 * se_under * (b_u + 1.0)

    if cons_ev_o >= cons_ev_u:
        best_side, best_ev, best_cons_ev, prob_std_error = "OVER", ev_o, cons_ev_o, se_over
        raw_kelly_stake = min(
            exact_kelly_fraction(p_over_total, p_push_total, b_o, 0.25, prob_std_error=se_over),
            0.03
        ) * bankroll
    else:
        best_side, best_ev, best_cons_ev, prob_std_error = "UNDER", ev_u, cons_ev_u, se_under
        raw_kelly_stake = min(
            exact_kelly_fraction(p_under_total, p_push_total, b_u, 0.25, prob_std_error=se_under),
            0.03
        ) * bankroll

    effective_max_div = max(float(max_median_divergence), 0.75 * blended_std)
    median_divergence = abs(raw_model_median - prop_line)
    sanity_flag = median_divergence > effective_max_div

    warnings_list = []
    if is_stale:
        warnings_list.append(f"STALE_DATA: P_Last {p_last} ({p_age}d), Opp_Last {t_last}")
    if sanity_flag:
        warnings_list.append(f"MEDIAN_DIVERGENCE: Raw ({raw_model_median:.1f}) vs Line ({prop_line}) > {effective_max_div:.1f}")

    if strict_staleness_gate and is_stale:
        recommendation, stake, pass_reason = "PASS", 0.0, "STALE_DATA"
    elif strict_sanity_gate and sanity_flag:
        recommendation, stake, pass_reason = "PASS", 0.0, f"SANITY_GATE ({median_divergence:.1f} > {effective_max_div:.1f})"
    elif best_ev >= min_ev_threshold and best_cons_ev > 0.0 and raw_kelly_stake > 0.0:
        recommendation = f"BET {best_side}"
        stake = raw_kelly_stake
        pass_reason = "NONE" if not warnings_list else "; ".join(warnings_list)
    else:
        recommendation, stake, pass_reason = "PASS", 0.0, f"INSUFFICIENT_EV ({best_ev * 100:+.1f}%, Cons: {best_cons_ev * 100:+.1f}%)"

    selected_odds = over_odds if best_side == 'OVER' else under_odds
    rec_act = (
        f"{recommendation} {prop_line} ({selected_odds}) — Stake ${stake:.2f} (Edge: {best_ev * 100:+.2f}%, Cons: {best_cons_ev * 100:+.2f}%)"
        if recommendation.startswith("BET") else f"PASS — {pass_reason}"
    )

    res = dict(base_result)
    res.update({
        "BOOK": str(book),
        "PROP_LINE": float(prop_line),
        "OVER_ODDS": int(over_odds),
        "UNDER_ODDS": int(under_odds),
        "EFFECTIVE_BLEND_WEIGHT": round(eff_blend_weight, 3),
        "BLENDED_PROJ_MEAN": round(blended_mean, 2),
        "BLENDED_PROJ_MEDIAN": round(blended_median, 2),
        "BLENDED_PROJ_STD": round(blended_std, 2),
        "BLENDED_IQR_25_75": f"{distribution_quantile(pts_support, blend_cdf, 0.25):.1f} - {distribution_quantile(pts_support, blend_cdf, 0.75):.1f}",
        "MKT_PROB_OVER": round(mkt_prob_o, 4),
        "MKT_PROB_UNDER": round(mkt_prob_u, 4),
        "RAW_MODEL_PROB_OVER": round(raw_p_over, 4),
        "BLENDED_PROB_OVER": round(p_over_total, 4),
        "BLENDED_PROB_UNDER": round(p_under_total, 4),
        "PUSH_PROB": round(p_push_total, 4),
        "PROB_STD_ERROR": round(prob_std_error, 4),
        "FAIR_OVER_ODDS": fair_over_odds,
        "FAIR_UNDER_ODDS": fair_under_odds,
        "EV_OVER": round(ev_o, 4),
        "EV_UNDER": round(ev_u, 4),
        "BEST_SIDE": best_side,
        "BEST_EV": round(best_ev, 4),
        "CONSERVATIVE_EV": round(best_cons_ev, 4),
        "RECOMMENDATION": recommendation,
        "RECOMMENDED_ACTION": rec_act,
        "PASS_REASON": pass_reason,
        "STAKE": round(stake, 2),
    })
    # For the website: the blended points distribution and the market-only mean.
    # Underscore keys are never written to the bet tracker.
    cut = int(min(len(blend_pmf), np.searchsorted(blend_cdf, 0.9995) + 2))
    res["_PMF"] = blend_pmf[:cut].astype(float)
    _, mkt_pmf, _ = compute_mixture_pmf(mu_base * float(c_mkt), min_weights, alpha)
    res["MARKET_IMPLIED_MEAN"] = round(float(np.dot(pts_support, mkt_pmf)), 2)
    return res


def _pairwise_bet_correlation(row_i: pd.Series, row_j: pd.Series, base_opp_corr: float = 0.28) -> float:
    """
    Computes directional pairwise correlation between two simultaneous player point
    prop bets in the same NBA game:
      - Opposing players share game pace, overtime, and competitive margin environment
        (underlying points correlation ~ +0.28).
      - Teammates share pace/overtime (+0.22) but compete for finite team possessions/shot
        usage (-0.12), yielding a milder net positive points correlation (~ +0.10).
      - Directional sign flips when one wager is OVER and the other is UNDER.
    """
    t1_i = str(row_i.get('TEAM', '')).strip().upper()
    t2_i = str(row_i.get('OPPONENT', '')).strip().upper()
    t1_j = str(row_j.get('TEAM', '')).strip().upper()
    t2_j = str(row_j.get('OPPONENT', '')).strip().upper()
    g_i = (str(row_i.get('GAME_DATE', '')), tuple(sorted([t1_i, t2_i])))
    g_j = (str(row_j.get('GAME_DATE', '')), tuple(sorted([t1_j, t2_j])))
    if not t1_i or not t2_i or g_i != g_j:
        return 0.0
    pts_corr = 0.10 if t1_i == t1_j else float(base_opp_corr)
    s_i = 1.0 if str(row_i.get('BEST_SIDE', 'OVER')) == 'OVER' else -1.0
    s_j = 1.0 if str(row_j.get('BEST_SIDE', 'OVER')) == 'OVER' else -1.0
    return float(s_i * s_j * pts_corr)


def apply_portfolio_kelly_scaling(
    df_bets: pd.DataFrame,
    bankroll: float = 1000.0,
    max_slate_exposure: float = 0.12,
    same_game_corr: float = 0.28
) -> pd.DataFrame:
    """
    Applies simultaneous portfolio risk management across a slate:
    1. Ranks candidate bets by uncertainty-adjusted CONSERVATIVE_EV before deduplicating
       same-(PLAYER_ID, GAME_DATE) quotes so the highest risk-adjusted book quote wins.
    2. Applies a directional pairwise correlation adjustment using `_pairwise_bet_correlation`
       (distinguishing same-team vs. opponent and OVER vs. UNDER pairs).
    3. Caps aggregate simultaneous slate risk at `max_slate_exposure * bankroll` (default 12%).
    """
    if df_bets.empty or 'STAKE' not in df_bets.columns:
        return df_bets

    df_out = df_bets.copy()
    if 'CONSERVATIVE_EV' in df_out.columns:
        order_idx = df_out.sort_values(by=['CONSERVATIVE_EV', 'BEST_EV'], ascending=[False, False]).index
    else:
        order_idx = df_out.index

    seen_player_dates = set()
    for idx in order_idx:
        row = df_out.loc[idx]
        if not str(row.get('RECOMMENDATION', '')).startswith('BET'):
            continue
        p_key = (str(row.get('PLAYER_ID', '')), str(row.get('GAME_DATE', '')))
        if p_key in seen_player_dates:
            df_out.at[idx, 'STAKE'] = 0.0
            df_out.at[idx, 'RECOMMENDATION'] = 'PASS'
            df_out.at[idx, 'PASS_REASON'] = 'DUPLICATE_PLAYER_LOWER_BOOK_EV'
            df_out.at[idx, 'RECOMMENDED_ACTION'] = 'PASS — DUPLICATE_PLAYER_LOWER_BOOK_EV'
        else:
            seen_player_dates.add(p_key)

    active_indices = [
        idx for idx, row in df_out.iterrows()
        if str(row.get('RECOMMENDATION', '')).startswith('BET') and float(row.get('STAKE', 0.0)) > 0
    ]

    for idx_i in active_indices:
        row_i = df_out.loc[idx_i]
        corr_load = 0.0
        for idx_j in active_indices:
            if idx_i == idx_j:
                continue
            rho_ij = _pairwise_bet_correlation(row_i, df_out.loc[idx_j], base_opp_corr=same_game_corr)
            corr_load += rho_ij
        if corr_load > 0.0:
            corr_scale = 1.0 / float(np.sqrt(1.0 + corr_load))
            df_out.at[idx_i, 'STAKE'] = round(float(row_i['STAKE']) * corr_scale, 2)
        elif corr_load < -0.05:
            corr_scale = min(1.06, 1.0 / float(np.sqrt(max(0.85, 1.0 + 0.5 * corr_load))))
            df_out.at[idx_i, 'STAKE'] = min(round(float(row_i['STAKE']) * corr_scale, 2), 0.03 * float(bankroll))

    total_stake = float(df_out['STAKE'].sum())
    max_dollars = float(bankroll) * float(max_slate_exposure)
    if total_stake > max_dollars and total_stake > 0:
        scale_factor = max_dollars / total_stake
    else:
        scale_factor = 1.0

    for idx, row in df_out.iterrows():
        if str(row.get('RECOMMENDATION', '')).startswith('BET') and float(row['STAKE']) > 0:
            new_stake = round(float(row['STAKE']) * scale_factor, 2)
            df_out.at[idx, 'STAKE'] = new_stake
            sel_odds = int(row['OVER_ODDS']) if row['BEST_SIDE'] == 'OVER' else int(row['UNDER_ODDS'])
            cons_ev_val = float(row.get('CONSERVATIVE_EV', row['BEST_EV']))
            df_out.at[idx, 'RECOMMENDED_ACTION'] = (
                f"{row['RECOMMENDATION']} {row['PROP_LINE']} ({sel_odds}) — "
                f"Stake ${new_stake:.2f} (Edge: {float(row['BEST_EV']) * 100:+.2f}%, Cons: {cons_ev_val * 100:+.2f}%)"
            )
    return df_out


def shop_multi_book_props(
    quote_feeds: List[Dict[str, Any]],
    evaluator_kwargs: Dict[str, Any],
    pretip_scraper: Optional[PreTipInjuryLineupScraper] = None
) -> pd.DataFrame:
    """
    Evaluates and ranks prop quotes across multiple sportsbooks and/or players,
    automatically enriching with pre-tip injury/lineup adjustments when `pretip_scraper`
    is provided, and caching each unique player-matchup distribution.
    """
    if not quote_feeds:
        return pd.DataFrame()

    if pretip_scraper is not None:
        quote_feeds = pretip_scraper.enrich_slate_with_pretip_context(
            quote_feeds, as_of_date=evaluator_kwargs.get('reference_date')
        )

    dist_cache: Dict[Tuple, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    shopped_evals = []
    shared_state = None
    bankroll_val = float(evaluator_kwargs.get('bankroll', 1000.0))

    for q in quote_feeds:
        merged_q = dict(evaluator_kwargs)
        merged_q.update(q)

        raw_pid = merged_q.get('player_id')
        if raw_pid is None and 'player_name' in merged_q:
            pid_int, _ = get_player_id_by_name(merged_q['player_name'])
            pid_key = normalize_pid_str(pid_int)
        else:
            pid_key = normalize_pid_str(raw_pid)

        opp_key = resolve_team_abbrev(merged_q['opponent'])
        context_key = (
            pid_key,
            opp_key,
            int(merged_q.get('is_home', 1)),
            int(merged_q.get('is_b2b', 0)),
            merged_q.get('vegas_spread'),
            float(merged_q.get('usage_multiplier', 1.0)),
            float(merged_q.get('teammate_min_bonus', 0.0)),
            float(merged_q.get('matchup_multiplier', 1.0)),
            str(merged_q.get('reference_date', '')),
        )

        book_name = str(q.get('book', merged_q.get('book', 'DEFAULT')))
        if context_key in dist_cache:
            base_res, cached_dist = dist_cache[context_key]
            res = _price_quote_from_cached_dist(
                base_result=base_res,
                cached_dist=cached_dist,
                book=book_name,
                prop_line=float(q['prop_line']),
                over_odds=int(q.get('over_odds', -110)),
                under_odds=int(q.get('under_odds', -110)),
                market_blend_weight=float(merged_q.get('market_blend_weight', 0.40)),
                use_dynamic_blend=bool(merged_q.get('use_dynamic_blend', True)),
                max_median_divergence=float(merged_q.get('max_median_divergence', 6.0)),
                min_ev_threshold=float(merged_q.get('min_ev_threshold', 0.025)),
                strict_sanity_gate=bool(merged_q.get('strict_sanity_gate', True)),
                strict_staleness_gate=bool(merged_q.get('strict_staleness_gate', True)),
                bankroll=float(merged_q.get('bankroll', 1000.0))
            )
        else:
            call_kwargs = dict(evaluator_kwargs)
            for k_override in [
                'player_id', 'opponent', 'is_home', 'is_b2b', 'vegas_spread',
                'usage_multiplier', 'teammate_min_bonus', 'matchup_multiplier', 'player_team',
                'player_archetype', 'opponent_defense_zones', 'reference_date', 'use_dynamic_blend'
            ]:
                if k_override in q:
                    call_kwargs[k_override] = q[k_override]
            call_kwargs['player_id'] = pid_key
            call_kwargs['opponent'] = opp_key
            call_kwargs['prop_line'] = float(q['prop_line'])
            call_kwargs['over_odds'] = int(q.get('over_odds', -110))
            call_kwargs['under_odds'] = int(q.get('under_odds', -110))
            call_kwargs['book'] = book_name
            if shared_state is not None:
                for sk in ['model', 'df_players', 'df_teams', 'df_train', 'scaler_params', 'player_alphas', 'minutes_model']:
                    if sk in shared_state and shared_state[sk] is not None:
                        call_kwargs[sk] = shared_state[sk]

            from .evaluate import evaluate_prop_deterministic  # lazy: evaluate imports engines
            res, shared_state = evaluate_prop_deterministic(**call_kwargs)
            res['BOOK'] = book_name
            if shared_state.get('last_dist') is not None:
                dist_cache[context_key] = (res, shared_state['last_dist'])

        shopped_evals.append(res)

    df_shopped = pd.DataFrame(shopped_evals)
    df_shopped = df_shopped.sort_values(by=["CONSERVATIVE_EV", "BEST_EV"], ascending=[False, False]).reset_index(drop=True)
    return apply_portfolio_kelly_scaling(df_shopped, bankroll=bankroll_val)


def _closing_prob_at_taken_line(
    taken_line: float,
    closing_line: float,
    mkt_close_over: float,
    side: str,
    proj_std: float = 6.2
) -> float:
    """
    Translates closing market pricing `(closing_line, mkt_close_over)` into the
    closing market's no-vig probability of covering `taken_line` (conditioned on no push).
    """
    p_close_o = float(np.clip(mkt_close_over, 1e-4, 1.0 - 1e-4))
    if abs(float(closing_line) - float(taken_line)) < 1e-6:
        return p_close_o if side == 'OVER' else (1.0 - p_close_o)

    ref_mean = max(4.0, float(closing_line) + 0.5)
    var_target = max(ref_mean + 1.0, float(proj_std) ** 2)
    alpha_eff = float(np.clip((var_target - ref_mean) / (ref_mean ** 2), 0.015, 0.20))
    n_nb = 1.0 / alpha_eff

    def close_obj(mu_val):
        p_nb = n_nb / (n_nb + max(0.5, mu_val))
        p_o = float(stats.nbinom.sf(closing_line, n_nb, p_nb))
        p_push = float(stats.nbinom.pmf(int(closing_line), n_nb, p_nb)) if float(closing_line).is_integer() else 0.0
        return (p_o / max(1e-6, 1.0 - p_push)) - p_close_o

    try:
        mu_close = float(opt.brentq(close_obj, 0.5, 95.0, xtol=1e-6))
    except Exception:
        mu_close = ref_mean

    p_nb_close = n_nb / (n_nb + mu_close)
    p_over_taken = float(stats.nbinom.sf(taken_line, n_nb, p_nb_close))
    p_push_taken = float(stats.nbinom.pmf(int(taken_line), n_nb, p_nb_close)) if float(taken_line).is_integer() else 0.0
    cond_over_taken = p_over_taken / max(1e-6, 1.0 - p_push_taken)
    return cond_over_taken if side == 'OVER' else (1.0 - cond_over_taken)


def run_postgame_clv_audit(
    tracker_filepath: str = "bet_tracker.csv",
    actual_results: Optional[Dict[Any, float]] = None,
    closing_odds_dict: Optional[Dict[Any, Tuple[float, float, float]]] = None
) -> pd.DataFrame:
    """
    Audits settled bets and Closing Line Value (CLV), accounting for both
    closing odds movement and closing prop line movement relative to the taken line.
    """
    if not os.path.exists(tracker_filepath):
        print(f"File {tracker_filepath} does not exist.")
        return pd.DataFrame()

    df = pd.read_csv(tracker_filepath)
    if df.empty:
        return df

    def _lookup_key(mapping, row_obj):
        if not mapping:
            return None
        pid = normalize_pid_str(row_obj.get('PLAYER_ID', ''))
        gdate = str(row_obj.get('GAME_DATE', ''))
        book = str(row_obj.get('BOOK', 'DEFAULT'))
        bkey = str(row_obj.get('BET_KEY', ''))
        for cand in [bkey, (pid, gdate, book), (pid, gdate), f"{pid}|{gdate}|{book}", f"{pid}|{gdate}", pid]:
            if cand in mapping:
                return mapping[cand]
        return None

    for idx, row in df.iterrows():
        act_match = _lookup_key(actual_results, row)
        if pd.isna(row.get('ACTUAL_PTS')) and act_match is not None:
            df.at[idx, 'ACTUAL_PTS'] = float(act_match)

        close_match = _lookup_key(closing_odds_dict, row)
        if pd.isna(row.get('CLOSING_LINE')) and close_match is not None:
            c_line, c_over, c_under = close_match
            df.at[idx, 'CLOSING_LINE'] = float(c_line)
            df.at[idx, 'CLOSING_OVER_ODDS'] = float(c_over)
            df.at[idx, 'CLOSING_UNDER_ODDS'] = float(c_under)

    pnl = []
    clv_yields = []

    for _, row in df.iterrows():
        rec = str(row.get('RECOMMENDATION', 'PASS'))
        side = str(row.get('BEST_SIDE', 'N/A'))
        stake = float(row.get('STAKE', 0.0))
        taken_line = float(row.get('PROP_LINE', 0.0))
        act_pts = row.get('ACTUAL_PTS')

        if pd.notna(act_pts) and rec.startswith("BET"):
            act = float(act_pts)
            odds = float(row['OVER_ODDS'] if side == 'OVER' else row['UNDER_ODDS'])
            dec_net = 100.0 / abs(odds) if odds < 0 else odds / 100.0

            if side == 'OVER':
                if act > taken_line:
                    pnl.append(stake * dec_net)
                elif act < taken_line:
                    pnl.append(-stake)
                else:
                    pnl.append(0.0)
            elif side == 'UNDER':
                if act < taken_line:
                    pnl.append(stake * dec_net)
                elif act > taken_line:
                    pnl.append(-stake)
                else:
                    pnl.append(0.0)
            else:
                pnl.append(0.0)
        else:
            pnl.append(0.0)

        if pd.notna(row.get('CLOSING_OVER_ODDS')) and pd.notna(row.get('CLOSING_UNDER_ODDS')):
            c_o, c_u = float(row['CLOSING_OVER_ODDS']), float(row['CLOSING_UNDER_ODDS'])
            c_line = float(row['CLOSING_LINE']) if pd.notna(row.get('CLOSING_LINE')) else taken_line
            mkt_close_o, _ = devig_market(c_o, c_u)
            taken_mkt_prob = float(row['MKT_PROB_OVER'] if side == 'OVER' else row['MKT_PROB_UNDER'])
            proj_sd = float(row.get('BLENDED_PROJ_STD', 6.2)) if pd.notna(row.get('BLENDED_PROJ_STD')) else 6.2
            close_mkt_prob_at_taken = _closing_prob_at_taken_line(
                taken_line=taken_line,
                closing_line=c_line,
                mkt_close_over=mkt_close_o,
                side=side,
                proj_std=proj_sd
            )
            clv_yields.append(round((close_mkt_prob_at_taken - taken_mkt_prob) * 100.0, 3))
        else:
            clv_yields.append(np.nan)

    df['REALIZED_PNL'] = pnl
    df['CLV_YIELD_PCT'] = clv_yields
    df.to_csv(tracker_filepath, index=False)

    total_bet = df[df['RECOMMENDATION'].str.startswith('BET', na=False)]['STAKE'].sum()
    total_pnl = df['REALIZED_PNL'].sum()
    roi = (total_pnl / total_bet * 100.0) if total_bet > 0 else 0.0
    mean_clv = df['CLV_YIELD_PCT'].dropna().mean()

    print("\n" + "=" * 65)
    print("                POSTGAME CLV & PERFORMANCE AUDIT")
    print("=" * 65)
    print(f" Settled Stakes   : ${total_bet:.2f}")
    print(f" Net Realized PnL : ${total_pnl:+.2f}")
    print(f" Return on Inv.   : {roi:+.2f}%")
    if pd.notna(mean_clv):
        print(f" Mean CLV Yield   : {mean_clv:+.2f}%")
    print("=" * 65)

    return df


# %% [Cell 8] Daily Lines CSV Reader, Interactive Evaluator CLI & Main Pipeline
@staticmethod
def _parse_external_odds_payload_v2(
    payload: Union[str, List[Dict[str, Any]], pd.DataFrame]
) -> List[Dict[str, Any]]:
  """Parses daily prop lines from `data/lines/lines_today.csv` or `data/lines/lines_log.csv`."""
  if isinstance(payload, str):
    if not os.path.exists(payload):
      return []
    if payload.lower().endswith('.json'):
      with open(payload, 'r') as f:
        records = json.load(f)
    else:
      records = pd.read_csv(payload).to_dict(orient='records')
  elif isinstance(payload, pd.DataFrame):
    records = payload.to_dict(orient='records')
  else:
    records = list(payload)

  standardized = []
  for rec in records:
    q = dict(rec)
    if 'prop_line' not in q or pd.isna(q.get('prop_line')):
      for lk in ('line', 'LINE', 'OPEN_LINE', 'PROP_LINE'):
        if lk in q and pd.notna(q[lk]):
          q['prop_line'] = float(q[lk])
          break
    q['over_odds'] = (
        int(float(q['over_odds']))
        if ('over_odds' in q and pd.notna(q.get('over_odds')))
        else (
            int(q.get('OVER_ODDS', -110))
            if pd.notna(q.get('OVER_ODDS', -110))
            else -110
        )
    )
    q['under_odds'] = (
        int(float(q['under_odds']))
        if ('under_odds' in q and pd.notna(q.get('under_odds')))
        else (
            int(q.get('UNDER_ODDS', -110))
            if pd.notna(q.get('UNDER_ODDS', -110))
            else -110
        )
    )
    q['book'] = (
        str(q.get('book', q.get('BOOK', 'DEFAULT'))).upper()
        if pd.notna(q.get('book', q.get('BOOK')))
        else 'DEFAULT'
    )
    if (
        'player_team' not in q
        and 'team' in q
        and pd.notna(q['team'])
        and str(q['team']).strip()
    ):
      q['player_team'] = str(q['team']).strip().upper()
    elif (
        'player_team' not in q
        and 'TEAM' in q
        and pd.notna(q['TEAM'])
        and str(q['TEAM']).strip()
    ):
      q['player_team'] = str(q['TEAM']).strip().upper()
    opp_raw = str(q.get('opponent', q.get('OPPONENT', ''))).strip().upper()
    if 'is_home' not in q or pd.isna(q.get('is_home')):
      q['is_home'] = 0 if opp_raw.startswith('@') else int(q.get('IS_HOME', 1))
    else:
      q['is_home'] = int(float(q['is_home']))
    q['opponent'] = (
        opp_raw.lstrip('@').replace('VS.', '').replace('VS', '').strip()
    )
    if (
        ('player_id' not in q or pd.isna(q.get('player_id')))
        and 'PLAYER_ID' in q
        and pd.notna(q['PLAYER_ID'])
    ):
      q['player_id'] = normalize_pid_str(q['PLAYER_ID'])
    elif 'player_id' in q and pd.notna(q['player_id']):
      q['player_id'] = normalize_pid_str(q['player_id'])
    if (
        'player_name' not in q
        and 'PLAYER_NAME' in q
        and pd.notna(q['PLAYER_NAME'])
    ):
      q['player_name'] = str(q['PLAYER_NAME']).strip()
    if 'game_date' in q and pd.notna(q['game_date']):
      q['game_date'] = str(pd.Timestamp(q['game_date']).date())
    if 'vegas_spread' in q and pd.isna(q['vegas_spread']):
      q['vegas_spread'] = None
    q['is_b2b'] = (
        int(float(q['is_b2b']))
        if ('is_b2b' in q and pd.notna(q.get('is_b2b')))
        else int(q.get('IS_B2B', 0))
    )
    standardized.append(q)
  return standardized


@classmethod
def _load_logged_lines_slate(
    cls,
    today_csv: str = 'data/lines/lines_today.csv',
    log_csv: str = 'data/lines/lines_log.csv',
    game_date: Optional[str] = None,
    book: Optional[str] = None,
    snapshot_type: str = 'pre_tip',
) -> List[Dict[str, Any]]:
  """Loads the latest daily lines logged by `logger1.py`."""
  df_source = pd.DataFrame()
  if os.path.exists(today_csv):
    try:
      df_today = pd.read_csv(today_csv)
      if not df_today.empty:
        df_source = df_today
    except Exception:
      pass

  if df_source.empty and os.path.exists(log_csv):
    try:
      df_log = pd.read_csv(log_csv)
      if not df_log.empty:
        if 'snapshot_type' in df_log.columns and snapshot_type:
          df_log = df_log[
              df_log['snapshot_type'].astype(str).str.lower()
              == snapshot_type.lower()
          ]
        if game_date is not None and 'game_date' in df_log.columns:
          target_d = str(pd.Timestamp(game_date).date())
          df_log = df_log[
              pd.to_datetime(df_log['game_date']).dt.date.astype(str)
              == target_d
          ]
        elif 'game_date' in df_log.columns and not df_log.empty:
          latest_d = pd.to_datetime(df_log['game_date']).dt.date.max()
          df_log = df_log[
              pd.to_datetime(df_log['game_date']).dt.date == latest_d
          ]
        df_source = df_log
    except Exception:
      pass

  if df_source.empty:
    return []
  if book is not None and 'book' in df_source.columns:
    df_source = df_source[
        df_source['book'].astype(str).str.lower() == book.lower()
    ]
  return cls.parse_external_odds_payload(df_source)


HistoricalAndLiveOddsFeedEngine.parse_external_odds_payload = (
    _parse_external_odds_payload_v2
)


HistoricalAndLiveOddsFeedEngine.load_logged_lines_slate = (
    _load_logged_lines_slate
)
