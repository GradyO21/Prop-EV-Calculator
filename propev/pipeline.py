"""
Train once, save, and load: the nightly job builds a model bundle on disk and the
website only loads it, so no page view ever downloads data or retrains.
"""
import os
import pickle
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .config import (
    CURRENT_SEASON, DATA_DIR, DEFAULT_SEASONS, DEFAULT_TARGET_PIDS,
    LAST_COMPLETE_SEASON, PROJECT_ROOT,
)
from .data import fetch_player_data, fetch_team_data
from .engines import HistoricalAndLiveOddsFeedEngine
from .model import pool_coverage_report, prepare_and_train
from .players import normalize_pid_str
from .validation import time_split_validation
from .calibration import calibrate_blend_weight_on_real_lines

ARTIFACT_DIR = os.path.join(PROJECT_ROOT, "artifacts")
BUNDLE_PATH = os.path.join(ARTIFACT_DIR, "model_bundle.pkl")
BUNDLE_VERSION = 2
LINES_LOG_PATH = os.path.join(DATA_DIR, "lines", "lines_log.csv")


def players_from_logged_lines(path: str = LINES_LOG_PATH) -> List[str]:
    """Player IDs that appear in your logged lines, so the model covers players you actually see."""
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    if "player_id" not in df.columns:
        return []
    ids = pd.to_numeric(df["player_id"], errors="coerce").dropna().astype(int)
    ids = ids[ids < 9_000_000].unique()  # the logger gives unknown players placeholder IDs from 9,000,000
    return [normalize_pid_str(i) for i in ids]


def train_bundle(
    extra_player_ids: Iterable[Any] = (),
    refresh: bool = False,
    run_validation: bool = False,
) -> Dict[str, Any]:
    """Downloads/refreshes data, trains every model component and returns them as one dict."""
    core = [normalize_pid_str(p) for p in DEFAULT_TARGET_PIDS]
    extras = [p for p in dict.fromkeys(normalize_pid_str(p) for p in extra_player_ids) if p not in set(core)]
    pids = core + extras
    print(f"Seasons {DEFAULT_SEASONS}; {len(core)} core + {len(extras)} extra player(s).")

    df_players = fetch_player_data(pids, seasons=DEFAULT_SEASONS, refresh_latest_season=refresh,
                                   allow_synthetic_fallback=False)
    df_teams = fetch_team_data(seasons=DEFAULT_SEASONS, refresh_latest_season=refresh,
                               allow_synthetic_fallback=False)

    df_train, model, scaler_params, player_alphas, minutes_model = prepare_and_train(df_players, df_teams)
    pool_coverage_report(core, df_players, df_train)  # only the core pool must be complete

    # Fix 1: the market blend weight comes from your real logged lines, not simulated odds.
    print("Calibrating the market blend weight on real logged lines...")
    calibration = calibrate_blend_weight_on_real_lines(df_players, df_teams)
    blend_weight = float(calibration["weight"])
    print(f"Market blend weight {blend_weight:.3f} ({calibration['source']}).")

    val_metrics = {}
    if run_validation:  # legacy check against SIMULATED odds: informational only, never sets the weight
        train_seasons = tuple(s for s in DEFAULT_SEASONS if s < LAST_COMPLETE_SEASON)
        _, val_metrics = time_split_validation(
            df_train, train_seasons=train_seasons, test_season=LAST_COMPLETE_SEASON,
            odds_engine=HistoricalAndLiveOddsFeedEngine(),
        )

    game_dates = pd.to_datetime(df_players["GAME_DATE"], format="mixed")
    return {
        "bundle_version": BUNDLE_VERSION,
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "seasons": list(DEFAULT_SEASONS),
        "current_season": CURRENT_SEASON,
        "latest_game_date": str(game_dates.max().date()),
        "n_player_games": int(len(df_train)),
        "trained_player_ids": sorted(df_train["PLAYER_ID"].astype(str).unique()),
        "market_blend_weight": blend_weight,
        "calibration": calibration,
        "validation": {k: v for k, v in val_metrics.items() if isinstance(v, (int, float, bool, str))},
        "model": model,
        "df_players": df_players,
        "df_teams": df_teams,
        "df_train": df_train,
        "scaler_params": scaler_params,
        "player_alphas": player_alphas,
        "minutes_model": minutes_model,
    }


def save_bundle(bundle: Dict[str, Any], path: str = BUNDLE_PATH) -> None:
    """Writes to a temp file first so the website never reads a half-written bundle."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_bundle(path: str = BUNDLE_PATH) -> Optional[Dict[str, Any]]:
    """Loads the bundle written by train_model.py (a file this project made itself)."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if bundle.get("bundle_version") != BUNDLE_VERSION:
        raise RuntimeError("Model bundle is from an older version; re-run train_model.py.")
    return bundle
