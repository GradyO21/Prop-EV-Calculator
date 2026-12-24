"""Player and team name/ID lookups."""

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

from .config import DEFAULT_PLAYER_REGISTRY, HAS_NBA_API, TEAM_ALIASES, VALID_NBA_TEAMS, players


_STATIC_PLAYERS_CACHE: Optional[List[Dict[str, Any]]] = None


_STATIC_PID_MAP: Optional[Dict[int, str]] = None


def _get_cached_static_players() -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """
    Lazily caches the static player registry so repeated ID/name lookups
    remain O(1) without re-parsing nba_api static JSON on every call.
    """
    global _STATIC_PLAYERS_CACHE, _STATIC_PID_MAP
    if _STATIC_PLAYERS_CACHE is None:
        if HAS_NBA_API:
            _STATIC_PLAYERS_CACHE = list(players.get_players())
        else:
            _STATIC_PLAYERS_CACHE = [
                {'id': pid, 'full_name': name}
                for pid, name in DEFAULT_PLAYER_REGISTRY.items()
            ]
        _STATIC_PID_MAP = {int(p['id']): str(p['full_name']) for p in _STATIC_PLAYERS_CACHE}
        existing_ids = set(_STATIC_PID_MAP.keys())
        for pid, name in DEFAULT_PLAYER_REGISTRY.items():
            pid_int = int(pid)
            _STATIC_PID_MAP.setdefault(pid_int, name)
            if pid_int not in existing_ids:
                _STATIC_PLAYERS_CACHE.append({'id': pid_int, 'full_name': name})
    return _STATIC_PLAYERS_CACHE, _STATIC_PID_MAP


def normalize_pid_str(val) -> str:
    try:
        return str(int(float(str(val).strip())))
    except Exception:
        return str(val).strip()


def normalize_pid_series(series: pd.Series) -> pd.Series:
    # Fast path: already canonical ("1628369"-style strings). Called many times per priced line on the
    # full game-log table, so skipping to_numeric here makes slate pricing much faster.
    if pd.api.types.is_string_dtype(series) and len(series):
        try:
            if bool(series.str.isdigit().fillna(False).astype(bool).all()) and not bool(series.str.startswith("0").any()):
                return series.astype(str)
        except (AttributeError, TypeError):
            pass
    num = pd.to_numeric(series, errors='coerce')
    if num.notna().all():
        return num.astype(np.int64).astype(str)
    return series.apply(normalize_pid_str)


def clean_name(name) -> str:
    return ''.join(
        c for c in unicodedata.normalize('NFD', str(name))
        if unicodedata.category(c) != 'Mn'
    ).lower().strip()


def resolve_team_abbrev(team_input) -> str:
    raw = str(team_input).strip().upper()
    if raw in VALID_NBA_TEAMS:
        return raw
    if raw in TEAM_ALIASES:
        return TEAM_ALIASES[raw]
    raise ValueError(f"Unrecognized NBA team '{team_input}'. Use a 3-letter code like DEN, BOS, OKC, LAL.")


def get_player_name_by_id(player_id) -> str:
    try:
        pid_int = int(float(str(player_id).strip()))
    except Exception:
        return f"Player #{player_id}"
    _, pid_map = _get_cached_static_players()
    return pid_map.get(pid_int, f"Player #{pid_int}")


def get_player_id_by_name(name_input) -> Tuple[int, str]:
    raw_str = str(name_input).strip()
    if raw_str.isdigit():
        pid = int(raw_str)
        return pid, get_player_name_by_id(pid)

    clean_target = clean_name(raw_str)
    player_list, _ = _get_cached_static_players()

    exact_matches = [p for p in player_list if clean_name(p['full_name']) == clean_target]
    if exact_matches:
        return int(exact_matches[0]['id']), exact_matches[0]['full_name']

    partial_matches = [p for p in player_list if clean_target in clean_name(p['full_name'])]
    if len(partial_matches) == 1:
        return int(partial_matches[0]['id']), partial_matches[0]['full_name']
    if len(partial_matches) > 1:
        names = ", ".join([p['full_name'] for p in partial_matches[:5]])
        raise ValueError(f"Multiple partial matches found: {names}. Please be more specific.")

    raise ValueError(f"Player '{name_input}' not found in player registry.")
