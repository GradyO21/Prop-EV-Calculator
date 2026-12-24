"""Constants, player/team registries and optional third-party imports."""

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



try:
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except ImportError:
    smf = None
    HAS_STATSMODELS = False


try:
    from nba_api.stats.endpoints import playergamelog, teamgamelogs
    from nba_api.stats.static import players
    HAS_NBA_API = True
except ImportError:
    playergamelog = None
    teamgamelogs = None
    players = None
    HAS_NBA_API = False


# Paths are anchored to the project folder so the code works from any working directory
# (a script, a notebook, or a web server).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(PROJECT_ROOT, "nba_cache")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INJURY_REPORT_PATH = os.path.join(DATA_DIR, "injuries", "injury_report.json")

os.makedirs(CACHE_DIR, exist_ok=True)

# The season currently being played is re-downloaded when its cache is older than this.
CURRENT_SEASON_CACHE_MAX_AGE_HOURS = 12.0


def infer_default_seasons(reference_date=None, n_seasons: int = 4) -> List[str]:
    """
    Returns the `n_seasons` most recent NBA seasons, ending with the season in progress
    (or about to start) on `reference_date` (default: today). A new season is counted
    from October 1; a season with no games yet simply loads no rows.
    """
    ref = pd.Timestamp.now() if reference_date is None else pd.Timestamp(reference_date)
    start_year = ref.year if ref.month >= 10 else ref.year - 1
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(start_year - n_seasons + 1, start_year + 1)]


# Evaluated at import time from today's date (previously pinned to "2026-10-17",
# which silently excluded the 2026-27 season).
DEFAULT_SEASONS = infer_default_seasons()
CURRENT_SEASON = DEFAULT_SEASONS[-1]
LAST_COMPLETE_SEASON = DEFAULT_SEASONS[-2]


# Expanded 60-Player Training Base (2 players across all 30 NBA franchises)
# Spans heliocentric stars, secondary scorers, 3&D wings, stretch bigs, rim-runners, and microwave 6th men.
DEFAULT_PLAYER_REGISTRY = {
    # Original 20 Core Players
    1628983: "Shai Gilgeous-Alexander",
    203999:  "Nikola Jokic",
    1629029: "Luka Doncic",
    1628369: "Jayson Tatum",
    203507:  "Giannis Antetokounmpo",
    201939:  "Stephen Curry",
    1630162: "Anthony Edwards",
    1628973: "Jalen Brunson",
    1626164: "Devin Booker",
    1627759: "Jaylen Brown",
    1628389: "Bam Adebayo",
    1630596: "Evan Mobley",
    1628384: "OG Anunoby",
    1628404: "Josh Hart",
    1629639: "Tyler Herro",
    1630178: "Tyrese Maxey",
    1627734: "Domantas Sabonis",
    1629008: "Michael Porter Jr.",
    1630559: "Austin Reaves",
    1629675: "Naz Reid",
    # Expanded 40 Players completing 60-Player Pool across all 30 NBA franchises
    201142:  "Kevin Durant",
    2544:    "LeBron James",
    203076:  "Anthony Davis",
    203954:  "Joel Embiid",
    1628378: "Donovan Mitchell",
    1629027: "Trae Young",
    203081:  "Damian Lillard",
    1628368: "De'Aaron Fox",
    1629630: "Ja Morant",
    1629627: "Zion Williamson",
    1630169: "Tyrese Haliburton",
    1630595: "Cade Cunningham",
    1631094: "Paolo Banchero",
    1641705: "Victor Wembanyama",
    1631114: "Jalen Williams",
    202681:  "Kyrie Irving",
    1627783: "Pascal Siakam",
    1630532: "Franz Wagner",
    1630578: "Alperen Sengun",
    1630224: "Jalen Green",
    1628991: "Jaren Jackson Jr.",
    1627742: "Brandon Ingram",
    1628374: "Lauri Markkanen",
    1630567: "Scottie Barnes",
    1630163: "LaMelo Ball",
    1630552: "Jalen Johnson",
    203897:  "Zach LaVine",
    1629632: "Coby White",
    1630560: "Cam Thomas",
    1629661: "Cameron Johnson",
    1629673: "Jordan Poole",
    1628398: "Kyle Kuzma",
    1630702: "Anfernee Simons",
    1629628: "Jerami Grant",
    1630170: "Devin Vassell",
    201935:  "James Harden",
    1626181: "Norman Powell",
    1630228: "Jonathan Kuminga",
    1630193: "Immanuel Quickley",
    1630591: "Jalen Suggs",
}


DEFAULT_PLAYER_TEAMS = {
    1628983: "OKC", 203999:  "DEN", 1629029: "DAL", 1628369: "BOS", 203507:  "MIL",
    201939:  "GSW", 1630162: "MIN", 1628973: "NYK", 1626164: "PHX", 1627759: "BOS",
    1628389: "MIA", 1630596: "CLE", 1628384: "NYK", 1628404: "NYK", 1629639: "MIA",
    1630178: "PHI", 1627734: "SAC", 1629008: "DEN", 1630559: "LAL", 1629675: "MIN",
    201142:  "PHX", 2544:    "LAL", 203076:  "LAL", 203954:  "PHI", 1628378: "CLE",
    1629027: "ATL", 203081:  "MIL", 1628368: "SAC", 1629630: "MEM", 1629627: "NOP",
    1630169: "IND", 1630595: "DET", 1631094: "ORL", 1641705: "SAS", 1631114: "OKC",
    202681:  "DAL", 1627783: "IND", 1630532: "ORL", 1630578: "HOU", 1630224: "HOU",
    1628991: "MEM", 1627742: "NOP", 1628374: "UTA", 1630567: "TOR", 1630163: "CHA",
    1630552: "ATL", 203897:  "CHI", 1629632: "CHI", 1630560: "BKN", 1629661: "BKN",
    1629673: "WAS", 1628398: "WAS", 1630702: "POR", 1629628: "POR", 1630170: "SAS",
    201935:  "LAC", 1626181: "LAC", 1630228: "GSW", 1630193: "TOR", 1630591: "ORL",
}


# Tuple format: (base_minutes_prior, base_ppm_prior)
DEFAULT_PLAYER_PROFILES = {
    1628983: (34.2, 0.88), 203999:  (34.6, 0.78), 1629029: (36.2, 0.89), 1628369: (35.5, 0.77),
    203507:  (35.0, 0.87), 201939:  (32.5, 0.78), 1630162: (35.2, 0.76), 1628973: (35.4, 0.80),
    1626164: (35.6, 0.76), 1627759: (34.2, 0.71), 1628389: (34.0, 0.58), 1630596: (32.5, 0.55),
    1628384: (34.0, 0.46), 1628404: (34.5, 0.36), 1629639: (33.5, 0.65), 1630178: (36.0, 0.73),
    1627734: (35.2, 0.56), 1629008: (32.0, 0.54), 1630559: (32.8, 0.53), 1629675: (26.5, 0.56),
    201142:  (35.8, 0.76), 2544:    (34.8, 0.72), 203076:  (35.0, 0.71), 203954:  (33.6, 0.96),
    1628378: (34.5, 0.77), 1629027: (35.2, 0.73), 203081:  (35.0, 0.71), 1628368: (35.5, 0.74),
    1629630: (33.0, 0.75), 1629627: (31.5, 0.76), 1630169: (33.5, 0.61), 1630595: (34.5, 0.68),
    1631094: (34.8, 0.67), 1641705: (32.5, 0.72), 1631114: (32.8, 0.63), 202681:  (34.5, 0.73),
    1627783: (33.2, 0.63), 1630532: (33.5, 0.64), 1630578: (32.5, 0.65), 1630224: (32.8, 0.65),
    1628991: (30.5, 0.68), 1627742: (33.0, 0.65), 1628374: (33.0, 0.70), 1630567: (34.5, 0.59),
    1630163: (33.5, 0.74), 1630552: (34.5, 0.56), 203897:  (34.0, 0.66), 1629632: (34.5, 0.57),
    1630560: (33.0, 0.73), 1629661: (29.5, 0.55), 1629673: (30.5, 0.63), 1628398: (32.0, 0.64),
    1630702: (33.0, 0.64), 1629628: (33.0, 0.61), 1630170: (32.5, 0.60), 201935:  (34.0, 0.58),
    1626181: (31.5, 0.66), 1630228: (27.5, 0.61), 1630193: (32.5, 0.57), 1630591: (28.5, 0.51),
}


# 4-Zone Tracking Archetype Registry:
# (rim_share, mid_share, three_share, pullup_three_share, catch_shoot_three_share)
# Used by OpponentZoneDefenseEngine, compute_shot_zone_matchup_scalar, and dispersion priors.
_RAW_PLAYER_ARCHETYPES: Dict[int, Tuple[float, float, float, float]] = {
    # pid: (rim_share, mid_share, three_share, pullup_fraction_of_threes)
    1628983: (0.46, 0.36, 0.18, 0.72), 203999:  (0.52, 0.30, 0.18, 0.35),
    1629029: (0.28, 0.28, 0.44, 0.82), 1628369: (0.30, 0.24, 0.46, 0.64),
    203507:  (0.72, 0.18, 0.10, 0.45), 201939:  (0.20, 0.18, 0.62, 0.58),
    1630162: (0.35, 0.25, 0.40, 0.65), 1628973: (0.32, 0.36, 0.32, 0.68),
    1626164: (0.26, 0.42, 0.32, 0.60), 1627759: (0.38, 0.28, 0.34, 0.48),
    1628389: (0.54, 0.38, 0.08, 0.20), 1630596: (0.62, 0.22, 0.16, 0.15),
    1628384: (0.38, 0.16, 0.46, 0.14), 1628404: (0.48, 0.16, 0.36, 0.18),
    1629639: (0.24, 0.28, 0.48, 0.56), 1630178: (0.36, 0.22, 0.42, 0.58),
    1627734: (0.68, 0.20, 0.12, 0.20), 1629008: (0.24, 0.22, 0.54, 0.22),
    1630559: (0.34, 0.24, 0.42, 0.52), 1629675: (0.40, 0.14, 0.46, 0.18),
    201142:  (0.25, 0.47, 0.28, 0.55), 2544:    (0.46, 0.22, 0.32, 0.54),
    203076:  (0.58, 0.30, 0.12, 0.22), 203954:  (0.38, 0.44, 0.18, 0.42),
    1628378: (0.32, 0.24, 0.44, 0.68), 1629027: (0.28, 0.26, 0.46, 0.78),
    203081:  (0.26, 0.22, 0.52, 0.72), 1628368: (0.38, 0.30, 0.32, 0.62),
    1629630: (0.52, 0.26, 0.22, 0.66), 1629627: (0.78, 0.18, 0.04, 0.30),
    1630169: (0.26, 0.20, 0.54, 0.70), 1630595: (0.34, 0.34, 0.32, 0.62),
    1631094: (0.42, 0.32, 0.26, 0.54), 1641705: (0.44, 0.20, 0.36, 0.46),
    1631114: (0.42, 0.34, 0.24, 0.48), 202681:  (0.30, 0.34, 0.36, 0.60),
    1627783: (0.46, 0.32, 0.22, 0.30), 1630532: (0.48, 0.22, 0.30, 0.40),
    1630578: (0.62, 0.28, 0.10, 0.28), 1630224: (0.34, 0.22, 0.44, 0.64),
    1628991: (0.44, 0.22, 0.34, 0.26), 1627742: (0.28, 0.46, 0.26, 0.50),
    1628374: (0.34, 0.16, 0.50, 0.20), 1630567: (0.48, 0.24, 0.28, 0.42),
    1630163: (0.28, 0.22, 0.50, 0.72), 1630552: (0.52, 0.20, 0.28, 0.32),
    203897:  (0.34, 0.24, 0.42, 0.58), 1629632: (0.30, 0.22, 0.48, 0.54),
    1630560: (0.28, 0.36, 0.36, 0.66), 1629661: (0.24, 0.18, 0.58, 0.22),
    1629673: (0.30, 0.24, 0.46, 0.64), 1628398: (0.38, 0.26, 0.36, 0.40),
    1630702: (0.26, 0.24, 0.50, 0.65), 1629628: (0.34, 0.24, 0.42, 0.34),
    1630170: (0.26, 0.32, 0.42, 0.48), 201935:  (0.28, 0.22, 0.50, 0.76),
    1626181: (0.34, 0.20, 0.46, 0.32), 1630228: (0.56, 0.22, 0.22, 0.30),
    1630193: (0.28, 0.24, 0.48, 0.62), 1630591: (0.32, 0.20, 0.48, 0.38),
}


DEFAULT_PLAYER_ARCHETYPES: Dict[int, Dict[str, float]] = {
    pid: {
        'rim_share': r_s,
        'mid_share': m_s,
        'three_share': t_s,
        'pullup_three_share': round(t_s * pu_frac, 4),
        'catch_shoot_three_share': round(t_s * (1.0 - pu_frac), 4),
    }
    for pid, (r_s, m_s, t_s, pu_frac) in _RAW_PLAYER_ARCHETYPES.items()
}


# Team Tracking Defense & Rim-Protection Registry across all 30 NBA franchises:
# Multipliers < 1.0 indicate elite suppression (e.g., OKC/MIN/BOS/ORL/SAS rim protection);
# Multipliers > 1.0 indicate vulnerable zone defense (e.g., WAS/CHA/UTA/ATL interior/perimeter).
DEFAULT_TEAM_DEFENSE_ZONES: Dict[str, Dict[str, float]] = {
    'OKC': {'rim_def_mult': 0.92, 'mid_def_mult': 0.95, 'three_def_mult': 0.96, 'pullup_three_def_mult': 0.94, 'catch_shoot_three_def_mult': 0.97},
    'BOS': {'rim_def_mult': 0.94, 'mid_def_mult': 0.96, 'three_def_mult': 0.95, 'pullup_three_def_mult': 0.94, 'catch_shoot_three_def_mult': 0.96},
    'MIN': {'rim_def_mult': 0.91, 'mid_def_mult': 0.96, 'three_def_mult': 0.97, 'pullup_three_def_mult': 0.96, 'catch_shoot_three_def_mult': 0.98},
    'ORL': {'rim_def_mult': 0.94, 'mid_def_mult': 0.96, 'three_def_mult': 0.95, 'pullup_three_def_mult': 0.93, 'catch_shoot_three_def_mult': 0.96},
    'CLE': {'rim_def_mult': 0.93, 'mid_def_mult': 0.97, 'three_def_mult': 0.98, 'pullup_three_def_mult': 0.98, 'catch_shoot_three_def_mult': 0.98},
    'HOU': {'rim_def_mult': 0.95, 'mid_def_mult': 0.97, 'three_def_mult': 0.96, 'pullup_three_def_mult': 0.95, 'catch_shoot_three_def_mult': 0.97},
    'MIA': {'rim_def_mult': 0.96, 'mid_def_mult': 0.96, 'three_def_mult': 0.98, 'pullup_three_def_mult': 0.97, 'catch_shoot_three_def_mult': 0.99},
    'NYK': {'rim_def_mult': 0.96, 'mid_def_mult': 0.97, 'three_def_mult': 0.97, 'pullup_three_def_mult': 0.96, 'catch_shoot_three_def_mult': 0.98},
    'GSW': {'rim_def_mult': 0.98, 'mid_def_mult': 0.97, 'three_def_mult': 0.97, 'pullup_three_def_mult': 0.97, 'catch_shoot_three_def_mult': 0.97},
    'LAC': {'rim_def_mult': 0.97, 'mid_def_mult': 0.98, 'three_def_mult': 0.98, 'pullup_three_def_mult': 0.98, 'catch_shoot_three_def_mult': 0.98},
    'DEN': {'rim_def_mult': 0.99, 'mid_def_mult': 0.99, 'three_def_mult': 0.99, 'pullup_three_def_mult': 1.00, 'catch_shoot_three_def_mult': 0.98},
    'MEM': {'rim_def_mult': 0.94, 'mid_def_mult': 0.98, 'three_def_mult': 1.01, 'pullup_three_def_mult': 1.00, 'catch_shoot_three_def_mult': 1.02},
    'SAS': {'rim_def_mult': 0.91, 'mid_def_mult': 0.98, 'three_def_mult': 1.02, 'pullup_three_def_mult': 1.02, 'catch_shoot_three_def_mult': 1.02},
    'NOP': {'rim_def_mult': 0.99, 'mid_def_mult': 0.98, 'three_def_mult': 0.98, 'pullup_three_def_mult': 0.97, 'catch_shoot_three_def_mult': 0.99},
    'PHI': {'rim_def_mult': 0.95, 'mid_def_mult': 0.99, 'three_def_mult': 0.99, 'pullup_three_def_mult': 0.99, 'catch_shoot_three_def_mult': 0.99},
    'DAL': {'rim_def_mult': 0.97, 'mid_def_mult': 1.00, 'three_def_mult': 1.00, 'pullup_three_def_mult': 1.00, 'catch_shoot_three_def_mult': 1.00},
    'LAL': {'rim_def_mult': 0.95, 'mid_def_mult': 1.01, 'three_def_mult': 1.02, 'pullup_three_def_mult': 1.02, 'catch_shoot_three_def_mult': 1.02},
    'MIL': {'rim_def_mult': 0.96, 'mid_def_mult': 1.01, 'three_def_mult': 1.02, 'pullup_three_def_mult': 1.03, 'catch_shoot_three_def_mult': 1.01},
    'PHX': {'rim_def_mult': 1.01, 'mid_def_mult': 1.00, 'three_def_mult': 1.00, 'pullup_three_def_mult': 1.01, 'catch_shoot_three_def_mult': 1.00},
    'SAC': {'rim_def_mult': 1.02, 'mid_def_mult': 1.01, 'three_def_mult': 1.01, 'pullup_three_def_mult': 1.01, 'catch_shoot_three_def_mult': 1.01},
    'IND': {'rim_def_mult': 1.04, 'mid_def_mult': 1.02, 'three_def_mult': 1.01, 'pullup_three_def_mult': 1.02, 'catch_shoot_three_def_mult': 1.00},
    'BKN': {'rim_def_mult': 1.01, 'mid_def_mult': 1.01, 'three_def_mult': 1.01, 'pullup_three_def_mult': 1.01, 'catch_shoot_three_def_mult': 1.01},
    'CHI': {'rim_def_mult': 1.03, 'mid_def_mult': 1.01, 'three_def_mult': 1.02, 'pullup_three_def_mult': 1.01, 'catch_shoot_three_def_mult': 1.03},
    'TOR': {'rim_def_mult': 1.02, 'mid_def_mult': 1.01, 'three_def_mult': 1.02, 'pullup_three_def_mult': 1.02, 'catch_shoot_three_def_mult': 1.02},
    'DET': {'rim_def_mult': 1.01, 'mid_def_mult': 1.01, 'three_def_mult': 1.01, 'pullup_three_def_mult': 1.01, 'catch_shoot_three_def_mult': 1.01},
    'POR': {'rim_def_mult': 1.03, 'mid_def_mult': 1.02, 'three_def_mult': 1.02, 'pullup_three_def_mult': 1.02, 'catch_shoot_three_def_mult': 1.02},
    'ATL': {'rim_def_mult': 1.05, 'mid_def_mult': 1.03, 'three_def_mult': 1.04, 'pullup_three_def_mult': 1.04, 'catch_shoot_three_def_mult': 1.04},
    'UTA': {'rim_def_mult': 1.05, 'mid_def_mult': 1.04, 'three_def_mult': 1.05, 'pullup_three_def_mult': 1.05, 'catch_shoot_three_def_mult': 1.05},
    'CHA': {'rim_def_mult': 1.06, 'mid_def_mult': 1.03, 'three_def_mult': 1.04, 'pullup_three_def_mult': 1.04, 'catch_shoot_three_def_mult': 1.04},
    'WAS': {'rim_def_mult': 1.07, 'mid_def_mult': 1.04, 'three_def_mult': 1.05, 'pullup_three_def_mult': 1.05, 'catch_shoot_three_def_mult': 1.05},
}


DEFAULT_TARGET_PIDS = list(DEFAULT_PLAYER_REGISTRY.keys())


VALID_NBA_TEAMS = {
    'ATL', 'BOS', 'BKN', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GSW',
    'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP', 'NYK',
    'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS'
}


TEAM_ALIASES = {
    'GS': 'GSW', 'WARRIORS': 'GSW', 'NY': 'NYK', 'KNICKS': 'NYK',
    'NO': 'NOP', 'PELICANS': 'NOP', 'SA': 'SAS', 'SPURS': 'SAS',
    'LAKERS': 'LAL', 'CLIPPERS': 'LAC', 'CELTICS': 'BOS', 'NUGGETS': 'DEN',
    'THUNDER': 'OKC', 'BUCKS': 'MIL', 'SIXERS': 'PHI', '76ERS': 'PHI',
    'SUNS': 'PHX', 'MAVS': 'DAL', 'MAVERICKS': 'DAL', 'WOLVES': 'MIN',
    'TIMBERWOLVES': 'MIN', 'HEAT': 'MIA', 'CAVS': 'CLE', 'CAVALIERS': 'CLE',
    'KINGS': 'SAC', 'PACERS': 'IND', 'MAGIC': 'ORL', 'HAWKS': 'ATL',
    'BULLS': 'CHI', 'NETS': 'BKN', 'RAPTORS': 'TOR', 'ROCKETS': 'HOU',
    'GRIZZLIES': 'MEM', 'JAZZ': 'UTA', 'BLAZERS': 'POR', 'PISTONS': 'DET',
    'HORNETS': 'CHA', 'WIZARDS': 'WAS'
}


# ------------------------------------------------------------------------------
# Injury-bump fixes (2026-12-15). Each can be switched on or off on its own. Defaults
# were set by re-pricing 631 real logged lines (2026-10-26..12-14) under every combination,
# with teammates who did not play treated as reported OUT:
#   log-loss  baseline 0.69168 | fix1 0.68990 | fix1+2 0.69014 | fix1+3 0.69003 | all 0.69027
#   (second half of the dates: 0.69197 | 0.69061 | 0.69117 | 0.69109 | 0.69159)
# Only fix 1 improved both halves, and 2 and 3 made it worse on top of it, so they are off.
# ------------------------------------------------------------------------------
# 1) Timing: an absence that already ran through the team's last game is old news the
#    lines carry, so it keeps only INJURY_PRE_LINE_SCALE of the bump (0.0 scored best of
#    0 / 0.15 / 0.35). New absences (he played the team's last game), and report entries
#    marked "late": true or with a "reported_utc" after the lines' snapshot, keep it all.
INJURY_FIX_TIMING = True
INJURY_PRE_LINE_SCALE = 0.0
# 2) Blend: a missing teammate no longer lowers the market's weight (-0.04) or switches
#    off the outlier damping that pulls far-off projections back toward the line.
INJURY_FIX_BLEND = False
# 3) Per-minute usage: the vacated usage is spread over the extra minutes the player
#    also gets (instead of counting it on top of them), and the multiplier is capped
#    at INJURY_USAGE_CAP instead of the old 1.24.
INJURY_FIX_PER_MINUTE = False
INJURY_USAGE_CAP = 1.12
INJURY_LEGACY_USAGE_CAP = 1.24
