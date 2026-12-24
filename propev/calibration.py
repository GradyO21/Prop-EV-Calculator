"""
Sets the market blend weight from your REAL logged sportsbook lines (fix 1).

The old weight came from validation against simulated odds, which were built to be
less informed than the model, so the model looked sharp and got ~50% of the say.
Here, a model trained only on games before CUTOFF prices every real pre-tip line in
data/lines/lines_log.csv logged on or after CUTOFF (features use only earlier games),
and the blend weight that best predicts what actually happened is chosen.
"""
import contextlib
import io
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .engines import _price_quote_from_cached_dist
from .evaluate import evaluate_prop_deterministic
from .model import prepare_and_train
from .players import normalize_pid_str

LINES_LOG_PATH = os.path.join(DATA_DIR, "lines", "lines_log.csv")
WEIGHT_GRID = [round(w, 2) for w in np.arange(0.30, 1.0001, 0.05)]
PRIOR_LINES = 150          # shrinks the fitted weight toward 1.0 (pure market) when few lines exist
DEFAULT_WEIGHT = 0.85      # used when there are too few real lines to fit anything
MIN_LINES = 60
SEASON_WARMUP_DAYS = 6     # cutoff = first logged date + this, so the season's own stats exist


def _log_loss(p_over: np.ndarray, p_under: np.ndarray, over_hit: np.ndarray) -> float:
    p = np.clip(p_over / np.maximum(1e-9, p_over + p_under), 1e-4, 1 - 1e-4)  # condition on no push
    return float(-np.mean(over_hit * np.log(p) + (1 - over_hit) * np.log(1 - p)))


def _market_log_loss(rows: List[Dict[str, Any]]) -> float:
    p = np.clip(np.array([r["mkt_p_over"] for r in rows]), 1e-4, 1 - 1e-4)
    y = np.array([r["over_hit"] for r in rows])
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibrate_blend_weight_on_real_lines(
    df_players: pd.DataFrame,
    df_teams: pd.DataFrame,
    lines_log_path: str = LINES_LOG_PATH,
) -> Dict[str, Any]:
    """Returns {'weight', 'n_lines', 'cutoff', 'table', ...}; weight falls back to DEFAULT_WEIGHT."""
    report: Dict[str, Any] = {"weight": DEFAULT_WEIGHT, "n_lines": 0, "source": "default (no real lines)"}
    if not os.path.exists(lines_log_path):
        return report

    lines = pd.read_csv(lines_log_path)
    lines = lines[lines["snapshot_type"].astype(str).str.lower() == "pre_tip"].copy()
    lines["player_id"] = pd.to_numeric(lines["player_id"], errors="coerce")
    lines = lines[lines["player_id"].notna() & (lines["player_id"] < 9_000_000)]  # skip logger placeholder IDs
    lines["game_date"] = pd.to_datetime(lines["game_date"], format="mixed").dt.normalize()
    lines = lines.drop_duplicates(["player_id", "game_date", "book"], keep="last")
    if lines.empty:
        return report

    cutoff = lines["game_date"].min() + pd.Timedelta(days=SEASON_WARMUP_DAYS)
    p_dates = pd.to_datetime(df_players["GAME_DATE"], format="mixed")
    t_dates = pd.to_datetime(df_teams["GAME_DATE"], format="mixed")
    with contextlib.redirect_stdout(io.StringIO()):
        df_train, model, scaler, alphas, minutes_model = prepare_and_train(
            df_players[p_dates < cutoff].copy(), df_teams[t_dates < cutoff].copy())

    played = {(normalize_pid_str(p), d.normalize()): float(pts)
              for p, d, pts in zip(df_players["PLAYER_ID"], p_dates, df_players["PTS"])}

    rows = []
    for _, q in lines[lines["game_date"] >= cutoff].iterrows():
        pid = normalize_pid_str(int(q["player_id"]))
        actual = played.get((pid, q["game_date"]))
        if actual is None or actual == float(q["line"]):  # did not play, or push
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res, state = evaluate_prop_deterministic(
                    player_id=pid, opponent=str(q["opponent"]), is_home=int(q["is_home"]),
                    is_b2b=int(q.get("is_b2b", 0) or 0),
                    vegas_spread=None if pd.isna(q.get("vegas_spread")) else float(q["vegas_spread"]),
                    prop_line=float(q["line"]), over_odds=int(q["over_odds"]), under_odds=int(q["under_odds"]),
                    model=model, df_players=df_players, df_teams=df_teams, df_train=df_train,
                    scaler_params=scaler, player_alphas=alphas, minutes_model=minutes_model,
                    reference_date=str(q["game_date"].date()),
                    player_team=str(q["team"]) if pd.notna(q.get("team")) and str(q["team"]).strip() else None,
                    strict_staleness_gate=False,
                )
        except Exception:
            continue
        if state.get("last_dist") is None:
            continue
        rows.append({"dist": state["last_dist"], "base": res, "line": float(q["line"]),
                     "over": int(q["over_odds"]), "under": int(q["under_odds"]),
                     "over_hit": float(actual > float(q["line"])), "mkt_p_over": float(res["MKT_PROB_OVER"])})

    n = len(rows)
    report.update(n_lines=n, cutoff=str(cutoff.date()),
                  first_line=str(lines["game_date"].min().date()), last_line=str(lines["game_date"].max().date()))
    if n < MIN_LINES:
        report["source"] = f"default (only {n} scoreable real lines; need {MIN_LINES})"
        return report

    y = np.array([r["over_hit"] for r in rows])
    table = []
    for w in WEIGHT_GRID:
        p_o, p_u = [], []
        for r in rows:
            priced = _price_quote_from_cached_dist(
                base_result=r["base"], cached_dist=r["dist"], book="CAL", prop_line=r["line"],
                over_odds=r["over"], under_odds=r["under"], market_blend_weight=w,
                strict_staleness_gate=False, strict_sanity_gate=False)
            p_o.append(priced["BLENDED_PROB_OVER"])
            p_u.append(priced["BLENDED_PROB_UNDER"])
        table.append({"weight": w, "log_loss": _log_loss(np.array(p_o), np.array(p_u), y)})

    best = min(table, key=lambda t: t["log_loss"])
    shrunk = (n * best["weight"] + PRIOR_LINES * 1.0) / (n + PRIOR_LINES)
    report.update(
        weight=round(float(min(shrunk, 0.98)), 3),
        best_fit_weight=best["weight"],
        market_log_loss=round(_market_log_loss(rows), 5),
        best_log_loss=round(best["log_loss"], 5),
        table=table,
        source=f"fitted on {n} real lines from {report['cutoff']} to {report['last_line']}",
    )
    return report
