"""
Everything the website needs, with no printing and no prompts:
parse pasted lines, price them with a saved model bundle, and log chosen bets.
"""
import contextlib
import io
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .config import DATA_DIR, INJURY_REPORT_PATH, PROJECT_ROOT, TEAM_ALIASES, VALID_NBA_TEAMS
from .engines import (PreTipInjuryLineupScraper, TeammateAvailabilityEngine, _price_quote_from_cached_dist,
                      apply_portfolio_kelly_scaling)
from .evaluate import evaluate_prop_deterministic
from .players import get_player_id_by_name, get_player_name_by_id, normalize_pid_str, resolve_team_abbrev
from .pricing import build_bet_key, clv_logger

TRACKER_PATH = os.path.join(PROJECT_ROOT, "bet_tracker.csv")
INJURY_REPORT_MAX_AGE_HOURS = 24.0
LINES_LOG_PATH = os.path.join(DATA_DIR, "lines", "lines_log.csv")
HISTORY_PATH = os.path.join(DATA_DIR, "query_history.csv")

# Columns of the editable lines table shown in the app.
LINE_COLUMNS = ["Player", "Team", "Opp", "Home", "B2B", "Spread", "Line", "Over", "Under", "Book", "ID"]


# ----------------------------------------------------------------------------- parsing
def _split_opponent(raw: str) -> Tuple[str, Optional[bool]]:
    """'@LAC' -> ('LAC', away), 'vs LAC' -> ('LAC', home), 'LAC' -> ('LAC', unknown)."""
    s = str(raw).strip().upper()
    if s.startswith("@"):
        return s[1:].strip(), False
    for prefix in ("VS.", "VS"):
        if s.startswith(prefix):
            return s[len(prefix):].strip(), True
    return s, None


def _to_bool(val: Any) -> Optional[bool]:
    s = str(val).strip().lower()
    if s in ("1", "y", "yes", "true", "h", "home"):
        return True
    if s in ("0", "n", "no", "false", "a", "away"):
        return False
    return None


def parse_lines_text(text: str, default_book: str = "DRAFTKINGS") -> Tuple[pd.DataFrame, List[str]]:
    """
    Accepts either headerless rows `Player,TEAM,OPP,LINE,OVER,UNDER[,HOME]` (the screenshot
    converter's format; OPP may be '@LAC' or 'vs LAC'), or a CSV with a header such as
    data/lines/lines_today.csv. Returns the editable table and a list of problems.
    """
    rows, problems = [], []
    text = (text or "").strip()
    if not text:
        return pd.DataFrame(columns=LINE_COLUMNS), problems

    first = text.splitlines()[0].lower()
    if "player" in first and ("line" in first or "prop" in first):
        df = pd.read_csv(io.StringIO(text))
        cols = {c.lower(): c for c in df.columns}

        def col(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        c_name, c_team, c_opp = col("player_name", "player"), col("team", "player_team"), col("opponent", "opp")
        c_line, c_over, c_under = col("line", "prop_line"), col("over_odds", "over"), col("under_odds", "under")
        c_home, c_b2b, c_spread, c_book = col("is_home", "home"), col("is_b2b", "b2b"), col("vegas_spread", "spread"), col("book")
        c_id = col("player_id", "id")
        if not all([c_name, c_opp, c_line, c_over, c_under]):
            return pd.DataFrame(columns=LINE_COLUMNS), ["Header needs player, opponent, line, over and under columns."]
        for _, r in df.iterrows():
            opp, home = _split_opponent(r[c_opp])
            if c_home and pd.notna(r[c_home]):
                home = _to_bool(r[c_home])
            rows.append({
                "Player": str(r[c_name]).strip(),
                "Team": str(r[c_team]).strip().upper() if c_team and pd.notna(r[c_team]) else "",
                "Opp": opp, "Home": home,
                "B2B": bool(_to_bool(r[c_b2b])) if c_b2b and pd.notna(r[c_b2b]) else False,
                "Spread": float(r[c_spread]) if c_spread and pd.notna(r[c_spread]) else None,
                "Line": float(r[c_line]), "Over": int(float(r[c_over])), "Under": int(float(r[c_under])),
                "Book": str(r[c_book]).upper() if c_book and pd.notna(r[c_book]) else default_book,
                "ID": normalize_pid_str(r[c_id]) if c_id and pd.notna(r[c_id]) else "",
            })
    else:
        for i, line in enumerate(text.splitlines(), start=1):
            parts = [p.strip() for p in line.split(",")]
            if not any(parts):
                continue
            if len(parts) < 6:
                problems.append(f"Row {i}: expected Player,TEAM,OPP,LINE,OVER,UNDER — got '{line}'.")
                continue
            try:
                opp, home = _split_opponent(parts[2])
                if len(parts) >= 7 and parts[6]:
                    home = _to_bool(parts[6])
                rows.append({
                    "Player": parts[0], "Team": parts[1].upper(), "Opp": opp, "Home": home,
                    "B2B": False, "Spread": None, "Line": float(parts[3]),
                    "Over": int(float(parts[4])), "Under": int(float(parts[5])), "Book": default_book, "ID": "",
                })
            except ValueError:
                problems.append(f"Row {i}: could not read the line or odds in '{line}'.")

    df_out = pd.DataFrame(rows, columns=LINE_COLUMNS)
    unknown_home = df_out["Home"].isna().sum()
    if unknown_home:
        problems.append(f"{unknown_home} row(s) don't say home or away; they default to Home. "
                        "Use '@OPP' for away games or fix the Home column.")
    df_out["Home"] = df_out["Home"].fillna(True).astype(bool)
    return df_out, problems


# ----------------------------------------------------------------------------- injuries
def load_injury_scraper(df_players: pd.DataFrame) -> Tuple[PreTipInjuryLineupScraper, str]:
    """Injury report from data/injuries/injury_report.json; ignored when missing or over 24h old."""
    scraper = PreTipInjuryLineupScraper(TeammateAvailabilityEngine(df_players), report_path=INJURY_REPORT_PATH)
    if not os.path.exists(INJURY_REPORT_PATH):
        return scraper, "No injury report file: no injury adjustments."
    age_h = (time.time() - os.path.getmtime(INJURY_REPORT_PATH)) / 3600.0
    if age_h > INJURY_REPORT_MAX_AGE_HOURS:
        scraper.team_injuries.clear()
        scraper.promoted_starters.clear()
        return scraper, f"Injury report is {age_h:.0f}h old, so it was ignored."
    n = sum(len(v) for v in scraper.team_injuries.values())
    return scraper, f"Injury report: {n} absence(s), updated {age_h:.1f}h ago."


# ----------------------------------------------------------------------------- pricing
def resolve_player(name_or_id: Any) -> Tuple[str, str]:
    """Returns (player_id, display name). Accepts a numeric ID or a name."""
    s = str(name_or_id).strip()
    if s.isdigit():
        return normalize_pid_str(s), get_player_name_by_id(s)
    pid_int, full = get_player_id_by_name(s)
    return normalize_pid_str(pid_int), full


def evaluate_single(
    bundle: Dict[str, Any],
    player_id: str,
    opponent: str,
    is_home: bool,
    line: float,
    over_odds: int,
    under_odds: int,
    bankroll: float,
    is_b2b: bool = False,
    spread: Optional[float] = None,
    player_team: Optional[str] = None,
    book: str = "DRAFTKINGS",
    minutes_override: Optional[float] = None,
    scraper: Optional[PreTipInjuryLineupScraper] = None,
    min_ev_threshold: float = 0.025,
    display_name: Optional[str] = None,
    dist_cache: Optional[Dict[Any, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Prices one prop. Returns (result, None) or (None, reason it could not be priced).

    dist_cache: pass the same dict across calls to reuse a player's points distribution when only the
    book, line or odds change (e.g. the same player at DraftKings and FanDuel).
    """
    pid = normalize_pid_str(player_id)
    if pid not in set(bundle["trained_player_ids"]):
        return None, "Not in the trained model (new player or too few games). Re-run train_model.py after logging a line for them."
    opp = str(opponent).strip().upper()
    if opp not in VALID_NBA_TEAMS and opp not in TEAM_ALIASES:
        return None, f"Unknown opponent '{opponent}'."
    team = str(player_team or "").strip().upper()
    team = team if team in VALID_NBA_TEAMS else None

    usage_mult, min_bonus = 1.0, 0.0
    if scraper is not None:
        usage_mult, min_bonus = scraper.compute_player_pretip_adjustments(pid, player_team=team)

    kwargs = dict(
        player_id=pid, opponent=resolve_team_abbrev(opp), is_home=int(bool(is_home)), is_b2b=int(bool(is_b2b)),
        vegas_spread=float(spread) if spread is not None and pd.notna(spread) else None,
        prop_line=float(line), over_odds=int(over_odds), under_odds=int(under_odds),
        model=bundle["model"], df_players=bundle["df_players"], df_teams=bundle["df_teams"],
        df_train=bundle["df_train"], scaler_params=bundle["scaler_params"],
        player_alphas=bundle["player_alphas"], minutes_model=bundle["minutes_model"],
        market_blend_weight=bundle["market_blend_weight"], bankroll=bankroll,
        usage_multiplier=usage_mult, teammate_min_bonus=min_bonus,
        player_team=team, book=str(book or "DEFAULT").upper(), min_ev_threshold=min_ev_threshold,
    )
    cache_key = (pid, kwargs["opponent"], kwargs["is_home"], kwargs["is_b2b"], kwargs["vegas_spread"], team,
                 round(usage_mult, 4), round(min_bonus, 4), float(minutes_override or 0.0),
                 kwargs["market_blend_weight"])
    try:
        hit = dist_cache.get(cache_key) if dist_cache is not None else None
        if hit is not None:
            base, dist = hit
            res = _price_quote_from_cached_dist(
                base_result=base, cached_dist=dist, book=kwargs["book"], prop_line=kwargs["prop_line"],
                over_odds=kwargs["over_odds"], under_odds=kwargs["under_odds"],
                market_blend_weight=kwargs["market_blend_weight"], min_ev_threshold=min_ev_threshold,
                bankroll=bankroll)
        else:
            res, state = evaluate_prop_deterministic(**kwargs)
            if "NO MODEL" in str(res.get("RECOMMENDED_ACTION", "")):
                return None, "Too few recent games to model."
            model_minutes = float(res["PROJ_MINUTES"])
            if minutes_override:
                # The minutes model takes an additive bonus, so shift it by the gap to the override.
                kwargs["teammate_min_bonus"] = min_bonus + (float(minutes_override) - model_minutes)
                res, state = evaluate_prop_deterministic(**kwargs)
            res["MODEL_MINUTES"] = round(model_minutes, 1)
            res["MINUTES_OVERRIDE"] = float(minutes_override) if minutes_override else None
            if dist_cache is not None and state.get("last_dist") is not None:
                dist_cache[cache_key] = (dict(res), state["last_dist"])
    except Exception as err:
        return None, f"Evaluation error: {err}"
    if display_name:
        res["PLAYER_NAME"] = display_name
    res["_DRIVERS"] = dict(res.get("_DRIVERS") or {})
    res["_DRIVERS"]["Shrinkage toward market"] = round(float(res["BLENDED_PROJ_MEAN"]) - float(res["RAW_MODEL_MEAN"]), 2)
    res["STAKE_PCT"] = round(100.0 * float(res["STAKE"]) / max(1e-9, bankroll), 2)
    return res, None


def evaluate_lines(
    bundle: Dict[str, Any],
    lines: pd.DataFrame,
    bankroll: float,
    scraper: Optional[PreTipInjuryLineupScraper] = None,
    min_ev_threshold: float = 0.025,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prices each row of the lines table. Returns (results, skipped rows with reasons)."""
    results, skipped = [], []
    dist_cache: Dict[Any, Any] = {}
    for _, row in lines.iterrows():
        name = str(row["Player"]).strip()
        given_id = str(row.get("ID") or "").strip()
        try:
            if given_id and given_id.lower() != "nan":
                pid, full_name = normalize_pid_str(given_id), name  # the lines file's own player_id wins
            else:
                pid, full_name = resolve_player(name)
        except ValueError as err:
            skipped.append({"Player": name, "Reason": str(err)})
            continue
        res, why = evaluate_single(
            bundle, pid, row["Opp"], bool(row["Home"]), row["Line"], row["Over"], row["Under"], bankroll,
            is_b2b=bool(row["B2B"]), spread=row.get("Spread"), player_team=row.get("Team"),
            book=row.get("Book") or "DEFAULT", scraper=scraper, min_ev_threshold=min_ev_threshold,
            display_name=full_name, dist_cache=dist_cache,
        )
        if res is None:
            skipped.append({"Player": full_name, "Reason": why})
        else:
            results.append(res)

    df = pd.DataFrame(results)
    if not df.empty:
        df = apply_portfolio_kelly_scaling(df, bankroll=bankroll)
        df["STAKE_PCT"] = (100.0 * df["STAKE"] / max(1e-9, bankroll)).round(2)
        df["_bet"] = df["RECOMMENDATION"].astype(str).str.startswith("BET")
        df = df.sort_values(["_bet", "CONSERVATIVE_EV", "BEST_EV"], ascending=False).drop(columns="_bet")
        df = df.reset_index(drop=True)
    return df, pd.DataFrame(skipped, columns=["Player", "Reason"])


def result_checks(res: Dict[str, Any], bundle: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(status, text) rows for the Checks card: PASS / FAIL / NOTE."""
    out = []
    gap = float(res["RAW_MODEL_MEDIAN"]) - float(res["PROP_LINE"])
    out.append(("PASS" if abs(gap) <= 6.0 else "FAIL",
                f"Raw model median (before market blend) within 6 pts of the line ({gap:+.1f})"))
    out.append(("PASS", "Player is in the trained set"))
    reason = str(res.get("PASS_REASON", ""))
    stale = reason.startswith("STALE_DATA")
    out.append(("FAIL" if stale else "PASS", f"Recent game data (last game {res.get('LAST_PLAYER_GAME', '?')})"))
    out.append(("NOTE", f"Market gets {float(res.get('EFFECTIVE_BLEND_WEIGHT', 0)):.0%} of the weight "
                        f"({bundle.get('calibration', {}).get('source', 'not calibrated')})"))
    if res.get("MINUTES_OVERRIDE"):
        out.append(("NOTE", f"Minutes override {res['MINUTES_OVERRIDE']:.1f} (model said {res['MODEL_MINUTES']:.1f})"))
    else:
        out.append(("NOTE", "Minutes override not set; using the model's minutes"))
    if reason.startswith("INSUFFICIENT_EV"):
        out.append(("NOTE", "EV is below your minimum, so no bet"))
    return out


def results_table(df: pd.DataFrame) -> pd.DataFrame:
    """The compact, human-readable view of evaluate_lines() output."""
    if df.empty:
        return df
    over = df["BEST_SIDE"] == "OVER"
    return pd.DataFrame({
        "Player": df["PLAYER_NAME"],
        "Game": df["IS_HOME"].map({1: "vs ", 0: "@ "}).fillna("") + df["OPPONENT"].astype(str),
        "Line": df["PROP_LINE"],
        "Proj": df["BLENDED_PROJ_MEAN"].round(1),
        "Mins": df["PROJ_MINUTES"].round(1),
        "Side": df["BEST_SIDE"],
        "Odds": df["OVER_ODDS"].where(over, df["UNDER_ODDS"]),
        "Win %": (df["BLENDED_PROB_OVER"].where(over, df["BLENDED_PROB_UNDER"]) * 100).round(1),
        "EV %": (df["BEST_EV"] * 100).round(2),
        "Stake %": df["STAKE_PCT"].round(2) if "STAKE_PCT" in df.columns else 0.0,
        "Call": df["RECOMMENDATION"],
    })


# ----------------------------------------------------------------------------- real logged lines (slate)
def slate_dates(log_path: str = LINES_LOG_PATH) -> List[str]:
    """Game dates that have pre-tip lines in lines_log.csv, newest first."""
    if not os.path.exists(log_path):
        return []
    log = pd.read_csv(log_path, usecols=["game_date", "snapshot_type"])
    log = log[log["snapshot_type"].astype(str).str.lower() == "pre_tip"]
    dates = pd.to_datetime(log["game_date"], format="mixed").dt.strftime("%Y-%m-%d").unique()
    return sorted(dates, reverse=True)


def load_slate(game_date: str, book: Optional[str] = None, log_path: str = LINES_LOG_PATH) -> pd.DataFrame:
    """Every pre-tip line logged for a date (all batches, not just the last one added)."""
    log = pd.read_csv(log_path)
    log = log[log["snapshot_type"].astype(str).str.lower() == "pre_tip"]
    log = log[pd.to_datetime(log["game_date"], format="mixed").dt.strftime("%Y-%m-%d") == game_date]
    if book:
        log = log[log["book"].astype(str).str.lower() == book.lower()]
    return log_rows_to_lines(log)


def log_rows_to_lines(log: pd.DataFrame) -> pd.DataFrame:
    """lines_log.csv-style rows (also what linelog.ingest_lines returns) -> the table evaluate_lines prices."""
    log = log.drop_duplicates(["player_id", "book"], keep="last")
    return pd.DataFrame({
        "Player": log["player_name"].astype(str),
        "Team": log["team"].fillna("").astype(str),
        "Opp": log["opponent"].astype(str),
        "Home": log["is_home"].fillna(1).astype(int).astype(bool),
        "B2B": log["is_b2b"].fillna(0).astype(int).astype(bool),
        "Spread": pd.to_numeric(log["vegas_spread"], errors="coerce"),
        "Line": log["line"].astype(float),
        "Over": log["over_odds"].astype(int),
        "Under": log["under_odds"].astype(int),
        "Book": log["book"].astype(str).str.upper(),
        "ID": pd.to_numeric(log["player_id"], errors="coerce").astype("Int64").astype(str).replace("<NA>", ""),
    }, columns=LINE_COLUMNS).reset_index(drop=True)


def seed_registry_from_log() -> int:
    """Adds every real (name, id) pair from lines_log.csv to the logger's player registry."""
    from . import linelog
    if not linelog.LOG.exists():
        return 0
    reg = linelog.ensure_player_registry()
    log = pd.read_csv(linelog.LOG, usecols=["player_name", "player_id", "team"])
    log["player_id"] = pd.to_numeric(log["player_id"], errors="coerce")
    log = log[log["player_id"].notna() & (log["player_id"] < 9_000_000)].drop_duplicates("player_id", keep="last")
    new = log[~log["player_id"].astype(int).isin(set(reg["player_id"].astype(int)))]
    if new.empty:
        return 0
    out = pd.concat([reg, new.assign(player_id=new["player_id"].astype(int))], ignore_index=True)
    out.drop_duplicates("player_id", keep="first").to_csv(linelog.REG, index=False)
    return len(new)


# ----------------------------------------------------------------------------- query history
def record_query(res: Dict[str, Any], game_date: str, path: str = HISTORY_PATH) -> None:
    row = {
        "TIMESTAMP": pd.Timestamp.now().isoformat(timespec="seconds"), "GAME_DATE": game_date,
        "PLAYER_ID": res["PLAYER_ID"], "PLAYER_NAME": res["PLAYER_NAME"], "OPPONENT": res["OPPONENT"],
        "PROP_LINE": res["PROP_LINE"], "BEST_SIDE": res["BEST_SIDE"], "BEST_EV": res["BEST_EV"],
        "RECOMMENDATION": res["RECOMMENDATION"],
    }
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def recent_queries(bundle: Dict[str, Any], n: int = 8, path: str = HISTORY_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    h = pd.read_csv(path).tail(n).iloc[::-1]
    played = _points_lookup(bundle)

    def result(r):
        pts = played.get((normalize_pid_str(r["PLAYER_ID"]), str(r["GAME_DATE"])))
        if not str(r["RECOMMENDATION"]).startswith("BET"):
            return "No bet"
        if pts is None:
            return "Pending"
        if pts == r["PROP_LINE"]:
            return "Push"
        won = pts > r["PROP_LINE"] if r["BEST_SIDE"] == "OVER" else pts < r["PROP_LINE"]
        return f"{'Hit' if won else 'Miss'} ({pts:.0f})"

    return pd.DataFrame({
        "Player": h["PLAYER_NAME"], "Date": h["GAME_DATE"], "Line": h["PROP_LINE"],
        "Pick": [s.title() if str(rec).startswith("BET") else "No bet" for s, rec in zip(h["BEST_SIDE"], h["RECOMMENDATION"])],
        "EV %": (h["BEST_EV"] * 100).round(1), "Result": h.apply(result, axis=1),
    })


# ----------------------------------------------------------------------------- tracker
def _points_lookup(bundle: Dict[str, Any]) -> Dict[Tuple[str, str], float]:
    logs = bundle["df_players"]
    dates = pd.to_datetime(logs["GAME_DATE"], format="mixed").dt.strftime("%Y-%m-%d")
    return {(normalize_pid_str(p), d): float(pts) for p, d, pts in zip(logs["PLAYER_ID"], dates, logs["PTS"])}


def log_bet(res: Dict[str, Any], side: str, stake: float, game_date: str,
            tracker_path: str = TRACKER_PATH) -> str:
    """
    Logs one bet on the side YOU chose (even when the model said pass), with your stake,
    under the real game date. Returns the tracker key.
    """
    rec = dict(res)
    rec["MODEL_RECOMMENDATION"] = res.get("RECOMMENDATION")
    rec["BEST_SIDE"] = side
    rec["BEST_EV"] = res["EV_OVER"] if side == "OVER" else res["EV_UNDER"]
    rec["RECOMMENDATION"] = f"BET {side}"
    rec["STAKE"] = round(float(stake), 2)
    rec["GAME_DATE"] = game_date
    rec["TIMESTAMP"] = pd.Timestamp.now().isoformat(timespec="seconds")
    clv_logger(rec, filepath=tracker_path)
    return build_bet_key(rec["PLAYER_ID"], game_date, rec.get("BOOK", "DEFAULT"), rec["PROP_LINE"])


def log_bets(df: pd.DataFrame, game_date: str, tracker_path: str = TRACKER_PATH) -> int:
    """Logs every row the model marked BET, at the model's stake."""
    n = 0
    for _, row in df.iterrows():
        if str(row.get("RECOMMENDATION", "")).startswith("BET"):
            log_bet(row.to_dict(), str(row["BEST_SIDE"]), float(row["STAKE"]), game_date, tracker_path)
            n += 1
    return n


def delete_bet(bet_key: str, tracker_path: str = TRACKER_PATH) -> bool:
    t = load_tracker(tracker_path)
    if t.empty or bet_key not in set(t["BET_KEY"]):
        return False
    t[t["BET_KEY"] != bet_key].to_csv(tracker_path, index=False)
    return True


def load_tracker(tracker_path: str = TRACKER_PATH) -> pd.DataFrame:
    return pd.read_csv(tracker_path) if os.path.exists(tracker_path) else pd.DataFrame()


def settle_tracker(bundle: Dict[str, Any], tracker_path: str = TRACKER_PATH) -> int:
    """Fills ACTUAL_PTS and REALIZED_PNL from the game logs in the bundle. Returns rows newly settled."""
    if not os.path.exists(tracker_path):
        return 0
    from .engines import run_postgame_clv_audit
    before = load_tracker(tracker_path)["ACTUAL_PTS"].notna().sum()
    with contextlib.redirect_stdout(io.StringIO()):
        after_df = run_postgame_clv_audit(tracker_filepath=tracker_path, actual_results=_points_lookup(bundle))
    return int(after_df["ACTUAL_PTS"].notna().sum() - before)


def tracker_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Performance over settled bets only."""
    if df.empty or "RECOMMENDATION" not in df.columns:
        return {"bets": 0, "settled": 0, "pending": 0, "staked": 0.0, "pnl": 0.0, "roi": 0.0, "win_rate": 0.0}
    bets = df[df["RECOMMENDATION"].astype(str).str.startswith("BET")]
    settled = bets[bets["ACTUAL_PTS"].notna()] if "ACTUAL_PTS" in bets.columns else bets.iloc[0:0]
    staked = float(settled["STAKE"].sum())
    pnl = float(settled["REALIZED_PNL"].fillna(0).sum()) if "REALIZED_PNL" in settled.columns else 0.0
    wins = float((settled["REALIZED_PNL"] > 0).sum()) if "REALIZED_PNL" in settled.columns else 0.0
    decided = float((settled["REALIZED_PNL"] != 0).sum()) if "REALIZED_PNL" in settled.columns else 0.0
    return {
        "bets": len(bets), "settled": len(settled), "pending": len(bets) - len(settled),
        "staked": staked, "pnl": pnl,
        "roi": (pnl / staked * 100.0) if staked > 0 else 0.0,
        "win_rate": (wins / decided * 100.0) if decided > 0 else 0.0,
    }
