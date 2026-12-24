"""Backtest of the injury-bump fixes on real logged pre-tip lines (read-only on project data)."""
import sys, os, io, contextlib, itertools, pickle, time
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from propev import config as cfg
from propev.pipeline import load_bundle
from propev.engines import TeammateAvailabilityEngine, PreTipInjuryLineupScraper, _price_quote_from_cached_dist
from propev.evaluate import evaluate_prop_deterministic
from propev.model import prepare_and_train
from propev.players import normalize_pid_str, normalize_pid_series
from propev.pricing import devig_market
from propev.calibration import SEASON_WARMUP_DAYS

OUT = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
b = load_bundle()
dp, dt_ = b["df_players"], b["df_teams"]
blend_w = float(b["market_blend_weight"])

lines = pd.read_csv("data/lines/lines_log.csv")
lines["player_id"] = pd.to_numeric(lines["player_id"], errors="coerce")
lines["game_date"] = pd.to_datetime(lines["game_date"], format="mixed").dt.normalize()
close = lines[lines.snapshot_type.astype(str).str.lower() == "close"].drop_duplicates(["player_id", "game_date", "book"], keep="last")
close_map = {(int(r.player_id), r.game_date, str(r.book).lower()): (float(r.line), int(r.over_odds), int(r.under_odds)) for r in close.itertuples() if pd.notna(r.player_id)}
pre = lines[lines.snapshot_type.astype(str).str.lower() == "pre_tip"]
pre = pre[pre.player_id.notna() & (pre.player_id < 9_000_000)].drop_duplicates(["player_id", "game_date", "book"], keep="last")
cutoff = pre.game_date.min() + pd.Timedelta(days=SEASON_WARMUP_DAYS)
pre = pre[pre.game_date >= cutoff].sort_values("game_date")
if LIMIT:
    pre = pre.head(LIMIT)

p_dates = pd.to_datetime(dp["GAME_DATE"], format="mixed").dt.normalize()
t_dates = pd.to_datetime(dt_["GAME_DATE"], format="mixed")
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    df_train, model, scaler, alphas, minutes_model = prepare_and_train(dp[p_dates < cutoff].copy(), dt_[t_dates < cutoff].copy())
print(f"trained cutoff model ({cutoff.date()}) in {time.time()-t0:.0f}s; {len(pre)} lines", flush=True)

dpp = dp.copy(); dpp["PID"] = normalize_pid_series(dpp["PLAYER_ID"]); dpp["D"] = p_dates
played = {(p, d): float(x) for p, d, x in zip(dpp.PID, dpp.D, dpp.PTS)}
team_games = {t: np.sort(g.D.unique()) for t, g in dpp.groupby("TEAM_ABBREVIATION")}
on_team = {(t, d): set(g.PID) for (t, d), g in dpp.groupby(["TEAM_ABBREVIATION", "D"])}

def absences(team, d):
    """Tracked teammates who played for `team` in its last 10 games before d but not on d.
    late = he played the team's previous game (new absence); else it existed before -> known."""
    dates = team_games.get(team)
    if dates is None or d not in set(dates):
        return []
    prev = dates[dates < np.datetime64(d)][-10:]
    if len(prev) == 0:
        return []
    recent = set().union(*[on_team.get((team, pd.Timestamp(x)), set()) for x in prev])
    today = on_team.get((team, d), set())
    last = on_team.get((team, pd.Timestamp(prev[-1])), set())
    return [(p, p in last) for p in recent - today]

cfg.INJURY_PRE_LINE_SCALE = float(os.environ.get("PRE_SCALE", cfg.INJURY_PRE_LINE_SCALE)); print("pre-line scale", cfg.INJURY_PRE_LINE_SCALE, flush=True)
eng = TeammateAvailabilityEngine(dp)
sc = PreTipInjuryLineupScraper(eng, report_path="__none__")

def adj(pid, team, d, f_timing, f_permin):
    cfg.INJURY_FIX_TIMING, cfg.INJURY_FIX_PER_MINUTE = f_timing, f_permin
    ab = absences(team, d)
    if not ab:
        return 1.0, 0.0, 0
    sc.load_report({team: [{"player_id": p, "status": "OUT"} for p, late in ab if p != pid]})
    u, m = sc.compute_player_pretip_adjustments(pid, player_team=team, as_of_date=d)
    return float(u), float(m), len(ab)

rows = []
t0 = time.time()
for i, q in enumerate(pre.itertuples()):
    pid = normalize_pid_str(int(q.player_id)); d = q.game_date
    actual = played.get((pid, d))
    if actual is None or actual == float(q.line):
        continue
    team = str(q.team).strip().upper() if pd.notna(q.team) else None
    if not team:
        continue
    variants = {"nobump": (1.0, 0.0)}
    for ft, fm in itertools.product([False, True], repeat=2):
        u, m, n_ab = adj(pid, team, d, ft, fm)
        variants[(ft, fm)] = (u, m)
    cfg.INJURY_FIX_TIMING = cfg.INJURY_FIX_PER_MINUTE = False
    dists = {}
    try:
        for key, (u, m) in variants.items():
            ck = (round(u, 5), round(m, 5))
            if ck not in dists:
                with contextlib.redirect_stdout(io.StringIO()):
                    res, state = evaluate_prop_deterministic(
                        player_id=pid, opponent=str(q.opponent), is_home=int(q.is_home),
                        is_b2b=int(q.is_b2b or 0) if pd.notna(q.is_b2b) else 0,
                        vegas_spread=None if pd.isna(q.vegas_spread) else float(q.vegas_spread),
                        prop_line=float(q.line), over_odds=int(q.over_odds), under_odds=int(q.under_odds),
                        model=model, df_players=dp, df_teams=dt_, df_train=df_train,
                        scaler_params=scaler, player_alphas=alphas, minutes_model=minutes_model,
                        market_blend_weight=blend_w, reference_date=str(d.date()), player_team=team,
                        strict_staleness_gate=False, usage_multiplier=u, teammate_min_bonus=m)
                if state.get("last_dist") is None:
                    raise RuntimeError("no dist")
                dists[ck] = (res, state["last_dist"])
    except Exception as e:
        continue
    rec = {"pid": pid, "name": q.player_name, "team": team, "date": d, "line": float(q.line), "over": int(q.over_odds),
           "under": int(q.under_odds), "book": str(q.book).lower(), "actual": actual, "n_absent": n_ab,
           "close": close_map.get((int(q.player_id), d, str(q.book).lower()))}
    for key, (u, m) in variants.items():
        res, dist = dists[(round(u, 5), round(m, 5))]
        for fb in (False, True):
            cfg.INJURY_FIX_BLEND = fb
            pr = _price_quote_from_cached_dist(base_result=res, cached_dist=dist, book="BT", prop_line=float(q.line),
                                               over_odds=int(q.over_odds), under_odds=int(q.under_odds),
                                               market_blend_weight=blend_w, strict_staleness_gate=False, bankroll=1000.0)
            rec[(key, fb)] = {k: pr[k] for k in ("BLENDED_PROB_OVER", "BLENDED_PROB_UNDER", "BLENDED_PROJ_MEAN", "EV_OVER", "EV_UNDER",
                                                 "BEST_SIDE", "RECOMMENDATION", "STAKE", "MKT_PROB_OVER")}
            rec[(key, fb)]["usage"], rec[(key, fb)]["bonus"] = u, m
    cfg.INJURY_FIX_BLEND = False
    rows.append(rec)
    if (i + 1) % 50 == 0:
        print(f"{i+1}/{len(pre)} lines, {len(rows)} scored, {time.time()-t0:.0f}s", flush=True)
pickle.dump({"rows": rows, "cutoff": str(cutoff.date()), "blend_w": blend_w}, open(OUT, "wb"))
print(f"done: {len(rows)} scored lines in {time.time()-t0:.0f}s", flush=True)
