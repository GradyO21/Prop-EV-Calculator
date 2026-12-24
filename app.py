"""
PropEV — NBA points prop website.

    venv\\Scripts\\python.exe -m streamlit run app.py

Pages: Evaluate (one prop), Slate (your real logged lines), Add lines (screenshot / paste logger),
Bet tracker. Reads the model saved by train_model.py; never downloads data or retrains on a page view.
"""
import contextlib
import datetime as dt
import io
import os

import pandas as pd
import streamlit as st

from propev import linelog
from propev.config import INJURY_REPORT_PATH, VALID_NBA_TEAMS
from propev.pipeline import BUNDLE_PATH, load_bundle
from propev.service import (
    HISTORY_PATH, LINES_LOG_PATH, TRACKER_PATH, delete_bet, evaluate_lines, evaluate_single,
    load_injury_scraper, load_slate, log_rows_to_lines, load_tracker, log_bet, log_bets, record_query, recent_queries,
    result_checks, results_table, seed_registry_from_log, settle_tracker, slate_dates, tracker_summary,
)
import webui as ui

st.set_page_config(page_title="PropEV", page_icon="🏀", layout="wide")
ui.inject_css()

BOOKS = ["draftkings", "fanduel", "betmgm", "caesars", "pinnacle"]
TEAMS = sorted(VALID_NBA_TEAMS)


# ------------------------------------------------------------------ cached resources
def _mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


@st.cache_resource(show_spinner="Loading model…")
def get_bundle(mtime_key: float):
    return load_bundle()


@st.cache_resource(show_spinner=False)
def get_scraper(bundle_key: float, injury_key: float, hour_key: int):
    return load_injury_scraper(get_bundle(bundle_key)["df_players"])


@st.cache_data(show_spinner=False)
def get_player_options(bundle_key: float) -> pd.DataFrame:
    """Trained players with display names and current team, for the player picker."""
    b = get_bundle(bundle_key)
    names = {}
    reg = linelog.ensure_player_registry()
    names.update({str(int(p)): n for p, n in zip(reg["player_id"], reg["player_name"])})
    if os.path.exists(LINES_LOG_PATH):
        log = pd.read_csv(LINES_LOG_PATH, usecols=["player_id", "player_name"]).dropna()
        names.update({str(int(p)): n for p, n in zip(log["player_id"], log["player_name"]) if p < 9_000_000})
    from propev.players import get_player_name_by_id
    logs = b["df_players"].copy()
    logs["_d"] = pd.to_datetime(logs["GAME_DATE"], format="mixed")
    team = logs.sort_values("_d").groupby(logs["PLAYER_ID"].astype(str))["TEAM_ABBREVIATION"].last()
    rows = []
    for pid in b["trained_player_ids"]:
        name = names.get(pid) or get_player_name_by_id(pid)
        rows.append({"id": pid, "name": name, "team": team.get(pid, "")})
    df = pd.DataFrame(rows).sort_values("name").reset_index(drop=True)
    df["label"] = df["name"] + " (" + df["team"] + ")"
    return df


@st.cache_data(show_spinner=False)
def get_tracker(mtime_key: float) -> pd.DataFrame:
    return load_tracker()


bundle_key = _mtime(BUNDLE_PATH)
try:
    bundle = get_bundle(bundle_key) if bundle_key else None
except RuntimeError as err:  # bundle from an older code version
    bundle, bundle_error = None, str(err)
else:
    bundle_error = "No trained model yet."

# ------------------------------------------------------------------ sidebar: model + settings
with st.sidebar:
    st.markdown("### PropEV")
    if bundle is None:
        st.error(f"{bundle_error} Run:\n\n`venv\\Scripts\\python.exe train_model.py`")
    else:
        trained_at = pd.Timestamp(bundle["trained_at"])
        cal = bundle.get("calibration", {})
        st.markdown(
            f'<div class="pev-note">Model updated <b>{trained_at:%b %d %H:%M}</b><br>'
            f'Games through <b>{bundle["latest_game_date"]}</b><br>'
            f'{len(bundle["trained_player_ids"])} players<br>'
            f'Market weight <b>{bundle["market_blend_weight"]:.2f}</b> — {ui.esc(cal.get("source", "not calibrated"))}</div>',
            unsafe_allow_html=True)
        if pd.Timestamp.now() - trained_at > pd.Timedelta(hours=30):
            st.warning("Model is over a day old. Re-run `train_model.py`.")
        scraper, injury_msg = get_scraper(bundle_key, _mtime(INJURY_REPORT_PATH), dt.datetime.now().hour)
        st.caption(injury_msg)
    st.divider()
    st.number_input("Bankroll ($)", min_value=10.0, value=1000.0, step=50.0, key="bankroll")
    st.slider("Minimum EV to bet (%)", 0.0, 10.0, 2.5, 0.5, key="min_ev_pct")

BANKROLL = float(st.session_state["bankroll"])
MIN_EV = float(st.session_state["min_ev_pct"]) / 100.0


def need_model() -> bool:
    if bundle is None:
        st.info("Train the model first: `venv\\Scripts\\python.exe train_model.py`")
        return False
    return True


# ------------------------------------------------------------------ shared: log-a-bet popover
def log_bet_popover(res: dict, game_date: str, key: str) -> None:
    with st.popover("Log this bet", type="primary"):
        with st.form(f"log_{key}", border=False):
            default_side = 0 if res["BEST_SIDE"] == "OVER" else 1
            side = st.radio("Side", ["OVER", "UNDER"], index=default_side, horizontal=True)
            default_stake = float(res["STAKE"]) if res["STAKE"] > 0 else round(BANKROLL * 0.01, 2)
            stake = st.number_input("Stake ($)", min_value=0.0, value=default_stake, step=1.0)
            if not str(res["RECOMMENDATION"]).startswith("BET"):
                st.caption("The model says no bet here. You can still log it.")
            if st.form_submit_button("Save to tracker", type="primary"):
                bet_key = log_bet(res, side, stake, game_date)
                st.toast(f"Logged {res['PLAYER_NAME']} {side.title()} {res['PROP_LINE']:g} (${stake:,.2f})")
                st.session_state["last_logged"] = bet_key


# ------------------------------------------------------------------ page: evaluate one prop
def page_evaluate():
    if not need_model():
        return
    if st.session_state.get("eval"):
        res, game_date = st.session_state["eval"]
        ui.result_view(res, bundle, result_checks(res, bundle), game_date, BANKROLL)
        b1, b2, _ = st.columns([1, 1, 4])
        with b1:
            log_bet_popover(res, game_date, "eval")
        if b2.button("Run another query"):
            st.session_state["eval"] = None
            st.rerun()
        ui.footer()
        return

    ui.page_header("Evaluate a player points prop",
                   "Enter the line and odds from your sportsbook. You get a projection, fair probabilities, "
                   "expected value, and a suggested stake.")
    players = get_player_options(bundle_key)
    left, right = st.columns([2, 1])
    with left:
        with st.form("query"):
            st.markdown("**New query**")
            label = st.selectbox("Player", players["label"], index=None, placeholder="Start typing a name")
            c1, c2, c3 = st.columns([2, 1, 2])
            opp = c1.selectbox("Opponent", TEAMS, index=None, placeholder="Team")
            where = c2.radio("Venue", ["Home", "Away"], horizontal=False, label_visibility="hidden")
            game_date = c3.date_input("Game date", value=dt.date.today())
            c1, c2 = st.columns(2)
            line = c1.number_input("Points line", min_value=0.5, max_value=80.0, value=None, step=1.0, format="%.1f")
            book = c2.selectbox("Sportsbook", BOOKS)
            c1, c2 = st.columns(2)
            over = c1.number_input("Over odds", value=-110, step=1)
            under = c2.number_input("Under odds", value=-110, step=1)
            c1, c2, c3 = st.columns([2, 2, 1])
            minutes = c1.number_input("Projected minutes (optional)", min_value=0.0, max_value=48.0, value=None,
                                      step=0.5, placeholder="Leave blank to use the model")
            spread = c2.number_input("Team spread (optional)", value=None, step=0.5, placeholder="e.g. -6.5")
            b2b = c3.checkbox("Back-to-back")
            run = st.form_submit_button("Run query", type="primary")
        if run:
            problems = [m for m, bad in [("Pick a player.", label is None), ("Pick an opponent.", opp is None),
                                         ("Enter the points line.", line is None),
                                         ("Odds must be ≤ -100 or ≥ +100.", abs(over) < 100 or abs(under) < 100)] if bad]
            if problems:
                st.error(" ".join(problems))
            else:
                p = players[players["label"] == label].iloc[0]
                with st.spinner("Pricing…"):
                    res, why = evaluate_single(
                        bundle, p["id"], opp, where == "Home", line, int(over), int(under), BANKROLL,
                        is_b2b=b2b, spread=spread, player_team=p["team"], book=book,
                        minutes_override=minutes, scraper=scraper, min_ev_threshold=MIN_EV, display_name=p["name"])
                if res is None:
                    st.error(why)
                else:
                    record_query(res, str(game_date))
                    st.session_state["eval"] = (res, str(game_date))
                    st.rerun()
    with right:
        cal = bundle.get("calibration", {})
        ui.card("Model", (
            f'<div class="pev-note">Updated {pd.Timestamp(bundle["trained_at"]):%b %d %H:%M} · games through '
            f'{bundle["latest_game_date"]}.<br><br>Covers {len(bundle["trained_player_ids"])} trained players. '
            f'The market gets <b>{bundle["market_blend_weight"]:.0%}</b> of the weight, set from '
            f'{ui.esc(cal.get("n_lines", 0))} of your real logged lines.</div>'))
    hist = recent_queries(bundle)
    if not hist.empty:
        with st.container(border=True):
            st.markdown("**Recent queries**")
            st.dataframe(hist, hide_index=True, width="stretch")
    ui.footer()


# ------------------------------------------------------------------ page: slate of real logged lines
def page_slate():
    if not need_model():
        return
    ui.page_header("Run the model on real lines",
                   "Prices every pre-tip line you logged for a date (all batches), using the saved model.")
    dates = slate_dates()
    if not dates:
        st.info("No logged lines yet. Add some on the Add lines page.")
        return
    c1, c2, c3 = st.columns([2, 2, 2])
    game_date = c1.selectbox("Game date", dates)
    lines = load_slate(game_date)
    books = ["All books"] + sorted(lines["Book"].unique())
    book = c2.selectbox("Book", books)
    if book != "All books":
        lines = lines[lines["Book"] == book]
    c3.write("")
    c3.write("")
    run = c3.button(f"Run model on {len(lines)} lines", type="primary", disabled=lines.empty)
    if game_date < str(dt.date.today()):
        st.caption("This date has passed: the model has already seen these games, so treat results as a replay, "
                   "not a prediction.")

    key = f"{game_date}|{book}|{BANKROLL}|{MIN_EV}|{bundle_key}"
    if run:
        with st.spinner(f"Pricing {len(lines)} lines…"):
            results, skipped = evaluate_lines(bundle, lines, BANKROLL, scraper, min_ev_threshold=MIN_EV)
        st.session_state["slate"] = (key, game_date, results, skipped)

    state = st.session_state.get("slate")
    if not state or state[0] != key:
        with st.expander(f"Preview the {len(lines)} logged lines"):
            st.dataframe(lines.drop(columns=["ID"]), hide_index=True, width="stretch")
        return
    _, game_date, results, skipped = state
    show_priced(results, skipped, game_date, "slate")
    ui.footer()


def show_priced(results: pd.DataFrame, skipped: pd.DataFrame, game_date: str, key: str) -> None:
    """Metrics, clickable results table, row breakdown and log buttons for a batch of priced lines."""
    is_past = game_date < str(dt.date.today())
    if results.empty:
        st.error("None of the lines could be priced. See the skipped list.")
    else:
        bets = results[results["RECOMMENDATION"].str.startswith("BET")]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lines priced", len(results))
        m2.metric("Model bets", len(bets))
        m3.metric("Total stake", f"${bets['STAKE'].sum():,.2f}")
        m4.metric("Skipped", len(skipped))

        table = results_table(results)

        def _row_style(row):
            return ["background-color: rgba(74, 222, 128, 0.14)" if str(row["Call"]).startswith("BET") else ""] * len(row)

        st.caption("Click a row for the full breakdown.")
        event = st.dataframe(
            table.style.apply(_row_style, axis=1).format(
                {"Line": "{:.1f}", "Proj": "{:.1f}", "Mins": "{:.1f}", "Win %": "{:.1f}", "EV %": "{:+.2f}",
                 "Stake %": "{:.2f}"}),
            hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key=f"{key}_table")
        if not is_past and len(bets) and st.button(f"Log all {len(bets)} model bets", key=f"{key}_logall"):
            n = log_bets(results, game_date)
            st.toast(f"Logged {n} bet(s).")

        rows = event.selection.rows if event and event.selection else []
        if rows:
            res = results.iloc[rows[0]].to_dict()
            res["_DRIVERS"] = dict(res.get("_DRIVERS") or {})
            res["_DRIVERS"]["Shrinkage toward market"] = round(res["BLENDED_PROJ_MEAN"] - res["RAW_MODEL_MEAN"], 2)
            st.divider()
            ui.result_view(res, bundle, result_checks(res, bundle), game_date, BANKROLL)
            log_bet_popover(res, game_date, f"{key}_{rows[0]}")
    if not skipped.empty:
        with st.expander(f"Skipped {len(skipped)} line(s)"):
            st.dataframe(skipped, hide_index=True, width="stretch")


# ------------------------------------------------------------------ page: add lines (logger)
def page_add_lines():
    ui.page_header("Add lines",
                   "Upload sportsbook screenshots or a CSV, or paste lines. Saved lines are priced right away, "
                   "go to data/lines/lines_log.csv, and show up on the Slate page.")
    gem_key, oai_key = linelog._load_env_or_cached_api_key(None)
    c1, c2, c3, c4 = st.columns(4)
    game_date = c1.date_input("Game date", value=dt.date.today(), key="add_date")
    book = c2.selectbox("Sportsbook", BOOKS, key="add_book")
    snap = c3.selectbox("Snapshot", ["pre_tip", "close"], key="add_snap",
                        help="pre_tip = lines you bet into; close = closing lines (also updates bets in the tracker)")
    default_opp = c4.selectbox("Default opponent", [""] + TEAMS, key="add_opp",
                               help="Used when the screenshot doesn't show the opponent")

    with st.container(border=True):
        st.markdown("**1. Screenshot (optional)**")
        shots = st.file_uploader("Sportsbook screenshots", type=["png", "jpg", "jpeg", "webp"],
                                 accept_multiple_files=True, label_visibility="collapsed")
        key_note = ("A vision API key was found (environment, .env or saved key)." if (gem_key or oai_key)
                    else "No vision API key found. Paste a Google AI Studio key below, or paste lines by hand.")
        st.caption(key_note)
        api_key = st.text_input("Vision API key (optional)", type="password",
                                help="Gemini or OpenAI key. Like the notebook, an entered key is saved to "
                                     "data/lines/.vision_api_key for next time.")
        if st.button("Extract lines from screenshots", disabled=not shots):
            linelog.SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
            paths = []
            for f in shots:
                p = linelog.SCREENSHOTS_DIR / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{f.name}"
                p.write_bytes(f.getvalue())
                paths.append(p)
            buf = io.StringIO()
            with st.spinner("Reading screenshots…"), contextlib.redirect_stdout(buf):
                rows = linelog.extract_lines_from_screenshot(paths, api_key=api_key.strip() or None,
                                                             default_opponent=default_opp)
            if rows:
                st.session_state["add_text"] = linelog.rows_to_csv_text(rows)
                st.success(f"Extracted {len(rows)} line(s). Check them below, then save.")
            else:
                st.error("Couldn't read lines from the screenshot(s). " + buf.getvalue().strip()[-300:])

    with st.container(border=True):
        st.markdown("**2. Check and save**")
        csv_file = st.file_uploader("Or upload a CSV / text file of lines", type=["csv", "txt"], key="add_csv")
        if csv_file is not None and st.session_state.get("add_csv_id") != csv_file.file_id:
            # Load the file into the box once per upload, so it can still be checked and edited before saving.
            st.session_state["add_csv_id"] = csv_file.file_id
            st.session_state["add_text"] = csv_file.getvalue().decode("utf-8-sig", errors="replace")
        st.text_area("Lines", key="add_text", height=200,
                     placeholder="Shai Gilgeous-Alexander,OKC,DEN,31.5,-115,-105\nJalen Brunson,NYK,@BOS,26.5,-110,-110",
                     help="Player,TEAM,OPP,LINE,OVER,UNDER — write the opponent as @BOS for away games.")
        auto_price = st.checkbox("Run the EV calculation on the saved lines", value=True, key="add_autoprice",
                                 disabled=bundle is None)
        if st.button("Save lines", type="primary"):
            st.session_state.pop("added", None)
            rows = linelog.parse_raw_lines_text(st.session_state.get("add_text", ""))
            if not rows:
                st.error("Couldn't read any lines. Use Player,TEAM,OPP,LINE,OVER,UNDER.")
            else:
                for r in rows:
                    if not r.get("opponent") and default_opp:
                        r["opponent"] = default_opp
                missing_opp = [r["player_name"] for r in rows if not r.get("opponent")]
                if missing_opp:
                    st.error(f"No opponent for: {', '.join(missing_opp)}. Add it or set a default opponent.")
                else:
                    buf = io.StringIO()
                    try:
                        seed_registry_from_log()
                        with contextlib.redirect_stdout(buf):
                            saved = linelog.ingest_lines(game_date=str(game_date), book=book, snapshot_type=snap,
                                                         rows_override=rows)
                        placeholders = saved[saved["player_id"] >= 9_000_000]["player_name"].tolist()
                        added = {
                            "msg": f"Saved {len(saved)} {snap.replace('_', '-')} line(s) for {game_date}. "
                                   + buf.getvalue().strip().splitlines()[-1],
                            "warn": ("Not recognised as NBA players (saved with placeholder IDs, can't be priced): "
                                     + ", ".join(placeholders)) if placeholders else "",
                            "game_date": str(game_date), "snap": snap, "results": None,
                        }
                        st.session_state.pop("slate", None)
                        if auto_price and bundle is not None:
                            to_price = log_rows_to_lines(saved[saved["player_id"] < 9_000_000])
                            with st.spinner(f"Pricing {len(to_price)} line(s)…"):
                                results, skipped = evaluate_lines(bundle, to_price, BANKROLL, scraper,
                                                                  min_ev_threshold=MIN_EV)
                            added["results"], added["skipped"] = results, skipped
                        st.session_state["added"] = added
                    except Exception as err:
                        st.error(f"Not saved: {err}")

    added = st.session_state.get("added")
    if added:
        st.success(added["msg"])
        if added["warn"]:
            st.warning(added["warn"])
        if added["results"] is not None:
            with st.container(border=True):
                st.markdown(f"**EV for the lines you just saved** ({added['game_date']}"
                            + (", closing odds" if added["snap"] == "close" else "") + ")")
                show_priced(added["results"], added["skipped"], added["game_date"], "added")

    if os.path.exists(LINES_LOG_PATH):
        existing = load_slate(str(game_date)) if str(game_date) in slate_dates() else pd.DataFrame()
        st.caption(f"{len(existing)} pre-tip line(s) logged for {game_date}.")
        if not existing.empty:
            with st.expander("Show them"):
                st.dataframe(existing.drop(columns=["ID"]), hide_index=True, width="stretch")
    ui.footer()


# ------------------------------------------------------------------ page: bet tracker
@st.fragment
def tracker_body():
    tracker = get_tracker(_mtime(TRACKER_PATH))
    s = tracker_summary(tracker)
    m = st.columns(5)
    m[0].metric("Bets", s["bets"])
    m[1].metric("Pending", s["pending"])
    m[2].metric("Settled", s["settled"])
    m[3].metric("Profit", f"${s['pnl']:+,.2f}")
    m[4].metric("ROI (settled)", f"{s['roi']:+.1f}%")
    if tracker.empty:
        st.caption("No bets logged yet. Use “Log this bet” on a result.")
        return
    c1, c2 = st.columns([3, 1])
    view = c1.radio("Show", ["All", "Pending", "Settled"], horizontal=True, label_visibility="collapsed")
    if c2.button("Settle finished games", disabled=bundle is None,
                 help="Fills in points scored from the model's latest game logs."):
        n = settle_tracker(bundle)
        st.toast(f"Settled {n} bet(s)." if n else "Nothing new to settle — re-train to pull the latest games.")
        st.rerun(scope="fragment")
    t = tracker.copy()
    if view == "Pending":
        t = t[t["ACTUAL_PTS"].isna()]
    elif view == "Settled":
        t = t[t["ACTUAL_PTS"].notna()]
    t = t.sort_values(["GAME_DATE", "TIMESTAMP"], ascending=False)
    show = pd.DataFrame({
        "Date": t["GAME_DATE"], "Player": t["PLAYER_NAME"], "Opp": t.get("OPPONENT"), "Book": t.get("BOOK"),
        "Line": t["PROP_LINE"], "Side": t["BEST_SIDE"],
        "Odds": t["OVER_ODDS"].where(t["BEST_SIDE"] == "OVER", t["UNDER_ODDS"]),
        "EV %": (pd.to_numeric(t["BEST_EV"], errors="coerce") * 100).round(1), "Stake": t["STAKE"],
        "Pts": t.get("ACTUAL_PTS"), "P/L": pd.to_numeric(t.get("REALIZED_PNL"), errors="coerce").round(2).where(t["ACTUAL_PTS"].notna()),
        "Model said": t.get("MODEL_RECOMMENDATION", pd.Series(index=t.index, dtype=str)).fillna("BET"),
    })
    st.dataframe(show, hide_index=True, width="stretch")
    with st.expander("Remove a bet"):
        choice = st.selectbox("Bet", t["BET_KEY"], format_func=lambda k: " · ".join(
            str(x) for x in t.loc[t["BET_KEY"] == k, ["GAME_DATE", "PLAYER_NAME", "BEST_SIDE", "PROP_LINE"]].iloc[0]))
        if st.button("Remove", disabled=choice is None):
            delete_bet(choice)
            st.rerun(scope="fragment")


def page_tracker():
    ui.page_header("Bet tracker", "Every bet you log, settled from the game logs after each nightly retrain.")
    tracker_body()
    ui.footer()


pages = [
    st.Page(page_evaluate, title="Evaluate", icon=":material/calculate:", default=True, url_path="evaluate"),
    st.Page(page_slate, title="Slate", icon=":material/table_view:", url_path="slate"),
    st.Page(page_add_lines, title="Add lines", icon=":material/add_photo_alternate:", url_path="add-lines"),
    st.Page(page_tracker, title="Bet tracker", icon=":material/receipt_long:", url_path="tracker"),
]
st.navigation(pages, position="top").run()
