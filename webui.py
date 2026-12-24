"""Shared look and components for the PropEV site (styling follows 'Prop EV Calculator.pdf')."""
import html
from typing import Any, Dict, List, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

GREEN = "#4ade80"
RED = "#f87171"
AMBER = "#fbbf24"
MUTED = "#8b949e"

CSS = """
<style>
:root { --card:#161b22; --border:#262c36; --muted:#8b949e; --green:#4ade80; --red:#f87171; --amber:#fbbf24;
        --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Consolas, monospace; }
html, body, [class*="css"] { font-family: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; }
.block-container { max-width: 1100px; padding-top: 2.2rem; }
h1, h2, h3 { letter-spacing: -0.01em; }
.pev-eyebrow { color: var(--muted); font-size: .82rem; margin-bottom: .2rem; }
.pev-title { font-size: 2rem; font-weight: 700; margin: 0 0 .15rem 0; }
.pev-sub { color: var(--muted); font-size: .95rem; }
.pev-meta { color: var(--muted); font-family: var(--mono); font-size: .78rem; text-align: right; padding-top: 2.6rem; }
.pev-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.1rem 1.25rem; margin-bottom: 1rem; }
.pev-card h4 { font-size: 1rem; font-weight: 600; margin: 0 0 .2rem 0; }
.pev-card .pev-cap { color: var(--muted); font-size: .82rem; margin-bottom: .6rem; }
.pev-hero { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.pev-label { color: var(--muted); font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; }
.pev-big { font-size: 2.4rem; font-weight: 700; line-height: 1.15; margin: .25rem 0; }
.pev-bignum { font-family: var(--mono); font-size: 2.1rem; line-height: 1.2; margin: .3rem 0; }
.pev-note { color: var(--muted); font-size: .8rem; }
.pev-tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1rem; }
.pev-tile { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: .8rem 1rem; }
.pev-tile .v { font-family: var(--mono); font-size: 1.45rem; margin-top: .2rem; }
.pev-green { color: var(--green); } .pev-red { color: var(--red); } .pev-amber { color: var(--amber); } .pev-muted { color: var(--muted); }
table.pev { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: .86rem; }
table.pev th { color: var(--muted); font-weight: 400; text-align: right; padding: .45rem .3rem; border-bottom: 1px solid var(--border); }
table.pev td { text-align: right; padding: .55rem .3rem; border-bottom: 1px solid var(--border); }
table.pev th:first-child, table.pev td:first-child { text-align: left; }
.pev-row { display: flex; justify-content: space-between; padding: .55rem 0; border-bottom: 1px solid var(--border); }
.pev-row:last-child { border-bottom: none; }
.pev-row .k { color: #c9d1d9; } .pev-row .val { font-family: var(--mono); }
.pev-check { padding: .5rem 0; border-bottom: 1px solid var(--border); font-size: .92rem; }
.pev-check:last-child { border-bottom: none; }
.pev-check b { font-family: var(--mono); font-weight: 500; margin-right: .45rem; }
.pev-foot { color: var(--muted); font-size: .78rem; border-top: 1px solid var(--border); padding-top: .8rem; margin-top: 1.5rem; }
div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card); border: 1px solid var(--border) !important; border-radius: 10px; }
input, textarea { font-family: var(--mono) !important; }
@media (max-width: 800px) { .pev-hero, .pev-tiles { grid-template-columns: 1fr 1fr; } }
</style>
"""

DISCLAIMER = ("For information only, not betting advice. Model outputs are estimates and past results do not "
              "guarantee future ones. Must be of legal betting age. If gambling stops being fun, call a local "
              "support line.")


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x: Any) -> str:
    return html.escape(str(x))


def fmt_odds(o: Any) -> str:
    o = int(o)
    return f"+{o}" if o > 0 else str(o)


def fmt_pct(x: float, signed: bool = True, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"


def footer() -> None:
    st.markdown(f'<div class="pev-foot">{esc(DISCLAIMER)}</div>', unsafe_allow_html=True)


def card(title: str, body_html: str, caption: str = "") -> None:
    cap = f'<div class="pev-cap">{esc(caption)}</div>' if caption else ""
    st.markdown(f'<div class="pev-card"><h4>{esc(title)}</h4>{cap}{body_html}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="pev-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="pev-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)
    st.write("")


def distribution_chart(res: Dict[str, Any]) -> alt.Chart:
    pmf = np.asarray(res.get("_PMF", []), dtype=float)
    line = float(res["PROP_LINE"])
    mean = float(res["BLENDED_PROJ_MEAN"])
    lo = int(max(0, np.searchsorted(np.cumsum(pmf), 0.003)))
    df = pd.DataFrame({"pts": np.arange(len(pmf)), "p": pmf}).iloc[lo:]
    df["over"] = df["pts"] > line
    x = alt.X("pts:Q", title=None, axis=alt.Axis(grid=False, labelColor=MUTED, tickColor="#262c36",
                                                domainColor="#262c36", labelFontSize=10))
    y = alt.Y("p:Q", title=None, axis=None)
    base = alt.Chart(df).encode(x=x, y=y)
    curve = base.mark_line(color="#e6edf3", strokeWidth=1.6, interpolate="monotone")
    shade = base.transform_filter(alt.datum.over).mark_area(color=GREEN, opacity=0.28, interpolate="monotone")
    rules = pd.DataFrame({"x": [line, mean], "label": [f"Line {line:g}", f"Model {mean:.1f}"],
                          "color": ["#e6edf3", GREEN], "y": [float(df["p"].max()), float(df["p"].max()) * 0.12]})
    rule = alt.Chart(rules).mark_rule(strokeDash=[3, 3]).encode(
        x="x:Q", color=alt.Color("color:N", scale=None, legend=None))
    text = alt.Chart(rules).mark_text(align="left", dx=4, fontSize=11).encode(
        x="x:Q", y="y:Q", text="label:N", color=alt.Color("color:N", scale=None, legend=None))
    return alt.layer(shade, curve, rule, text).properties(height=190)


def result_view(res: Dict[str, Any], bundle: Dict[str, Any], checks: List[Tuple[str, str]],
                game_date: str, bankroll: float) -> None:
    """The single-prop result page from the PDF."""
    side = res["BEST_SIDE"]
    is_bet = str(res["RECOMMENDATION"]).startswith("BET")
    side_ev = res["EV_OVER"] if side == "OVER" else res["EV_UNDER"]
    where = "vs." if int(res["IS_HOME"]) == 1 else "@"
    trained = pd.Timestamp(bundle["trained_at"])

    c1, c2 = st.columns([3, 2])
    c1.markdown(
        f'<div class="pev-eyebrow">Points prop · {esc(game_date)} · {esc(str(res.get("BOOK", "")).title())}</div>'
        f'<div class="pev-title">{esc(res["PLAYER_NAME"])}</div>'
        f'<div class="pev-sub">{esc(res.get("TEAM", ""))} {where} {esc(res["OPPONENT"])} · Line {res["PROP_LINE"]:g} points · '
        f'Over {fmt_odds(res["OVER_ODDS"])} / Under {fmt_odds(res["UNDER_ODDS"])}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="pev-meta">Model updated {trained:%b %d %H:%M} · games through '
                f'{esc(bundle["latest_game_date"])}</div>', unsafe_allow_html=True)
    st.write("")

    if is_bet:
        rec_html = f'<div class="pev-big pev-green">{side.title()} {res["PROP_LINE"]:g}</div>'
        rec_note = "Edge survives the market blend and all checks."
    else:
        rec_html = '<div class="pev-big pev-muted">No bet</div>'
        reason = str(res.get("PASS_REASON", ""))
        rec_note = ("Best side's EV is below your minimum." if reason.startswith("INSUFFICIENT_EV")
                    else f"Blocked by a check: {reason.split('(')[0].strip().replace('_', ' ').lower()}.")
    ev_cls = "pev-green" if side_ev > 0 else "pev-red"
    st.markdown(
        f'<div class="pev-card"><div class="pev-hero">'
        f'<div><div class="pev-label">Recommendation</div>{rec_html}<div class="pev-note">{esc(rec_note)}</div></div>'
        f'<div><div class="pev-label">Expected value · {side.title()}</div><div class="pev-bignum {ev_cls}">{fmt_pct(side_ev)}</div>'
        f'<div class="pev-note">per $1 staked, on the posted odds</div></div>'
        f'<div><div class="pev-label">Suggested stake</div><div class="pev-bignum">{res.get("STAKE_PCT", 0):.1f}%</div>'
        f'<div class="pev-note">${res["STAKE"]:,.2f} of ${bankroll:,.0f} · quarter-Kelly, cap 3%</div></div>'
        f'</div></div>', unsafe_allow_html=True)

    gap = float(res["BLENDED_PROJ_MEAN"]) - float(res["PROP_LINE"])
    mins_note = " (override)" if res.get("MINUTES_OVERRIDE") else ""
    st.markdown(
        '<div class="pev-tiles">'
        f'<div class="pev-tile"><div class="pev-note">Model projection</div><div class="v">{res["BLENDED_PROJ_MEAN"]:.1f} pts</div></div>'
        f'<div class="pev-tile"><div class="pev-note">Market-implied mean</div><div class="v">{res.get("MARKET_IMPLIED_MEAN", float("nan")):.1f} pts</div></div>'
        f'<div class="pev-tile"><div class="pev-note">Projected minutes{mins_note}</div><div class="v">{res["PROJ_MINUTES"]:.1f} min</div></div>'
        f'<div class="pev-tile"><div class="pev-note">Projection vs. line</div><div class="v">{gap:+.1f} pts</div></div>'
        '</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('<h4 style="font-size:1rem;margin:0">Points distribution</h4>'
                        '<div class="pev-cap" style="color:#8b949e;font-size:.82rem">Shaded area is the '
                        'probability of going over the line.</div>', unsafe_allow_html=True)
            if len(res.get("_PMF", [])):
                st.altair_chart(distribution_chart(res), width="stretch")
    with right:
        def ev_td(v):
            return f'<td class="{"pev-green" if v > 0 else ""}">{fmt_pct(v)}</td>'
        stake_o = res.get("STAKE_PCT", 0) if is_bet and side == "OVER" else 0
        stake_u = res.get("STAKE_PCT", 0) if is_bet and side == "UNDER" else 0
        table = (
            '<table class="pev"><tr><th></th><th>Over</th><th>Under</th></tr>'
            f'<tr><td>Odds</td><td>{fmt_odds(res["OVER_ODDS"])}</td><td>{fmt_odds(res["UNDER_ODDS"])}</td></tr>'
            f'<tr><td>Market fair prob.</td><td>{fmt_pct(res["MKT_PROB_OVER"], False)}</td><td>{fmt_pct(res["MKT_PROB_UNDER"], False)}</td></tr>'
            f'<tr><td>Model prob.</td><td>{fmt_pct(res["BLENDED_PROB_OVER"], False)}</td><td>{fmt_pct(res["BLENDED_PROB_UNDER"], False)}</td></tr>'
            f'<tr><td>Fair odds</td><td>{esc(res["FAIR_OVER_ODDS"])}</td><td>{esc(res["FAIR_UNDER_ODDS"])}</td></tr>'
            f'<tr><td>EV</td>{ev_td(res["EV_OVER"])}{ev_td(res["EV_UNDER"])}</tr>'
            f'<tr><td>Stake</td><td>{stake_o:.1f}%</td><td>{stake_u:.1f}%</td></tr></table>')
        card("Both sides", table, "Fair probabilities come from devigging the posted odds.")

    left, right = st.columns(2)
    with left:
        drivers = res.get("_DRIVERS") or {}
        rows = "".join(f'<div class="pev-row"><span class="k">{esc(k)}</span><span class="val">{v:+.1f}</span></div>'
                       for k, v in drivers.items() if abs(v) >= 0.05) or '<div class="pev-note">No breakdown available.</div>'
        card("What drove the projection", rows, "Approximate points vs. an average game for this player.")
    with right:
        cls = {"PASS": "pev-green", "FAIL": "pev-red", "NOTE": "pev-amber"}
        rows = "".join(f'<div class="pev-check"><b class="{cls.get(s, "")}">{s}</b>{esc(t)}</div>' for s, t in checks)
        card("Checks", rows)
