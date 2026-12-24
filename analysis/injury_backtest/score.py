import os, sys, pickle, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from propev.pricing import devig_market
D = pickle.load(open(sys.argv[1], "rb")); rows = D["rows"]
print(f"{len(rows)} scored lines, {rows[0]['date'].date()} to {rows[-1]['date'].date()}, blend w {D['blend_w']:.3f}")
mid = sorted(r["date"] for r in rows)[len(rows) // 2]
CONFIGS = {"baseline (current)": ((False, False), False), "fix1 timing": ((True, False), False), "fix2 blend": ((False, False), True),
           "fix3 per-minute": ((False, True), False), "fix1+2": ((True, False), True), "fix1+3": ((True, True), False),
           "fix2+3": ((False, True), True), "all 3": ((True, True), True), "no bump at all": ("nobump", False)}
def dec(o): return 100 / abs(o) if o < 0 else o / 100
def metrics(sub, key):
    p = np.array([r[key]["BLENDED_PROB_OVER"] / max(1e-9, r[key]["BLENDED_PROB_OVER"] + r[key]["BLENDED_PROB_UNDER"]) for r in sub])
    y = np.array([float(r["actual"] > r["line"]) for r in sub]); pc = np.clip(p, 1e-4, 1 - 1e-4)
    out = {"n": len(sub), "logloss": -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)), "brier": np.mean((p - y) ** 2), "bias": p.mean() - y.mean()}
    bets = [r for r in sub if str(r[key]["RECOMMENDATION"]).startswith("BET")]
    wins, flat, kel, stake, clv_n, clv_good = 0, 0.0, 0.0, 0.0, 0, 0
    for r in bets:
        side = r[key]["BEST_SIDE"]; o = r["over"] if side == "OVER" else r["under"]
        win = r["actual"] > r["line"] if side == "OVER" else r["actual"] < r["line"]
        wins += win; flat += dec(o) if win else -1.0
        s = r[key]["STAKE"]; stake += s; kel += s * dec(o) if win else -s
        if r["close"]:
            cl, co, cu = r["close"]; clv_n += 1
            if cl != r["line"]:
                clv_good += (cl > r["line"]) if side == "OVER" else (cl < r["line"])
            else:
                po, _ = devig_market(r["over"], r["under"]); pco, _ = devig_market(co, cu)
                clv_good += (pco > po) if side == "OVER" else (pco < po)
    out.update(bets=len(bets), hit=wins / len(bets) if bets else np.nan, roi_flat=flat / len(bets) if bets else np.nan,
               roi_kelly=kel / stake if stake else np.nan, pnl_kelly=kel, overs=sum(r[key]["BEST_SIDE"] == "OVER" for r in bets),
               clv_beat=f"{clv_good}/{clv_n}")
    return out
bumped = [r for r in rows if r[((False, False), False)]["usage"] > 1.01 or r[((False, False), False)]["bonus"] > 0.1]
print(f"bumped lines (baseline usage>1.01 or extra minutes): {len(bumped)}; median date split at {mid.date()}")
for label, subset in [("ALL LINES", rows), ("BUMPED LINES ONLY", bumped),
                      ("FIRST HALF (by date)", [r for r in rows if r["date"] < mid]), ("SECOND HALF (by date)", [r for r in rows if r["date"] >= mid])]:
    tab = pd.DataFrame({name: metrics(subset, key) for name, key in CONFIGS.items()}).T
    print(f"\n=== {label} ===")
    print(tab[["n", "logloss", "brier", "bias", "bets", "overs", "hit", "roi_flat", "roi_kelly", "pnl_kelly", "clv_beat"]].to_string(
        formatters={"logloss": "{:.5f}".format, "brier": "{:.5f}".format, "bias": "{:+.4f}".format, "hit": "{:.3f}".format,
                    "roi_flat": "{:+.3f}".format, "roi_kelly": "{:+.3f}".format, "pnl_kelly": "{:+.2f}".format}))
mkt = np.array([r[((False, False), False)]["MKT_PROB_OVER"] for r in rows]); y = np.array([float(r["actual"] > r["line"]) for r in rows])
print(f"\nmarket alone (devigged): logloss {-np.mean(y*np.log(np.clip(mkt,1e-4,1-1e-4))+(1-y)*np.log(np.clip(1-mkt,1e-4,1-1e-4))):.5f}, brier {np.mean((mkt-y)**2):.5f}, over rate {y.mean():.3f}")
