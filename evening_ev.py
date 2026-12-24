"""
Evening job: run the EV calculation on today's lines in data/lines/lines_today.csv.

    venv\\Scripts\\python.exe evening_ev.py                     # today's lines, $1000 bankroll, 2.5% min EV
    venv\\Scripts\\python.exe evening_ev.py --bankroll 500 --min-ev 3
    venv\\Scripts\\python.exe evening_ev.py --date 2026-12-08   # price another date's lines (if the file holds them)

Writes data/ev/ev_<date>.csv (every priced line, best EV first) and prints a summary.
It only prices lines whose game_date is the date asked for, so a leftover file from an
earlier day is never priced as today's.
"""
import argparse
import datetime as dt
import os
import sys

import pandas as pd

from propev.config import PROJECT_ROOT
from propev.linelog import TODAY_CSV
from propev.pipeline import load_bundle
from propev.service import evaluate_lines, load_injury_scraper, log_rows_to_lines, results_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", default=str(dt.date.today()), help="game date to price (default: today)")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--min-ev", type=float, default=2.5, help="minimum EV to bet, in percent")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)

    if not os.path.exists(TODAY_CSV):
        print(f"No {TODAY_CSV}; nothing to price.")
        return 0
    lines = pd.read_csv(TODAY_CSV)
    lines = lines[pd.to_datetime(lines["game_date"], format="mixed").dt.strftime("%Y-%m-%d") == args.date]
    if lines.empty:
        print(f"No lines for {args.date} in {TODAY_CSV} (upload today's lines first). Nothing priced.")
        return 0

    placeholders = lines[pd.to_numeric(lines["player_id"], errors="coerce").fillna(9e9) >= 9_000_000]
    lines = lines.drop(placeholders.index)
    if not placeholders.empty:
        print("Skipped (no real NBA player ID): " + ", ".join(placeholders["player_name"].astype(str)))

    bundle = load_bundle()
    if bundle is None:
        print("No trained model (artifacts/model_bundle.pkl). Run train_model.py first.")
        return 1
    scraper, injury_note = load_injury_scraper(bundle["df_players"])
    if "snapshot_time_utc" in lines.columns and lines["snapshot_time_utc"].notna().any():
        # Absences reported after this time are late scratches the lines may not include.
        scraper.line_time_utc = str(lines["snapshot_time_utc"].dropna().max())
    if injury_note:
        print(injury_note)

    results, skipped = evaluate_lines(bundle, log_rows_to_lines(lines), args.bankroll, scraper,
                                      min_ev_threshold=args.min_ev / 100.0)
    for _, s in skipped.iterrows():
        print(f"Skipped {s['Player']}: {s['Reason']}")
    if results.empty:
        print("No lines could be priced.")
        return 0

    out_dir = os.path.join(PROJECT_ROOT, "data", "ev")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"ev_{args.date}.csv")
    results.to_csv(out_path, index=False)

    table = results_table(results)
    table.insert(table.columns.get_loc("Stake %") + 1, "Stake $", results["STAKE"].round(2))
    # Compact copy for the evening email: one row per line, bets first.
    table.to_csv(os.path.join(out_dir, f"ev_{args.date}_summary.csv"), index=False)
    bets = table[table["Call"].astype(str).str.startswith("BET")]
    print(f"Priced {len(table)} line(s) for {args.date}; {len(bets)} bet(s) at >= {args.min_ev}% EV. "
          f"Saved {out_path}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print((bets if not bets.empty else table.head(10)).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
