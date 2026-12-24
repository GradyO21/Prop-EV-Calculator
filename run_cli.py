"""
Command-line runner for the NBA points prop EV model (replaces the notebook's main cell).

    venv\\Scripts\\python.exe run_cli.py             # train, validate, evaluate today's lines, then interactive mode
    venv\\Scripts\\python.exe run_cli.py --no-interactive
    venv\\Scripts\\python.exe run_cli.py --refresh   # force re-download of the current season
"""
import argparse
import os
import time

from propev.config import (
    CURRENT_SEASON, DEFAULT_SEASONS, DEFAULT_TARGET_PIDS, INJURY_REPORT_PATH,
    LAST_COMPLETE_SEASON, PROJECT_ROOT,
)
from propev.data import fetch_player_data, fetch_team_data
from propev.distribution import test_market_blend_self_consistency
from propev.engines import (
    HistoricalAndLiveOddsFeedEngine, OpponentZoneDefenseEngine,
    PreTipInjuryLineupScraper, TeammateAvailabilityEngine,
)
from propev.evaluate import (
    build_default_sample_slate, evaluate_logged_daily_lines, evaluate_prop_slate,
    interactive_evaluator, print_prop_report,
)
from propev.model import pool_coverage_report, prepare_and_train
from propev.validation import time_split_validation

INJURY_REPORT_MAX_AGE_HOURS = 24.0


def load_injury_report(injury_engine: TeammateAvailabilityEngine) -> PreTipInjuryLineupScraper:
    """
    Loads the real pre-tip injury report from data/injuries/injury_report.json if present.
    The notebook used to load a hard-coded sample report (Edwards QUESTIONABLE, Porter Jr.
    DOUBTFUL) on every run, which skewed real evaluations. No file now means no adjustments.
    """
    scraper = PreTipInjuryLineupScraper(injury_engine, report_path=INJURY_REPORT_PATH)
    if not os.path.exists(INJURY_REPORT_PATH):
        print(f"[Injuries] No report at {INJURY_REPORT_PATH}; no injury adjustments applied.")
        return scraper
    age_h = (time.time() - os.path.getmtime(INJURY_REPORT_PATH)) / 3600.0
    n_entries = sum(len(v) for v in scraper.team_injuries.values())
    print(f"[Injuries] Loaded {n_entries} absence(s) across {len(scraper.team_injuries)} team(s) "
          f"from a report last updated {age_h:.1f}h ago.")
    if age_h > INJURY_REPORT_MAX_AGE_HOURS:
        print(f"[WARN] Injury report is over {INJURY_REPORT_MAX_AGE_HOURS:.0f}h old; ignoring it.")
        scraper.team_injuries.clear()
        scraper.promoted_starters.clear()
    return scraper


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="force re-download of the current season")
    parser.add_argument("--no-interactive", action="store_true", help="skip the interactive prompt")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    args = parser.parse_args()

    # Relative paths in the package (data/lines/..., bet_tracker.csv) resolve from the project folder.
    os.chdir(PROJECT_ROOT)
    print(f"Seasons: {DEFAULT_SEASONS} (current: {CURRENT_SEASON})")

    # 1. Math self-consistency verification
    test_market_blend_self_consistency()

    # 2. Ingest player and team logs (current season re-downloaded when its cache is stale)
    target_pids = DEFAULT_TARGET_PIDS
    df_players = fetch_player_data(target_pids, seasons=DEFAULT_SEASONS, refresh_latest_season=args.refresh)
    df_teams = fetch_team_data(seasons=DEFAULT_SEASONS, refresh_latest_season=args.refresh)
    latest_game = df_players["GAME_DATE"].max()
    print(f"Latest game in data: {latest_game}")

    # 3. Fit base models
    df_merged, model, scaler_params, player_alphas, minutes_model = prepare_and_train(df_players, df_teams)
    pool_coverage_report(target_pids, df_players, df_merged)

    # 4. Out-of-sample validation: train on earlier seasons, test on the last completed one.
    # NOTE: the historical odds in nba_cache/odds_history_*.csv are simulated, so the ROI it
    # prints is not evidence of a real edge until real historical prop odds replace them.
    odds_feed_engine = HistoricalAndLiveOddsFeedEngine()
    train_seasons = tuple(s for s in DEFAULT_SEASONS if s < LAST_COMPLETE_SEASON)
    val_results, val_metrics = time_split_validation(
        df_merged,
        train_seasons=train_seasons,
        test_season=LAST_COMPLETE_SEASON,
        odds_engine=odds_feed_engine,
    )
    calibrated_blend = val_metrics.get("calibrated_blend_weight", 0.40)

    # 5. Zone defense, teammate engine and the real (file-based) injury report
    zone_defense_engine = OpponentZoneDefenseEngine(df_teams)
    injury_engine = TeammateAvailabilityEngine(df_players)
    pretip_scraper = load_injury_report(injury_engine)

    # 6. Evaluate today's logged lines (from logger1.py), or a sample slate if none
    logged_quotes = HistoricalAndLiveOddsFeedEngine.load_logged_lines_slate()
    if logged_quotes:
        print(f"\n[Auto-Sync] Found {len(logged_quotes)} logged daily line(s) — running EV evaluation...")
        slate_df = evaluate_logged_daily_lines(
            model, df_players, df_teams, df_merged, scaler_params, player_alphas, minutes_model,
            bankroll=args.bankroll, market_blend_weight=calibrated_blend,
            pretip_scraper=pretip_scraper, auto_log_bets=True,
        )
    else:
        sample_slate = build_default_sample_slate(df_merged)
        slate_df = evaluate_prop_slate(
            sample_slate, model, df_players, df_teams, df_merged, scaler_params, player_alphas,
            minutes_model, bankroll=args.bankroll, market_blend_weight=calibrated_blend,
            pretip_scraper=pretip_scraper,
        )
    if not slate_df.empty:
        print_prop_report(slate_df.iloc[0].to_dict())

    # 7. Interactive mode
    if not args.no_interactive:
        interactive_evaluator(
            model, df_players, df_teams, df_merged, scaler_params, player_alphas, minutes_model,
            validation_passed=val_metrics["validation_passed"], injury_engine=injury_engine,
            pretip_scraper=pretip_scraper, market_blend_weight=calibrated_blend,
            bankroll=args.bankroll,
        )


if __name__ == "__main__":
    main()
