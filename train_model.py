"""
Nightly job: refresh game logs, retrain the model and save it for the website.

    venv\\Scripts\\python.exe train_model.py               # core 60 players + players in your logged lines
    venv\\Scripts\\python.exe train_model.py --core-only   # just the core 60
    venv\\Scripts\\python.exe train_model.py --refresh     # force re-download of the current season
"""
import argparse
import os
import time

from propev.config import PROJECT_ROOT
from propev.pipeline import BUNDLE_PATH, players_from_logged_lines, save_bundle, train_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core-only", action="store_true", help="skip players found in data/lines/lines_log.csv")
    parser.add_argument("--refresh", action="store_true", help="force re-download of the current season")
    parser.add_argument("--simulated-validation", action="store_true",
                        help="also run the legacy check against simulated odds (informational only)")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    start = time.time()
    extras = [] if args.core_only else players_from_logged_lines()
    bundle = train_bundle(extra_player_ids=extras, refresh=args.refresh, run_validation=args.simulated_validation)
    save_bundle(bundle)
    size_mb = os.path.getsize(BUNDLE_PATH) / 1e6
    print(f"\nSaved {BUNDLE_PATH} ({size_mb:.1f} MB): {len(bundle['trained_player_ids'])} players, "
          f"games through {bundle['latest_game_date']}, blend weight {bundle['market_blend_weight']:.2f}, "
          f"took {time.time() - start:.0f}s.")


if __name__ == "__main__":
    main()
