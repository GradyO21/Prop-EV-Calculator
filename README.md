# NBA Points Prop EV

Prices NBA player points props. A negative binomial model estimates each player's full points
distribution, blends it with the market's view, and reports the expected value of the over and the under.
It runs as a small Streamlit website and retrains itself from fresh game logs every day.

As of December 24, 2026 it trains on 50,262 player games from 284 players across four seasons.

## How it works
1. **Data**: player and team game logs from `nba_api`, cached locally. Rolling features only use games
   before the one being priced. Some starting values in `propev/config.py` (scoring rates, shot mix, zone defence)
   are set by hand and apply to every season.
2. **Points model**: a negative binomial GLM (statsmodels) with pace, opponent defence, recent form, home and
   back-to-back effects, plus player effects shrunk toward the average with empirical Bayes.
3. **Minutes model**: a four-part mixture (early exit, blowout, regular game, overtime), so uncertain playing time
   widens the points distribution.
4. **Market**: the bookmaker's margin is removed from the posted odds, and the result is blended with the model. The
   blend weight is fitted on real logged sportsbook lines.
5. **Output**: win probabilities, fair odds, expected value and a capped quarter-Kelly stake for each side.

## Results
**Against real sportsbook lines** (631 lines, October 26 to December 14, 2026; model trained only on earlier games):

| | Log loss | Brier score |
|---|---|---|
| Market alone, margin removed | 0.69237 | 0.24961 |
| This model, blended (current settings) | 0.68990 | 0.24838 |

Lower is better. The improvement is small, and the blend weight and injury setting were chosen on these same lines, so
this is **not proof of an edge**. The fitted blend gives the market most of the weight (0.87 on December 24).
Full table: [`analysis/injury_backtest/final0_table.txt`](analysis/injury_backtest/final0_table.txt).

**On a held-out season** (trained on 2023-24 and 2024-25, tested on 3,159 games from 2025-26, 57 of the core players):

| | CRPS |
|---|---|
| Career scoring rate x recent minutes | 4.400 |
| Recent scoring rate x recent minutes | 4.311 |
| This model, no market blend | 4.291 |

Lower is better. The gain over the stronger baseline is about 0.5%, and without the hand-set starting values it is small
enough to be noise. Most of the skill comes from recent form and minutes. Run
[`analysis/holdout_baselines.py`](analysis/holdout_baselines.py) to repeat it. The older check in
[`analysis/holdout_validation_v13.txt`](analysis/holdout_validation_v13.txt) shows a larger gain (0.161) because its
baseline pulled every player toward the same scoring rate.

## Quick start
```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python.exe train_model.py
venv\Scripts\python.exe -m streamlit run app.py
```
The first training run downloads every game log, so it takes a while. Reading screenshots on the Add lines page needs
your own Gemini or OpenAI key.

## Layout
| Path | What it is |
|---|---|
| `propev/` | The model: config, players, pricing, data, model, distribution, engines, validation, evaluate |
| `propev/pipeline.py` | Train once, save to `artifacts/model_bundle.pkl`, load |
| `propev/service.py` | What the website calls: parse lines, price them, log and settle bets |
| `propev/calibration.py` | Sets the market blend weight from real logged lines (run inside `train_model.py`) |
| `propev/linelog.py` | The line logger: screenshot reading, paste parsing, saving lines |
| `train_model.py` | Daily job: refresh game logs, retrain, save the bundle |
| `evening_ev.py` | Evening job: price today's lines |
| `app.py` + `webui.py` | The Streamlit website (pages below) and its styling, based on `Prop EV Calculator.pdf` |
| `run_cli.py` | The old notebook flow from the command line (interactive prompts) |
| `analysis/holdout_baselines.py` | Held-out season test against fair baselines |
| `analysis/injury_backtest/` | Backtest of the missing-teammate adjustment on real lines |
| `archive/` | Earlier notebook versions (v2 to v13), kept for history with their outputs cleared |

## Website pages
- **Evaluate**: one prop. Pick player, opponent, line and odds; get the projection, distribution, both sides, drivers, checks. "Log this bet" saves any side.
- **Slate**: runs the model on every pre-tip line you logged for a date (all batches and books). Click a row for the full breakdown; "Log all model bets" for upcoming dates.
- **Add lines**: upload sportsbook screenshots (Gemini/OpenAI vision key), upload a CSV, or paste `Player,TEAM,OPP,LINE,OVER,UNDER`; saves pre-tip or closing lines to `data/lines/lines_log.csv` and (box ticked by default) immediately runs the EV calculation on every saved line.
- **Bet tracker**: every logged bet, pending/settled filter, settle from game logs, remove a bet.

## Training data
`train_model.py` trains on the core 60 players plus every player in `data/lines/lines_log.csv`.
The current season's logs are re-downloaded when they are over 12 hours old.

Injury report (optional): put today's report at `data/injuries/injury_report.json`
(format in `injury_report.example.json`). Files older than 24 hours are ignored.

## Scheduled jobs (Windows Task Scheduler)
**PropEV nightly train** runs `nightly_train.cmd` hidden every day at 6:00 AM (or as soon as the PC
is on, if it was off or asleep). It runs only while you're logged in. Each run is appended to `logs\train.log`.
```powershell
schtasks /Run /TN "PropEV nightly train"
schtasks /Delete /TN "PropEV nightly train" /F
```

**PropEV evening EV** runs `evening_ev.cmd` every day at 6:30 PM (or as soon as the PC is on, if it was
missed). It prices today's lines in `data/lines/lines_today.csv`, saves them to `data/ev/ev_<date>.csv` and appends a
summary to `logs\ev.log`. It does not log bets.
`lines_today.csv` holds one game date: uploads on the same date add to it (a re-posted line replaces the old one),
and the first upload on a new date starts it fresh.
```powershell
schtasks /Run /TN "PropEV evening EV"
schtasks /Delete /TN "PropEV evening EV" /F
```

## Known limits
- `nba_cache/odds_history_*.csv` are **simulated** odds, so any ROI from the simulated validation is not evidence of an edge.
- The market blend weight is fitted on real lines (`calibration` in the bundle); with under 60 real lines it falls back to 0.85.
- Players are only priced if they are in the trained bundle. A player first logged today is priced after the next `train_model.py` run.
- API keys, logged lines, bets and model files stay on your computer; `.gitignore` excludes them.
