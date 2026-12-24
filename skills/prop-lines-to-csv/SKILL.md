---
name: prop-lines-to-csv
description: Converts screenshots of NBA player prop lines (rows of player name, team logo, and Over/Under buttons with a line and odds) into plain-text CSV rows in the format `Player,TEAM,OPP,LINE,OVER_ODDS,UNDER_ODDS`. Use this whenever the user uploads a sportsbook-style screenshot showing players with "O 24.5 -122 / U 24.5 -108" style buttons, or pastes/uploads lines like "Shai Gilgeous-Alexander,OKC,DEN,31.5,-115,-105", or says things like "put this in the same form", "do the same for this", or "turn this into text", even if they don't mention CSV or props explicitly. Also use it when they mention which team is at home.
---

# Prop lines screenshot to CSV

The user collects player prop lines (usually points) for their prop EV calculator and daily line archive. They upload screenshots and want each player as one CSV row, ready to paste.

## Output format

One row per player, no header, no spaces after commas:

```
Player Name,TEAM,OPP,LINE,OVER_ODDS,UNDER_ODDS
```

Example (OKC home vs SAS):

```
Shai Gilgeous-Alexander,OKC,SAS,29.5,-108,-118
Victor Wembanyama,SAS,@OKC,25.5,-122,-104
```

## Rules

1. **Player name**: exactly as shown in the screenshot (keep apostrophes and hyphens, e.g. De'Aaron Fox).
2. **TEAM**: the player's team as a standard 3-letter NBA abbreviation. Read it from the small team logo next to each player's photo. Never guess from memory of rosters; the logo is the source of truth.
3. **OPP**: the other team's abbreviation. Home vs away:
   - Home team's players: plain opponent (`OKC,SAS`)
   - Away team's players: opponent prefixed with `@` (`SAS,@OKC`)
4. **Home team**, in this order:
   1. Whatever the user says ("toronto is at home").
   2. Earlier in the conversation, for the same matchup on the same day.
   3. Otherwise, a quick web search: one standard-mode WebSearch per game, all sent together in one turn, such as `Spurs Grizzlies preview December 8 2026` (both team names, "preview" or "odds", and today's date, or the date the user gives). Take the home team only from a page about that exact date: a preview, odds page, schedule or scoreboard. "X at Y" or "X @ Y" means Y is home. The same matchup happens several times a season, so ignore pages from other dates.
   4. If the search doesn't confirm it for that date, assume the first-listed team's logo is home.

   Add one line saying where each game's home team came from (the site, or "assumed: search didn't confirm") and that the user can say "X is home" to flip it.
5. **LINE**: the number after O/U (it is the same on both buttons).
6. **Odds**: Over odds first, then Under odds, copied exactly as shown, keeping the `+` on positive odds (`+104`, not `104`). Use the ASCII hyphen-minus for negatives.
7. Keep the screenshot's row order. Include every visible row, including partly cropped ones at the edges, as long as the name, line and both odds are readable. If something is cut off or unclear, say which player rather than guessing.
8. If the user instead pastes CSV rows and asks for the button-style layout, reverse the conversion:
   ```
   Player Name
   O LINE  OVER_ODDS    U LINE  UNDER_ODDS
   ```

## Response style

Put the rows in a single code block and add at most one short note covering any assumption (home team, unreadable value). No header row, no commentary on the players or the bets.
