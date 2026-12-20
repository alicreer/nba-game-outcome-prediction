
# ============================================================
# NBA 2026-27 REMAINING REGULAR-SEASON FIXTURES
# ============================================================

from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import scheduleleaguev2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# Download full season schedule
schedule = scheduleleaguev2.ScheduleLeagueV2(
    league_id="00",
    season="2026-27"
)

games = schedule.season_games.get_data_frame()

print("\nSCHEDULE COLUMNS")
print(games.columns.tolist())

# Standard NBA schedule fields
games["game_date"] = pd.to_datetime(
    games["gameDateEst"]
)

# Regular-season games only
games = games[
    games["gameId"].astype(str).str.startswith("002")
].copy()

# Use the same cutoff as our historical dataset.
# Update this date after importing newer actual results.
cutoff = pd.Timestamp("2026-12-07", tz="UTC")

remaining = games[
    games["game_date"] > cutoff
].copy()

# Exclude games with teams not yet confirmed
remaining = remaining[
    (remaining["homeTeam_teamId"] != 0)
    & (remaining["awayTeam_teamId"] != 0)
]

remaining = remaining.sort_values("game_date")

remaining.to_csv(
    DATA / "NBA_2026_27_remaining_fixtures.csv",
    index=False
)

print("\nREMAINING REGULAR-SEASON FIXTURES")
print("Total fixtures:", len(remaining))

print(
    remaining[[
        "gameDateEst",
        "homeTeam_teamName",
        "awayTeam_teamName"
    ]].head(10).to_string(index=False)
)

print("\nSCHEDULE SAVED SUCCESSFULLY")

