# ============================================================
# 1. Import Libraries and Data
# ============================================================
import pandas as pd
games23 = pd.read_csv("data/raw/2022-23-team-game-results.csv")
games24 = pd.read_csv("data/raw/2023-24-team-game-results.csv")
games25 = pd.read_csv("data/raw/2024-25-team-game-results.csv")
games26 = pd.read_csv("data/raw/2025-26-team-game-results.csv")
games27 = pd.read_csv("data/raw/2026-27-team-game-results.csv")

# ============================================================
# 2. Data Exploration
# ============================================================
print("games23", games23.shape)
print("games24", games24.shape)
print("games25", games25.shape)
print("games26", games26.shape)
print("games27", games27.shape)
datasets = [games23, games24, games25, games26, games27]

for i, df in enumerate(datasets):
    print(f"Dataset {i+1}: {df.columns.equals(games23.columns)}")

for i, df in enumerate(datasets):
    print(f"Dataset {i+1}: {df.isnull().sum().sum()} missing values")

for i, df in enumerate(datasets):
    print(f"Dataset {i+1}: {df.duplicated().sum()} duplicate rows")
print(games23.duplicated(subset=["game_date", "team", "opponent"]).sum())

for i, df in enumerate(datasets):
    print(f"\nDataset {i+1}")
    print(df["home"].value_counts())

for i, df in enumerate(datasets):
    check = df.copy()
    check["match_id"] = check.apply(
        lambda row: (row["game_date"],*sorted([row["team"], row["opponent"]])),axis=1)
    match_check = check.groupby("match_id").agg(
        records=("home", "size"),
        home_count=("home", "sum"))
    errors = match_check[(match_check["records"] != 2) |(match_check["home_count"] != 1)]
    print(f"\nDataset {i+1}")
    print("Unique matches:", len(match_check))
    print("Matches with inconsistencies:", len(errors))
    print(errors.head(10))

for i, df in enumerate(datasets):
    dates = pd.to_datetime(df["game_date"])
    print(f"\nDataset {i+1}")
    print("Earliest game:", dates.min())
    print("Latest game:", dates.max())
    
for i, df in enumerate(datasets):
    print(f"\nDataset {i+1}")
    print("Invalid scores:", ((df["points"] <= 0) | (df["opponent_points"] <= 0)).sum())
    print("Incorrect point differences:", (df["point_diff"] != df["points"] - df["opponent_points"]).sum())
    print("Invalid FG percentages:", (~df["field_goal_pct"].between(0, 1)).sum())
    print("Incorrect results:", ((df["points"] > df["opponent_points"]) != (df["result"] == "W")).sum())

# ============================================================
# 3. Data preperation and cleaning
# ============================================================
all_games = pd.concat([games23, games24, games25, games26, games27],ignore_index=True)
print("Combined dataset:", all_games.shape)
all_games["match_id"] = all_games.apply(
lambda row: (row["season"],row["game_date"],*sorted([row["team"], row["opponent"]])),axis=1)
home_count = all_games.groupby("match_id")["home"].transform("sum")
games = all_games[home_count == 1].copy()
print("Cleaned dataset:", games.shape)
print("Records removed:", len(all_games) - len(games))

# ============================================================
# 4. SQL DATABASE
# ============================================================
import sqlite3
conn = sqlite3.connect("data/nba_games.db")
games_sql = games.drop(columns=["match_id"])
games_sql.to_sql("games", conn, if_exists="replace", index=False)
conn.close()