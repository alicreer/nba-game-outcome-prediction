# ============================================================
# 1. IMPORT LIBRARIES AND CONNECT TO DATABASE
# ============================================================
import sqlite3
import pandas as pd
conn = sqlite3.connect("data/nba_games.db")

# ============================================================
# 2. FIRST SQL QUERY
# ============================================================
#Give 5 random games
query = """
SELECT *
FROM games
ORDER BY RANDOM()
LIMIT 5;
"""
results1 = pd.read_sql_query(query, conn)
print(results1)

#Calculate home win percentages by season
query = """
SELECT
    season,
    COUNT(*) AS total_games,
    ROUND(AVG(CASE WHEN result = 'W' THEN 1.0 ELSE 0.0 END) * 100, 2) AS home_win_pct
FROM games
WHERE home = 1
GROUP BY season
ORDER BY season;
"""
results2 = pd.read_sql_query(query, conn)
print("\nHOME WIN PERCENTAGES:")
print(results2)

#Hypothesis test for home win percentage (Binomial)
from scipy.stats import binomtest
home_games = pd.read_sql_query("SELECT result FROM games WHERE home = 1", conn)
n = len(home_games)
wins = (home_games["result"] == "W").sum()
test = binomtest(wins, n, p=0.5, alternative="greater")
print("Home win percentage:", round(wins / n * 100, 2))
print("P-value:", test.pvalue)

# 2.4 Team win percentages by season
query = """
SELECT
    season,
    team,
    COUNT(*) AS games_played,
    SUM(CASE WHEN result = 'W' THEN 1 ELSE 0 END) AS wins,
    SUM(CASE WHEN result = 'L' THEN 1 ELSE 0 END) AS losses,
    ROUND(AVG(CASE WHEN result = 'W' THEN 1.0 ELSE 0.0 END) * 100, 2) AS win_pct
FROM games
GROUP BY season, team
ORDER BY season, win_pct DESC;
"""
results3 = pd.read_sql_query(query, conn)
print("\nTEAM WIN PERCENTAGES BY SEASON:")
print(results3)
results3.to_csv("data/NBA_Team_Win_Percentages.csv", index=False)

# 2.5 Home vs Away Win Percentages by Team and Season
query = """
SELECT
    season,
    team,
    CASE WHEN home = 1 THEN 'Home' ELSE 'Away' END AS location,
    COUNT(*) AS games_played,
    SUM(CASE WHEN result = 'W' THEN 1 ELSE 0 END) AS wins,
    ROUND(AVG(CASE WHEN result = 'W' THEN 1.0 ELSE 0.0 END) * 100, 2) AS win_pct
FROM games
GROUP BY season, team, home
ORDER BY season, team, home DESC;
"""
results4 = pd.read_sql_query(query, conn)
print(results4)
results4.to_csv("data/NBA_Home_Away_Win_Percentages.csv", index=False)

# 2.6 Offensive and Defensive Performance by Season
query = """
SELECT
    season,
    team,
    COUNT(*) AS games_played,
    ROUND(AVG(points), 2) AS avg_points,
    ROUND(AVG(opponent_points), 2) AS avg_conceded,
    ROUND(AVG(point_diff), 2) AS avg_point_diff
FROM games
GROUP BY season, team
ORDER BY season, avg_point_diff DESC;
"""
results5 = pd.read_sql_query(query, conn)
print(results5)
results5.to_excel("data/NBA_Team_Performance.xlsx", index=False)

# 2.7 Combine home and away records using SQL JOIN
query = """
SELECT
    h.season,
    h.game_date,
    h.team AS home_team,
    a.team AS away_team,
    h.points AS home_points,
    a.points AS away_points,
    h.result AS home_result
FROM games h
INNER JOIN games a
    ON h.season = a.season
    AND h.game_date = a.game_date
    AND h.team = a.opponent
    AND h.opponent = a.team
WHERE h.home = 1 AND a.home = 0
ORDER BY h.game_date;
"""
results6 = pd.read_sql_query(query, conn)
print("\nMATCH-LEVEL DATA:")
print(results6.shape)
print(results6.head())
results6.to_csv("data/NBA_Match_Level_Data.csv", index=False)

conn.close()