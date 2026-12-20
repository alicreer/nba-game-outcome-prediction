"""Create leakage-safe, pre-game NBA covariates from data/nba_games.db.

Run from the project root:
    python src/NBA_FEATURES.py

Expected SQLite structure: one row per team per completed game, including
season, team, opponent, game_date, home, result, point_diff, points,
off_rating_est, def_rating_est, turnovers, effective_fg_pct, rebounds.
"""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


# ============================================================
# 1. SETTINGS AND DATA LOAD
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "nba_games.db"
OUT_DIR = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 16
ALPHA = 0.05
ELO_INITIAL = 1500.0
ELO_K = 20.0
ELO_RETENTION = 0.75
ELO_HOME_ADVANTAGE = 65.0
OPPONENT_ADJUSTMENT = 0.05

STAT_COLS = [
    "points", "point_diff", "off_rating_est", "def_rating_est",
    "turnovers", "effective_fg_pct", "rebounds",
]
REQUIRED = [
    "season", "team", "opponent", "game_date", "home", "result",
    *STAT_COLS,
]

if not DB_PATH.is_file():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

with sqlite3.connect(DB_PATH) as connection:
    games = pd.read_sql_query("SELECT * FROM games", connection)

missing_columns = sorted(set(REQUIRED).difference(games.columns))
if missing_columns:
    raise ValueError(f"Missing database columns: {missing_columns}")

games["game_date"] = pd.to_datetime(games["game_date"], errors="raise").dt.normalize()
games["home"] = pd.to_numeric(games["home"], errors="raise").astype(int)
for col in STAT_COLS:
    games[col] = pd.to_numeric(games[col], errors="coerce")

if not games["home"].isin([0, 1]).all():
    raise ValueError("'home' must contain only 0 or 1")
if not games["result"].isin(["W", "L"]).all():
    raise ValueError("'result' must contain only 'W' or 'L'")
if games[["season", "game_date", "team"]].duplicated().any():
    raise ValueError("Duplicate team/date/season records detected")

# Every completed fixture should have one home row and one away row.
keys = ["season", "game_date", "home_team", "away_team"]
home = games.loc[games["home"] == 1].copy()
away = games.loc[games["home"] == 0].copy()

home = home.rename(columns={"team": "home_team", "opponent": "away_team"})
away = away.rename(columns={"team": "away_team", "opponent": "home_team"})

fixtures = home[keys + ["result", "point_diff"]].merge(
    away[keys + ["result", "point_diff"]],
    on=keys, how="outer", validate="one_to_one", indicator=True,
    suffixes=("_home", "_away"),
)
if (fixtures["_merge"] != "both").any():
    raise ValueError("Some games do not have matching home and away rows")
if not np.allclose(
    fixtures["point_diff_home"].to_numpy(dtype=float),
    -fixtures["point_diff_away"].to_numpy(dtype=float),
    equal_nan=False,
):
    raise ValueError("Home and away point differences do not match")
if (fixtures["result_home"] == fixtures["result_away"]).any():
    raise ValueError("Both teams have the same result in at least one fixture")

fixtures = fixtures[keys + ["result_home"]].copy()
fixtures["home_win"] = (fixtures["result_home"] == "W").astype(int)
fixtures = fixtures.drop(columns="result_home")
fixtures["season_year"] = fixtures["season"].str.slice(0, 4).astype(int)
fixtures = fixtures.sort_values(
    ["season_year", "game_date", "home_team", "away_team"]
).reset_index(drop=True)

print(f"Loaded {len(games):,} team-game records and {len(fixtures):,} fixtures")


# ============================================================
# 2. ELO: PRE-MATCH RATINGS (X9) AND OPPONENT STRENGTH
# ============================================================

ratings = {}
current_season = None
elo_rows = []

for row in fixtures.itertuples(index=False):
    if row.season != current_season:
        if current_season is not None:
            ratings = {
                team: ELO_INITIAL + ELO_RETENTION * (rating - ELO_INITIAL)
                for team, rating in ratings.items()
            }
        current_season = row.season

    home_elo = ratings.get(row.home_team, ELO_INITIAL)
    away_elo = ratings.get(row.away_team, ELO_INITIAL)

    expected_home = 1.0 / (
        1.0 + 10.0 ** ((away_elo - home_elo - ELO_HOME_ADVANTAGE) / 400.0)
    )

    # Store ONLY pre-match information as covariates.
    elo_rows.append({
        "season": row.season,
        "game_date": row.game_date,
        "home_team": row.home_team,
        "away_team": row.away_team,
        "home_elo_pre": home_elo,
        "away_elo_pre": away_elo,
        "X9_elo_diff": home_elo - away_elo,
    })

    # Current match result enters Elo only AFTER the pre-match snapshot.
    delta = ELO_K * (row.home_win - expected_home)
    ratings[row.home_team] = home_elo + delta
    ratings[row.away_team] = away_elo - delta

elo = pd.DataFrame(elo_rows)
fixtures = fixtures.merge(elo, on=keys, how="left", validate="one_to_one")

# Link each historical team-game with its opponent's Elo before that game.
elo_home = elo[keys + ["away_elo_pre"]].rename(
    columns={"away_elo_pre": "opponent_elo_pre"}
)
elo_away = elo[keys + ["home_elo_pre"]].rename(
    columns={"home_elo_pre": "opponent_elo_pre"}
)

team_home = home.merge(elo_home, on=keys, how="left", validate="one_to_one")
team_away = away.merge(elo_away, on=keys, how="left", validate="one_to_one")

team_home = team_home.rename(columns={"home_team": "team", "away_team": "opponent"})
team_away = team_away.rename(columns={"away_team": "team", "home_team": "opponent"})
team_games = pd.concat([team_home, team_away], ignore_index=True)
team_games["season_year"] = team_games["season"].str.slice(0, 4).astype(int)
team_games = team_games.sort_values(
    ["team", "game_date", "season_year"]
).reset_index(drop=True)
team_games["win"] = (team_games["result"] == "W").astype(int)


# ============================================================
# 3. HISTORICAL ROLLING VARIABLES (X1, X3-X8, X10)
# ============================================================

# X1: season-to-date points scored, excluding the present match.
# Season openers are deliberately NaN; no future or prior-season
# result is mislabeled as this season's scoring average.
team_games["season_points_pre"] = (
    team_games.groupby(["team", "season"])["points"]
    .transform(lambda x: x.shift(1).expanding(min_periods=1).mean())
)

# Equal-weighted rolling means use the previous 16 matches.
for col in ["point_diff", "turnovers", "effective_fg_pct", "rebounds", "opponent_elo_pre"]:
    team_games[f"{col}_16"] = (
        team_games.groupby("team")[col]
        .transform(lambda x: x.shift(1).rolling(WINDOW, min_periods=WINDOW).mean())
    )

# Exponential weights within the same 16-match window.
weights = (1.0 - ALPHA) ** np.arange(WINDOW - 1, -1, -1)
weights = weights / weights.sum()
for col in ["off_rating_est", "def_rating_est"]:
    team_games[f"{col}_ew16"] = (
        team_games.groupby("team")[col]
        .transform(
            lambda x: x.shift(1).rolling(WINDOW, min_periods=WINDOW)
            .apply(lambda values: float(np.dot(values, weights)), raw=True)
        )
    )

# X11/X12: previous fixture must have been yesterday, within season.
team_games["previous_date_same_season"] = (
    team_games.groupby(["team", "season"])["game_date"].shift(1)
)
team_games["back_to_back"] = (
    (team_games["game_date"] - team_games["previous_date_same_season"]).dt.days == 1
).astype(int)

stat_history_cols = [
    "season_points_pre", "point_diff_16", "off_rating_est_ew16",
    "def_rating_est_ew16", "turnovers_16", "effective_fg_pct_16",
    "rebounds_16", "opponent_elo_pre_16", "back_to_back",
]

home_history = team_games.loc[team_games["home"] == 1, [
    "season", "game_date", "team", "opponent", *stat_history_cols,
]].rename(columns={
    "team": "home_team", "opponent": "away_team",
    **{c: f"home_{c}" for c in stat_history_cols},
})
away_history = team_games.loc[team_games["home"] == 0, [
    "season", "game_date", "team", "opponent", *stat_history_cols,
]].rename(columns={
    "team": "away_team", "opponent": "home_team",
    **{c: f"away_{c}" for c in stat_history_cols},
})

fixtures = fixtures.merge(home_history, on=keys, how="left", validate="one_to_one")
fixtures = fixtures.merge(away_history, on=keys, how="left", validate="one_to_one")

fixtures["X1_season_points_diff"] = (
    fixtures["home_season_points_pre"] - fixtures["away_season_points_pre"]
)
fixtures["X3_point_diff16"] = (
    fixtures["home_point_diff_16"] - fixtures["away_point_diff_16"]
)
fixtures["X4_off_rating_diff"] = (
    fixtures["home_off_rating_est_ew16"] - fixtures["away_off_rating_est_ew16"]
)
# Defensive rating is better when LOWER: positive X5 favours home.
fixtures["X5_def_rating_advantage"] = (
    fixtures["away_def_rating_est_ew16"] - fixtures["home_def_rating_est_ew16"]
)
fixtures["X6_turnovers_diff"] = (
    fixtures["home_turnovers_16"] - fixtures["away_turnovers_16"]
)
fixtures["X7_effective_fg_diff"] = (
    fixtures["home_effective_fg_pct_16"] - fixtures["away_effective_fg_pct_16"]
)
fixtures["X8_rebounds_diff"] = (
    fixtures["home_rebounds_16"] - fixtures["away_rebounds_16"]
)

opponent_strength_diff = (
    fixtures["home_opponent_elo_pre_16"] - fixtures["away_opponent_elo_pre_16"]
)
fixtures["X10_opponent_adjusted_diff16"] = (
    fixtures["X3_point_diff16"] + OPPONENT_ADJUSTMENT * opponent_strength_diff
)
fixtures["X11_home_b2b"] = fixtures["home_back_to_back"].astype("Int64")
fixtures["X12_away_b2b"] = fixtures["away_back_to_back"].astype("Int64")


# ============================================================
# 4. PREVIOUS-SEASON HEAD-TO-HEAD RECORD (X2)
# ============================================================

# All games against the named opponent in the previous season.
# Win share uses Laplace smoothing: (wins + 1) / (games + 2).
h2h = (
    team_games.groupby(["season_year", "team", "opponent"], as_index=False)
    .agg(wins=("win", "sum"), games=("win", "size"))
)
h2h["season_year"] += 1  # points to the following season
h2h = h2h.rename(columns={"team": "home_team", "opponent": "away_team"})

fixtures = fixtures.merge(
    h2h[["season_year", "home_team", "away_team", "wins", "games"]],
    on=["season_year", "home_team", "away_team"],
    how="left", validate="many_to_one",
)

# Neutral 0.5 if no previous-season meeting/data exists.
fixtures["X2_prev_season_h2h"] = (
    (fixtures["wins"].fillna(0) + 1.0) /
    (fixtures["games"].fillna(0) + 2.0)
)


# ============================================================
# 5. FINAL MATRIX, QUALITY CHECKS AND CSV OUTPUT
# ============================================================

FEATURE_COLS = [
    "X1_season_points_diff",
    "X2_prev_season_h2h",
    "X3_point_diff16",
    "X4_off_rating_diff",
    "X5_def_rating_advantage",
    "X6_turnovers_diff",
    "X7_effective_fg_diff",
    "X8_rebounds_diff",
    "X9_elo_diff",
    "X10_opponent_adjusted_diff16",
    "X11_home_b2b",
    "X12_away_b2b",
]

META_COLS = ["season", "game_date", "home_team", "away_team"]
OUTPUT_COLS = META_COLS + FEATURE_COLS + ["home_win"]
all_features = fixtures[OUTPUT_COLS].sort_values(
    ["game_date", "home_team", "away_team"]
).reset_index(drop=True)

if all_features[META_COLS].duplicated().any():
    raise ValueError("Duplicate fixtures in final matrix")
if len(all_features) != len(fixtures):
    raise ValueError("Row count mismatch in final matrix")
if not all_features["home_win"].isin([0, 1]).all():
    raise ValueError("Invalid response variable")
if not all_features[["X11_home_b2b", "X12_away_b2b"]].isin([0, 1]).all().all():
    raise ValueError("Invalid back-to-back covariate")

# CSV 1: all fixtures, with NA values when history isn't available.
all_path = OUT_DIR / "NBA_covariates_all.csv"
all_features.to_csv(all_path, index=False)

# CSV 2: complete cases suitable for algorithms requiring no missing Xs.
complete = all_features.dropna(subset=FEATURE_COLS).reset_index(drop=True)
complete_path = OUT_DIR / "NBA_covariates_complete.csv"
complete.to_csv(complete_path, index=False)

# CSV 3: explicit X matrix, same row order as the complete-case CSV.
x_path = OUT_DIR / "NBA_X_matrix.csv"
complete[FEATURE_COLS].to_csv(x_path, index=False)

print("\nCOVARIATE MATRIX SUMMARY")
print(f"All fixtures: {len(all_features):,}")
print(f"Complete fixtures: {len(complete):,}")
print(f"Number of covariates: {len(FEATURE_COLS)}")
print("\nMissing values by covariate (full dataset):")
print(all_features[FEATURE_COLS].isna().sum().to_string())
print("\nComplete fixtures by season:")
print(complete.groupby("season").size().to_string())
print("\nX matrix preview:")
print(complete[FEATURE_COLS].head(5).round(3).to_string(index=False))
print("\nFiles saved:")
print(all_path)
print(complete_path)
print(x_path)
print("\nIMPORTANT: Split train/validation/test chronologically before modelling.")
print("Do not fit scalers, imputers or feature selection on held-out seasons.")


# ============================================================
# 6. FINAL COVARIATE MATRIX VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("SECTION 6: MATRIX VALIDATION")
print("=" * 60)

# Number of fixtures and covariates
print("\nTotal fixtures:", len(all_features))
print("Complete fixtures:", len(complete))
print("Number of covariates:", len(FEATURE_COLS))

# Check for duplicate fixtures
duplicates = all_features.duplicated(
    subset=["season", "game_date", "home_team", "away_team"]
).sum()

print("\nDuplicate fixtures:", duplicates)

# Check missing values
print("\nMissing values by covariate:")
print(
    all_features[FEATURE_COLS]
    .isna()
    .sum()
    .to_string()
)

# Check for infinite numerical values
infinite_values = np.isinf(
    all_features[FEATURE_COLS].to_numpy(dtype=float)
).sum()

print("\nInfinite values:", infinite_values)

# Check our binary back-to-back covariates
print("\nHome back-to-back values:")
print(
    all_features["X11_home_b2b"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nAway back-to-back values:")
print(
    all_features["X12_away_b2b"]
    .value_counts(dropna=False)
    .to_string()
)

# Number of complete fixtures in each season
print("\nComplete fixtures by season:")
print(
    complete.groupby("season")
    .size()
    .to_string()
)

# Verify response and binary covariates
assert duplicates == 0, "Duplicate fixtures detected"

assert infinite_values == 0, "Infinite values detected"

assert complete["home_win"].isin([0, 1]).all()

assert complete["X11_home_b2b"].isin([0, 1]).all()

assert complete["X12_away_b2b"].isin([0, 1]).all()

assert len(complete) > 0, "No complete fixtures available"

print("\nMATRIX VALIDATION PASSED")


# ============================================================
# 7. CORRELATION AND MULTICOLLINEARITY ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("SECTION 7: CORRELATION ANALYSIS")
print("=" * 60)

# Diagnostics use TRAINING SEASONS ONLY.
# Do not calculate these from validation or test seasons.

train_features = complete[
    complete["season"].isin([
        "2023-24",
        "2024-25"
    ])
].copy()

X_train = train_features[FEATURE_COLS].astype(float)

print("\nTraining fixtures:", len(X_train))

if X_train.empty:
    raise ValueError("No training fixtures available")

# ------------------------------------------------------------
# 7.1 PEARSON CORRELATION MATRIX
# ------------------------------------------------------------

correlation_matrix = X_train.corr()

print("\nPEARSON CORRELATION MATRIX")
print(
    correlation_matrix.round(3).to_string()
)

# Save correlation matrix for Excel
correlation_path = OUT_DIR / "NBA_correlation_matrix.csv"

correlation_matrix.to_csv(correlation_path)


# ------------------------------------------------------------
# 7.2 IDENTIFY HIGHLY CORRELATED COVARIATES
# ------------------------------------------------------------

high_correlations = []

for i in range(len(FEATURE_COLS)):

    for j in range(i + 1, len(FEATURE_COLS)):

        col1 = FEATURE_COLS[i]
        col2 = FEATURE_COLS[j]

        r = correlation_matrix.loc[col1, col2]

        if pd.notna(r) and abs(r) >= 0.80:

            high_correlations.append({
                "Covariate 1": col1,
                "Covariate 2": col2,
                "Correlation": r
            })

high_correlations_df = pd.DataFrame(
    high_correlations,
    columns=[
        "Covariate 1",
        "Covariate 2",
        "Correlation"
    ]
)

if not high_correlations_df.empty:

    high_correlations_df = (
        high_correlations_df
        .sort_values(
            "Correlation",
            key=lambda x: x.abs(),
            ascending=False
        )
    )

    print("\nHIGH CORRELATIONS (ABSOLUTE VALUE >= 0.80)")
    print(
        high_correlations_df.round(4).to_string(
            index=False
        )
    )

else:
    print("\nNo correlations above 0.80 found.")

high_correlations_df.to_csv(
    OUT_DIR / "NBA_high_correlations.csv",
    index=False
)


# ------------------------------------------------------------
# 7.3 VARIANCE INFLATION FACTORS
# ------------------------------------------------------------

# VIF is calculated by regressing each covariate
# on all the other covariates, including an intercept.

vif_results = []

for target_col in FEATURE_COLS:

    other_cols = [
        col for col in FEATURE_COLS
        if col != target_col
    ]

    y_vif = X_train[target_col].to_numpy()

    other_values = X_train[
        other_cols
    ].to_numpy()

    # Add intercept
    design = np.column_stack([
        np.ones(len(X_train)),
        other_values
    ])

    # Least-squares auxiliary regression
    coefficients, _, _, _ = np.linalg.lstsq(
        design,
        y_vif,
        rcond=None
    )

    predictions = design @ coefficients

    ss_res = np.sum(
        (y_vif - predictions) ** 2
    )

    ss_tot = np.sum(
        (y_vif - y_vif.mean()) ** 2
    )

    if ss_tot == 0:
        vif = np.inf
    else:
        r_squared = 1 - ss_res / ss_tot
        vif = 1 / (1 - r_squared) if r_squared < 1 else np.inf

    vif_results.append({
        "Covariate": target_col,
        "VIF": vif
    })

vif_table = pd.DataFrame(vif_results)

vif_table = vif_table.sort_values(
    "VIF",
    ascending=False)

print("\nVARIANCE INFLATION FACTORS")
print(
    vif_table.round(3).to_string(index=False))

vif_table.to_csv(
    OUT_DIR / "NBA_VIF_results.csv",
    index=False)

# ------------------------------------------------------------
# 7.4 FINAL SUMMARY
# ------------------------------------------------------------

print("\nDAY 3 FINAL SUMMARY")
print("Covariates constructed:", len(FEATURE_COLS))
print("Complete matches:", len(complete))
print("Training matches for correlation:", len(X_train))
print("\nAdditional CSV files created:")
print(correlation_path)
print(OUT_DIR / "NBA_high_correlations.csv")
print(OUT_DIR / "NBA_VIF_results.csv")

