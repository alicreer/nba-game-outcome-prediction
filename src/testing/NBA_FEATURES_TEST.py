# ============================================================
# 1. IMPORT LIBRARIES AND DATA
# ============================================================
import pandas as pd
import sqlite3
conn = sqlite3.connect("data/nba_games.db")
games = pd.read_sql_query("SELECT * FROM games", conn)
conn.close()

games["game_date"] = pd.to_datetime(games["game_date"])
games = games.sort_values(["game_date", "team"]).reset_index(drop=True)

# ============================================================
# 2. COMPARE 5 AND 10 GAME AVERAGES
# ============================================================

games = games.sort_values(["team", "game_date"]).copy()

# Average points scored over previous 5 games
games["points_avg5"] = (games.groupby("team")["points"]
    .transform(lambda x: x.shift(1).rolling(5).mean()))

# Average points scored over previous 10 games
games["points_avg10"] = (games.groupby("team")["points"]
    .transform(lambda x: x.shift(1).rolling(10).mean()))

print(games[["team", "game_date", "points", "points_avg5", "points_avg10"]
    ].dropna().head(15))

games = games.sort_values(["team", "season", "game_date"]).copy()
games["points_season_avg"] = (
    games.groupby(["team", "season"])["points"]
    .transform(lambda x: x.shift(1).expanding().mean()))

# ============================================================
# 3. LINEAR REGRESSION: COMPARING 3 METHODS
# ============================================================

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Covariates to compare
covariates = ["points_avg5","points_avg10","points_season_avg"]
data = games.dropna(subset=covariates).copy()
train = data[data["season"].isin(["2022-23","2023-24","2024-25"])]

# Validation data: 2025-26 season
valid = data[data["season"] == "2025-26"]

# Actual points scored in each game
y_train = train["points"]
y_valid = valid["points"]

# Store results
results = []

# Fit and evaluate each regression model
for col in covariates:

    model = LinearRegression()

    model.fit(train[[col]], y_train)

    predictions = model.predict(valid[[col]])

    mae = mean_absolute_error(y_valid, predictions)
    r2 = r2_score(y_valid, predictions)

    results.append({
        "Model": col,
        "MAE": round(mae, 3),
        "R2": round(r2, 3)})

# Display comparison table
results_df = pd.DataFrame(results)
print("\nLINEAR REGRESSION COMPARISON")
print(results_df.to_string(index=False))

# Identify model with lowest MAE
best = results_df.loc[results_df["MAE"].idxmin()]
print("\nBest model by MAE:", best["Model"])


# ============================================================
# 4. TEST 2: PREVIOUS SEASON HEAD-TO-HEAD RESULTS
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Create one row per NBA match
fixtures = games[games["home"] == 1].copy()

fixtures = fixtures[
    ["season", "game_date", "team", "opponent", "result"]
].rename(columns={
    "team": "home_team",
    "opponent": "away_team"
})

fixtures["home_win"] = (fixtures["result"] == "W").astype(int)

# Record results from the home team's perspective
home_history = fixtures[
    ["season", "home_team", "away_team", "home_win"]
].copy()

home_history.columns = ["season", "team", "opponent", "win"]

# Record results from the away team's perspective
away_history = fixtures[
    ["season", "away_team", "home_team", "home_win"]
].copy()

away_history.columns = ["season", "team", "opponent", "win"]
away_history["win"] = 1 - away_history["win"]

# Combine both perspectives
history = pd.concat(
    [home_history, away_history],
    ignore_index=True
)

seasons = [
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26"
]

datasets = []

# Compare each season with the immediately preceding season
for i in range(1, len(seasons)):

    current_season = seasons[i]
    previous_season = seasons[i - 1]

    previous = history[
        history["season"] == previous_season
    ]

    # Calculate previous-season head-to-head wins and games
    h2h = previous.groupby(
        ["team", "opponent"]
    )["win"].agg(["sum", "count"]).reset_index()

    h2h = h2h.rename(columns={
        "sum": "previous_wins",
        "count": "previous_games"
    })

    current = fixtures[
        fixtures["season"] == current_season
    ].copy()

    # Match historical results to current fixtures
    current = current.merge(
        h2h,
        left_on=["home_team", "away_team"],
        right_on=["team", "opponent"],
        how="left"
    )

    current["previous_wins"] = current["previous_wins"].fillna(0)
    current["previous_games"] = current["previous_games"].fillna(0)

    # Smoothed head-to-head win percentage
    current["h2h_win_rate"] = (
        (current["previous_wins"] + 1) /
        (current["previous_games"] + 2)
    )

    datasets.append(current)

h2h_data = pd.concat(datasets, ignore_index=True)


# ============================================================
# 5. TEST 2: LOGISTIC REGRESSION COMPARISON
# ============================================================

# Train on 2023-24 and 2024-25
train_h2h = h2h_data[h2h_data["season"].isin([
    "2023-24",
    "2024-25"
])]

# Validate on 2025-26
valid_h2h = h2h_data[
    h2h_data["season"] == "2025-26"
]

# Covariate and response
X_train_h2h = train_h2h[["h2h_win_rate"]]
X_valid_h2h = valid_h2h[["h2h_win_rate"]]

y_train_h2h = train_h2h["home_win"]
y_valid_h2h = valid_h2h["home_win"]

# Baseline: overall home-win probability
baseline = DummyClassifier(strategy="prior")
baseline.fit(X_train_h2h, y_train_h2h)

# Logistic regression using previous-season head-to-head history
h2h_model = LogisticRegression()
h2h_model.fit(X_train_h2h, y_train_h2h)

results_h2h = []

# Compare both models
for name, fitted_model in [
    ("Home advantage baseline", baseline),
    ("Previous-season H2H", h2h_model)]:
    probabilities = fitted_model.predict_proba(X_valid_h2h)[:, 1]
    predictions = fitted_model.predict(X_valid_h2h)
    results_h2h.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_valid_h2h, predictions), 3),
        "ROC-AUC": round(roc_auc_score(y_valid_h2h, probabilities), 3),
        "Log Loss": round(log_loss(y_valid_h2h, probabilities), 3)
    })

# Display results
print("\nPREVIOUS-SEASON HEAD-TO-HEAD TEST")
print(pd.DataFrame(results_h2h).to_string(index=False))

print("\nValidation games:", len(valid_h2h))

print(
    "Games with previous-season meetings:",
    (valid_h2h["previous_games"] > 0).sum())

print(
    "H2H regression coefficient:",
    round(h2h_model.coef_[0][0], 4))



# ============================================================
# 6. TEST 3: RECENT POINT DIFFERENCE (10-20 GAMES)
# ============================================================

# Sort games chronologically for each team
games = games.sort_values(
    ["team", "game_date"]
).copy()

# Calculate rolling point differences from 10 to 20 games
for n in range(10, 21):

    games[f"point_diff_avg{n}"] = (
        games.groupby("team")["point_diff"]
        .transform(lambda x: x.shift(1).rolling(n).mean())
    )

# Separate home and away records
home = games[games["home"] == 1].copy()
away = games[games["home"] == 0].copy()

# Rename team columns
home = home.rename(columns={
    "team": "home_team",
    "opponent": "away_team"
})

away = away.rename(columns={
    "team": "away_team",
    "opponent": "home_team"
})

# Rolling average column names
rolling_cols = [
    f"point_diff_avg{n}" for n in range(10, 21)
]

# Keep required columns
home = home[
    ["season", "game_date", "home_team",
     "away_team", "result"] + rolling_cols
].copy()

away = away[
    ["season", "game_date", "home_team",
     "away_team"] + rolling_cols
].copy()

# Rename rolling averages
home = home.rename(columns={
    col: f"home_{col}" for col in rolling_cols
})

away = away.rename(columns={
    col: f"away_{col}" for col in rolling_cols
})

# Combine both teams into one row per fixture
point_diff_data = home.merge(
    away,
    on=["season", "game_date", "home_team", "away_team"],
    how="inner"
)

# Response variable: 1 = home win, 0 = away win
point_diff_data["home_win"] = (
    point_diff_data["result"] == "W"
).astype(int)

# Calculate relative point differences for each window
for n in range(10, 21):

    point_diff_data[f"diff{n}"] = (
        point_diff_data[f"home_point_diff_avg{n}"] -
        point_diff_data[f"away_point_diff_avg{n}"]
    )

# Use the same fixtures for every model
diff_cols = [f"diff{n}" for n in range(10, 21)]

point_diff_data = point_diff_data.dropna(
    subset=diff_cols
).copy()

print("\nPOINT DIFFERENCE DATASET")
print("Fixtures available:", len(point_diff_data))


# ============================================================
# 7. TEST 3: LOGISTIC REGRESSION (10-20 GAMES)
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Training seasons
train_diff = point_diff_data[
    point_diff_data["season"].isin([
        "2022-23", "2023-24", "2024-25"
    ])
]

# Validation season
valid_diff = point_diff_data[
    point_diff_data["season"] == "2025-26"
]

# Response variable
y_train_diff = train_diff["home_win"]
y_valid_diff = valid_diff["home_win"]

results_diff = []

# Baseline: historical home-win frequency
baseline_diff = DummyClassifier(strategy="prior")

baseline_diff.fit(
    train_diff[["diff10"]],
    y_train_diff
)

baseline_prob = baseline_diff.predict_proba(
    valid_diff[["diff10"]]
)[:, 1]

baseline_pred = baseline_diff.predict(
    valid_diff[["diff10"]]
)

results_diff.append({
    "Model": "Home advantage baseline",
    "Window": 0,
    "Accuracy": accuracy_score(y_valid_diff, baseline_pred),
    "ROC-AUC": roc_auc_score(y_valid_diff, baseline_prob),
    "Log Loss": log_loss(y_valid_diff, baseline_prob)
})

# Test all rolling windows from 10 to 20 games
for n in range(10, 21):

    col = f"diff{n}"

    model = LogisticRegression()

    model.fit(train_diff[[col]], y_train_diff)

    probabilities = model.predict_proba(
        valid_diff[[col]]
    )[:, 1]

    predictions = model.predict(
        valid_diff[[col]]
    )

    results_diff.append({
        "Model": f"{n}-game point difference",
        "Window": n,
        "Accuracy": accuracy_score(y_valid_diff, predictions),
        "ROC-AUC": roc_auc_score(y_valid_diff, probabilities),
        "Log Loss": log_loss(y_valid_diff, probabilities)
    })

# Create comparison table
results_df = pd.DataFrame(results_diff)

print("\nPOINT DIFFERENCE COMPARISON: 10-20 GAMES")
print(
    results_df[
        ["Model", "Accuracy", "ROC-AUC", "Log Loss"]
    ].round(4).to_string(index=False)
)

print("\nValidation fixtures:", len(valid_diff))

# Identify best window by lowest log loss
rolling_results = results_df[
    results_df["Window"] > 0
]

best_model = rolling_results.loc[
    rolling_results["Log Loss"].idxmin()
]

print("\nBEST ROLLING WINDOW BY LOG LOSS")
print("Window:", int(best_model["Window"]), "games")
print("Accuracy:", round(best_model["Accuracy"], 4))
print("ROC-AUC:", round(best_model["ROC-AUC"], 4))
print("Log Loss:", round(best_model["Log Loss"], 4))




# ============================================================
# 8. TEST 4B: OFFENSIVE AND DEFENSIVE RATING WEIGHTS
# ============================================================

import numpy as np

games = games.sort_values(["team", "game_date"]).copy()

window = 16
alphas = [0.05, 0.075, 0.10, 0.125, 0.15, 0.20]

rating_cols = []

# Equal-weighted and exponentially weighted averages
for col in ["off_rating_est", "def_rating_est"]:

    equal_col = f"{col}_equal"

    games[equal_col] = (
        games.groupby("team")[col]
        .transform(lambda x: x.shift(1).rolling(window).mean())
    )

    rating_cols.append(equal_col)

    for alpha in alphas:

        name = f"{col}_alpha_{alpha}"

        weights = (1 - alpha) ** np.arange(
            window - 1, -1, -1
        )
        weights = weights / weights.sum()

        games[name] = (
            games.groupby("team")[col]
            .transform(
                lambda x: x.shift(1).rolling(window).apply(
                    lambda values: np.dot(values, weights),
                    raw=True
                )
            )
        )

        rating_cols.append(name)

# Home and away records
home_rating = games[games["home"] == 1].copy()
away_rating = games[games["home"] == 0].copy()

home_rating = home_rating.rename(columns={
    "team": "home_team",
    "opponent": "away_team"
})

away_rating = away_rating.rename(columns={
    "team": "away_team",
    "opponent": "home_team"
})

home_rating = home_rating[
    ["season", "game_date", "home_team",
     "away_team", "result"] + rating_cols
].copy()

away_rating = away_rating[
    ["season", "game_date", "home_team",
     "away_team"] + rating_cols
].copy()

home_rating = home_rating.rename(columns={
    col: f"home_{col}" for col in rating_cols
})

away_rating = away_rating.rename(columns={
    col: f"away_{col}" for col in rating_cols
})

rating_data = home_rating.merge(
    away_rating,
    on=["season", "game_date", "home_team", "away_team"],
    how="inner",
    validate="one_to_one"
)

rating_data["home_win"] = (
    rating_data["result"] == "W"
).astype(int)

# Construct home-versus-away rating differences
feature_cols = []

for method in ["equal"] + [f"alpha_{a}" for a in alphas]:

    off_col = f"off_diff_{method}"
    def_col = f"def_diff_{method}"

    rating_data[off_col] = (
        rating_data[f"home_off_rating_est_{method}"] -
        rating_data[f"away_off_rating_est_{method}"]
    )

    rating_data[def_col] = (
        rating_data[f"away_def_rating_est_{method}"] -
        rating_data[f"home_def_rating_est_{method}"]
    )

    feature_cols.extend([off_col, def_col])

# Same fixtures for every comparison
rating_data = rating_data.dropna(
    subset=feature_cols
).copy()

print("\nRATING DATASET")
print("Fixtures available:", len(rating_data))


# ============================================================
# 9. TEST 4B: LOGISTIC REGRESSION ALPHA COMPARISON
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

train_rating = rating_data[
    rating_data["season"].isin([
        "2022-23", "2023-24", "2024-25"
    ])
]

valid_rating = rating_data[
    rating_data["season"] == "2025-26"
]

y_train_rating = train_rating["home_win"]
y_valid_rating = valid_rating["home_win"]

results_rating = []

# Home-win baseline
baseline = DummyClassifier(strategy="prior")
baseline.fit(
    train_rating[["off_diff_equal"]],
    y_train_rating
)

# Compare offensive and defensive models independently
experiments = [
    ("Offensive", "off_diff_equal"),
    ("Defensive", "def_diff_equal")
]

for alpha in alphas:
    experiments.extend([
        (f"Offensive alpha={alpha}", f"off_diff_alpha_{alpha}"),
        (f"Defensive alpha={alpha}", f"def_diff_alpha_{alpha}")
    ])

# Evaluate baseline
baseline_probs = baseline.predict_proba(
    valid_rating[["off_diff_equal"]]
)[:, 1]

baseline_preds = baseline.predict(
    valid_rating[["off_diff_equal"]]
)

results_rating.append({
    "Model": "Home advantage baseline",
    "Accuracy": accuracy_score(y_valid_rating, baseline_preds),
    "ROC-AUC": roc_auc_score(y_valid_rating, baseline_probs),
    "Log Loss": log_loss(y_valid_rating, baseline_probs)
})

# Evaluate every rating model
for name, col in experiments:

    model = LogisticRegression(max_iter=1000)
    model.fit(train_rating[[col]], y_train_rating)

    probabilities = model.predict_proba(
        valid_rating[[col]]
    )[:, 1]

    predictions = model.predict(
        valid_rating[[col]]
    )

    results_rating.append({
        "Model": name,
        "Accuracy": accuracy_score(y_valid_rating, predictions),
        "ROC-AUC": roc_auc_score(y_valid_rating, probabilities),
        "Log Loss": log_loss(y_valid_rating, probabilities)
    })

results_rating_df = pd.DataFrame(results_rating)

print("\nOFFENSIVE AND DEFENSIVE ALPHA COMPARISON")
print(results_rating_df.round(4).to_string(index=False))

print("\nValidation fixtures:", len(valid_rating))

# Best offensive model
off_results = results_rating_df[
    results_rating_df["Model"].str.startswith("Offensive")
]

best_off = off_results.loc[off_results["Log Loss"].idxmin()]

# Best defensive model
def_results = results_rating_df[
    results_rating_df["Model"].str.startswith("Defensive")
]

best_def = def_results.loc[def_results["Log Loss"].idxmin()]

print("\nBEST OFFENSIVE MODEL:", best_off["Model"])
print("Log Loss:", round(best_off["Log Loss"], 4))

print("\nBEST DEFENSIVE MODEL:", best_def["Model"])
print("Log Loss:", round(best_def["Log Loss"], 4))

# ============================================================
# 10. TEST 5: SHOOTING, REBOUNDING AND PLAYMAKING
# ============================================================

import numpy as np
import statsmodels.api as sm

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Statistics to investigate
stats_cols = [
    "field_goals_made",
    "field_goal_attempts",
    "field_goal_pct",
    "three_point_makes",
    "three_point_attempts",
    "three_point_pct",
    "free_throws_made",
    "free_throw_attempts",
    "effective_fg_pct",
    "offensive_rebounds",
    "defensive_rebounds",
    "rebounds",
    "assists",
    "steals",
    "blocks",
    "turnovers"
]

# Sort all historical team games chronologically
games = games.sort_values(
    ["team", "game_date"]
).copy()

window = 16

# Calculate previous 16-game averages for each statistic
for col in stats_cols:

    games[f"{col}_avg16"] = (
        games.groupby("team")[col]
        .transform(
            lambda x: x.shift(1).rolling(window).mean()
        )
    )

rolling_cols = [
    f"{col}_avg16" for col in stats_cols
]

# Separate home and away teams
home_stats = games[games["home"] == 1].copy()
away_stats = games[games["home"] == 0].copy()

home_stats = home_stats.rename(columns={
    "team": "home_team",
    "opponent": "away_team"
})

away_stats = away_stats.rename(columns={
    "team": "away_team",
    "opponent": "home_team"
})

# Keep relevant columns
home_stats = home_stats[
    ["season", "game_date", "home_team",
     "away_team", "result"] + rolling_cols
].copy()

away_stats = away_stats[
    ["season", "game_date", "home_team",
     "away_team"] + rolling_cols
].copy()

# Rename rolling columns
home_stats = home_stats.rename(columns={
    col: f"home_{col}" for col in rolling_cols
})

away_stats = away_stats.rename(columns={
    col: f"away_{col}" for col in rolling_cols
})

# Create one row per fixture
stats_data = home_stats.merge(
    away_stats,
    on=["season", "game_date", "home_team", "away_team"],
    how="inner",
    validate="one_to_one"
)

# Response variable
stats_data["home_win"] = (
    stats_data["result"] == "W"
).astype(int)

# Create home-minus-away differences
feature_cols = []

for col in stats_cols:

    feature = f"diff_{col}"

    stats_data[feature] = (
        stats_data[f"home_{col}_avg16"] -
        stats_data[f"away_{col}_avg16"]
    )

    feature_cols.append(feature)

# Use the same games for every statistic
stats_data = stats_data.dropna(
    subset=feature_cols
).copy()

print("\nSHOOTING AND PLAYMAKING DATASET")
print("Fixtures available:", len(stats_data))


# ============================================================
# 11. TEST 5: INDIVIDUAL LOGISTIC REGRESSION TESTS
# ============================================================

# Training seasons
train_stats = stats_data[
    stats_data["season"].isin([
        "2022-23", "2023-24", "2024-25"
    ])
]

# Validation season
valid_stats = stats_data[
    stats_data["season"] == "2025-26"
]

y_train_stats = train_stats["home_win"]
y_valid_stats = valid_stats["home_win"]

results_stats = []

# Baseline
baseline_stats = DummyClassifier(strategy="prior")

baseline_stats.fit(
    train_stats[[feature_cols[0]]],
    y_train_stats
)

baseline_prob = baseline_stats.predict_proba(
    valid_stats[[feature_cols[0]]]
)[:, 1]

baseline_pred = baseline_stats.predict(
    valid_stats[[feature_cols[0]]]
)

results_stats.append({
    "Statistic": "Home advantage baseline",
    "Coefficient": np.nan,
    "P-value": np.nan,
    "Accuracy": accuracy_score(y_valid_stats, baseline_pred),
    "ROC-AUC": roc_auc_score(y_valid_stats, baseline_prob),
    "Log Loss": log_loss(y_valid_stats, baseline_prob)
})

# Test each statistic independently
for col, feature in zip(stats_cols, feature_cols):

    # Statistical logistic regression for coefficient and p-value
    X_sm = sm.add_constant(
        train_stats[[feature]],
        has_constant="add"
    )

    statistical_model = sm.Logit(
        y_train_stats, X_sm
    ).fit(disp=False)

    coefficient = statistical_model.params[feature]
    p_value = statistical_model.pvalues[feature]

    # Predictive logistic regression
    model = LogisticRegression(max_iter=1000)

    model.fit(
        train_stats[[feature]],
        y_train_stats
    )

    probabilities = model.predict_proba(
        valid_stats[[feature]]
    )[:, 1]

    predictions = model.predict(
        valid_stats[[feature]]
    )

    results_stats.append({
        "Statistic": col,
        "Coefficient": coefficient,
        "P-value": p_value,
        "Accuracy": accuracy_score(y_valid_stats, predictions),
        "ROC-AUC": roc_auc_score(y_valid_stats, probabilities),
        "Log Loss": log_loss(y_valid_stats, probabilities)
    })

# One full comparison table
results_stats_df = pd.DataFrame(results_stats)

print("\nSHOOTING, REBOUNDING AND PLAYMAKING COMPARISON")
print(
    results_stats_df.round(4).to_string(index=False)
)

print("\nValidation fixtures:", len(valid_stats))


# ============================================================
# 12. TEST 6: ELO RATINGS WITH SEASONAL ADJUSTMENTS
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Elo parameters to investigate
k_values = [10, 20, 40]
retention_values = [0.00, 0.50, 0.75, 1.00]

initial_elo = 1500
home_advantage = 65

# Use only completed seasons for this experiment
elo_games = games[
    games["season"].isin([
        "2022-23", "2023-24", "2024-25", "2025-26"
    ])
].copy()

# One row per fixture
elo_games = elo_games[elo_games["home"] == 1].copy()

elo_games = elo_games.sort_values(
    ["game_date", "team"]
).reset_index(drop=True)

# Create response variable
elo_games["home_win"] = (
    elo_games["result"] == "W"
).astype(int)


# Function to calculate historical Elo ratings
def calculate_elo(data, k, retention):

    ratings = {}
    current_season = None
    records = []

    for row in data.itertuples(index=False):

        # Reset ratings partially at each new season
        if row.season != current_season:

            if current_season is not None:
                ratings = {
                    team: initial_elo +
                    retention * (rating - initial_elo)
                    for team, rating in ratings.items()
                }

            current_season = row.season

        home_team = row.team
        away_team = row.opponent

        # Get ratings before the match
        home_elo = ratings.get(home_team, initial_elo)
        away_elo = ratings.get(away_team, initial_elo)

        # Expected probability of a home win
        expected_home = 1 / (
            1 + 10 ** (
                (away_elo - home_elo - home_advantage) / 400
            )
        )

        # Save pre-match Elo information
        records.append({
            "season": row.season,
            "game_date": row.game_date,
            "home_team": home_team,
            "away_team": away_team,
            "home_win": row.home_win,
            "elo_diff": home_elo - away_elo
        })

        # Update ratings only after recording pre-match values
        change = k * (row.home_win - expected_home)

        ratings[home_team] = home_elo + change
        ratings[away_team] = away_elo - change

    return pd.DataFrame(records)


# ============================================================
# 13. TEST 6: ELO MODEL COMPARISON
# ============================================================

# Build our existing 16-game point-difference covariate
# This serves as the benchmark for our Elo experiment

benchmark_games = games.sort_values(
    ["team", "game_date"]
).copy()

benchmark_games["avg_diff16"] = (
    benchmark_games.groupby("team")["point_diff"]
    .transform(lambda x: x.shift(1).rolling(16).mean())
)

# Home and away historical point differences
home_bench = benchmark_games[
    benchmark_games["home"] == 1
][["season", "game_date", "team", "opponent", "avg_diff16"]].copy()

away_bench = benchmark_games[
    benchmark_games["home"] == 0
][["season", "game_date", "team", "opponent", "avg_diff16"]].copy()

home_bench.columns = [
    "season", "game_date", "home_team",
    "away_team", "home_diff16"
]

away_bench.columns = [
    "season", "game_date", "away_team",
    "home_team", "away_diff16"
]

# Combine into match-level observations
benchmark = home_bench.merge(
    away_bench,
    on=["season", "game_date", "home_team", "away_team"],
    how="inner",
    validate="one_to_one"
)

benchmark["diff16"] = (
    benchmark["home_diff16"] - benchmark["away_diff16"]
)

# Only matches with a complete 16-game history
benchmark = benchmark.dropna(subset=["diff16"])

# Training and validation seasons
train_seasons = ["2023-24", "2024-25"]
validation_season = "2025-26"

results_elo = []


# Helper function for consistent model evaluation
def evaluate_model(model, X_valid, y_valid):

    probabilities = model.predict_proba(X_valid)[:, 1]
    predictions = model.predict(X_valid)

    return {
        "Accuracy": accuracy_score(y_valid, predictions),
        "ROC-AUC": roc_auc_score(y_valid, probabilities),
        "Log Loss": log_loss(y_valid, probabilities)
    }


# Evaluate every K and seasonal retention combination
for k in k_values:

    for retention in retention_values:

        elo_data = calculate_elo(
            elo_games,
            k=k,
            retention=retention
        )

        # Add the existing point-difference covariate
        model_data = elo_data.merge(
            benchmark[
                ["season", "game_date", "home_team",
                 "away_team", "diff16"]
            ],
            on=["season", "game_date", "home_team", "away_team"],
            how="inner",
            validate="one_to_one"
        )

        # Chronological training and validation
        train_elo = model_data[
            model_data["season"].isin(train_seasons)
        ]

        valid_elo = model_data[
            model_data["season"] == validation_season
        ]

        y_train = train_elo["home_win"]
        y_valid = valid_elo["home_win"]

        # Elo-only logistic regression
        elo_model = LogisticRegression(max_iter=1000)

        elo_model.fit(
            train_elo[["elo_diff"]],
            y_train
        )

        elo_scores = evaluate_model(
            elo_model,
            valid_elo[["elo_diff"]],
            y_valid
        )

        # Combined Elo + 16-game point difference
        combined_cols = ["elo_diff", "diff16"]

        combined_model = LogisticRegression(max_iter=1000)

        combined_model.fit(
            train_elo[combined_cols],
            y_train
        )

        combined_scores = evaluate_model(
            combined_model,
            valid_elo[combined_cols],
            y_valid
        )

        results_elo.append({
            "K": k,
            "Retention": retention,
            "Elo Accuracy": elo_scores["Accuracy"],
            "Elo ROC-AUC": elo_scores["ROC-AUC"],
            "Elo Log Loss": elo_scores["Log Loss"],
            "Combined Accuracy": combined_scores["Accuracy"],
            "Combined ROC-AUC": combined_scores["ROC-AUC"],
            "Combined Log Loss": combined_scores["Log Loss"]
        })


# ============================================================
# 13.1 BASELINE AND POINT DIFFERENCE BENCHMARKS
# ============================================================

train_bench = model_data[
    model_data["season"].isin(train_seasons)
]

valid_bench = model_data[
    model_data["season"] == validation_season
]

y_train_bench = train_bench["home_win"]
y_valid_bench = valid_bench["home_win"]

# Home-win baseline
baseline_elo = DummyClassifier(strategy="prior")

baseline_elo.fit(
    train_bench[["diff16"]],
    y_train_bench
)

baseline_scores = evaluate_model(
    baseline_elo,
    valid_bench[["diff16"]],
    y_valid_bench
)

# Our existing 16-game point-difference model
point_model = LogisticRegression(max_iter=1000)

point_model.fit(
    train_bench[["diff16"]],
    y_train_bench
)

point_scores = evaluate_model(
    point_model,
    valid_bench[["diff16"]],
    y_valid_bench
)


# ============================================================
# 13.2 DISPLAY RESULTS
# ============================================================

print("\nELO BASELINE COMPARISON")

baseline_table = pd.DataFrame([
    {"Model": "Home advantage baseline", **baseline_scores},
    {"Model": "16-game point difference", **point_scores}
])

print(baseline_table.round(4).to_string(index=False))

print("\nELO PARAMETER COMPARISON")

results_elo_df = pd.DataFrame(results_elo)

print(results_elo_df.round(4).to_string(index=False))

print("\nValidation fixtures:", len(valid_bench))


# ============================================================
# 14. TEST 7: OPPONENT-ADJUSTED PERFORMANCE
# ============================================================

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Selected Elo parameters
K = 20
retention = 0.75
home_advantage = 65
initial_elo = 1500

window = 16

# Adjustment strengths to compare
adjustments = [0.00, 0.01, 0.02, 0.03, 0.04,
               0.05, 0.075, 0.10]

seasons = [
    "2022-23", "2023-24", "2024-25", "2025-26"
]

# One row per completed fixture
fixtures_adj = games[
    (games["home"] == 1) &
    (games["season"].isin(seasons))
].copy()

fixtures_adj = fixtures_adj.sort_values(
    ["game_date", "team"]
).reset_index(drop=True)

ratings = {}
current_season = None

history_records = []
fixture_records = []

# Calculate pre-match Elo ratings chronologically
for row in fixtures_adj.itertuples(index=False):

    if row.season != current_season:

        if current_season is not None:
            ratings = {
                team: initial_elo + retention * (rating - initial_elo)
                for team, rating in ratings.items()
            }

        current_season = row.season

    home_team = row.team
    away_team = row.opponent

    home_elo = ratings.get(home_team, initial_elo)
    away_elo = ratings.get(away_team, initial_elo)

    home_win = int(row.result == "W")

    expected_home = 1 / (
        1 + 10 ** (
            (away_elo - home_elo - home_advantage) / 400
        )
    )

    # Each team's historical result and opponent strength
    history_records.append({
        "season": row.season,
        "game_date": row.game_date,
        "team": home_team,
        "opponent": away_team,
        "point_diff": row.point_diff,
        "opponent_elo": away_elo
    })

    history_records.append({
        "season": row.season,
        "game_date": row.game_date,
        "team": away_team,
        "opponent": home_team,
        "point_diff": -row.point_diff,
        "opponent_elo": home_elo
    })

    fixture_records.append({
        "season": row.season,
        "game_date": row.game_date,
        "home_team": home_team,
        "away_team": away_team,
        "home_win": home_win,
        "elo_diff": home_elo - away_elo
    })

    # Update Elo only after recording the game
    change = K * (home_win - expected_home)

    ratings[home_team] = home_elo + change
    ratings[away_team] = away_elo - change


# Historical team-game dataset
history_adj = pd.DataFrame(history_records)

history_adj = history_adj.sort_values(
    ["team", "game_date"]
).copy()

# Previous 16-game averages
for col in ["point_diff", "opponent_elo"]:

    history_adj[f"{col}_avg16"] = (
        history_adj.groupby("team")[col]
        .transform(
            lambda x: x.shift(1).rolling(window).mean()
        )
    )

# Home-team history
home_adj = history_adj[
    ["season", "game_date", "team", "opponent",
     "point_diff_avg16", "opponent_elo_avg16"]
].rename(columns={
    "team": "home_team",
    "opponent": "away_team",
    "point_diff_avg16": "home_raw16",
    "opponent_elo_avg16": "home_opponent_elo16"
})

# Away-team history
away_adj = history_adj[
    ["season", "game_date", "team", "opponent",
     "point_diff_avg16", "opponent_elo_avg16"]
].rename(columns={
    "team": "away_team",
    "opponent": "home_team",
    "point_diff_avg16": "away_raw16",
    "opponent_elo_avg16": "away_opponent_elo16"
})

# Match-level dataset
model_adj = pd.DataFrame(fixture_records)

keys = [
    "season", "game_date", "home_team", "away_team"
]

model_adj = model_adj.merge(
    home_adj,
    on=keys,
    how="left",
    validate="one_to_one"
)

model_adj = model_adj.merge(
    away_adj,
    on=keys,
    how="left",
    validate="one_to_one"
)

# Raw 16-game scoring-margin difference
model_adj["diff16"] = (
    model_adj["home_raw16"] -
    model_adj["away_raw16"]
)

# Difference in historical opponent strength
model_adj["opponent_strength_diff"] = (
    model_adj["home_opponent_elo16"] -
    model_adj["away_opponent_elo16"]
)

model_adj = model_adj.dropna(
    subset=["diff16", "opponent_strength_diff", "elo_diff"]
).copy()

# Create adjusted covariates for each adjustment strength
for c in adjustments:

    model_adj[f"adjusted_{c}"] = (
        model_adj["diff16"] +
        c * model_adj["opponent_strength_diff"]
    )

print("\nOPPONENT-ADJUSTED DATASET")
print("Fixtures available:", len(model_adj))


# ============================================================
# 15. TEST 7: ADJUSTMENT STRENGTH COMPARISON
# ============================================================

# Chronological training and validation
train_adj = model_adj[
    model_adj["season"].isin(["2023-24", "2024-25"])
]

valid_adj = model_adj[
    model_adj["season"] == "2025-26"
]

y_train_adj = train_adj["home_win"]
y_valid_adj = valid_adj["home_win"]

results_adj = []


# Helper function to evaluate models consistently
def test_adjustment_model(name, cols, adjustment):

    if name == "Home advantage baseline":
        model = DummyClassifier(strategy="prior")
    else:
        model = LogisticRegression(max_iter=1000)

    model.fit(train_adj[cols], y_train_adj)

    probabilities = model.predict_proba(
        valid_adj[cols]
    )[:, 1]

    predictions = model.predict(
        valid_adj[cols]
    )

    results_adj.append({
        "Adjustment": adjustment,
        "Model": name,
        "Accuracy": accuracy_score(
            y_valid_adj, predictions
        ),
        "ROC-AUC": roc_auc_score(
            y_valid_adj, probabilities
        ),
        "Log Loss": log_loss(
            y_valid_adj, probabilities
        )
    })


# Benchmark models
test_adjustment_model(
    "Home advantage baseline",
    ["diff16"],
    0.00
)

test_adjustment_model(
    "Raw point difference",
    ["diff16"],
    0.00
)

test_adjustment_model(
    "Elo + raw point difference",
    ["elo_diff", "diff16"],
    0.00
)


# Test each opponent adjustment strength
for c in adjustments:

    adjusted_col = f"adjusted_{c}"

    # Adjusted scoring margin alone
    test_adjustment_model(
        "Adjusted only",
        [adjusted_col],
        c
    )

    # Elo plus adjusted scoring margin
    test_adjustment_model(
        "Elo + adjusted",
        ["elo_diff", adjusted_col],
        c
    )

    # Elo + raw scoring margin + adjusted scoring margin
    test_adjustment_model(
        "Elo + raw + adjusted",
        ["elo_diff", "diff16", adjusted_col],
        c
    )


# Display all results
results_adj_df = pd.DataFrame(results_adj)

print("\nOPPONENT ADJUSTMENT STRENGTH COMPARISON")

print(
    results_adj_df.round(4).to_string(index=False)
)

print("\nValidation fixtures:", len(valid_adj))


# ============================================================
# 16. TEST 8: FATIGUE AND SCHEDULE CONGESTION
# ============================================================

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Use the same completed seasons as earlier experiments
fatigue_seasons = [
    "2022-23", "2023-24", "2024-25", "2025-26"
]

# Create chronological team-game history
fatigue_games = games[
    games["season"].isin(fatigue_seasons)
][["season", "team", "game_date"]].copy()

fatigue_games["game_date"] = pd.to_datetime(
    fatigue_games["game_date"]
).dt.normalize()

fatigue_games = fatigue_games.sort_values(
    ["team", "season", "game_date"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 16.1 REST DAYS AND BACK-TO-BACK GAMES
# ------------------------------------------------------------

# Previous game within the same season
fatigue_games["previous_game"] = (
    fatigue_games.groupby(["team", "season"])["game_date"]
    .shift(1)
)

# Calendar days since previous game
fatigue_games["rest_days"] = (
    fatigue_games["game_date"] -
    fatigue_games["previous_game"]
).dt.days

# For season openers, use a neutral maximum-rest value
# Cap long gaps at 7 calendar days
fatigue_games["rest_days"] = (
    fatigue_games["rest_days"]
    .fillna(7)
    .clip(lower=0, upper=7)
)

# Back-to-back: previous match was one calendar day ago
fatigue_games["back_to_back"] = (
    fatigue_games["rest_days"] == 1
).astype(int)


# ------------------------------------------------------------
# 16.2 GAMES PLAYED IN PREVIOUS SEVEN DAYS
# ------------------------------------------------------------

# Count previous games within a rolling seven-day interval,
# without including the current game.

fatigue_games["games_last7"] = 0

for (team, season), group in fatigue_games.groupby(
    ["team", "season"], sort=False
):

    dates = group["game_date"].values.astype(
        "datetime64[D]"
    )

    # Seven calendar days before each fixture
    window_starts = dates - np.timedelta64(7, "D")

    # First eligible historical game
    left = np.searchsorted(
        dates, window_starts, side="left"
    )

    # Current game is excluded
    previous_counts = np.arange(len(dates)) - left

    fatigue_games.loc[
        group.index, "games_last7"
    ] = previous_counts


# ------------------------------------------------------------
# 16.3 MERGE HOME AND AWAY FATIGUE INFORMATION
# ------------------------------------------------------------

# Start with our existing match-level dataset from Section 14
fatigue_model = model_adj.copy()

fatigue_model["game_date"] = pd.to_datetime(
    fatigue_model["game_date"]
).dt.normalize()

# Home team's pre-match schedule
home_fatigue = fatigue_games[
    ["season", "game_date", "team",
     "rest_days", "back_to_back", "games_last7"]
].rename(columns={
    "team": "home_team",
    "rest_days": "home_rest",
    "back_to_back": "home_b2b",
    "games_last7": "home_games7"
})

# Away team's pre-match schedule
away_fatigue = fatigue_games[
    ["season", "game_date", "team",
     "rest_days", "back_to_back", "games_last7"]
].rename(columns={
    "team": "away_team",
    "rest_days": "away_rest",
    "back_to_back": "away_b2b",
    "games_last7": "away_games7"
})

fatigue_model = fatigue_model.merge(
    home_fatigue,
    on=["season", "game_date", "home_team"],
    how="left",
    validate="one_to_one"
)

fatigue_model = fatigue_model.merge(
    away_fatigue,
    on=["season", "game_date", "away_team"],
    how="left",
    validate="one_to_one"
)

# Check that every fixture has both teams' schedule data
schedule_columns = [
    "home_rest", "away_rest",
    "home_b2b", "away_b2b",
    "home_games7", "away_games7"
]

missing_schedule = fatigue_model[
    schedule_columns
].isna().any(axis=1).sum()

print("\nFATIGUE DATA CHECK")
print("Fixtures without complete schedule data:",
      missing_schedule)

# Keep fixtures with complete data
fatigue_model = fatigue_model.dropna(
    subset=schedule_columns
).copy()


# ------------------------------------------------------------
# 16.4 CREATE EXPERIMENTAL FATIGUE COVARIATES
# ------------------------------------------------------------

# Positive: home team has more days since its previous game
fatigue_model["rest_diff"] = (
    fatigue_model["home_rest"] -
    fatigue_model["away_rest"]
)

# Positive: home team played more games in previous week
fatigue_model["congestion_diff"] = (
    fatigue_model["home_games7"] -
    fatigue_model["away_games7"]
)

# Inspect average values
print("\nAVERAGE SCHEDULE STATISTICS")

print(
    fatigue_model[
        ["home_rest", "away_rest",
         "home_b2b", "away_b2b",
         "home_games7", "away_games7"]
    ].mean().round(3)
)

print("\nTotal available fixtures:", len(fatigue_model))


# ============================================================
# 17. TEST 8: FATIGUE MODEL COMPARISON
# ============================================================

# Train on 2023-24 and 2024-25
train_fatigue = fatigue_model[
    fatigue_model["season"].isin(["2023-24", "2024-25"])
].copy()

# Validate on 2025-26
valid_fatigue = fatigue_model[
    fatigue_model["season"] == "2025-26"
].copy()

y_train_fatigue = train_fatigue["home_win"]
y_valid_fatigue = valid_fatigue["home_win"]

# Our original strong predictors
strength_cols = ["elo_diff", "diff16"]

# Opponent-adjusted variable selected in Experiment 7
adjusted_col = "adjusted_0.05"

# Fatigue covariate groups
rest_cols = ["rest_diff"]

b2b_cols = ["home_b2b", "away_b2b"]

congestion_cols = ["congestion_diff"]

all_fatigue_cols = (
    rest_cols + b2b_cols + congestion_cols
)

# All model comparisons use identical observations
experiments_fatigue = [
    (
        "Elo + point difference",
        strength_cols
    ),
    (
        "+ Rest difference",
        strength_cols + rest_cols
    ),
    (
        "+ Back-to-back indicators",
        strength_cols + b2b_cols
    ),
    (
        "+ Seven-day congestion",
        strength_cols + congestion_cols
    ),
    (
        "+ All fatigue measures",
        strength_cols + all_fatigue_cols
    ),
    (
        "+ Opponent adjustment + fatigue",
        strength_cols + [adjusted_col] + all_fatigue_cols
    )
]

fatigue_results = []

# Fit all models
for model_name, cols in experiments_fatigue:

    # Standardisation makes regularisation more comparable
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    model.fit(
        train_fatigue[cols],
        y_train_fatigue
    )

    probabilities = model.predict_proba(
        valid_fatigue[cols]
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    fatigue_results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(
            y_valid_fatigue, predictions
        ),
        "ROC-AUC": roc_auc_score(
            y_valid_fatigue, probabilities
        ),
        "Log Loss": log_loss(
            y_valid_fatigue, probabilities
        )
    })


# ------------------------------------------------------------
# 17.1 DISPLAY VALIDATION RESULTS
# ------------------------------------------------------------

fatigue_results_df = pd.DataFrame(fatigue_results)

print("\nFATIGUE MODEL COMPARISON")

print(
    fatigue_results_df.round(4).to_string(index=False)
)

print("\nTraining fixtures:", len(train_fatigue))
print("Validation fixtures:", len(valid_fatigue))


# ------------------------------------------------------------
# 17.2 ANALYSE FATIGUE COEFFICIENTS
# ------------------------------------------------------------

# Fit one model containing all fatigue variables
final_fatigue_cols = strength_cols + all_fatigue_cols

coefficient_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

coefficient_model.fit(
    train_fatigue[final_fatigue_cols],
    y_train_fatigue
)

coefficients = (
    coefficient_model.named_steps["logisticregression"]
    .coef_[0]
)

coefficient_table = pd.DataFrame({
    "Covariate": final_fatigue_cols,
    "Coefficient": coefficients
})

print("\nSTANDARDISED MODEL COEFFICIENTS")
print(
    coefficient_table.round(4).to_string(index=False)
)

# ============================================================
# 18. TEST 8: BACK-TO-BACK STATISTICAL SIGNIFICANCE
# ============================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

# Use training seasons only
b2b_data = fatigue_model[
    fatigue_model["season"].isin(["2023-24", "2024-25"])
].copy()

# Response: home team wins (1) or loses (0)
y_b2b = b2b_data["home_win"]

# Model with team strength and both back-to-back indicators
full_cols = [
    "elo_diff",
    "diff16",
    "home_b2b",
    "away_b2b"
]

X_full = sm.add_constant(
    b2b_data[full_cols],
    has_constant="add"
)

full_model = sm.Logit(y_b2b, X_full).fit(disp=False)

print("\nBACK-TO-BACK LOGISTIC REGRESSION")
print(full_model.summary())


# ------------------------------------------------------------
# 18.1 INDIVIDUAL WALD TESTS
# ------------------------------------------------------------

ci = full_model.conf_int()

results_b2b = pd.DataFrame({
    "Coefficient": full_model.params,
    "Std Error": full_model.bse,
    "P-value": full_model.pvalues,
    "CI Lower": ci[0],
    "CI Upper": ci[1]
})

results_b2b = results_b2b.loc[
    ["home_b2b", "away_b2b"]
]

results_b2b["Significant 5%"] = (
    results_b2b["P-value"] < 0.05
)

print("\nINDIVIDUAL BACK-TO-BACK SIGNIFICANCE")
print(results_b2b.round(5).to_string())


# ------------------------------------------------------------
# 18.2 JOINT LIKELIHOOD RATIO TEST
# ------------------------------------------------------------

# Reduced model: no back-to-back indicators
reduced_cols = ["elo_diff", "diff16"]

X_reduced = sm.add_constant(
    b2b_data[reduced_cols],
    has_constant="add"
)

reduced_model = sm.Logit(
    y_b2b, X_reduced
).fit(disp=False)

# Likelihood ratio test statistic
LR = 2 * (
    full_model.llf - reduced_model.llf
)

# Two restrictions: home_b2b = away_b2b = 0
df = 2

p_joint = chi2.sf(LR, df)

print("\nJOINT LIKELIHOOD RATIO TEST")
print("LR statistic:", round(LR, 5))
print("Degrees of freedom:", df)
print("P-value:", round(p_joint, 6))

if p_joint < 0.05:
    print("Result: Reject H0 at the 5% level.")
    print("Back-to-back indicators are jointly significant.")
else:
    print("Result: Do not reject H0 at the 5% level.")
    print("Insufficient evidence of a joint back-to-back effect.")


# ------------------------------------------------------------
# 18.3 ODDS RATIOS
# ------------------------------------------------------------

odds_table = pd.DataFrame({
    "Covariate": ["home_b2b", "away_b2b"],
    "Odds Ratio": np.exp(
        full_model.params[["home_b2b", "away_b2b"]]
    ).values,
    "Lower 95%": np.exp(
        ci.loc[["home_b2b", "away_b2b"], 0]
    ).values,
    "Upper 95%": np.exp(
        ci.loc[["home_b2b", "away_b2b"], 1]
    ).values
})

print("\nBACK-TO-BACK ODDS RATIOS")
print(odds_table.round(4).to_string(index=False))


# ============================================================
# 19. TEST 9: TEAM MOMENTUM AND PERFORMANCE TRENDS
# ============================================================

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Historical team-game records
momentum_games = games[
    games["season"].isin([
        "2022-23", "2023-24", "2024-25", "2025-26"
    ])
].copy()

momentum_games["game_date"] = pd.to_datetime(
    momentum_games["game_date"]
).dt.normalize()

momentum_games = momentum_games.sort_values(
    ["team", "game_date"]
).reset_index(drop=True)

momentum_games["win"] = (
    momentum_games["result"] == "W"
).astype(int)


# ------------------------------------------------------------
# 19.1 SHORT-TERM VERSUS LONG-TERM PERFORMANCE
# ------------------------------------------------------------

# Calculate previous 5 and 16-game scoring margins
for window in [5, 16]:

    momentum_games[f"margin_{window}"] = (
        momentum_games.groupby("team")["point_diff"]
        .transform(
            lambda x: x.shift(1).rolling(window).mean()
        )
    )

# Positive = recent performance better than longer-term form
momentum_games["short_momentum"] = (
    momentum_games["margin_5"] -
    momentum_games["margin_16"]
)


# ------------------------------------------------------------
# 19.2 LINEAR PERFORMANCE TRENDS
# ------------------------------------------------------------

# Least-squares slope across previous N games
# Oldest result is x=0; newest is x=N-1

def momentum_slope(values):

    n = len(values)

    x = np.arange(n, dtype=float)
    x_centered = x - x.mean()

    return np.dot(
        x_centered, values
    ) / np.dot(x_centered, x_centered)


# Test trends across 10 and 16 games
for window in [10, 16]:

    momentum_games[f"slope_{window}"] = (
        momentum_games.groupby("team")["point_diff"]
        .transform(
            lambda x: x.shift(1).rolling(window).apply(
                momentum_slope,
                raw=True
            )
        )
    )


# ------------------------------------------------------------
# 19.3 WINNING MOMENTUM
# ------------------------------------------------------------

# Historical winning rates over 5 and 16 games
for window in [5, 16]:

    momentum_games[f"winrate_{window}"] = (
        momentum_games.groupby("team")["win"]
        .transform(
            lambda x: x.shift(1).rolling(window).mean()
        )
    )

momentum_games["win_momentum"] = (
    momentum_games["winrate_5"] -
    momentum_games["winrate_16"]
)


# ------------------------------------------------------------
# 19.4 BUILD MATCH-LEVEL MOMENTUM COVARIATES
# ------------------------------------------------------------

momentum_cols = [
    "short_momentum",
    "slope_10",
    "slope_16",
    "win_momentum"
]

keys = [
    "season", "game_date", "home_team", "away_team"
]

# Home team momentum
home_momentum = momentum_games[
    ["season", "game_date", "team", "opponent"]
    + momentum_cols
].rename(columns={
    "team": "home_team",
    "opponent": "away_team",
    **{col: f"home_{col}" for col in momentum_cols}
})

# Away team momentum
away_momentum = momentum_games[
    ["season", "game_date", "team", "opponent"]
    + momentum_cols
].rename(columns={
    "team": "away_team",
    "opponent": "home_team",
    **{col: f"away_{col}" for col in momentum_cols}
})

# Reuse existing strength, opponent adjustment and fatigue data
momentum_model = fatigue_model.copy()

momentum_model["game_date"] = pd.to_datetime(
    momentum_model["game_date"]
).dt.normalize()

momentum_model = momentum_model.merge(
    home_momentum,
    on=keys,
    how="left",
    validate="one_to_one"
)

momentum_model = momentum_model.merge(
    away_momentum,
    on=keys,
    how="left",
    validate="one_to_one"
)

# Home momentum minus away momentum
momentum_features = []

for col in momentum_cols:

    new_col = f"momentum_diff_{col}"

    momentum_model[new_col] = (
        momentum_model[f"home_{col}"] -
        momentum_model[f"away_{col}"]
    )

    momentum_features.append(new_col)


# Remove observations without complete historical information
momentum_model = momentum_model.dropna(
    subset=momentum_features
).copy()

print("\nMOMENTUM DATASET")
print("Available fixtures:", len(momentum_model))

print("\nMOMENTUM COVARIATE SUMMARY")
print(
    momentum_model[momentum_features]
    .describe()
    .round(4)
    .to_string()
)


# ============================================================
# 20. TEST 9: MOMENTUM MODEL COMPARISON
# ============================================================

# Training seasons
train_momentum = momentum_model[
    momentum_model["season"].isin([
        "2023-24", "2024-25"
    ])
].copy()

# Validation season
valid_momentum = momentum_model[
    momentum_model["season"] == "2025-26"
].copy()

y_train = train_momentum["home_win"]
y_valid = valid_momentum["home_win"]


# ------------------------------------------------------------
# 20.1 CHOOSE MODEL CONFIGURATIONS
# ------------------------------------------------------------

# Established team-strength model
strength_cols = [
    "elo_diff",
    "diff16"
]

# Include the two back-to-back indicators and
# opponent-adjusted margin selected previously
selected_cols = [
    "elo_diff",
    "diff16",
    "adjusted_0.05",
    "home_b2b",
    "away_b2b"
]

experiments_momentum = [
    ("Elo + point difference", strength_cols),
    ("Selected existing covariates", selected_cols)
]

# Test each momentum variable on its own
for col in momentum_features:

    experiments_momentum.append(
        (f"Standalone: {col}", [col])
    )

# Test incremental value over Elo and point difference
for col in momentum_features:

    experiments_momentum.append(
        (f"Strength + {col}", strength_cols + [col])
    )

# Test incremental value over current selected model
for col in momentum_features:

    experiments_momentum.append(
        (f"Selected + {col}", selected_cols + [col])
    )

# Test all momentum variables together
experiments_momentum.append(
    (
        "Selected + ALL momentum",
        selected_cols + momentum_features
    )
)


# ------------------------------------------------------------
# 20.2 FIT AND EVALUATE
# ------------------------------------------------------------

momentum_results = []

for name, cols in experiments_momentum:

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    model.fit(
        train_momentum[cols],
        y_train
    )

    probabilities = model.predict_proba(
        valid_momentum[cols]
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    momentum_results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_valid, predictions
        ),
        "ROC-AUC": roc_auc_score(
            y_valid, probabilities
        ),
        "Log Loss": log_loss(
            y_valid, probabilities
        )
    })


# ------------------------------------------------------------
# 20.3 DISPLAY MODEL COMPARISON
# ------------------------------------------------------------

momentum_results_df = pd.DataFrame(momentum_results)

print("\nMOMENTUM MODEL COMPARISON")

print(
    momentum_results_df.round(4).to_string(index=False)
)

print("\nTraining fixtures:", len(train_momentum))
print("Validation fixtures:", len(valid_momentum))


# ------------------------------------------------------------
# 20.4 COEFFICIENTS OF FULL MOMENTUM MODEL
# ------------------------------------------------------------

full_cols = selected_cols + momentum_features

full_momentum_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

full_momentum_model.fit(
    train_momentum[full_cols],
    y_train
)

coefficients = (
    full_momentum_model
    .named_steps["logisticregression"]
    .coef_[0]
)

coefficient_table = pd.DataFrame({
    "Covariate": full_cols,
    "Coefficient": coefficients
})

print("\nMOMENTUM MODEL COEFFICIENTS")
print(
    coefficient_table.round(5).to_string(index=False)
)


# ============================================================
# 21. TEST 10: OFFENSIVE-DEFENSIVE MATCHUP INTERACTIONS
# ============================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import chi2
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

# Use our established 16-game rating window
window = 16
alpha = 0.05

matchup_games = games[
    games["season"].isin([
        "2022-23", "2023-24", "2024-25", "2025-26"
    ])
].copy()

matchup_games["game_date"] = pd.to_datetime(
    matchup_games["game_date"]
).dt.normalize()

matchup_games = matchup_games.sort_values(
    ["team", "game_date"]
).copy()

# Exponential weights: oldest receives least weight
weights = (1 - alpha) ** np.arange(
    window - 1, -1, -1
)
weights = weights / weights.sum()

# Previous 16-game weighted ratings
for stat in ["off_rating_est", "def_rating_est"]:

    matchup_games[f"{stat}_weighted16"] = (
        matchup_games.groupby("team")[stat]
        .transform(
            lambda x: x.shift(1).rolling(window).apply(
                lambda values: np.dot(values, weights),
                raw=True
            )
        )
    )


# ------------------------------------------------------------
# 21.1 CREATE HOME AND AWAY RATINGS
# ------------------------------------------------------------

rating_cols = [
    "off_rating_est_weighted16",
    "def_rating_est_weighted16"
]

home_matchup = matchup_games[
    matchup_games["home"] == 1
][
    ["season", "game_date", "team", "opponent"]
    + rating_cols
].rename(columns={
    "team": "home_team",
    "opponent": "away_team",
    rating_cols[0]: "home_off",
    rating_cols[1]: "home_def"
})

away_matchup = matchup_games[
    matchup_games["home"] == 0
][
    ["season", "game_date", "team", "opponent"]
    + rating_cols
].rename(columns={
    "team": "away_team",
    "opponent": "home_team",
    rating_cols[0]: "away_off",
    rating_cols[1]: "away_def"
})

keys = [
    "season", "game_date", "home_team", "away_team"
]

# Reuse Elo, point difference, opponent adjustment and B2B
matchup_model = fatigue_model.copy()

matchup_model["game_date"] = pd.to_datetime(
    matchup_model["game_date"]
).dt.normalize()

matchup_model = matchup_model.merge(
    home_matchup,
    on=keys,
    how="left",
    validate="one_to_one"
)

matchup_model = matchup_model.merge(
    away_matchup,
    on=keys,
    how="left",
    validate="one_to_one"
)

main_effects = [
    "home_off",
    "away_off",
    "home_def",
    "away_def"
]

matchup_model = matchup_model.dropna(
    subset=main_effects
).copy()


# ------------------------------------------------------------
# 21.2 TRAINING AND VALIDATION SPLIT
# ------------------------------------------------------------

train_matchup = matchup_model[
    matchup_model["season"].isin([
        "2023-24", "2024-25"
    ])
].copy()

valid_matchup = matchup_model[
    matchup_model["season"] == "2025-26"
].copy()

# Standardise offensive/defensive ratings using
# TRAINING data only, preventing validation leakage.

standardised_cols = []

for col in main_effects:

    mean = train_matchup[col].mean()
    std = train_matchup[col].std(ddof=0)

    if std == 0:
        raise ValueError(f"No variation in {col}")

    new_col = f"z_{col}"

    train_matchup[new_col] = (
        train_matchup[col] - mean
    ) / std

    valid_matchup[new_col] = (
        valid_matchup[col] - mean
    ) / std

    standardised_cols.append(new_col)


# ------------------------------------------------------------
# 21.3 CREATE MATCHUP INTERACTIONS
# ------------------------------------------------------------

# Home offence against away defence
for data in [train_matchup, valid_matchup]:

    data["interaction_home"] = (
        data["z_home_off"] * data["z_away_def"]
    )

    # Away offence against home defence
    data["interaction_away"] = (
        data["z_away_off"] * data["z_home_def"]
    )

interaction_cols = [
    "interaction_home",
    "interaction_away"
]

print("\nMATCHUP INTERACTION DATASET")
print("Training fixtures:", len(train_matchup))
print("Validation fixtures:", len(valid_matchup))


# ============================================================
# 22. TEST 10: MATCHUP MODEL COMPARISON
# ============================================================

# Existing strong benchmark
strength_cols = [
    "elo_diff",
    "diff16"
]

# Our most recently selected covariates
selected_cols = [
    "elo_diff",
    "diff16",
    "adjusted_0.05",
    "home_b2b",
    "away_b2b"
]

# The four individual offensive/defensive ratings
rating_main_cols = standardised_cols

# Models to compare
matchup_experiments = [
    (
        "Elo + point difference",
        strength_cols
    ),
    (
        "Strength + rating main effects",
        strength_cols + rating_main_cols
    ),
    (
        "Strength + rating main + interactions",
        strength_cols + rating_main_cols + interaction_cols
    ),
    (
        "Selected existing covariates",
        selected_cols
    ),
    (
        "Selected + rating main effects",
        selected_cols + rating_main_cols
    ),
    (
        "Selected + main + interactions",
        selected_cols + rating_main_cols + interaction_cols
    )
]

y_train_matchup = train_matchup["home_win"]
y_valid_matchup = valid_matchup["home_win"]

matchup_results = []

for name, cols in matchup_experiments:

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    model.fit(
        train_matchup[cols],
        y_train_matchup
    )

    probabilities = model.predict_proba(
        valid_matchup[cols]
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    matchup_results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_valid_matchup, predictions
        ),
        "ROC-AUC": roc_auc_score(
            y_valid_matchup, probabilities
        ),
        "Log Loss": log_loss(
            y_valid_matchup, probabilities
        )
    })

results_matchup_df = pd.DataFrame(matchup_results)

print("\nMATCHUP INTERACTION MODEL COMPARISON")
print(
    results_matchup_df.round(4).to_string(index=False)
)


# ------------------------------------------------------------
# 22.1 STATISTICAL SIGNIFICANCE OF INTERACTIONS
# ------------------------------------------------------------

# Reduced model: strength + individual ratings
reduced_cols = strength_cols + rating_main_cols

# Full model: add both interaction terms
full_cols = reduced_cols + interaction_cols

X_reduced = sm.add_constant(
    train_matchup[reduced_cols],
    has_constant="add"
)

X_full = sm.add_constant(
    train_matchup[full_cols],
    has_constant="add"
)

reduced_model = sm.Logit(
    y_train_matchup, X_reduced
).fit(disp=False)

full_model = sm.Logit(
    y_train_matchup, X_full
).fit(disp=False)

# Joint likelihood-ratio test
LR = 2 * (full_model.llf - reduced_model.llf)
p_joint = chi2.sf(LR, 2)

print("\nJOINT MATCHUP INTERACTION TEST")
print("LR statistic:", round(LR, 5))
print("Degrees of freedom:", 2)
print("P-value:", round(p_joint, 6))

# Individual coefficient tests and confidence intervals
ci = full_model.conf_int()

interaction_table = pd.DataFrame({
    "Coefficient": full_model.params[interaction_cols],
    "Std Error": full_model.bse[interaction_cols],
    "P-value": full_model.pvalues[interaction_cols],
    "CI Lower": ci.loc[interaction_cols, 0],
    "CI Upper": ci.loc[interaction_cols, 1]
})

interaction_table["Significant 5%"] = (
    interaction_table["P-value"] < 0.05
)

print("\nINDIVIDUAL MATCHUP INTERACTION SIGNIFICANCE")
print(interaction_table.round(5).to_string())


# ------------------------------------------------------------
# 22.2 MODEL COEFFICIENTS
# ------------------------------------------------------------

print("\nFULL MATCHUP MODEL COEFFICIENTS")
print(
    full_model.params.round(5).to_string()
)
