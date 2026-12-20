"""NBA 2026-27 GLM Monte Carlo simulator, separate from the ML project scripts.

Inputs:
  data/NBA_covariates_complete.csv
  data/nba_games.db (table 'games')
  data/NBA_2026_27_remaining_fixtures.csv

The schedule is simulated from the latest date in the DB (historical snapshot).
Repeated runs learn from newly imported REAL results, never simulated outcomes.

IMPORTANT: X1 defaults to season-to-date mean POINTS SCORED, as defined
in the earlier Day 3 report. Verify NBA_FEATURES.py; if it actually uses
season-to-date POINT DIFFERENTIAL, change SEASON_X1_MODE to 'point_diff'.
"""
from __future__ import annotations
from collections import defaultdict, deque
from pathlib import Path
import sqlite3
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
OUT = ROOT / 'simulations' / 'results' / 'GLM'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 11352527
N_SIMULATIONS = 1000 
ELO_K = 20.0
ELO_HOME_BONUS = 65.0
ELO_OFFSEASON_RETENTION = 0.75
SEASON_X1_MODE = 'points_scored'  # confirm against NBA_FEATURES.py; or 'point_diff'

COVARIATES = [
    'X1_season_points_diff', 'X3_point_diff16',
    'X4_off_rating_diff', 'X5_def_rating_advantage',
    'X9_elo_diff', 'X11_home_b2b', 'X12_away_b2b'
]

def col(df, *options, required=True):
    actual = {str(c).lower(): c for c in df.columns}
    for option in options:
        if option.lower() in actual:
            return actual[option.lower()]
    if required:
        raise ValueError(f'Missing one of {options}; columns are: {list(df.columns)}')
    return None

def date_values(s):
    # Keep the calendar date printed in the source, avoiding UTC midnight -> previous US date.
    return pd.to_datetime(s, errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()

def team_name_from_schedule(row, side):
    # NBA ScheduleLeagueV2 provides team city + name (often just 'Celtics').
    city = row.get(f'{side}Team_teamCity', '')
    name = row.get(f'{side}Team_teamName', '')
    a = str(city).strip() if pd.notna(city) else ''
    b = str(name).strip() if pd.notna(name) else ''
    return f'{a} {b}'.strip()

def parse_schedule():
    path = DATA / 'NBA_2026_27_remaining_fixtures.csv'
    s = pd.read_csv(path, dtype={'gameId': str})
    dc = col(s, 'gameDateEst', 'game_date', 'gameDate')
    s['date'] = date_values(s[dc])
    if s['date'].isna().any():
        raise ValueError('Unparseable schedule dates')
    if 'homeTeam_teamCity' in s and 'homeTeam_teamName' in s:
        s['home_team'] = s.apply(lambda r: team_name_from_schedule(r, 'home'), axis=1)
        s['away_team'] = s.apply(lambda r: team_name_from_schedule(r, 'away'), axis=1)
    else:
        s['home_team'] = s[col(s, 'home_team', 'home')].astype(str)
        s['away_team'] = s[col(s, 'away_team', 'away')].astype(str)
    s['neutral'] = (s[col(s, 'isNeutral', 'neutral_site', required=False)]
                    .astype(str).str.lower().isin(['true', '1', '1.0'])
                    if col(s, 'isNeutral', 'neutral_site', required=False) is not None
                    else False)
    if 'gameId' in s:
        s = s[s['gameId'].str.startswith('002')].copy()
        if s['gameId'].duplicated().any():
            raise ValueError('Duplicate NBA schedule game IDs')
    s['cup_final'] = False
    # 2026 NBA Cup final, verified scheduled matchup: San Antonio at Boston,
    # neutral court, Dec 11, 2026. Not a regular-season result.
    cup = pd.DataFrame([dict(date=pd.Timestamp('2026-12-11'),
                             home_team='Boston Celtics', away_team='San Antonio Spurs',
                             neutral=True, cup_final=True)])
    s = pd.concat([s[['date','home_team','away_team','neutral','cup_final']], cup],
                  ignore_index=True)
    s = s.sort_values(['date','cup_final','home_team','away_team']).reset_index(drop=True)
    return s

def parse_history():
    with sqlite3.connect(DATA / 'nba_games.db') as con:
        raw = pd.read_sql_query('SELECT * FROM games', con)
    team = col(raw, 'team', 'team_name', 'TEAM_NAME')
    opp = col(raw, 'opponent', 'opp', 'opponent_name', required=False)
    dt = col(raw, 'game_date', 'date', 'GAME_DATE')
    season = col(raw, 'season')
    home = col(raw, 'home', 'is_home')
    points = col(raw, 'pts', 'points', 'points_scored', 'PTS')
    df = pd.DataFrame({
        'team':raw[team].astype(str).str.strip(),
        'date':date_values(raw[dt]),
        'season':raw[season].astype(str),
        'home':raw[home].astype(str).str.lower().isin(['true','1','1.0']),
        'points':pd.to_numeric(raw[points], errors='coerce'),
    })
    if opp is not None:
        df['opponent'] = raw[opp].astype(str).str.strip()
    else:
        # Two rows per fixture; match the pair using date/season and opposite home values.
        keys = ['season','date']
        left = df.reset_index(names='idx')
        pairs = left.merge(left, on=keys, suffixes=('_a','_b'))
        pairs = pairs[(pairs.idx_a != pairs.idx_b) & (pairs.home_a != pairs.home_b)]
        # A date can have many games; opponent cannot be uniquely established here.
        # Requiring an opponent column avoids silently inventing matchups.
        raise ValueError('Database needs an opponent field to reconstruct game pairs safely.')
    if df[['date','points']].isna().any().any():
        raise ValueError('Historical data has missing dates or points')
    # Derive a pre-match off/def rating estimate from per-game possessions.
    fga = col(raw, 'fga', 'field_goals_attempted', required=False)
    fta = col(raw, 'fta', 'free_throws_attempted', required=False)
    orb = col(raw, 'oreb', 'orb', 'offensive_rebounds', required=False)
    tov = col(raw, 'tov', 'turnovers', required=False)
    if all(v is not None for v in [fga,fta,orb,tov]):
        poss = (pd.to_numeric(raw[fga],errors='coerce')
                -pd.to_numeric(raw[orb],errors='coerce')
                +pd.to_numeric(raw[tov],errors='coerce')
                +0.44*pd.to_numeric(raw[fta],errors='coerce'))
        if poss.isna().any() or (poss<=0).any():
            raise ValueError('Invalid possession estimate from raw box-score columns')
        df['poss'] = poss.to_numpy()
    else:
        warnings.warn('Possession columns missing: using approximate 100 possessions/game. '
                      'Simulated offensive/defensive ratings will be less faithful.')
        df['poss'] = 100.0
    df['off_rt'] = 100 * df['points'] / df['poss']
    # Matched opponent points and offensive rating, same season/date/teams.
    other = df[['season','date','team','opponent','points','off_rt']].rename(
        columns={'team':'opponent','opponent':'team','points':'opp_points',
                 'off_rt':'def_rt'})
    df = df.merge(other, on=['season','date','team','opponent'], how='left',
                  validate='one_to_one')
    if df['opp_points'].isna().any():
        raise ValueError('Cannot match historical games with their opponents. '
                         'Check team naming and missing/neutral records.')
    df['margin'] = df['points'] - df['opp_points']
    df = df.sort_values(['date','team']).reset_index(drop=True)
    return df

class Team:
    def __init__(self):
        self.elo = 1500.0
        self.last_date = None
        self.margins = deque(maxlen=16)
        self.off = deque(maxlen=16)
        self.defence = deque(maxlen=16)
        self.season_margins = []
        self.season_points = []
        self.wins = 0
        self.losses = 0
        self.last_season = None

    def weighted(self, values):
        a = np.asarray(values, float)
        if len(a) == 0:
            return 110.0
        weights = 0.95 ** np.arange(len(a)-1, -1, -1)
        return float(np.dot(a, weights) / weights.sum())

    def mean(self, v, fallback=0):
        return float(np.mean(v)) if len(v) else float(fallback)

    def season_x1(self):
        if SEASON_X1_MODE == 'points_scored':
            return self.mean(self.season_points, 110)
        return self.mean(self.season_margins, 0)

def new_season(team, season):
    if team.last_season is not None and team.last_season != season:
        team.elo = 1500 + ELO_OFFSEASON_RETENTION*(team.elo-1500)
        team.season_margins = []
        team.season_points = []
        team.wins = team.losses = 0
    team.last_season = season


def elo_probability(h, a, neutral=False):
    bonus = 0 if neutral else ELO_HOME_BONUS
    return 1 / (1 + 10 ** ((a.elo - h.elo - bonus) / 400))


def update_elo(h, a, home_wins, neutral=False):
    expected = elo_probability(h, a, neutral)
    delta = ELO_K * (int(home_wins) - expected)

    h.elo += delta
    a.elo -= delta


def historical_state(history):
    teams = defaultdict(Team)

    # Replay historical fixtures chronologically
    fixtures = history[history.home].sort_values(
        ["date", "team"]
    )

    for r in fixtures.itertuples(index=False):

        home = teams[r.team]
        away = teams[r.opponent]

        new_season(home, r.season)
        new_season(away, r.season)

        home_win = r.margin > 0

        # Denver vs Indiana neutral-site fixture
        # 7 November 2026
        neutral_game = (
            r.date == pd.Timestamp("2026-11-07")
            and r.team == "IND"
            and r.opponent == "DEN"
        )

        # Update Elo without home advantage for neutral game
        update_elo(
            home,
            away,
            home_win,
            neutral=neutral_game
        )

        # Find corresponding opponent row
        arow = history[
            (history.date == r.date)
            & (history.team == r.opponent)
            & (history.opponent == r.team)
        ]

        if len(arow) != 1:
            raise ValueError(
                f"Cannot find away row: {r.date}, {r.opponent}"
            )

        ar = arow.iloc[0]

        # Update home team statistics
        update_stats(
            home,
            r.date,
            r.points,
            r.margin,
            r.off_rt,
            r.def_rt,
            home_win,
            True
        )

        # Update away team statistics
        update_stats(
            away,
            r.date,
            ar.points,
            ar.margin,
            ar.off_rt,
            ar.def_rt,
            not home_win,
            True
        )

    return teams

def update_stats(t,date,points,margin,off_rt,def_rt,win,standings):
    t.last_date = date
    if standings:
        t.season_margins.append(float(margin))
        t.season_points.append(float(points))
        t.margins.append(float(margin))
        t.off.append(float(off_rt))
        t.defence.append(float(def_rt))
        t.wins += int(win)
        t.losses += int(not win)

def game_covariates(h,a,date):
    # Original Day 3 convention: X5 = away DEFENSIVE rating - home defensive rating.
    x1 = h.season_x1()-a.season_x1()
    x3 = h.mean(h.margins)-a.mean(a.margins)
    x4 = h.weighted(h.off)-a.weighted(a.off)
    x5 = a.weighted(a.defence)-h.weighted(h.defence)
    x9 = h.elo-a.elo
    x11 = int(h.last_date is not None and (date-h.last_date).days == 1)
    x12 = int(a.last_date is not None and (date-a.last_date).days == 1)
    return np.array([x1,x3,x4,x5,x9,x11,x12],dtype=float)

def simulate_scores(h,a,win,rng):
    # Approximate pseudo box-score: estimated possessions and points.
    # Outcomes respect the GLM probability; the synthetic stats are NOT actual results.
    pace = float(np.clip(rng.normal(100,6),83,120))
    home_off = (h.weighted(h.off)+a.weighted(a.defence))/2
    away_off = (a.weighted(a.off)+h.weighted(h.defence))/2
    expected_total = max(150,(home_off+away_off)*pace/100)
    total = max(155,expected_total+rng.normal(0,13))
    margin = int(max(1,round(abs(rng.normal(9,8)))))
    hp = int(round((total+margin)/2)) if win else int(round((total-margin)/2))
    ap = hp-margin if win else hp+margin
    hp=max(60,hp);ap=max(60,ap)
    return hp,ap,pace

def fit_real_glm(covariate_data,cutoff):
    train = covariate_data[covariate_data.game_date <= cutoff].copy()
    if len(train)<1000:
        raise ValueError('Too few known real games for GLM')
    model = sm.GLM(train.home_win,
                   sm.add_constant(train[COVARIATES],has_constant='add'),
                   family=sm.families.Binomial()).fit()
    print(f'GLM fitted on {len(train)} REAL completed fixtures through {cutoff.date()}')
    return model

def predict_glm(model,x):
    v = np.r_[1.,x]
    z = float(np.dot(v,model.params.to_numpy()))
    return float(1/(1+np.exp(-np.clip(z,-35,35))))

def run_one(schedule,initial,model,rng,save_games=False):
    import copy
    teams = copy.deepcopy(initial)
    rows = []
    for r in schedule.itertuples(index=False):
        h,a = teams[r.home_team],teams[r.away_team]
        date=r.date
        if r.neutral:
            p = elo_probability(h,a,True)
            method = 'Neutral Elo'
        else:
            p = predict_glm(model,game_covariates(h,a,date))
            method = '7-covariate GLM'
        home_wins = bool(rng.random()<p)
        hp,ap,poss = simulate_scores(h,a,home_wins,rng)
        update_elo(h,a,home_wins,bool(r.neutral))
        if r.cup_final:
            # Cup final affects fatigue and our simulated Elo, not regular-season stats.
            h.last_date = date
            a.last_date = date
        else:
            update_stats(h,date,hp,hp-ap,100*hp/poss,100*ap/poss,home_wins,True)
            update_stats(a,date,ap,ap-hp,100*ap/poss,100*hp/poss,not home_wins,True)
        if save_games:
            rows.append(dict(game_date=date.date(),home_team=r.home_team,
                             away_team=r.away_team,neutral_site=bool(r.neutral),
                             cup_final=bool(r.cup_final),prediction_method=method,
                             home_win_probability=round(p,4),
                             simulated_home_win=int(home_wins),
                             simulated_home_points=hp,simulated_away_points=ap))
    standings = {name:dict(team=name,wins=t.wins,losses=t.losses)
                 for name,t in teams.items()}
    return standings,rows

def main():
    df = pd.read_csv(DATA/'NBA_covariates_complete.csv')
    df['game_date'] = date_values(df['game_date'])
    history = parse_history()

    # ========================================================
    # RESTORE DENVER VS INDIANA NEUTRAL-SITE GAME
    # 7 November 2026: Denver 114, Indiana 102
    # ========================================================

    mexico_date = pd.Timestamp("2026-11-07")

    existing = history[
        (history["date"] == mexico_date)
        & (history["team"].isin(["DEN", "IND"]))
        & (history["opponent"].isin(["DEN", "IND"]))
    ]

    if len(existing) == 0:

        den_poss = 96 - 9 + 13 + 0.44 * 19
        ind_poss = 92 - 6 + 21 + 0.44 * 7

        den_off = 100 * 114 / den_poss
        ind_off = 100 * 102 / ind_poss

        mexico_game = pd.DataFrame([
            {
                "team": "DEN",
                "opponent": "IND",
                "date": mexico_date,
                "season": "2026-27",
                "home": False,
                "points": 114,
                "opp_points": 102,
                "margin": 12,
                "poss": den_poss,
                "off_rt": den_off,
                "def_rt": ind_off
            },
            {
                "team": "IND",
                "opponent": "DEN",
                "date": mexico_date,
                "season": "2026-27",
                "home": True,
                "points": 102,
                "opp_points": 114,
                "margin": -12,
                "poss": ind_poss,
                "off_rt": ind_off,
                "def_rt": den_off
            }
        ])

        history = pd.concat(
            [history, mexico_game],
            ignore_index=True
        )

        print("Restored neutral game: DEN 114 - IND 102")

    elif len(existing) == 2:
        print("Denver-Indiana game already in history.")

    else:
        raise ValueError(
            "Incomplete Denver-Indiana historical fixture."
        )

    cutoff = history.date.max()
    schedule = parse_schedule()
     # Convert NBA schedule team names to database abbreviations
    TEAM_CODES = {
        "Atlanta Hawks": "ATL",
        "Boston Celtics": "BOS",
        "Brooklyn Nets": "BKN",
        "Charlotte Hornets": "CHA",
        "Chicago Bulls": "CHI",
        "Cleveland Cavaliers": "CLE",
        "Dallas Mavericks": "DAL",
        "Denver Nuggets": "DEN",
        "Detroit Pistons": "DET",
        "Golden State Warriors": "GSW",
        "Houston Rockets": "HOU",
        "Indiana Pacers": "IND",
        "LA Clippers": "LAC",
        "Los Angeles Clippers": "LAC",
        "Los Angeles Lakers": "LAL",
        "Memphis Grizzlies": "MEM",
        "Miami Heat": "MIA",
        "Milwaukee Bucks": "MIL",
        "Minnesota Timberwolves": "MIN",
        "New Orleans Pelicans": "NOP",
        "New York Knicks": "NYK",
        "Oklahoma City Thunder": "OKC",
        "Orlando Magic": "ORL",
        "Philadelphia 76ers": "PHI",
        "Phoenix Suns": "PHX",
        "Portland Trail Blazers": "POR",
        "Sacramento Kings": "SAC",
        "San Antonio Spurs": "SAS",
        "Toronto Raptors": "TOR",
        "Utah Jazz": "UTA",
        "Washington Wizards": "WAS"
    }

    schedule["home_team"] = schedule["home_team"].replace(TEAM_CODES)
    schedule["away_team"] = schedule["away_team"].replace(TEAM_CODES)

    schedule = schedule[schedule.date>cutoff].copy()
    if schedule.empty:
        raise ValueError('No scheduled games after historical data cutoff')
    # All team names must match our historical database exactly.
    names=set(history.team)
    unknown=sorted((set(schedule.home_team)|set(schedule.away_team))-names)
    if unknown:
        raise ValueError('Unmatched schedule team names: '+repr(unknown)+
                         '\nCheck city/name spelling against the DB: '+repr(sorted(names)))
    real_26 = history[history.season=='2026-27']
    if real_26.empty:
        raise ValueError('No historical 2026-27 observations in database')
    model=fit_real_glm(df,cutoff)
    initial=historical_state(history)
    n_regular=int((~schedule.cup_final).sum())
    print(f'Simulation start after {cutoff.date()}: {n_regular} regular games, '
          f'{int(schedule.neutral.sum())} neutral/cup games, {N_SIMULATIONS} seasons')
    print('NOTE: Subsequent simulations use SYNTHETIC scores and box-score proxies.')
    rng=np.random.default_rng(SEED)
    samples=[]
    for sim in range(N_SIMULATIONS):
        end,rows=run_one(schedule,initial,model,rng,save_games=(sim==0))
        if sim==0:
            pd.DataFrame(rows).to_csv(OUT/'GLM_simulated_fixtures_example.csv',index=False)
        for team,x in end.items():
            samples.append(dict(simulation=sim,**x))
    all_results=pd.DataFrame(samples)
      # Display the standings from ONE simulated season

    single_season = all_results[
        all_results["simulation"] == 0
    ].copy()

    single_season = single_season.sort_values(
        "wins", ascending=False
    )

    print("\nSIMULATED 2026-27 NBA FINAL STANDINGS")
    print(
        single_season[
            ["team", "wins", "losses"]
        ].to_string(index=False)
    )

    print("\nTOTAL WINS:", single_season["wins"].sum())
    print("TOTAL LOSSES:", single_season["losses"].sum())

    all_results.to_csv(OUT/'GLM_season_simulations.csv',index=False)
    summary=all_results.groupby('team').agg(
        mean_wins=('wins','mean'),sd_wins=('wins','std'),
        p10_wins=('wins',lambda s:s.quantile(.1)),
        median_wins=('wins','median'),p90_wins=('wins',lambda s:s.quantile(.9))
    ).sort_values('mean_wins',ascending=False).reset_index()
    summary.to_csv(OUT/'GLM_projected_standings.csv',index=False)
    print('\nPROJECTED REGULAR-SEASON STANDINGS')
    print(summary.round(2).to_string(index=False))
      # ========================================================
    # VALIDATE SIMULATED REGULAR-SEASON STANDINGS
    # ========================================================

    first_sim = all_results[
        all_results["simulation"] == 0
    ].copy()

    first_sim["games_played"] = (
        first_sim["wins"] + first_sim["losses"]
    )

    print("\nSTANDINGS VALIDATION")
    print("Total wins:", first_sim["wins"].sum())
    print("Total losses:", first_sim["losses"].sum())
    print("Expected total wins: 1230")

    print("\nTEAMS WITHOUT EXACTLY 82 GAMES")

    incomplete = first_sim[
        first_sim["games_played"] != 82
    ]

    if incomplete.empty:
        print("All teams have 82 games.")
    else:
        print(
            incomplete[
                ["team", "wins", "losses", "games_played"]
            ].sort_values("team").to_string(index=False)
        )

    print('\nFILES SAVED IN:', OUT)
    print('Re-run only after updating REAL historical DB/CSV to refresh the model.')

if __name__=='__main__':
    main()
