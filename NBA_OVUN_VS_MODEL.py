from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Rectangle

# ============================================================
# NBA OVER / UNDER COMPARISON IMAGE
# Updated: remove team ranking numbers from the image.
# Original rounding to the nearest 0.5 wins is unchanged.
# ============================================================

# This file is saved in the NBA Project root folder.
ROOT = Path(__file__).resolve().parent
PRED_PATH = ROOT / "simulations" / "results" / "GLM" / "GLM_projected_standings.csv"
OU_PATH = ROOT / "data" / "NBA_over_under_lines.csv"
LOGO_DIR = ROOT / "assets" / "logos"
OUT_DIR = ROOT / "results" / "figures" / "day6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_IMAGE = OUT_DIR / "NBA_over_under_comparison.png"
OUT_CSV = OUT_DIR / "NBA_over_under_comparison.csv"

TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"
}

EAST = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND",
    "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"
}
WEST = set(TEAM_NAMES) - EAST


def round_to_one_decimal(x):
    return round(x, 1)


def get_conference(team):
    if team in EAST:
        return "East"
    if team in WEST:
        return "West"
    raise ValueError(f"Unknown team abbreviation: {team}")


def add_logo(ax, x, y, logo_path, zoom=0.075):
    img = mpimg.imread(logo_path)
    imagebox = OffsetImage(img, zoom=zoom)
    ax.add_artist(AnnotationBbox(imagebox, (x, y), frameon=False))


def draw_section(ax, section_df, title, y_start):
    ax.add_patch(Rectangle((0.01, y_start - 0.35), 0.98, 0.45, color="#2c3e50"))
    ax.text(0.02, y_start - 0.125, title, ha="left", va="center",
            fontsize=13, color="white", fontweight="bold")

    y = y_start - 0.75
    for i, (_, row) in enumerate(section_df.iterrows()):
        bg = "#f7f7f7" if i % 2 == 0 else "#ffffff"
        ax.add_patch(Rectangle((0.01, y - 0.28), 0.98, 0.52,
                               color=bg, ec="#dddddd"))

        # No ranking numbers: move the logo/team name left.
        x_logo = 0.055
        x_team = 0.12
        x_model = 0.56
        x_ou = 0.68
        x_diff = 0.80
        x_pick = 0.91

        add_logo(ax, x_logo, y, row["logo_path"])
        ax.text(x_team, y, row["team_name"], ha="left", va="center", fontsize=10.5)
        ax.text(x_model, y, f"{row['model_prediction']:.1f}",
                ha="center", va="center", fontsize=10.5)
        ax.text(x_ou, y, f"{row['over_under']:.1f}",
                ha="center", va="center", fontsize=10.5)

        difference = row["difference"]
        difference_color = "#1a7f37" if difference > 0 else (
            "#b42318" if difference < 0 else "black"
        )
        difference_text = f"{difference:+.1f}" if difference else "0.0"
        ax.text(x_diff, y, difference_text, ha="center", va="center",
                fontsize=10.5, color=difference_color, fontweight="bold")

        pick_color = "#1a7f37" if row["pick"] == "Over" else (
            "#b42318" if row["pick"] == "Under" else "black"
        )
        ax.text(x_pick, y, row["pick"], ha="center", va="center",
                fontsize=10.5, color=pick_color, fontweight="bold")
        y -= 0.58
    return y


# ------------------------------------------------------------
# LOAD INPUT FILES
# ------------------------------------------------------------
if not PRED_PATH.exists():
    raise FileNotFoundError(f"Predictions file not found:\n{PRED_PATH}")
if not OU_PATH.exists():
    raise FileNotFoundError(f"Over/under file not found:\n{OU_PATH}")

pred = pd.read_csv(PRED_PATH)
ou = pd.read_csv(OU_PATH)

for column in ("team", "mean_wins"):
    if column not in pred.columns:
        raise ValueError(f"Predictions file needs column: {column}")
for column in ("team", "over_under"):
    if column not in ou.columns:
        raise ValueError(f"Over/under file needs column: {column}")

if pred["team"].duplicated().any() or ou["team"].duplicated().any():
    raise ValueError("Each input must contain exactly one row per team.")

# ------------------------------------------------------------
# BUILD COMPARISON TABLE
# ------------------------------------------------------------
table = pred[["team", "mean_wins"]].copy()
table["model_prediction"] = table["mean_wins"].apply(round_to_one_decimal)
table = table.merge(ou[["team", "over_under"]], on="team", how="left", validate="one_to_one")

if table["over_under"].isna().any():
    missing = table.loc[table["over_under"].isna(), "team"].tolist()
    raise ValueError(f"Missing over/under values for: {missing}")

table["difference"] = table["model_prediction"] - table["over_under"]
table["pick"] = table["difference"].apply(
    lambda x: "Over" if x > 0 else ("Under" if x < 0 else "Push")
)
table["team_name"] = table["team"].map(TEAM_NAMES)
table["conference"] = table["team"].apply(get_conference)
table["logo_path"] = table["team"].apply(lambda x: LOGO_DIR / f"{x}.png")

missing_logos = table.loc[~table["logo_path"].apply(lambda x: x.exists()), "team"].tolist()
if missing_logos:
    raise FileNotFoundError("Missing logo files for: " + ", ".join(missing_logos))

east_df = table[table["conference"] == "East"].sort_values("difference", ascending=False)
west_df = table[table["conference"] == "West"].sort_values("difference", ascending=False)

# No numbered ranking column in the image or CSV.
final_csv = pd.concat([east_df, west_df], ignore_index=True)[
    ["team", "team_name", "conference", "model_prediction", "over_under", "difference", "pick"]
]
final_csv.to_csv(OUT_CSV, index=False)

# ------------------------------------------------------------
# CREATE IMAGE
# ------------------------------------------------------------
total_rows = len(table)
fig_height = 3 + total_rows * 0.38
fig, ax = plt.subplots(figsize=(14, fig_height))
ax.set_xlim(0, 1)
ax.set_ylim(0, total_rows + 5)
ax.axis("off")

ax.text(0.5, total_rows + 4.2, "NBA Projected Wins vs Market Over/Under",
        ha="center", va="center", fontsize=22, fontweight="bold")
ax.text(0.5, total_rows + 3.75,
        "GLM simulation projections rounded to the nearest 0.5 wins",
        ha="center", va="center", fontsize=12)

header_y = total_rows + 3.0
ax.add_patch(Rectangle((0.01, header_y - 0.32), 0.98, 0.56, color="#111111"))
for x, heading, align in [
    (0.12, "Team", "left"),
    (0.56, "GLM", "center"),
    (0.68, "O/U", "center"),
    (0.80, "Diff", "center"),
    (0.91, "Lean", "center")
]:
    ax.text(x, header_y, heading, ha=align, va="center",
            fontsize=11, color="white", fontweight="bold")

y_position = total_rows + 2.4
y_position = draw_section(ax, east_df, "Eastern Conference", y_position)
y_position -= 0.2
draw_section(ax, west_df, "Western Conference", y_position)

ax.text(0.01, 0.8, "Diff = GLM projected wins minus preseason over/under line.",
        ha="left", va="center", fontsize=10)
ax.text(0.01, 0.4,
        "Positive difference suggests an Over lean; negative difference suggests an Under lean.",
        ha="left", va="center", fontsize=10)

plt.tight_layout()
plt.savefig(OUT_IMAGE, dpi=300, bbox_inches="tight")
plt.close()

print("DONE")
print(f"Image saved to:\n{OUT_IMAGE}")
print(f"CSV saved to:\n{OUT_CSV}")
print("\nTop 10 positive differences:")
print(final_csv.sort_values("difference", ascending=False).head(10).to_string(index=False))
print("\nTop 10 negative differences:")
print(final_csv.sort_values("difference").head(10).to_string(index=False))
