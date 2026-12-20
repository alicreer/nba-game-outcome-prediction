[README.md](https://github.com/user-attachments/files/36624493/README.md)
# Predicting NBA Game Outcomes Using Machine Learning

**A comparative study of statistical and machine learning models, with a simulation of the 2026–27 NBA season.**

I built this project to explore how well NBA game outcomes can be predicted using information available before tip-off. My main aim was not simply to find the model with the highest accuracy, but to understand which features contribute to predictions, how reliable the estimated win probabilities are, and whether more complex models offer a meaningful improvement over logistic regression.

The project combines Python, SQL, statistical modelling and machine learning, before using the fitted probabilities in a Monte Carlo simulation of the remaining 2026–27 regular-season games.

There is also an accompanying report: [TO BE UPLOADED]

## What I did

I collected team-level game results across the 2022–23 to 2026–27 seasons, cleaned and reshaped them into a game-level dataset, and developed pre-game features covering team form and underlying performance. These include rolling points differentials, offensive and defensive ratings, Elo rating differences, season-to-date performance and back-to-back scheduling.

I then compared five approaches:

- **Binomial GLM (logistic regression)** — an interpretable statistical benchmark.
- **Decision tree** — a simple non-linear model.
- **Random forest** — an ensemble of decision trees.
- **Gradient boosting** — a sequential ensemble model.
- **XGBoost** — a regularised gradient-boosted tree model.

I assessed each model using accuracy and ROC-AUC, alongside log loss, Brier score and calibration. The distinction matters: a model that identifies the winning team most often is not necessarily the model that gives the most useful probabilities.

## Model evaluation

To reflect how a model would be used in practice, I split the data chronologically rather than randomly:

| Stage | Seasons |
| --- | --- |
| Initial training | 2022–23 and 2023–24 |
| Validation and model selection | 2024–25 |
| Final training | 2022–23 through 2024–25 |
| Final evaluation | 2025–26 |

The same seven final features were used across the five models for a fair comparison.

### Results on the 2025–26 season

| Model | Accuracy | ROC-AUC | Log loss | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression (GLM) | 67.74% | 0.7372 | **0.5966** | **0.2051** |
| Decision tree | 68.40% | 0.7236 | 0.6096 | 0.2100 |
| Random forest | 68.49% | **0.7387** | 0.5996 | 0.2062 |
| Gradient boosting | 68.98% | 0.7352 | 0.6008 | 0.2068 |
| XGBoost | **69.07%** | 0.7341 | 0.6023 | 0.2072 |

**XGBoost achieved the highest classification accuracy**, correctly predicting around 69% of games. However, **logistic regression produced the lowest log loss and Brier score**, indicating more reliable win probabilities on this evaluation set. Random forest achieved the highest ROC-AUC, although the differences between models were relatively small.

![Comparison of model accuracy](results/figures/day6/model_accuracy.png)

![Model probability calibration](results/figures/day6/model_calibration.png)

## What I found

**Elo rating difference was consistently the most influential feature.** Permutation importance showed that team strength, as captured by Elo, made a substantial contribution across the models. Recent points differential and team efficiency measures also helped, although their importance varied by approach.

![GLM permutation importance](results/figures/day6/importance_glm.png)

![XGBoost permutation importance](results/figures/day6/importance_xgboost.png)

I also tested whether combining the GLM and XGBoost probabilities would improve performance. The validation results did not support a blended model: the lowest log loss came from using the GLM alone. I therefore retained the simpler model for probability-based simulations rather than introducing additional complexity without a demonstrated benefit.

## Simulating the 2026–27 season

I used the GLM's estimated win probabilities to simulate the remaining 2026–27 regular-season fixtures repeatedly, producing a distribution of possible win totals for each team. This extends the project beyond predicting individual games to estimating how uncertainty across many games affects the final standings.

I also compared the simulated mean win totals with published preseason over/under lines as an external reference point. This is a **comparison of projections, not a validated betting strategy**: the simulation uses information from games already played in 2026–27, whereas the market lines were set before the season.

![GLM projected wins compared with preseason over/under lines](results/figures/day6/NBA_over_under_comparison.png)

The following plots provide further insight into the GLM's predicted probabilities and calibration.

![GLM predicted probability distribution](figures/NBA_probability_distribution.png)

![GLM calibration curve](figures/NBA_calibration_curve.png)

## Project structure

```text
NBA Project/
├── NBA_DATA.py                  # Initial data preparation
├── NBA_OVUN_VS_MODEL.py         # Season projections vs preseason totals
├── data/                        # Processed data and analysis outputs
├── ml/                          # Tree models, ensembles and comparisons
├── sql/                         # SQL data processing
├── src/                         # Feature engineering and GLM modelling
│   ├── simulations/             # Monte Carlo season simulation
│   └── testing/                 # Feature and model diagnostics
├── simulations/results/GLM/     # Simulated season outputs
├── results/                     # Evaluation tables and figures
├── figures/                     # Additional graphics
└── requirements.txt             # Python dependencies
```

## Tools and methods

**Python:** pandas, NumPy, scikit-learn, statsmodels, XGBoost and Matplotlib  
**SQL:** SQLite for data handling and analysis  
**Statistical methods:** Binomial GLMs, chronological validation, feature engineering, permutation importance, probability calibration and Monte Carlo simulation

## Running the project

Clone the repository and create a Python virtual environment:

```bash
git clone https://github.com/alicreer/nba-game-outcome-prediction.git
cd nba-game-outcome-prediction
python -m venv .venv
```

Activate the environment, then install the dependencies:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The repository contains the analysis code, processed outputs and visualisations. **The original season-by-season source CSVs are not included**, so reproducing every data-preparation and model-training step requires obtaining the underlying game results and placing them in `data/raw/` with the filenames expected by the scripts. Some figure-generation code also expects locally stored team logos, which are not distributed here. The supplied results and plots can be inspected without regenerating the full pipeline.

## Limitations and next steps

There are several important limitations. NBA outcomes depend on factors such as injuries, changing line-ups and player availability that are not fully represented by the team-level features used here. A team's recent performance is also an imperfect guide to its next game.

Although the evaluation uses chronological splits, some feature development and analysis involved looking at the 2025–26 results, so those results should not be described as an entirely untouched, independent test. A stronger follow-up would freeze the modelling pipeline and evaluate it prospectively on games that occur after the model has been finalised.

Future improvements could include player-level availability, more detailed rest and travel measures, and a fully reproducible data-ingestion pipeline. I would also like to track predictions made before tip-off through the rest of the 2026–27 season to see how the models perform on genuinely new games.

---

**Author:** Alistair Creer  
Final-year Mathematics with Statistics student  
[GitHub repository](https://github.com/alicreer/nba-game-outcome-prediction)
