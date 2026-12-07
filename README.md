# Football Predictor

Predicts Premier League match results (home win / draw / away win) as probabilities. The plan is to track how accurate the predictions are over time and publish everything on a live dashboard.

The emphasis is on **honest evaluation**: time-ordered splits, no data leakage, proper scoring rules (log loss, Brier score), paired significance tests, and comparison against simple baselines and bookmaker odds, reported even when a model loses.

## Status

| Stage | What | Status |
|---|---|---|
| 1 | Data ingestion: historical results → SQLite, with validation and tests | ✅ |
| 2 | Evaluation framework + baselines (base rates, Elo) vs. bookmakers | ✅ |
| 3 | Feature engineering, logistic regression and gradient boosting, ablation, tuning | ✅ |
| 3+ | Experiment: European fixtures as fatigue features (no gain, not used) | ✅ |
| 4 | FastAPI backend + Streamlit dashboard | |
| 5 | Scheduled updates, weekly retraining, prediction log | |
| 6 | Docker, CI (GitHub Actions), cloud deployment | |
| 7 | Plain-English questions via LLM text-to-SQL | |

## Results

Test seasons 2021-22 to 2025-26 (1,900 matches), run once after every choice was fixed. Each season is predicted using only earlier matches. Lower log loss and Brier score are better. "vs Elo" is a paired, match-by-match comparison.

| Model | Log loss (± SE) | Brier | Accuracy | vs Elo (95% interval) | Seasons better than Elo |
|---|---|---|---|---|---|
| Bookmakers (market average, margin removed) | 0.959 ± 0.011 | 0.570 | 55.3% | −0.018 (−0.026 to −0.011) | 5/5 |
| **Logistic regression (Elo + shots)** | **0.974 ± 0.011** | **0.579** | **53.5%** | **−0.004 (−0.008 to −0.0002)** | **4/5** |
| Elo ratings | 0.978 ± 0.012 | 0.583 | 53.4% | — | — |
| Gradient boosting (Elo + shots, tuned) | 0.984 ± 0.011 | 0.586 | 53.0% | +0.007 (+0.002 to +0.012) | 0/5 |
| Base rates (historical home/draw/away split) | 1.069 ± 0.006 | 0.647 | 44.2% | +0.091 | 0/5 |
| Uniform (1/3 each) | 1.099 | 0.667 | 44.2% | +0.121 | 0/5 |

**Key findings**

- **The final model, logistic regression on Elo ratings plus shots on target, beats Elo**: the 95% interval excludes zero, and it wins in 4 of 5 test seasons. It gets 87% of the way from base rates to the bookmakers.
- **Fewer features worked better.** An ablation study cut 17 features to 7 (Elo + shots on target). That doubled the validation gain over Elo, because goals, form, venue form and rest days added noise.
- **Gradient boosting didn't help.** Its best tuned settings used depth-1 trees, so there were no feature interactions to exploit. Its small validation edge came from picking the best of 40 random settings (selection bias): it lost to Elo in every test season.
- **All models are well calibrated:** calibration errors are 0.018–0.031 for every model and outcome.
- **Still behind the bookmakers** by 0.014, in all 5 seasons. They also see injuries, team news and market information.
- **Draws are barely modelled:** neither Elo nor shots says when a draw is especially likely.

![Calibration on the test seasons](reports/calibration_test.png)

## Experiment: does fixture congestion matter?

Clubs playing in Europe have busier schedules. Does tiredness explain results the model misses?

- **Data:** every Champions League, Europa League and Conference League match of Premier League clubs, 2005-06 to 2025-26 (1,644 club appearances), from two open datasets plus 44 hand-checked 2025-26 fixtures (see [Data](#data)).
- **Features**, 3 per team, from games before the match day only: days since the last game in any competition; whether the team played in Europe in the last 4 days; games in the last 14 days.
- **Method:** add them to the final model and compare match by match. The main test (logistic regression, all congestion features) and the rule "keep only if clearly better" were fixed before the run.

| Seasons | Elo + shots | + congestion | Difference (95% interval) | Seasons better | Verdict |
|---|---|---|---|---|---|
| Validation 2017-18 to 2020-21 | 0.9690 | 0.9716 | +0.0026 (+0.0003 to +0.0050) | 0/4 | Worse |
| Test 2021-22 to 2025-26 (run once) | 0.9735 | 0.9731 | −0.0004 (−0.0019 to +0.0011) | 3/5 | No clear difference |

**No gain, so the features are not used.**

- In raw averages, teams coming off a European game won *more* often. That was team strength: Europe's teams are the strong ones, and once Elo is in the model the effect is about zero.
- Gradient boosting agrees: no clear difference on either set of seasons.
- A small fatigue effect can't be ruled out: only about 8% of teams play a league match within 4 days of a European game, big clubs rotate their squads, and counting games ignores minutes played.

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
python -m footy.ingest            # downloads ~21 seasons, builds data/football.db (~1 min)
python -m pytest                  # runs offline tests
```

Then:

```bash
python -m footy.evaluate          # score all models on the validation seasons, with paired comparisons
python -m footy.features          # build pre-match features and print a sanity check
python -m footy.europe            # European fixtures, for the congestion experiment (optional)
python -m footy.compare_features  # does adding the congestion features help? (validation seasons)
python -m footy.ablation          # which feature groups help (validation seasons)
python -m footy.tune_elo          # choose Elo's settings by grid search (~1 min)
python -m footy.tune_models       # tune logistic regression and gradient boosting (~1 min)
python -m footy.elo               # current Elo rating of every team
jupyter lab                       # notebooks/01_explore.ipynb: data exploration
```

Final results, run once per stage after all settings are fixed:

```bash
python -m footy.evaluate --split test
python -m footy.analysis --split test   # calibration chart, coefficients, permutation importance
python -m footy.compare_features --split test
```

## How models are evaluated

- **Walk-forward splits:** to predict a season, a model trains only on matches played before it, then the window moves forward one season. A random split would let models learn from the future.
- **Three groups of seasons:**
  - 2005-06 to 2016-17: training history only.
  - 2017-18 to 2020-21: validation, used for every choice (features, settings).
  - 2021-22 to 2025-26: test, used once to report final results.
- **Scores:**
  - **Log loss** (main) punishes confident wrong predictions.
  - **Brier score** is a cross-check.
  - **Accuracy** is shown for reference only.
- **Paired comparison:** two models are compared match by match. The mean difference in log loss, with its standard error and 95% interval, cancels out match difficulty, so it detects differences 3–5× smaller than comparing two separate scores.
- **No leakage:** features use only earlier matches, and all matches on a date are predicted before any of their results are used. Unit tests check that changing a result never changes an earlier prediction or feature.

## Models

| Model | Idea |
|---|---|
| Uniform | 1/3 each outcome: the floor |
| Base rates | Historical home/draw/away split from training seasons; ignores who is playing |
| Elo | Team ratings updated after every match by K × (actual − expected result). A logistic regression maps the rating gap to home/draw/away probabilities. Settings tuned by grid search |
| **Logistic regression** (final) | Multinomial logistic regression on 7 pre-match features: home and away Elo and their gap, plus each team's shots on target for and against over its last 10 matches. Missing values: median plus a missing flag; features standardised; regularisation C = 0.01 |
| Gradient boosting | scikit-learn `HistGradientBoostingClassifier` on the same features, tuned by random search. Kept as a comparison |
| Bookmakers | Market-average odds converted to probabilities with the margin removed: the benchmark, never used as a feature |

**Features** (`src/footy/features.py`) are computed per team from its previous matches only. Six groups were built: Elo, form, goals, shots, venue form and rest days. The ablation kept Elo and shots; the choice is set in `FEATURE_GROUPS_USED` in `config.py`. A seventh group, fixture congestion, was tested separately and not used (see the experiment above).

## Data

Match results, shot statistics and pre-match odds come from **[football-data.co.uk](https://www.football-data.co.uk)**, which provides them free for analysis. The site publishes no explicit redistribution licence, so this repo:

- downloads data at runtime rather than committing it (`/data/` is git-ignored),
- caches finished seasons locally and waits between requests,
- credits the source here and on the dashboard.

Premier League data is loaded from **2005/06** onwards, the point from which odds and shot stats are consistently available.

**European fixtures** (only their dates, for the congestion experiment):

- 2005-06 to 2024-25: [schochastics/football-data](https://github.com/schochastics/football-data), licensed ODC-By 1.0 (attribution).
- 2025-26 Champions League and all qualifiers: [openfootball/champions-league](https://github.com/openfootball/champions-league), CC0 (public domain).
- 2025-26 Europa and Conference League from the league phase: compiled by hand from UEFA.com results pages and checked against Wikipedia (`src/footy/resources/`).

The sources agree on every date they share. Domestic cups are not included.

### `matches` table

| Column | Notes |
|---|---|
| `match_id` | `league_date_home_away`, the primary key, so reloading never creates duplicates |
| `league`, `season`, `date` | date stored as ISO `YYYY-MM-DD` |
| `home_team`, `away_team`, `home_goals`, `away_goals`, `result` | `result` ∈ {H, D, A} |
| `home_shots`, `away_shots`, `home_shots_target`, `away_shots_target` | **post-match** stats: only ever used as features for *later* matches |
| `b365_*`, `avg_*` | pre-match decimal odds (Bet365, market average), used as a benchmark |

### `european_matches` table

Rebuilt from the sources on every run, so re-running is safe.

| Column | Notes |
|---|---|
| `date`, `team` | the primary key: one row per Premier League club per European match |
| `opponent`, `venue` | `venue` ∈ {H, A} |
| `competition` | CL, EL or ECL |
| `source` | which of the three sources the row came from |

## Project structure

```
src/footy/
  config.py        paths, seasons, validation/test split, feature groups used
  db.py            SQLite schema + connection
  ingest.py        download → parse → validate → upsert
  europe.py        European fixtures from three sources → european_matches table
  data.py          load matches, odds → probabilities
  features.py      leakage-safe pre-match features (rolling, per team)
  evaluate.py      walk-forward splits, log loss, Brier, paired comparison
  baselines.py     uniform, base rates, bookmaker
  elo.py           Elo ratings + logistic regression
  models.py        logistic regression and gradient boosting on features
  ablation.py      which feature groups help
  tune_elo.py      grid search for Elo settings
  tune_models.py   grid / random search for the feature models
  analysis.py      calibration, coefficients, permutation importance
  compare_features.py  does adding features help? (paired comparison)
  plotting.py      shared chart style
  resources/       hand-compiled 2025-26 European fixtures, with sources
notebooks/
  01_explore.ipynb   data exploration
models/              tuned settings (Elo, logistic, boosting) as JSON
reports/             evaluation results (CSV) and calibration chart
tests/               68 unit tests + small sample data
```

## Design decisions

- **SQLite** for now: a single-file database with no server needed. Moving to Postgres for deployment (Stage 6) only changes the connection.
- **Validation before loading**: score/result consistency, valid odds and duplicate checks fail loudly instead of letting bad rows reach the model.
- **Idempotent upserts**: the pipeline can be re-run safely (e.g. on a weekly schedule) and only updates what changed.
- **One model interface**: every model receives past matches plus the season to predict, and returns home/draw/away probabilities. So any new model plugs into the same evaluation.
- **Every choice made on validation, never on test**: feature groups, Elo settings, C and boosting settings. Nothing was changed after the test run.
- **Prefer the simpler model** when the flexible one doesn't clearly win.
- **Decision rules before results**: in the congestion experiment, the main test and the keep rule were fixed before running it, so the result couldn't shape the rule.

---
*Data: football-data.co.uk; European fixtures: schochastics/football-data (ODC-By 1.0), openfootball (CC0), UEFA.com. This project is for analysis and learning, not betting advice.*
