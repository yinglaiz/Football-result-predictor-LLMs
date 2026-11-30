# Football Predictor

Predicts Premier League match results (home win / draw / away win) as probabilities. The plan is to track how accurate the predictions are over time and publish everything on a live dashboard.

The emphasis is on **honest evaluation**: time-ordered splits, no data leakage, proper scoring rules (log loss, Brier score), and comparison against simple baselines and bookmaker odds, reported even when the model loses.

## Status

| Stage | What | Status |
|---|---|---|
| 1 | Data ingestion: historical results → SQLite, with validation and tests | ✅ |
| 2 | Evaluation framework + baselines (base rates, Elo) vs. bookmakers | ✅ |
| 3 | Feature engineering + gradient boosting vs. baselines vs. bookmakers | ⏳ |
| 4 | FastAPI backend + Streamlit dashboard | |
| 5 | Scheduled updates, weekly retraining, prediction log | |
| 6 | Docker, CI (GitHub Actions), cloud deployment | |
| 7 | Plain-English questions via LLM text-to-SQL | |

## Results so far

Test seasons 2021-22 to 2025-26 (1,900 matches), each season predicted using only earlier matches. Lower log loss and Brier score are better.

| Model | Log loss (± SE) | Brier | Accuracy |
|---|---|---|---|
| Bookmakers (market average, margin removed) | 0.959 ± 0.011 | 0.570 | 55.3% |
| **Elo ratings** | **0.978 ± 0.012** | **0.583** | **53.4%** |
| Base rates (historical home/draw/away split) | 1.069 ± 0.006 | 0.647 | 44.2% |
| Uniform (1/3 each) | 1.099 | 0.667 | 44.2% |

- Elo closes **83%** of the gap between base rates and the bookmakers, using only past results.
- It stays **0.018** behind the bookmakers, who also see injuries, team news and market information.
- Elo's settings were tuned on separate validation seasons (2017-18 to 2020-21, log loss 0.974). The test score is almost identical, so the tuning didn't overfit.
- Accuracy is close for Elo and the bookmakers (53% vs 55%), while log loss separates them clearly. That's why log loss is the main metric.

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
python -m footy.evaluate          # score all models on the validation seasons
python -m footy.tune_elo          # choose Elo's settings by grid search (~1 min)
python -m footy.elo               # current Elo rating of every team
jupyter lab                       # notebooks/01_explore.ipynb: data exploration
```

`python -m footy.evaluate --split test` gives the final test scores. It's run once per stage, after all settings are fixed.

## How models are evaluated

- **Walk-forward splits:** to predict a season, a model trains only on matches played before it, then the window moves forward one season. A random split would let models learn from the future.
- **Three groups of seasons:**
  - 2005-06 to 2016-17: training history only.
  - 2017-18 to 2020-21: validation, used to compare ideas and tune settings.
  - 2021-22 to 2025-26: test, used once to report final results.
- **Scores:**
  - **Log loss** (main) punishes confident wrong predictions.
  - **Brier score** is a cross-check.
  - **Accuracy** is shown for reference only.
  - The **standard error (SE)** shows how much a score would vary with a different sample of matches. Differences smaller than it are treated as noise.
- **No same-day leakage:** all matches on a date are predicted before any of their results are used. A unit test checks that changing a result never changes an earlier prediction.

## Models

| Model | Idea |
|---|---|
| Uniform | 1/3 each outcome: the floor |
| Base rates | Historical home/draw/away split from training seasons; ignores who is playing |
| Elo | Team ratings updated after every match by K × (actual − expected result). A multinomial logistic regression maps the rating gap to home/draw/away probabilities. Settings (K, home advantage, summer regression, goal-margin weighting) are tuned by grid search on the validation seasons |
| Bookmakers | Market-average odds converted to probabilities with the margin removed: the benchmark |

## Data

Match results, shot statistics and pre-match odds come from **[football-data.co.uk](https://www.football-data.co.uk)**, which provides them free for analysis. The site publishes no explicit redistribution licence, so this repo:

- downloads data at runtime rather than committing it (`/data/` is git-ignored),
- caches finished seasons locally and waits between requests,
- credits the source here and on the dashboard.

Premier League data is loaded from **2005/06** onwards, the point from which odds and shot stats are consistently available.

### `matches` table

| Column | Notes |
|---|---|
| `match_id` | `league_date_home_away`, the primary key, so reloading never creates duplicates |
| `league`, `season`, `date` | date stored as ISO `YYYY-MM-DD` |
| `home_team`, `away_team`, `home_goals`, `away_goals`, `result` | `result` ∈ {H, D, A} |
| `home_shots`, `away_shots`, `home_shots_target`, `away_shots_target` | **post-match** stats: only ever used as features for *later* matches |
| `b365_*`, `avg_*` | pre-match decimal odds (Bet365, market average), used as a benchmark |

## Project structure

```
src/footy/
  config.py      paths, leagues, seasons, validation/test split
  db.py          SQLite schema + connection
  ingest.py      download → parse → validate → upsert
  data.py        load matches, odds → probabilities
  evaluate.py    walk-forward splits, log loss, Brier, accuracy
  baselines.py   uniform, base rates, bookmaker
  elo.py         Elo ratings + logistic regression
  tune_elo.py    grid search for Elo settings
  plotting.py    shared chart style
notebooks/
  01_explore.ipynb   data exploration
models/
  elo_params.json    tuned Elo settings
reports/             evaluation results (CSV)
tests/               unit tests + small sample data
```

## Design decisions

- **SQLite** for now: a single-file database with no server needed. Moving to Postgres for deployment (Stage 6) only changes the connection.
- **Validation before loading**: score/result consistency, valid odds and duplicate checks fail loudly instead of letting bad rows reach the model.
- **Idempotent upserts**: the pipeline can be re-run safely (e.g. on a weekly schedule) and only updates what changed.
- **One model interface**: every model receives past matches plus the season to predict, and returns home/draw/away probabilities. So any new model plugs into the same evaluation.

---
*Data: football-data.co.uk. This project is for analysis and learning, not betting advice.*
