"""Elo ratings: every team has a strength number that rises when it does better than expected.

How it works, match by match:
1. Before kick-off, the rating gap (home - away + home advantage) gives the home team's
   expected score: 1 = win, 0.5 = draw, 0 = loss.
2. After the match, both ratings move by K x (actual score - expected score).
   An upset moves ratings a lot; an expected result barely moves them.
3. A logistic regression, fitted on training seasons only, turns the rating gap into
   home/draw/away probabilities (Elo alone doesn't say how likely a draw is).

Usage:
    python -m footy.elo        # print the current rating of every team
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from footy import config
from footy.data import OUTCOMES

PARAMS_PATH = config.ROOT / "models" / "elo_params.json"
START_RATING = 1500.0
SCORE = {"H": 1.0, "D": 0.5, "A": 0.0}


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0  # how far ratings move after each match
    home_adv: float = 60.0  # rating points added to the home team
    regress: float = 0.2  # at each new season, move ratings this share of the way back to average
    margin: bool = False  # True = bigger wins move ratings more

    @classmethod
    def load(cls, path: Path = PARAMS_PATH) -> "EloParams":
        return cls(**json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path: Path = PARAMS_PATH) -> None:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")


def expected_home_score(diff: float) -> float:
    """Rating gap -> expected score for the home team (standard Elo formula)."""
    return 1.0 / (1.0 + 10 ** (-diff / 400))


def margin_multiplier(goal_diff: int) -> float:
    """Scale K by the winning margin (as used by World Football Elo ratings)."""
    gd = abs(goal_diff)
    return 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8


def _start_season(ratings: dict, teams: set, p: EloParams) -> dict:
    """New season: promoted teams take over the average rating of the relegated teams,
    then everyone is pulled part of the way back to the league average."""
    if not ratings:
        return {t: START_RATING for t in teams}
    mean = float(np.mean(list(ratings.values())))
    leaving = [r for t, r in ratings.items() if t not in teams]
    newcomer = float(np.mean(leaving)) if leaving else mean
    return {t: mean + (ratings.get(t, newcomer) - mean) * (1 - p.regress) for t in teams}


def pre_match_ratings(df: pd.DataFrame, p: EloParams) -> tuple[np.ndarray, np.ndarray, dict]:
    """Go through matches in date order. Returns:
    - each team's rating BEFORE each match: (home ratings, away ratings), one per row of df
    - the ratings after the last match

    All matches on the same date are predicted before any of them updates the ratings,
    so a prediction never uses a result from the same day or later.
    """
    if not df["date"].is_monotonic_increasing:
        raise ValueError("matches must be sorted by date")
    dates = df["date"].to_numpy()
    seasons = df["season"].to_numpy()
    home, away = df["home_team"].to_numpy(), df["away_team"].to_numpy()
    scores = df["result"].map(SCORE).to_numpy()
    goal_diff = (df["home_goals"] - df["away_goals"]).to_numpy()
    teams_by_season = {s: set(g["home_team"]) | set(g["away_team"]) for s, g in df.groupby("season")}

    home_r, away_r, diffs = np.empty(len(df)), np.empty(len(df)), np.empty(len(df))
    ratings: dict = {}
    season = None
    i, n = 0, len(df)
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:  # rows i..j-1 are all on the same date
            j += 1
        if seasons[i] != season:
            season = seasons[i]
            ratings = _start_season(ratings, teams_by_season[season], p)
        for m in range(i, j):  # 1) predict the whole day...
            home_r[m], away_r[m] = ratings[home[m]], ratings[away[m]]
            diffs[m] = home_r[m] + p.home_adv - away_r[m]
        for m in range(i, j):  # 2) ...then learn from its results
            k = p.k * (margin_multiplier(goal_diff[m]) if p.margin else 1.0)
            change = k * (scores[m] - expected_home_score(diffs[m]))
            ratings[home[m]] += change
            ratings[away[m]] -= change
        i = j
    return home_r, away_r, ratings


def run_elo(df: pd.DataFrame, p: EloParams) -> tuple[np.ndarray, dict]:
    """Rating gap BEFORE each match (home - away + home advantage), and the final ratings."""
    home_r, away_r, ratings = pre_match_ratings(df, p)
    return home_r + p.home_adv - away_r, ratings


class Elo:
    """Elo ratings + a logistic regression mapping the rating gap to H/D/A probabilities."""

    def __init__(self, params: EloParams | None = None, name: str = "elo"):
        self.params = params or EloParams.load()
        self.name = name

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        diffs, _ = run_elo(pd.concat([train, test]), self.params)
        x_train, x_test = diffs[: len(train)], diffs[len(train) :]

        # Skip the first season when fitting: everyone starts at 1500, so its gaps mean little.
        fit = (train["season"] != train["season"].iloc[0]).to_numpy()
        if fit.sum() < 100:  # tiny datasets: use everything
            fit = np.ones(len(train), dtype=bool)
        clf = LogisticRegression().fit(x_train[fit, None] / 100, train["result"].to_numpy()[fit])

        probs = clf.predict_proba(x_test[:, None] / 100)
        order = [list(clf.classes_).index(o) for o in OUTCOMES]  # sklearn sorts classes A, D, H
        return probs[:, order]


def current_ratings(df: pd.DataFrame, params: EloParams | None = None) -> pd.Series:
    """Latest rating of every team in the most recent season, strongest first."""
    _, ratings = run_elo(df, params or EloParams.load())
    return pd.Series(ratings, name="elo").sort_values(ascending=False).round(0)


if __name__ == "__main__":
    from footy.data import load_matches

    print(current_ratings(load_matches()).to_string())
