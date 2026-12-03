"""Shared test helpers: a fake league where strong teams usually beat weak ones."""

import numpy as np
import pandas as pd
import pytest

from footy.elo import EloParams

PARAMS = EloParams(k=20, home_adv=0, regress=0, margin=False)


SEASONS = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(2010, 2020))  # 10 seasons, ~1,000 matches


def league(seasons=SEASONS, seed=0) -> pd.DataFrame:
    """Fake league: 'Strong' teams usually beat 'Weak' ones, wherever they play."""
    rng = np.random.default_rng(seed)
    strength = {"S1": 1.0, "S2": 0.8, "M1": 0.0, "M2": 0.0, "W1": -0.8, "W2": -1.0}
    teams = list(strength)
    rows = []
    for season in seasons:
        start = pd.Timestamp(f"{season[:4]}-08-10")
        for week in range(30):
            order = rng.permutation(teams)
            for h, a in zip(order[::2], order[1::2]):
                hg = rng.poisson(np.exp(0.3 + 0.5 * (strength[h] - strength[a])))
                ag = rng.poisson(np.exp(0.1 + 0.5 * (strength[a] - strength[h])))
                rows.append((season, start + pd.Timedelta(weeks=week), h, a, hg, ag))
    df = pd.DataFrame(rows, columns=["season", "date", "home_team", "away_team", "home_goals", "away_goals"])
    df["result"] = np.select(
        [df["home_goals"] > df["away_goals"], df["home_goals"] < df["away_goals"]], ["H", "A"], "D"
    )
    df["home_shots_target"] = df["home_goals"] * 2 + 2
    df["away_shots_target"] = df["away_goals"] * 2 + 2
    df["match_id"] = (
        df["date"].dt.strftime("%Y-%m-%d")
        + "_"
        + df["home_team"].astype(str)
        + "_"
        + df["away_team"].astype(str)
    )
    return df.sort_values("date", kind="stable").reset_index(drop=True)


@pytest.fixture
def fixed_settings(monkeypatch, tmp_path):
    """Tests use fixed settings, not whatever is tuned and saved in models/ or chosen in config."""
    monkeypatch.setattr("footy.features.EloParams.load", classmethod(lambda cls, path=None: PARAMS))
    monkeypatch.setattr("footy.models.LOGISTIC_PARAMS_PATH", tmp_path / "none.json")
    monkeypatch.setattr("footy.models.BOOSTING_PARAMS_PATH", tmp_path / "none.json")
    monkeypatch.setattr(
        "footy.config.FEATURE_GROUPS_USED", ["elo", "form", "goals", "shots", "venue", "rest"]
    )
