import numpy as np
import pandas as pd
import pytest

from footy.elo import EloParams
from footy.evaluate import walk_forward_splits
from footy.models import FeatureModel, make_boosting, make_logistic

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


@pytest.fixture(autouse=True)
def fixed_elo_params(monkeypatch):
    """Use fixed Elo settings in tests, not whatever is saved in models/elo_params.json."""
    monkeypatch.setattr("footy.features.EloParams.load", classmethod(lambda cls, path=None: PARAMS))


@pytest.mark.parametrize("make", [make_logistic, make_boosting])
def test_probabilities_valid(make):
    df = league()
    _, train, test = next(walk_forward_splits(df, ["2019-20"]))
    probs = FeatureModel("m", make).predict(train, test)
    assert probs.shape == (len(test), 3)
    assert (probs >= 0).all()
    assert probs.sum(axis=1) == pytest.approx(np.ones(len(test)))


@pytest.mark.parametrize("make", [make_logistic, make_boosting])
def test_strong_team_favoured(make):
    df = league()
    _, train, test = next(walk_forward_splits(df, ["2019-20"]))
    probs = FeatureModel("m", make).predict(train, test)
    strong_home = test["home_team"].str.startswith("S") & test["away_team"].str.startswith("W")
    weak_home = test["home_team"].str.startswith("W") & test["away_team"].str.startswith("S")
    # columns are H, D, A: strong home team -> P(H) > P(A); weak home team -> P(A) > P(H)
    assert (probs[strong_home.to_numpy(), 0] > probs[strong_home.to_numpy(), 2]).mean() > 0.9
    assert (probs[weak_home.to_numpy(), 2] > probs[weak_home.to_numpy(), 0]).mean() > 0.9


def test_no_leakage_from_test_results():
    """Changing a test-season result must not change predictions on that date or earlier.
    (If the model were trained on test results, every prediction would change.)"""
    df = league()
    _, train, test = next(walk_forward_splits(df, ["2019-20"]))
    model = FeatureModel("m", make_logistic)
    before = model.predict(train, test)

    changed = test.copy()
    i = changed.index[45]
    changed.loc[i, ["home_goals", "away_goals", "result"]] = [9, 0, "H"]
    after = model.predict(train, changed)

    up_to_that_day = (test["date"] <= test.loc[i, "date"]).to_numpy()
    assert np.array_equal(before[up_to_that_day], after[up_to_that_day])
    assert not np.array_equal(before[~up_to_that_day], after[~up_to_that_day])
