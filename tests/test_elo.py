import numpy as np
import pandas as pd
import pytest

from footy.elo import START_RATING, Elo, EloParams, expected_home_score, margin_multiplier, run_elo

NO_HOME = EloParams(k=20, home_adv=0, regress=0, margin=False)


def matches(rows: list[tuple]) -> pd.DataFrame:
    """rows: (season, date, home, away, home_goals, away_goals)."""
    df = pd.DataFrame(rows, columns=["season", "date", "home_team", "away_team", "home_goals", "away_goals"])
    df["date"] = pd.to_datetime(df["date"])
    df["result"] = np.select(
        [df["home_goals"] > df["away_goals"], df["home_goals"] < df["away_goals"]], ["H", "A"], "D"
    )
    return df


def test_expected_score_formula():
    assert expected_home_score(0) == 0.5
    assert expected_home_score(400) == pytest.approx(10 / 11)  # 400 points better = 10:1 favourite
    assert expected_home_score(-400) == pytest.approx(1 / 11)


def test_margin_multiplier():
    assert [margin_multiplier(g) for g in (0, 1, -1, 2, 3)] == [1.0, 1.0, 1.0, 1.5, 1.75]


def test_winner_gains_what_loser_loses():
    df = matches([("2019-20", "2019-08-10", "A", "B", 2, 0)])
    diffs, ratings = run_elo(df, NO_HOME)
    assert diffs[0] == 0  # equal teams before kick-off
    assert ratings["A"] == START_RATING + 10  # K * (1 - 0.5)
    assert ratings["B"] == START_RATING - 10


def test_same_day_matches_do_not_see_each_other():
    df = matches(
        [
            ("2019-20", "2019-08-10", "A", "B", 3, 0),
            ("2019-20", "2019-08-10", "C", "A", 0, 0),  # same date: must not know A just won
            ("2019-20", "2019-08-17", "C", "A", 0, 0),  # next week: must know
        ]
    )
    diffs, _ = run_elo(df, NO_HOME)
    assert diffs[1] == 0
    assert diffs[2] < 0  # A is now rated higher than C


def test_no_leakage_future_results_never_change_past_predictions():
    rng = np.random.default_rng(1)
    teams = list("ABCDEF")
    rows = []
    for week in range(30):
        date = pd.Timestamp("2019-08-10") + pd.Timedelta(weeks=week)
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            rows.append(("2019-20", date, h, a, int(rng.integers(0, 4)), int(rng.integers(0, 4))))
    df = matches(rows)
    before, _ = run_elo(df, NO_HOME)

    changed = df.copy()
    i = 45  # flip one result in week 15
    changed.loc[i, ["home_goals", "away_goals", "result"]] = [9, 0, "H"]
    after, _ = run_elo(changed, NO_HOME)

    same_or_earlier = (df["date"] <= df.loc[i, "date"]).to_numpy()
    assert np.array_equal(before[same_or_earlier], after[same_or_earlier])  # the past is untouched
    assert not np.array_equal(before[~same_or_earlier], after[~same_or_earlier])  # the future reacts


def test_promoted_team_inherits_relegated_rating_and_regression():
    df = matches(
        [
            ("2018-19", "2018-08-10", "A", "B", 3, 0),
            ("2019-20", "2019-08-10", "A", "C", 0, 0),  # B relegated, C promoted
        ]
    )
    p = EloParams(k=20, home_adv=0, regress=0.5, margin=False)
    diffs, _ = run_elo(df, p)
    # end of 2018-19: A 1510, B 1490 (mean 1500). C inherits B's 1490.
    # regress 50% to the mean: A 1505, C 1495 -> gap 10
    assert diffs[1] == pytest.approx(10)


def test_unsorted_input_rejected():
    df = matches([("2019-20", "2019-08-17", "A", "B", 1, 0), ("2019-20", "2019-08-10", "B", "A", 1, 0)])
    with pytest.raises(ValueError, match="sorted"):
        run_elo(df, NO_HOME)


def test_elo_model_favours_the_stronger_team():
    rng = np.random.default_rng(0)
    rows = []
    for season in range(2015, 2019):
        for week in range(38):
            date = pd.Timestamp(f"{season}-08-10") + pd.Timedelta(weeks=week)
            # "Strong" beats "Weak" most of the time, wherever they play
            home, away = ("Strong", "Weak") if week % 2 else ("Weak", "Strong")
            strong_goals, weak_goals = int(rng.integers(1, 4)), int(rng.integers(0, 2))
            hg, ag = (strong_goals, weak_goals) if home == "Strong" else (weak_goals, strong_goals)
            rows.append((f"{season}-{(season + 1) % 100:02d}", date, home, away, hg, ag))
    df = matches(rows)
    train, test = df[df["season"] != "2018-19"], df[df["season"] == "2018-19"]
    probs = Elo(NO_HOME).predict(train, test)

    assert probs.shape == (len(test), 3)
    assert probs.sum(axis=1) == pytest.approx(np.ones(len(test)))
    strong_home = (test["home_team"] == "Strong").to_numpy()
    assert (probs[strong_home, 0] > probs[strong_home, 2]).all()  # P(home win) > P(away win)
    assert (probs[~strong_home, 2] > probs[~strong_home, 0]).all()  # P(away win) > P(home win)
