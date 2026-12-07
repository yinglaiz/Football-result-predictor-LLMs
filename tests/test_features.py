import numpy as np
import pandas as pd
import pytest

from footy.elo import EloParams
from footy.features import FEATURE_GROUPS, FEATURES, REST_CAP_DAYS, build_features

PARAMS = EloParams(k=20, home_adv=0, regress=0, margin=False)


def matches(rows: list[tuple]) -> pd.DataFrame:
    """rows: (date, home, away, home_goals, away_goals). Shots on target = goals + 2."""
    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"])
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = df["date"].map(lambda d: f"{d.year if d.month >= 7 else d.year - 1}")
    df["result"] = np.select(
        [df["home_goals"] > df["away_goals"], df["home_goals"] < df["away_goals"]], ["H", "A"], "D"
    )
    df["home_shots_target"] = df["home_goals"] + 2
    df["away_shots_target"] = df["away_goals"] + 2
    df["match_id"] = df["date"].dt.strftime("%Y-%m-%d") + "_" + df["home_team"] + "_" + df["away_team"]
    return df


def random_league(weeks: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = list("ABCDEF")
    rows = []
    for week in range(weeks):
        date = pd.Timestamp("2019-08-10") + pd.Timedelta(weeks=week)
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            rows.append((date, h, a, int(rng.integers(0, 4)), int(rng.integers(0, 4))))
    return matches(rows)


def test_output_has_one_row_per_match_in_order():
    df = random_league()
    X = build_features(df, PARAMS)
    assert list(X.columns) == FEATURES
    assert len(X) == len(df)
    assert X.index.equals(df.index)


def test_no_leakage_future_results_never_change_past_features():
    df = random_league()
    before = build_features(df, PARAMS)

    changed = df.copy()
    i = 45  # change one match in week 15 to a 9-0 home win
    changed.loc[i, ["home_goals", "away_goals", "result"]] = [9, 0, "H"]
    changed.loc[i, ["home_shots_target", "away_shots_target"]] = [15, 0]
    after = build_features(changed, PARAMS)

    up_to_that_day = (df["date"] <= df.loc[i, "date"]).to_numpy()
    pd.testing.assert_frame_equal(before[up_to_that_day], after[up_to_that_day])  # past untouched
    assert not before[~up_to_that_day].equals(after[~up_to_that_day])  # later matches react


def test_form_uses_previous_matches_only():
    # Team A: win, win, draw, then the match we look at
    df = matches(
        [
            ("2019-08-10", "A", "B", 2, 0),
            ("2019-08-17", "C", "A", 0, 1),
            ("2019-08-24", "A", "D", 1, 1),
            ("2019-08-31", "A", "E", 0, 5),  # A's result here must not count in its own form
        ]
    )
    X = build_features(df, PARAMS)
    assert X.loc[3, "home_pts5"] == pytest.approx((3 + 3 + 1) / 3)
    assert np.isnan(X.loc[1, "away_pts5"])  # only 1 previous match: too little evidence
    assert np.isnan(X.loc[3, "home_gf10"])  # 10-match averages need at least 5 previous matches


def test_venue_form_counts_only_home_matches_for_home_team():
    df = matches(
        [
            ("2019-08-10", "A", "B", 1, 0),  # A home win
            ("2019-08-17", "C", "A", 3, 0),  # A away loss: ignored for A's home form
            ("2019-08-24", "A", "D", 2, 0),  # A home win
            ("2019-08-31", "E", "A", 3, 0),  # A away loss: ignored
            ("2019-09-07", "A", "F", 1, 0),  # A home win
            ("2019-09-14", "A", "B", 0, 0),  # look here
        ]
    )
    X = build_features(df, PARAMS)
    assert X.loc[5, "home_home_pts5"] == pytest.approx(3.0)  # 3 home wins
    assert X.loc[5, "home_pts5"] == pytest.approx((3 + 0 + 3 + 0 + 3) / 5)  # all venues


def test_rest_days_capped_and_missing_for_first_match():
    df = matches(
        [
            ("2019-08-10", "A", "B", 1, 0),
            ("2019-08-14", "A", "C", 1, 0),  # 4 days later
            ("2019-10-01", "A", "D", 1, 0),  # 48 days later -> capped
        ]
    )
    X = build_features(df, PARAMS)
    assert np.isnan(X.loc[0, "home_rest"])
    assert X.loc[1, "home_rest"] == 4
    assert X.loc[2, "home_rest"] == REST_CAP_DAYS


def test_form_resets_after_a_long_absence():
    rows = [(f"2015-0{m}-01", "A", "B", 2, 0) for m in range(1, 7)]  # A wins 6 times in 2015
    rows.append(("2019-08-10", "A", "C", 0, 0))  # A returns 4 years later
    X = build_features(matches(rows), PARAMS)
    assert np.isnan(X.loc[6, "home_pts5"])  # old form is stale: treated as unknown


# ---------- congestion (European games) ----------


def european(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "team"]).assign(date=lambda d: pd.to_datetime(d["date"]))


CONGESTION_LEAGUE = [
    ("2019-08-10", "A", "B", 1, 0),  # Sat
    ("2019-08-18", "C", "A", 0, 0),  # Sun: A played in Europe on Thu 15th
    ("2019-08-31", "A", "D", 2, 1),  # Sat: A's last European game was 11 days ago
]


def test_congestion_counts_european_games_before_kickoff():
    df = matches(CONGESTION_LEAGUE)
    X = build_features(df, PARAMS, european=european([("2019-08-15", "A"), ("2019-08-20", "A")]))
    # match 1 (Sun 18th): A's last game was Europe on Thu 15th -> 3 days' rest, Europe within 4 days
    assert X.loc[1, "away_rest_all"] == 3
    assert X.loc[1, "away_europe_4d"] == 1
    assert X.loc[1, "away_games_14d"] == 2  # league on 10th + Europe on 15th
    # match 2 (Sat 31st): last game Europe on Tue 20th -> 11 days, not within 4 days
    assert X.loc[2, "home_rest_all"] == 11
    assert X.loc[2, "home_europe_4d"] == 0
    assert X.loc[2, "home_games_14d"] == 2  # window 17th-30th: league on 18th + Europe on 20th
    # C has no European games: congestion = league games only
    assert X.loc[1, "home_europe_4d"] == 0


def test_congestion_never_uses_later_european_games():
    df = matches(CONGESTION_LEAGUE)
    before = build_features(df, PARAMS, european=european([("2019-08-15", "A")]))
    after = build_features(df, PARAMS, european=european([("2019-08-15", "A"), ("2019-09-05", "A")]))
    pd.testing.assert_frame_equal(before, after)  # a European game after every match changes nothing


def test_congestion_missing_without_european_data_or_outside_coverage():
    df = matches(CONGESTION_LEAGUE)
    assert build_features(df, PARAMS)["home_rest_all"].isna().all()  # no European table given
    late = matches([("2026-08-15", "A", "B", 1, 0), ("2026-08-22", "B", "A", 1, 0)])  # 2026-27: not covered
    X = build_features(late, PARAMS, european=european([]))
    assert X[FEATURE_GROUPS["congestion"]].isna().all().all()
