import pandas as pd
import pytest
from conftest import league

from footy.compare_features import candidates, compare, main
from footy.features import FEATURE_GROUPS
from footy.models import feature_cache, features_for, make_logistic

BASE = features_for(["elo", "shots"])


def test_candidates_add_whole_group_then_each_pair():
    cands = candidates(BASE)
    assert list(cands) == ["+ congestion (all 6)", "+ rest_all", "+ europe_4d", "+ games_14d"]
    assert cands["+ congestion (all 6)"] == BASE + FEATURE_GROUPS["congestion"]
    assert cands["+ europe_4d"] == BASE + ["home_europe_4d", "away_europe_4d"]
    assert all(feats[: len(BASE)] == BASE for feats in cands.values())  # base never changes


@pytest.mark.usefixtures("fixed_settings")
def test_compare_table():
    df = league()
    no_european_games = pd.DataFrame({"date": pd.to_datetime([]), "team": []})
    cache = feature_cache(df, no_european_games)
    cands = candidates(BASE)
    table = compare(df, ["2018-19", "2019-20"], BASE, cands, make_logistic, cache)

    assert list(table["features"]) == ["base"] + list(cands)
    assert table["diff"].isna().tolist() == [True] + [False] * len(cands)  # base has no comparison
    # Every model is scored on the same matches, so diff = candidate's log loss - base's log loss.
    base_loss = table.loc[0, "log_loss"]
    assert (table["diff"][1:] - (table["log_loss"][1:] - base_loss)).abs().max() < 1e-12
    assert set(table["verdict"][1:]) <= {"better", "worse", "no clear difference"}


@pytest.mark.usefixtures("fixed_settings")
def test_main_test_split(monkeypatch, capsys):
    """End to end: --split test uses the test seasons and prints the tables and coefficients."""
    no_european_games = pd.DataFrame({"date": pd.to_datetime([]), "team": []})
    monkeypatch.setattr("footy.compare_features.load_matches", league)
    monkeypatch.setattr("footy.compare_features.load_european", lambda: no_european_games)
    monkeypatch.setattr("footy.config.TEST_SEASONS", ["2019-20"])
    main(["--split", "test", "--model", "logistic"])
    out = capsys.readouterr().out
    assert "TEST seasons" in out and "2019-20 to 2019-20" in out
    assert "+ congestion (all 6)" in out and "Congestion coefficients" in out
