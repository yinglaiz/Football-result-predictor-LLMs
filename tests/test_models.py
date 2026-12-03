import numpy as np
import pytest
from conftest import league

from footy.evaluate import walk_forward_splits
from footy.models import FeatureModel, feature_cache, features_for, make_boosting, make_logistic

pytestmark = pytest.mark.usefixtures("fixed_settings")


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
    changed.loc[i, ["home_goals", "away_goals", "result"]] = [0, 9, "A"]
    changed.loc[i, ["home_shots_target", "away_shots_target"]] = [0, 20]
    after = model.predict(train, changed)

    up_to_that_day = (test["date"] <= test.loc[i, "date"]).to_numpy()
    assert np.array_equal(before[up_to_that_day], after[up_to_that_day])
    assert not np.array_equal(before[~up_to_that_day], after[~up_to_that_day])


def test_cached_features_give_identical_predictions():
    """Features built once for all seasons must equal features built per split (no leakage via the cache)."""
    df = league()
    _, train, test = next(walk_forward_splits(df, ["2018-19"]))  # later seasons exist in df
    plain = FeatureModel("m", make_logistic).predict(train, test)
    cached = FeatureModel("m", make_logistic, cache=feature_cache(df)).predict(train, test)
    np.testing.assert_allclose(plain, cached)


def test_features_for_groups():
    assert features_for(["form"]) == ["home_pts5", "away_pts5"]
    with pytest.raises(ValueError, match="unknown"):
        features_for(["luck"])
