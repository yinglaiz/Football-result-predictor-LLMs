import pytest
from conftest import league

from footy.models import (
    DEFAULT_BOOSTING,
    DEFAULT_LOGISTIC,
    feature_cache,
    load_params,
    make_boosting,
    make_logistic,
    save_params,
)
from footy.tune_models import BOOSTING_SPACE, random_settings, tune_boosting, tune_logistic

pytestmark = pytest.mark.usefixtures("fixed_settings")


def test_params_round_trip_and_defaults(tmp_path):
    path = tmp_path / "p.json"
    assert load_params(path, DEFAULT_LOGISTIC) == DEFAULT_LOGISTIC  # nothing saved -> defaults
    save_params(path, {"C": 0.1})
    assert load_params(path, DEFAULT_LOGISTIC) == {"C": 0.1}


def test_models_use_saved_settings(tmp_path, monkeypatch):
    logistic, boosting = tmp_path / "l.json", tmp_path / "b.json"
    monkeypatch.setattr("footy.models.LOGISTIC_PARAMS_PATH", logistic)
    monkeypatch.setattr("footy.models.BOOSTING_PARAMS_PATH", boosting)
    save_params(logistic, {"C": 0.05})
    save_params(boosting, {**DEFAULT_BOOSTING, "max_depth": 3})
    assert make_logistic()[-1].C == 0.05
    assert make_boosting().max_depth == 3


def test_random_settings_unique_and_within_space():
    trials = random_settings(15, seed=1)
    assert len(trials) == 15
    assert len({tuple(sorted(t.items())) for t in trials}) == 15
    for t in trials:
        assert all(t[k] in BOOSTING_SPACE[k] for k in BOOSTING_SPACE)


def test_tuning_tables_sorted_and_include_default():
    df = league()
    cache = feature_cache(df)
    table, _ = tune_logistic(df, ["2019-20"], cache, grid=[0.01, 1.0])
    assert set(table["name"]) == {"default", "C=0.01", "C=1"}
    assert table["log_loss"].is_monotonic_increasing
    table, _ = tune_boosting(df, ["2019-20"], cache, n_trials=2)
    assert "default" in set(table["name"]) and len(table) == 3
