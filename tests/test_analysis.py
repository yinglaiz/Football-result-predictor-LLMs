import numpy as np
import pandas as pd
import pytest
from conftest import league

from footy.analysis import (
    calibration_error,
    calibration_table,
    coefficient_table,
    fit_before,
    permutation_table,
    plot_calibration,
)
from footy.models import feature_cache, features_for

pytestmark = pytest.mark.usefixtures("fixed_settings")


def fake_preds(n: int, calibrated: bool, seed: int = 0) -> pd.DataFrame:
    """Predictions whose results are drawn from the predicted probabilities (calibrated),
    or from a fixed 1/3 split regardless of the prediction (miscalibrated)."""
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet([4, 2, 3], size=n)
    draw_from = probs if calibrated else np.full((n, 3), 1 / 3)
    results = [np.array(["H", "D", "A"])[rng.choice(3, p=p)] for p in draw_from]
    return pd.DataFrame(
        {"model": "m", "result": results, "p_home": probs[:, 0], "p_draw": probs[:, 1], "p_away": probs[:, 2]}
    )


def test_calibration_error_small_when_calibrated_large_when_not():
    good = calibration_error(calibration_table(fake_preds(20000, calibrated=True)))
    bad = calibration_error(calibration_table(fake_preds(20000, calibrated=False)))
    assert (good.to_numpy() < 0.02).all()
    assert (bad.to_numpy() > 0.05).all()


def test_calibration_table_bins():
    table = calibration_table(fake_preds(1000, calibrated=True), n_bins=10)
    assert set(table["outcome"]) == {"H", "D", "A"}
    assert table.groupby("outcome")["matches"].sum().tolist() == [1000, 1000, 1000]


def test_calibration_chart_is_written(tmp_path):
    path = tmp_path / "cal.png"
    plot_calibration(calibration_table(fake_preds(500, calibrated=True)), path, "test")
    assert path.exists() and path.stat().st_size > 1000


def test_coefficients_and_permutation_point_the_right_way():
    df = league()
    cache = feature_cache(df)
    features = features_for(["elo"])
    model = fit_before(df, cache, "2019-20", features)

    coef = coefficient_table(model, features)
    assert coef.loc["elo_diff", "H minus A"] > 0  # higher home rating -> more home wins

    test = df[df["season"] == "2019-20"]
    X = cache.loc[test["match_id"], features].to_numpy(dtype=float)
    perm = permutation_table(model, X, test["result"].to_numpy(), features, repeats=3)
    assert set(perm["feature"]) == set(features)
    assert perm["log_loss_increase"].max() > 0  # shuffling Elo makes predictions worse
