"""Tune logistic regression and gradient boosting on the VALIDATION seasons only.

Usage:
    python -m footy.tune_models               # both models (~2 minutes)
    python -m footy.tune_models --trials 20   # fewer boosting trials, faster

- Logistic regression: grid search over C (only one setting, so trying every value is cheap).
- Gradient boosting: random search: 40 random combinations of 5 settings. A full grid would be
  hundreds of runs; random search usually gets close to the best with far fewer.
The best settings are saved to models/, where the models load them from then on.
"""

import argparse

import numpy as np
import pandas as pd

from footy import config
from footy.data import load_european, load_matches
from footy.evaluate import REPORTS_DIR, paired_comparison, predict_all
from footy.models import (
    BOOSTING_PARAMS_PATH,
    DEFAULT_BOOSTING,
    DEFAULT_LOGISTIC,
    LOGISTIC_PARAMS_PATH,
    FeatureModel,
    feature_cache,
    make_boosting,
    make_logistic,
    save_params,
)

LOGISTIC_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
BOOSTING_SPACE = {
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
    "max_iter": [50, 100, 150, 200, 300, 500],
    "max_depth": [1, 2, 3, 4],
    "min_samples_leaf": [50, 100, 200, 400],
    "l2_regularization": [0.0, 0.5, 1.0, 5.0, 10.0],
}


def _score(candidates: dict[str, dict], make, df, seasons, cache) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation log loss for each named settings dict. Returns (table sorted best first, predictions)."""
    models = [
        FeatureModel(name, lambda p=params: make(p), cache=cache) for name, params in candidates.items()
    ]
    preds = predict_all(models, df, seasons)
    losses = preds.groupby("model", sort=False)["log_loss"].mean()
    table = pd.DataFrame([{"name": n, **candidates[n], "log_loss": losses[n]} for n in candidates])
    return table.sort_values("log_loss").reset_index(drop=True), preds


def tune_logistic(df, seasons, cache, grid=LOGISTIC_GRID):
    candidates = {"default": DEFAULT_LOGISTIC} | {f"C={c:g}": {"C": c} for c in grid}
    return _score(candidates, make_logistic, df, seasons, cache)


def random_settings(n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = {k: v[rng.integers(len(v))] for k, v in BOOSTING_SPACE.items()}
        s = {k: (v.item() if hasattr(v, "item") else v) for k, v in s.items()}  # numpy -> plain Python
        if s not in out:
            out.append(s)
    return out


def tune_boosting(df, seasons, cache, n_trials=40, seed=0):
    candidates = {"default": DEFAULT_BOOSTING} | {
        f"trial {i + 1}": s for i, s in enumerate(random_settings(n_trials, seed))
    }
    return _score(candidates, make_boosting, df, seasons, cache)


def _report(label: str, table: pd.DataFrame, preds: pd.DataFrame, path) -> dict:
    print(f"\n{label}: top 10 (lower log loss = better)\n")
    print(table.head(10).round(4).to_string(index=False))
    best = table.iloc[0]
    params = {k: v for k, v in best.items() if k not in ("name", "log_loss")}
    params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    if best["name"] != "default":
        cmp = paired_comparison(preds, best["name"], "default")
        print(
            f"\nBest vs default settings: {cmp['diff']:+.4f} (paired SE {cmp['se']:.4f}, {cmp['verdict']}). "
            "Picking the best of many tries flatters it a little."
        )
    else:
        print("\nThe default settings were best.")
    save_params(path, params)
    print(f"Saved to {path.relative_to(config.ROOT)}: {params}")
    return params


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=40, help="random settings to try for gradient boosting")
    args = p.parse_args(argv)

    df = load_matches()
    cache = feature_cache(df, load_european())
    seasons = config.VALIDATION_SEASONS
    print(f"Features: {config.FEATURE_GROUPS_USED}. Validation seasons {seasons[0]} to {seasons[-1]}.")
    REPORTS_DIR.mkdir(exist_ok=True)

    table, preds = tune_logistic(df, seasons, cache)
    table.round(5).to_csv(REPORTS_DIR / "logistic_tuning.csv", index=False)
    best = _report("Logistic regression (grid over C)", table, preds, LOGISTIC_PARAMS_PATH)
    if best["C"] in (min(LOGISTIC_GRID), max(LOGISTIC_GRID)):
        print(f"Warning: best C={best['C']} is at the edge of the grid - try extending it.")

    print(f"\nGradient boosting: trying {args.trials} random settings (about 1-3 seconds each)...")
    table, preds = tune_boosting(df, seasons, cache, n_trials=args.trials)
    table.round(5).to_csv(REPORTS_DIR / "boosting_tuning.csv", index=False)
    _report("Gradient boosting (random search)", table, preds, BOOSTING_PARAMS_PATH)

    print("\nNext: python -m footy.evaluate  (uses the saved settings)")


if __name__ == "__main__":
    main()
