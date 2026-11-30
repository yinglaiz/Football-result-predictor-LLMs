"""Choose Elo's settings by grid search on the VALIDATION seasons only.

Usage:
    python -m footy.tune_elo

Tries every combination below, ranks them by validation log loss, and saves the best to
models/elo_params.json, which Elo() loads from then on.
"""

import itertools

import pandas as pd

from footy import config
from footy.data import load_matches
from footy.elo import PARAMS_PATH, Elo, EloParams
from footy.evaluate import REPORTS_DIR, evaluate

GRID = {
    "k": [5, 10, 15, 20, 25, 30, 40],
    "home_adv": [0, 30, 60, 90],
    "regress": [0.0, 0.2, 0.35, 0.5],
    "margin": [False, True],
}


def main() -> None:
    df = load_matches()
    combos = [EloParams(*values) for values in itertools.product(*GRID.values())]
    print(f"Trying {len(combos)} settings on validation seasons {config.VALIDATION_SEASONS}...")

    rows = []
    for i, params in enumerate(combos, 1):
        scores = evaluate([Elo(params)], df, config.VALIDATION_SEASONS)
        pooled = scores[scores["season"] == "all"].iloc[0]
        rows.append({**params.__dict__, "log_loss": pooled["log_loss"], "brier": pooled["brier"]})
        if i % 50 == 0:
            print(f"  {i}/{len(combos)}")

    results = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    results.round(5).to_csv(REPORTS_DIR / "elo_tuning.csv", index=False)

    print("\nTop 10 (lower log loss = better):")
    print(results.head(10).round(4).to_string(index=False))
    spread = results["log_loss"].iloc[9] - results["log_loss"].iloc[0]
    print(f"\nTop 10 are within {spread:.4f} of each other: small differences are mostly noise.")

    top = results.iloc[0]
    best = EloParams(
        k=float(top["k"]),
        home_adv=float(top["home_adv"]),
        regress=float(top["regress"]),
        margin=bool(top["margin"]),
    )
    natural_limits = {"home_adv": 0, "regress": 0.0}  # can't sensibly go below these
    for name, values in GRID.items():
        value = getattr(best, name)
        if len(values) > 2 and value in (min(values), max(values)) and natural_limits.get(name) != value:
            print(
                f"Warning: best {name}={getattr(best, name)} is at the edge of the grid - try extending it."
            )
    best.save()
    print(f"Best settings saved to {PARAMS_PATH.relative_to(config.ROOT)}: {best}")


if __name__ == "__main__":
    main()
