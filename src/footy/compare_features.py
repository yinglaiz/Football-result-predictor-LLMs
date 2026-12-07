"""Does adding features help? Paired comparison against the current feature set.

Usage:
    python -m footy.compare_features                    # validation seasons, both models
    python -m footy.compare_features --model logistic
    python -m footy.compare_features --split test       # once, after the decision is made

Base = the groups in FEATURE_GROUPS_USED (config.py). Candidates = base + the whole congestion
group, and base + each congestion feature (home and away together) on its own. Each candidate is
compared with the base match by match: diff < 0 means the candidate predicts better.
"""

import argparse

import pandas as pd

from footy import config
from footy.analysis import coefficient_table, fit_before
from footy.data import load_european, load_matches
from footy.evaluate import paired_comparison, predict_all
from footy.features import FEATURE_GROUPS
from footy.models import FeatureModel, feature_cache, features_for, make_boosting, make_logistic

MAKERS = {"logistic": make_logistic, "boosting": make_boosting}
COMPARISON_COLUMNS = ["diff", "se", "ci_low", "ci_high", "seasons_better", "verdict"]


def candidates(base: list[str], group: str = "congestion") -> dict[str, list[str]]:
    """base + the whole group first, then base + each home/away pair of the group on its own."""
    feats = FEATURE_GROUPS[group]
    out = {f"+ {group} (all {len(feats)})": base + feats}
    pairs = dict.fromkeys(f.removeprefix("home_").removeprefix("away_") for f in feats)  # keeps order
    for name in pairs:
        out[f"+ {name}"] = base + [f"home_{name}", f"away_{name}"]
    return out


def compare(
    df: pd.DataFrame,
    seasons: list[str],
    base: list[str],
    cands: dict[str, list[str]],
    make_estimator,
    cache: pd.DataFrame,
) -> pd.DataFrame:
    """One row per feature set: its log loss and, for candidates, the paired comparison with base."""
    models = [FeatureModel("base", make_estimator, base, cache)]
    models += [FeatureModel(name, make_estimator, feats, cache) for name, feats in cands.items()]
    preds = predict_all(models, df, seasons)
    losses = preds.groupby("model")["log_loss"].mean()

    rows = [{"features": "base", "log_loss": losses["base"]}]
    for name in cands:
        cmp = paired_comparison(preds, name, "base")
        rows.append({"features": name, "log_loss": losses[name]} | {k: cmp[k] for k in COMPARISON_COLUMNS})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["logistic", "boosting", "both"], default="both")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    args = p.parse_args(argv)

    df, european = load_matches(), load_european()
    if european is None:
        raise SystemExit("No European data: run `python -m footy.europe` first.")
    cache = feature_cache(df, european)
    seasons = config.VALIDATION_SEASONS if args.split == "validation" else config.TEST_SEASONS
    base = features_for(config.FEATURE_GROUPS_USED)
    cands = candidates(base)

    if args.split == "test":
        print("TEST seasons: run once, after the decision. Report whatever it shows; change nothing.\n")
    print(
        f"Base: {config.FEATURE_GROUPS_USED} ({len(base)} features). "
        f"{args.split.capitalize()} seasons {seasons[0]} to {seasons[-1]}."
    )
    print(
        "diff < 0 = adding the features helps. 95% interval (ci_low to ci_high) excluding 0 = a real difference.\n"
    )
    names = ["logistic", "boosting"] if args.model == "both" else [args.model]
    for name in names:
        table = compare(df, seasons, base, cands, MAKERS[name], cache)
        print(f"{name}:\n{table.round(4).to_string(index=False)}\n")
    print(
        "Main test: logistic, '+ congestion (all 6)'. The other rows are exploratory: with several\n"
        "comparisons, one can look real by chance, so read them as hints, not conclusions.\n"
    )

    # Direction of each effect once team strength (Elo, shots) is in the model.
    full = next(iter(cands.values()))
    model = fit_before(df, cache, seasons[0], full)
    coef = coefficient_table(model, full)
    congestion = [c for c in coef.index if c.removeprefix("missing: ") in FEATURE_GROUPS["congestion"]]
    print(f"Congestion coefficients (logistic, all features, fitted on matches before {seasons[0]}).")
    print("Per 1 standard deviation of the feature; 'H minus A' > 0 pushes towards a home win:\n")
    print(coef.loc[congestion].round(3).to_string())


if __name__ == "__main__":
    main()
