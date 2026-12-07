"""Ablation: which feature groups actually help? Run on the VALIDATION seasons only.

Usage:
    python -m footy.ablation

Trains logistic regression with all feature groups, then again with each group removed in turn,
and compares each version with the full model match by match (paired comparison).
If removing a group makes predictions clearly worse, the group helps.
"""

import pandas as pd

from footy import config
from footy.data import load_european, load_matches
from footy.evaluate import paired_comparison, predict_all
from footy.features import FEATURE_GROUPS
from footy.models import FeatureModel, feature_cache, features_for, make_logistic

FULL = "all groups"


def variants() -> dict[str, list[str]]:
    groups = list(FEATURE_GROUPS)
    out = {FULL: groups}
    for g in groups:
        out[f"without {g}"] = [x for x in groups if x != g]
    out["elo only"] = ["elo"]
    return out


def verdict(row: pd.Series) -> str:
    """change = log loss without the group - log loss with it (positive = the group helps)."""
    if row["variant"] == FULL:
        return "reference"
    helps, no_help, unclear = "helps: keep", "no help: drop candidate", "unclear: small, possibly noise"
    if row["variant"] == "elo only":  # removes every non-Elo group at once
        helps, no_help, unclear = (
            "non-Elo features help",
            "non-Elo features add nothing",
            "non-Elo features: unclear",
        )
    if row["change"] > 2 * row["se"]:
        return helps
    if row["change"] <= 0:
        return no_help
    return unclear


def ablation(
    df: pd.DataFrame, seasons: list[str], make_estimator=make_logistic, european: pd.DataFrame | None = None
) -> pd.DataFrame:
    cache = feature_cache(df, european)
    models = [
        FeatureModel(name, make_estimator, features_for(groups), cache) for name, groups in variants().items()
    ]
    preds = predict_all(models, df, seasons)
    rows = []
    for name in variants():
        cmp = paired_comparison(preds, name, FULL) if name != FULL else {"diff": 0.0, "se": 0.0}
        rows.append(
            {
                "variant": name,
                "log_loss": preds.loc[preds["model"] == name, "log_loss"].mean(),
                "change": cmp["diff"],
                "se": cmp["se"],
            }
        )
    table = pd.DataFrame(rows)
    table["verdict"] = table.apply(verdict, axis=1)
    return table


def main() -> None:
    seasons = config.VALIDATION_SEASONS
    print(f"Ablation with logistic regression on validation seasons {seasons[0]} to {seasons[-1]}...\n")
    table = ablation(load_matches(), seasons, european=load_european())
    print("change = log loss WITHOUT the group minus WITH it (positive = the group helps)\n")
    print(table.round(4).to_string(index=False))
    print(f"\nCurrently used: FEATURE_GROUPS_USED = {config.FEATURE_GROUPS_USED} (in src/footy/config.py)")


if __name__ == "__main__":
    main()
