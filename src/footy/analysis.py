"""Model analysis: calibration and feature importance for the final model (logistic regression).

Usage:
    python -m footy.analysis --split test        # step 4: after all choices are fixed
    python -m footy.analysis --split validation

Calibration: when the model says 60%, does it happen about 60% of the time?
Feature importance, two views:
- coefficients: which way, and how strongly, each feature pushes each outcome
- permutation importance: how much worse predictions get when a feature is shuffled (made useless)
"""

import argparse

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from footy import config
from footy.baselines import Bookmaker
from footy.data import OUTCOMES, load_european, load_matches
from footy.elo import Elo
from footy.evaluate import PROB_COLS, REPORTS_DIR, predict_all
from footy.models import FeatureModel, feature_cache, features_for, make_logistic
from footy.plotting import GRID, MODEL_COLORS, OUTCOME_LABELS, TEXT_MUTED, use_style

# ---------- calibration ----------


def calibration_table(preds: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """For each model and outcome: sort matches by predicted probability into equal-size bins,
    then compare the average prediction with how often the outcome actually happened."""
    rows = []
    for model, group in preds.groupby("model", sort=False):
        for outcome, col in zip(OUTCOMES, PROB_COLS):
            pred = group[col].to_numpy()
            actual = (group["result"] == outcome).to_numpy(dtype=float)
            bins = pd.qcut(pred, n_bins, labels=False, duplicates="drop")
            for b in np.unique(bins):
                m = bins == b
                rows.append(
                    {
                        "model": model,
                        "outcome": outcome,
                        "predicted": pred[m].mean(),
                        "actual": actual[m].mean(),
                        "matches": int(m.sum()),
                    }
                )
    return pd.DataFrame(rows)


def calibration_error(table: pd.DataFrame) -> pd.DataFrame:
    """Expected calibration error: average gap between predicted and actual, weighted by bin size.
    0 = perfectly calibrated. Rows = models, columns = outcomes."""
    gap = (table["predicted"] - table["actual"]).abs() * table["matches"]
    err = (
        gap.groupby([table["model"], table["outcome"]]).sum()
        / table.groupby(["model", "outcome"])["matches"].sum()
    )
    return err.unstack()[OUTCOMES]


def plot_calibration(table: pd.DataFrame, path, title: str) -> None:
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, outcome in zip(axes, OUTCOMES):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT_MUTED, label="Perfect calibration")
        for model in table["model"].unique():
            t = table[(table["model"] == model) & (table["outcome"] == outcome)]
            ax.plot(t["predicted"], t["actual"], marker="o", color=MODEL_COLORS.get(model), label=model)
        top = max(0.85, table["predicted"].max(), table["actual"].max()) + 0.05
        ax.set(xlim=(0, top), ylim=(0, top), xlabel="Predicted probability", title=OUTCOME_LABELS[outcome])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("Actual frequency")
    axes[0].legend(loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------- feature importance ----------


def fit_before(df: pd.DataFrame, cache: pd.DataFrame, season: str, features: list[str], make=make_logistic):
    """Fit the model on every match before `season` (skipping the first, burn-in season)."""
    first_date = df.loc[df["season"] == season, "date"].min()
    train = df[(df["date"] < first_date) & (df["season"] != df["season"].iloc[0])]
    X = cache.loc[train["match_id"], features].to_numpy(dtype=float)
    return make().fit(X, train["result"].to_numpy())


def coefficient_table(pipeline, features: list[str]) -> pd.DataFrame:
    """Standardised coefficients: the effect of a 1-standard-deviation change in each feature.
    Positive = pushes that outcome's probability up. Comparable across features."""
    names = pipeline[0].get_feature_names_out(features)
    names = [n.replace("missingindicator_", "missing: ") for n in names]
    clf = pipeline[-1]
    coef = pd.DataFrame(clf.coef_.T, index=names, columns=clf.classes_)[OUTCOMES]
    coef["H minus A"] = coef["H"] - coef["A"]  # pushes towards a home win rather than an away win
    return coef.sort_values("H minus A", key=abs, ascending=False)


def permutation_table(
    model, X: np.ndarray, y: np.ndarray, features: list[str], repeats: int = 10
) -> pd.DataFrame:
    """Increase in log loss when one feature's values are shuffled across matches."""
    result = permutation_importance(model, X, y, scoring="neg_log_loss", n_repeats=repeats, random_state=0)
    return (
        pd.DataFrame(
            {"feature": features, "log_loss_increase": result.importances_mean, "sd": result.importances_std}
        )
        .sort_values("log_loss_increase", ascending=False)
        .reset_index(drop=True)
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    args = p.parse_args(argv)
    seasons = config.VALIDATION_SEASONS if args.split == "validation" else config.TEST_SEASONS
    features = features_for(config.FEATURE_GROUPS_USED)

    df = load_matches()
    cache = feature_cache(df, load_european())
    models = [FeatureModel("logistic", make_logistic, cache=cache), Elo(), Bookmaker()]
    preds = predict_all(models, df, seasons)
    label = f"{args.split} seasons {seasons[0]} to {seasons[-1]}"

    table = calibration_table(preds)
    print(f"\nCalibration error ({label}; 0 = perfect; average gap between predicted and actual):\n")
    print(calibration_error(table).round(4).to_string())
    REPORTS_DIR.mkdir(exist_ok=True)
    chart = REPORTS_DIR / f"calibration_{args.split}.png"
    plot_calibration(table, chart, f"Calibration, {label}")
    print(f"\nChart saved to {chart.relative_to(config.ROOT)}")

    # Feature importance: one model fitted on everything before the split, applied to all its seasons.
    model = fit_before(df, cache, seasons[0], features)
    split = df[df["season"].isin(seasons)]
    X = cache.loc[split["match_id"], features].to_numpy(dtype=float)
    y = split["result"].to_numpy()

    print(
        f"\nLogistic regression coefficients (fitted on seasons before {seasons[0]}; per 1 standard deviation):\n"
    )
    print(coefficient_table(model, features).round(3).to_string())
    print(f"\nPermutation importance on {label} (log loss increase when the feature is shuffled):\n")
    print(permutation_table(model, X, y, features).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
