"""ML models trained on the pre-match features.

Both follow the same Model interface as the baselines, so `evaluate` scores them the same way.
- Logistic regression: each feature pushes the probabilities up or down in a straight line.
- Gradient boosting: many small decision trees, each fixing the previous ones' mistakes.
  Can learn non-linear patterns and interactions, e.g. "form matters more when Elo is close".
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from footy import config
from footy.baselines import all_baselines
from footy.data import OUTCOMES
from footy.features import FEATURE_GROUPS, build_features


def features_for(groups: list[str]) -> list[str]:
    """Feature names for a list of group names, e.g. ["elo", "form"]."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    return [f for g in groups for f in FEATURE_GROUPS[g]]


def feature_cache(df: pd.DataFrame, european: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features for every match, built once and looked up by match_id.

    Safe because features only use earlier matches: a match's features are the same whether
    they're built from all seasons or only up to its own season. A test checks this.
    """
    return build_features(df, european=european).set_index(df["match_id"])


# Settings: defaults below, replaced by tuned values saved by `python -m footy.tune_models`.
LOGISTIC_PARAMS_PATH = config.ROOT / "models" / "logistic_params.json"
BOOSTING_PARAMS_PATH = config.ROOT / "models" / "boosting_params.json"

DEFAULT_LOGISTIC = {"C": 1.0}  # regularisation: smaller C = coefficients pulled harder towards 0

# Football results are very noisy, so a flexible model easily memorises noise (overfits).
# Small trees, a slow learning rate and large leaves hold it back.
DEFAULT_BOOSTING = {
    "learning_rate": 0.03,  # how much each new tree corrects the previous ones
    "max_iter": 150,  # number of trees
    "max_depth": 2,  # each tree asks at most 2 questions, e.g. "Elo gap > 50 and shots < 4?"
    "min_samples_leaf": 200,  # every leaf must cover at least 200 matches
    "l2_regularization": 1.0,  # extra penalty on extreme leaf values
}


def load_params(path: Path, defaults: dict) -> dict:
    """Tuned settings if saved, otherwise the defaults."""
    return {**defaults, **json.loads(path.read_text())} if path.exists() else dict(defaults)


def save_params(path: Path, params: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(params, indent=2) + "\n")


def make_logistic(params: dict | None = None):
    """Fill missing values with the training median (+ a 'was missing' flag),
    put features on the same scale, then fit a multinomial logistic regression."""
    params = params or load_params(LOGISTIC_PARAMS_PATH, DEFAULT_LOGISTIC)
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=2000, **params),
    )


def make_boosting(params: dict | None = None):
    """Gradient boosting (many small decision trees). Handles missing values natively."""
    params = params or load_params(BOOSTING_PARAMS_PATH, DEFAULT_BOOSTING)
    return HistGradientBoostingClassifier(random_state=0, **params)


class FeatureModel:
    """Builds features, fits an estimator on the training matches, predicts the test matches."""

    def __init__(self, name: str, make_estimator, features: list[str] | None = None, cache=None):
        self.name = name
        self.make_estimator = make_estimator
        self.features = features or features_for(config.FEATURE_GROUPS_USED)
        self.cache = cache  # optional output of feature_cache(), to avoid rebuilding features

    def _features(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        if self.cache is not None:
            ids = pd.concat([train["match_id"], test["match_id"]])
            return self.cache.loc[ids, self.features].to_numpy(dtype=float)
        if any(f in FEATURE_GROUPS["congestion"] for f in self.features):
            raise ValueError("congestion features need European data: pass cache=feature_cache(df, european)")
        # Features only use earlier matches, so building them on train + test together is safe:
        # a test match's features may use earlier test-season results, exactly as in real use.
        return build_features(pd.concat([train, test]))[self.features].to_numpy(dtype=float)

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        X = self._features(train, test)
        X_train, X_test = X[: len(train)], X[len(train) :]

        # Skip the first season: everyone's Elo is 1500 and most form features are missing.
        fit = (train["season"] != train["season"].iloc[0]).to_numpy()
        if fit.sum() < 100:  # tiny datasets: use everything
            fit = np.ones(len(train), dtype=bool)

        model = self.make_estimator().fit(X_train[fit], train["result"].to_numpy()[fit])
        probs = model.predict_proba(X_test)
        order = [list(model.classes_).index(o) for o in OUTCOMES]  # sklearn sorts classes A, D, H
        return probs[:, order]


def feature_models(cache=None) -> list[FeatureModel]:
    return [
        FeatureModel("logistic", make_logistic, cache=cache),
        FeatureModel("boosting", make_boosting, cache=cache),
    ]


def all_models(cache=None) -> list:
    return all_baselines() + feature_models(cache)
