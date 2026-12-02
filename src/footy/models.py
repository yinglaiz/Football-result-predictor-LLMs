"""ML models trained on the pre-match features.

Both follow the same Model interface as the baselines, so `evaluate` scores them the same way.
- Logistic regression: each feature pushes the probabilities up or down in a straight line.
- Gradient boosting: many small decision trees, each fixing the previous ones' mistakes.
  Can learn non-linear patterns and interactions, e.g. "form matters more when Elo is close".
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from footy.baselines import all_baselines
from footy.data import OUTCOMES
from footy.features import FEATURES, build_features


def make_logistic():
    """Fill missing values with the training median (+ a 'was missing' flag),
    put features on the same scale, then fit a multinomial logistic regression."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000),
    )


def make_boosting():
    """Gradient boosting with conservative starting settings (tuned in step 3).

    Football results are very noisy, so a flexible model easily memorises noise (overfits).
    Small trees, a slow learning rate and large leaves hold it back.
    Handles missing values natively, so no imputation needed."""
    return HistGradientBoostingClassifier(
        learning_rate=0.03,  # how much each new tree corrects the previous ones
        max_iter=150,  # number of trees
        max_depth=2,  # each tree asks at most 2 questions, e.g. "Elo gap > 50 and form < 1.2?"
        min_samples_leaf=200,  # every leaf must cover at least 200 matches
        l2_regularization=1.0,  # extra penalty on extreme leaf values
        random_state=0,
    )


class FeatureModel:
    """Builds features, fits an estimator on the training matches, predicts the test matches."""

    def __init__(self, name: str, make_estimator, features: list[str] = FEATURES):
        self.name = name
        self.make_estimator = make_estimator
        self.features = features

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        # Features only use earlier matches, so building them on train + test together is safe:
        # a test match's features may use earlier test-season results, exactly as in real use.
        X = build_features(pd.concat([train, test]))[self.features].to_numpy(dtype=float)
        X_train, X_test = X[: len(train)], X[len(train) :]

        # Skip the first season: everyone's Elo is 1500 and most form features are missing.
        fit = (train["season"] != train["season"].iloc[0]).to_numpy()
        if fit.sum() < 100:  # tiny datasets: use everything
            fit = np.ones(len(train), dtype=bool)

        model = self.make_estimator().fit(X_train[fit], train["result"].to_numpy()[fit])
        probs = model.predict_proba(X_test)
        order = [list(model.classes_).index(o) for o in OUTCOMES]  # sklearn sorts classes A, D, H
        return probs[:, order]


def feature_models() -> list[FeatureModel]:
    return [
        FeatureModel("logistic", make_logistic),
        FeatureModel("boosting", make_boosting),
    ]


def all_models() -> list:
    return all_baselines() + feature_models()
