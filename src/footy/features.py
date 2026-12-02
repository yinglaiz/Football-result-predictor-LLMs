"""Pre-match features: numbers describing each team, using ONLY matches played before kick-off.

Usage:
    python -m footy.features      # build features and print a quick sanity check

How leakage is prevented:
- Rolling stats use each team's previous matches only (`shift(1)` drops the current match).
  A team never plays twice on one day, so nothing from the same day can leak in.
- Elo ratings come from `pre_match_ratings`, which predicts a whole day before updating.
- Bookmaker odds are NOT features: they are the benchmark the model is compared against.

Limitation: the data only has Premier League matches, so cup and European games are
missing from form and rest days.
"""

import pandas as pd

from footy.data import load_matches
from footy.elo import EloParams, pre_match_ratings

FORM_WINDOW = 5  # matches, for points-based form
STATS_WINDOW = 10  # matches, for goals and shots averages
REST_CAP_DAYS = 14  # longer gaps (summer, international breaks) all count as "fully rested"
NEW_SPELL_DAYS = 180  # a gap this long = the team was out of the league, so its old form is stale

# Feature groups, used later to test which groups actually help (ablation).
FEATURE_GROUPS = {
    "elo": ["home_elo", "away_elo", "elo_diff"],
    "form": ["home_pts5", "away_pts5"],
    "goals": ["home_gf10", "home_ga10", "away_gf10", "away_ga10"],
    "shots": ["home_sotf10", "home_sota10", "away_sotf10", "away_sota10"],
    "venue": ["home_home_pts5", "away_away_pts5"],
    "rest": ["home_rest", "away_rest"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


def team_view(df: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match, one per team, from that team's point of view."""
    points = {"H": (3, 0), "D": (1, 1), "A": (0, 3)}
    home_pts = df["result"].map(lambda r: points[r][0])
    away_pts = df["result"].map(lambda r: points[r][1])
    home = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "date": df["date"],
            "team": df["home_team"],
            "is_home": True,
            "pts": home_pts,
            "gf": df["home_goals"],
            "ga": df["away_goals"],
            "sotf": df["home_shots_target"],
            "sota": df["away_shots_target"],
        }
    )
    away = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "date": df["date"],
            "team": df["away_team"],
            "is_home": False,
            "pts": away_pts,
            "gf": df["away_goals"],
            "ga": df["home_goals"],
            "sotf": df["away_shots_target"],
            "sota": df["home_shots_target"],
        }
    )
    long = pd.concat([home, away], ignore_index=True).sort_values(["team", "date"], kind="stable")
    for col in ["pts", "gf", "ga", "sotf", "sota"]:
        long[col] = long[col].astype(float)
    # A new "spell" starts when a team returns after a long absence (relegated, then promoted).
    gap = long.groupby("team")["date"].diff().dt.days
    long["spell"] = (gap.isna() | (gap > NEW_SPELL_DAYS)).groupby(long["team"]).cumsum()
    return long


def _past_mean(groups, col: str, window: int) -> pd.Series:
    """Average of `col` over the previous `window` matches, excluding the current one.
    Needs at least half the window, otherwise missing (too little evidence)."""
    min_periods = (window + 1) // 2
    return groups[col].transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean())


def team_features(long: pd.DataFrame) -> pd.DataFrame:
    """Per-team rolling features, computed from each team's own earlier matches."""
    by_team = long.groupby(["team", "spell"], sort=False)
    by_venue = long.groupby(["team", "spell", "is_home"], sort=False)

    out = long[["match_id", "is_home"]].copy()
    out["pts5"] = _past_mean(by_team, "pts", FORM_WINDOW)
    out["gf10"] = _past_mean(by_team, "gf", STATS_WINDOW)
    out["ga10"] = _past_mean(by_team, "ga", STATS_WINDOW)
    out["sotf10"] = _past_mean(by_team, "sotf", STATS_WINDOW)
    out["sota10"] = _past_mean(by_team, "sota", STATS_WINDOW)
    out["venue_pts5"] = _past_mean(by_venue, "pts", FORM_WINDOW)  # home form at home, away form away
    out["rest"] = by_team["date"].diff().dt.days.clip(upper=REST_CAP_DAYS)
    return out


def build_features(df: pd.DataFrame, elo_params: EloParams | None = None) -> pd.DataFrame:
    """One row per match (same order as `df`) with every feature in FEATURES."""
    feats = team_features(team_view(df))
    cols = ["pts5", "gf10", "ga10", "sotf10", "sota10", "rest"]
    home = feats[feats["is_home"]].set_index("match_id")
    away = feats[~feats["is_home"]].set_index("match_id")

    out = pd.DataFrame(index=df["match_id"])
    for c in cols:
        out[f"home_{c}"] = home[c]
        out[f"away_{c}"] = away[c]
    out["home_home_pts5"] = home["venue_pts5"]
    out["away_away_pts5"] = away["venue_pts5"]

    home_elo, away_elo, _ = pre_match_ratings(df, elo_params or EloParams.load())
    out["home_elo"] = home_elo
    out["away_elo"] = away_elo
    out["elo_diff"] = home_elo - away_elo
    return out[FEATURES].set_index(df.index)


def main() -> None:
    df = load_matches()
    X = build_features(df)
    print(f"{len(X):,} matches x {X.shape[1]} features\n")

    print("Share of matches with each feature available (missing = too little history):")
    print((X.notna().mean() * 100).round(1).astype(str).add("%").to_string(), "\n")

    print("Average feature value by result (each feature should differ between H, D and A):")
    summary = X.assign(result=df["result"]).groupby("result")[FEATURES].mean().loc[["H", "D", "A"]]
    print(summary.T.round(2).to_string())


if __name__ == "__main__":
    main()
