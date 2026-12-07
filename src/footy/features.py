"""Pre-match features: numbers describing each team, using ONLY matches played before kick-off.

Usage:
    python -m footy.features      # build features and print a quick sanity check

How leakage is prevented:
- Rolling stats use each team's previous matches only (`shift(1)` drops the current match).
  A team never plays twice on one day, so nothing from the same day can leak in.
- Elo ratings come from `pre_match_ratings`, which predicts a whole day before updating.
- Bookmaker odds are NOT features: they are the benchmark the model is compared against.

Congestion features also count European games (Champions, Europa, Conference League),
from the european_matches table built by `python -m footy.europe`. Domestic cups are not included.
"""

import numpy as np
import pandas as pd

from footy.data import load_european, load_matches
from footy.elo import EloParams, pre_match_ratings

FORM_WINDOW = 5  # matches, for points-based form
STATS_WINDOW = 10  # matches, for goals and shots averages
REST_CAP_DAYS = 14  # longer gaps (summer, international breaks) all count as "fully rested"
NEW_SPELL_DAYS = 180  # a gap this long = the team was out of the league, so its old form is stale
EUROPE_RECENT_DAYS = 4  # "played in Europe in the last 4 days": e.g. Thursday night, then Sunday/Monday
CONGESTION_WINDOW_DAYS = 14  # games played in the last 14 days, all competitions
EUROPE_COVERED = ("2005-07-01", "2026-06-30")  # dates the European data covers; outside = unknown

# Feature groups, used later to test which groups actually help (ablation).
FEATURE_GROUPS = {
    "elo": ["home_elo", "away_elo", "elo_diff"],
    "form": ["home_pts5", "away_pts5"],
    "goals": ["home_gf10", "home_ga10", "away_gf10", "away_ga10"],
    "shots": ["home_sotf10", "home_sota10", "away_sotf10", "away_sota10"],
    "venue": ["home_home_pts5", "away_away_pts5"],
    "rest": ["home_rest", "away_rest"],
    "congestion": [
        "home_rest_all",
        "away_rest_all",
        "home_europe_4d",
        "away_europe_4d",
        "home_games_14d",
        "away_games_14d",
    ],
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


def _last_before(sorted_days: np.ndarray, query_days: np.ndarray) -> np.ndarray:
    """For each query day, the latest day in sorted_days strictly before it (NaT if none)."""
    idx = np.searchsorted(sorted_days, query_days, side="left") - 1  # side="left": same day excluded
    out = np.full(len(query_days), np.datetime64("NaT", "D"))
    has_earlier = idx >= 0
    out[has_earlier] = sorted_days[idx[has_earlier]]
    return out


def congestion_features(league: pd.DataFrame, european: pd.DataFrame) -> pd.DataFrame:
    """Fixture congestion for each team in each league match, from games BEFORE that day.

    league: one row per team per league match (team_view). european: columns date, team.
    - rest_all: days since the team's last game in any competition (capped at REST_CAP_DAYS)
    - europe_4d: 1 if the team played a European game in the last EUROPE_RECENT_DAYS days, else 0
    - games_14d: games in any competition in the last CONGESTION_WINDOW_DAYS days
    Matches outside the dates the European data covers get missing values, not wrong ones.
    """
    eu = european[["date", "team"]].copy()
    eu["date"] = pd.to_datetime(eu["date"])
    out = pd.DataFrame(index=league.index, columns=["rest_all", "europe_4d", "games_14d"], dtype=float)

    day = np.timedelta64(1, "D")
    for team, rows in league.groupby("team"):
        league_days = rows["date"].to_numpy(dtype="datetime64[D]")
        eu_days = np.sort(eu.loc[eu["team"] == team, "date"].to_numpy(dtype="datetime64[D]"))
        all_days = np.sort(np.concatenate([league_days, eu_days]))

        rest = (league_days - _last_before(all_days, league_days)) / day
        out.loc[rows.index, "rest_all"] = np.minimum(rest, REST_CAP_DAYS)  # NaN (no earlier game) stays NaN

        days_since_eu = (league_days - _last_before(eu_days, league_days)) / day
        out.loc[rows.index, "europe_4d"] = (days_since_eu <= EUROPE_RECENT_DAYS).astype(float)

        # games in [match day - 14 days, match day): count of earlier games minus those before the window
        n_before = np.searchsorted(all_days, league_days, side="left")
        n_before_window = np.searchsorted(all_days, league_days - CONGESTION_WINDOW_DAYS * day, side="left")
        out.loc[rows.index, "games_14d"] = (n_before - n_before_window).astype(float)

    covered = league["date"].between(*EUROPE_COVERED)
    out.loc[~covered] = np.nan
    return out


def build_features(
    df: pd.DataFrame, elo_params: EloParams | None = None, european: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per match (same order as `df`) with every feature in FEATURES.

    `european` (date, team) is needed for the congestion group; without it those columns are missing.
    """
    long = team_view(df)
    feats = team_features(long)
    if european is not None:
        feats = feats.join(congestion_features(long, european))
    else:
        feats[["rest_all", "europe_4d", "games_14d"]] = np.nan
    cols = ["pts5", "gf10", "ga10", "sotf10", "sota10", "rest", "rest_all", "games_14d"]
    home = feats[feats["is_home"]].set_index("match_id")
    away = feats[~feats["is_home"]].set_index("match_id")

    out = pd.DataFrame(index=df["match_id"])
    for c in cols:
        out[f"home_{c}"] = home[c]
        out[f"away_{c}"] = away[c]
    out["home_home_pts5"] = home["venue_pts5"]
    out["away_away_pts5"] = away["venue_pts5"]
    out["home_europe_4d"] = home["europe_4d"]
    out["away_europe_4d"] = away["europe_4d"]

    home_elo, away_elo, _ = pre_match_ratings(df, elo_params or EloParams.load())
    out["home_elo"] = home_elo
    out["away_elo"] = away_elo
    out["elo_diff"] = home_elo - away_elo
    return out[FEATURES].set_index(df.index)


def main() -> None:
    df = load_matches()
    X = build_features(df, european=load_european())
    print(f"{len(X):,} matches x {X.shape[1]} features\n")

    print("Share of matches with each feature available (missing = too little history):")
    print((X.notna().mean() * 100).round(1).astype(str).add("%").to_string(), "\n")

    print("Average feature value by result (each feature should differ between H, D and A):")
    summary = X.assign(result=df["result"]).groupby("result")[FEATURES].mean().loc[["H", "D", "A"]]
    print(summary.T.round(2).to_string())


if __name__ == "__main__":
    main()
