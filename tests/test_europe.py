import pandas as pd
import pytest

from footy.db import connect
from footy.europe import (
    check_against_league,
    combine,
    from_curated,
    from_openfootball,
    from_schochastics,
    load_european_matches,
    normalise,
    parse_openfootball,
    premier_league_name,
    store,
)


def test_name_matching():
    assert normalise("  Arsenal  FC ") == "Arsenal"
    assert premier_league_name("Manchester City FC") == "Man City"
    assert premier_league_name("Nottingham Forest") == "Nott'm Forest"
    assert premier_league_name("Swansea City") == "Swansea"  # Welsh, but a Premier League club
    assert premier_league_name("The New Saints") is None  # Welsh league club: ignored


OPENFOOTBALL_SAMPLE = """
= UEFA Champions League 2025/26

▪ League, Matchday 6
  Tue Dec 9 2025
    21:00  Arsenal FC (ENG)        v Club Brugge KV (BEL)     3-0
           Real Madrid CF (ESP)    v Manchester City FC (ENG) 1-2
  Wed Jan 21
    18:45  FC København (DEN)      v PSV (NED)                1-1
           Liverpool FC (ENG)      v Chelsea FC (ENG)         2-2
"""


def test_parse_openfootball_dates_and_year_rollover():
    df = parse_openfootball(OPENFOOTBALL_SAMPLE, "2025-26", "CL")
    assert len(df) == 4
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-12-09",
        "2025-12-09",
        "2026-01-21",
        "2026-01-21",
    ]
    assert df.loc[1, "away"] == "Manchester City FC" and df.loc[1, "ac"] == "ENG"


def test_from_openfootball_keeps_only_premier_league_clubs():
    rows = from_openfootball({"cl.txt": OPENFOOTBALL_SAMPLE})
    # Arsenal, Man City, and both Liverpool and Chelsea (English v English = 2 rows); FCK v PSV dropped
    assert sorted(rows["team"]) == ["Arsenal", "Chelsea", "Liverpool", "Man City"]
    assert set(rows.loc[rows["team"] == "Man City", "venue"]) == {"A"}


def test_from_openfootball_rejects_unknown_english_club():
    text = "  Tue Sep 16 2025\n    21:00  Mystery Town FC (ENG) v PSV (NED)  1-0\n"
    with pytest.raises(ValueError, match="Mystery Town"):
        from_openfootball({"cl.txt": text})


def schochastics_rows(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "home", "away", "competition", "home_code", "away_code"])


def test_from_schochastics_filters_and_maps():
    games = schochastics_rows(
        [
            ("2010-09-15", "Arsenal FC", "Braga", "UEFA CL", "ENG", "PT"),
            ("2013-08-01", "Swansea City", "Malmö FF", "UEFA EL", "WAL", "SE"),
            ("2013-08-01", "The New Saints", "Legia", "UEFA CL", "WAL", "PL"),  # not a PL club
            ("2010-09-18", "Arsenal FC", "Sunderland", "England", "ENG", "ENG"),  # league, not Europe
            ("2004-09-15", "Chelsea", "PSG", "UEFA CL", "ENG", "FR"),  # before 2005-06
            (
                "2025-08-21",
                "Crystal Palace",
                "Fredrikstad",
                "UEFA CONF L",
                "ENG",
                "NO",
            ),  # 2025-26: other source
        ]
    )
    rows = from_schochastics(games)
    assert sorted(zip(rows["team"], rows["competition"])) == [("Arsenal", "CL"), ("Swansea", "EL")]


def test_from_schochastics_rejects_unknown_english_club():
    games = schochastics_rows([("2010-09-15", "Mystery Town", "Braga", "UEFA EL", "ENG", "PT")])
    with pytest.raises(ValueError, match="Mystery Town"):
        from_schochastics(games)


def test_combine_removes_duplicates_within_and_across_sources():
    games = schochastics_rows(
        [
            ("2025-05-01", "Chelsea", "Djurgården", "UEFA CONF L", "ENG", "SE"),
            (
                "2025-05-01",
                "Chelsea",
                "Djurgården",
                "UEFA CONF L",
                "ENG",
                "SE",
            ),  # duplicate row in the source
        ]
    )
    a = from_schochastics(games)
    b = a.assign(source="other")  # the same game again from a second source
    out = combine(a, b)
    assert len(out) == 1 and out.loc[0, "date"] == "2025-05-01"


def test_curated_file_is_consistent():
    rows = from_curated()
    dates = pd.to_datetime(rows["date"])
    assert len(rows) == 46  # 44 matches; the two Villa v Forest semi-finals count for both clubs
    assert rows["team"].value_counts().to_dict() == {
        "Nott'm Forest": 16,
        "Aston Villa": 15,
        "Crystal Palace": 15,
    }
    assert dates.between("2025-09-01", "2026-05-31").all()
    assert set(dates.dt.day_name()) <= {"Wednesday", "Thursday"}  # UEFA club matchdays
    assert set(rows["competition"]) == {"EL", "ECL"}
    assert not rows.duplicated(["date", "team"]).any()


def test_store_is_rebuilt_not_appended_and_league_check(tmp_path):
    conn = connect(tmp_path / "t.db")
    conn.execute(
        "INSERT INTO matches (match_id, league, season, date, home_team, away_team, home_goals, away_goals, result) "
        "VALUES ('m1', 'E0', '2013-14', '2013-08-17', 'Swansea', 'Man United', 1, 4, 'A')"
    )
    rows = combine(
        from_schochastics(
            schochastics_rows(
                [
                    ("2013-08-01", "Swansea City", "Malmö FF", "UEFA EL", "WAL", "SE"),
                    ("2013-09-19", "Wigan Athletic", "Zulte Waregem", "UEFA EL", "ENG", "BE"),
                ]
            )
        )
    )
    store(conn, rows)
    store(conn, rows)  # running twice must not duplicate
    assert len(load_european_matches(conn)) == 2
    outside = check_against_league(conn)
    assert outside["team"].tolist() == ["Wigan"]  # Wigan weren't in the Premier League in 2013-14
    conn.close()
