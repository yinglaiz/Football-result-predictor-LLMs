"""European matches (Champions League, Europa League, Conference League) of Premier League clubs.

Usage:
    python -m footy.europe            # download sources, build the european_matches table, print checks
    python -m footy.europe --refresh  # re-download every source

Three sources, each used only for the seasons it covers completely:
- 2005-06 to 2024-25: schochastics/football-data (ODC-By 1.0), including qualifiers and play-offs
- 2025-26 Champions League + all qualifiers: openfootball/champions-league (CC0, public domain)
- 2025-26 Europa / Conference League from the league phase: hand-compiled file in resources/

Only the DATES matter here: they feed fatigue features, not results or ratings.
One row per Premier League club per European match (a match between two English clubs = 2 rows).
"""

import argparse
import logging
import re
import sqlite3
import time
from pathlib import Path

import pandas as pd
import requests

from footy import config
from footy.db import connect

log = logging.getLogger(__name__)

RAW_DIR = config.RAW_DIR / "europe"
RESOURCES = Path(__file__).parent / "resources"
SCHOCHASTICS_URL = (
    "https://raw.githubusercontent.com/schochastics/football-data/master/data/results/games.parquet"
)
OPENFOOTBALL_URL = "https://raw.githubusercontent.com/openfootball/champions-league/master/{season}/{file}"
OPENFOOTBALL_SEASON = "2025-26"
OPENFOOTBALL_FILES = ["cl.txt", "clq.txt", "elq.txt", "confq.txt"]  # CL in full; all qualifiers
SCHOCHASTICS_END = "2025-07-01"  # use schochastics strictly before this date
COMPETITIONS = {"UEFA CL": "CL", "UEFA EL": "EL", "UEFA CONF L": "ECL"}

# Source spelling -> football-data.co.uk spelling (the names in the matches table).
# Every English club found in the European sources must be listed (checked on load).
TEAM_NAMES = {
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Brighton & Hove Albion": "Brighton",
    "Burnley": "Burnley",
    "Chelsea": "Chelsea",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Hull City": "Hull",
    "Leicester City": "Leicester",
    "Liverpool": "Liverpool",
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Middlesbrough": "Middlesbrough",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Portsmouth": "Portsmouth",
    "Southampton": "Southampton",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",  # Welsh club in the Premier League (Europa League 2013-14)
    "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham",
    "Wigan Athletic": "Wigan",
    "Wolverhampton Wanderers": "Wolves",
}
COLUMNS = ["date", "team", "opponent", "venue", "competition", "source"]


def normalise(name: str) -> str:
    """'Arsenal FC' -> 'Arsenal', ' Chelsea FC ' -> 'Chelsea' (sources differ on the FC suffix)."""
    name = re.sub(r"\s+", " ", str(name)).strip()
    return re.sub(r"\s+FC$", "", name)


def premier_league_name(name: str) -> str | None:
    return TEAM_NAMES.get(normalise(name))


def _team_rows(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Match rows (date, home, away, competition) -> one row per Premier League club involved."""
    out = []
    for side, other, venue in [("home", "away", "H"), ("away", "home", "A")]:
        team = df[side].map(premier_league_name)
        keep = team.notna()
        out.append(
            pd.DataFrame(
                {
                    "date": df.loc[keep, "date"],
                    "team": team[keep],
                    "opponent": df.loc[keep, other].map(normalise),
                    "venue": venue,
                    "competition": df.loc[keep, "competition"],
                    "source": source,
                }
            )
        )
    return pd.concat(out, ignore_index=True)[COLUMNS]


# ---------- Source 1: schochastics/football-data (to 2024-25) ----------


def from_schochastics(games: pd.DataFrame) -> pd.DataFrame:
    df = games[games["competition"].isin(COMPETITIONS)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= f"{config.FIRST_SEASON_START}-07-01") & (df["date"] < SCHOCHASTICS_END)]
    english = (df["home_code"] == "ENG") | (df["away_code"] == "ENG")
    welsh = (df["home_code"] == "WAL") | (df["away_code"] == "WAL")
    df = df[english | welsh]

    # Every English club must be in TEAM_NAMES; Welsh-league clubs (e.g. The New Saints) are ignored.
    eng_names = set(df.loc[df["home_code"] == "ENG", "home"]) | set(df.loc[df["away_code"] == "ENG", "away"])
    unknown = sorted(n for n in eng_names if premier_league_name(n) is None)
    if unknown:
        raise ValueError(f"English clubs missing from TEAM_NAMES: {unknown}")

    df["competition"] = df["competition"].map(COMPETITIONS)
    return _team_rows(df[["date", "home", "away", "competition"]], "schochastics")


# ---------- Source 2: openfootball (2025-26 Champions League + qualifiers) ----------

MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
DATE_LINE = re.compile(
    r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$"
)
MATCH_LINE = re.compile(
    r"^\s*(?:\d{1,2}[:.]\d{2}\s+)?(?P<home>.+?)\s*\((?P<hc>[A-Z]{3})\)\s+v\s+(?P<away>.+?)\s*\((?P<ac>[A-Z]{3})\)"
)
OPENFOOTBALL_COMPETITION = {"cl": "CL", "clq": "CL", "el": "EL", "elq": "EL", "conf": "ECL", "confq": "ECL"}


def parse_openfootball(text: str, season: str, competition: str) -> pd.DataFrame:
    """Parse an openfootball .txt file. Date lines may omit the year: carry the last year
    forward, and move to the next year when the month goes backwards (Dec -> Jan)."""
    year, month, current, rows = int(season[:4]), 0, None, []
    for line in text.splitlines():
        m = DATE_LINE.match(line)
        if m:
            mon, day = MONTHS[m[1]], int(m[2])
            if m[3]:
                year = int(m[3])
            elif mon < month:
                year += 1
            month, current = mon, pd.Timestamp(year, mon, day)
            continue
        m = MATCH_LINE.match(line)
        if m and current is not None:
            rows.append(
                {
                    "date": current,
                    "home": m["home"],
                    "hc": m["hc"],
                    "away": m["away"],
                    "ac": m["ac"],
                    "competition": competition,
                }
            )
    return pd.DataFrame(rows, columns=["date", "home", "hc", "away", "ac", "competition"])


def from_openfootball(texts: dict[str, str], season: str = OPENFOOTBALL_SEASON) -> pd.DataFrame:
    frames = []
    for file, text in texts.items():
        comp = OPENFOOTBALL_COMPETITION[file.removesuffix(".txt")]
        frames.append(parse_openfootball(text, season, comp))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["hc"].isin(["ENG", "WAL"]) | df["ac"].isin(["ENG", "WAL"])]
    eng = set(df.loc[df["hc"] == "ENG", "home"]) | set(df.loc[df["ac"] == "ENG", "away"])
    unknown = sorted(n for n in eng if premier_league_name(n) is None)
    if unknown:
        raise ValueError(f"English clubs missing from TEAM_NAMES: {unknown}")
    start, end = pd.Timestamp(f"{season[:4]}-07-01"), pd.Timestamp(f"{int(season[:4]) + 1}-07-01")
    if ((df["date"] < start) | (df["date"] >= end)).any():
        raise ValueError(f"openfootball dates outside season {season}")
    return _team_rows(df, "openfootball")


# ---------- Source 3: hand-compiled 2025-26 Europa / Conference League ----------


def from_curated(path: Path = RESOURCES / "uefa_2025_26_extra.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return _team_rows(df[["date", "home", "away", "competition"]], "curated")


# ---------- Combine, store, check ----------


def combine(*frames: pd.DataFrame) -> pd.DataFrame:
    """Stack sources, then keep one row per club per date (a club can't play twice in a day).
    Removes duplicate rows within a source and overlaps between sources."""
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    before = len(df)
    df = df.sort_values(["date", "team", "source"]).drop_duplicates(["date", "team"], keep="first")
    if before > len(df):
        log.info("Removed %d duplicate rows", before - len(df))
    return df.reset_index(drop=True)


SCHEMA = """
CREATE TABLE IF NOT EXISTS european_matches (
    date        TEXT NOT NULL,   -- YYYY-MM-DD
    team        TEXT NOT NULL,   -- Premier League club, same spelling as the matches table
    opponent    TEXT NOT NULL,
    venue       TEXT NOT NULL CHECK (venue IN ('H', 'A')),
    competition TEXT NOT NULL CHECK (competition IN ('CL', 'EL', 'ECL')),
    source      TEXT NOT NULL,
    PRIMARY KEY (date, team)
);
"""


def store(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Replace the whole table: it's rebuilt from the sources each time, so re-running is safe."""
    conn.executescript(SCHEMA)
    with conn:
        conn.execute("DELETE FROM european_matches")
        conn.executemany(
            f"INSERT INTO european_matches ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
            df[COLUMNS].itertuples(index=False, name=None),
        )
    return len(df)


def load_european_matches(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM european_matches ORDER BY date, team", conn, parse_dates=["date"])


def season_of(dates: pd.Series) -> pd.Series:
    """2025-09-24 -> '2025-26' (July to June)."""
    start = dates.dt.year.where(dates.dt.month >= 7, dates.dt.year - 1)
    return start.astype(str) + "-" + ((start + 1) % 100).astype(str).str.zfill(2)


def check_against_league(conn: sqlite3.Connection) -> pd.DataFrame:
    """European appearances by clubs that weren't in the Premier League that season.
    Expected for a few clubs (e.g. cup winners who were relegated); anything else = a name problem."""
    eu = load_european_matches(conn)
    eu["season"] = season_of(eu["date"])
    league = pd.read_sql("SELECT DISTINCT season, home_team AS team FROM matches", conn)
    merged = eu.merge(league.assign(in_league=True), on=["season", "team"], how="left")
    missing = merged[merged["in_league"].isna()]
    return missing.groupby(["season", "team"]).size().rename("european_matches").reset_index()


# ---------- Download ----------


def _download(url: str, path: Path, refresh: bool) -> Path:
    if path.exists() and not refresh:
        return path
    log.info("Downloading %s", url)
    resp = requests.get(url, headers={"User-Agent": config.USER_AGENT}, timeout=120)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    time.sleep(config.REQUEST_DELAY_S)
    return path


def build(refresh: bool = False, db: str | Path = config.DB_PATH) -> pd.DataFrame:
    games = pd.read_parquet(_download(SCHOCHASTICS_URL, RAW_DIR / "schochastics_games.parquet", refresh))
    texts = {}
    for f in OPENFOOTBALL_FILES:
        url = OPENFOOTBALL_URL.format(season=OPENFOOTBALL_SEASON, file=f)
        texts[f] = _download(url, RAW_DIR / f"openfootball_{OPENFOOTBALL_SEASON}_{f}", refresh).read_text(
            "utf-8"
        )

    df = combine(from_schochastics(games), from_openfootball(texts), from_curated())
    conn = connect(db)
    n = store(conn, df)
    log.info("Stored %d European appearances", n)

    summary = df.assign(season=season_of(pd.to_datetime(df["date"])))
    print("\nEuropean appearances by Premier League clubs, per season:\n")
    print(
        summary.pivot_table(
            index="season", columns="competition", values="team", aggfunc="count", fill_value=0
        ).to_string()
    )
    outside = check_against_league(conn)
    print("\nClubs with European games in a season they weren't in the Premier League:")
    print(outside.to_string(index=False) if len(outside) else "  none")
    conn.close()
    return df


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="re-download every source")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build(refresh=args.refresh)


if __name__ == "__main__":
    main()
