from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from unicodedata import normalize, combining
from urllib.request import urlopen

import polars as pl

from tennis_prediction.ingestion.atp.loader import ATPDataLoader

_BASE_URL = "https://stats.tennismylife.org"
_MATCH_COLUMNS = (
    "tourney_id", "tourney_date", "round", "winner_id", "winner_name",
    "loser_id", "loser_name", "score",
)


@dataclass(frozen=True)
class MatchCandidate:
    source_key: tuple
    row: int
    winner_id: int
    loser_id: int


@dataclass(frozen=True)
class TennisMyLifeAudit:
    rows: int
    first_date: int
    last_date: int
    mapped_players: int
    unresolved_players: int
    overlapping_matches: int
    ambiguous_matches: int
    incomplete_matches: int
    matches_with_unresolved_players: int
    candidates: int
    events: int
    multidate_events: int
    overlaps_with_different_dates: int
    date_eligible_candidates: int | None
    candidate_matches: tuple[MatchCandidate, ...]


def _download(url: str, max_bytes: int) -> bytes:
    with urlopen(url, timeout=30) as response:
        content = response.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError("TennisMyLife response exceeds the expected size")
    return content


def load_tennismylife_matches(year: int, csv_path: Path | None = None) -> pl.DataFrame:
    if csv_path is None:
        filename = f"{year}.csv"
        url = f"{_BASE_URL}/data/{filename}"
        catalog = json.loads(_download(f"{_BASE_URL}/api/data-files", 2_000_000))
        if not any(
            entry.get("name") == filename and entry.get("url") == url for entry in catalog["files"]
        ):
            raise ValueError(f"ATP singles file {filename} is missing from the public catalog")
        return pl.read_csv(BytesIO(_download(url, 10_000_000)), infer_schema_length=0)
    return pl.read_csv(csv_path, infer_schema_length=0)


def load_tennismylife_players(csv_path: Path | None = None) -> pl.DataFrame:
    """Read official ATP identifiers, aliases and birthdays from the source profiles."""
    source = (
        csv_path if csv_path is not None
        else BytesIO(_download(f"{_BASE_URL}/data/ATP_Database.csv", 10_000_000))
    )
    return pl.read_csv(source, infer_schema_length=0)


def _name(value: str) -> str:
    decomposed = normalize("NFKD", value.casefold())
    letters = "".join(char for char in decomposed if not combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in letters).split())


def _event(value: str) -> tuple[str, str]:
    season, _, code = value.partition("-")
    return season, code.lstrip("0")


def _profile_matches(
    profiles: pl.DataFrame, local_players: pl.DataFrame, aliases: dict[str, set[str]]
) -> dict[str, int]:
    required = {"id", "player", "atpname", "birthdate"}
    if missing := required - set(profiles.columns):
        raise ValueError(f"Missing TennisMyLife profile columns: {sorted(missing)}")

    local_identities = defaultdict(set)
    for player_id, first, last, dob in local_players.select(
        "player_id", "name_first", "name_last", "dob"
    ).iter_rows():
        if player_id is not None and dob is not None:
            local_identities[_name(f"{first or ''} {last or ''}"), str(dob)].add(player_id)

    profiles_by_id = defaultdict(list)
    for external, name, atp_name, birthday in profiles.select(
        "id", "player", "atpname", "birthdate"
    ).iter_rows():
        if external in aliases:
            profiles_by_id[external].append((name, atp_name, birthday))

    matches = {}
    for external, entries in profiles_by_id.items():
        if len(entries) != 1:
            continue
        name, atp_name, birthday = entries[0]
        if not birthday or len(birthday) != 8:
            continue
        try:
            datetime.strptime(birthday, "%Y%m%d")
        except ValueError:
            continue
        names = {_name(value) for value in (name, atp_name) if value}
        if not aliases[external] <= names:
            continue
        identities = set().union(*(local_identities[value, birthday] for value in names))
        if len(identities) == 1:
            matches[external] = next(iter(identities))
    return matches


def available_before(source_date: int, observed_date: int, forecast_date: int) -> bool:
    """Use a result only after its source date and its verified observation day."""
    return max(source_date, observed_date) < forecast_date


def audit_tennismylife(
    matches: pl.DataFrame, archive: ATPDataLoader, year: int,
    *, profiles: pl.DataFrame | None = None,
    observed_date: int | None = None, forecast_date: int | None = None,
) -> TennisMyLifeAudit:
    """Compare a public ATP singles file with the migration baseline without writing data."""
    return reconcile_tennismylife(
        matches, archive.load_players(), archive.load_matches(year, year),
        profiles=profiles, observed_date=observed_date, forecast_date=forecast_date,
    )


def reconcile_tennismylife(
    matches: pl.DataFrame, local_players: pl.DataFrame, historical_matches: pl.DataFrame,
    *, profiles: pl.DataFrame | None = None,
    observed_date: int | None = None, forecast_date: int | None = None,
) -> TennisMyLifeAudit:
    missing = set(_MATCH_COLUMNS) - set(matches.columns)
    if missing or matches.is_empty():
        raise ValueError(f"Invalid TennisMyLife file; missing columns: {sorted(missing)}")
    if (observed_date is None) != (forecast_date is None):
        raise ValueError("Supply both the observation date and the forecast date")
    complete = matches.with_row_index("_sync_row").drop_nulls(_MATCH_COLUMNS[:-1])
    date_values = matches["tourney_date"].str.strptime(pl.Date, "%Y%m%d", strict=True)
    first_date, last_date = date_values.min(), date_values.max()
    if first_date is None:
        raise ValueError("TennisMyLife file contains no dated matches")
    event_dates = matches.drop_nulls(["tourney_id", "tourney_date"]).group_by("tourney_id").agg(
        pl.col("tourney_date").n_unique().alias("days")
    )

    aliases = defaultdict(set)
    source_rows = complete.select("_sync_row", *_MATCH_COLUMNS).rows()
    for _, _, _, _, winner, winner_name, loser, loser_name, _ in source_rows:
        aliases[winner].add(_name(winner_name))
        aliases[loser].add(_name(loser_name))

    if profiles is not None:
        forward = _profile_matches(profiles, local_players, aliases)
    else:
        by_name = defaultdict(set)
        for player_id, first, last in local_players.select(
            "player_id", "name_first", "name_last"
        ).iter_rows():
            if player_id is not None:
                by_name[_name(f"{first or ''} {last or ''}")].add(player_id)
        forward = {}
        for external_id, names in aliases.items():
            ids = set().union(*(by_name[name] for name in names))
            if len(ids) == 1 and all(name and by_name[name] == ids for name in names):
                forward[external_id] = next(iter(ids))
    reverse = defaultdict(set)
    for external_id, canonical_id in forward.items():
        reverse[canonical_id].add(external_id)
    player_ids = {external: canonical for external, canonical in forward.items()
                  if len(reverse[canonical]) == 1}

    existing = defaultdict(list)
    latest_archive = None
    for event, date, round_code, winner, loser in historical_matches.select(
        "tourney_id", "tourney_date", "round", "winner_id", "loser_id"
    ).iter_rows():
        if date is not None:
            latest_archive = max(latest_archive or date, date)
        if event and winner is not None and loser is not None:
            existing[_event(event), round_code, *sorted((winner, loser))].append((winner, date))

    mapped_rows = defaultdict(list)
    unresolved = 0
    for row_index, event, date, round_code, winner, _, loser, _, score in source_rows:
        if winner not in player_ids or loser not in player_ids:
            unresolved += 1
            continue
        canonical_winner = player_ids[winner]
        key = (_event(event), round_code, *sorted((canonical_winner, player_ids[loser])))
        mapped_rows[key].append((
            int(date), score,
            MatchCandidate(key, row_index, canonical_winner, player_ids[loser]),
        ))

    overlap = ambiguous = candidates = different_dates = date_eligible = 0
    candidate_matches = []
    for key, rows in mapped_rows.items():
        date, score, candidate = rows[0]
        historical_winners = existing[key]
        if len(rows) != 1 or len(historical_winners) > 1:
            ambiguous += len(rows)
        elif historical_winners:
            historical_winner, historical_date = historical_winners[0]
            if historical_winner == candidate.winner_id:
                overlap += 1
                if historical_date is not None and historical_date != date:
                    different_dates += 1
            else:
                ambiguous += 1
        elif (latest_archive is None or date <= latest_archive) or not score:
            # In the shared date range, differing event keys may hide duplicate matches.
            ambiguous += 1
        else:
            candidates += 1
            candidate_matches.append(candidate)
            if (
                observed_date is not None and forecast_date is not None
                and available_before(date, observed_date, forecast_date)
            ):
                date_eligible += 1

    return TennisMyLifeAudit(
        matches.height, int(first_date.strftime("%Y%m%d")), int(last_date.strftime("%Y%m%d")),
        len(player_ids), len(aliases) - len(player_ids), overlap, ambiguous,
        matches.height - complete.height, unresolved, candidates,
        event_dates.height, event_dates.filter(pl.col("days") > 1).height,
        different_dates, date_eligible if forecast_date is not None else None,
        tuple(candidate_matches),
    )
