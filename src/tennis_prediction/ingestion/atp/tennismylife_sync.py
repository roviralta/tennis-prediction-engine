from dataclasses import dataclass
from datetime import UTC, datetime
import json

import polars as pl

from tennis_prediction.ingestion.atp.tennismylife import reconcile_tennismylife
from tennis_prediction.preprocessing.scores import parse_match_score


@dataclass(frozen=True)
class SyncReport:
    observed_date: int
    candidates: int
    ready: int
    inserted: int
    unchanged: int


def _eligible_results(matches, candidates, observed_date):
    results = []
    for candidate in candidates:
        row = matches.row(candidate.row, named=True)
        source_date = int(row["tourney_date"])
        score = parse_match_score(row["score"], row["best_of"])
        if (
            source_date > observed_date
            or candidate.winner_id == candidate.loser_id
            or score.status not in {"complete", "complete_with_match_tiebreak"}
        ):
            continue
        surface = (row["surface"] or "").strip().title()
        if surface not in {"Hard", "Clay", "Grass", "Carpet"}:
            surface = None
        results.append((
            json.dumps(candidate.source_key, separators=(",", ":")),
            observed_date, source_date, candidate.winner_id, candidate.loser_id,
            surface, row,
        ))
    return results


def sync_tennismylife(
    database_url: str, matches: pl.DataFrame, profiles: pl.DataFrame, year: int,
    *, apply: bool = False,
) -> SyncReport:
    """Prepare or append a versioned snapshot of unambiguous completed results."""
    try:
        import psycopg
        from psycopg.types.json import Jsonb
    except ImportError as error:
        raise RuntimeError("Install the PostgreSQL extra with uv sync --locked --extra postgres") from error
    observed = int(datetime.now(UTC).strftime("%Y%m%d"))
    try:
        with psycopg.connect(database_url, connect_timeout=10) as connection:
            with connection.cursor() as cursor:
                if apply:
                    cursor.execute("SELECT pg_advisory_xact_lock(804923118)")
                else:
                    cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                cursor.execute("""
                    SELECT player_id, name_first, name_last, dob
                    FROM atp_archive.players ORDER BY archive_row
                """)
                players = pl.DataFrame(
                    cursor.fetchall(), schema=["player_id", "name_first", "name_last", "dob"],
                    orient="row",
                )
                cursor.execute("""
                    SELECT tourney_id, tourney_date, round, winner_id, loser_id
                    FROM atp_archive.matches
                    WHERE split_part(tourney_id, '-', 1) = %s
                       OR tourney_date = (SELECT max(tourney_date) FROM atp_archive.matches)
                """, (str(year),))
                history = pl.DataFrame(
                    cursor.fetchall(),
                    schema=["tourney_id", "tourney_date", "round", "winner_id", "loser_id"],
                    orient="row",
                )
                audit = reconcile_tennismylife(matches, players, history, profiles=profiles)
                results = _eligible_results(matches, audit.candidate_matches, observed)
                if not apply or not results:
                    return SyncReport(observed, audit.candidates, len(results), 0, 0)

                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS atp_archive.tennismylife_results (
                        version_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                        source_key text NOT NULL,
                        observed_date integer NOT NULL,
                        source_date integer NOT NULL,
                        winner_id bigint NOT NULL,
                        loser_id bigint NOT NULL,
                        surface text,
                        payload jsonb NOT NULL,
                        CHECK (source_date <= observed_date),
                        CHECK (winner_id <> loser_id)
                    )
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS tennismylife_versions_by_match
                    ON atp_archive.tennismylife_results
                       (source_key, observed_date DESC, version_id DESC)
                """)
                cursor.execute("""
                    SELECT DISTINCT ON (source_key) source_key, observed_date, payload
                    FROM atp_archive.tennismylife_results
                    WHERE source_key = ANY(%s::text[])
                    ORDER BY source_key, observed_date DESC, version_id DESC
                """, ([result[0] for result in results],))
                previous = {key: (day, payload) for key, day, payload in cursor.fetchall()}
                if any(day > observed for day, _ in previous.values()):
                    raise ValueError("Existing TennisMyLife observations are newer than this sync")

                changed = [row for row in results
                           if row[0] not in previous or previous[row[0]][1] != row[-1]]
                cursor.executemany("""
                    INSERT INTO atp_archive.tennismylife_results
                        (source_key, observed_date, source_date, winner_id, loser_id, surface, payload)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, [(*row[:-1], Jsonb(row[-1])) for row in changed])
                return SyncReport(
                    observed, audit.candidates, len(results), len(changed), len(results) - len(changed)
                )
    except psycopg.Error as error:
        raise RuntimeError(
            f"PostgreSQL sync failed ({type(error).__name__}, SQLSTATE {error.sqlstate or 'unknown'})"
        ) from None
