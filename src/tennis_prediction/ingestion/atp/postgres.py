from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from tennis_prediction.ingestion.atp.loader import ATPDataLoader


@dataclass(frozen=True)
class TableSummary:
    rows: int
    first_date: int | None = None
    last_date: int | None = None


@dataclass(frozen=True)
class ImportReport:
    tables: dict[str, TableSummary]
    relation_bytes: int
    database_bytes: int
    imported: bool


def archive_frames(path: Path) -> dict[str, pl.DataFrame]:
    loader = ATPDataLoader(path)
    frames = {
        "matches": loader.load_matches(),
        "players": loader.load_players(),
        "rankings": loader.load_rankings(),
    }
    required = {
        "matches": {"tourney_id", "tourney_date", "match_num", "winner_id", "loser_id", "score"},
        "players": {"player_id", "name_first", "name_last"},
        "rankings": {"player", "ranking_date", "rank", "points"},
    }
    for name, frame in frames.items():
        missing = required[name] - set(frame.columns)
        if frame.is_empty() or missing or "archive_row" in frame.columns:
            raise ValueError(f"Invalid archive table {name}; missing columns: {sorted(missing)}")
        frames[name] = frame.with_row_index("archive_row").with_columns(
            pl.col("archive_row").cast(pl.Int64)
        )
    return frames


_DATES = {"matches": "tourney_date", "rankings": "ranking_date"}
_TYPES = {
    pl.String: "text",
    pl.Int64: "bigint",
    pl.Float64: "double precision",
    pl.Boolean: "boolean",
    pl.Null: "text",
}


def summarize_archive(frames: dict[str, pl.DataFrame]) -> dict[str, TableSummary]:
    summaries = {}
    for name, frame in frames.items():
        date = _DATES.get(name)
        summaries[name] = (
            TableSummary(frame.height, frame[date].min(), frame[date].max())
            if date else TableSummary(frame.height)
        )
    return summaries


def check_database(database_url: str) -> tuple[bool, bool]:
    """Read connection encryption and schema creation privileges."""
    try:
        import psycopg
    except ImportError as error:
        raise RuntimeError("Install the PostgreSQL extra with uv sync --locked --extra postgres") from error

    try:
        with psycopg.connect(database_url, connect_timeout=10) as connection:
            with connection.cursor() as cursor:
                cursor.execute("""
                    SELECT has_database_privilege(current_database(), 'CREATE')
                """)
                can_create, = cursor.fetchone()
                return connection.pgconn.ssl_in_use, bool(can_create)
    except psycopg.Error as error:
        raise RuntimeError(
            f"PostgreSQL connection failed ({type(error).__name__}, SQLSTATE "
            f"{error.sqlstate or 'unknown'}). Verify the connection settings."
        ) from None


def import_archive(frames: dict[str, pl.DataFrame], database_url: str) -> ImportReport:
    """Copy one immutable archive snapshot to PostgreSQL in a single transaction."""
    try:
        import psycopg
        from psycopg import sql
    except ImportError as error:
        raise RuntimeError("Install the PostgreSQL extra with uv sync --locked --extra postgres") from error

    tables = summarize_archive(frames)
    fingerprint = sha256(b"tennis-atp-archive-v1")
    with TemporaryDirectory(prefix="tennis-atp-") as temporary:
        for name, frame in frames.items():
            unsupported = {dtype for dtype in frame.dtypes if dtype not in _TYPES}
            if unsupported:
                raise ValueError(f"Unsupported column types in {name}: {unsupported}")
            fingerprint.update(repr((name, frame.schema)).encode())
            path = Path(temporary) / f"{name}.csv"
            frame.write_csv(path, include_header=False)
            with path.open("rb") as source:
                while block := source.read(1024 * 1024):
                    fingerprint.update(block)
        digest = fingerprint.hexdigest()

        try:
            with psycopg.connect(database_url, connect_timeout=10) as connection, connection.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(804923118)")
                cur.execute("CREATE SCHEMA IF NOT EXISTS atp_archive")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS atp_archive.snapshot (
                        singleton boolean PRIMARY KEY CHECK (singleton),
                        sha256 text NOT NULL
                    )
                """)
                cur.execute("SELECT sha256 FROM atp_archive.snapshot WHERE singleton")
                existing = cur.fetchone()
                if existing and existing[0] != digest:
                    raise ValueError("The database already contains a different ATP archive snapshot")

                if not existing:
                    for name, frame in frames.items():
                        table = sql.Identifier("atp_archive", name)
                        definitions = [
                            sql.SQL("{} {}{}").format(
                                sql.Identifier(column), sql.SQL(_TYPES[dtype]),
                                sql.SQL(" PRIMARY KEY" if column == "archive_row" else ""),
                            )
                            for column, dtype in frame.schema.items()
                        ]
                        cur.execute(sql.SQL("CREATE TABLE {} ({})").format(
                            table, sql.SQL(", ").join(definitions),
                        ))
                        statement = sql.SQL("COPY {} FROM STDIN (FORMAT CSV)").format(table)
                        with cur.copy(statement) as copy, (Path(temporary) / f"{name}.csv").open("rb") as source:
                            while block := source.read(1024 * 1024):
                                copy.write(block)
                    cur.execute("CREATE INDEX ON atp_archive.matches (winner_id, tourney_date)")
                    cur.execute("CREATE INDEX ON atp_archive.matches (loser_id, tourney_date)")
                    cur.execute("CREATE INDEX ON atp_archive.rankings (player, ranking_date)")
                    cur.execute("CREATE INDEX ON atp_archive.players (player_id)")
                    cur.execute("INSERT INTO atp_archive.snapshot VALUES (true, %s)", (digest,))

                for name, summary in tables.items():
                    fields = [sql.SQL("count(*)")]
                    if name in _DATES:
                        date = sql.Identifier(_DATES[name])
                        fields.extend([sql.SQL("min({})").format(date), sql.SQL("max({})").format(date)])
                    cur.execute(sql.SQL("SELECT {} FROM {}").format(
                        sql.SQL(", ").join(fields), sql.Identifier("atp_archive", name),
                    ))
                    if TableSummary(*cur.fetchone()) != summary:
                        raise ValueError(f"Database counts or dates differ for {name}")
                cur.execute("""
                    SELECT coalesce(sum(pg_total_relation_size(oid)), 0)::bigint,
                           pg_database_size(current_database())
                    FROM pg_class
                    WHERE relnamespace = 'atp_archive'::regnamespace AND relkind = 'r'
                """)
                size, database_size = cur.fetchone()
                return ImportReport(tables, size, database_size, imported=not bool(existing))
        except psycopg.Error as error:
            # Connection errors can contain authentication details.
            raise RuntimeError(
                f"PostgreSQL import failed ({type(error).__name__}, SQLSTATE {error.sqlstate or 'unknown'})"
            ) from None


@dataclass(frozen=True)
class ForecastArchive:
    players: pl.DataFrame
    history: pl.DataFrame
    rankings: pl.DataFrame
    latest_match: int | None
    latest_ranking: int | None


def read_forecast_archive(
    database_url: str, player_values: tuple[str, str], match_date: int
) -> ForecastArchive:
    """Read the two players' pre-match inputs from one consistent snapshot."""
    try:
        import psycopg
    except ImportError as error:
        raise RuntimeError(
            "Install the PostgreSQL extra with uv sync --locked --extra postgres"
        ) from error

    ids = [int(value) for value in player_values if value.isdigit()]
    names = [value.strip().lower() for value in player_values if not value.isdigit()]
    try:
        with psycopg.connect(database_url, connect_timeout=10) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                cursor.execute("""
                    SELECT player_id, name_first, name_last, hand, height, dob
                    FROM atp_archive.players
                    WHERE player_id = ANY(%s::bigint[])
                        OR lower(btrim(coalesce(name_first, '') || ' ' || coalesce(name_last, '')))
                           = ANY(%s::text[])
                    ORDER BY archive_row
                """, (ids, names))
                players = pl.DataFrame(
                    cursor.fetchall(),
                    schema={
                        "player_id": pl.Int64, "name_first": pl.String, "name_last": pl.String,
                        "hand": pl.String, "height": pl.Int64, "dob": pl.Int64,
                    },
                    orient="row",
                )
                # Use the CSV loader's lookup columns and retain all matches for ambiguity checks.
                player_ids = players["player_id"].drop_nulls().unique().to_list()
                cursor.execute("""
                    SELECT tourney_date, winner_id, loser_id, surface
                    FROM atp_archive.matches
                    WHERE tourney_date < %s AND winner_id <> loser_id
                        AND (winner_id = ANY(%s::bigint[]) OR loser_id = ANY(%s::bigint[]))
                    ORDER BY archive_row
                """, (match_date, player_ids, player_ids))
                history = pl.DataFrame(
                    cursor.fetchall(),
                    schema={
                        "tourney_date": pl.Int64, "winner_id": pl.Int64,
                        "loser_id": pl.Int64, "surface": pl.String,
                    },
                    orient="row",
                )
                cursor.execute("""
                    SELECT ranking_date, rank, player, points
                    FROM atp_archive.rankings
                    WHERE ranking_date <= %s AND player = ANY(%s::bigint[])
                    ORDER BY archive_row
                """, (match_date, player_ids))
                rankings = pl.DataFrame(
                    cursor.fetchall(),
                    schema={name: pl.Int64 for name in ("ranking_date", "rank", "player", "points")},
                    orient="row",
                )
                cursor.execute("""
                    SELECT
                        (SELECT max(tourney_date) FROM atp_archive.matches
                         WHERE tourney_date < %s AND winner_id <> loser_id),
                        (SELECT max(ranking_date) FROM atp_archive.rankings
                         WHERE ranking_date <= %s)
                """, (match_date, match_date))
                latest_match, latest_ranking = cursor.fetchone()
                cursor.execute("SELECT to_regclass('atp_archive.tennismylife_results')")
                if cursor.fetchone()[0] is not None:
                    new_history, newest_date = _read_tennismylife_history(
                        cursor, player_ids, match_date, history.schema
                    )
                    history = pl.concat([history, new_history])
                    if newest_date is not None:
                        latest_match = max(latest_match or newest_date, newest_date)
                return ForecastArchive(players, history, rankings, latest_match, latest_ranking)
    except psycopg.Error as error:
        raise RuntimeError(
            f"PostgreSQL forecast read failed ({type(error).__name__}, "
            f"SQLSTATE {error.sqlstate or 'unknown'}). Verify the connection and archive import."
        ) from None


def _read_tennismylife_history(cursor, player_ids, match_date, schema):
    # Apply the source-date cutoff after choosing the latest observed version.
    # Otherwise a correction moving a match after the cutoff could revive an old result.
    cursor.execute("""
        WITH known_results AS (
            SELECT DISTINCT ON (source_key)
                source_date, winner_id, loser_id, surface, version_id
            FROM atp_archive.tennismylife_results
            WHERE observed_date < %s
            ORDER BY source_key, observed_date DESC, version_id DESC
        ), eligible AS (
            SELECT *, max(source_date) OVER () AS latest_source_date
            FROM known_results WHERE source_date < %s
        )
        SELECT source_date, winner_id, loser_id, surface, latest_source_date, version_id
        FROM eligible
        WHERE winner_id = ANY(%s::bigint[]) OR loser_id = ANY(%s::bigint[])
        UNION ALL
        SELECT NULL, NULL, NULL, NULL, max(latest_source_date), NULL FROM eligible
        ORDER BY version_id NULLS LAST
    """, (match_date, match_date, player_ids, player_ids))
    rows = cursor.fetchall()
    # The final aggregate row provides the archive-wide freshness even with no player matches.
    newest = next((row[4] for row in rows if row[0] is None), None)
    history = pl.DataFrame(
        [row[:4] for row in rows if row[0] is not None], schema=schema, orient="row"
    )
    return history, newest
