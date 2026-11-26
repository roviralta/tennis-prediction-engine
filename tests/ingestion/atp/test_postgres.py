from contextlib import contextmanager, nullcontext
from unittest.mock import Mock

import polars as pl
import pytest

from tennis_prediction.ingestion.atp.postgres import archive_frames, import_archive, summarize_archive


def _fixture(path):
    (path / "atp_matches_2026.csv").write_text(
        'tourney_id,tourney_date,match_num,winner_id,loser_id,score\n'
        'event,20260108,2,1,2,6-4\nevent,20260101,1,2,1,\n'
    )
    (path / "atp_matches_qual_chall_2026.csv").write_text("excluded\n1\n")
    (path / "atp_players.csv").write_text('player_id,name_first,name_last\n1,"",A\n2,,B\n')
    (path / "atp_rankings_current.csv").write_text(
        "ranking_date,rank,player,points\n20260101,1,1,900\n"
    )
    return archive_frames(path)


def test_archive_preserves_source_order_empty_strings_and_nulls(tmp_path):
    frames = _fixture(tmp_path)
    assert frames["matches"].select("archive_row", "tourney_date").rows() == [
        (0, 20260108), (1, 20260101),
    ]
    assert frames["players"]["name_first"].to_list() == ["", None]
    assert summarize_archive(frames)["matches"].first_date == 20260101


def test_import_copy_and_retry_use_one_snapshot(tmp_path, monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    frames = _fixture(tmp_path)
    copied = []
    stored = []
    cursor = Mock()

    def execute(statement, params=None):
        if "INSERT INTO atp_archive.snapshot" in str(statement):
            stored.append(params[0])

    @contextmanager
    def copy(_statement):
        writer = Mock()
        writer.write.side_effect = copied.append
        yield writer

    @contextmanager
    def connect(*_args, **_kwargs):
        connection = Mock()
        connection.cursor.return_value = nullcontext(cursor)
        yield connection

    cursor.execute.side_effect = execute
    cursor.copy.side_effect = copy
    monkeypatch.setattr(psycopg, "connect", connect)

    metadata = [(2, 20260101, 20260108), (2,), (1, 20260101, 20260101), (500, 1000)]
    cursor.fetchone.side_effect = [None, *metadata]
    assert import_archive(frames, "unused").imported
    assert len(copied) == 3
    assert b'0,1,"",A\n1,2,,B\n' in copied

    cursor.fetchone.side_effect = [(stored[0],), *metadata]
    assert not import_archive(frames, "unused").imported
    assert len(copied) == 3

    cursor.fetchone.side_effect = [(stored[0],)]
    changed = {**frames, "players": frames["players"].with_columns(pl.lit("changed").alias("name_first"))}
    with pytest.raises(ValueError, match="different ATP archive"):
        import_archive(changed, "unused")
    assert len(copied) == 3


def test_connection_check_reports_privileges_without_disclosing_credentials(monkeypatch):
    from tennis_prediction.ingestion.atp.postgres import check_database

    psycopg = pytest.importorskip("psycopg")
    cursor = Mock()
    cursor.fetchone.return_value = (False,)
    connection = Mock()
    connection.cursor.return_value = nullcontext(cursor)
    connection.pgconn.ssl_in_use = True
    connect = Mock(return_value=nullcontext(connection))
    monkeypatch.setattr(psycopg, "connect", connect)

    assert check_database("unused") == (True, False)
    cursor.execute.assert_called_once()
    connect.side_effect = psycopg.OperationalError("private connection details")
    with pytest.raises(RuntimeError, match="PostgreSQL connection failed") as failure:
        check_database("unused")
    assert "private connection details" not in str(failure.value)


def test_forecast_archive_reads_only_dated_ordered_player_inputs(monkeypatch):
    from tennis_prediction.ingestion.atp.postgres import read_forecast_archive

    psycopg = pytest.importorskip("psycopg")
    cursor = Mock()
    cursor.fetchall.side_effect = [
        [(2, "Player", "Two", "R", None, 19990601)],
        [(20200101, 2, 3, None), (20190101, 4, 2, "Hard")],
        [(20200102, 25, 2, None)],
    ]
    cursor.fetchone.side_effect = [(20200101, 20200102), (None,)]
    connection = Mock()
    connection.cursor.return_value = nullcontext(cursor)
    monkeypatch.setattr(psycopg, "connect", Mock(return_value=nullcontext(connection)))

    archive = read_forecast_archive("unused", ("  Player Two ", "7"), 20200102)
    assert archive.players["height"].to_list() == [None]
    assert archive.history["tourney_date"].to_list() == [20200101, 20190101]
    assert archive.rankings["points"].to_list() == [None]
    assert (archive.latest_match, archive.latest_ranking) == (20200101, 20200102)
    transaction, players, matches, rankings, _freshness, _table = cursor.execute.call_args_list
    assert "READ ONLY" in transaction.args[0]
    assert players.args[1] == ([7], ["player two"])
    assert "tourney_date < %s" in matches.args[0]
    assert "ranking_date <= %s" in rankings.args[0]
    assert all("ORDER BY archive_row" in call.args[0] for call in (players, matches, rankings))
    assert matches.args[1] == (20200102, [2], [2])
    assert rankings.args[1] == (20200102, [2])


def test_sync_history_filters_observation_before_choosing_version():
    from tennis_prediction.ingestion.atp.postgres import _read_tennismylife_history

    cursor = Mock()
    cursor.fetchall.return_value = [
        (20261122, 1, 2, "Hard", 20261122, 1),
        (None, None, None, None, 20261122, None),
    ]
    schema = {
        "tourney_date": pl.Int64, "winner_id": pl.Int64,
        "loser_id": pl.Int64, "surface": pl.String,
    }
    history, latest = _read_tennismylife_history(cursor, [1, 2], 20261127, schema)
    query, params = cursor.execute.call_args.args
    assert query.index("observed_date < %s") < query.index("source_date < %s")
    assert params == (20261127, 20261127, [1, 2], [1, 2])
    assert history.rows() == [(20261122, 1, 2, "Hard")]
    assert latest == 20261122
