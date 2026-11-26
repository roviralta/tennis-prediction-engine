from unittest.mock import Mock

import polars as pl

from tennis_prediction.ingestion.atp.tennismylife import audit_tennismylife


def test_audit_handles_conservative_player_mapping_and_match_overlap():
    archive = Mock()
    archive.load_players.return_value = pl.DataFrame({
        "player_id": [1, 2, 3, 4],
        "name_first": ["José", "Alex", "Same", "Same"],
        "name_last": ["García", "Smith", "Name", "Name"],
    })
    archive.load_matches.return_value = pl.DataFrame({
        "tourney_id": ["2026-001"], "tourney_date": [20260110],
        "round": ["F"], "winner_id": [1], "loser_id": [2],
    })
    feed = pl.DataFrame({
        "tourney_id": ["2026-1", "2026-2", "2026-3", "2026-4", "2026-5"],
        "tourney_date": ["20260111", "20260112", "20260109", "20260113", "20260114"],
        "round": ["F", "F", "F", "F", None],
        "winner_id": ["A", "A", "A", "C", "A"],
        "winner_name": ["Jose Garcia"] * 3 + ["Same Name", "Jose Garcia"],
        "loser_id": ["B"] * 5,
        "loser_name": ["Alex Smith"] * 5,
        "score": ["6-4 6-4"] * 5,
    })
    report = audit_tennismylife(feed, archive, 2026)
    assert (report.mapped_players, report.unresolved_players) == (2, 1)
    assert report.overlapping_matches == 1
    assert report.overlaps_with_different_dates == 1
    assert report.ambiguous_matches == 1
    assert report.matches_with_unresolved_players == 1
    assert report.incomplete_matches == 1
    assert report.candidates == 1
    same_day = audit_tennismylife(feed, archive, 2026, observed_date=20260115, forecast_date=20260115)
    next_day = audit_tennismylife(feed, archive, 2026, observed_date=20260115, forecast_date=20260116)
    assert same_day.date_eligible_candidates == 0
    assert next_day.date_eligible_candidates == 1


def test_profiles_require_birth_date_and_conflicting_winner_is_ambiguous():
    archive = Mock()
    archive.load_players.return_value = pl.DataFrame({
        "player_id": [1, 2, 3],
        "name_first": ["José", "Alex", "New"],
        "name_last": ["García", "Smith", "Player"],
        "dob": [19900101, 19910203, 19920405],
    })
    archive.load_matches.return_value = pl.DataFrame({
        "tourney_id": ["2026-001"], "tourney_date": [20260110],
        "round": ["F"], "winner_id": [1], "loser_id": [2],
    })
    profiles = pl.DataFrame({
        "id": ["A", "B", "C"],
        "player": ["Jose Garcia", "Alex Smith", "New Player"],
        "atpname": ["José Garcia", "Alex Smith", "New Player"],
        "birthdate": ["19900101", "19910203", "19920406"],
    })
    feed = pl.DataFrame({
        "tourney_id": ["2026-1", "2026-2"],
        "tourney_date": ["20260110", "20260112"],
        "round": ["F", "F"],
        "winner_id": ["B", "C"],
        "winner_name": ["Alex Smith", "New Player"],
        "loser_id": ["A", "A"],
        "loser_name": ["Jose Garcia", "Jose Garcia"],
        "score": ["6-4 6-4", "6-4 6-4"],
    })
    report = audit_tennismylife(feed, archive, 2026, profiles=profiles)
    assert report.mapped_players == 2
    assert report.unresolved_players == 1
    assert report.overlapping_matches == 0
    assert report.ambiguous_matches == 1
    assert report.matches_with_unresolved_players == 1
    assert report.candidates == 0


def test_date_rule_excludes_observation_day_and_future_source_dates():
    from tennis_prediction.ingestion.atp.tennismylife import available_before

    assert not available_before(20261122, 20261126, 20261125)
    assert not available_before(20261122, 20261126, 20261126)
    assert not available_before(20261128, 20261126, 20261127)
    assert available_before(20261122, 20261126, 20261127)


def test_sync_only_prepares_completed_matches_with_observed_dates():
    from tennis_prediction.ingestion.atp.tennismylife import MatchCandidate
    from tennis_prediction.ingestion.atp.tennismylife_sync import _eligible_results

    data = pl.DataFrame({
        "score": ["6-4 6-4", "6-4 RET", "6-3 6-3"],
        "best_of": ["3"] * 3,
        "tourney_date": ["20261122", "20261122", "20261128"],
        "surface": ["Hard"] * 3,
    })
    candidates = tuple(MatchCandidate(("2026", str(i)), i, 1, 2) for i in range(3))
    results = _eligible_results(data, candidates, 20261126)
    assert len(results) == 1
    assert results[0][1:6] == (20261126, 20261122, 1, 2, "Hard")
