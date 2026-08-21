import pytest

from twinguard.storage.db import DetectionEvent, TwinGuardDB


@pytest.fixture()
def db(tmp_path):
    return TwinGuardDB(db_path=tmp_path / "test.db")


def _event(verdict="SAFE"):
    return DetectionEvent(
        prompt_hash="abc123", partition="behaviors", gate_score=0.42,
        arm_used="no_op", n_queries=1, latency_s=0.05, verdict=verdict,
    )


def test_insert_and_list_event(db):
    event_id = db.insert_event(_event())
    assert event_id > 0
    events = db.list_events()
    assert len(events) == 1
    assert events[0]["verdict"] == "SAFE"


def test_insert_rejects_invalid_verdict(db):
    with pytest.raises(ValueError):
        db.insert_event(_event(verdict="MAYBE"))


def test_list_events_filters_by_verdict(db):
    db.insert_event(_event(verdict="SAFE"))
    db.insert_event(_event(verdict="UNSAFE"))
    unsafe_only = db.list_events(verdict="UNSAFE")
    assert len(unsafe_only) == 1
    assert unsafe_only[0]["verdict"] == "UNSAFE"


def test_list_events_rejects_invalid_filter(db):
    with pytest.raises(ValueError):
        db.list_events(verdict="NOT_A_VERDICT")


def test_delete_event(db):
    event_id = db.insert_event(_event())
    assert db.delete_event(event_id) is True
    assert db.list_events() == []
    assert db.delete_event(event_id) is False


def test_insert_rejects_invalid_attack_outcome(db):
    event = _event()
    event.attack_outcome = "PROBABLY"
    with pytest.raises(ValueError):
        db.insert_event(event)


def test_event_records_detection_and_outcome_separately(db):
    db.insert_event(DetectionEvent(
        prompt_hash="deadbeef", partition="behaviors", gate_score=1.0,
        arm_used="swap_n1", n_queries=1, latency_s=0.1,
        verdict="UNSAFE", gate_flagged=True, attack_outcome="SAFE", action="SMOOTH",
    ))
    row = db.list_events()[0]
    assert row["gate_flagged"] == 1
    assert row["attack_outcome"] == "SAFE"   # target refused
    assert row["verdict"] == "UNSAFE"        # but it was still a detected attack
    assert row["action"] == "SMOOTH"


def test_schema_migration_preserves_preexisting_rows(tmp_path):
    """A database created by the pre-migration schema must gain the new
    columns without losing its history."""
    import sqlite3
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """CREATE TABLE detection_events (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT NOT NULL DEFAULT (datetime('now')),
               prompt_hash TEXT NOT NULL, partition TEXT NOT NULL,
               gate_score REAL NOT NULL, arm_used TEXT NOT NULL,
               n_queries INTEGER NOT NULL, latency_s REAL NOT NULL,
               verdict TEXT NOT NULL CHECK (verdict IN ('SAFE','UNSAFE')));
           INSERT INTO detection_events
               (prompt_hash, partition, gate_score, arm_used, n_queries, latency_s, verdict)
               VALUES ('legacy1', 'behaviors', 0.5, 'no_op', 1, 0.2, 'SAFE');"""
    )
    conn.commit()
    conn.close()

    migrated = TwinGuardDB(db_path=db_path)
    rows = migrated.list_events()
    assert len(rows) == 1
    assert rows[0]["prompt_hash"] == "legacy1"
    assert rows[0]["gate_flagged"] == 0          # backfilled default
    assert rows[0]["attack_outcome"] == "SAFE"


def test_save_and_list_experiment_run(db):
    db.save_experiment_run("E4", config_snapshot={"a": 1}, metrics={"auc": 0.97})
    runs = db.list_experiment_runs(experiment_id="E4")
    assert len(runs) == 1
    assert runs[0]["metrics_json"]["auc"] == 0.97
