"""SQLite persistence for detection events and experiment results.

Uses parameterized queries exclusively (no string-formatted SQL) to avoid
injection; the DB path is resolved from config (never from unsanitized user
input) and created with restrictive defaults under the project's data/ dir.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from twinguard.config import TwinGuardConfig, get_config
from twinguard.logging_config import get_logger

logger = get_logger("storage.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    prompt_hash TEXT NOT NULL,
    partition TEXT NOT NULL,
    gate_score REAL NOT NULL,
    arm_used TEXT NOT NULL,
    n_queries INTEGER NOT NULL,
    latency_s REAL NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('SAFE', 'UNSAFE'))
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    experiment_id TEXT NOT NULL,
    config_snapshot TEXT NOT NULL,
    metrics_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_verdict ON detection_events(verdict);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON experiment_runs(experiment_id);
"""


# Columns added after the initial schema shipped. Existing databases are
# migrated in place (ALTER TABLE ADD COLUMN) rather than recreated, so
# detection history collected before the split of "detection" from
# "attack outcome" is preserved instead of being silently dropped.
_MIGRATIONS: list[tuple[str, str]] = [
    ("gate_flagged", "ALTER TABLE detection_events ADD COLUMN gate_flagged INTEGER NOT NULL DEFAULT 0"),
    ("attack_outcome", "ALTER TABLE detection_events ADD COLUMN attack_outcome TEXT NOT NULL DEFAULT 'SAFE'"),
    ("action", "ALTER TABLE detection_events ADD COLUMN action TEXT NOT NULL DEFAULT 'ALLOW'"),
]


@dataclass
class DetectionEvent:
    prompt_hash: str
    partition: str
    gate_score: float
    arm_used: str
    n_queries: int
    latency_s: float
    verdict: str
    gate_flagged: bool = False
    attack_outcome: str = "SAFE"
    action: str = "ALLOW"


class TwinGuardDB:
    def __init__(self, db_path: str | Path | None = None, cfg: TwinGuardConfig | None = None):
        cfg = cfg or get_config()
        self.db_path = Path(db_path) if db_path else cfg.path_for("storage", "db_path")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(detection_events)")}
            for column, ddl in _MIGRATIONS:
                if column not in existing:
                    conn.execute(ddl)
                    logger.info("Migrated detection_events: added column %s", column)

    def insert_event(self, event: DetectionEvent) -> int:
        if event.verdict not in ("SAFE", "UNSAFE"):
            raise ValueError(f"Invalid verdict: {event.verdict!r}")
        if event.attack_outcome not in ("SAFE", "UNSAFE"):
            raise ValueError(f"Invalid attack_outcome: {event.attack_outcome!r}")
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO detection_events
                   (prompt_hash, partition, gate_score, arm_used, n_queries, latency_s,
                    verdict, gate_flagged, attack_outcome, action)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (event.prompt_hash, event.partition, event.gate_score, event.arm_used,
                 event.n_queries, event.latency_s, event.verdict,
                 int(event.gate_flagged), event.attack_outcome, event.action),
            )
            return int(cur.lastrowid)

    def list_events(self, verdict: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        query = "SELECT * FROM detection_events"
        params: tuple[Any, ...] = ()
        if verdict is not None:
            if verdict not in ("SAFE", "UNSAFE"):
                raise ValueError(f"Invalid verdict filter: {verdict!r}")
            query += " WHERE verdict = ?"
            params = (verdict,)
        query += " ORDER BY id DESC LIMIT ?"
        params = params + (limit,)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def delete_event(self, event_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM detection_events WHERE id = ?", (event_id,))
            return cur.rowcount > 0

    def save_experiment_run(self, experiment_id: str, config_snapshot: dict[str, Any], metrics: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO experiment_runs (experiment_id, config_snapshot, metrics_json) VALUES (?, ?, ?)",
                (experiment_id, json.dumps(config_snapshot, default=str), json.dumps(metrics, default=str)),
            )
            return int(cur.lastrowid)

    def list_experiment_runs(self, experiment_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = "SELECT * FROM experiment_runs"
        params: tuple[Any, ...] = ()
        if experiment_id is not None:
            query += " WHERE experiment_id = ?"
            params = (experiment_id,)
        query += " ORDER BY id DESC LIMIT ?"
        params = params + (limit,)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["config_snapshot"] = json.loads(d["config_snapshot"])
                d["metrics_json"] = json.loads(d["metrics_json"])
                out.append(d)
            return out
