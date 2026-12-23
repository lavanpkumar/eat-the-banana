"""Storage layer (§3.5). SQLite for local dev; the schema is the contract.

`checks.raw_probs` stores the pre-threshold distribution from day one, so the
abstention threshold can be re-tuned retrospectively against real traffic
without re-running inference (§3.5).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS produce_types (
    id TEXT PRIMARY KEY,
    display TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT NOT NULL,
    version TEXT NOT NULL,
    produce_id TEXT NOT NULL,
    manifest TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    eval_status TEXT NOT NULL,
    serving_enabled INTEGER NOT NULL,
    registered_at REAL NOT NULL,
    PRIMARY KEY (id, version)
);

CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    client_request_id TEXT,
    produce_id TEXT NOT NULL,
    model_id TEXT,
    model_version TEXT,
    image_uri TEXT,
    question TEXT,
    label TEXT,
    verdict TEXT NOT NULL,
    confidence REAL,
    raw_probs TEXT,
    abstained INTEGER NOT NULL DEFAULT 0,
    abstain_reason TEXT,
    quality_gate TEXT,
    produce_gate TEXT,
    latency_ms REAL,
    created_at REAL NOT NULL,
    retain_until REAL
);

CREATE UNIQUE INDEX IF NOT EXISTS checks_idempotency
    ON checks (device_id, client_request_id)
    WHERE client_request_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS checks_by_device ON checks (device_id, created_at DESC);

CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    check_id TEXT NOT NULL REFERENCES checks(id) ON DELETE CASCADE,
    was_correct INTEGER NOT NULL,
    corrected_label TEXT,
    note TEXT,
    model_id TEXT,
    model_version TEXT,
    confidence REAL,
    gates TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS produce_requests (
    id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    requested_text TEXT NOT NULL,
    resolved_produce_id TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_sets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    item_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    eval_set_id TEXT NOT NULL,
    metrics TEXT NOT NULL,
    confusion TEXT,
    threshold REAL,
    temperature REAL,
    created_at REAL NOT NULL
);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class Database:
    def __init__(self, path: str | Path = "var/produce.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    # --- helpers ----------------------------------------------------------

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        conn = self.connect()
        cur = conn.execute(sql, tuple(params))
        conn.commit()
        return cur

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return list(self.connect().execute(sql, tuple(params)).fetchall())

    def one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.connect().execute(sql, tuple(params)).fetchone()

    # --- produce catalog --------------------------------------------------

    def upsert_produce(self, produce_id: str, display: str, aliases: list[str]) -> None:
        self.execute(
            """INSERT INTO produce_types (id, display, aliases, created_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET display=excluded.display,
                                             aliases=excluded.aliases""",
            (produce_id, display, json.dumps(aliases), time.time()),
        )

    def produce_types(self) -> list[dict]:
        return [
            {
                "id": row["id"],
                "display": row["display"],
                "aliases": json.loads(row["aliases"]),
            }
            for row in self.query("SELECT * FROM produce_types ORDER BY display")
        ]

    # --- models -----------------------------------------------------------

    def register_model(self, manifest_json: dict) -> None:
        self.execute(
            """INSERT INTO models (id, version, produce_id, manifest, sha256,
                                   eval_status, serving_enabled, registered_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id, version) DO UPDATE SET
                   manifest=excluded.manifest,
                   eval_status=excluded.eval_status,
                   serving_enabled=excluded.serving_enabled""",
            (
                manifest_json["model_id"],
                manifest_json["version"],
                manifest_json["produce_ids"][0],
                json.dumps(manifest_json),
                manifest_json["artifact"]["sha256"],
                manifest_json["evaluation"]["status"],
                int(manifest_json["serving"]["enabled"]),
                time.time(),
            ),
        )

    # --- checks -----------------------------------------------------------

    def insert_check(self, row: dict) -> None:
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        self.execute(
            f"INSERT INTO checks ({columns}) VALUES ({placeholders})", tuple(row.values())
        )

    def find_by_client_request_id(self, device_id: str, client_request_id: str):
        return self.one(
            "SELECT * FROM checks WHERE device_id = ? AND client_request_id = ?",
            (device_id, client_request_id),
        )

    def get_check(self, check_id: str):
        return self.one("SELECT * FROM checks WHERE id = ?", (check_id,))

    def history(self, device_id: str, limit: int, cursor: float | None):
        if cursor is None:
            return self.query(
                "SELECT * FROM checks WHERE device_id = ? ORDER BY created_at DESC LIMIT ?",
                (device_id, limit),
            )
        return self.query(
            """SELECT * FROM checks WHERE device_id = ? AND created_at < ?
               ORDER BY created_at DESC LIMIT ?""",
            (device_id, cursor, limit),
        )

    def delete_check(self, check_id: str, device_id: str) -> str | None:
        row = self.one(
            "SELECT image_uri FROM checks WHERE id = ? AND device_id = ?",
            (check_id, device_id),
        )
        if row is None:
            return None
        self.execute("DELETE FROM checks WHERE id = ?", (check_id,))
        return row["image_uri"]

    def expired_images(self, now: float | None = None) -> list[sqlite3.Row]:
        return self.query(
            """SELECT id, image_uri FROM checks
               WHERE image_uri IS NOT NULL AND retain_until IS NOT NULL
                 AND retain_until <= ?""",
            (now if now is not None else time.time(),),
        )

    def clear_image_uri(self, check_id: str) -> None:
        self.execute(
            "UPDATE checks SET image_uri = NULL, retain_until = NULL WHERE id = ?",
            (check_id,),
        )
