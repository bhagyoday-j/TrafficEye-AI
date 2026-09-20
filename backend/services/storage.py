"""Challan storage.

Every verified/rejected case produced by the pipeline is persisted as:

* a row in ``database/challans/challans.db`` (SQLite, stdlib only), and
* a human-readable JSON file ``database/challans/<CASE_ID>.json``.

When ``SUPABASE_URL`` / ``SUPABASE_KEY`` are configured the record is also
pushed to the prototype Postgres backend (best-effort, never fatal).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CHALLANS_DIR, CHALLAN_DB_PATH, Settings, settings as default_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS challans (
    case_id       TEXT PRIMARY KEY,
    track_id      INTEGER,
    vehicle_type  TEXT,
    plate         TEXT,
    violation     TEXT,
    gps           TEXT,
    time          TEXT,
    status        TEXT,
    proof         TEXT,
    crop          TEXT,
    plate_image   TEXT,
    proof_url     TEXT,
    crop_url      TEXT,
    frame_url     TEXT,
    plate_image_url TEXT,
    confidences   TEXT,
    helmet        TEXT,
    reasons       TEXT,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_challans_status ON challans(status);
CREATE INDEX IF NOT EXISTS idx_challans_plate ON challans(plate);
"""

JSON_COLUMNS = ("confidences", "helmet", "reasons")

#: Columns added after the first release; existing databases are migrated on open.
ADDED_COLUMNS = {
    "proof_url": "TEXT",
    "plate_image_url": "TEXT",
    "crop": "TEXT",
    "crop_url": "TEXT",
    "frame_url": "TEXT",
    # Officer review workflow: a challan is only enforceable once a human
    # approves it, so the decision and its author are part of the record.
    "reviewed_by": "TEXT",
    "reviewed_at": "TEXT",
    "review_note": "TEXT",
}


class ChallanStore:
    """Thread-safe SQLite store for challan records."""

    def __init__(self, db_path: Path | None = None, cfg: Settings | None = None, json_dir: Path | None = None) -> None:
        self.cfg = cfg or default_settings
        self.db_path = Path(db_path) if db_path else self.cfg.challan_db_path
        self.json_dir = Path(json_dir) if json_dir else CHALLANS_DIR
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        existing = {row["name"] for row in self._conn.execute("PRAGMA table_info(challans)")}
        for column, column_type in ADDED_COLUMNS.items():
            if column not in existing:
                self._conn.execute(f"ALTER TABLE challans ADD COLUMN {column} {column_type}")

    # -- id allocation -----------------------------------------------------
    def next_case_id(self) -> str:
        """Return the next sequential case id, e.g. ``CASE001``."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT COALESCE(MAX(CAST(SUBSTR(case_id, 5) AS INTEGER)), 0) AS n FROM challans WHERE case_id LIKE 'CASE%'"
            )
            n = int(cursor.fetchone()["n"]) + 1
        return f"CASE{n:03d}"

    # -- writes ------------------------------------------------------------
    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        """Insert or replace a record; also mirrors it to JSON and Supabase."""
        payload = self._serialise(record)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO challans (
                    case_id, track_id, vehicle_type, plate, violation, gps, time,
                    status, proof, crop, plate_image, proof_url, crop_url, frame_url, plate_image_url,
                    confidences, helmet, reasons, reviewed_by, reviewed_at, review_note
                ) VALUES (
                    :case_id, :track_id, :vehicle_type, :plate, :violation, :gps, :time,
                    :status, :proof, :crop, :plate_image, :proof_url, :crop_url, :frame_url, :plate_image_url,
                    :confidences, :helmet, :reasons, :reviewed_by, :reviewed_at, :review_note
                )
                ON CONFLICT(case_id) DO UPDATE SET
                    status=excluded.status,
                    plate=excluded.plate,
                    proof=excluded.proof,
                    crop=excluded.crop,
                    plate_image=excluded.plate_image,
                    proof_url=excluded.proof_url,
                    crop_url=excluded.crop_url,
                    frame_url=excluded.frame_url,
                    plate_image_url=excluded.plate_image_url,
                    confidences=excluded.confidences,
                    helmet=excluded.helmet,
                    reasons=excluded.reasons,
                    reviewed_by=excluded.reviewed_by,
                    reviewed_at=excluded.reviewed_at,
                    review_note=excluded.review_note
                """,
                payload,
            )
            self._conn.commit()

        self._write_json(payload)
        self._sync_supabase(payload)
        return record

    def review(self, case_id: str, decision: str, reviewer: str, note: str = "") -> dict[str, Any] | None:
        """Approve or reject a stored challan; ``None`` when the case is unknown.

        A challan is not enforceable until a human approves it, so the decision,
        its author and its timestamp are written back onto the record rather than
        replacing it.
        """
        current = self.get(case_id)
        if current is None:
            return None
        current = dict(current)
        current["status"] = "APPROVED" if decision == "approve" else "REJECTED"
        current["reviewed_by"] = reviewer
        current["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        current["review_note"] = note
        self.save(current)
        return current

    # -- reads -------------------------------------------------------------
    def get(self, case_id: str) -> dict[str, Any] | None:
        cursor = self._conn.execute("SELECT * FROM challans WHERE case_id = ?", (case_id,))
        row = cursor.fetchone()
        return self._deserialise(dict(row)) if row else None

    def list(self, limit: int = 100, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM challans"
        params: list[Any] = []
        if status:
            query += " WHERE status = ?"
            params.append(status.upper())
        query += " ORDER BY case_id ASC LIMIT ?"
        params.append(int(limit))
        cursor = self._conn.execute(query, params)
        return [self._deserialise(dict(row)) for row in cursor.fetchall()]

    def count(self, status: str | None = None) -> int:
        if status:
            cursor = self._conn.execute("SELECT COUNT(*) AS n FROM challans WHERE status = ?", (status.upper(),))
        else:
            cursor = self._conn.execute("SELECT COUNT(*) AS n FROM challans")
        return int(cursor.fetchone()["n"])

    def close(self) -> None:
        self._conn.close()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _serialise(record: dict[str, Any]) -> dict[str, Any]:
        payload = dict(record)
        # Columns the caller may omit (an AI-produced record has no reviewer).
        for column in ("reviewed_by", "reviewed_at", "review_note"):
            payload.setdefault(column, None)
        for column in JSON_COLUMNS:
            value = payload.get(column)
            payload[column] = json.dumps(value, default=str) if value is not None else None
        return payload

    @staticmethod
    def _deserialise(row: dict[str, Any]) -> dict[str, Any]:
        for column in JSON_COLUMNS:
            raw = row.get(column)
            if isinstance(raw, str) and raw:
                try:
                    row[column] = json.loads(raw)
                except json.JSONDecodeError:
                    pass
        return row

    def _write_json(self, payload: dict[str, Any]) -> None:
        target = self.json_dir / f"{payload['case_id']}.json"
        data = {k: v for k, v in payload.items()}
        for column in JSON_COLUMNS:
            if isinstance(data.get(column), str):
                try:
                    data[column] = json.loads(data[column])
                except json.JSONDecodeError:
                    pass
        target.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def _sync_supabase(self, payload: dict[str, Any]) -> None:
        if not (self.cfg.supabase_url and self.cfg.supabase_key):
            return
        try:  # pragma: no cover - optional integration
            from supabase import create_client

            client = create_client(self.cfg.supabase_url, self.cfg.supabase_key)
            client.table("challans").upsert(payload, on_conflict="case_id").execute()
        except Exception:
            # Supabase is an optional mirror; SQLite remains the source of truth.
            pass


_store_lock = threading.Lock()
_store: ChallanStore | None = None


def get_store() -> ChallanStore:
    """Shared read/write store (used by the API without loading ML weights)."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = ChallanStore()
    return _store
