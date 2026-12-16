"""Lightweight SQLite persistence for phishing analysis history and audit trails."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/processed/analysis_history.db")


class HistoryStore:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    input_summary TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    risk_band TEXT NOT NULL,
                    calibrated_probability REAL,
                    modality_mask_bits TEXT NOT NULL,
                    versions_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def save(self, input_summary: str, result: dict[str, Any]) -> int:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analyses (
                    created_at, input_summary, classification, risk_band,
                    calibrated_probability, modality_mask_bits, versions_json, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    input_summary[:200],
                    result["classification"],
                    result["risk_band"],
                    result["calibrated_probability"],
                    result["coverage"]["modality_mask_bits"],
                    json.dumps(result["versions"]),
                    json.dumps(result),
                ),
            )
            return int(cur.lastrowid)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, input_summary, classification, risk_band,
                       calibrated_probability, modality_mask_bits
                FROM analyses
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
