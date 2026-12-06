"""Persistencia SQLite (stdlib). Resumen y objetos consultables; datos pesados en disco."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    filename TEXT,
    source TEXT,
    width INTEGER, height INTEGER,
    nm_per_px REAL,
    n_objects INTEGER,
    n_anomalies INTEGER,
    quality REAL,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS objects (
    analysis_id TEXT NOT NULL,
    obj_id INTEGER NOT NULL,
    area_px INTEGER, eq_diameter REAL, circularity REAL, solidity REAL,
    aspect_ratio REAL, mean_intensity REAL, cx REAL, cy REAL,
    anomaly_score REAL, is_anomaly INTEGER,
    PRIMARY KEY (analysis_id, obj_id),
    FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_objects_analysis ON objects(analysis_id);
"""


@contextmanager
def conn():
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with conn() as c:
        c.executescript(SCHEMA)


def save_analysis(aid: str, filename: str, source: str, data: dict):
    s = data["summary"]
    with conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO analyses (id, filename, source, width, height, nm_per_px, n_objects, n_anomalies, quality, summary_json)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (aid, filename, source, data["width"], data["height"], data["nm_per_px"], s["count"],
             data["anomaly_summary"]["n_objects"] + data["anomaly_summary"]["n_regions"],
             data["quality"]["score"],
             json.dumps({k: v for k, v in s.items() if k != "histogram"}, default=float)),
        )
        c.execute("DELETE FROM objects WHERE analysis_id = ?", (aid,))
        c.executemany(
            "INSERT INTO objects VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(aid, o["id"], o["area_px"], o["eq_diameter"], o["circularity"], o["solidity"], o["aspect_ratio"],
              o["mean_intensity"], o["cx"], o["cy"], o["anomaly_score"], int(o["is_anomaly"])) for o in data["objects"]],
        )


def list_analyses(limit: int = 100):
    with conn() as c:
        rows = c.execute("SELECT * FROM analyses ORDER BY datetime(created_at) DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["summary"] = json.loads(d.pop("summary_json") or "{}")
        out.append(d)
    return out


def get_row(aid: str):
    with conn() as c:
        r = c.execute("SELECT * FROM analyses WHERE id = ?", (aid,)).fetchone()
    return dict(r) if r else None


def objects_rows(aid: str):
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM objects WHERE analysis_id = ? ORDER BY obj_id", (aid,))]


def delete_analysis(aid: str):
    with conn() as c:
        c.execute("DELETE FROM objects WHERE analysis_id = ?", (aid,))
        c.execute("DELETE FROM analyses WHERE id = ?", (aid,))
