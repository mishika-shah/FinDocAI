"""SQLite document history."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from . import config


def _connect():
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.STORAGE_DIR / "findocai.db", timeout=20)
    conn.execute("CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, "
                 "digest TEXT UNIQUE, created TEXT, analysis TEXT)")
    return conn


def find(digest):
    with closing(_connect()) as conn:
        row = conn.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone()
    return row[0] if row else None


def save(analysis, digest):
    with closing(_connect()) as conn, conn:
        cur = conn.execute("INSERT OR REPLACE INTO documents (name, digest, created, analysis) VALUES (?,?,?,?)",
                           (analysis["name"], digest, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            json.dumps(analysis)))
        return cur.lastrowid


def get(doc_id):
    with closing(_connect()) as conn:
        row = conn.execute("SELECT id, created, analysis FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not row:
        return None
    return {**json.loads(row[2]), "id": row[0], "created": row[1]}


def listing():
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT id, created, analysis FROM documents ORDER BY id").fetchall()
    out = []
    for doc_id, created, raw in rows:
        a = json.loads(raw)
        out.append({"id": doc_id, "created": created, "name": a["name"], "engine": a["engine"],
                    "stats": a["stats"], "aspects": a["aspects"]})
    return out


def delete(doc_id):
    with closing(_connect()) as conn, conn:
        return conn.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount > 0
