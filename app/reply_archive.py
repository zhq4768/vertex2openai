"""Local completed replies. Only visible text and its stream positions are stored."""
import json
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path

from runtime_state import STATE_DIR

ARCHIVE_PATH = Path(STATE_DIR) / "reply_archive.db"


def save_reply(stream_id, created_at, model, status, days, chunks):
    chars = sum(map(len, chunks))
    if not chars:
        return
    packed = zlib.compress(json.dumps(chunks, ensure_ascii=False).encode("utf-8"))
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE_PATH.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(ARCHIVE_PATH)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS replies (
            id TEXT NOT NULL, created_at REAL NOT NULL, model TEXT NOT NULL,
            status TEXT NOT NULL, content_chars INTEGER NOT NULL, expires REAL NOT NULL,
            body BLOB NOT NULL, PRIMARY KEY (id, created_at))""")
        db.execute("CREATE INDEX IF NOT EXISTS reply_expiry ON replies(expires)")
        now = time.time()
        db.execute("DELETE FROM replies WHERE expires <= ?", (now,))
        db.execute("INSERT OR REPLACE INTO replies VALUES (?,?,?,?,?,?,?)",
                   (stream_id, created_at, model, status, chars, now + days * 86400, packed))


def _open_existing():
    # mode=rw avoids creating an empty file just because someone opened the panel.
    return sqlite3.connect(ARCHIVE_PATH.resolve().as_uri() + "?mode=rw", uri=True)


def list_replies():
    if not ARCHIVE_PATH.is_file():
        return []
    with closing(_open_existing()) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""SELECT id, created_at, model, status, content_chars FROM replies
                             WHERE expires > ? ORDER BY created_at DESC""", (time.time(),))
        return [dict(row, archived=True) for row in rows]


def read_reply(stream_id, created_at, start):
    if not ARCHIVE_PATH.is_file():
        return None
    sql = "SELECT created_at, status, body FROM replies WHERE id=? AND expires>?"
    args = [stream_id, time.time()]
    if created_at is not None:
        sql += " AND created_at=?"
        args.append(created_at)
    with closing(_open_existing()) as db:
        row = db.execute(sql + " ORDER BY created_at DESC LIMIT 1", args).fetchone()
    if row is None:
        return None
    stamp, status, body = row
    chunks = json.loads(zlib.decompress(body))
    return {"created_at": stamp, "status": status, "text": "".join(chunks[start:]),
            "next": max(start, len(chunks)), "done": True, "archived": True}


def prune():
    if ARCHIVE_PATH.is_file():
        with closing(_open_existing()) as db, db:
            db.execute("DELETE FROM replies WHERE expires <= ?", (time.time(),))
