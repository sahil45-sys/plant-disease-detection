import base64
import io
import sqlite3
from datetime import datetime, timezone

from PIL import Image
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = "scans.db"
THUMB_SIZE = (160, 160)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            name TEXT NOT NULL,
            species TEXT NOT NULL,
            severity TEXT NOT NULL,
            confidence REAL NOT NULL,
            rec TEXT NOT NULL,
            thumbnail TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- users ----

def create_user(username: str, password: str) -> int:
    """Returns the new user's id. Raises sqlite3.IntegrityError if the
    username is already taken."""
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
        (username, generate_password_hash(password), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    user_id = cur.lastrowid
    conn.close()
    return user_id


def verify_user(username: str, password: str):
    """Returns the user row (as a dict) if the username/password match,
    otherwise None."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    if row and check_password_hash(row["password_hash"], password):
        return dict(row)
    return None


def get_user_by_id(user_id: int):
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


# ---------------------------------------------------------------- scans ----

def make_thumbnail(image_bytes: bytes) -> str:
    """Returns a small base64-encoded JPEG thumbnail for storing alongside
    each scan record, so the History page can show a preview without
    keeping full-size images around."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail(THUMB_SIZE)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def save_scan(user_id: int, result: dict, image_bytes: bytes) -> int:
    thumbnail = make_thumbnail(image_bytes)
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO scans (user_id, created_at, name, species, severity, confidence, rec, thumbnail)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            user_id,
            datetime.now(timezone.utc).isoformat(),
            result["name"],
            result["species"],
            result["severity"],
            result["confidence"],
            result["rec"],
            thumbnail,
        ),
    )
    conn.commit()
    scan_id = cur.lastrowid
    conn.close()
    return scan_id


def get_history(user_id: int, limit: int = 50) -> list:
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM scans WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def delete_scan(user_id: int, scan_id: int) -> bool:
    """Deletes a single scan, scoped to the owning user so one account can't
    delete another's history. Returns True if a row was actually removed."""
    conn = get_connection()
    cur = conn.execute("DELETE FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def clear_history(user_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM scans WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


def get_stats(user_id: int) -> dict:
    conn = get_connection()
    total = conn.execute(
        "SELECT COUNT(*) AS c FROM scans WHERE user_id = ?", (user_id,)
    ).fetchone()["c"]

    by_disease = conn.execute(
        "SELECT name, COUNT(*) AS c FROM scans WHERE user_id = ? GROUP BY name ORDER BY c DESC",
        (user_id,),
    ).fetchall()

    by_severity = conn.execute(
        "SELECT severity, COUNT(*) AS c FROM scans WHERE user_id = ? GROUP BY severity",
        (user_id,),
    ).fetchall()

    conn.close()

    return {
        "total": total,
        "by_disease": [{"name": r["name"], "count": r["c"]} for r in by_disease],
        "by_severity": {r["severity"]: r["c"] for r in by_severity},
    }
