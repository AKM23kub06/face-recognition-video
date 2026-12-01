"""SQLite storage for known people and their face embeddings."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from .engine import Gallery

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FACES_DIR = DATA_DIR / "faces"
DB_PATH = DATA_DIR / "faces.db"


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(exist_ok=True)
    FACES_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            embedding BLOB NOT NULL,
            thumb TEXT NOT NULL
        );
    """)
    return con


def get_or_create_person(con: sqlite3.Connection, name: str) -> int:
    row = con.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
    if row:
        return row["id"]
    cur = con.execute("INSERT INTO people (name) VALUES (?)", (name,))
    con.commit()
    return cur.lastrowid


def add_face(con: sqlite3.Connection, person_id: int, embedding: np.ndarray, thumb: str) -> None:
    con.execute("INSERT INTO faces (person_id, embedding, thumb) VALUES (?, ?, ?)",
                (person_id, embedding.astype(np.float32).tobytes(), thumb))
    con.commit()


def list_people(con: sqlite3.Connection) -> list[dict]:
    rows = con.execute("""
        SELECT p.id, p.name, COUNT(f.id) AS photos, MIN(f.thumb) AS thumb
        FROM people p LEFT JOIN faces f ON f.person_id = p.id
        GROUP BY p.id ORDER BY p.name
    """).fetchall()
    return [dict(r) for r in rows]


def delete_person(con: sqlite3.Connection, person_id: int) -> list[str]:
    thumbs = [r["thumb"] for r in con.execute("SELECT thumb FROM faces WHERE person_id = ?", (person_id,))]
    con.execute("DELETE FROM people WHERE id = ?", (person_id,))
    con.commit()
    return thumbs


def load_gallery(con: sqlite3.Connection) -> Gallery:
    rows = con.execute("SELECT f.embedding, p.id, p.name FROM faces f JOIN people p ON p.id = f.person_id").fetchall()
    if not rows:
        return Gallery([], [], np.zeros((0, 128), dtype=np.float32))
    emb = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    return Gallery([r["name"] for r in rows], [r["id"] for r in rows], emb)
