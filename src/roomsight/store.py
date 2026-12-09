"""SQLite inventory: keyframes, items (named or still unknown), sightings and moves."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
  id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, ts REAL NOT NULL,
  reason TEXT, analyzed_at REAL
);
CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY,
  name TEXT,                       -- NULL while unknown
  status TEXT NOT NULL,            -- candidate | asked | named | ignored
  source TEXT,                     -- glance | human
  pf_label TEXT,                   -- what the prompt-free detector called it
  box TEXT,                        -- last image box [x1,y1,x2,y2], 1920x1080 frame pixels
  x REAL, y REAL, z REAL, surface TEXT,
  first_seen REAL, last_seen REAL, seen_count INTEGER DEFAULT 0,
  crop_path TEXT, answer TEXT, asked_at REAL, note TEXT
);
CREATE TABLE IF NOT EXISTS sightings (
  id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL REFERENCES items(id),
  frame_id INTEGER REFERENCES frames(id), ts REAL NOT NULL, box TEXT, conf REAL,
  x REAL, y REAL, z REAL, surface TEXT
);
CREATE TABLE IF NOT EXISTS moves (
  id INTEGER PRIMARY KEY, item_id INTEGER NOT NULL REFERENCES items(id), ts REAL NOT NULL,
  from_xyz TEXT, to_xyz TEXT, from_surface TEXT, to_surface TEXT
);
CREATE INDEX IF NOT EXISTS sightings_item ON sightings(item_id, ts);
"""

MOVE_MM = 250.0


@dataclass
class Item:
    id: int
    name: str | None
    status: str
    pf_label: str | None
    box: list[float] | None
    x: float | None
    y: float | None
    z: float | None
    surface: str | None
    seen_count: int
    last_seen: float | None
    crop_path: str | None


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.db:
            yield self.db

    # frames
    def add_frame(self, path: Path, ts: float, reason: str) -> int:
        with self.tx() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO frames(path, ts, reason) VALUES (?,?,?)",
                (str(path), ts, reason),
            )
            return int(cur.lastrowid or 0)

    def pending_frames(self, limit: int) -> list[sqlite3.Row]:
        # Newest first: if a run is cut short, the current state of the room matters most.
        return list(self.db.execute(
            "SELECT * FROM frames WHERE analyzed_at IS NULL ORDER BY ts DESC LIMIT ?", (limit,)))

    def mark_analyzed(self, frame_id: int) -> None:
        with self.tx() as db:
            db.execute("UPDATE frames SET analyzed_at=? WHERE id=?", (time.time(), frame_id))

    def skip_older_pending(self, keep_after: float) -> int:
        with self.tx() as db:
            cur = db.execute(
                "UPDATE frames SET analyzed_at=-1 WHERE analyzed_at IS NULL AND ts<?", (keep_after,))
            return cur.rowcount

    # items
    @staticmethod
    def _item(r: sqlite3.Row) -> Item:
        return Item(r["id"], r["name"], r["status"], r["pf_label"],
                    json.loads(r["box"]) if r["box"] else None, r["x"], r["y"], r["z"],
                    r["surface"], r["seen_count"], r["last_seen"], r["crop_path"])

    def items(self, statuses: tuple[str, ...] | None = None) -> list[Item]:
        if statuses:
            q = f"SELECT * FROM items WHERE status IN ({','.join('?' * len(statuses))}) ORDER BY id"
            return [self._item(r) for r in self.db.execute(q, statuses)]
        return [self._item(r) for r in self.db.execute("SELECT * FROM items ORDER BY id")]

    def item(self, item_id: int) -> Item | None:
        r = self.db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        return self._item(r) if r else None

    def vocabulary(self) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT name FROM items WHERE status='named' AND name IS NOT NULL ORDER BY name")]

    def new_candidate(self, pf_label: str, box: list[float], ts: float) -> int:
        with self.tx() as db:
            cur = db.execute(
                "INSERT INTO items(status, pf_label, box, first_seen, last_seen, seen_count)"
                " VALUES ('candidate',?,?,?,?,0)", (pf_label, json.dumps(box), ts, ts))
            return int(cur.lastrowid or 0)

    def new_named(self, name: str, box: list[float], ts: float, source: str) -> int:
        with self.tx() as db:
            cur = db.execute(
                "INSERT INTO items(name, status, source, box, first_seen, last_seen, seen_count)"
                " VALUES (?,'named',?,?,?,?,0)", (name, source, json.dumps(box), ts, ts))
            return int(cur.lastrowid or 0)

    def sighting(self, item_id: int, frame_id: int | None, ts: float, box: list[float],
                 conf: float, xyz: tuple[float, float, float] | None, surface: str | None) -> bool:
        """Record a sighting; returns True when it counts as a move."""
        it = self.item(item_id)
        moved = False
        x, y, z = xyz if xyz else (None, None, None)
        with self.tx() as db:
            db.execute(
                "INSERT INTO sightings(item_id, frame_id, ts, box, conf, x, y, z, surface)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (item_id, frame_id, ts, json.dumps(box), conf, x, y, z, surface))
            if it and xyz and it.x is not None and it.y is not None and it.z is not None:
                d = ((it.x - xyz[0]) ** 2 + (it.y - xyz[1]) ** 2 + (it.z - xyz[2]) ** 2) ** 0.5
                if d > MOVE_MM:
                    moved = True
                    db.execute(
                        "INSERT INTO moves(item_id, ts, from_xyz, to_xyz, from_surface, to_surface)"
                        " VALUES (?,?,?,?,?,?)",
                        (item_id, ts, json.dumps([it.x, it.y, it.z]), json.dumps(list(xyz)),
                         it.surface, surface))
            db.execute(
                "UPDATE items SET box=?, x=COALESCE(?,x), y=COALESCE(?,y), z=COALESCE(?,z),"
                " surface=COALESCE(?,surface), last_seen=MAX(COALESCE(last_seen,0),?),"
                " seen_count=seen_count+1 WHERE id=?",
                (json.dumps(box), x, y, z, surface, ts, item_id))
        return moved

    def set_named(self, item_id: int, name: str, source: str, answer: str | None = None) -> None:
        with self.tx() as db:
            db.execute("UPDATE items SET name=?, status='named', source=?, answer=COALESCE(?,answer)"
                       " WHERE id=?", (name, source, answer, item_id))

    def set_status(self, item_id: int, status: str, **cols: object) -> None:
        sets = ", ".join(f"{k}=?" for k in cols)
        with self.tx() as db:
            db.execute(f"UPDATE items SET status=?{', ' + sets if sets else ''} WHERE id=?",
                       (status, *cols.values(), item_id))

    def moves(self, item_id: int | None = None, limit: int = 50) -> list[sqlite3.Row]:
        if item_id is None:
            return list(self.db.execute(
                "SELECT m.*, i.name FROM moves m JOIN items i ON i.id=m.item_id"
                " ORDER BY m.ts DESC LIMIT ?", (limit,)))
        return list(self.db.execute(
            "SELECT m.*, i.name FROM moves m JOIN items i ON i.id=m.item_id WHERE item_id=?"
            " ORDER BY m.ts DESC LIMIT ?", (item_id, limit)))

    def counts(self) -> dict[str, int]:
        out = {r[0]: r[1] for r in self.db.execute(
            "SELECT status, COUNT(*) FROM items GROUP BY status")}
        out["frames"] = self.db.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        out["frames_pending"] = self.db.execute(
            "SELECT COUNT(*) FROM frames WHERE analyzed_at IS NULL").fetchone()[0]
        out["sightings"] = self.db.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
        return out
