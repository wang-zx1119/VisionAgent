import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .profiling import measure


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


TERMINAL = {"completed", "failed", "cancelled"}


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.blobs = self.root / "artifacts"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "studio.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                    prompt TEXT NOT NULL, input_ids TEXT NOT NULL, status TEXT NOT NULL,
                    provider TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    answer TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id),
                    type TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS event_task ON events(task_id, id);
                CREATE INDEX IF NOT EXISTS session_task ON tasks(session_id, created_at);
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                    task_id TEXT REFERENCES tasks(id), name TEXT NOT NULL, mime TEXT NOT NULL,
                    kind TEXT NOT NULL, size INTEGER NOT NULL, created_at TEXT NOT NULL
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
            if "dispatch" not in columns:
                db.execute("ALTER TABLE tasks ADD COLUMN dispatch TEXT")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def query(self, sql: str, *params) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, params)]

    def session(self, session_id: str) -> dict | None:
        rows = self.query("SELECT * FROM sessions WHERE id=?", session_id)
        return rows[0] if rows else None

    def sessions(self) -> list[dict]:
        return self.query("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 100")

    def create_session(self, title: str) -> dict:
        ident = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES(?,?,?)", (ident, title, timestamp()))
        return self.session(ident)

    def rename_session(self, session_id: str, title: str) -> dict:
        with self.connect() as db:
            db.execute("UPDATE sessions SET title=? WHERE id=?", (title, session_id))
        return self.session(session_id)

    def create_task(self, session_id: str, prompt: str, inputs: list[str], provider: str,
                    dispatch: dict | None = None) -> dict:
        ident = uuid4().hex
        now = timestamp()
        with self.connect() as db:
            db.execute(
                """INSERT INTO tasks (id,session_id,prompt,input_ids,status,provider,created_at,updated_at,dispatch)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (ident, session_id, prompt, json.dumps(inputs), "pending", provider, now, now,
                 json.dumps(dispatch,ensure_ascii=False) if dispatch else None),
            )
            self._event(db, ident, "status", {"status": "pending"})
        return self.task(ident)

    @staticmethod
    def _task(row: dict) -> dict:
        row["input_ids"] = json.loads(row["input_ids"])
        row["dispatch"] = json.loads(row["dispatch"]) if row["dispatch"] else None
        return row

    def task(self, task_id: str) -> dict | None:
        rows = self.query("SELECT * FROM tasks WHERE id=?", task_id)
        return self._task(rows[0]) if rows else None

    def history(self, session_id: str, limit: int = 100) -> list[dict]:
        rows = self.query(
            "SELECT * FROM tasks WHERE session_id=? ORDER BY created_at DESC LIMIT ?", session_id, limit
        )
        return [self._task(row) for row in rows]

    def transition(self, task_id: str, status: str, *, answer: str | None = None, error: str | None = None) -> bool:
        previous = {
            "running": ("pending", "pending"),
            "completed": ("running", "running"),
            "failed": ("pending", "running"),
            "cancelled": ("pending", "running", "paused"),
            "paused": ("pending", "running"),
            "pending": ("paused", "failed", "cancelled", "completed"),
        }[status]
        with self.connect() as db:
            placeholders = ",".join("?" for _ in previous)
            changed = db.execute(
                f"""UPDATE tasks SET status=?, updated_at=?, answer=?, error=?
                    WHERE id=? AND status IN ({placeholders})""",
                (status, timestamp(), answer, error, task_id, *previous),
            ).rowcount
            if changed:
                self._event(db, task_id, "status", {"status": status, "answer": answer, "error": error})
        return bool(changed)

    def recover(self) -> None:
        for row in self.query("SELECT * FROM tasks WHERE status IN ('pending','running')"):
            if row["dispatch"] or row["provider"] == "live":
                self.transition(row["id"], "paused", error="The worker restarted. Resume to continue from the last checkpoint.")
            else:
                self.transition(row["id"], "failed", error="The worker restarted before execution finished.")

    @staticmethod
    def _event(db, task_id: str, kind: str, data: dict) -> None:
        db.execute(
            "INSERT INTO events(task_id,type,payload,created_at) VALUES(?,?,?,?)",
            (task_id, kind, json.dumps(data, ensure_ascii=False, allow_nan=False), timestamp()),
        )

    def event(self, task_id: str, kind: str, data: dict) -> bool:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row["status"] != "running":
                return False
            self._event(db, task_id, kind, data)
        return True

    def events(self, task_id: str, after: int = 0) -> list[dict]:
        rows = self.query(
            "SELECT * FROM events WHERE task_id=? AND id>? ORDER BY id LIMIT 250", task_id, after
        )
        for row in rows:
            row["payload"] = json.loads(row["payload"])
        return rows

    def put(self, session_id: str, task_id: str | None, name: str, mime: str, kind: str, content: bytes) -> dict:
        ident = uuid4().hex
        path = self.blobs / ident
        try:
            # An unpublished UUID is unreachable through the artifact index. Keep disk I/O outside the write lock.
            with measure("artifact_write_ms"):
                path.write_bytes(content)
            with self.connect() as db:
                if task_id:
                    db.execute("BEGIN IMMEDIATE")
                    row = db.execute(
                        "SELECT status,session_id FROM tasks WHERE id=?", (task_id,)
                    ).fetchone()
                    if row is None or row["status"] != "running" or row["session_id"] != session_id:
                        raise ValueError("Task is no longer running.")
                db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?,?,?,?)", (
                    ident, session_id, task_id, name, mime, kind, len(content), timestamp(),
                ))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return self.artifact(session_id, ident)

    def artifact(self, session_id: str, ident: str) -> dict | None:
        rows = self.query(
            "SELECT * FROM artifacts WHERE id=? AND session_id=?", ident, session_id
        )
        if not rows:
            return None
        item = rows[0]
        item["url"] = f"/api/sessions/{session_id}/artifacts/{ident}"
        return item

    def artifacts(self, session_id: str, limit: int = 1000) -> list[dict]:
        rows = self.query("SELECT * FROM artifacts WHERE session_id=? ORDER BY created_at DESC LIMIT ?", session_id, limit)
        for item in rows:
            item["url"] = f"/api/sessions/{session_id}/artifacts/{item['id']}"
        return rows
