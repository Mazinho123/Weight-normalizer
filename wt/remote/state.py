"""SQLite is the durable queue for a single operator deployment."""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


class Conflict(ValueError):
    pass


class State:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "workspaces.sqlite"
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                    expires INTEGER NOT NULL, quota_bytes INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, workspace TEXT REFERENCES workspaces ON DELETE CASCADE,
                    repo TEXT, revision TEXT, quant TEXT, source TEXT,
                    status TEXT, detail TEXT DEFAULT '', size INTEGER, sha256 TEXT,
                    scratch_bytes INTEGER, cleanup_required INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS jobs_workspace ON jobs(workspace);
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def create(self, owner, hours, quota_bytes, max_bookings):
        workspace = uuid4().hex
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT count(*) FROM workspaces").fetchone()[0] >= max_bookings:
                raise Conflict("All workspace slots are booked.")
            db.execute("INSERT INTO workspaces VALUES(?,?,?,?)",
                       (workspace, owner, int(time.time()) + hours * 3600, quota_bytes))
        return self.lookup(workspace, owner)

    def lookup(self, workspace, owner):
        with self.connection() as db:
            row = db.execute("SELECT * FROM workspaces WHERE id=? AND owner=? AND expires>?",
                             (workspace, owner, time.time())).fetchone()
        if not row:
            raise KeyError("Workspace unavailable.")
        return dict(row)

    def submit(self, workspace, owner, source, quant):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT id FROM workspaces WHERE id=? AND owner=? AND expires>?",
                              (workspace, owner, time.time())).fetchone():
                raise KeyError("Workspace unavailable.")
            existing = db.execute("""
                SELECT id FROM jobs WHERE workspace=? AND repo=? AND revision=? AND quant=?
                AND status IN ('queued','running','ready')""",
                (workspace, source["repo"], source["revision"], quant)).fetchone()
            if existing:
                return existing["id"]
            if db.execute("SELECT 1 FROM jobs WHERE workspace=? AND (status IN ('queued','running') OR cleanup_required=1)",
                          (workspace,)).fetchone():
                raise Conflict("Wait for the active build or its cleanup in this workspace.")
            job = uuid4().hex
            db.execute("""INSERT INTO jobs(id,workspace,repo,revision,quant,source,status)
                          VALUES(?,?,?,?,?,?,'queued')""",
                       (job, workspace, source["repo"], source["revision"], quant, json.dumps(source)))
        return job

    def jobs(self, workspace):
        with self.connection() as db:
            return [dict(row) for row in db.execute("""
                SELECT id,repo,revision,quant,status,detail,size,sha256,scratch_bytes FROM jobs
                WHERE workspace=? ORDER BY rowid""", (workspace,))]

    def expire(self, workspace):
        with self.connection() as db:
            db.execute("UPDATE workspaces SET expires=0 WHERE id=?", (workspace,))

    def expired(self):
        with self.connection() as db:
            return [row[0] for row in db.execute("""SELECT id FROM workspaces WHERE expires<=?
                AND NOT EXISTS(SELECT 1 FROM jobs WHERE workspace=workspaces.id AND status='running')""",
                (time.time(),))]

    def active(self, workspace):
        with self.connection() as db:
            return db.execute("SELECT 1 FROM workspaces WHERE id=? AND expires>?",
                              (workspace, time.time())).fetchone() is not None

    def forget(self, workspace):
        with self.connection() as db:
            db.execute("DELETE FROM workspaces WHERE id=? AND expires<=?", (workspace, time.time()))

    def take(self):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT j.*, w.quota_bytes,w.expires FROM jobs j JOIN workspaces w
                ON w.id=j.workspace WHERE j.status='queued' AND w.expires>? ORDER BY j.rowid LIMIT 1""",
                             (time.time(),)).fetchone()
            if row:
                db.execute("UPDATE jobs SET status='running' WHERE id=?", (row["id"],))
                return dict(row)

    def finish(self, job, status, detail="", size=None, sha256=None, scratch_bytes=None):
        with self.connection() as db:
            db.execute("UPDATE jobs SET status=?,detail=?,size=?,sha256=?,scratch_bytes=?,cleanup_required=? WHERE id=?",
                       (status, detail, size, sha256, scratch_bytes, int(status == "failed"), job))

    def interrupted(self):
        with self.connection() as db:
            db.execute("""UPDATE jobs SET status='failed',cleanup_required=1,
                detail='Worker restarted. Resubmit to retry.' WHERE status='running'""")

    def pending_cleanup(self):
        with self.connection() as db:
            return [(r["id"], r["workspace"]) for r in db.execute(
                "SELECT id,workspace FROM jobs WHERE cleanup_required=1")]

    def cleaned(self, job):
        with self.connection() as db:
            db.execute("UPDATE jobs SET cleanup_required=0 WHERE id=?", (job,))

