"""Durable graph checkpoints and session-local result reuse."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .plans import GraphError, IDENTIFIER, kinds_for, map_artifacts
from .providers import ProviderError
from .storage import timestamp

TOOL_VERSION = "visionagent-0.4.0"


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


class Checkpoints:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS graph_plans (
                    task_id TEXT NOT NULL REFERENCES tasks(id),
                    version INTEGER NOT NULL, plan TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY(task_id, version)
                );
                CREATE TABLE IF NOT EXISTS graph_nodes (
                    seq INTEGER PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(id), node_id TEXT NOT NULL, version INTEGER NOT NULL,
                    state TEXT NOT NULL, fingerprint TEXT, payload TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS graph_node_task ON graph_nodes(task_id, node_id, seq);
                CREATE INDEX IF NOT EXISTS graph_node_cache ON graph_nodes(fingerprint, state);
                CREATE TABLE IF NOT EXISTS graph_api_budget (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id), calls INTEGER NOT NULL,
                    tokens INTEGER NOT NULL, estimated_cost REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS graph_controls (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id), pause INTEGER NOT NULL DEFAULT 0,
                    cancelled_nodes TEXT NOT NULL DEFAULT '[]'
                );
            """)

    def versions(self, task):
        rows = self.store.query("SELECT * FROM graph_plans WHERE task_id=? ORDER BY version", task)
        for row in rows:
            saved = json.loads(row["plan"])
            row["plan"], row["raw"] = saved["display"], saved["raw"]
        return rows

    def save_plan(self, task, graph, reason, changed=()):
        plan = graph.public()
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            status = db.execute("SELECT status FROM tasks WHERE id=?", (task,)).fetchone()
            if status["status"] != "running":
                raise GraphError("Task stopped before a plan could be saved.")
            version = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM graph_plans WHERE task_id=?", (task,)).fetchone()[0]
            saved = {"display": plan, "raw": graph.plan.model_dump(mode="json")}
            db.execute("INSERT INTO graph_plans VALUES(?,?,?,?,?)", (task, version, encode(saved), reason, timestamp()))
            self.store._event(db, task, "plan", {"version": version, "reason": reason, "plan": plan})
            self._invalidate(db, task, changed, version)
        return version

    def update(self, task, version, node, state, payload=None, fingerprint=None):
        payload = payload or {}
        body = {"node_id": node, "version": version, "state": state, **payload}
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT status FROM tasks WHERE id=?", (task,)).fetchone()
            if current["status"] != "running" and state != "invalidated":
                return False
            db.execute(
                """INSERT INTO graph_nodes(task_id,node_id,version,state,fingerprint,payload,created_at)
                   VALUES(?,?,?,?,?,?,?)""", (task, node, version, state, fingerprint, encode(payload), timestamp()),
            )
            # Node details are persisted in graph_nodes. The ordinary tool result stream already carries the full result.
            event = {key: value for key, value in body.items() if key not in {"result", "raw_result"}}
            self.store._event(db, task, "node", event)
            if state == "completed":
                self.store._event(db, task, "tool_result", {
                    "call_id": f"{node}:{version}", "name": payload["tool"], "result": payload["result"],
                    "elapsed_ms": payload["elapsed_ms"], "cached": payload.get("reused"),
                })
        return True

    @staticmethod
    def _decode(row):
        row["payload"] = json.loads(row["payload"])
        return row

    def latest(self, task):
        rows = self.store.query("""
            SELECT * FROM graph_nodes WHERE seq IN
              (SELECT MAX(seq) FROM graph_nodes WHERE task_id=? GROUP BY node_id)
            ORDER BY seq
        """, task)
        return {row["node_id"]: self._decode(row) for row in rows}

    def history(self, task):
        rows = self.store.query("SELECT * FROM graph_nodes WHERE task_id=? ORDER BY seq DESC LIMIT 300", task)
        history = defaultdict(list)
        for row in reversed(rows):
            decoded = self._decode(row)
            payload = decoded["payload"]
            # Full failed results remain available as artifacts and in the durable database.
            decoded["payload"] = {k: v for k, v in payload.items() if k not in {"result", "raw_result"}}
            history[decoded["node_id"]].append(decoded)
        return history

    def cache(self, session, fingerprint, task):
        rows = self.store.query("""
            SELECT graph_nodes.* FROM graph_nodes JOIN tasks ON tasks.id=graph_nodes.task_id
            WHERE tasks.session_id=? AND fingerprint=? AND state='completed' AND task_id<>?
            ORDER BY seq DESC LIMIT 1
        """, session, fingerprint, task)
        return self._decode(rows[0]) if rows else None

    def control(self, task):
        rows = self.store.query("SELECT pause,cancelled_nodes FROM graph_controls WHERE task_id=?", task)
        return (bool(rows[0]["pause"]), set(json.loads(rows[0]["cancelled_nodes"]))) if rows else (False, set())

    def command(self, task, *, pause=None, cancel=None, states=("pending", "running")):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            status = db.execute("SELECT status FROM tasks WHERE id=?", (task,)).fetchone()
            if status is None or status["status"] not in states:
                return False
            row = db.execute("SELECT pause,cancelled_nodes FROM graph_controls WHERE task_id=?", (task,)).fetchone()
            previous_pause = bool(row["pause"]) if row else False
            nodes = set(json.loads(row["cancelled_nodes"])) if row else set()
            if cancel:
                nodes.add(cancel)
            db.execute(
                """INSERT INTO graph_controls VALUES(?,?,?) ON CONFLICT(task_id) DO UPDATE
                   SET pause=excluded.pause,cancelled_nodes=excluded.cancelled_nodes""",
                (task, int(previous_pause if pause is None else pause), encode(sorted(nodes))),
            )
        return True

    def reserve_request(self, task, budget, tokens, worst_cost, max_cost):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM graph_api_budget WHERE task_id=?", (task,)).fetchone()
            calls = (row["calls"] if row else 0) + 1
            tokens += row["tokens"] if row else 0
            cost = (row["estimated_cost"] if row else 0) + (worst_cost or 0)
            if calls > budget.max_api_calls or tokens > budget.max_tokens:
                raise ProviderError("The workflow exhausted its API call or estimated token budget.")
            if max_cost is not None and cost > max_cost:
                raise ProviderError("The request would exceed the estimated API cost budget.")
            db.execute("""INSERT INTO graph_api_budget VALUES(?,?,?,?)
                          ON CONFLICT(task_id) DO UPDATE SET calls=excluded.calls,
                          tokens=excluded.tokens,estimated_cost=excluded.estimated_cost""", (task, calls, tokens, cost))

    def _invalidate(self, db, task, changed, version):
        payload = {"reason": "Explicit node replay or changed dependency."}
        for node in sorted(changed):
            db.execute("""INSERT INTO graph_nodes(task_id,node_id,version,state,payload,created_at)
                          VALUES(?,?,?,?,?,?)""", (task, node, version, "invalidated", encode(payload), timestamp()))
            self.store._event(db, task, "node", {"node_id": node, "version": version, "state": "invalidated", **payload})

    def resume(self, task, allowed, changed=(), version=0):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM tasks WHERE id=?", (task,)).fetchone()
            if row["status"] not in allowed:
                return False
            self._invalidate(db, task, changed, version)
            control = db.execute("SELECT cancelled_nodes FROM graph_controls WHERE task_id=?", (task,)).fetchone()
            if control:
                pending = set(json.loads(control["cancelled_nodes"])) - set(changed)
                db.execute("UPDATE graph_controls SET pause=0,cancelled_nodes=? WHERE task_id=?",
                           (encode(sorted(pending)), task))
            db.execute("UPDATE tasks SET status='pending', updated_at=?, answer=NULL, error=NULL WHERE id=?",
                       (timestamp(), task))
            self.store._event(db, task, "status", {"status": "pending", "answer": None, "error": None})
        return True

    def snapshot(self, task):
        versions = self.versions(task)
        session = self.store.task(task)["session_id"]
        nodes = self.latest(task)
        for node in nodes.values():
            payload = node["payload"]
            payload["inputs"] = [item for ident in payload.get("input_checksums", {})
                                 if (item := self.store.artifact(session, ident))]
            payload.pop("raw_result", None)
        return {"task_id": task, "versions": versions, "nodes": nodes, "history": self.history(task),
                "pausing": self.control(task)[0]}


def artifact_checksum(store, session, asset):
    item = store.artifact(session, asset) if IDENTIFIER.fullmatch(asset) else None
    if item is None:
        raise GraphError("Artifact is outside the current session or no longer exists.")
    path = store.blobs / asset
    if path.is_symlink() or not path.is_file() or path.stat().st_size != item["size"]:
        raise GraphError(f"Artifact {item['name']} is missing or its length has changed.")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(store, session, tool, arguments, profile, device, precision, backend, version_callback, verification):
    values = arguments.model_dump(mode="json")
    inputs = {}
    for field, value in values.items():
        if kinds_for(tool, field) is None:
            continue

        def fingerprint(ident):
            digest = artifact_checksum(store, session, ident)
            inputs[ident] = digest
            source = store.artifact(session, ident)
            if source["kind"] in {"dataset_data", "instances_data"}:
                raw = json.loads((store.blobs / ident).read_bytes())
                if source["kind"] == "dataset_data":
                    from .datasets import Dataset

                    samples = Dataset.model_validate(raw).samples
                    refs = {row.artifact_id for row in samples}
                    refs.update(a.mask_artifact_id for row in samples for a in row.annotations if a.mask_artifact_id)
                else:
                    refs = {row["mask_artifact_id"] for row in raw["instances"]}
                inputs.update({ref: artifact_checksum(store, session, ref) for ref in refs})
            # Retain IDs because downstream tools validate source identities, not just bytes.
            return {"id": ident, "sha256": digest}

        values[field] = map_artifacts(value, fingerprint)
    signature = {"tool": tool.id, "tool_version": TOOL_VERSION, "models": version_callback(tool, arguments),
                 "profile": profile, "device": device, "fp16": precision, "backend": backend, "args": values,
                 "input_checksums": inputs, "verification": verification}
    return hashlib.sha256(encode(signature).encode()).hexdigest(), inputs, signature


def verified_result(store, session, payload, profile):
    actual_profile = payload["result"]["data"].get("profile")
    if actual_profile is not None and actual_profile != profile:
        return False
    expected = payload.get("output_checksums")
    if expected is None:
        return False
    try:
        return all(artifact_checksum(store, session, ident) == digest for ident, digest in expected.items())
    except (GraphError, OSError):
        return False
