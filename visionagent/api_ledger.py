"""Durable, conservative DeepSeek experiment budget in CNY."""
import json
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from .storage import timestamp

CATEGORIES = {"pilot": 3, "benchmark": 15, "ablation": 7, "debug": 5}
# Peak CNY per 1M tokens, reviewed 2026-11-27.
PEAK = (0.04, 2.0, 8.0)
SCOPE = ContextVar("api_audit_scope", default=(None, None))


@contextmanager
def usage_scope(task_id=None, case_id=None):
    token = SCOPE.set((task_id, case_id))
    try:
        yield
    finally:
        SCOPE.reset(token)


def estimate_input(messages, tools):
    packet = json.loads(json.dumps([messages, tools], ensure_ascii=False))
    images = 0
    for message in packet[0]:
        if isinstance(message.get("content"), list):
            for item in message["content"]:
                if item.get("type") == "image_url":
                    item["image_url"] = {}
                    images += 1
    # UTF-8 byte count plus fixed protocol and per-image allowances.
    return len(json.dumps(packet, ensure_ascii=False).encode()) + 128 + images * 8192


def cny_usage(usage):
    inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if inputs is None or outputs is None:
        return None
    hit = min(inputs, usage.get("prompt_cache_hit_tokens") or 0)
    prices = PEAK
    return round((hit * prices[0] + (inputs - hit) * prices[1] + outputs * prices[2]) / 1_000_000, 9)


class BudgetExhausted(ValueError):
    pass


class Ledger:
    def __init__(self, path, category):
        self.path = Path(path)
        self.category = category
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, vendor_id TEXT, category TEXT NOT NULL, case_id TEXT,
                task_id TEXT, provider TEXT NOT NULL, model TEXT NOT NULL, opened_at TEXT NOT NULL,
                input_estimate INTEGER NOT NULL, max_output INTEGER NOT NULL, retry INTEGER NOT NULL,
                reserved_cny REAL NOT NULL, charged_cny REAL NOT NULL, state TEXT NOT NULL, usage TEXT
            )""")

    def reserve(self, endpoint, messages, tools, max_output, retry):
        if not endpoint.deepseek or endpoint.model != "deepseek-flash":
            raise BudgetExhausted("The experiment ledger has verified pricing for official DeepSeek Flash only.")
        inputs = estimate_input(messages, tools)
        amount = round((inputs * PEAK[1] + max_output * PEAK[2]) / 1_000_000, 9)
        task, case = SCOPE.get()
        ident = uuid4().hex
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            total, category = db.execute("""SELECT COALESCE(SUM(charged_cny), 0),
                COALESCE(SUM(CASE WHEN category=? THEN charged_cny ELSE 0 END), 0) FROM requests""",
                (self.category,)).fetchone()
            if total + amount > 30 or category + amount > CATEGORIES[self.category]:
                raise BudgetExhausted("The experiment would exceed its allocated DeepSeek budget.")
            db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (ident, None, self.category, case, task, "deepseek", endpoint.model, timestamp(),
                        inputs, max_output, retry, amount, amount, "reserved", None))
        return ident

    def finish(self, ident, vendor_id, usage, state):
        amount = cny_usage(usage)
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("""UPDATE requests SET vendor_id=?, usage=?, state=?,
                charged_cny=COALESCE(?,reserved_cny) WHERE id=?""",
                       (vendor_id, json.dumps(usage) if usage else None, state, amount, ident))

    def summary(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            records = [dict(row) for row in db.execute("SELECT * FROM requests ORDER BY opened_at, id")]
        tokens = Counter()
        spend = Counter()
        for row in records:
            row["usage"] = json.loads(row["usage"]) if row["usage"] else None
            for key, value in (row["usage"] or {}).items():
                if key.endswith("_tokens") and value is not None:
                    tokens[key] += value
            spend[row["category"]] += row["charged_cny"]
        total = round(sum(spend.values()), 9)
        return {"currency": "CNY", "pricing": "peak upper bound, 2026-11-27", "ceiling_cny": 30,
                "estimated_or_reserved_cny": total, "remaining_cny": round(30 - total, 9),
                "requests": len(records), "with_metered_usage": sum(bool(row["usage"]) for row in records),
                "estimated_tokens": dict(tokens), "categories_cny": dict(spend), "entries": records}
