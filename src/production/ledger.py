"""Append-only, hash-chained logs (predictions, outcomes, governance actions).

Each line is one JSON entry. Its hash covers its own content AND the hash of
the line before it, so changing, deleting or reordering any earlier line
breaks every hash after it. `verify()` finds the first broken link.

This proves internal consistency, not the time itself: someone who rewrites
the whole file can rebuild a valid chain. In a bank the chain head is
written somewhere the model team cannot edit (a WORM store or a ticketing
system); here, `head()` prints the value to record externally.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
        return out

    @staticmethod
    def _entry_hash(prev_hash: str, body: dict) -> str:
        return sha256(prev_hash + canonical(body))

    def head(self) -> str:
        e = self.entries()
        return e[-1]["hash"] if e else GENESIS

    def append(self, kind: str, payload: dict, now: str | None = None) -> dict:
        ok, bad, _ = self.verify()
        if not ok:
            raise RuntimeError(f"{self.path.name}: chain is broken at entry {bad}; refusing to append")
        entries = self.entries()
        prev = entries[-1]["hash"] if entries else GENESIS
        body = {"seq": len(entries), "logged_at_utc": now or utc_now(), "kind": kind, "payload": payload}
        entry = {**body, "prev_hash": prev, "hash": self._entry_hash(prev, body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(canonical(entry) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    def verify(self) -> tuple[bool, int | None, int]:
        """(ok, first broken seq or None, number of entries)."""
        prev = GENESIS
        entries = self.entries()
        for i, e in enumerate(entries):
            body = {k: e.get(k) for k in ("seq", "logged_at_utc", "kind", "payload")}
            if e.get("seq") != i or e.get("prev_hash") != prev or e.get("hash") != self._entry_hash(prev, body):
                return False, i, len(entries)
            prev = e["hash"]
        return True, None, len(entries)
