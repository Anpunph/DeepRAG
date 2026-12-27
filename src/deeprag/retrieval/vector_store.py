"""One SQLite writer, same reservation semantics as generation, variable-size inputs.

A committed success is also its vector shard. There is no gap between settling
usage and publishing the ordered bytes. Never deserialize external Python objects.
"""
import fcntl
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from deeprag.config import DensePlan
from deeprag.data.contracts import DataError, canonical, digest, outside_repo
from deeprag.generation.budget import WINDOW_SECONDS, Claim, RateWait

from .dense import DIM, matrix, sha


# Two platform-confirmed zero-usage decisions. The original pending rows and
# their reservations remain byte-identical in the audit trail.
ORIGINAL_PLAN = "97da712a57b9ca5b38c3a9136b1884a2144675bb8cebfa600e451a85cb40acd4"
CONFIRMED_ZERO = {
    51: "8ef9815d43bb712934f8d973b23ed400ed309e995ecb1e064d0ecc798b975153",
    52: "5e4af29db8ccb8a525d71ea2211236e0ad103b0423bd61bcb0cd6fc9985d151f",
}


class VectorStore:
    def __init__(self, folder: Path, identity: str, plan: DensePlan) -> None:
        if folder.absolute() != outside_repo(folder):
            raise DataError("UNSAFE_PATH")
        self.identity, self.plan = identity, plan
        marker, path = folder / "started", folder / "vectors.sqlite"
        if marker.is_symlink() or path.is_symlink():
            raise DataError("UNSAFE_PATH")
        fresh = not marker.exists()
        if fresh:
            if path.exists():
                raise DataError("ORPHAN_STORE")
            with marker.open("x") as f:
                f.write(identity)
        elif not path.is_file() or marker.read_text() != identity:
            raise DataError("WRONG_VECTOR_RUN")
        self.lock = marker.open()
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.db = db = sqlite3.connect(path, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        if fresh:
            with db:
                db.execute("CREATE TABLE run(id TEXT, started REAL, attempts INTEGER)")
                db.execute("INSERT INTO run VALUES(?,?,0)", (identity, time.time()))
                db.execute("""CREATE TABLE calls(
                    number INTEGER PRIMARY KEY, batch TEXT, role TEXT, keys TEXT, payload TEXT,
                    attempt INTEGER, started REAL, bound INTEGER, tokens INTEGER, state TEXT,
                    status INTEGER, cooldown REAL, elapsed REAL, fingerprint TEXT,
                    checksum TEXT, shard BLOB, seal TEXT, UNIQUE(batch, attempt))""")
        run = db.execute("SELECT * FROM run").fetchone()
        if not run or run["id"] != identity or run["attempts"] != db.execute(
                "SELECT count(*) FROM calls").fetchone()[0]:
            raise DataError("INVALID_CALL_CHECKPOINT")
        self.deadline = run["started"] + plan.deadline_seconds
        self.reconciled = identity == ORIGINAL_PLAN
        self.cache = {}
        self.events()

    def close(self) -> None:
        self.db.close()
        self.lock.close()

    def events(self) -> list[dict]:
        results, seen, prints = [], set(), set()
        for i, row in enumerate(self.db.execute("SELECT * FROM calls ORDER BY number"), 1):
            item = dict(row)
            blob, seal = item.pop("shard"), item.pop("seal")
            if item["state"] == "reserved":
                raise DataError("RECONCILIATION_REQUIRED")
            if (i != item["number"] or digest([self.identity, item]) != seal
                    or sha(blob) != item["checksum"]):
                raise DataError("CORRUPT_VECTOR_SHARD")
            if self.reconciled and i in CONFIRMED_ZERO:
                if seal != CONFIRMED_ZERO[i] or item["status"] != 429 or item["state"] != "pending":
                    raise DataError("WRONG_RECONCILIATION")
                item.update(state="retry", tokens=0, original_seal=seal,
                            original_state="pending", decision="owner_platform_zero_retry_allowed")
            keys = json.loads(item["keys"])
            if item["state"] == "success":
                if seen.intersection(keys) or len(set(keys)) != len(keys):
                    raise DataError("DUPLICATE_SETTLEMENT")
                seen.update(keys)
                self._publish(keys, blob)
                if item["fingerprint"]:
                    prints.add(item["fingerprint"])
            results.append(dict(item, keys=keys, shape=[len(keys), DIM], dtype="<f4"))
        if self.reconciled and len(results) < max(CONFIRMED_ZERO):
            raise DataError("MISSING_ORIGINAL_CHECKPOINT")
        if len(prints) > 1:
            raise DataError("MODEL_DRIFT")
        return results

    def _publish(self, keys: list, blob: bytes) -> None:
        values = matrix(np.frombuffer(blob, dtype="<f4").reshape(-1, DIM), len(keys))
        self.cache.update(zip(keys, values, strict=True))

    def reserve(self, batch: dict) -> Claim:
        p, db = self.plan, self.db
        now = time.time()
        if now >= self.deadline:
            raise DataError("DEADLINE_EXCEEDED")
        bound = batch["bound"]
        name = digest(batch)
        with db:
            db.execute("BEGIN IMMEDIATE")
            # Only already verified immutable receipts are excluded from unresolved holds.
            n, used, stopped, active, cooldown = db.execute("""
                SELECT count(*),coalesce(sum(tokens),0),
                       count(*) FILTER(WHERE state NOT IN ('success','reserved','retry')
                                AND NOT (? AND number IN (51,52))),
                       count(*) FILTER(WHERE state='reserved'),max(cooldown) FROM calls
                """, (self.reconciled,)).fetchone()
            if self.reconciled:
                used -= db.execute("SELECT sum(tokens) FROM calls WHERE number IN (51,52)").fetchone()[0]
            if stopped:
                raise DataError("RECONCILIATION_REQUIRED")
            last = db.execute("SELECT * FROM calls WHERE batch=? ORDER BY number DESC LIMIT 1",
                              (name,)).fetchone()
            confirmed = bool(last and self.reconciled and last["number"] in CONFIRMED_ZERO
                             and last["seal"] == CONFIRMED_ZERO[last["number"]])
            if last and ((last["state"] != "retry" and not confirmed) or last["attempt"] > p.max_retries):
                raise DataError("NO_REDISPATCH")
            if (n >= p.max_requests or used + bound > p.max_total_tokens
                    or not 0 < bound <= p.tpm or active >= 4):
                raise DataError("BUDGET_EXHAUSTED")
            if cooldown and cooldown > now:
                raise RateWait("BACKOFF", cooldown - now)
            recent, total, oldest = db.execute(
                "SELECT count(*),sum(bound),min(started) FROM calls WHERE started>?",
                (now - WINDOW_SECONDS,)).fetchone()
            if recent >= p.rpm or (total or 0) + bound > p.tpm:
                raise RateWait("LOCAL_RATE_LIMIT", oldest + WINDOW_SECONDS - now)
            attempt = 1 + (last["attempt"] if last else 0)
            db.execute("""INSERT INTO calls(number,batch,role,keys,payload,attempt,started,bound,
                       tokens,state) VALUES (?,?,?,?,?,?,?,?,?,'reserved')""",
                       (n + 1, name, batch["role"], canonical(batch["keys"]).decode(),
                        batch["payload"], attempt, now, bound, bound))
            db.execute("UPDATE run SET attempts=attempts+1")
            return Claim(n + 1, attempt, batch["payload"], self.identity, name)

    def finish(self, claim: Claim, state: str, status: int, tokens: int | None,
               elapsed: float, blob: bytes = b"", cooldown: float = 0, fingerprint: str = "") -> None:
        db = self.db
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM calls WHERE number=?", (claim.number,)).fetchone()
            if (not row or row["state"] != "reserved" or claim.run_digest != self.identity
                    or claim.sample != row["batch"] or claim.request_digest != row["payload"]):
                raise DataError("INVALID_SETTLEMENT")
            keys = json.loads(row["keys"])
            if tokens is None or not 0 <= tokens <= row["bound"]:
                state, blob = "pending", b""
                tokens = max(tokens or 0, row["bound"])
            if state == "success":
                matrix(np.frombuffer(blob, dtype="<f4").reshape(-1, DIM), len(keys))
                if fingerprint and db.execute("""SELECT 1 FROM calls WHERE fingerprint!=''
                        AND fingerprint!=?""", (fingerprint,)).fetchone():
                    state, blob = "MODEL_DRIFT", b""
            db.execute("""UPDATE calls SET state=?,status=?,tokens=?,elapsed=?,shard=?,
                       checksum=?,cooldown=?,fingerprint=? WHERE number=?""",
                       (state, status, tokens, elapsed, blob, sha(blob), cooldown, fingerprint,
                        claim.number))
            item = dict(db.execute("SELECT * FROM calls WHERE number=?", (claim.number,)).fetchone())
            del item["shard"], item["seal"]
            db.execute("UPDATE calls SET seal=? WHERE number=?",
                       (digest([self.identity, item]), claim.number))
        if state == "success":
            self._publish(keys, blob)
        elif state != "retry":
            raise DataError(state)
