"""Per-run atomic claims. Integer costs in 1e-10 CNY are nominal, never paid authorization."""

import asyncio
import json
import math
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Iterator

from deeprag.config import (
    B03_ROOT, B03_RUN, B03_SAMPLE, B04_RUN, B04_SCOPE, B04_SECONDS,
    BatchApproval, LLM, Settings, TrialApproval,
)
from deeprag.data.contracts import DataError, canonical, digest, outside_repo

UNITS = 10_000_000_000
WINDOW_SECONDS = 60
BLOCKING = ("AUTH_FAILED", "FORBIDDEN", "REDIRECT_DENIED", "FREE_QUOTA_EXHAUSTED",
            "RESPONSE_MODEL_MISMATCH", "DISPATCH_STOPPED", "DEADLINE_EXCEEDED")


class RateWait(DataError):
    def __init__(self, code: str, seconds: float) -> None:
        super().__init__(code)
        self.seconds = max(.001, seconds)


@dataclass(frozen=True)
class Usage:
    ordinary: int
    cached: int
    completion: int
    reasoning: int | None

    @property
    def prompt(self) -> int:
        return self.ordinary + self.cached

    @property
    def total(self) -> int:
        return self.prompt + self.completion


def usage_of(raw: object) -> Usage:
    """Missing cache details use the ordinary rate. Unsupported explicit writes fail closed."""
    try:
        prompt, output = raw["prompt_tokens"], raw["completion_tokens"]
        details = raw.get("prompt_tokens_details", {})
        hit = details.get("cached_tokens", 0)
        writes = [details.get(k, 0) for k in ("cache_write_tokens", "cache_creation_input_tokens")]
        writes.extend((details.get("cache_creation") or {}).values())
        if any(type(n) is not int or n != 0 for n in writes):
            raise ValueError
        reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
        values = [prompt, output, raw["total_tokens"], hit, raw.get("cached_tokens", hit)]
        if (any(type(n) is not int or not 0 <= n <= 2**31 for n in values)
                or hit > prompt or values[-1] != hit or raw["total_tokens"] != prompt + output
                or reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= output)):
            raise ValueError
        return Usage(prompt - hit, hit, output, reasoning)
    except (ValueError, KeyError, TypeError, AttributeError):
        raise DataError("INVALID_USAGE") from None


def _rate(price: float) -> int:
    return int(Decimal(str(price)) * (UNITS // 1_000_000))


def charge(model: LLM, usage: Usage) -> int:
    p = model.prices_cny_per_million
    counts = (usage.ordinary, usage.cached, usage.completion)
    if any(type(x) is not int or x < 0 for x in counts):
        raise DataError("INVALID_CHARGE")
    return sum(n * _rate(rate) for n, rate in zip(counts, (p.input, p.cached, p.output), strict=True))


def upper_bound(model: LLM) -> tuple[int, int]:
    p = model.prices_cny_per_million
    return (model.max_input_tokens + model.reserved_output,
            model.max_input_tokens * _rate(max(p.input, p.cached))
            + model.reserved_output * _rate(p.output))


@dataclass(frozen=True)
class Claim:
    number: int
    attempt: int
    request_digest: str
    run_digest: str
    sample: str


class CallLedger:
    """One database per run. Only normalized predictions may be checkpointed."""

    def __init__(self, folder: Path, config: Settings, manifest_digest: str,
                 *, create: bool = False, approval: TrialApproval | None = None,
                 requests: dict[str, str] | None = None, started: float | None = None) -> None:
        config.validate()
        if (outside_repo(folder) != folder.absolute() or not folder.is_dir()
                or not re.fullmatch("[a-f0-9]{64}", manifest_digest)):
            raise DataError("INVALID_CALL_RUN")
        self._lock = Lock()
        self._session = None
        self.config = config
        self.online = config.experiment.mode == "online"
        self.batch = self.online and config.experiment.protocol == "paired"
        self.read_only = self.online and approval is None
        self.approval = approval
        self.requests = MappingProxyType(dict(requests or {}))
        self.http_intervals: dict[int, tuple[int, int]] = {}
        if self.batch:
            if (digest(list(self.requests.items())) != B04_SCOPE or type(started) is not float
                    or not math.isfinite(started) or started > time.time()):
                raise DataError("INVALID_BATCH_SCOPE")
            self.started = started
            self.deadline = time.monotonic() + started + B04_SECONDS - time.time()
        elif requests is not None or started is not None:
            raise DataError("INVALID_TRIAL_MODE")
        if self.online:
            if folder != B03_ROOT / "runs" / (B04_RUN if self.batch else B03_RUN):
                raise DataError("INVALID_TRIAL_PATH")
            if create or approval is not None:
                self.check_trial()
        elif approval is not None:
            raise DataError("INVALID_TRIAL_MODE")
        self.path = folder.absolute() / ("online.sqlite" if self.online else "simulation.sqlite")
        stage = "B03-free-trial-v1" if self.online else "B02-simulation-v3"
        if self.batch:
            stage = "B04-paired-v1"
            manifest_digest = digest([manifest_digest, B04_SCOPE, started])
        self.binding = canonical({"run": folder.name, "manifest": manifest_digest,
                                  "stage": stage, **config.snapshot()})
        self.identity = digest([str(self.path), self.binding.decode()])
        if create:
            try:
                self.path.touch(mode=0o600, exist_ok=False)
            except FileExistsError:
                raise DataError("RUN_EXISTS") from None
        with self._transaction(create):
            pass

    def check_trial(self) -> None:
        if not self.online or type(self.approval) is not (BatchApproval if self.batch else TrialApproval):
            raise DataError("ONLINE_NOT_AUTHORIZED")
        self.config.validate()
        self.approval.check()

    def remaining(self) -> float:
        now = time.time()
        if now < self.started:
            return 0.
        return min(self.deadline - time.monotonic(), self.started + B04_SECONDS - now)

    def _batch_gate(self, db: sqlite3.Connection, sample: str, fingerprint: str) -> None:
        if self.remaining() <= 0:
            raise DataError("DEADLINE_EXCEEDED")
        if self.requests.get(sample) != fingerprint:
            raise DataError("UNAPPROVED_REQUEST")
        complete = set()
        for row in db.execute("SELECT sample, state, reason, dispatched FROM calls"):
            if row["state"] == "pending" or row["reason"] in BLOCKING:
                raise DataError("DISPATCH_STOPPED")
            if row["state"] in ("success", "failed") and row["dispatched"]:
                complete.add(row["sample"])
        if sample.startswith("Pooled/") and any(
                digest(s) not in complete for s in self.requests if s.startswith("Distractor/")):
            raise DataError("PROTOCOL_ORDER")

    def _connect(self) -> sqlite3.Connection:
        if self.path.is_symlink() or not self.path.is_file():
            raise DataError("MISSING_CALL_LEDGER")
        mode = "?mode=rw"
        if self.read_only:
            # Under the run lock, only replay a fully checkpointed ledger. Immutable
            # SQLite reads leave even the historical WAL/SHM sidecars untouched.
            for suffix in ("-wal", "-journal"):
                sidecar = self.path.with_name(self.path.name + suffix)
                if sidecar.is_symlink() or sidecar.exists() and sidecar.stat().st_size:
                    raise DataError("RECONCILIATION_REQUIRED")
            mode = "?mode=ro&immutable=1"
        db = sqlite3.connect(self.path.as_uri() + mode, uri=True, check_same_thread=False)
        db.row_factory = sqlite3.Row
        return db

    async def __aenter__(self) -> "CallLedger":
        self._session = await asyncio.to_thread(self._connect)
        return self

    async def __aexit__(self, *exc: object) -> None:
        def close() -> None:
            with self._lock:
                self._session.close()
                self._session = None

        await asyncio.to_thread(close)

    @contextmanager
    def _transaction(self, create: bool = False) -> Iterator[sqlite3.Connection]:
        # Serialize only SQLite access, never the HTTP exchanges. Keep full durability.
        with self._lock:
            db = self._session or self._connect()
            try:
                if create:
                    db.execute("PRAGMA journal_mode=WAL")
                with db:
                    db.execute("BEGIN" if self.read_only else "BEGIN IMMEDIATE")
                    if create:
                        db.execute("""CREATE TABLE run (
                            binding BLOB NOT NULL, attempts INTEGER DEFAULT 0, completion BLOB)""")
                        db.execute("INSERT INTO run(binding) VALUES (?)", (self.binding,))
                        db.execute("""CREATE TABLE calls (
                            number INTEGER PRIMARY KEY, sample TEXT, fingerprint TEXT, attempt INTEGER,
                            started REAL, state TEXT, tokens INTEGER, amount INTEGER, http INTEGER,
                            reason TEXT, elapsed_ns INTEGER, usage TEXT, retry_at REAL,
                            wait_ns INTEGER, result BLOB, seal TEXT, UNIQUE(sample, attempt))""")
                        if self.online:
                            db.execute("ALTER TABLE calls ADD COLUMN dispatched INTEGER DEFAULT 0")
                        if self.batch:
                            db.execute("ALTER TABLE calls ADD COLUMN sent_ns INTEGER")
                            db.execute("ALTER TABLE calls ADD COLUMN settled_ns INTEGER")
                            db.execute("ALTER TABLE calls ADD COLUMN http_start_ns INTEGER")
                            db.execute("ALTER TABLE calls ADD COLUMN http_end_ns INTEGER")
                    if [r[0] for r in db.execute("SELECT binding FROM run")] != [self.binding]:
                        raise DataError("CALL_RUN_MISMATCH")
                    yield db
            except sqlite3.Error:
                raise DataError("INVALID_CALL_LEDGER") from None
            finally:
                if self._session is None:
                    db.close()

    def _seal(self, row: dict) -> str:
        result = row.pop("result")
        row.pop("seal")
        return digest([self.identity, row, result.hex() if result else None])

    def completion(self) -> dict | None:
        """Return the original session metadata and output checksum, if sealed."""
        with self._transaction() as db:
            raw = db.execute("SELECT completion FROM run").fetchone()[0]
        if raw is None:
            return None
        try:
            receipt = json.loads(raw)
            if type(receipt) is not dict or canonical(receipt) != raw:
                raise ValueError
        except (TypeError, ValueError, RecursionError):
            raise DataError("INVALID_COMPLETION") from None
        return receipt

    def seal_completion(self, receipt: dict, attempts: int) -> None:
        """Commit once before publishing, so an interrupted rename can be replayed."""
        with self._transaction() as db:
            changed = db.execute("""UPDATE run SET completion=?
                WHERE completion IS NULL AND attempts=? AND NOT EXISTS (
                    SELECT 1 FROM calls WHERE state NOT IN ('success', 'failed', 'retry'))""",
                                 (canonical(receipt), attempts))
            if changed.rowcount != 1:
                raise DataError("INVALID_COMPLETION")

    def events(self) -> list[dict]:
        with self._transaction() as db:
            events = [dict(r) for r in db.execute("SELECT * FROM calls ORDER BY number")]
            count = db.execute("SELECT attempts FROM run").fetchone()[0]
            if len(events) != count or any(e["number"] != i for i, e in enumerate(events, start=1)):
                raise DataError("INVALID_CALL_CHECKPOINT")
        for row in events:
            if row["state"] != "reserved" and row["seal"] != self._seal(row.copy()):
                raise DataError("INVALID_CALL_CHECKPOINT")
            if row["result"] is not None:
                row["result"] = json.loads(row["result"])
        return events

    def reserve(self, sample: str, fingerprint: str) -> Claim:
        if not sample or not re.fullmatch("[a-f0-9]{64}", fingerprint):
            raise DataError("INVALID_CALL_KEY")
        key = digest(sample)
        cap, model = self.config.budget, self.config.llm
        tokens, amount = upper_bound(model)
        nominal_limit = int(Decimal(str(cap.max_cost_cny)) * UNITS)
        if self.online:
            self.check_trial()
            if (not self.batch and sample != B03_SAMPLE) or cap.max_cost_cny != 0 or tokens != 2570:
                raise DataError("INVALID_TRIAL_SCOPE")
            # The platform hard stop protects the zero paid cap. Still cap nominal exposure
            # independently, and keep the entire reservation on uncertain usage.
            nominal_limit = cap.max_requests * amount
        with self._transaction() as db:
            now = time.time()
            if self.batch:
                self._batch_gate(db, sample, fingerprint)
            last = db.execute("SELECT * FROM calls WHERE sample=? ORDER BY attempt DESC LIMIT 1",
                              (key,)).fetchone()
            attempt = 1
            if db.execute("SELECT 1 FROM calls WHERE reason='FREE_QUOTA_EXHAUSTED'").fetchone():
                raise DataError("FREE_QUOTA_EXHAUSTED")
            if last:
                if last["fingerprint"] != fingerprint:
                    raise DataError("CALL_INPUT_CHANGED")
                if last["state"] != "retry" or last["attempt"] > model.max_retries:
                    raise DataError("CALL_ALREADY_RECORDED")
                if last["retry_at"] > now:
                    raise RateWait("BACKOFF", last["retry_at"] - now)
                attempt += last["attempt"]
            n, used, spent, active, pending, recent, oldest, cooldown = db.execute("""
                SELECT count(*), coalesce(sum(tokens),0), coalesce(sum(amount),0),
                count(*) FILTER (WHERE state='reserved'),
                count(*) FILTER (WHERE state='pending'), count(*) FILTER (WHERE started > ?1),
                min(started) FILTER (WHERE started > ?1),
                max(retry_at) FILTER (WHERE reason='RATE_LIMIT')
                FROM calls""", (now - WINDOW_SECONDS,)).fetchone()
            run = db.execute("SELECT attempts, completion FROM run").fetchone()
            if run["completion"] is not None:
                raise DataError("CALL_RUN_COMPLETE")
            if n != run["attempts"]:
                raise DataError("INVALID_CALL_CHECKPOINT")
            if pending:
                raise DataError("RECONCILIATION_REQUIRED")
            if (n >= cap.max_requests or used + tokens > cap.max_total_tokens
                    or spent + amount > nominal_limit):
                raise DataError("BUDGET_EXHAUSTED")
            if active >= model.concurrency:
                raise DataError("LOCAL_RATE_LIMIT")
            if cooldown and cooldown > now:
                raise RateWait("BACKOFF", cooldown - now)
            if recent >= model.rpm or (recent + 1) * tokens > model.tpm:
                raise RateWait("LOCAL_RATE_LIMIT", oldest + WINDOW_SECONDS - now)
            row = db.execute("""INSERT INTO calls
                (sample,fingerprint,attempt,started,state,tokens,amount)
                VALUES (?,?,?,?,'reserved',?,?)""", (key, fingerprint, attempt, now, tokens, amount))
            db.execute("UPDATE run SET attempts=attempts+1")
            return Claim(row.lastrowid, attempt, fingerprint, self.identity, sample)

    def begin_dispatch(self, claim: Claim | None = None, payload_sha256: str | None = None) -> None:
        """Consume a reserved send once, even across client recreation or a crash."""
        self.check_trial()
        with self._transaction() as db:
            if self.batch:
                if (claim is None or claim.run_digest != self.identity
                        or payload_sha256 != claim.request_digest):
                    raise DataError("UNAUTHORIZED_DISPATCH")
                self._batch_gate(db, claim.sample, claim.request_digest)
                sent = db.execute("""UPDATE calls SET dispatched=1, sent_ns=?
                    WHERE number=? AND sample=? AND attempt=? AND fingerprint=?
                    AND state='reserved' AND dispatched=0 AND (SELECT completion FROM run) IS NULL""",
                                  (time.time_ns(), claim.number, digest(claim.sample),
                                   claim.attempt, claim.request_digest))
            else:
                sent = db.execute("""UPDATE calls SET dispatched=1
                    WHERE sample=? AND state='reserved' AND dispatched=0
                    AND (SELECT completion FROM run) IS NULL""", (digest(B03_SAMPLE),))
            if sent.rowcount != 1:
                raise DataError("UNAUTHORIZED_DISPATCH")

    def finish(self, claim: Claim, *, reason: str, http: int | None, elapsed_ns: int,
               usage: Usage | None, retry_delay: float | None = None,
               prediction: dict | None = None, wait_ns: int = 0) -> bool:
        """Compare-and-set once. Unknown or out-of-contract usage keeps at least the full claim."""
        if claim.run_digest != self.identity:
            raise DataError("CALL_RUN_MISMATCH")
        model = self.config.llm
        tokens, amount = upper_bound(model)
        retry = False
        state = "pending"
        if usage is not None:
            cost = charge(model, usage)
            if (usage.prompt > model.max_input_tokens or usage.completion > model.reserved_output
                    or self.batch and usage.completion > model.max_tokens):
                tokens, amount = max(tokens, usage.total), max(amount, cost)
                reason = "USAGE_OVER_LIMIT"
            else:
                tokens, amount = usage.total, cost
                retry = (retry_delay is not None and usage.total == 0
                         and claim.attempt <= model.max_retries
                         and reason in ("RATE_LIMIT", "CONNECT_FAILED", "UNAVAILABLE"))
                state = "retry" if retry else ("success" if reason == "OK" else "failed")
        result = canonical(prediction) if prediction is not None and state in ("success", "failed") else None
        with self._transaction() as db:
            changed = db.execute("""UPDATE calls SET state=?, tokens=?, amount=?, http=?, reason=?,
                elapsed_ns=?, usage=?, retry_at=?, wait_ns=?, result=?
                WHERE number=? AND attempt=? AND fingerprint=? AND sample=?
                AND state='reserved'""",
                (state, tokens, amount, http, reason, elapsed_ns,
                 json.dumps(asdict(usage), sort_keys=True) if usage else None,
                 time.time() + retry_delay if retry_delay is not None else None, wait_ns, result,
                 claim.number, claim.attempt, claim.request_digest, digest(claim.sample)))
            if changed.rowcount != 1:
                raise DataError("DUPLICATE_SETTLEMENT")
            if self.batch:
                start, end = self.http_intervals.pop(claim.number, (None, None))
                if reason == "DISPATCH_STOPPED" and start is None:
                    db.execute("UPDATE calls SET dispatched=0, sent_ns=NULL WHERE number=?", (claim.number,))
                db.execute("UPDATE calls SET settled_ns=?, http_start_ns=?, http_end_ns=? WHERE number=?",
                           (time.time_ns(), start, end, claim.number))
            row = db.execute("SELECT * FROM calls WHERE number=?", (claim.number,)).fetchone()
            if self.batch and not row["dispatched"] and state != "pending" and reason != "DISPATCH_STOPPED":
                raise DataError("UNAUTHORIZED_DISPATCH")
            db.execute("UPDATE calls SET seal=? WHERE number=?", (self._seal(dict(row)), claim.number))
        if reason == "USAGE_OVER_LIMIT":
            raise DataError(reason)
        return retry
