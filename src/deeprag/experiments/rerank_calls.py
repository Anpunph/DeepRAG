"""Single-writer, atomically journaled pool dispatches with one shared campaign budget."""
import asyncio
import json
import time
from pathlib import Path

import httpx

from deeprag.config import HybridPlan
from deeprag.data.contracts import DataError, digest, write_json
from deeprag.generation.budget import WINDOW_SECONDS, Claim, RateWait
from deeprag.retrieval.dense import sha
from deeprag.retrieval.embedding import _delay
from deeprag.retrieval.rerank import MODEL, parse

from .ledger import read_json


def usage(data: dict) -> dict:
    """Meter actual and billable tokens independently; don't add overlapping counts."""
    result = {}
    meta = data.get("meta") or {}
    for name in ("tokens", "billed_units"):
        row = meta.get(name)
        if not isinstance(row, dict) or "input_tokens" not in row:
            continue
        parts = [row.get(k, 0) for k in ("input_tokens", "output_tokens", "image_tokens")]
        if any(type(x) is not int or x < 0 for x in parts):
            raise DataError("INVALID_USAGE")
        result[name] = parts
    if "tokens" not in result:
        raise DataError("UNKNOWN_USAGE")
    return result


def verify_events(events: list, rows: list[dict], p: HybridPlan, started: float) -> dict:
    approved = {r["cache"]: r for r in rows}
    last = {}
    for i, e in enumerate(events, 1):
        key = e["key"]
        row = approved.get(key)
        prev = last.get(key)
        if (not row or e["number"] != i or e["payload"] != row["payload"]
                or e["bound"] != row["bound"] or not started <= e["start"] < started + p.deadline_seconds
                or e["attempt"] != (1 if not prev else prev["attempt"] + 1)
                or e["attempt"] > p.max_retries + 1 or prev and prev["state"] != "retry"):
            raise DataError("INVALID_CALL_HISTORY")
        state = e["state"]
        if state == "success":
            scores = e["scores"]
            if (e["http"] != 200 or len(scores) != row["count"]
                    or not 0 < e["charged"] <= row["bound"]
                    or e["charged"] != max(map(sum, e["usage"].values()))
                    or digest(scores) != e["score_sha256"]):
                raise DataError("INVALID_RECEIPT")
        elif state == "retry":
            if e["charged"] or e["http"] not in (0, 429, 500, 502, 503, 504):
                raise DataError("INVALID_RETRY")
        elif state not in ("pending", "failed", "reserved"):
            raise DataError("INVALID_STATE")
        last[key] = e
    if len(events) > p.max_requests or sum(e["charged"] for e in events) > p.max_total_tokens:
        raise DataError("BUDGET_EXCEEDED")
    return last


class PoolLedger:
    """Caller holds the directory lock. No await between checking and reserving."""
    def __init__(self, folder: Path, plan: dict, p: HybridPlan) -> None:
        self.path = folder / "checkpoint.json"
        self.plan, self.p, self.run = plan, p, digest(plan)
        self.rows = {r["cache"]: r for r in plan["requests"]}
        marker = folder / "started"
        if not marker.exists():
            if self.path.exists():
                raise DataError("MISSING_START")
            self.started = time.time()
            with marker.open("x") as file:
                file.write(digest([self.run, self.started]))
            self.events = []
            self.save()
        else:
            check = read_json(self.path)
            self.started, self.events = check["started"], check["events"]
            if (marker.is_symlink() or marker.read_text() != digest([self.run, self.started])
                    or check["seal"] != digest([self.run, self.started, self.events])):
                raise DataError("CHANGED_CHECKPOINT")
        self.last = verify_events(self.events, plan["requests"], p, self.started)
        if any(e["state"] not in ("success", "retry") for e in self.last.values()):
            raise DataError("RECONCILIATION_REQUIRED")
        self.deadline = self.started + p.deadline_seconds
        self.halted = False

    def save(self) -> None:
        write_json(self.path, {"started": self.started, "events": self.events,
                               "seal": digest([self.run, self.started, self.events])})

    def reserve(self, key: str, payload: str) -> Claim:
        p = self.p
        now = time.time()
        if self.halted or now >= self.deadline:
            raise DataError("DISPATCH_STOPPED")
        item, prev = self.rows.get(key), self.last.get(key)
        if not item or payload != item["payload"]:
            raise DataError("UNAUTHORIZED_PAYLOAD")
        if prev and (prev["state"] != "retry" or prev["attempt"] > p.max_retries):
            raise DataError("NO_REDISPATCH")
        used = sum(e["charged"] for e in self.events)
        remaining = [r for k, r in self.rows.items() if k != key and k not in self.last]
        if (len(self.events) + 1 + len(remaining) > p.max_requests or
                used + item["bound"] + sum(r["bound"] for r in remaining) > p.max_total_tokens):
            raise DataError("BUDGET_EXHAUSTED")
        limited = sum(e["http"] == 429 for e in self.events)
        factor = 2 ** min(limited, 3)
        recent = [e for e in self.events if now - e["start"] < WINDOW_SECONDS]
        wait = max((e["cooldown"] for e in self.events), default=0) - now
        if self.events:
            wait = max(wait, self.events[-1]["start"] + factor * p.spacing_ms / 1000 - now)
        if (len(recent) >= max(1, p.rpm // factor)
                or sum(e["bound"] for e in recent) + item["bound"] > p.tpm):
            wait = max(wait, recent[0]["start"] + WINDOW_SECONDS - now)
        if sum(e["state"] == "reserved" for e in self.events) >= max(1, p.concurrency // factor):
            wait = max(wait, .05)
        if wait > 0:
            raise RateWait("BACKOFF", wait)
        n = len(self.events) + 1
        attempt = 1 if not prev else prev["attempt"] + 1
        row = dict(number=n, attempt=attempt, key=key, payload=payload, start=now, http=0,
                   bound=item["bound"], charged=item["bound"], state="reserved", cooldown=0.)
        self.events.append(row)
        self.last[key] = row
        self.save()
        return Claim(n, attempt, payload, self.run, key)

    def finish(self, claim: Claim, status: int, data: dict, elapsed: float, *,
               not_sent: bool = False, retry_after: str | None = None) -> list:
        row = self.events[claim.number - 1]
        if (row["state"] != "reserved" or claim.run_digest != self.run
                or row["key"] != claim.sample or row["payload"] != claim.request_digest):
            raise DataError("INVALID_SETTLEMENT")
        row.update(http=status, elapsed=elapsed, state="pending")
        try:
            if status == 429:
                row["cooldown"] = time.time() + max(60., _delay(retry_after))
            info = {} if not_sent else usage(data)
            used = max(map(sum, info.values()), default=0)
            row.update(usage=info)
            if used > row["bound"]:
                row["charged"] = used
                raise DataError("TOKEN_OVERRUN")
            if not_sent or (not used and status in (429, 500, 502, 503, 504)):
                row.update(charged=0, state="retry" if claim.attempt <= self.p.max_retries else "failed",
                           cooldown=max(row["cooldown"], time.time() + _delay(retry_after)))
            elif status == 200 and used > 0:
                row.update(charged=used, state="failed")
                scores = parse(data, self.rows[claim.sample]["count"])
                row.update(state="success", scores=scores, score_sha256=digest(scores))
            elif used:
                row.update(charged=used, state="failed")
        finally:
            if row["state"] not in ("success", "retry"):
                self.halted = True
            self.save()
        if self.halted and row["state"] != "success":
            raise DataError("RERANK_STOPPED")
        return row.get("scores", [])


class PoolTransport:
    def __init__(self, ledger: PoolLedger, client: httpx.AsyncClient) -> None:
        self.ledger, self.client = ledger, client
        self.locks = {}

    async def send(self, key: str, body: bytes) -> list[float]:
        fp, ledger = sha(body), self.ledger
        async with self.locks.setdefault(key, asyncio.Lock()):
            while True:
                last = ledger.last.get(key)
                if last and last["state"] == "success" and last["payload"] == fp:
                    return last["scores"].copy()
                try:
                    claim = ledger.reserve(key, fp)
                except RateWait as exc:
                    await asyncio.sleep(max(0., min(exc.seconds, ledger.deadline - time.time())))
                    continue
                start = time.monotonic()
                code, data, retry_after, not_sent = 0, {}, None, False
                try:
                    async with asyncio.timeout(min(ledger.p.timeout_seconds, ledger.deadline - time.time())):
                        response = await self.client.post(MODEL.base_url + "/rerank", content=body,
                                                         headers={"Content-Type": "application/json"},
                                                         follow_redirects=False)
                        code = response.status_code
                        retry_after = response.headers.get("retry-after")
                        result = json.loads(response.content)
                        if isinstance(result, dict):
                            data = result
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    not_sent = True
                except (TimeoutError, httpx.HTTPError, ValueError):
                    pass
                scores = ledger.finish(claim, code, data, time.monotonic() - start,
                                       not_sent=not_sent, retry_after=retry_after)
                if scores:
                    return scores
