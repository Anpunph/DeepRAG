"""Ordered A09 rankings -> bounded B02 simulation. Only an in-memory HTTP mock is accepted."""

import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from deeprag.config import PROTOCOL, SETTINGS, Settings
from deeprag.data.contracts import DataError, digest
from deeprag.generation.budget import UNITS, CallLedger
from deeprag.generation.offline import Packed
from deeprag.generation.qwen import INSTRUCTIONS, VERSION, QwenAdapter, build_request
from deeprag.generation.transport import chat_session

from .benchmark import code_stamp, distribution
from .flow import _packing, _validate_ranking
from .ledger import TERMINAL, exclusive, publish
from .retrieval import _encode
from .smoke import catalogs


@dataclass(frozen=True)
class Job:
    key: str
    scope: str
    packed: Packed


def _prepare(folder: Path, config: Settings, bundle: dict, rows: list[dict],
             create: bool) -> tuple[list[Job], CallLedger, list[dict]]:
    config.validate()
    if (config.context, config.retrieval, config.bm25, config.chunking) != (
            SETTINGS.context, SETTINGS.retrieval, SETTINGS.bm25, SETTINGS.chunking):
        raise DataError("RETRIEVAL_CONFIG_CHANGED")
    keys = [row["sample_id"] for row in rows]
    if not keys or len(set(keys)) != len(keys) or set(keys) != set(bundle["queries"]):
        raise DataError("INVALID_MEMBERSHIP")
    chunks = catalogs(bundle)
    jobs = []
    for row in rows:
        key = row["sample_id"]
        scope = bundle["queries"][key]["scope"]
        spec = bundle["scopes"][scope]["spec"]
        if (not key or row["mode"] != "retrieval_only" or spec["partition"] != "Smoke"
                or spec["protocol"] != PROTOCOL[config.experiment.protocol]
                or key not in spec["participants"]):
            raise DataError("INVALID_SCOPE")
        _validate_ranking(bundle, chunks, row)
        _, packed = _packing(bundle, chunks, row)
        if packed.request.allowed:
            build_request(packed.request, config)
        jobs.append(Job(key, digest([scope, row, packed.mapping]), packed))
    stamp = code_stamp()
    identity = digest({"source": rows, "bundle": digest(bundle), "prompt": INSTRUCTIONS,
                       "version": VERSION, "commit": stamp["commit"], "code": stamp["code_digest"]})
    ledger = CallLedger(folder, config, identity, create=create)
    events = ledger.events()
    return jobs, ledger, events


def _ordered(jobs: list[Job], events: list[dict]) -> list[dict]:
    last = {e["sample"]: e for e in events}
    if set(last) - {digest(j.key) for j in jobs}:
        raise DataError("INVALID_CALL_CHECKPOINT")
    rows = []
    for job in jobs:
        event = last.get(digest(job.key))
        state, error, result = "not_started", None, {}
        if not job.packed.request.allowed:
            state, error = "failed", "EMPTY_CONTEXT"
        elif event:
            state, error = event["state"], event["reason"]
            result = event["result"] or {}
            if state == "success":
                if not result.get("answer") or not isinstance(result.get("citations"), list):
                    raise DataError("INVALID_CALL_CHECKPOINT")
                error = None
        refs = result.get("citations")
        mapping = job.packed.mapping
        if refs is not None and any(s not in mapping for s in refs):
            raise DataError("UNKNOWN_CITATION")
        rows.append({"sample_id": job.key, "mode": "simulation", "state": state, "error": error,
                     "answer": result.get("answer"), "citations": refs,
                     "evidence": [mapping[s] for s in refs] if refs is not None else None})
    return rows


def _metrics(ledger: CallLedger, rows: list[dict], events: list[dict], *,
             session_start: int, session_seconds: float, stop: str | None) -> dict:
    """Rebuild all counters from checked events, preserving the original session window."""
    if (type(session_start) is not int or not 0 <= session_start <= len(events)
            or type(session_seconds) is not float or not math.isfinite(session_seconds)
            or session_seconds <= 0 or stop is not None and type(stop) is not str):
        raise DataError("INVALID_COMPLETION")
    success = sum(e["state"] == "success" for e in events[session_start:])
    latency = [e["elapsed_ns"] / 1e6 for e in events if e["elapsed_ns"] is not None]
    return {
        "mode": "simulation", "complete": all(row["state"] in TERMINAL for row in rows),
        "stop": stop, "concurrency": ledger.config.llm.concurrency,
        "run_sha256": ledger.identity, "events_sha256": digest(events), "results_sha256": digest(rows),
        "successful": sum(row["state"] == "success" for row in rows),
        "attempts": len(events), "retries": sum(e["attempt"] > 1 for e in events),
        "session_start": session_start, "session_seconds": session_seconds,
        "session_success_per_second": success / session_seconds, "attempt_ms": distribution(latency),
        "wait_seconds": sum(e["wait_ns"] or 0 for e in events) / 1e9,
        "held_or_settled_tokens": sum(e["tokens"] for e in events),
        "nominal_cny_including_holds": sum(e["amount"] for e in events) / UNITS,
        "model_calls": 0, "paid_cny": 0,
    }


def _publish(folder: Path, rows: list[dict], metrics: dict) -> None:
    target = folder / "output"
    files = {"predictions.jsonl": rows, "metrics.json": metrics}
    if target.is_symlink():
        raise DataError("OUTPUT_MISMATCH")
    if not target.exists():
        publish(target, files)
        return
    # Compare canonical bytes, including types, every field and the full ordered sample set.
    if not target.is_dir() or {p.name for p in target.iterdir()} != files.keys():
        raise DataError("OUTPUT_MISMATCH")
    for name, value in files.items():
        path = target / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != _encode(name, value):
            raise DataError("OUTPUT_MISMATCH")


def _recover(folder: Path, ledger: CallLedger, rows: list[dict], events: list[dict]) -> dict | None:
    receipt = ledger.completion()
    if receipt is None:
        if (folder / "output").exists() or (folder / "output").is_symlink():
            raise DataError("UNSEALED_OUTPUT")
        return None
    if receipt.keys() != {"session_start", "session_seconds", "stop", "metrics_sha256"}:
        raise DataError("INVALID_COMPLETION")
    checksum = receipt.pop("metrics_sha256")
    metrics = _metrics(ledger, rows, events, **receipt)
    if not metrics["complete"] or digest(metrics) != checksum:
        raise DataError("INVALID_COMPLETION")
    _publish(folder, rows, metrics)
    return metrics


async def run_simulation(folder: Path, config: Settings, bundle: dict, rows: list[dict], *,
                         mock: httpx.MockTransport, create: bool = False) -> dict:
    """Use input order, single-writer run lock and atomic per-attempt prediction/charge commits."""
    if not isinstance(mock, httpx.MockTransport):
        raise DataError("OFFLINE_ONLY")
    start = time.perf_counter()
    with exclusive(folder):
        jobs, ledger, previous = await asyncio.to_thread(_prepare, folder, config, bundle, rows, create)
        old = _ordered(jobs, previous)
        recovered = await asyncio.to_thread(_recover, folder, ledger, old, previous)
        if recovered is not None:
            return {"metrics": recovered, "rows": old}
        queue = iter(job for job, row in zip(jobs, old, strict=True)
                     if row["state"] in ("not_started", "retry"))
        stop = asyncio.Event()
        reasons = []
        if any(e["reason"] == "FREE_QUOTA_EXHAUSTED" for e in previous):
            reasons.append("FREE_QUOTA_EXHAUSTED")
        elif any(e["state"] in ("reserved", "pending") for e in previous):
            reasons.append("RECONCILIATION_REQUIRED")
        elif any(e["reason"] in ("AUTH_FAILED", "FORBIDDEN", "REDIRECT_DENIED") for e in previous):
            reasons.append("ACCESS_DENIED")

        async with ledger, chat_session(config, mock=mock) as send:
            async def worker() -> None:
                while not stop.is_set():
                    job = next(queue, None)
                    if job is None:
                        return
                    adapter = QwenAdapter(ledger, job.key, job.scope, simulate=send)
                    try:
                        await adapter.agenerate(job.packed.request, checkpoint=True, stop=stop)
                    except DataError as exc:
                        if exc.code != "DISPATCH_STOPPED":
                            reasons.append(exc.code)
                        stop.set()

            if not reasons:
                async with asyncio.TaskGroup() as group:
                    for _ in range(min(config.llm.concurrency, len(jobs))):
                        group.create_task(worker())

        events = await asyncio.to_thread(ledger.events)
        ordered = _ordered(jobs, events)
        duration = time.perf_counter() - start
        reason = "FREE_QUOTA_EXHAUSTED" if "FREE_QUOTA_EXHAUSTED" in reasons else next(iter(reasons), None)
        session = {"session_start": len(previous), "session_seconds": duration, "stop": reason}
        metrics = _metrics(ledger, ordered, events, **session)
        if metrics["complete"]:
            receipt = {**session, "metrics_sha256": digest(metrics)}
            await asyncio.to_thread(ledger.seal_completion, receipt, len(events))
            await asyncio.to_thread(_publish, folder, ordered, metrics)
        elif create or len(events) > len(previous):
            await asyncio.to_thread(publish, folder / f"partial-{len(events)}", {"metrics.json": metrics})
        return {"metrics": metrics, "rows": ordered}
