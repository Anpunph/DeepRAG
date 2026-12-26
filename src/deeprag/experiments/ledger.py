"""Small single-writer Smoke ledger. Commit a whole checksummed journal per transition."""

import fcntl
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from deeprag.data.contracts import DataError, canonical, digest, outside_repo, write_json
from deeprag.data.freeze import _rename_once

from .retrieval import _store

TERMINAL = ("success", "failed")
LIMIT = 2


@contextmanager
def exclusive(folder: Path) -> Iterator[None]:
    if folder.absolute() != outside_repo(folder) or not folder.is_dir():
        raise DataError("INVALID_RUN_PATH")
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DataError("RUN_BUSY") from None
        yield
    finally:
        os.close(fd)


def publish(folder: Path, values: dict) -> None:
    if folder.exists() or folder.absolute() != outside_repo(folder):
        raise DataError("PUBLICATION_CONFLICT")
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pending-") as pending:
        _store(Path(pending), values)
        _rename_once(Path(pending), folder)


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise DataError("MISSING_OR_LINKED_FILE")
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
        if canonical(value) != raw:
            raise ValueError
    except (ValueError, RecursionError):
        raise DataError("INVALID_ARTIFACT") from None
    return value


class Ledger:
    def __init__(self, folder: Path, manifest: dict, *, create: bool = False) -> None:
        self.path = folder / "checkpoint.json"
        self.identity = digest(manifest)
        self.keys = manifest["participants"]
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise DataError("INVALID_MEMBERSHIP")
        self.last = {}
        self.events = []
        self.seals = {}
        if create:
            if self.path.exists() or self.path.is_symlink():
                raise DataError("RUN_EXISTS")
            self._save()
            return
        state = read_json(self.path)
        checksum = state.pop("checksum", None)
        if digest(state) != checksum or state["manifest_digest"] != self.identity:
            raise DataError("CHECKPOINT_MISMATCH")
        for event in state["events"]:
            self._validate(event)
            self.last[event["sample_id"]] = event
            self.events.append(event)
        self.seals = state["seals"]
        if (not isinstance(self.seals, dict) or self.seals.keys() - {"output", "evaluation"}
                or self.seals and ("output" not in self.seals or not self.complete)):
            raise DataError("PREMATURE_SEAL")

    def _save(self) -> None:
        state = {"manifest_digest": self.identity, "events": self.events, "seals": self.seals}
        write_json(self.path, {**state, "checksum": digest(state)})

    def _validate(self, event: dict) -> None:
        key, state, attempt = event["sample_id"], event["state"], event["attempt"]
        prev = self.last.get(key, {})
        before = prev.get("state", "pending")
        if (key not in self.keys or event["sequence"] != len(self.events)
                or type(attempt) is not int or not 1 <= attempt <= LIMIT
                or type(event["elapsed_ns"]) is not int or event["elapsed_ns"] < 0
                or event["model_calls"] != 0 or event["cost"] != 0):
            raise DataError("BAD_EVENT")
        if state == "running":
            if before not in ("pending", "retryable") or attempt != prev.get("attempt", 0) + 1:
                raise DataError("ILLEGAL_RESTART")
        elif (before != "running" or attempt != prev["attempt"]
              or state not in (*TERMINAL, "retryable", "unknown")
              or (state == "retryable" and attempt == LIMIT)):
            raise DataError("BAD_TRANSITION")
        if state == "retryable" and event["reason"] != "TIMEOUT":
            raise DataError("UNSAFE_RETRY")
        if (state in TERMINAL) != isinstance(event["result"], dict):
            raise DataError("BAD_RESULT")
        if state in TERMINAL and event["result"].get("sample_id") != key:
            raise DataError("WRONG_RESULT")
        if (state in ("failed", "retryable", "unknown")) != bool(event["reason"]):
            raise DataError("BAD_REASON")

    def record(self, key: str, state: str, reason: str | None = None,
               result: dict | None = None, elapsed_ns: int = 0) -> None:
        attempt = self.last.get(key, {}).get("attempt", 0) + int(state == "running")
        event = {"sequence": len(self.events), "sample_id": key, "state": state,
                 "attempt": attempt, "reason": reason, "elapsed_ns": elapsed_ns,
                 "result": result, "model_calls": 0, "cost": 0}
        self._validate(event)
        self.events.append(event)
        self.last[key] = event
        self._save()

    @property
    def complete(self) -> bool:
        return all(self.last.get(k, {}).get("state") in TERMINAL for k in self.keys)

    def status(self) -> dict:
        counts = Counter(self.last.get(k, {}).get("state", "pending") for k in self.keys)
        return {"n": len(self.keys), "states": dict(counts), "sealed": sorted(self.seals),
                "attempts": sum(e["state"] == "running" for e in self.events),
                "reasons": dict(Counter(e["reason"] for e in self.events if e["reason"]))}

    def seal(self, stage: str, value: str) -> None:
        if not self.complete or stage in self.seals:
            raise DataError("BAD_SEAL")
        self.seals[stage] = value
        self._save()

    def outputs(self) -> dict:
        if not self.complete:
            raise DataError("INCOMPLETE_RUN")
        rows = [self.last[key]["result"] for key in self.keys]
        return {"events.jsonl": [{k: v for k, v in e.items() if k != "result"}
                                 for e in self.events],
                "predictions.jsonl": rows,
                "failures.jsonl": [e for e in self.events if e["reason"]]}
