"""Execute and validate one frozen input per transaction. No implicit model mode."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from typing import Callable

from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import (
    MOCK_VERSION, PACKING, GenerationResult, Packed, QuestionInput, generate, pack, parse,
)
from deeprag.retrieval.order import SCORE, Parent, validate_order

from .channel import Channel
from .ledger import LIMIT, TERMINAL, Ledger
from .smoke import catalogs, check_output, inputs, path_for, seal_output


def _packing(bundle: dict, chunks: dict, row: dict) -> tuple[QuestionInput, Packed]:
    key = row["sample_id"]
    q = bundle["queries"][key]
    catalog = chunks[q["scope"]]
    hits = [catalog[cid] for cid, _ in row["ranking"][:PACKING["top_k"]]]
    question = QuestionInput(key, q["question"])
    return question, pack(question, hits, top_k=PACKING["top_k"], budget=PACKING["budget"])


def _validate_ranking(bundle: dict, chunks: dict, row: dict, *, contract: str = SCORE,
                      parent: Parent | None = None) -> None:
    key, ranking = row["sample_id"], row["ranking"]
    scope = bundle["queries"][key]["scope"]
    if (row["corpus_version"] != scope
            or row["index_version"] != bundle["scopes"][scope]["index_version"]
            or len({cid for cid, _ in ranking}) != len(ranking)
            or any(cid not in chunks[scope] for cid, _ in ranking)
            or (row["error"] and ranking)):
        raise DataError("INVALID_RANKING")
    if not row["error"]:
        validate_order(ranking, contract, parent)


def validate_records(ledger: Ledger, bundle: dict, mode: str, source: dict) -> None:
    chunks = catalogs(bundle)
    for key, event in ledger.last.items():
        if event["state"] not in TERMINAL:
            continue
        row = event["result"]
        if row["mode"] != mode or event["reason"] != row["error"]:
            raise DataError("RESULT_MISMATCH")
        if mode == "retrieval_only":
            _validate_ranking(bundle, chunks, row)
        else:
            _, packed = _packing(bundle, chunks, source[key])
            response = GenerationResult(**row["response"])
            expected = parse(key, response, packed.request.allowed)
            if (asdict(expected) != row["prediction"] or row["error"] != expected.error
                    or packed.mapping != row["mapping"] or packed.stats != row["packing"]
                    or response.calls or response.tokens or response.version != MOCK_VERSION
                    or row["source_digest"] != digest(source[key])):
                raise DataError("MOCK_MISMATCH")


def source_rows(root: Path, manifest: dict, bundle: dict) -> dict:
    parent = manifest["source"]
    if not parent:
        return {}
    folder = path_for(root, parent["run_id"])
    ref, _ = inputs(root, folder, "retrieval_only", manifest["config"]["protocol"])
    ledger = Ledger(folder, ref)
    check_output(ledger, required=True)
    if (digest(ref) != parent["manifest"] or ledger.seals["output"] != parent["results"]
            or ref["bundle_digest"] != digest(bundle)
            or ref["participants"] != manifest["participants"]):
        raise DataError("SOURCE_CHANGED")
    validate_records(ledger, bundle, "retrieval_only", {})
    return {k: ledger.last[k]["result"] for k in ledger.keys}


class Processor:
    """One worker for a shared index. Switch workers at Distractor scope boundaries."""

    def __init__(self, bundle: dict, mode: str, source: dict) -> None:
        self.bundle, self.mode, self.source = bundle, mode, source
        self.chunks = catalogs(bundle)
        self.worker = None

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def _bind(self, version: str, payload: dict) -> Channel:
        if self.worker is None or self.worker.version != version:
            self.close()
            self.worker = Channel(payload)
            if self.worker.version != version:
                raise DataError("WORKER_VERSION")
        return self.worker

    def __call__(self, key: str) -> dict:
        q = self.bundle["queries"][key]
        scope = q["scope"]
        spec = self.bundle["scopes"][scope]
        if self.mode == "retrieval_only":
            worker = self._bind(spec["index_version"],
                                {"corpus_version": scope, "chunks": spec["chunks"]})
            reply = worker.call({"question": q["question"]})
            row = {"sample_id": key, "mode": self.mode, "corpus_version": scope,
                   "index_version": worker.version, "ranking": reply["ranking"], "error": None}
            _validate_ranking(self.bundle, self.chunks, row)
            return row
        if self.mode != "mock":
            raise DataError("INVALID_MODE")
        question, packed = _packing(self.bundle, self.chunks, self.source[key])
        worker = self._bind(MOCK_VERSION, {"mock_version": MOCK_VERSION})
        pred, response = generate(question, packed, worker)
        if pred.error == "TIMEOUT":
            self.close()
        return {"sample_id": key, "mode": "mock", "error": pred.error,
                "prediction": asdict(pred), "response": asdict(response),
                "source_digest": digest(self.source[key]),
                "packing": packed.stats, "mapping": packed.mapping}


def drive(ledger: Ledger, process: Callable[[str], dict], limit: int | None = None) -> None:
    """A confirmed offline timeout is safe to retry. A lost process is indeterminate."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise DataError("INVALID_LIMIT")
    for key, event in ledger.last.items():
        if event["state"] in ("running", "unknown"):
            if event["state"] == "running":
                ledger.record(key, "unknown", "INTERRUPTED_IN_FLIGHT")
            raise DataError("UNKNOWN_OUTCOME")
    done = 0
    for key in ledger.keys:
        if ledger.last.get(key, {}).get("state") in TERMINAL:
            continue
        while True:
            ledger.record(key, "running")
            start = perf_counter_ns()
            try:
                row = process(key)
            except Exception:
                ledger.record(key, "unknown", "EXECUTION_UNCONFIRMED",
                              elapsed_ns=perf_counter_ns() - start)
                raise
            elapsed = perf_counter_ns() - start
            error = row["error"]
            if error == "TIMEOUT" and ledger.last[key]["attempt"] < LIMIT:
                ledger.record(key, "retryable", error, elapsed_ns=elapsed)
                continue
            ledger.record(key, "failed" if error else "success", error, row, elapsed)
            break
        done += 1
        if done == limit:
            break


def resume(ledger: Ledger, bundle: dict, mode: str, source: dict, limit: int | None) -> None:
    validate_records(ledger, bundle, mode, source)
    check_output(ledger)
    processor = Processor(bundle, mode, source)
    try:
        drive(ledger, processor, limit)
    finally:
        processor.close()
    validate_records(ledger, bundle, mode, source)
    seal_output(ledger)
