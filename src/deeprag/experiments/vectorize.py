"""Explicit, one-campaign entry point. No generic URL, path, sample or model override."""
import argparse
import asyncio
import json
import os
import re
import resource
import time
from dataclasses import asdict
from pathlib import Path

import httpx

from deeprag.config import dense_plan
from deeprag.data.contracts import DataError, canonical, digest, write_json
from deeprag.generation.transport import _pool
from deeprag.retrieval.dense import BACKEND, DenseIndex
from deeprag.retrieval.embedding import (
    MODEL, EmbedContext, EmbeddingAdapter, counter, vector_key,
)
from deeprag.retrieval.lite import Lite
from deeprag.retrieval.vector_store import ORIGINAL_PLAN, VectorStore

from .dense_inputs import BASE, ROOT, Scope, plan, read_sealed, texts, visible

# Ordered roles, positions, token bounds and request payload digests, independently frozen.
APPROVED = "a9c82993ec9fb5962c13cb14468af0bc2128646b9caab5ed599e291d8d6b6404"


def check(data: dict) -> None:
    MODEL.verify("embedding")
    if (data["code"]["commit"] != BASE or data["code"]["branch"] != "feat/phase2-dense-retrieval"
            or digest(data["requests"]) != APPROVED):
        raise DataError("NOT_AUTHORIZED")


def approved_batches(data: dict, store: VectorStore) -> frozenset:
    allowed = {digest(b): b for b in data["requests"]}
    used = store.events()
    for event in used:
        batch = allowed.get(event["batch"])
        if (not batch or any(event[k] != batch[k] for k in ("role", "keys", "payload", "bound"))
                or event["state"] not in ("success", "retry")):
            raise DataError("RECONCILIATION_REQUIRED")
    return frozenset(allowed)


def load_plan() -> dict:
    identity = (ROOT / "started").read_text()
    data = read_sealed(ROOT, "plan.json", identity)
    if (digest(data["requests"]) != APPROVED or data["backend"] != BACKEND
            or data["limits"] != asdict(dense_plan())):
        raise DataError("PLAN_MISMATCH")
    return data


def compatible(data: dict) -> dict:
    """Permit only the reviewed reconciliation migration, never a new deadline."""
    if not (ROOT / "started").exists() or (ROOT / "started").read_text() != ORIGINAL_PLAN:
        return data
    old = load_plan()
    if (dict(data, code=old["code"]) != old or data["code"]["commit"] != BASE
            or old["code"]["code_digest"] !=
            "84472343279781fc59e009c7fd8ab88e05f928d5347c09c31c2d3c6ed332ea59"):
        raise DataError("MIGRATION_MISMATCH")
    if not (ROOT / "reconciliation.json").is_file():
        raise DataError("NO_MIGRATION_RECORD")
    record = json.loads((ROOT / "reconciliation.json").read_bytes())
    if record != {"original": ORIGINAL_PLAN, "reader": data["code"]["code_digest"],
                  "zero_usage": [51, 52], "concurrency": 1, "minimum_interval_ms": 3050}:
        raise DataError("UNAPPROVED_READER")
    return old


def dry_run(path: Path) -> None:
    data = plan(visible(), path)
    check(data)
    data = compatible(json.loads(canonical(data)))
    ROOT.mkdir(exist_ok=True, mode=0o700)
    target = ROOT / "plan.json"
    if not target.exists() and not (ROOT / "started").exists():
        with target.open("xb") as file:
            file.write(canonical(data))
    if target.read_bytes() != canonical(data):
        raise DataError("PLAN_MISMATCH")
    hits = 0
    if (ROOT / "started").exists():
        store = VectorStore(ROOT, digest(data), dense_plan())
        try:
            approved_batches(data, store)
            hits = len(store.cache)
        finally:
            store.close()
    print(json.dumps({"stats": data["stats"], "cached_unique": hits, "plan": digest(data)}))


def indexes(scopes: list[Scope], cache: dict) -> dict[str, DenseIndex]:
    return {s.version: s.index(cache) for s in scopes}


def build(scopes: list[Scope], cache: dict) -> tuple[dict, dict]:
    start = time.perf_counter()
    bound = indexes(scopes, cache)
    with Lite(ROOT, build=True) as db:
        for index in bound.values():
            db.stage(index)
        seconds = time.perf_counter() - start
    return bound, {"build_s": seconds, "rows": sum(len(i.chunks) for i in bound.values()),
                   "versions": {k: i.version for k, i in bound.items()},
                   "db_bytes": (ROOT / "flat.db").stat().st_size,
                   "python_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "child_peak_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}


def probe(group: dict, begin: float, scopes: list[Scope], bound: dict, store: VectorStore,
          db: Lite, live: bool) -> dict:
    result = {}
    for s in scopes:
        index = bound[s.version]
        for sample, q in s.queries:
            key = vector_key("query", q)
            if key in group["keys"]:
                start = time.perf_counter()
                raw = db.search(index, store.cache[key], 50)
                end = time.perf_counter()
                result[digest([s.version, sample])] = {
                    "raw": raw, "batch_started_to_top50_s": end - begin if live else None,
                    "search_s": end - start, "key": key}
    return result


async def ingest(data: dict, scopes: list[Scope], ctx: EmbedContext) -> None:
    adapter, store = EmbeddingAdapter(), ctx.store
    docs = texts(scopes, "document")
    # Validate the first authorized batch before filling the pool; never a separate probe.
    if not store.cache:
        first = len(data["requests"][0]["keys"])
        await adapter.embed(list(dict.fromkeys(docs))[:first], "document", ctx)
    await adapter.embed(docs, "document", ctx)
    print("documents verified", len(store.cache), flush=True)
    bound, stats = build(scopes, store.cache)
    print("scopes verified", len(bound), flush=True)
    if not (ROOT / "build.json").exists():
        write_json(ROOT / "build.json", stats)
    with Lite(ROOT) as db:
        for index in bound.values():
            db.verify(index)

        async def record(group: dict, begin: float) -> None:
            result = await asyncio.to_thread(probe, group, begin, scopes, bound, store, db, True)
            write_json(ROOT / (digest(group) + ".timing"), result)

        ctx.on_batch = record
        await adapter.embed(texts(scopes, "query"), "query", ctx)
        for group in data["requests"]:
            if group["role"] != "query":
                continue
            file = ROOT / (digest(group) + ".timing")
            if not file.exists():
                write_json(file, probe(group, 0., scopes, bound, store, db, False))
    events = store.events()
    approved_batches(data, store)
    summary = {"id": digest(data), "events": events, "build": json.loads((ROOT / "build.json").read_bytes()),
               "queries": {digest(g): json.loads((ROOT / (digest(g) + ".timing")).read_bytes())
                           for g in data["requests"] if g["role"] == "query"}}
    write_json(ROOT / "sealed.json", summary)
    with (ROOT / "receipt").open("x") as output:
        output.write(digest(summary))
    print("successful", len(store.cache), "attempts", len(events),
          "tokens", sum(e["tokens"] for e in events))


async def run(path: Path, key: str) -> None:
    scopes = visible()
    data = plan(scopes, path)
    check(data)
    data = compatible(json.loads(canonical(data)))
    if read_sealed(ROOT, "plan.json", digest(data)) != json.loads(canonical(data)):
        raise DataError("PLAN_MISMATCH")
    if not re.fullmatch(r"[a-zA-Z0-9._~-]{1,512}", key):
        raise DataError("INVALID_CREDENTIAL")
    store = VectorStore(ROOT, digest(data), dense_plan())
    try:
        allow = approved_batches(data, store)
        if (ROOT / "receipt").exists():
            receipt = read_sealed(ROOT, "sealed.json", (ROOT / "receipt").read_text())
            if receipt["events"] != store.events() or receipt["id"] != digest(data):
                raise DataError("INCOMPLETE_VECTOR_RUN")
            print("sealed; zero dispatches")
            return
        async with httpx.AsyncClient(transport=_pool(MODEL, online=True), trust_env=False,
                                     headers={"Authorization": "Bearer " + key},
                                     timeout=store.plan.timeout_seconds) as client:
            await ingest(data, scopes, EmbedContext(store, counter(path), allow, client))
    finally:
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "online"])
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--confirmed-free-data-diagnostics-off", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "plan":
            dry_run(args.tokenizer)
        elif args.confirmed_free_data_diagnostics_off:
            # Do not inherit any model credential in Git, Milvus or worker processes.
            key = os.environ.pop("EMBEDDING_API_KEY", "")
            asyncio.run(run(args.tokenizer, key))
        else:
            raise DataError("NO_APPROVAL")
    except DataError as exc:
        print(exc.code)
        return 1
    except Exception as exc:
        print("VECTOR_RUN_FAILED", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
