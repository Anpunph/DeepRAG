"""Bounded P2-04/05 campaign. The compatibility probe is the first real full pool."""
import argparse
import asyncio
import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path

import httpx

from deeprag.config import HybridPlan, hybrid_plan
from deeprag.data.contracts import DataError, canonical, digest
from deeprag.generation.transport import _pool
from deeprag.retrieval.hybrid import ranking
from deeprag.retrieval.order import RERANK
from deeprag.retrieval.rerank import MODEL, RerankContext, RerankerAdapter

from .hybrid_inputs import BASE, TARGET, Case, preflight, stage
from .ledger import exclusive, publish, read_json
from .rerank_calls import PoolLedger, PoolTransport, verify_events

REQUESTS = "b7a081a6067301efeb50728909ffe812f2cd4c3c9d73a94798acd89587ea84cd"
CONFIG = "d3d6280f0bb2d5395e25e8e96acd8c576ee00ffcc25c673d3cadf7ebd085314b"


def authorize(plan: dict) -> None:
    if (plan["code"]["commit"] != BASE or plan["code"]["branch"] != "feat/phase2-hybrid-rerank"
            or digest(plan["requests"]) != REQUESTS or plan["config_digest"] != CONFIG
            or digest(plan["config"]) != CONFIG):
        raise DataError("UNAPPROVED_PLAN")


def parents(items: list[Case], plan: dict, create: bool) -> None:
    directory = TARGET / "parents"
    values = {"plan.json": plan, "pools.json": [c.trace for c in items]}
    if create and not directory.exists() and not (TARGET / "started").exists():
        publish(directory, values)
    for name, value in values.items():
        if canonical(read_json(directory / name)) != canonical(value):
            raise DataError("CHANGED_PARENT")


def result(case: Case, hits: list, key: str) -> dict:
    pool = case.trace["pool"]
    after = stage(ranking(hits), len(hits), True, digest(pool), RERANK)
    ranks = case.fusion.parent().ranks()
    changes = [[h.chunk_id, ranks[h.chunk_id], h.rank, ranks[h.chunk_id] - h.rank] for h in hits]
    return {"id": case.key, "cache": key, "input": digest(case.trace), "e4": after,
            "changes": changes}


async def execute(items: list[Case], plan: dict, p: HybridPlan, transport: PoolTransport) -> list:
    adapter = RerankerAdapter()
    results = [None] * len(items)
    first = plan["summary"]["first"]
    if len(items[first].fusion.pool) != p.pool_size or items[first].partition != "Smoke":
        raise DataError("WRONG_FIRST_POOL")

    async def process(i: int) -> None:
        case = items[i]
        key = plan["requests"][i]["cache"]
        ctx = RerankContext(p, plan["config_digest"], case.fusion.parent(), key, transport.send)
        hits = await adapter.rerank(case.query, case.fusion.pool, len(case.fusion.pool), ctx)
        results[i] = result(case, hits, key)

    await process(first)
    print("Smoke full pool accepted", flush=True)
    queue = iter(i for i in range(len(items)) if i != first)
    errors = []

    async def worker() -> None:
        for i in queue:
            if errors:
                return
            try:
                await process(i)
            except Exception as exc:
                transport.ledger.halted = True
                errors.append(exc)
                return

    await asyncio.gather(*(worker() for _ in range(p.concurrency)))
    if errors:
        raise errors[0]
    return results


async def online(items: list[Case], plan: dict, p: HybridPlan, token: str) -> None:
    authorize(plan)
    parents(items, plan, False)
    if not re.fullmatch(r"[a-zA-Z0-9._~-]{1,512}", token):
        raise DataError("INVALID_CREDENTIAL")
    if (TARGET / "sealed").exists():
        raise DataError("ALREADY_SEALED_USE_REPLAY")
    ledger = PoolLedger(TARGET, plan, p)
    model = replace(MODEL, concurrency=p.concurrency, batch_size=p.batch_size)
    model.verify("reranker")
    async with httpx.AsyncClient(transport=_pool(model, online=True), trust_env=False,
                                 headers={"Authorization": "Bearer " + token},
                                 timeout=p.timeout_seconds) as client:
        results = await execute(items, plan, p, PoolTransport(ledger, client))
    last = verify_events(ledger.events, plan["requests"], p, ledger.started)
    if set(last) != set(ledger.rows) or any(e["state"] != "success" for e in last.values()):
        raise DataError("INCOMPLETE_BATCH")
    parents(items, plan, False)
    journal = read_json(ledger.path)
    if journal["seal"] != digest([digest(plan), ledger.started, ledger.events]):
        raise DataError("CHANGED_CHECKPOINT")
    receipt = {"plan": digest(plan), "journal": digest(journal), "results": digest(results),
               "finished": time.time()}
    publish(TARGET / "sealed", {"events.json": journal, "results.json": results, "receipt.json": receipt})
    print("sealed", len(results), len(ledger.events), sum(e["charged"] for e in ledger.events))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "online"])
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--confirmed-free-data-diagnostics-off", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        token = ""
        if args.action == "online":
            if not args.confirmed_free_data_diagnostics_off:
                raise DataError("NO_APPROVAL")
            if (TARGET / "sealed").exists():
                raise DataError("ALREADY_SEALED_USE_REPLAY")
            token = os.environ.pop("RERANKER_API_KEY", "")
        items, plan = preflight(args.tokenizer)
        authorize(plan)
        TARGET.mkdir(mode=0o700, exist_ok=True)
        with exclusive(TARGET):
            if args.action == "plan":
                parents(items, plan, True)
                hits = 0
                if (TARGET / "started").exists():
                    ledger = PoolLedger(TARGET, plan, hybrid_plan())
                    hits = sum(e["state"] == "success" for e in ledger.last.values())
                print(json.dumps(dict(plan["summary"], hits=hits, new_requests=plan["summary"]["requests"]-hits)))
            else:
                asyncio.run(online(items, plan, hybrid_plan(), token))
    except DataError as exc:
        print(exc.code)
        return 1
    except Exception as exc:
        print("RERANK_FAILED", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
