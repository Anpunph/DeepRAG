"""Read-only cache inspection and paired scoring. No dispatch or fallback on a miss."""
import argparse
import asyncio
import json
import os
import subprocess

from deeprag.config import hybrid_plan
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.data.corpus import PROTOCOLS, SIZES
from deeprag.evaluation.hybrid import LANES, compare
from deeprag.retrieval.dense import sha
from deeprag.retrieval.rerank import RerankContext, RerankerAdapter

from .benchmark import PROJECT, code_stamp, distribution
from .dense_eval import SCORES
from .dense_inputs import SOURCE, read_sealed
from .hybrid_inputs import TARGET, cases, settings, verify_sources
from .hybrid_run import authorize, parents, result
from .ledger import publish, read_json
from .rerank_calls import verify_events
from .retrieval import _encode, load_run

PLAN = "53e70d550f16cc832e72ada4c01aae6305a467292d1152bf185cc178a21813a3"
RECEIPT = "4dc2e3606f0d7f99e451393dfabb9f32f0a65b7fdaef8d975f17c6c3f179038e"
OUTPUT = TARGET / "evaluation"
POLICY = PROJECT / "policies/p204-score-v1.json"


def check_config(plan: dict) -> None:
    authorize(plan)
    if (digest(plan) != PLAN or digest(settings(hybrid_plan())) != plan["config_digest"]
            or digest(plan["code"]["files"]) != plan["code"]["code_digest"]):
        raise DataError("INCOMPATIBLE_PLAN")
    source = plan["code"]
    if (read_json(POLICY) != {"base": source["commit"], "plan": PLAN, "receipt": RECEIPT,
                              "producer": source["code_digest"], "reader": code_stamp()["code_digest"]}
            or subprocess.run(["git", "merge-base", "--is-ancestor", source["commit"], "HEAD"],
                              cwd=PROJECT, env={}).returncode):
        raise DataError("INCOMPATIBLE_READER")


def sealed(plan: dict) -> tuple[dict, list]:
    directory = TARGET / "sealed"
    receipt = read_sealed(directory, "receipt.json", RECEIPT)
    journal = read_sealed(directory, "events.json", receipt["journal"])
    results = read_sealed(directory, "results.json", receipt["results"])
    events, started = journal["events"], journal["started"]
    if (receipt["plan"] != PLAN or journal["seal"] != digest([PLAN, started, events])
            or digest(read_json(TARGET / "checkpoint.json")) != receipt["journal"]
            or (TARGET / "started").is_symlink()
            or (TARGET / "started").read_text() != digest([PLAN, started])):
        raise DataError("BAD_SEAL")
    last = verify_events(events, plan["requests"], hybrid_plan(), started)
    if (set(last) != {r["cache"] for r in plan["requests"]}
            or any(e["state"] != "success" for e in last.values())
            or len(results) != len(plan["requests"])):
        raise DataError("INCOMPLETE_BATCH")
    return journal, results


async def match(items: list, plan: dict, journal: dict, results: list) -> None:
    """Verify all inputs, the response-to-pool mapping, order and deltas against raw scores."""
    responses = {e["key"]: e for e in journal["events"] if e["state"] == "success"}

    async def cached(key: str, body: bytes) -> list:
        if key not in responses or responses[key]["payload"] != sha(body):
            raise DataError("CACHE_MISS")
        return responses[key]["scores"]

    p = hybrid_plan()
    adapter = RerankerAdapter()
    for c, row, saved in zip(items, plan["requests"], results, strict=True):
        key = row["cache"]
        pool = c.fusion.pool
        if row["input"] != digest(c.trace) or row["id"] != c.key or row["count"] != len(pool):
            raise DataError("CHANGED_INPUT")
        ctx = RerankContext(p, plan["config_digest"], c.fusion.parent(), key, cached)
        hits = await adapter.rerank(c.query, pool, len(pool), ctx)
        if digest(result(c, hits, key)) != digest(saved):
            raise DataError("CHANGED_RERANKING")


def performance(events: list) -> dict:
    successes = [e for e in events if e["state"] == "success"]
    duration = max(e["start"] + e["elapsed"] for e in events) - min(e["start"] for e in events)
    return {"attempts": len(events), "successes": len(successes),
            "retries": sum(e["attempt"] > 1 for e in events),
            "tokens": sum(sum(e["usage"]["tokens"]) for e in successes),
            "charged_tokens": sum(e["charged"] for e in events),
            "seconds": duration, "qps": len(successes) / duration,
            "latency_s": distribution([e["elapsed"] for e in successes])}


def verified() -> tuple:
    plan = read_sealed(TARGET / "parents", "plan.json", PLAN)
    check_config(plan)
    journal, results = sealed(plan)
    items = cases(hybrid_plan())
    parents(items, plan, False)
    asyncio.run(match(items, plan, journal, results))
    return items, plan, journal, results


def _check_replay(folder, files: dict) -> None:
    paths = {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()}
    if paths != set(files) or any(outside_repo(folder / k) != folder / k
                                   or (folder / k).read_bytes() != _encode(k, v)
                                   for k, v in files.items()):
        raise DataError("REPLAY_MISMATCH")


def score(replay: bool) -> dict:
    code = code_stamp()["code_digest"]
    items, plan, journal, results = verified()
    history = read_sealed(SCORES, "metrics.json", plan["config"]["parents"][2])
    events = journal["events"]
    groups, files = {}, {}
    for part, n in SIZES.items():
        for protocol in PROTOCOLS:
            name = f"{part}/{protocol}"
            batch = [(c, out) for c, out in zip(items, results, strict=True)
                     if c.partition == part and c.protocol == protocol]
            meta, labels, scopes, _, _ = load_run(SOURCE, part, protocol)
            if len(batch) != n:
                raise DataError("DENOMINATOR_MISMATCH")
            metrics, pairs = compare(meta["participants"], labels, scopes, batch, history[name])
            keys = {out["cache"] for _, out in batch}
            metrics["performance"] = performance([e for e in events if e["key"] in keys])
            groups[name] = metrics
            files[name + "/paired.jsonl"] = pairs
            files[name + "/failures.jsonl"] = [
                r for r in pairs if any(not r[k]["packing"]["complete"] for k in LANES)]
    files["metrics.json"] = groups
    files["source.json"] = dict(producer=plan["code"]["code_digest"], reader=code, plan=PLAN,
                                receipt=RECEIPT, config=plan["config_digest"], calls=performance(events),
                                prefix=50, cache_hits=len(items) - plan["summary"]["requests"])
    files["checksums.json"] = {name: sha(_encode(name, v)) for name, v in files.items()}
    check_config(plan)
    verify_sources()
    parents(items, plan, False)
    sealed(plan)
    if code_stamp()["code_digest"] != code:
        raise DataError("CHANGED_READER")
    if replay:
        _check_replay(OUTPUT, files)
    else:
        publish(OUTPUT, files)
    return dict(pairs=len(items), digest=digest(groups), new_calls=0, replay=replay)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["cache", "score", "replay"])
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "cache":
            print(json.dumps(dict(valid_hits=len(verified()[0]), new_calls=0)))
        else:
            print(json.dumps(score(args.action == "replay")))
    except DataError as exc:
        print(exc.code)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
