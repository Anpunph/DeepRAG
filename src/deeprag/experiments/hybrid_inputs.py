"""Rebuild the approved parent projection without querying a vector store or any model."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from deeprag.config import B03_ROOT, SETTINGS, HybridPlan, hybrid_plan, load_config
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.data.corpus import PROTOCOLS, SIZES
from deeprag.retrieval.bm25 import Hit
from deeprag.retrieval.dense import sha
from deeprag.retrieval.hybrid import Fusion, fuse, ranking
from deeprag.retrieval.order import SCORE, validate_order
from deeprag.retrieval.rerank import MODEL, TOKENIZER, cache_key, pair_counter, request_body

from .benchmark import code_stamp
from .dense_eval import RANKS, SCORES, _check_settings, _receipt, validate
from .dense_inputs import E1, ROOT, SOURCE, read_sealed
from .ledger import read_json
from .retrieval import load_run

BASE = "872e5870179c124377487bccaef344e0eaa31758"
RUN = "p204-smoke-development-v1"
TARGET = B03_ROOT / "runs" / RUN
RANK_SEAL = "82452aa36127106933c482db5f62ec8da55572aef7945764d2340c63d4c0aa86"
METRICS = "51544a56dd053fbfc825c991474f517f0cbf1f47e6008e7021022ee34c44a60b"


def settings(p: HybridPlan) -> dict:
    MODEL.verify("reranker")
    if (SETTINGS != load_config() or p != hybrid_plan() or outside_repo(TARGET) != TARGET
            or SETTINGS.retrieval.top_k != p.top_k):
        raise DataError("CHANGED_CONFIG")
    service = replace(MODEL, batch_size=p.batch_size, concurrency=p.concurrency)
    return {"base": BASE, "run": RUN, "profile": SETTINGS.snapshot(), "hybrid": asdict(p),
            "service": asdict(service), "path": "/rerank", "tokenizer": TOKENIZER,
            "template": "xlmr-pair-v1", "chunking": "no-split-v1", "parents": [E1, RANK_SEAL, METRICS]}


def verify_sources() -> dict:
    original, receipt = _receipt()
    _check_settings(original)
    active = read_json(ROOT / "active.json")
    manifest = read_sealed(RANKS, "manifest.json", RANK_SEAL)
    if (manifest["plan"] != digest(original) or manifest["receipt"] != digest(receipt)
            or active["ranking_digest"] != RANK_SEAL or active["versions"] != receipt["build"]["versions"]
            or read_json(SCORES / "source.json") != active
            or sha((SOURCE / "checksums.json").read_bytes()) != E1
            or sha((SCORES / "metrics.json").read_bytes()) != METRICS):
        raise DataError("CHANGED_SOURCE")
    return manifest


@dataclass(frozen=True)
class Case:
    sample: str
    partition: str
    protocol: str
    scope: str
    query: str
    fusion: Fusion
    trace: dict

    @property
    def key(self) -> str:
        return digest([self.partition, self.protocol, self.sample, self.scope])


def _lane(row: dict, scope: dict, depth: int) -> list[Hit]:
    if row["error"]:
        raise DataError("CHANNEL_FAILURE")
    pairs = row["ranking"][:depth]
    validate_order(pairs)
    if len({k for k, _ in pairs}) != len(pairs):
        raise DataError("DUPLICATE_SOURCE")
    return [Hit(c.document_id, cid, rank, s, row["corpus_version"], row["index_version"],
                c.text, c.sentence_ids) for rank, (cid, s) in enumerate(pairs, 1)
            for c in (scope["catalog"][cid],)]


def stage(rows: list, depth: int, exhaustive: bool, parent: str, order: str = SCORE) -> dict:
    return dict(ranking=rows, requested_depth=depth, actual_depth=len(rows), exhaustive=exhaustive,
                order_version=order, parent_digest=parent, ranking_digest=digest(rows))


def cases(p: HybridPlan) -> list[Case]:
    manifest = verify_sources()
    results = []
    for partition in SIZES:
        expected = None
        for protocol in PROTOCOLS:
            meta, labels, scopes, bm25, _ = load_run(SOURCE, partition, protocol)
            members = meta["participants"]
            questions = [(k, labels[k]["question"]) for k in members]
            if ((expected and expected != questions) or [r["sample_id"] for r in bm25] != members):
                raise DataError("UNPAIRED_INPUT")
            expected = questions
            dense = {}
            for version, scope in scopes.items():
                name = version + ".json"
                source = read_sealed(RANKS, name, manifest["files"][name])
                for r in source["rows"]:
                    sample = r["sample_id"]
                    if (sample not in scope["participants"] or sample in dense
                            or r["index_version"] != digest(source["spec"])
                            or r["corpus_version"] != version):
                        raise DataError("WRONG_DENSE_SOURCE")
                    dense[sample] = r
            if set(dense) != set(members):
                raise DataError("MISSING_QUERY")
            for (key, q), b in zip(questions, bm25, strict=True):
                version = b["corpus_version"]
                scope, d = scopes[version], dense[key]
                validate(d, b, scope, q)
                left, right = _lane(b, scope, p.bm25_depth), _lane(d, scope, p.dense_depth)
                merged = fuse(left, right, p.rrf_k, p.pool_size)
                left_stage, right_stage = [
                    stage(ranking(lane), depth, len(row["ranking"]) <= depth,
                          digest([row["index_version"], row["ranking"]]))
                    for row, lane, depth in ((b, left, p.bm25_depth), (d, right, p.dense_depth))]
                union = stage(ranking(merged.union), p.bm25_depth + p.dense_depth, True,
                              digest([left_stage, right_stage, p.rrf_k]))
                pool = stage(ranking(merged.pool), p.pool_size, len(merged.union) <= p.pool_size,
                             digest(union))
                trace = {"sample_id": key, "scope": version, "query_digest": digest(q),
                         "partition": partition, "protocol": protocol, "bm25": left_stage,
                         "dense": right_stage, "union": union, "pool": pool,
                         "contributions": merged.contributions, "texts": [digest(h.text) for h in merged.pool],
                         "indexes": [b["index_version"], d["index_version"]],
                         "e3": stage(pool["ranking"][:p.top_k], p.top_k, len(merged.pool) <= p.top_k,
                                     digest(pool))}
                results.append(Case(key, partition, protocol, version, q, merged, trace))
    if len({x.key for x in results}) != sum(SIZES.values()) * len(PROTOCOLS):
        raise DataError("SAMPLE_COUNT")
    return results


def requests(items: list[Case], config: dict, tokenizer: Path) -> list[dict]:
    count = pair_counter(tokenizer)
    rows = []
    for case in items:
        pool = case.fusion.pool
        if not pool or len(pool) > config["service"]["batch_size"]:
            raise DataError("UNSUPPORTED_POOL")
        lengths = [count(case.query, h.text) for h in pool]
        # Keep every pair even below a conservative 512-token service window.
        if max(lengths) + 5 > 512:
            raise DataError("UNVERIFIED_PAIR_LENGTH")
        actual = sum(lengths)
        rows.append({"id": case.key, "input": digest(case.trace), "count": len(pool),
                     "cache": cache_key(case.query, pool, digest(config)),
                     "payload": sha(request_body(case.query, pool)), "max_pair": max(lengths),
                     "tokens": actual, "bound": actual + 5 * len(pool)})
    return rows


def preflight(tokenizer: Path) -> tuple[list[Case], dict]:
    p = hybrid_plan()
    config = settings(p)
    items = cases(p)
    rows = requests(items, config, tokenizer)
    first = next(i for i, c in enumerate(items) if c.partition == "Smoke" and len(c.fusion.pool) == 50)
    distinct = {r["cache"]: r for r in rows}
    info = {"cases": len(rows), "requests": len(distinct), "pairs": sum(r["count"] for r in rows),
            "tokens": sum(r["tokens"] for r in distinct.values()),
            "bound": sum(r["bound"] for r in distinct.values()), "max_pair": max(r["max_pair"] for r in rows),
            "unique_questions": len({c.query for c in items}), "first": first}
    if (info["requests"] > p.max_requests or info["bound"] > p.max_total_tokens
            or any(r["bound"] > p.tpm for r in rows)):
        raise DataError("INSUFFICIENT_BUDGET")
    return items, {"config": config, "config_digest": digest(config), "requests": rows,
                   "summary": info, "code": code_stamp()}
