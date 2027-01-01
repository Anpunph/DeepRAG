"""P3-03 and P3-04. No labels, arbitrary filters, scores across queries or implicit hops."""
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter_ns, process_time_ns
from typing import Callable

import numpy as np

from deeprag.data.contracts import DataError, digest
from deeprag.experiments.channel import Channel
from deeprag.query.contracts import QueryDecision
from deeprag.retrieval import embedding, rerank
from deeprag.retrieval.bm25 import CONFIG, Hit
from deeprag.retrieval.chunks import Chunk
from deeprag.retrieval.dense import Binding, DenseIndex, Exact, Retriever, sha
from deeprag.retrieval.hybrid import HybridRetriever, fuse, ranking
from deeprag.retrieval.lite import Lite

from .calls import Gateway
from .ledger import Cap
from .profile import E7, Scope, Trial


class ScopedBM25:
    """One lazy restricted worker. Serialize the entire pipe exchange, even on cancellation."""

    def __init__(self, index: DenseIndex):
        self.index = index
        self.version = digest(dict(corpus=index.scope, config=CONFIG,
                                   chunks=[c.visible() for c in index.chunks]))
        self.channel = None
        self.lock = Lock()
        self.closed = False

    def call(self, payload: dict) -> dict:
        with self.lock:
            if self.closed:
                raise DataError("WORKER_CLOSED")
            if self.channel is None:
                self.channel = Channel(dict(corpus_version=self.index.scope,
                                            chunks=[c.visible() for c in self.index.chunks]))
            if self.channel.version != self.version:
                raise DataError("WRONG_INDEX")
            try:
                return self.channel.call(payload)
            except Exception:
                # An incomplete pipe reply must not be consumed by the next query.
                self.closed = True
                raise

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.channel is not None:
                self.channel.close()


@dataclass(frozen=True)
class Resources:
    index: DenseIndex
    backend: Lite | Exact
    count: Callable[[str], int]
    pair_count: Callable[[str, str], int]
    meter: str = "synthetic"

    @classmethod
    def pinned(cls, index: DenseIndex, backend: Lite | Exact, encoder: Path,
               scorer: Path) -> "Resources":
        return cls(index, backend, embedding.counter(encoder), rerank.pair_counter(scorer), "pinned")

    def check(self, trial: Trial, gateway: Gateway) -> None:
        trial.validate(self.index, gateway.journal.profile)
        if (type(self.backend) is not {"exact": Exact, "lite": Lite}[trial.backend]
                or trial.meter != self.meter):
            raise DataError("WRONG_BACKEND")
        if trial.backend == "lite" and self.index.name not in self.backend.ready:
            raise DataError("UNBOUND_INDEX")


@dataclass(frozen=True)
class HopContext:
    gateway: Gateway
    resources: Resources
    number: int
    parent: str
    sparse: ScopedBM25


@dataclass(frozen=True)
class HopTrace:
    hop: int
    scope: str
    depth: int
    query: str
    decision: dict
    parent: str
    versions: dict
    vector: dict
    bm25: list
    dense: list
    union: list
    contributions: dict
    pool: list
    pool_key: str
    reranked: list
    chunks: dict
    work: dict

    def validate(self) -> None:
        if (self.hop not in (1, 2, 3) or self.depth not in (25, 50, E7["e7_equal"][self.hop - 1])
                or self.hop == 3 and self.decision.get("source") != "feedback"
                or self.query != self.decision["query"] or self.vector["query"] != digest(self.query)
                or self.vector["key"] != embedding.vector_key("query", self.query,
                                                             self.versions["namespace"])):
            raise DataError("INVALID_HOP")
        catalog = {k: Chunk.parse(v) for k, v in self.chunks.items()}
        if any(k != c.chunk_id for k, c in catalog.items()):
            raise DataError("CHUNK_CONFLICT")

        def hits(kind: str, rows: list) -> list[Hit]:
            if (len(rows) > self.depth or len({k for k, _ in rows}) != len(rows)
                    or any(k not in catalog for k, _ in rows)):
                raise DataError("INVALID_LANE")
            return restore_hits(rows, catalog, self.scope, self.versions[kind])

        fused = fuse(hits("bm25", self.bm25), hits("dense", self.dense), 60, self.depth)
        if (self.union != ranking(fused.union) or self.pool != ranking(fused.pool)
                or self.contributions != fused.contributions
                or set(catalog) != set(self.contributions)
                or self.pool_key != pool_key(self.query, fused.pool, self.versions)):
            raise DataError("PARENT_POOL")
        scores = dict(self.reranked)
        if set(scores) != {h.chunk_id for h in fused.pool}:
            raise DataError("INCOMPLETE_RERANK")
        if self.pool:
            ordered = rerank.reorder(fused.pool, [scores[h.chunk_id] for h in fused.pool],
                                     fused.parent())
            if self.reranked != ranking(ordered):
                raise DataError("RERANK_ORDER")
        if self.work["candidates"] != len(self.bm25) + len(self.dense) or (
                self.work["pairs"] != len(self.pool)):
            raise DataError("INVALID_WORK")

    @property
    def ranking_id(self) -> str:
        # Cross-run comparison excludes clocks, approval IDs and execution attempts.
        return digest([self.hop, self.scope, self.versions, self.vector, self.bm25, self.dense,
                       self.union, self.pool_key, self.reranked, self.chunks])

    def top(self) -> list[Chunk]:
        return [Chunk.parse(self.chunks[k]) for k, _ in self.reranked[:10]]


def restore_hits(rows: list, catalog: dict[str, Chunk], scope: str, version: str) -> list[Hit]:
    return [Hit(c.document_id, k, i, score, scope, version, c.text, c.sentence_ids)
            for i, (k, score) in enumerate(rows, 1) for c in (catalog[k],)]


def pool_key(query: str, pool: list[Hit], versions: dict) -> str:
    namespace = digest(["ordered-pool-v1", versions, digest(query)])
    return (rerank.cache_key(query, pool, namespace) if pool
            else digest([namespace, "empty"]))


def _visible(c: Chunk) -> dict:
    return dict(c.visible(), sentences=list(c.sentences), sentence_ids=list(c.sentence_ids))


async def retrieve_hop(query: QueryDecision, scope: Scope, ctx: HopContext) -> HopTrace:
    """Only the exact decision released by the runner's verified predecessor can dispatch."""
    gateway, resources = ctx.gateway, ctx.resources
    journal = gateway.journal
    trial, profile = journal.trial, journal.profile
    step = f"retrieve_{ctx.number}"
    if (type(query) is not QueryDecision or query.stop_reason or not query.query
            or not 1 <= ctx.number <= trial.hops or scope != trial.scope
            or ctx.number == 3 and query.source != "feedback"
            or query.source == "feedback" and (trial.arm not in E7 or ctx.number == 1)
            or digest(journal.node(step + "_decision", ctx.parent)) != digest(asdict(query))):
        raise DataError("UNAPPROVED_QUERY")
    resources.check(trial, gateway)
    if ctx.sparse.index.version != resources.index.version:
        raise DataError("WRONG_SCOPE")
    text, qid = query.query, digest(query.query)
    strategy = profile.strategy(trial.arm, ctx.number)
    depth = strategy.pool_size
    index = resources.index
    namespace = digest([profile.version, profile.space, trial.arm, trial.meter, E7.get(trial.arm, depth), scope.identity,
                        index.version, "verbatim-v1"])
    vector_key = embedding.vector_key("query", text, namespace)
    parent = digest([ctx.parent, asdict(query), vector_key])
    previous = journal.node(step, parent)
    if previous is not None:
        trace = HopTrace(**previous)
        trace.validate()
        if trace.vector["key"] != vector_key or trace.parent != parent or trace.scope != index.scope:
            raise DataError("STALE_QUERY")
        return trace

    journal.begin(step, parent)

    tokens = resources.count(text)
    if type(tokens) is not int or not 1 <= tokens <= profile.query_tokens:
        raise DataError("QUERY_LIMIT")
    bound = math.ceil(tokens * 1.1) + 8
    body = embedding.payload([text])
    response = await gateway.exchange(step, "embed", parent, body, Cap(1, bound, 0, 0),
                                      cache=vector_key)
    raw = embedding.parse(response, 1)
    vector = dict(query=qid, key=vector_key, payload=sha(body), position=0, sha256=sha(raw))
    vector_parent = digest([parent, vector])
    saved = journal.node(step + "_lanes", vector_parent)
    scope_id = scope.identity
    sparse_version = ctx.sparse.version
    versions = dict(namespace=namespace, bm25=sparse_version, dense=index.version,
                    space=profile.space, scorer=profile.rerank_revision, depth=depth)
    if saved is None:
        journal.begin(step + "_lanes", vector_parent)
        bm = Retriever(scope_id, index.chunks, sparse_version, channel=ctx.sparse)
        dense = Retriever(scope_id, index.chunks, index.version, dense=index,
                          backend=resources.backend)
        hybrid = HybridRetriever(bm, dense, strategy)
        facts = {"trace": {}, "bm25": {"trace": {}},
                 "dense": {"trace": {}, "vector_query": vector["query"],
                           "vector": np.frombuffer(raw, dtype="<f4")}}
        start, cpu = perf_counter_ns(), process_time_ns()
        await hybrid.search(text, Binding(scope_id, hybrid.version, qid), depth, facts)
        sparse, flat = facts["bm25"]["trace"], facts["dense"]["trace"]
        work = dict(search_ns=perf_counter_ns() - start, parent_cpu_ns=process_time_ns() - cpu,
                    bm25_ns=sparse["ns"], native=flat.get("native", 0),
                    exact_scanned=flat.get("exact_scanned", 0),
                    bm25_scope=len(index.chunks), lanes=2)
        merged = facts["trace"]["fusion"]
        saved = dict(bm25=sparse["ranking"], dense=flat.get("reference", []),
                     work=work, pool=pool_key(text, merged.pool, versions))
        journal.node(step + "_lanes", vector_parent, saved)

    fused = fuse(restore_hits(saved["bm25"], index.catalog, scope_id, versions["bm25"]),
                 restore_hits(saved["dense"], index.catalog, scope_id, versions["dense"]),
                 strategy.rrf_k, depth)
    pool = fused.pool
    key = pool_key(text, pool, versions)
    if saved["pool"] != key:
        raise DataError("PARENT_POOL")
    ordered = []
    if pool:
        lengths = [resources.pair_count(text, hit.text) for hit in pool]
        if any(type(n) is not int or not 0 < n <= profile.pair_tokens - 5 for n in lengths):
            raise DataError("PAIR_LIMIT")
        limit = Cap(1, sum(lengths) + 5 * len(pool), len(pool), 0)
        dependency = digest([vector_parent, key, saved["bm25"], saved["dense"]])

        async def send(identity: str, data: bytes) -> list[float]:
            if identity != key or data != rerank.request_body(text, pool):
                raise DataError("REQUEST_REPLACED")
            result = await gateway.exchange(step, "rerank", dependency, data, limit, cache=key)
            return rerank.parse(result, len(pool))

        binding = rerank.RerankContext(strategy, digest(["ordered-pool-v1", versions, qid]),
                                       fused.parent(), key, send)
        ordered = await rerank.RerankerAdapter().rerank(text, pool, len(pool), binding)
    work = dict(saved["work"], candidates=len(saved["bm25"]) + len(saved["dense"]), pairs=len(pool))
    trace = HopTrace(ctx.number, scope_id, depth, text, asdict(query), parent, versions, vector,
                     saved["bm25"], saved["dense"], ranking(fused.union), fused.contributions,
                     ranking(pool), key, ranking(ordered),
                     {h.chunk_id: _visible(index.catalog[h.chunk_id]) for h in fused.union}, work)
    trace.validate()
    journal.node(step, parent, asdict(trace))
    return trace
