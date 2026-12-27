"""Pure two-channel RRF and a concurrent adapter for scope-bound retrievers."""
import asyncio
from dataclasses import dataclass, replace

from deeprag.config import HybridPlan
from deeprag.data.contracts import DataError, digest

from .bm25 import Hit
from .dense import Binding, Retriever
from .order import Parent, validate_order


def ranking(hits: list[Hit]) -> list:
    return [[h.chunk_id, h.score] for h in hits]


def identity(hit: Hit) -> tuple:
    return hit.corpus_version, hit.document_id, hit.text, hit.sentence_ids


def _unique(hits: list[Hit]) -> list[Hit]:
    seen = {}
    for pos, h in enumerate(hits, 1):
        old = seen.get(h.chunk_id)
        # Accept repeated copies and physical ranks, including already compacted next ranks.
        if type(h.rank) is not int or h.rank not in (pos, old.rank if old else len(seen) + 1):
            raise DataError("INVALID_RANK")
        if old is not None and replace(h, rank=old.rank) != old:
            raise DataError("CONFLICTING_HIT")
        seen.setdefault(h.chunk_id, h)
    result = [replace(h, rank=i) for i, h in enumerate(seen.values(), 1)]
    validate_order(ranking(result))
    return result


@dataclass(frozen=True)
class Fusion:
    union: list[Hit]
    pool: list[Hit]
    contributions: dict

    def parent(self) -> Parent:
        return Parent(tuple((h.chunk_id, h.score) for h in self.pool), digest(ranking(self.pool)))


def fuse(bm25: list[Hit], dense: list[Hit], k: int, depth: int) -> Fusion:
    if type(k) is not int or k < 1 or type(depth) is not int or depth < 1:
        raise DataError("INVALID_K")
    if len({h.corpus_version for h in bm25 + dense}) > 1:
        raise DataError("WRONG_SCOPE")
    entries, contributions, versions = {}, {}, []
    for name, lane in (("bm25", bm25), ("dense", dense)):
        indexes = {h.index_version for h in lane}
        if len(indexes) > 1:
            raise DataError("WRONG_INDEX")
        versions.append(next(iter(indexes), None))
        for h in _unique(lane):
            cid = h.chunk_id
            if identity(entries.setdefault(cid, h)) != identity(h):
                raise DataError("CONFLICTING_HIT")
            contributions.setdefault(cid, {})[name] = {
                "rank": h.rank, "score": h.score, "contribution": 1 / (k + h.rank)}
    version = digest(["rrf-v1", k, depth, versions])
    scores = {cid: sum(x["contribution"] for x in parts.values())
              for cid, parts in contributions.items()}
    union = [replace(entries[c], score=scores[c], rank=i, index_version=version)
             for i, c in enumerate(sorted(entries, key=lambda key: (-scores[key], key)), 1)]
    return Fusion(union, union[:depth], contributions)


class HybridRetriever:
    def __init__(self, bm25: Retriever, dense: Retriever, plan: HybridPlan) -> None:
        if bm25.scope != dense.scope or bm25.catalog != dense.catalog:
            raise DataError("WRONG_SCOPE")
        self.scope, self.plan = bm25.scope, plan
        self.lanes = bm25, dense
        self.version = digest(["hybrid-v1", bm25.version, dense.version, plan.bm25_depth,
                               plan.dense_depth, plan.rrf_k, plan.pool_size])

    async def search(self, query: str, scope: Binding, top_k: int, ctx: dict) -> list[Hit]:
        p = self.plan
        if scope != Binding(self.scope, self.version, digest(query)):
            raise DataError("WRONG_SCOPE")
        if type(top_k) is not int or not 1 <= top_k <= p.pool_size:
            raise DataError("INVALID_K")
        depths = (p.bm25_depth, p.dense_depth)
        results = await asyncio.gather(*(
            lane.search(query, Binding(self.scope, lane.version, scope.query), depth, ctx[name])
            for lane, depth, name in zip(self.lanes, depths, ("bm25", "dense"), strict=True)
        ), return_exceptions=True)
        for i, hits in enumerate(results):
            if isinstance(hits, BaseException):
                raise DataError("CHANNEL_FAILURE") from hits
            lane = self.lanes[i]
            if (not isinstance(hits, list) or len(hits) > depths[i]
                    or i == 1 and len({h.chunk_id for h in hits}) != min(depths[i], len(lane.catalog))):
                raise DataError("INVALID_CHANNEL")
            for h in hits:
                chunk = lane.catalog.get(h.chunk_id)
                if (chunk is None or h.index_version != lane.version or
                        identity(h) != (self.scope, chunk.document_id, chunk.text, chunk.sentence_ids)):
                    raise DataError("INVALID_CHANNEL")
        merged = fuse(*results, p.rrf_k, p.pool_size)
        ctx["trace"]["fusion"] = merged
        return [replace(h, index_version=self.version) for h in merged.pool[:top_k]]
