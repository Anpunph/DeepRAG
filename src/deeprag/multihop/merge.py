"""Merge within-hop ranks without comparing scores across queries."""
from dataclasses import dataclass
from itertools import zip_longest

from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.chunks import Chunk

from .profile import E7
from .retrieval import HopTrace


@dataclass(frozen=True)
class Ranking:
    cumulative: tuple[str, ...]
    order: tuple[str, ...]
    origins: dict[str, list]
    catalog: dict[str, Chunk]
    parents: tuple[str, ...]

    def top(self) -> list[Chunk]:
        return [self.catalog[k] for k in self.order[:10]]


def _parents(traces: list[HopTrace]) -> tuple[dict, dict]:
    if (len(traces) > 3 or any(t.hop != i for i, t in enumerate(traces, 1))
            or any(t.decision.get("source") == "feedback" for t in traces[:-1])):
        raise DataError("HOP_ORDER")
    # Only the last slice of the equal E7 budget has a different depth.
    depths = tuple(t.depth for t in traces)
    if len(set(depths)) > 1 and depths != E7["e7_equal"]:
        raise DataError("MIXED_HOPS")
    if any(t.versions.get("depth", t.depth) != t.depth for t in traces):
        raise DataError("MIXED_HOPS")
    if len({(t.scope, digest(dict(t.versions, depth=None))) for t in traces}) > 1:
        raise DataError("MIXED_HOPS")
    catalog, sentences, origins = {}, {}, {}
    for trace in traces:
        trace.validate()
        for cid, row in trace.chunks.items():
            chunk = Chunk.parse(row)
            if catalog.setdefault(cid, chunk) != chunk:
                raise DataError("CHUNK_CONFLICT")
            for i, text in zip(chunk.sentence_ids, chunk.sentences, strict=True):
                if sentences.setdefault((chunk.document_id, i), text) != text:
                    raise DataError("SENTENCE_CONFLICT")
        for rank, (cid, score) in enumerate(trace.reranked, 1):
            origins.setdefault(cid, []).append(dict(hop=trace.hop, rank=rank, score=score,
                                                    query=trace.vector["query"], pool=trace.pool_key,
                                                    lanes=trace.contributions[cid]))
    return origins, catalog


def validate_merge(traces: list[HopTrace], result: Ranking, *,
                   original_fallback: bool = False) -> None:
    origins, catalog = _parents(traces)
    if (result.parents != tuple(t.ranking_id for t in traces)
            or result.origins != origins or result.catalog != catalog
            or result.cumulative != tuple(origins) or set(result.order) != set(origins)
            or len(result.order) != len(origins)):
        raise DataError("MERGE_MEMBERSHIP")
    if original_fallback and (len(traces) < 2 or traces[1].decision.get("source") != "original"):
        raise DataError("INVALID_FALLBACK")

    def priority(cid: str) -> tuple[int, int]:
        sources = origins[cid]
        if original_fallback:
            # A shared hit keeps its full-question rank, then competes with feedback.
            if any(s["hop"] == 2 for s in sources):
                sources = [s for s in sources if s["hop"] != 1]
            return min((s["rank"], 0 if s["hop"] == 2 else s["hop"]) for s in sources)
        return min((s["rank"], s["hop"]) for s in sources)

    if tuple(sorted(origins, key=priority)) != result.order:
        raise DataError("MERGE_ORDER")


def merge(traces: list[HopTrace], *, original_fallback: bool = False) -> Ranking:
    origins, catalog = _parents(traces)
    if original_fallback and len(traces) >= 2:
        # Keep the original question's order for shared hits. Do not compress the
        # first list: a unique hit at rank 20 must not become a rank-one hit.
        first, original, *extra = traces
        full_ids = {cid for cid, _ in original.reranked}
        exclusive = (row if row[0] not in full_ids else None for row in first.reranked)
        rounds = zip_longest(original.reranked, exclusive, *(t.reranked for t in extra))
    else:
        rounds = zip_longest(*(t.reranked for t in traces))
    order = tuple(dict.fromkeys(row[0] for group in rounds for row in group if row is not None))
    result = Ranking(tuple(origins), order, origins, catalog, tuple(t.ranking_id for t in traces))
    validate_merge(traces, result, original_fallback=original_fallback)
    return result
