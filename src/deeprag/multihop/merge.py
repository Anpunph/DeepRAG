"""Interleave parent ranks. A later occurrence adds provenance, never a score."""
from dataclasses import dataclass
from itertools import zip_longest

from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.chunks import Chunk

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
    if len(traces) > 2 or any(t.hop != i for i, t in enumerate(traces, 1)):
        raise DataError("HOP_ORDER")
    if len({(t.scope, digest(t.versions), t.depth) for t in traces}) > 1:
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


def validate_merge(traces: list[HopTrace], result: Ranking) -> None:
    origins, catalog = _parents(traces)
    if (result.parents != tuple(t.ranking_id for t in traces)
            or result.origins != origins or result.catalog != catalog
            or result.cumulative != tuple(origins) or set(result.order) != set(origins)
            or len(result.order) != len(origins)):
        raise DataError("MERGE_MEMBERSHIP")
    first = {cid: min((s["rank"], s["hop"], cid) for s in sources)
             for cid, sources in origins.items()}
    if tuple(sorted(first, key=first.get)) != result.order:
        raise DataError("MERGE_ORDER")


def merge(traces: list[HopTrace]) -> Ranking:
    origins, catalog = _parents(traces)
    rounds = zip_longest(*(t.reranked for t in traces))
    order = tuple(dict.fromkeys(row[0] for group in rounds for row in group if row is not None))
    result = Ranking(tuple(origins), order, origins, catalog, tuple(t.ranking_id for t in traces))
    validate_merge(traces, result)
    return result
