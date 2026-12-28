"""Offline neighbor agreement and evidence quality, independent of a vector backend."""
import math
from dataclasses import dataclass

from deeprag.data.contracts import DataError
from deeprag.retrieval.order import validate_order

from .paired import ratio


@dataclass(frozen=True)
class SearchResult:
    # Identity binds scope, vector set, query vector, filter, seed and execution settings.
    identity: str
    ranking: list
    kind: str = "FLAT"


@dataclass(frozen=True)
class Measurements:
    k: int
    dimension: int
    eligible: dict[str, set]
    gold: frozenset
    params: dict
    training_size: int = 0
    built: bool = True
    restart_consistent: bool = True
    resources_ok: bool = True
    latency_ms: float | None = None


def _validate(kind: str, m: Measurements) -> None:
    fields = {"FLAT": set(), "HNSW": {"M", "efConstruction", "efSearch"},
              "IVF_FLAT": {"nlist", "nprobe"}, "IVF_PQ": {"nlist", "nprobe", "m", "nbits"}}
    p = m.params
    if (kind not in fields or set(p) != fields[kind]
            or any(type(v) is not int or v < 1 for v in [m.k, m.dimension, *p.values()])
            or type(m.training_size) is not int or m.training_size < 0
            or m.latency_ms is not None and (type(m.latency_ms) not in (int, float)
                                            or not math.isfinite(m.latency_ms) or m.latency_ms < 0)):
        raise DataError("INVALID_INDEX_CONFIGURATION")
    if kind == "HNSW" and (p["M"] < 2 or p["efConstruction"] < p["M"] or p["efSearch"] < m.k):
        raise DataError("INVALID_GRAPH")
    if kind.startswith("IVF"):
        if p["nprobe"] > p["nlist"] or m.training_size < p["nlist"]:
            raise DataError("INVALID_TRAINING")
        if kind == "IVF_PQ" and (m.dimension % p["m"] or p["nbits"] > 16
                                 or m.training_size < 2 ** p["nbits"]):
            raise DataError("INVALID_PQ")


def compare_index(exact: SearchResult, candidate: SearchResult, measurements: Measurements) -> dict:
    """One fixed query. Operational failures always fall back; never credit fallback hits."""
    m = measurements
    _validate(candidate.kind, m)
    if not exact.identity or exact.identity != candidate.identity or exact.kind != "FLAT":
        raise DataError("INDEX_IDENTITY")
    validate_order(exact.ranking)
    ids = [k for k, _ in exact.ranking]
    if len(ids) != len(m.eligible) or set(ids) != m.eligible.keys() or not m.gold:
        raise DataError("INVALID_REFERENCE")
    limit = min(m.k, len(ids))
    tied = 0 < limit < len(ids) and exact.ranking[limit - 1][1] == exact.ranking[limit][1]

    def quality(keys: list) -> dict:
        covered = {s for k in keys for s in m.eligible[k]} & m.gold
        return dict(evidence_recall=len(covered) / len(m.gold), complete=covered == m.gold)

    base = dict(k=m.k, limit=limit, boundary_tie=tied, exact=quality(ids[:limit]),
                kind=candidate.kind, latency_ms=m.latency_ms, fallback="FLAT")
    for flag in ("built", "restart_consistent", "resources_ok"):
        if getattr(m, flag) is not True:
            return dict(base, error=flag, neighbor_recall=None, candidate=None)
    validate_order(candidate.ranking)
    found = [k for k, _ in candidate.ranking]
    if len(found) != len(set(found)) or not set(found) <= m.eligible.keys() or len(found) < limit:
        raise DataError("FILTER_OR_DEPTH_MISMATCH")
    return dict(base, error=None, neighbor_recall=ratio(len(set(ids[:limit]) & set(found[:limit])), limit),
                candidate=quality(found[:limit]))
