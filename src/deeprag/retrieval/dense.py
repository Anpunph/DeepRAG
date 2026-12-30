"""Trusted scope binding. No labels, paths, credentials or user-defined filters."""
import asyncio
import hashlib
import math
from dataclasses import dataclass
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np

from deeprag.data.contracts import DataError, digest

from .bm25 import Hit
from .chunks import Chunk, valid_id

DIM = 1024
EPS = 1e-5
BACKEND = {"type": "FLAT", "metric": "COSINE", "dim": DIM, "dtype": "<f4",
           "pymilvus": version("pymilvus"), "milvus-lite": version("milvus-lite"),
           "order": "float32 inner product desc, chunk_id asc", "tolerance": EPS}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def matrix(values: np.ndarray, count: int) -> np.ndarray:
    if (values.dtype != np.dtype("<f4") or values.shape != (count, DIM)
            or not np.isfinite(values).all()
            or np.any(np.abs(np.linalg.norm(values, axis=1) - 1) > EPS)):
        raise DataError("INVALID_UNIT_MATRIX")
    return values


def compare(raw: list, exact: list, k: int) -> dict:
    """Validate even native top-k calls against the complete legal reference."""
    scores = dict(exact)
    order = [key for key, _ in raw]
    if (len(order) != min(k, len(exact)) or len(set(order)) != len(order)
            or not set(order) <= scores.keys() or len(scores) != len(exact)):
        raise DataError("DENSE_MEMBERSHIP")
    errors = []
    inversions = []
    minimum = math.inf
    previous = math.inf
    for key, value in raw:
        if type(value) not in (float, int) or not math.isfinite(value) or value > previous:
            raise DataError("DENSE_ORDER")
        previous = value
        errors.append(abs(value - scores[key]))
        if scores[key] > minimum + 2 * EPS:
            raise DataError("DENSE_INVERSION")
        if scores[key] > minimum:
            inversions.append(key)
        minimum = min(minimum, scores[key])
    if max(errors, default=0) > EPS:
        raise DataError("DENSE_SCORE")
    expected = [key for key, _ in exact[:k]]
    missing = sorted(set(expected) - set(order))
    if any(scores[key] > minimum + 2 * EPS for key in missing):
        raise DataError("DENSE_BOUNDARY")
    return {"n": len(order), "max_error": max(errors, default=0), "missing_at_k": missing,
            "inversions": inversions,
            "changes": [[i, x, y] for i, (x, y) in enumerate(zip(order, expected), 1) if x != y]}


class Exact:
    """Synthetic matrix control without a staged Lite collection."""


def candidate_limits(size: int, k: int):
    """Probe one rank beyond K, widening only for a tie or numerical overlap."""
    limit = min(size, k + 1)
    while limit:
        yield limit
        if limit == size:
            break
        limit = min(size, 2 * limit)


class DenseIndex:
    def __init__(self, scope: str, chunks: tuple[Chunk, ...], vectors: np.ndarray,
                 namespace: str) -> None:
        ids = [c.chunk_id for c in chunks]
        if (not valid_id(scope) or not valid_id(namespace) or len(set(ids)) != len(ids)
                or ids != sorted(ids) or any(not valid_id(i) for i in ids)):
            raise DataError("INVALID_DENSE_SCOPE")
        self.scope = scope
        self.chunks = chunks
        self.vectors = matrix(vectors.copy(), len(ids))
        self.vectors.flags.writeable = False
        self.spec = {"scope": scope, "backend": BACKEND, "model": namespace,
                     "catalog": digest([c.visible() for c in chunks]),
                     "vectors": sha(self.vectors.tobytes())}
        self.version = digest(self.spec)
        self.name = "c_" + self.version
        self.catalog = {c.chunk_id: c for c in chunks}
        self.positions = {key: i for i, key in enumerate(ids)}

    def reference(self, vector: np.ndarray, k: int | None = None) -> list:
        matrix(vector[None, :], 1)
        values = self.vectors @ vector
        # Rows are in chunk_id order. A stable descending sort preserves exact ties.
        order = np.argsort(-values, kind="stable")[:k]
        return [[self.chunks[i].chunk_id, float(values[i])] for i in order]

    def _rescore(self, raw: list, vector: np.ndarray, k: int) -> list:
        # Preserve the pinned float32 GEMV four-row groups and its partial tail.
        # Empty slots are zero padding, never vectors outside the native candidates.
        rows = np.array([self.positions[key] for key, _ in raw])
        blocks, groups = np.unique(rows // 4, return_inverse=True)
        slots = groups * 4 + rows % 4
        size = 4 * len(blocks) - max(0, 4 * (blocks[-1] + 1) - len(self.chunks))
        candidates = np.zeros((size, DIM), dtype=self.vectors.dtype)
        candidates[slots] = self.vectors[rows]
        values = (candidates @ vector)[slots]
        scored = [[key, float(score)] for (key, _), score in zip(raw, values, strict=True)]
        return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:k]

    def search(self, vector: np.ndarray, k: int, backend, trace: dict) -> list[Hit]:
        if not self.chunks:
            return []
        if (type(k) is not int or k <= 0 or backend is None
                or type(backend) is not Exact and self.name not in backend.ready):
            raise DataError("UNBOUND_INDEX")
        size = len(self.chunks)
        if type(backend) is Exact:
            ref = self.reference(vector, k)
            trace.update(native=0, exact_scanned=size)
        else:
            for calls, limit in enumerate(candidate_limits(size, k), 1):
                raw = backend.search(self, vector, limit)
                keys = {key for key, _ in raw}
                if len(raw) != limit or len(keys) != limit or not keys <= self.positions.keys():
                    raise DataError("DENSE_MEMBERSHIP")
                scores = [score for _, score in raw]
                if not all(map(math.isfinite, scores)) or scores != sorted(scores, reverse=True):
                    raise DataError("DENSE_ORDER")
                # Both sides of the cut may differ from the reference by EPS.
                if limit == size or scores[k - 1] - scores[-1] > 2 * EPS:
                    break
            ref = self._rescore(raw, vector, k)
            trace.update(native=calls, exact_scanned=limit)
        trace["reference"] = ref
        return [Hit(c.document_id, key, rank, score, self.scope, self.version, c.text,
                    c.sentence_ids) for rank, (key, score) in enumerate(ref, 1)
                for c in (self.catalog[key],)]

    def diagnose(self, vector: np.ndarray, k: int, backend, trace: dict) -> None:
        """Index acceptance only. Native scores never supply the formal ranking."""
        start = perf_counter_ns()
        raw = backend.search(self, vector, len(self.chunks))
        ref = self.reference(vector)
        full = compare(raw, ref, len(ref))
        trace.update(raw=raw, full=full, full_ns=perf_counter_ns() - start, direct={})
        for depth in sorted({k, 10}):
            start = perf_counter_ns()
            native = backend.search(self, vector, depth)
            elapsed = perf_counter_ns() - start
            trace["direct"][str(depth)] = dict(raw=native, ns=elapsed, **compare(native, ref, depth))
        trace["reference"] = ref


@dataclass(frozen=True, slots=True)
class Binding:
    scope: str
    index: str
    query: str


class Retriever:
    """One bound scope. BM25 is delegated to the existing restricted Channel."""

    def __init__(self, scope: str, chunks: tuple[Chunk, ...], version_id: str, *,
                 channel=None, dense: DenseIndex | None = None, backend=None) -> None:
        if ((channel is None) == (dense is None) or not valid_id(scope)
                or (channel and channel.version != version_id)
                or (dense and (dense.scope != scope or dense.version != version_id
                               or dense.chunks != chunks or backend is None))):
            raise DataError("WRONG_INDEX")
        self.scope, self.version, self.catalog = scope, version_id, {c.chunk_id: c for c in chunks}
        if len(self.catalog) != len(chunks):
            raise DataError("DUPLICATE_CHUNK")
        self.channel, self.dense, self.backend = channel, dense, backend

    async def search(self, query: str, scope: Binding, top_k: int, ctx: dict) -> list[Hit]:
        if type(top_k) is not int or top_k < 1:
            raise DataError("INVALID_K")
        if type(query) is not str or scope != Binding(self.scope, self.version, digest(query)):
            raise DataError("WRONG_SCOPE")
        if self.dense is not None:
            if ctx["vector_query"] != scope.query:
                raise DataError("WRONG_QUERY")
            return await asyncio.to_thread(self.dense.search, ctx["vector"], top_k,
                                           self.backend, ctx["trace"])
        row = await asyncio.to_thread(self.channel.call, {"question": query, "top_k": top_k})
        ctx["trace"].update(row)
        ranks = row["ranking"]
        if (len(ranks) > top_k or len(set(k for k, _ in ranks)) != len(ranks)
                or any(k not in self.catalog or not math.isfinite(s) for k, s in ranks)
                or ranks != sorted(ranks, key=lambda p: (-p[1], p[0]))):
            raise DataError("INVALID_ORDER")
        return [Hit(c.document_id, key, i, s, self.scope, self.version, c.text, c.sentence_ids)
                for i, (key, s) in enumerate(ranks, 1) for c in (self.catalog[key],)]
