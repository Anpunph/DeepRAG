"""Closed-pool Cross-Encoder. Transport receives only the approved body and its key."""
import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Awaitable, Callable

from tokenizers import Tokenizer

from deeprag.config import SETTINGS, HybridPlan
from deeprag.data.contracts import DataError, canonical, digest

from .bm25 import Hit
from .dense import sha
from .hybrid import ranking
from .order import RERANK, Parent, validate_order

TOKENIZER = "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"
MODEL = SETTINGS.reranker


def pair_counter(path: Path) -> Callable[[str, str], int]:
    data = path.read_bytes()
    if sha(data) != TOKENIZER:
        raise DataError("TOKENIZER_VERSION")
    tok = Tokenizer.from_buffer(data)
    tok.no_truncation()
    tok.no_padding()
    if tok.num_special_tokens_to_add(True) != 4:
        raise DataError("UNEXPECTED_TEMPLATE")

    @lru_cache(maxsize=8192)
    def length(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)

    return lambda q, text: length(q) + length(text) + 4


def request_body(query: str, pool: list[Hit]) -> bytes:
    if not query.strip() or not pool or any(not h.text.strip() for h in pool):
        raise DataError("EMPTY_INPUT")
    return canonical({"model": MODEL.model, "query": query, "documents": [h.text for h in pool],
                      "top_n": len(pool), "return_documents": False})


def cache_key(query: str, pool: list[Hit], namespace: str) -> str:
    return digest([namespace, MODEL.model, MODEL.base_url, TOKENIZER, "whole-pool-v1",
                   sha(request_body(query, pool)), [asdict(h) for h in pool]])


def parse(data: dict, n: int) -> list[float]:
    if data.get("model", MODEL.model) != MODEL.model:
        raise DataError("RESPONSE_MODEL_MISMATCH")
    rows = data.get("results")
    if not isinstance(rows, list) or len(rows) != n:
        raise DataError("RESULT_COUNT")
    values = {}
    for row in rows:
        if not isinstance(row, dict):
            raise DataError("INVALID_RESULT")
        i, score = row.get("index"), row.get("relevance_score")
        if type(i) is not int or not 0 <= i < n or i in values:
            raise DataError("INVALID_RESULT_INDEX")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise DataError("INVALID_SCORE")
        values[i] = float(score)
    return [values[i] for i in range(n)]


def reorder(pool: list[Hit], scores: list[float], parent: Parent) -> list[Hit]:
    if len(scores) != len(pool) or digest(ranking(pool)) != parent.checksum:
        raise DataError("WRONG_POOL")
    ranks = parent.ranks()
    if any(type(h.rank) is not int or h.rank != ranks[h.chunk_id] for h in pool):
        raise DataError("PARENT_RANK")
    if any(type(s) not in (float, int) or not math.isfinite(s) for s in scores):
        raise DataError("INVALID_SCORE")
    ordered = sorted(zip(pool, scores, strict=True), key=lambda x: (-x[1], x[0].rank, x[0].chunk_id))
    result = [replace(h, rank=i, score=s) for i, (h, s) in enumerate(ordered, 1)]
    validate_order(ranking(result), RERANK, parent)
    return result


@dataclass(frozen=True)
class RerankContext:
    plan: HybridPlan
    namespace: str
    parent: Parent
    key: str
    send: Callable[[str, bytes], Awaitable[list[float]]]


class RerankerAdapter:
    async def rerank(self, query: str, candidates: list[Hit], top_n: int,
                     ctx: RerankContext) -> list[Hit]:
        if type(top_n) is not int or top_n < 1:
            raise DataError("INVALID_K")
        pool = list(candidates)
        if not pool and not ctx.parent.ranks():
            return []
        if not pool or len(pool) > min(50, ctx.plan.batch_size, ctx.plan.pool_size):
            raise DataError("SPLIT_NOT_APPROVED")
        if len({(h.corpus_version, h.index_version) for h in pool}) != 1:
            raise DataError("WRONG_SCOPE")
        if cache_key(query, pool, ctx.namespace) != ctx.key:
            raise DataError("CACHE_IDENTITY")
        reorder(pool, [0.] * len(pool), ctx.parent)
        scores = await ctx.send(ctx.key, request_body(query, pool))
        return reorder(pool, scores, ctx.parent)[:top_n]
