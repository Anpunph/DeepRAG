"""Role-separated, text-only SiliconFlow adapter. No labels or API key in the plan."""
import asyncio
import math
import time
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable

import httpx
import numpy as np
from tokenizers import Tokenizer

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, canonical, digest
from deeprag.generation.budget import RateWait

from .dense import DIM, matrix, sha
from .vector_store import VectorStore

MODEL = SETTINGS.embedding
TOKENIZER = "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08"
DOMAIN = "p201-smoke-development-v1"
NAMESPACE = digest([DOMAIN, asdict(MODEL), "verbatim-v1", "l2-f32-v1", TOKENIZER])


def counter(path: Path) -> Callable[[str], int]:
    raw = path.read_bytes()
    if sha(raw) != TOKENIZER:
        raise DataError("TOKENIZER_VERSION")
    tokenizer = Tokenizer.from_buffer(raw)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=True).ids)


def vector_key(role: str, text: str, namespace: str = NAMESPACE) -> str:
    if role not in ("query", "document") or not isinstance(text, str) or not text.strip():
        raise DataError("INVALID_EMBEDDING_INPUT")
    return digest([namespace, role, text])


def payload(texts: list[str]) -> bytes:
    return canonical({"model": MODEL.model, "encoding_format": "float", "input": texts})


def batches(texts: list[str], role: str, count: Callable, cache: dict) -> tuple[list, list, dict]:
    if not texts:
        raise DataError("EMPTY_BATCH")
    positions = [vector_key(role, s) for s in texts]
    items = dict(zip(positions, texts, strict=True))
    groups, keys, bound, total = [], [], 0, 0

    def flush() -> None:
        groups.append({"role": role, "keys": keys, "bound": bound, "tokens": total,
                       "payload": sha(payload([items[k] for k in keys]))})

    for key, text in items.items():
        if key in cache:
            continue
        n = count(text)
        estimate = math.ceil(n * 1.1) + 8
        if n < 1 or estimate > 8192:
            raise DataError("TEXT_LIMIT")
        if keys and (bound + estimate > 8192 or len(keys) >= MODEL.batch_size):
            flush()
            keys, bound, total = [], 0, 0
        keys.append(key)
        bound += estimate
        total += n
    if keys:
        flush()
    return positions, groups, items


def parse(data: dict, n: int) -> bytes:
    if data.get("model") != MODEL.model:
        raise DataError("RESPONSE_MODEL_MISMATCH")
    rows = data.get("data")
    if type(rows) is not list or len(rows) != n:
        raise DataError("INVALID_VECTOR_COUNT")
    seen = set()
    values = np.empty((n, DIM), dtype="<f4")
    for row in rows:
        i = row.get("index") if type(row) is dict else None
        if type(i) is not int or i in seen or not 0 <= i < n:
            raise DataError("INVALID_VECTOR_INDEX")
        seen.add(i)
        v = row.get("embedding")
        if (type(v) is not list or len(v) != DIM or any(type(x) not in (float, int)
                or abs(x) > 3.402823466e38 or not math.isfinite(x) for x in v)):
            raise DataError("INVALID_VECTOR")
        values[i] = v
    norms = np.linalg.norm(values.astype(float), axis=1)
    if not np.all(norms > 0):
        raise DataError("ZERO_NORM")
    values[:] = values / norms[:, None]
    return matrix(values, n).tobytes()


def _delay(header: str | None) -> float:
    if not header:
        return 1.
    if header.isdecimal():
        return max(1., float(header))
    try:
        return max(1., parsedate_to_datetime(header).timestamp() - time.time())
    except (ValueError, OverflowError, TypeError):
        raise DataError("INVALID_RETRY_AFTER") from None


@dataclass
class EmbedContext:
    store: VectorStore
    count: Callable
    approved: frozenset[str]
    client: httpx.AsyncClient | None = None
    on_batch: Callable | None = None


class EmbeddingAdapter:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.limiter = asyncio.Semaphore(MODEL.concurrency)

    async def embed(self, texts: list[str], role: str, ctx: EmbedContext) -> np.ndarray:
        async with self.lock:
            positions, groups, items = batches(texts, role, ctx.count, ctx.store.cache)
            if any(digest(g) not in ctx.approved for g in groups):
                raise DataError("UNAPPROVED_BATCH")
            if groups and ctx.client is None:
                raise DataError("OFFLINE_CACHE_MISS")
            if ctx.store.reconciled:
                for group in groups:
                    await self._batch(group, items, ctx)
                groups = []
            results = await asyncio.gather(*(self._batch(g, items, ctx) for g in groups),
                                           return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return np.stack([ctx.store.cache[key] for key in positions])

    async def _batch(self, group: dict, items: dict, ctx: EmbedContext) -> None:
        body = payload([items[k] for k in group["keys"]])
        if sha(body) != group["payload"]:
            raise DataError("CALL_INPUT_CHANGED")
        store = ctx.store
        async with self.limiter:
            while True:
                if store.reconciled:
                    # A stricter campaign pace applies to retries and restarts too.
                    last = store.db.execute("SELECT max(started) FROM calls").fetchone()[0]
                    await asyncio.sleep(max(0, last + 3.05 - time.time()))
                try:
                    claim = store.reserve(group)
                except RateWait as exc:
                    await asyncio.sleep(max(0, min(exc.seconds, store.deadline - time.time())))
                    continue
                begin = time.perf_counter()
                state, status, used, blob, wait, fp = "pending", 0, None, b"", 0., ""
                try:
                    seconds = min(store.plan.timeout_seconds, store.deadline - time.time())
                    async with asyncio.timeout(seconds):
                        response = await ctx.client.post(
                            MODEL.base_url + "/embeddings", content=body,
                            headers={"Content-Type": "application/json"}, follow_redirects=False)
                        status = response.status_code
                        data = response.json()
                    usage = data.get("usage")
                    if type(usage) is dict and type(usage.get("total_tokens")) is int:
                        used = usage["total_tokens"]
                        if used < 0 or usage.get("prompt_tokens", used) != used:
                            used = None
                    if status == 200 and used and 0 < used <= group["bound"]:
                        blob = parse(data, len(group["keys"]))
                        fp = digest(data["system_fingerprint"]) if data.get("system_fingerprint") else ""
                        state = "success"
                    elif status in (429, 500, 502, 503, 504) and used == 0:
                        wait = time.time() + _delay(response.headers.get("retry-after"))
                        state = "retry"
                    else:
                        state = "HTTP_OR_USAGE_ERROR"
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    state, used, wait = "retry", 0, time.time() + 1
                except DataError as exc:
                    state = exc.code
                except (TimeoutError, httpx.HTTPError, ValueError, AttributeError, TypeError):
                    state = "UNKNOWN_RESPONSE"
                if state == "retry" and claim.attempt > store.plan.max_retries:
                    state = "RETRIES_EXHAUSTED"
                store.finish(claim, state, status, used, time.perf_counter() - begin, blob, wait, fp)
                if state == "success":
                    if ctx.on_batch:
                        await ctx.on_batch(group, begin)
                    return
