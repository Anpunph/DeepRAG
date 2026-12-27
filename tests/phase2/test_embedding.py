import asyncio
import json
from dataclasses import replace

import httpx
import numpy as np
import pytest

from deeprag.config import CONFIGS, dense_plan
from deeprag.data.contracts import DataError, digest
from deeprag.generation.budget import RateWait
from deeprag.retrieval.embedding import (
    MODEL, EmbedContext, EmbeddingAdapter, batches, parse, vector_key,
)
from deeprag.retrieval.vector_store import VectorStore


def mock(n):
    return {"model": MODEL.model, "usage": {"total_tokens": n, "prompt_tokens": n},
            "data": [{"index": i, "embedding": [float(j == i) for j in range(1024)]}
                     for i in reversed(range(n))]}


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 1e40, True, "x", None])
def test_invalid_component(value):
    data = mock(1)
    data["data"][0]["embedding"][0] = value
    with pytest.raises(DataError):
        parse(data, 1)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(model="Pro/" + MODEL.model),
    lambda d: d["data"].pop(), lambda d: d["data"][0].pop("index"),
    lambda d: d["data"][0].update(index=True), lambda d: d["data"][0].update(index=2),
    lambda d: d["data"][0].update(index=0), lambda d: d["data"][0].update(embedding=[0] * 1024),
    lambda d: d["data"][0]["embedding"].pop(),
])
def test_bad_response(mutation):
    data = mock(2)
    mutation(data)
    with pytest.raises(DataError):
        parse(data, 2)


@pytest.mark.parametrize("n,expected", [(1, 1), (32, 1), (33, 2)])
def test_plan(n, expected):
    assert len(batches(list(map(str, range(n))), "document", len, {})[1]) == expected
    assert vector_key("query", "abc") != vector_key("document", "abc")
    assert vector_key("query", "abc") != vector_key("query", "abc", digest("new"))


@pytest.mark.parametrize("texts", [[], [" "], ["a" * 8200]])
def test_not_sent(texts):
    with pytest.raises(DataError):
        batches(texts, "query", len, {})


def test_incremental_resume_and_corruption(tmp_path):
    calls = []

    async def respond(request):
        obj = json.loads(request.content)
        assert set(obj) == {"model", "input", "encoding_format"}
        assert str(request.url) == MODEL.base_url + "/embeddings"
        calls.append(obj["input"])
        await asyncio.sleep(.01)
        return httpx.Response(200, json=mock(len(obj["input"])))

    async def exercise():
        store = VectorStore(tmp_path, "scope", dense_plan())
        adapter = EmbeddingAdapter()
        texts = ["title sentence", "b", "b"]
        groups = batches(texts, "document", len, {})[1] + batches(["c"], "document", len, {})[1]
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            ctx = EmbedContext(store, len, frozenset(map(digest, groups)), client)
            a, b = await asyncio.gather(*(adapter.embed(texts, "document", ctx) for _ in range(2)))
            assert np.array_equal(a, b) and list(a.argmax(axis=1)) == [0, 1, 1]
            store.close()
            store = VectorStore(tmp_path, "scope", dense_plan())
            ctx.store = store
            await adapter.embed(texts + ["c"], "document", ctx)
            with pytest.raises(DataError):
                await adapter.embed(texts, "query", ctx)
            assert calls == [texts[:2], ["c"]]
            assert len(store.events()) == 2
            store.db.execute("UPDATE calls SET shard=x'00'")
            store.db.commit()
            with pytest.raises(DataError):
                store.events()
            store.close()
            with pytest.raises(DataError):
                VectorStore(tmp_path, "other", dense_plan())
    asyncio.run(exercise())


@pytest.mark.parametrize("status", [429, 401, 403, 500, 200, 0])
def test_failure_stops_or_retries_once(tmp_path, status):
    calls = []

    async def respond(request):
        calls.append(1)
        if not status:
            raise httpx.ReadTimeout("unknown")
        if status == 429:
            return httpx.Response(status, json={"usage": {"total_tokens": 0}})
        return httpx.Response(status, json={})

    async def exercise():
        store = VectorStore(tmp_path, "scope", dense_plan())
        groups = batches(["x"], "query", len, {})[1]
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            ctx = EmbedContext(store, len, frozenset(map(digest, groups)), client)
            with pytest.raises(DataError):
                await EmbeddingAdapter().embed(["x"], "query", ctx)
            assert len(calls) == (2 if status == 429 else 1)
            if status != 429:
                assert store.events()[0]["tokens"] == groups[0]["bound"]
            with pytest.raises(DataError):
                store.reserve(groups[0])
            store.close()
    asyncio.run(exercise())


def test_reserved_ambiguous_and_window(tmp_path):
    store = VectorStore(tmp_path, "scope", replace(dense_plan(), rpm=1))
    group = batches(["a"], "query", len, {})[1][0]
    store.reserve(group)
    with pytest.raises(RateWait):
        store.reserve(batches(["b"], "query", len, {})[1][0])
    with pytest.raises(DataError):
        store.reserve(group)
    store.close()
    with pytest.raises(DataError, match="RECONCILIATION"):
        VectorStore(tmp_path, "scope", dense_plan())


def test_invalid_plan(tmp_path):
    (tmp_path / "dense.yaml").write_text((CONFIGS / "dense.yaml").read_text().replace(
        "strategy: dense", "strategy: rrf"))
    with pytest.raises(DataError):
        dense_plan(tmp_path)


def test_campaign_and_deadline(tmp_path):
    group = batches(["alpha"], "query", len, {})[1][0]
    store = VectorStore(tmp_path, "scope", replace(dense_plan(), max_total_tokens=1))
    with pytest.raises(DataError, match="BUDGET_EXHAUSTED"):
        store.reserve(group)
    store.deadline = 0
    with pytest.raises(DataError, match="DEADLINE"):
        store.reserve(group)
    store.close()


def test_check_model_identity_and_fingerprint(tmp_path):
    store = VectorStore(tmp_path, "scope", dense_plan())
    for text in ("v1", "v2"):
        claim = store.reserve(batches([text], "document", len, {})[1][0])
        args = (claim, "success", 200, 1, 0.1, parse(mock(1), 1))
        if text == "v1":
            store.finish(*args, fingerprint=text)
            with pytest.raises(DataError):
                store.finish(*args, fingerprint=text)
        else:
            with pytest.raises(DataError, match="MODEL_DRIFT"):
                store.finish(*args, fingerprint=text)
    store.close()


def test_pending_cannot_be_released_by_generic_429(tmp_path):
    store = VectorStore(tmp_path, "scope", dense_plan())
    group = batches(["x"], "query", len, {})[1][0]
    with pytest.raises(DataError):
        store.finish(store.reserve(group), "pending", 429, None, 0.1)
    store.close()
    store = VectorStore(tmp_path, "scope", dense_plan())
    with pytest.raises(DataError, match="RECONCILIATION_REQUIRED"):
        store.reserve(group)
    store.close()
