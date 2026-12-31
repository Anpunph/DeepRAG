import asyncio
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.experiments.channel import Channel
from deeprag.retrieval.chunks import windows
from deeprag.retrieval.dense import Binding, DenseIndex, Retriever, compare
from deeprag.retrieval.lite import Lite


def fixture(i=0, n=4):
    chunks = tuple(sorted(windows("title", tuple(map(str, range(n * 3)))),
                          key=lambda c: c.chunk_id))
    vectors = np.random.default_rng(i).normal(size=(n, 1024)).astype("f")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return DenseIndex(digest(i), chunks, vectors, digest("version"))


def test_two_scopes_restart_and_idempotence(tmp_path):
    index, other = fixture(), fixture(1, 7)
    q = other.vectors[0]
    stored = []
    for write in (True, False):
        with Lite(tmp_path, build=write) as store:
            if write:
                store.stage(index)
                store.stage(index)
                store.stage(other)
            else:
                with pytest.raises(DataError):
                    store.stage(index)
            for target in (index, other):
                store.verify(target)
            engine = Retriever(index.scope, index.chunks, index.version, dense=index, backend=store)
            scope = Binding(index.scope, index.version, digest("test"))
            ctx = {"vector": q, "vector_query": scope.query, "trace": {}}
            results = asyncio.run(engine.search("test", scope, 50, ctx))
            assert ctx["trace"] == dict(native=1, exact_scanned=4, reference=index.reference(q))
            assert len(results) == 4 and all(h.score < 0.5 for h in results)
            assert store.search(other, q, 1)[0][1] > 0.99
            assert all(h.sentence_ids == index.catalog[h.chunk_id].sentence_ids for h in results)
            stored.append(results)
            with pytest.raises(DataError):
                asyncio.run(engine.search("test", replace(scope, index=other.version), 10, ctx))
    assert stored[0] == stored[1]


def test_matrix_ties_and_missing():
    assert compare([["b", 1.], ["a", 1.]], [["a", 1.], ["b", 1.]], 2)["changes"]
    assert compare([["b", 1.]], [["a", 1.], ["b", .999999]], 1)["missing_at_k"]
    for raw in ([], [["a", 0]], [["b", .5]], [["bad", 1]], [["a", 1], ["a", 1]]):
        with pytest.raises(DataError):
            compare(raw, [["a", 1], ["b", .5]], 1)
    empty = fixture(n=0)
    assert empty.search(np.zeros(1024), 1, None, {}) == []
    with pytest.raises(DataError):
        DenseIndex(empty.scope, (), np.zeros((1, 1000)), digest(1))


def test_channel_limits():
    i = fixture()
    channel = Channel({"corpus_version": i.scope, "chunks": [c.visible() for c in i.chunks]})
    try:
        r = Retriever(i.scope, i.chunks, channel.version, channel=channel)
        scope = Binding(i.scope, channel.version, digest("title"))
        assert len(asyncio.run(r.search("title", scope, 50, {"trace": {}}))) == 4
        assert not asyncio.run(r.search("", replace(scope, query=digest("")), 1, {"trace": {}}))
        for k in (False, 0, -1, 1.5):
            with pytest.raises(DataError):
                asyncio.run(r.search("title", scope, k, {}))
    finally:
        channel.close()
    for order in ([[i.chunks[0].chunk_id, 1]] * 2,
                  [[c.chunk_id, j] for j, c in enumerate(i.chunks)], [["other", 1]]):
        fake = SimpleNamespace(version=scope.index, call=lambda _: {"ranking": order})
        r = Retriever(i.scope, i.chunks, scope.index, channel=fake)
        with pytest.raises(DataError):
            asyncio.run(r.search("title", scope, 10, {"trace": {}}))


def test_deleted_window_and_catalog_version():
    index = fixture()
    chunk = index.chunks[0]
    one = DenseIndex(index.scope, (chunk,), index.vectors[:1], digest("version"))
    assert one.name != index.name
    masked = windows("title", tuple(map(str, range(12))), hidden=frozenset({0}))
    assert all(0 not in c.sentence_ids for c in masked)
    assert {c.chunk_id for c in masked} != set(index.catalog)
    with pytest.raises(DataError):
        DenseIndex(index.scope, (chunk, chunk), index.vectors[:2], digest("version"))


def test_resume_schema_only_collections(tmp_path, monkeypatch):
    # Independent synthetic scope whose Lite collection ID ends in the byte 0x27.
    plain, quoted = fixture(), fixture(191)
    with Lite(tmp_path, build=True) as db:
        create = db.client.create_collection

        def interrupt(name, *, schema):
            # Reproduce the original writer's two possible schema-only states.
            create(name, schema=schema)
            create(quoted.name, schema=schema)
            raise InterruptedError

        monkeypatch.setattr(db.client, "create_collection", interrupt)
        with pytest.raises(InterruptedError):
            db.stage(plain)

    with Lite(tmp_path, build=True) as db:
        db.stage(plain)
        db.stage(quoted)
        assert db.ready[plain.name] == plain.name
        assert db.ready[quoted.name] != quoted.name
        assert db.client.list_indexes(quoted.name) == []

    with Lite(tmp_path) as reader:
        for index in (plain, quoted):
            assert index.name == "c_" + index.version
            reader.verify(index)
            assert reader.search(index, index.vectors[0], 1)[0][0] == index.chunks[0].chunk_id


def test_partial_writes_and_reject_corruption(tmp_path, monkeypatch):
    index = fixture()
    with Lite(tmp_path, build=True) as db:
        upsert = db.client.upsert

        def interrupt(name, rows):
            upsert(name, rows[:1])
            raise InterruptedError

        monkeypatch.setattr(db.client, "upsert", interrupt)
        with pytest.raises(InterruptedError):
            db.stage(index)
        monkeypatch.setattr(db.client, "upsert", upsert)
        db.stage(index)
        rows = db._rows(index)
        assert len(rows) == len(index.chunks)
        changed = dict(rows[0], vector_digest=digest("tamper"))
        changed["vector"] = list(map(float, changed["vector"]))
        upsert(index.name, [changed])
        db.client.flush(index.name)
        with pytest.raises(DataError):
            db.verify(index)


def test_formal_top_k_keeps_ties_and_skips_native_diagnostics():
    target = fixture()
    index = DenseIndex(target.scope, target.chunks, np.repeat(target.vectors[:1], 4, axis=0),
                       digest("version"))
    q = target.vectors[0]
    calls = []

    def reverse_ties(idx, v, k):
        calls.append(k)
        return list(reversed(idx.reference(v)))[:k]

    backend = SimpleNamespace(ready=set(), search=reverse_ties)
    with pytest.raises(DataError, match="UNBOUND_INDEX"):
        index.search(q, 2, backend, {})
    backend.ready.add(index.name)
    trace = {}
    hits = index.search(q, 2, backend, trace)
    assert [h.chunk_id for h in hits] == sorted(index.catalog)[:2]
    assert calls == [3, 4]
    assert trace == dict(native=2, exact_scanned=4, reference=index.reference(q)[:2])
    audit = {}
    index.diagnose(q, 2, backend, audit)
    assert audit["direct"]["2"]["changes"]
    assert audit["reference"][:2] == trace["reference"]


def test_only_native_candidates_are_rescored(monkeypatch):
    index = fixture(n=11)
    q = index.vectors[0]
    # Deliberately omit the best matrix match and reverse the next two near-ties.
    candidates = index.reference(q)[1:4]
    raw = [[candidates[1][0], .5], [candidates[0][0], .5], [candidates[2][0], .1]]
    backend = SimpleNamespace(ready={index.name}, search=lambda idx, v, k: raw[:k])
    monkeypatch.setattr(index, "reference", pytest.fail)
    trace = {}
    hits = index.search(q, 2, backend, trace)
    assert [[h.chunk_id, h.score] for h in hits] == candidates[:2]
    assert trace == dict(native=1, exact_scanned=3, reference=candidates[:2])
    raw[0][0] = raw[1][0]
    with pytest.raises(DataError, match="DENSE_MEMBERSHIP"):
        index.search(q, 2, backend, {})
