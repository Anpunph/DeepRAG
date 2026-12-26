"""Round trips through A03 projections and A04 document identities."""

from dataclasses import replace

import pytest

from deeprag.data.contracts import DataError, canonical, digest
from deeprag.data.corpus import Item, build_scope
from deeprag.data.models import Document
from deeprag.evaluation.retrieval import reference
from deeprag.experiments.benchmark import _labels
from deeprag.retrieval.chunks import Chunk, document_id, windows


def make_item(key, *docs):
    return Item("Smoke", key, "toy question", docs, {"row_index": int(key[-1])})


def test_aliases_versions_and_scopes():
    same = Document("Toy", ("one", "two"))
    newer = Document("Toy", ("one", "other"))
    different = Document("Other", same.sentences)
    a = make_item("case1", same, different)
    b = make_item("case2", same)
    c = make_item("case3", newer)
    pool = build_scope("Smoke", "Pooled", [a, b, c])
    assert pool.public() == build_scope("Smoke", "Pooled", [c, a, b]).public()
    assert len(pool.aliases) == 3
    doc, ids = pool.locate(a.sample_id, "Toy", 1)
    assert doc == document_id("Toy", same.sentences)
    assert doc != digest(same.content())
    assert [x["sample_id"] for x in pool.aliases[doc]] == ["case1", "case2"]
    assert all(x["projection_id"] == same.visible()["document_id"] for x in pool.aliases[doc])
    assert pool.locate(b.sample_id, "Toy", 1) == (doc, ids)
    assert pool.locate(c.sample_id, "Toy", 1)[0] != doc
    assert pool.locate(a.sample_id, "Other", 1)[0] != doc
    assert pool.resolve(pool.version, ids[0], 1)[:2] == ("Toy", "two")
    single = build_scope("Smoke", "Distractor", [a])
    assert single.version != pool.version
    assert set(single.chunks) < set(pool.chunks)
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        single.resolve(pool.version, ids[0], 0)
    with pytest.raises(DataError, match="UNMAPPED_EVIDENCE"):
        single.locate(b.sample_id, "Toy", 1)
    with pytest.raises(DataError, match="INVALID_SCOPE"):
        build_scope("Smoke", "Distractor", [a, b])
    with pytest.raises(DataError, match="PARTITION_MISMATCH"):
        build_scope("Development", "Pooled", [a])
    for part in ("Reserve", "Final", "quarantine", "diagnostics"):
        with pytest.raises(DataError, match="ACCESS_DENIED"):
            build_scope(part, "Pooled", [replace(a, partition=part)])
    moved = build_scope("Smoke", "Pooled", [replace(a, origin={}), b, c])
    assert moved.version == pool.version and moved.aliases != pool.aliases
    assert build_scope("Smoke", "Pooled", [a, b]).version != pool.version


def test_tail_overlap_long_empty_and_deleted_sentences():
    text = ("a", "", "long" * 9000, "four", "five", "six", "tail")
    base = windows("Title", text)
    assert [c.sentence_ids for c in base] == [(0, 1, 2), (3, 4, 5), (6,)]
    assert sum((c.sentences for c in base), ()) == text
    doc = Document("Title", text)
    a, b = make_item("item1", doc), make_item("item2", doc)
    pool = build_scope("Smoke", "Pooled", [a, b], overlap=1)
    key, hits = pool.locate(a.sample_id, "Title", 2)
    assert len(hits) == 2
    for cid in hits:
        assert pool.resolve(pool.version, cid, 2)[1] == text[2]
    row = _labels(a, pool, [["Title", 2], ["Title", 3], ["Title", 6], ["Title", 6]])
    gold = reference(row, pool.aliases, overlap=1)
    assert len(gold.sentences) == 3 and len(gold.chunks) == 3
    row["origin"] = {"row_index": 9}
    with pytest.raises(DataError, match="SOURCE_MISMATCH"):
        reference(row, pool.aliases)
    masked = build_scope("Smoke", "Pooled", [a, b], overlap=1, hidden={key: frozenset({2})})
    assert masked.version != pool.version
    assert all(2 not in c.sentence_ids and text[2] not in c.text for c in masked.chunks.values())
    assert {i for c in masked.chunks.values() for i in c.sentence_ids} == {0, 1, 3, 4, 5, 6}
    for item in (a, b):
        with pytest.raises(DataError, match="UNMAPPED"):
            masked.locate(item.sample_id, "Title", 2)
    assert masked.locate(b.sample_id, "Title", 3)[0] == key
    assert not windows("Title", ("a",), hidden=frozenset({0}))
    with pytest.raises(DataError, match="INVALID_WINDOW"):
        windows("Title", text, overlap=3)


def test_public_scope_never_includes_private_data():
    import json

    item = make_item("private1", Document("Visible", ("a", "", "c")))
    scope = build_scope("Smoke", "Pooled", [item])
    public = json.loads(canonical(scope.public()))
    assert set(public) == {"corpus_version", "chunks"}
    row, = public["chunks"]
    assert Chunk.parse(row) == next(iter(scope.chunks.values()))
    for field in ("original_id", "origin", "answer", "supporting_facts", "type", "level",
                  "sample_id", "owner", "aliases", "source_refs", "position", "projection_id"):
        assert field not in row
        with pytest.raises(DataError, match="UNSAFE_CHUNK"):
            Chunk.parse({**row, field: "injected"})
    assert b"private1" not in canonical(public)
    assert b"row_index" not in canonical(public)
    for values in ([1, 0, 2], [0, True, 2], [0, 1, 1]):
        with pytest.raises(DataError, match="UNSAFE_CHUNK"):
            Chunk.parse({**row, "sentence_ids": values})
