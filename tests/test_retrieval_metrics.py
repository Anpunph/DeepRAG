"""Hand-computed cases with missing documents, repeated hits and failed queries."""

import json
import math

import pytest

from deeprag.data.contracts import DataError, canonical
from deeprag.data.corpus import Item, build_scope
from deeprag.data.models import Document
from deeprag.evaluation.retrieval import (
    Reference, evaluate_one, reference, score_queries, summarize,
)
from deeprag.experiments.benchmark import _labels, distribution
from deeprag.experiments.retrieval import _read, _store
from deeprag.retrieval.chunks import windows


def chunks(*items):
    return {c.chunk_id: c for c in items}


def gold(*items):
    return Reference(frozenset((c.document_id, c.sentence_ids[0]) for c in items),
                     frozenset(c.chunk_id for c in items))


def test_second_rank_and_distinct_document_order(monkeypatch):
    import deeprag.evaluation.retrieval as metrics

    monkeypatch.setattr(metrics, "KS", (1, 2, 3))
    a, b, c = windows("Other", tuple("abcdefgh"))
    d, = windows("Gold", ("answer",))
    catalog = chunks(a, b, c, d)
    row = evaluate_one(gold(d), catalog, [a.chunk_id, a.chunk_id, d.chunk_id])
    assert row["chunk_mrr"] == row["document_mrr"] == 1 / 2
    assert row["at"]["1"]["chunk"]["mrr"] == 0
    for level in ("document", "chunk"):
        assert row["at"]["2"][level]["ndcg"] == pytest.approx(1 / math.log2(3))
    row = evaluate_one(gold(d), catalog, list(catalog))
    assert row["at"]["2"]["document"]["recall"] == 1
    assert row["at"]["3"]["chunk"]["recall"] == 0
    assert row["at"]["3"]["document"]["depth"] == 2
    assert row["chunk_mrr"] == 0.25


def test_decomposition_and_failures():
    a, = windows("First", ("one",))
    b, = windows("Second", ("two",))
    ref = gold(a, b)
    catalog = chunks(a, b)
    hit = evaluate_one(ref, catalog, list(catalog))
    absent = evaluate_one(ref, chunks(a), [a.chunk_id])
    miss = evaluate_one(ref, catalog, [])
    error = evaluate_one(ref, catalog, list(catalog), "FAILED")
    sample = summarize([hit, absent])
    assert sample["coverage"] == sample["at"]["3"]["complete"] == 1 / 2
    assert sample["at"]["3"]["sentence"] == 3 / 4
    assert sample["at"]["3"]["conditional_complete"] == 1
    assert sample["at"]["3"]["conditional_chunk"]["recall"] == 1
    assert sample["at"]["3"]["chunk"]["recall"] == 3 / 4
    stats = summarize([hit, absent, miss, error])
    assert stats["errors"] == 1 and stats["n"] == 4 and stats["covered"] == 3
    assert stats["at"]["3"]["complete"] == 0.25
    assert stats["at"]["3"]["conditional_complete"] == 1 / 3
    assert set(stats["at"]["3"]["counts"].values()) == {1}
    assert summarize([absent])["at"]["3"]["conditional_complete"] is None
    assert summarize([])["coverage"] is None
    with pytest.raises(DataError, match="OUT_OF_SCOPE"):
        evaluate_one(ref, chunks(a), list(catalog))
    with pytest.raises(DataError, match="NO_REFERENCE"):
        evaluate_one(gold(), catalog, [])


def test_overlap_counts_once_and_title_collision_does_not_match():
    item = Item("Smoke", "a", "words", (Document("Same", tuple("abcde")),), {})
    scope = build_scope("Smoke", "Pooled", [item], overlap=1)
    label = _labels(item, scope, [["Same", 2], ["Same", 2]])
    ref = reference(label, scope.aliases, overlap=1)
    assert len(ref.chunks) == 2 and len(ref.sentences) == 1
    result = evaluate_one(ref, scope.chunks, list(scope.chunks))
    assert result["at"]["1"]["chunk"]["recall"] == 0.5
    assert result["at"]["1"]["complete"] and result["at"]["3"]["sentence"] == 1
    different = windows("Same", tuple("abcdef"))
    assert not evaluate_one(ref, chunks(*different), [])["covered"]


def test_offline_rescore_left_join_and_integrity(tmp_path):
    item = Item("Smoke", "a", "words", (Document("Title", ("one",)),), {})
    scope = build_scope("Smoke", "Distractor", [item])
    labels = {"a": _labels(item, scope, [["Title", 0]])}
    inputs = {scope.version: {"aliases": scope.aliases, "catalog": scope.chunks,
                             "index_version": "toy", "participants": ["a"]}}
    summary, rows = score_queries(["a"], labels, inputs, [])
    assert summary["n"] == summary["errors"] == 1
    assert rows[0]["depth"] == 0 and rows[0]["error"] == "MISSING_RESULT"
    preds = [{"sample_id": "a", "index_version": "toy", "corpus_version": scope.version,
              "ranking": [[next(iter(scope.chunks)), 0.3]], "error": None}]
    a = score_queries(["a"], labels, inputs, preds)
    hashes = _store(tmp_path, {"predictions.jsonl": preds})
    stored = _read(tmp_path, "predictions.jsonl", hashes["predictions.jsonl"])
    b = score_queries(["a"], json.loads(canonical(labels)), inputs, stored)
    assert canonical(a) == canonical(b)
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        score_queries(["a"], labels, inputs, [dict(preds[0], index_version="other")])
    with pytest.raises(DataError, match="PREDICTION_MEMBERSHIP"):
        score_queries(["a"], labels, inputs, preds * 2)
    (tmp_path / "predictions.jsonl").write_text("[]")
    with pytest.raises(DataError, match="CORRUPT_ARTIFACT"):
        _read(tmp_path, "predictions.jsonl", hashes["predictions.jsonl"])


def test_latency_uses_nearest_rank():
    actual = distribution(list(reversed(range(1, 21))))
    assert actual == {"n": 20, "mean": 10.5, "p50": 10, "p95": 19, "max": 20}
