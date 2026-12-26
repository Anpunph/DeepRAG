import json
from dataclasses import asdict

import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.data.corpus import Item, build_scope
from deeprag.data.models import Document
from deeprag.evaluation.retrieval import Reference, evaluate_one
from deeprag.generation.offline import (
    MOCK_VERSION, GenerationResult, Mock, QuestionInput, generate, pack, parse,
)
from deeprag.retrieval.chunks import document_id, windows

QUESTION = QuestionInput("opaque", "example question")


def test_masked_collision_round_trip():
    doc = Document("T", ("secret-left", "first", "second", "secret-right"))
    item = Item("Smoke", "toy", "q", (doc,), {})
    key = document_id("T", doc.sentences)
    mask = {key: frozenset({0, 3})}
    a = build_scope("Smoke", "Distractor", [item], overlap=2, hidden=mask)
    b = build_scope("Smoke", "Distractor", [item], overlap=2, hidden=mask)
    assert a.version == b.version and a.public() == b.public()
    assert len(a.chunks) == 2 and all(c.sentence_ids == (1, 2) for c in a.chunks.values())
    for i in (1, 2):
        assert set(a.locate("toy", "T", i)[1]) == set(a.chunks)
        for cid in a.chunks:
            title, text, aliases = a.resolve(a.version, cid, i)
            assert (title, text, aliases[0]["position"]) == ("T", doc.sentences[i], 0)
    for i in (0, 3):
        with pytest.raises(DataError, match="UNMAPPED"):
            a.locate("toy", "T", i)
        for cid in a.chunks:
            with pytest.raises(DataError, match="UNKNOWN_SENTENCE"):
                a.resolve(a.version, cid, i)
    assert "secret" not in json.dumps(a.public())
    visible = pack(QUESTION, list(a.chunks.values()))
    assert len(visible.mapping) == 2 and "secret" not in visible.request.context
    ref = Reference(frozenset({(key, 1), (key, 2)}), frozenset(a.chunks))
    row = evaluate_one(ref, a.chunks, list(a.chunks))
    assert row["at"]["3"]["sentence"] == 1 and row["gold_sentences"] == 2
    assert row["at"]["1"]["chunk"]["recall"] == .5


def test_original_non_overlapping_ids():
    first, last = windows("A", ("a", "", "b", "c"))
    for c in [first, last]:
        assert c.chunk_id == digest({
            "document_id": c.document_id, "version": "whole-sentences-v1", "size": 3,
            "overlap": 0, "sentence_ids": c.sentence_ids,
            "intervals": [(i, 0, len(s)) for i, s in zip(c.sentence_ids, c.sentences, strict=True)]
        })


def test_exact_budget_skips_whole_sentences_and_assigns_ids_after_packing():
    hits = list(windows("标题", ("too long" * 50, "猫", "", "tail")))
    expected = "[标题]\n[S1] 猫\n"
    ctx = pack(QUESTION, hits, budget=len(expected))
    assert ctx.request.context == expected
    assert ctx.stats["used"] == len(expected)
    assert ctx.request.allowed == ("S1",) and ctx.mapping["S1"]["sent_id"] == 1
    assert not pack(QUESTION, hits, budget=len(expected) - 1).mapping
    assert len(pack(QUESTION, hits, top_k=1, budget=1000).stats["retrieved"]) == 1
    assert set(asdict(ctx.request)) == {"question", "context", "schema", "allowed"}
    assert "opaque" not in json.dumps(asdict(ctx.request))
    assert generate(QUESTION, ctx, Mock(MOCK_VERSION)) == generate(QUESTION, ctx, Mock(MOCK_VERSION))
    empty = generate(QUESTION, pack(QUESTION, []), Mock(MOCK_VERSION))[0]
    assert empty.error == "EMPTY_CONTEXT" and empty.answer is None and empty.citations is None


def test_mock_is_offline_and_parser_distinguishes_missing_from_empty(monkeypatch):
    class Timeout:
        def generate(self, request):
            raise TimeoutError

    ctx = pack(QUESTION, list(windows("A", ("toy",))))
    assert generate(QUESTION, ctx, Timeout())[0].error == "TIMEOUT"
    with pytest.raises(DataError, match="UNSUPPORTED"):
        Mock("online")
    for reason in ("refusal", "timeout"):
        pred = parse("q", GenerationResult('{"answer":"bad"}', reason), ("S1",))
        assert pred.error == reason.upper() and pred.answer is None
    for raw in ["bad", "[]", '{"answer":"a","answer":"b"}', '{"label":"x"}']:
        assert parse("q", GenerationResult(raw, "stop"), ()).error == "BAD_RESPONSE"
    for refs, error in ((["S1", "S1"], None), ([], None), (["S2"], "UNKNOWN_CITATION"),
                        (["S1", 3], "UNKNOWN_CITATION"), ("S1", "BAD_CITATIONS")):
        raw = json.dumps({"answer": "a", "citations": refs})
        pred = parse("q", GenerationResult(raw, "stop"), ("S1",))
        assert pred.answer == "a" and pred.error == error
    pred = parse("q", GenerationResult('{"answer":"a"}', "stop"), ("S1",))
    assert pred.answer == "a" and pred.citations is None and pred.error == "MISSING_CITATIONS"


def test_mock_worker_rejects_evaluation_metadata():
    from deeprag.experiments.channel import Channel

    worker = Channel({"mock_version": MOCK_VERSION})
    try:
        request = pack(QUESTION, list(windows("T", ("example",)))).request
        assert worker.generate(request) == Mock(MOCK_VERSION).generate(request)
        with pytest.raises(DataError, match="WORKER_PROTOCOL"):
            worker.call({**asdict(request), "supporting_facts": [["T", 0]]})
    finally:
        worker.close()


def test_post_packing_diagnostic_keeps_misses_in_fixed_denominator():
    from deeprag.experiments.scoring import _retention

    doc = Document("T", ("x", "y"))
    items = [Item("Smoke", key, "q", (doc,), {}) for key in ("found", "miss")]
    scope = build_scope("Smoke", "Pooled", items)
    inputs = {"queries": {i.sample_id: {"scope": scope.version} for i in items},
              "scopes": {scope.version: {"aliases": scope.aliases}}}
    labels = {i.sample_id: {"sample_id": i.sample_id, "origin": i.origin,
                            "facts": [["T", 0], ["T", 1]],
                            "originals": {"T": {"position": 0, "sentences": doc.sentences}}}
              for i in items}
    catalog = {scope.version: scope.chunks}
    rows = []
    for item, hits in zip(items, [list(scope.chunks.values()), []], strict=True):
        ctx = pack(QUESTION, hits, budget=len("[T]\n[S1] x\n"))
        rows.append({"sample_id": item.sample_id, "mapping": ctx.mapping, "packing": ctx.stats})
    result = _retention(rows, inputs, catalog, labels)
    assert result["retention_n"] == 1 and result["retention"] == .5
    assert result["n"] == 2 and result["sentence_recall"] == .25 and result["complete"] == 0
    assert _retention(rows[1:], inputs, catalog, labels)["retention"] is None
    rows[1]["mapping"] = rows[0]["mapping"]
    with pytest.raises(DataError, match="PACKING_OUT_OF_SCOPE"):
        _retention(rows, inputs, catalog, labels)
