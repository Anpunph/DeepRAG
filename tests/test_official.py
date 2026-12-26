"""Small hand calculations and the unmodified, hash-checked reference script."""

import json
from subprocess import CompletedProcess

import pytest

from deeprag.data.contracts import DataError, sample_id
from deeprag.evaluation.hotpot import (
    FIELDS, TOLERANCE, diagnose, execute, export, parse_metrics, script_bytes,
)
from deeprag.retrieval.chunks import windows

PERFECT = (1., 1., 1., 1.)
ZERO = (0.,) * 4
HALF = (.5,) * 4
EXACT = {"_id": "one", "answer": "The Paris!", "supporting_facts": [["A", 0]]}
SECOND = dict(EXACT, _id="two")
MATCH = {"one": "paris", "two": "PARIS"}
SP = {"one": [["A", 0]], "two": [["A", 0]]}


def examples():
    yield [EXACT], {"one": "paris"}, {"one": SP["one"] * 2}, PERFECT * 3
    yield [dict(EXACT, answer="red fox")], {"one": "fox"}, {"one": [["A", 0], ["B", 1]]}, (
        0, 2 / 3, 1, .5, 0, 2 / 3, .5, 1, 0, .5, .5, .5)
    for special in ("yes", "no", "noanswer"):
        yield [dict(EXACT, answer=special)], {"one": special + " indeed"}, {}, ZERO * 3
        yield [dict(EXACT, answer=special + " indeed")], {"one": special}, {}, ZERO * 3
    yield [EXACT, SECOND], MATCH, {"one": SP["one"]}, PERFECT + HALF + HALF
    yield [EXACT, SECOND], {"one": "paris"}, SP, HALF + PERFECT + HALF
    yield [EXACT], {}, {}, ZERO * 3
    yield [EXACT], {"one": ""}, {"one": []}, ZERO * 3
    yield [EXACT], {"one": "Paris"}, {"one": [["unknown", 999]]}, PERFECT + ZERO + ZERO
    yield [dict(EXACT, answer="cat cat dog")], {"one": "cat cat"}, {}, (
        0, .8, 1, 2 / 3) + ZERO + ZERO


def test_diagnostic_hand_cases():
    for gold, answers, sp, expected in examples():
        metrics = diagnose({"answer": answers, "sp": sp}, gold)
        assert list(metrics["macro"].values()) == pytest.approx(expected, rel=0, abs=TOLERANCE)
        assert metrics["n"] == len(gold)


@pytest.mark.real
def test_original_script(real_root, tmp_path, monkeypatch):
    upstream = real_root / "upstream/hotpot"
    for gold, answers, sp, expected in examples():
        payload = {"answer": answers, "sp": sp}
        report = execute(upstream, payload, gold)
        assert report["returncode"] == 0 and report["error"] is None
        assert len(report["warnings"]) == sum(
            int(row["_id"] not in answers) + int(row["_id"] not in sp) for row in gold)
        assert set(report["metrics"]) == set(FIELDS)
        assert [report["metrics"][k] for k in FIELDS] == pytest.approx(
            expected, abs=TOLERANCE, rel=0)
        assert report["metrics"] == pytest.approx(
            diagnose(payload, gold)["macro"], abs=TOLERANCE, rel=0)
    failure = execute(upstream, {}, [EXACT])
    assert failure["error"] == "SCORER_EXIT" and failure["returncode"] != 0
    assert failure["stderr"] and failure["metrics"] is None
    monkeypatch.setattr("subprocess.run", lambda *a, **k: CompletedProcess([], 0, b"bad", b""))
    assert execute(upstream, {}, [])["error"] == "SCORER_OUTPUT"
    (tmp_path / "LICENSE.txt").write_bytes((upstream / "LICENSE.txt").read_bytes())
    (tmp_path / "hotpot_evaluate_v1.py").write_bytes(b"invalid")
    with pytest.raises(DataError, match="SCORER_DIGEST"):
        script_bytes(tmp_path)


def test_strict_output():
    for malformed in ("", "123", "{}", "not a dictionary", "[]",
                      json.dumps(dict.fromkeys(FIELDS, 2)), json.dumps(dict.fromkeys(FIELDS, True))):
        with pytest.raises(DataError, match="SCORER_OUTPUT"):
            parse_metrics(malformed)


def test_export_all_or_nothing_and_preserve_answer():
    key = sample_id("one")
    rows = [{"sample_id": key, "original_id": "one", "gold": EXACT}]
    chunk, = windows("A", ("example",))
    catalog = {key: {chunk.chunk_id: chunk}}
    good = {"chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
            "title": "A", "sent_id": 0}
    predictions = [{"sample_id": key, "answer": "paris", "citations": ["S1", "S1"]}]
    maps = {key: {"S1": good}}
    scored, gold, trace = export(rows, predictions, maps, catalog)
    assert gold == [EXACT] and scored["sp"]["one"] == [["A", 0]]
    assert trace[0]["duplicates"] == 1
    for change in [{"title": "B"}, {"title": ""}, {"sent_id": True}, {"sent_id": -1},
                   {"sent_id": 1}, {"document_id": "wrong"}, {"chunk_id": "unknown"}]:
        mixed = [dict(predictions[0], citations=["S1", "S2"])]
        mapped = {key: {"S1": good, "S2": {**good, **change}}}
        scored, _, trace = export(rows, mixed, mapped, catalog)
        assert scored == {"answer": {"one": "paris"}, "sp": {}}
        assert trace[0]["invalid_positions"] == [1]
    for refs, expected in (([], {"one": []}), (None, {}), (["other", "S1"], {})):
        pred = [dict(predictions[0], citations=refs)]
        assert export(rows, pred, maps, catalog)[0]["sp"] == expected
    assert export(rows, [], maps, catalog)[0] == {"answer": {}, "sp": {}}
    with pytest.raises(DataError, match="GOLD_IDS"):
        export(rows * 2, [], maps, catalog)
    with pytest.raises(DataError, match="PREDICTION_IDS"):
        export(rows, predictions * 2, maps, catalog)
