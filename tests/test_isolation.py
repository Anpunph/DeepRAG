"""T08, T12–T15. Trusted synthetic inputs and independent visible files."""

import random
from pathlib import Path

import pytest

from deeprag.data.build import plan, task_inputs
from deeprag.data.contracts import DataError, canonical, digest, sample_id
from deeprag.data.hotpotqa import audit
from deeprag.data.visible import _validate, read_visible


def records(official, changes=None):
    rows = [dict(official, _id=f"origin-{i}", question=str(i)) for i in range(630)]
    if changes:
        rows[0].update(changes)
    return audit(rows, layout="official", mode="labeled",
                 snapshot="synthetic", shard="toy.json").records


def test_canonical_json_and_identity():
    assert canonical({"b": [2, 1], "a": "猫"}) == '{"a":"猫","b":[2,1]}'.encode()
    with pytest.raises(ValueError):
        canonical(float("nan"))
    with pytest.raises(UnicodeError):
        canonical(chr(0xD800))
    assert sample_id("abc") == digest({"namespace": "hotpotqa/hotpot_qa",
                                      "identity_version": "sample-v1", "original_id": "abc"})


def test_independent_label_perturbations(official):
    baseline = records(official)
    ref, _ = plan(baseline, 42, "synthetic")
    for changes in ({"answer": "other"}, {"type": "comparison"}, {"level": "hard"},
                    {"supporting_facts": [["Toy", 0]]}):
        data = records(official, changes)
        actual, _ = plan(data, 42, "synthetic")
        assert [r.visible_question() for r in baseline] == [r.visible_question() for r in data]
        assert baseline[0].documents == data[0].documents
        assert actual["assignment"] == ref["assignment"]
        assert {k for k in actual["manifest"] if actual["manifest"][k] != ref["manifest"][k]} == {
            "gold_digest"}
        assert actual["manifest_digest"] != ref["manifest_digest"]
    random.Random(3).shuffle(baseline)
    assert plan(baseline, 42, "synthetic")[0] == ref


def test_sealing_and_projection(tmp_path: Path, official):
    data = records(official)[0]
    for partition, kind in [("Final", "questions"), ("Final", "evaluation"),
                            ("Smoke", "evaluation"), ("../private/Final", "documents"),
                            ("Reserve", "questions"), ("quarantine", "questions"),
                            ("Smoke", "source_refs")]:
        with pytest.raises(DataError, match="ACCESS_DENIED"):
            read_visible(tmp_path, partition, kind)
    with pytest.raises(DataError, match="POLICY_REQUIRED"):
        read_visible(tmp_path, "Smoke", "questions")
    question = data.visible_question()
    document = data.documents[0].visible()
    assert set(question) == {"sample_id", "question"}
    assert set(document) == {"document_id", "document_title", "sentences"}
    assert all(set(s) == {"sent_id", "text"} for s in document["sentences"])
    assert b"origin-" not in canonical([document, question])
    assert data.evaluation()["original_id"] == "origin-0"
    _validate(document, "documents")
    document["sentences"][0]["owner"] = "forbidden"
    with pytest.raises(DataError, match="UNSAFE_SENTENCE"):
        _validate(document, "documents")
    with pytest.raises(DataError, match="UNSAFE_QUESTION"):
        _validate({**question, "type": "bridge"}, "questions")


def test_input_identity_isolated_for_synthetic_versions(tmp_path):
    task = task_inputs(42)
    assert not {"manifest_digest", "eligibility_digest", "split_identity_digest"} & task.keys()
    variants = [task, task_inputs(43), dict(task, policy_version="synthetic"),
                dict(task, quarantine_policy_digest="synthetic"), dict(task, threshold=[1, 2])]
    for i, spec in enumerate(variants):
        folder = tmp_path / digest(spec)
        folder.mkdir()
        (folder / "marker").write_text(str(i))
    assert (tmp_path / digest(task) / "marker").read_text() == "0"
