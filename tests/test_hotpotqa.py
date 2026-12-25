"""T07, T09, T20. Synthetic format and physical error cases."""

import hashlib
import json
from copy import deepcopy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from deeprag.data.contracts import SHARD, DataError
from deeprag.data.hotpotqa import audit, load
from deeprag.data.models import content_digests


def check(rows, layout="official", mode="labeled"):
    return audit(rows, layout=layout, snapshot="synthetic", shard="example", mode=mode)


def test_equivalent_json_and_parquet(official, hf):
    raw = json.dumps([official]).encode()
    buf = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([hf]), buf)
    binary = buf.getvalue().to_pybytes()
    a = load(raw, layout="official", shard="toy.json", mode="labeled").records[0]
    b = load(binary, layout="hf", shard="toy.parquet", mode="labeled").records[0]
    assert a.visible_question() == b.visible_question()
    assert a.documents == b.documents and a.gold == b.gold
    assert a.original_id == b.original_id == official["_id"]
    assert a.documents[0].visible()["sentences"][2] == {"sent_id": 2, "text": "Third."}
    assert a.gold.supporting_facts == (("Toy", 2), ("Toy shop", 0))
    assert content_digests([a]) == content_digests([b])
    for record, data, name, layout in [(a, raw, "toy.json", "official"),
                                       (b, binary, "toy.parquet", "hf")]:
        assert record.origin.snapshot == hashlib.sha256(data).hexdigest()
        assert (record.origin.shard, record.origin.row_index, record.origin.layout) == (name, 0, layout)


def test_all_physical_rows_and_reasons(official):
    missing = {"question": "?!", "context": []}
    other = deepcopy(official)
    other.update(_id="other", context=[["Toy", ["changed", "content", "here"]], ["Toy shop", ["x"]]])
    bad = dict(official, question="！", level=None, supporting_facts=[["missing", -1]])
    report = check([official, missing, bad, dict(official, _id="warning"), other])
    stats = report.summary()
    assert [r["row_index"] for r in report.rows] == list(range(5))
    assert [r["status"] for r in report.rows] == ["ERROR", "ERROR", "ERROR", "WARNING", "PASS"]
    assert stats["error_records"] == 3 and stats["valid_records"] == 2
    assert stats["warning_records"] == 3
    assert stats["error_reasons"]["DUPLICATE_ID"] == 2
    assert {"INVALID_ID", "INVALID_ANSWER", "INVALID_SUPPORTING_FACTS",
            "INVALID_TYPE", "INVALID_LEVEL"} <= set(report.rows[1]["errors"])
    assert {"DUPLICATE_ID", "EMPTY_NORMALIZED_QUESTION", "INVALID_LEVEL",
            "MISSING_SUPPORT_TITLE", "INVALID_SENT_ID"} == set(report.rows[2]["errors"])
    assert report.records[0].documents[0].sentences[1] == ""


@pytest.mark.parametrize("change,reason", [
    ({"context": {"title": ["T"], "sentences": []}}, "CONTEXT_LENGTH"),
    ({"supporting_facts": {"title": ["T"], "sent_id": []}}, "SUPPORTING_FACTS_LENGTH"),
    ({"context": {"title": ["T"], "sentences": ["not a list"]}}, "INVALID_SENTENCES"),
    ({"context": {"title": ["T", "T"], "sentences": [["x"], ["y"]]}}, "AMBIGUOUS_TITLE"),
    ({"context": {"title": [" "], "sentences": [["x"]]}}, "INVALID_TITLE"),
    ({"supporting_facts": {"title": ["Toy"], "sent_id": [True]}}, "INVALID_SENT_ID"),
    ({"supporting_facts": {"title": ["Toy"], "sent_id": [3]}}, "SENT_ID_OUT_OF_BOUNDS"),
    ({"supporting_facts": {"title": ["Toy"], "sent_id": [-1]}}, "INVALID_SENT_ID"),
    ({"supporting_facts": {"title": [[]], "sent_id": [2]}}, "MISSING_SUPPORT_TITLE"),
    ({"answer": None}, "INVALID_ANSWER"),
])
def test_invalid_nested_data(hf, change, reason):
    report = check([{**hf, **change}], layout="hf")
    assert not report.records and reason in report.rows[0]["errors"]


def test_explicit_unlabeled_only(official):
    row = {k: official[k] for k in ["_id", "question", "context"]}
    assert check([row]).summary()["error_records"] == 1
    assert check([official], mode="unlabeled").summary()["error_records"] == 1
    records = check([row], mode="unlabeled").records
    assert records[0].gold is None and content_digests(records)["gold_digest"] is None
    with pytest.raises(DataError, match="LABELS_REQUIRED"):
        audit([row], layout="hf", snapshot="other", shard=SHARD, mode="unlabeled")
