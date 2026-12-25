"""T07/T08/T20. Controlled in-memory rows, never published.

Only the identity of the known exception comes from the verified shard.
The candidate IDs, texts and label variants are generated independently.
"""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from deeprag.data.build import plan
from deeprag.data.contracts import ROWS, SHA256, SHARD, DataError
from deeprag.data.hotpotqa import audit
from deeprag.data.quarantine import admit
from deeprag.data.snapshot import location, verified_bytes

pytestmark = pytest.mark.real
POLICY = Path(__file__).resolve().parents[1] / "policies/quarantine-v1.json"


@pytest.fixture(scope="module")
def identity(real_root):
    raw = verified_bytes(location(real_root))
    return pq.read_table(pa.BufferReader(raw), columns=["id"])["id"][5059].as_py()


def controlled(identity, *, change=None, exception=None, reverse=False):
    # Logical tests only. No synthetic bytes are sent to the production file gate.
    base = {"context": {"title": ["Object"], "sentences": [["a", "b", "c", "d", "e"]]},
            "answer": "a", "type": "bridge", "level": "easy",
            "supporting_facts": {"title": ["Object", "Object"], "sent_id": [0, 1]}}
    rows = [dict(base, id=f"toy-{i}", question=str(i)) for i in range(ROWS - 1)]
    rows[0].update(change or {})
    bad = dict(base, id=identity, question="toy exception",
               supporting_facts={"title": ["Object"], "sent_id": [902]})
    bad.update(exception or {})
    rows.append(bad)
    if reverse:
        rows.reverse()
    return audit(rows, layout="hf", snapshot=SHA256, shard=SHARD, mode="labeled")


def logical_result(report):
    decision = admit(report, POLICY.read_bytes())
    result, _ = plan(report.records + report.unresolved, 42, admitted=decision)
    return {r.sample_id for r in decision.eligible}, result


def test_legal_label_changes_from_scratch(identity):
    ids = {hashlib.sha256(json.dumps({
        "identity_version": "sample-v1", "namespace": "hotpotqa/hotpot_qa",
        "original_id": f"toy-{i}"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for i in range(ROWS - 1)}
    baseline_ids, ref = logical_result(controlled(identity))
    assert baseline_ids == ids
    for change in ({"answer": "b"}, {"level": "hard"}, {"type": "comparison"},
                   {"supporting_facts": {"title": ["Object"], "sent_id": [3]}},
                   {"supporting_facts": {"title": ["Object", "Object"], "sent_id": [1, 0]}}):
        current_ids, result = logical_result(controlled(identity, change=change))
        assert current_ids == ids
        assert result["assignment"] == ref["assignment"]
        assert result["group_audit"] == ref["group_audit"]
        changed = {k for k, v in result["manifest"].items() if v != ref["manifest"][k]}
        assert changed == {"gold_digest"}
        assert result["manifest_digest"] != ref["manifest_digest"]
    assert logical_result(controlled(identity, reverse=True)) == (ids, ref)


def facts(*indices):
    return {"supporting_facts": {"title": ["Object"] * len(indices), "sent_id": list(indices)}}


@pytest.mark.parametrize("change,exception,reason", [
    ({}, facts(902, 902), "ERROR_EVENT_COUNT_MISMATCH"),
    ({}, facts(902, -1), "ERROR_EVENT_COUNT_MISMATCH"),
    (facts(902), {}, "ERROR_RECORD_COUNT_MISMATCH"),
    ({"answer": None}, {}, "ERROR_RECORD_COUNT_MISMATCH"),
    ({}, facts(0), "ERROR_RECORD_COUNT_MISMATCH"),
    ({}, facts(901), "ERROR_EVENT_MISMATCH"),
    ({}, {"id": "different"}, "ERROR_IDENTITY_MISMATCH"),
    ({}, {"context": {"title": ["Object"], "sentences": [["a"]]}}, "ERROR_EVENT_MISMATCH"),
    ({}, {"context": {"title": ["Object", "Object"],
                      "sentences": [["a"], ["b"]]}}, "ERROR_EVENT_COUNT_MISMATCH"),
])
def test_policy_rejects_changes(identity, change, exception, reason):
    report = controlled(identity, change=change, exception=exception)
    if exception == facts(902, 902):
        stats = report.summary()
        assert stats["error_records"] == 1 and stats["error_events"] == 2
        assert stats["error_reasons"] == {"SENT_ID_OUT_OF_BOUNDS": 1}
    with pytest.raises(DataError, match=reason):
        admit(report, POLICY.read_bytes())


def test_incomplete_or_changed_source(identity):
    report = controlled(identity)
    report.rows[0]["snapshot"] = "changed"
    with pytest.raises(DataError, match="AUDIT_SOURCE_MISMATCH"):
        admit(report, POLICY.read_bytes())
    report.rows.pop(0)
    with pytest.raises(DataError, match="INCOMPLETE_AUDIT"):
        admit(report, POLICY.read_bytes())
