"""Failure injection for single-writer checkpoints. All inputs here are synthetic."""

import json
from collections import Counter

import pytest

from deeprag.data.contracts import DataError, canonical, digest
from deeprag.experiments.flow import drive
from deeprag.experiments.ledger import Ledger, exclusive
from deeprag.experiments.scoring import check_scores
from deeprag.experiments.smoke import check_output, configuration, path_for, seal_output

MANIFEST = {"participants": ["q1", "q2", "q3", "q4"], "mode": "mock"}


def ok(key):
    return {"sample_id": key, "error": None, "answer": "test"}


def test_interruption_recovery_retries_and_finite_failures(tmp_path):
    calls = Counter()

    def attempt(key):
        calls[key] += 1
        if key == "q2" and calls[key] == 1 or key == "q3":
            return {"sample_id": key, "error": "TIMEOUT"}
        if key == "q4":
            return {"sample_id": key, "error": "REFUSAL"}
        return ok(key)

    ledger = Ledger(tmp_path, MANIFEST, create=True)
    drive(ledger, attempt, 1)
    assert ledger.status()["states"] == {"success": 1, "pending": 3}
    with pytest.raises(DataError, match="INCOMPLETE"):
        ledger.outputs()
    ledger = Ledger(tmp_path, MANIFEST)
    drive(ledger, attempt)
    assert calls == {"q1": 1, "q2": 2, "q3": 2, "q4": 1}
    assert ledger.status()["states"] == {"success": 2, "failed": 2}
    assert ledger.status()["reasons"] == {"TIMEOUT": 3, "REFUSAL": 1}
    assert [x["state"] for x in ledger.events if x["sample_id"] == "q2"] == [
        "running", "retryable", "running", "success"]
    seal_output(ledger)
    before = ledger.path.read_bytes()
    resumed = Ledger(tmp_path, MANIFEST)
    drive(resumed, lambda _: pytest.fail("duplicate execution"))
    check_output(resumed, required=True)
    assert ledger.path.read_bytes() == before
    assert [r["sample_id"] for r in resumed.outputs()["predictions.jsonl"]] == MANIFEST["participants"]
    with pytest.raises(DataError, match="ILLEGAL_RESTART"):
        resumed.record("q1", "running")
    with pytest.raises(DataError, match="RUN_EXISTS"):
        Ledger(tmp_path, MANIFEST, create=True)


def test_retryable_checkpoint_and_fresh_are_equivalent(tmp_path):
    ledger = Ledger(tmp_path, MANIFEST, create=True)
    ledger.record("q1", "running")
    ledger.record("q1", "retryable", "TIMEOUT")
    resumed = Ledger(tmp_path, MANIFEST)
    drive(resumed, ok)
    second = tmp_path / "fresh"
    second.mkdir()
    fresh = Ledger(second, MANIFEST, create=True)
    drive(fresh, ok)
    assert resumed.outputs()["predictions.jsonl"] == fresh.outputs()["predictions.jsonl"]
    assert resumed.status()["attempts"] == 5 and fresh.status()["attempts"] == 4


@pytest.mark.parametrize("abrupt", [True, False])
def test_in_flight_crash_blocks_automatic_restart(tmp_path, abrupt):
    ledger = Ledger(tmp_path, MANIFEST, create=True)
    if abrupt:
        ledger.record("q1", "running")
    else:
        with pytest.raises(RuntimeError):
            drive(ledger, lambda _: (_ for _ in ()).throw(RuntimeError()))
    for _ in range(2):
        ledger = Ledger(tmp_path, MANIFEST)
        with pytest.raises(DataError, match="UNKNOWN_OUTCOME"):
            drive(ledger, lambda _: pytest.fail("blind retry"))
        assert ledger.status()["states"] == {"unknown": 1, "pending": 3}
        assert ledger.status()["attempts"] == 1
    with pytest.raises(DataError, match="MISSING_OUTPUT"):
        check_output(ledger, required=True)


def test_atomic_replace_and_lock(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path, MANIFEST, create=True)
    initial = ledger.path.read_bytes()

    def fail(*args):
        raise OSError("interrupted write")

    with exclusive(tmp_path):
        with pytest.raises(DataError, match="RUN_BUSY"):
            with exclusive(tmp_path):
                pytest.fail("two writers")
    with monkeypatch.context() as patch:
        patch.setattr("os.replace", fail)
        with pytest.raises(OSError):
            ledger.record("q1", "running")
    assert ledger.path.read_bytes() == initial
    assert Ledger(tmp_path, MANIFEST).status()["attempts"] == 0


def test_corrupt_event_chain_and_derived_outputs(tmp_path):
    ledger = Ledger(tmp_path, MANIFEST, create=True)
    drive(ledger, ok)
    seal_output(ledger)
    data = json.loads(ledger.path.read_bytes())
    data["events"][1]["result"]["answer"] = "changed"
    ledger.path.write_bytes(canonical(data))
    with pytest.raises(DataError, match="CHECKPOINT_MISMATCH"):
        Ledger(tmp_path, MANIFEST)
    data.pop("checksum")
    ledger.path.write_bytes(canonical({**data, "checksum": digest(data)}))
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        check_output(Ledger(tmp_path, MANIFEST), required=True)
    pred = tmp_path / "output" / "predictions.jsonl"
    pred.unlink()
    with pytest.raises(DataError, match="OUTPUT_FILES"):
        check_output(ledger)
    assert not pred.exists()


@pytest.mark.parametrize("change", [
    {"participants": ["q3", "q1", "q4", "q2"]}, {"mode": "retrieval_only"},
    {"seed": 43}, {"protocol": "Pooled"}, {"top_k": 1}, {"variant": "hidden"},
    {"index_version": "other"}, {"corpus": "other"}, {"strategy": "other"},
])
def test_checkpoint_never_crosses_configuration(tmp_path, change):
    Ledger(tmp_path, MANIFEST, create=True)
    with pytest.raises(DataError, match="CHECKPOINT_MISMATCH"):
        Ledger(tmp_path, {**MANIFEST, **change})


def test_invalid_scope_paths_and_unavailable_modes(tmp_path):
    for invalid in ("../x", "", "/tmp", ".pending-1"):
        with pytest.raises(DataError, match="INVALID_RUN_ID"):
            path_for(tmp_path, invalid)
    for mode in ("online", "replay", "fallback"):
        with pytest.raises(DataError, match="INVALID_EXPERIMENT"):
            configuration(mode, "Pooled")
    with pytest.raises(DataError, match="INVALID_EXPERIMENT"):
        configuration("mock", "Final")
    assert configuration("mock", "Pooled")["model_calls"] == 0
    assert configuration("retrieval_only", "Pooled")["mock"] is None


def test_changed_score_is_not_replaced(tmp_path):
    ledger = Ledger(tmp_path, MANIFEST, create=True)
    drive(ledger, ok)
    seal_output(ledger)
    scores = tmp_path / "evaluation"
    scores.mkdir()
    file = scores / "metrics.json"
    file.write_bytes(canonical({"n": 4}))
    check_scores(ledger, {"metrics.json": {"n": 4}})
    file.write_bytes(canonical({"n": 1}))
    with pytest.raises(DataError, match="CORRUPT_EVALUATION"):
        check_scores(ledger)
    assert json.loads(file.read_bytes()) == {"n": 1}


def test_retry_requires_confirmed_timeout_and_zero_budget(tmp_path):
    ledger = Ledger(tmp_path, MANIFEST, create=True)
    ledger.record("q1", "running")
    with pytest.raises(DataError, match="UNSAFE_RETRY"):
        ledger.record("q1", "retryable", "REFUSAL")
    state = json.loads(ledger.path.read_bytes())
    state.pop("checksum")
    state["events"][0]["model_calls"] = 1
    ledger.path.write_bytes(canonical({**state, "checksum": digest(state)}))
    with pytest.raises(DataError, match="BAD_EVENT"):
        Ledger(tmp_path, MANIFEST)
