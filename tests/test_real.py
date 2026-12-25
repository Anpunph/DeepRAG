"""Real pinned data, offline. Never include record content in assertion output."""

import hashlib
import json
import random
import shutil
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from deeprag.data import freeze, snapshot
from deeprag.data.build import audit_root, audit_snapshot, build, frozen_path, plan
from deeprag.data.contracts import ROWS, SHA256, SIZE, DataError, canonical, digest
from deeprag.data.quarantine import admit, eligibility_digest
from deeprag.data.splits import members
from deeprag.data.visible import read_visible

pytestmark = pytest.mark.real
POLICY = Path(__file__).resolve().parents[1] / "policies/quarantine-v1.json"


@pytest.fixture(scope="module")
def isolated(real_root):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        path = snapshot.location(root)
        path.parent.mkdir(parents=True)
        path.write_bytes(snapshot.verified_bytes(snapshot.location(real_root)))
        shutil.copyfile(snapshot.location(real_root).with_name("source.json"),
                        path.with_name("source.json"))
        yield root


@pytest.fixture
def scratch():
    with TemporaryDirectory() as temp:
        yield Path(temp)


def test_actual_shard_offline_and_reuse(real_root, monkeypatch, scratch):
    """T01–T06. Test interrupted/corrupt copies separately from the verified original."""
    data = snapshot.location(real_root).read_bytes()
    assert len(data) == SIZE and hashlib.sha256(data).hexdigest() == SHA256
    calls = []

    def transfer(path):
        calls.append(path)
        path.write_bytes(data)
        return "huggingface.co"

    monkeypatch.setattr(snapshot, "download", transfer)
    fresh = snapshot.acquire(scratch)
    assert fresh["actual_rows"] == ROWS and not fresh["reused"]
    assert snapshot.acquire(scratch)["reused"] and len(calls) == 1
    local = snapshot.location(scratch)
    local.with_name("source.json").write_bytes(b"{}")
    with pytest.raises(DataError, match="SOURCE_MANIFEST_MISMATCH"):
        snapshot.acquire(scratch)
    with monkeypatch.context() as patch:
        patch.setattr(snapshot, "ROWS", ROWS + 1)
        with pytest.raises(DataError, match="ROW_COUNT_MISMATCH"):
            snapshot.verify(local)
    for value, code in [(data[:-1], "SIZE_MISMATCH"),
                        (bytes([data[0] ^ 1]) + data[1:], "SHA256_MISMATCH")]:
        local.write_bytes(value)
        with pytest.raises(DataError, match=code):
            snapshot.acquire(scratch)
    assert len(calls) == 1
    with pytest.raises(DataError, match="SHA256_MISMATCH"):
        audit_snapshot(scratch)
    failure, = (audit_root(scratch) / "failures").glob("*.json")
    fault = json.loads(failure.read_bytes())
    assert not fault["audit_complete"] and "error_records" not in fault
    assert fault["code"] == "SHA256_MISMATCH"


def fingerprint(folder: Path) -> dict:
    return {p.relative_to(folder): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
            for p in folder.rglob("*") if p.is_file()}


def test_real_strict_path(isolated):
    """T03, T06–T07, T15, T20. Strict mode never admits the known anomaly."""
    stats = {}
    with pytest.raises(DataError, match="UNRESOLVED_RECORD_ERRORS"):
        build(isolated, status=stats)
    saved = json.loads(Path(stats["audit_path"]).read_bytes())
    assert saved["complete"] and len(saved["rows"]) == ROWS
    assert [row["row_index"] for row in saved["rows"]] == list(range(ROWS))
    assert stats["total_physical_records"] == stats["valid_records"] + stats["error_records"] == ROWS
    assert stats["error_records"] == stats["unresolved_error_records"] == stats["error_events"] == 1
    assert not stats["freeze_allowed"] and stats["approved_quarantined_records"] == 0
    assert stats["error_reasons"] == {"SENT_ID_OUT_OF_BOUNDS": 1}
    assert stats["warning_reasons"] == {"EMPTY_SENTENCE": 49}
    assert sum(row["status"] == "WARNING" for row in saved["rows"]) == 49


@pytest.fixture(scope="module")
def published(isolated):
    report = build(isolated, policy=POLICY)
    assert report["publication"] == "published"
    assert report["file_verified"] and report["audit_complete"] and report["freeze_allowed"]
    assert report["approved_quarantined_records"] == report["error_records"] == 1
    assert report["unresolved_error_records"] == 0
    return Path(report["manifest_path"]).parent


def test_authorized_scope_and_reproducibility(isolated, published):
    """T10–T14, T18. Recompute from the full original, without reading diagnostic data."""
    original = fingerprint(published)
    manifest = json.loads((published / "manifest.json").read_bytes())
    assert manifest["status"] == "frozen" and manifest["manifest"]["version"] == "manifest-v2"
    assert manifest["counts"] == {"Smoke": 20, "Development": 100, "Final": 500, "Reserve": 6784}
    assert manifest["manifest_digest"] == digest(manifest["manifest"])
    parts = manifest["assignment"]["partitions"]
    for a, b in combinations(parts, 2):
        assert set(members(a)).isdisjoint(members(b))
        assert {g["group_id"] for g in a["groups"]}.isdisjoint(g["group_id"] for g in b["groups"])
    report = audit_snapshot(isolated)
    keys = [key for p in parts for key in members(p)]
    assert len(keys) == len(set(keys)) == ROWS - 1
    assert set(keys) == {r.sample_id for r in report.records}
    assert report.unresolved[0].sample_id not in keys
    assert len(keys) + len(report.unresolved) == ROWS
    assert eligibility_digest(keys) == manifest["manifest"]["eligibility_digest"]
    assert digest(manifest["assignment"]) == manifest["manifest"]["split_identity_digest"]
    random.Random(100).shuffle(report.records)
    random.Random(200).shuffle(report.rows)
    approved = admit(report, POLICY.read_bytes())
    fresh, _ = plan(report.unresolved + report.records, 42, admitted=approved)
    for key in ("manifest", "manifest_digest", "assignment", "counts", "group_audit"):
        assert canonical(fresh[key]) == canonical(manifest[key])
    assert build(isolated, policy=POLICY)["publication"] == "reused"
    assert fingerprint(published) == original


def test_development_gate(isolated, published, tmp_path):
    assert not (published / "visible" / "Final").exists()
    assert (published / "private" / "Final" / "evaluation.json").is_file()
    questions = read_visible(isolated, "Smoke", "questions", policy=POLICY)
    docs = read_visible(isolated, "Development", "documents", policy=POLICY)
    assert len(questions) == 20 and len(docs) > 0
    assert all(set(q) == {"sample_id", "question"} for q in questions)
    assert all(set(d) == {"document_id", "document_title", "sentences"} for d in docs)
    assert not any(q["sample_id"] == json.loads(POLICY.read_bytes())["sample_id"] for q in questions)
    for partition in ("Final", "Reserve", "quarantine"):
        with pytest.raises(DataError, match="ACCESS_DENIED"):
            read_visible(isolated, partition, "questions", policy=POLICY)
    with pytest.raises(DataError, match="POLICY_REQUIRED"):
        read_visible(isolated, "Smoke", "questions")
    forged = tmp_path / "forged.json"
    forged.write_bytes(canonical(dict(json.loads(POLICY.read_bytes()), approved=True)))
    with pytest.raises(DataError, match="POLICY_FIELDS"):
        read_visible(isolated, "Smoke", "questions", policy=forged)
    with pytest.raises(DataError, match="POLICY_FIELDS"):
        build(isolated, policy=forged)


def test_conflicts_are_preserved(isolated, published, scratch):
    """Only mutate isolated copies. Even a forged, internally consistent manifest fails."""
    shutil.copytree(isolated / "trusted", scratch / "trusted")
    copy = frozen_path(scratch, 42)
    shutil.copytree(published, copy)
    expected = {str(p.relative_to(published)): p.read_bytes()
                for p in published.rglob("*.json")}
    name = "private/Final/evaluation.json"
    (copy / name).unlink()
    with pytest.raises(DataError, match="MISSING_ARTIFACT"):
        freeze.publish(copy, expected)
    with pytest.raises(DataError, match="MISSING_ARTIFACT"):
        read_visible(scratch, "Smoke", "questions", policy=POLICY)
    assert not (copy / name).exists()
    (copy / name).write_bytes(b"broken")
    with pytest.raises(DataError, match="ARTIFACT_CONFLICT"):
        freeze.publish(copy, expected)
    (copy / name).write_bytes(expected[name])
    m = json.loads(expected["manifest.json"])
    m["assignment"]["partitions"][0]["groups"].reverse()
    m["manifest"]["split_identity_digest"] = digest(m["assignment"])
    m["manifest_digest"] = digest(m["manifest"])
    visible = "visible/Smoke/questions.json"
    changed = canonical(list(reversed(json.loads(expected[visible]))))
    (copy / visible).write_bytes(changed)
    m["files"][visible] = hashlib.sha256(changed).hexdigest()
    (copy / "manifest.json").write_bytes(canonical(m))
    before = fingerprint(copy)
    with pytest.raises(DataError, match="ARTIFACT_CONFLICT"):
        build(scratch, policy=POLICY)
    assert before == fingerprint(copy)
    assert list(copy.parent.iterdir()) == [copy]
    path = snapshot.location(scratch)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(DataError, match="SIZE_MISMATCH"):
        build(scratch, policy=POLICY)
    assert before == fingerprint(copy)


def test_interruption_and_seed_isolation(isolated, published, scratch, monkeypatch):
    shutil.copytree(isolated / "trusted", scratch / "trusted")
    baseline = fingerprint(published)
    with monkeypatch.context() as patch:
        def stop_before_rename(pending, target):
            assert pending.parent == target.parent and (pending / "manifest.json").is_file()
            raise DataError("SIMULATED_INTERRUPT")

        patch.setattr(freeze, "_rename_once", stop_before_rename)
        with pytest.raises(DataError, match="SIMULATED_INTERRUPT"):
            build(scratch, policy=POLICY)
    assert not frozen_path(scratch, 42).exists()
    pending = frozen_path(scratch, 42).parent / ".pending-stale"
    shutil.copytree(published, pending)
    with pytest.raises(DataError, match="FROZEN_UNAVAILABLE"):
        read_visible(scratch, "Smoke", "questions", policy=POLICY)
    other = build(isolated, seed=43, policy=POLICY)
    assert other["publication"] == "published" and frozen_path(isolated, 43) != published
    assert fingerprint(published) == baseline
    with pytest.raises(DataError, match="ACCESS_DENIED"):
        read_visible(isolated, "Smoke", "questions", seed=43, policy=POLICY)
