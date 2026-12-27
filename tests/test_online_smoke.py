"""B03 release and recovery. The test process denies sockets and never opens a key file."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import httpx
import pytest

from deeprag import config
from deeprag.config import B03_REQUEST, B03_RUN, B03_SAMPLE, SETTINGS, TrialApproval, b03_config
from deeprag.data.contracts import DataError, canonical, digest
from deeprag.experiments import online_smoke as trial
from deeprag.generation import budget, transport
from deeprag.generation.budget import CallLedger, upper_bound, usage_of
from deeprag.generation.offline import GenerationRequest
from deeprag.generation.qwen import QwenAdapter, build_request, input_bound, trial_request

GRANT = TrialApproval(5140, True, True, True)
ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
USAGE = {"prompt_tokens": 510, "completion_tokens": 14, "total_tokens": 524,
         "prompt_tokens_details": {"cached_tokens": 10}}


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / B03_RUN
    folder.parent.mkdir()
    monkeypatch.setattr(budget, "B03_ROOT", tmp_path)
    monkeypatch.setattr(trial, "B03_ROOT", tmp_path)
    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(transport, "_pool", pytest.fail)
    return folder


@pytest.mark.parametrize("change", [
    {"free_tokens": 5139}, {"free_tokens": True}, {"stop_on_exhaustion": False},
    {"usage_and_data_authorized": False}, {"credential_confirmed": False},
])
def test_release_requires_all_attestations(scratch, change):
    with pytest.raises(DataError, match="TRIAL_NOT_CONFIRMED"):
        trial.run("online", replace(GRANT, **change))
    assert not scratch.exists()


def test_no_implicit_authority_or_mock_replacement(scratch):
    with pytest.raises(DataError, match="ONLINE_NOT_AUTHORIZED"):
        trial.run("online")
    with pytest.raises(DataError, match="MISSING_CALL_LEDGER"):
        trial.run("replay")
    config = b03_config()
    assert config.budget.max_cost_cny == 0 and config.llm.concurrency == 1
    assert upper_bound(config.llm) == (2570, 30478000)
    assert SETTINGS.experiment.mode == "mock" and SETTINGS.budget.max_requests == 0
    with pytest.raises(DataError, match="BUDGET_EXHAUSTED"):
        transport._check_release(config)
    for cap in ({"max_requests": 3}, {"max_total_tokens": 5141}, {"max_cost_cny": 0.01}):
        with pytest.raises(DataError, match="B03_PROFILE_MISMATCH"):
            replace(config, budget=replace(config.budget, **cap)).validate()
    with pytest.raises(DataError, match="INVALID_TRIAL_PATH"):
        CallLedger(scratch.parent, config, digest(1), create=True, approval=GRANT)
    scratch.mkdir()
    with pytest.raises(DataError, match="ONLINE_NOT_AUTHORIZED"):
        CallLedger(scratch, config, digest(1), create=True)
    ledger = CallLedger(scratch, config, digest(1), create=True, approval=GRANT)
    with pytest.raises(DataError, match="INVALID_TRIAL_SCOPE"):
        QwenAdapter(ledger, B03_SAMPLE, digest(1), simulate=pytest.fail)
    with pytest.raises(DataError, match="INVALID_TRIAL_SCOPE"):
        ledger.reserve("another", digest(1))
    assert ledger.events() == []


def test_bound_charges_utf8_schema_and_role_overhead():
    cfg = b03_config()
    short = GenerationRequest("Question?", "[S1] text", ("S1",))
    body = build_request(short, cfg)
    assert input_bound(body) > sum(len(m["content"]) for m in body["messages"]) + len(
        canonical(body["response_format"]))
    with pytest.raises(DataError, match="INPUT_LIMIT"):
        trial_request(replace(short, context="[S1] " + "示" * 700), cfg)
    with pytest.raises(DataError, match="UNAPPROVED_REQUEST"):
        trial_request(short, cfg)


def test_single_dispatch_and_settlement_survive_restart(scratch):
    scratch.mkdir()
    cfg = b03_config()
    ledger = CallLedger(scratch, cfg, digest(1), create=True, approval=GRANT)
    first = ledger.reserve(B03_SAMPLE, digest(2))
    ledger.begin_dispatch()
    resumed = CallLedger(scratch, cfg, digest(1), approval=GRANT)
    with pytest.raises(DataError, match="UNAUTHORIZED_DISPATCH"):
        resumed.begin_dispatch()
    assert resumed.finish(first, reason="RATE_LIMIT", http=429, elapsed_ns=1,
                          usage=usage_of(ZERO), retry_delay=0)
    second = ledger.reserve(B03_SAMPLE, digest(2))
    assert second.attempt == 2
    ledger.begin_dispatch()
    assert not ledger.finish(second, reason="RATE_LIMIT", http=429, elapsed_ns=1,
                             usage=usage_of(ZERO), retry_delay=0)
    with pytest.raises(DataError, match="CALL_ALREADY_RECORDED"):
        resumed.reserve(B03_SAMPLE, digest(2))
    with pytest.raises(DataError, match="DUPLICATE_SETTLEMENT"):
        resumed.finish(second, reason="OK", http=200, elapsed_ns=1, usage=usage_of(USAGE))
    assert len(resumed.events()) == 2


def test_replay_pair_never_grants_online_authority(scratch, monkeypatch):
    policy = trial.read_json(trial.REPLAY_POLICY)
    saved = {"base": trial.BASE, "code_sha256": policy["producer_sha256"]}
    stamp = {"commit": trial.BASE, "code_digest": policy["reader_sha256"]}
    assert trial._run_code("replay", saved, stamp) == saved["code_sha256"]
    with pytest.raises(DataError, match="B03_CODE_MISMATCH"):
        trial._run_code("online", saved, stamp)
    for field in ("code_sha256", "base"):
        with pytest.raises(DataError, match="B03_(CODE|RUN)_MISMATCH"):
            trial._run_code("replay", dict(saved, **{field: digest("other")}), stamp)
    with pytest.raises(DataError, match="B03_CODE_MISMATCH"):
        trial._run_code("replay", saved, dict(stamp, code_digest=digest("changed")))
    monkeypatch.setattr(trial, "code_stamp", lambda: dict(stamp, commit="0" * 40))
    with pytest.raises(DataError, match="B03_BASE_MISMATCH"):
        trial.run("online", GRANT)
    with pytest.raises(DataError, match="B03_BASE_MISMATCH"):
        trial.run("check")
    assert not scratch.exists()


@pytest.fixture
def smoke(scratch, real_root, monkeypatch):
    # Exercise the fixed Smoke input locally. Only the run directory is writable.
    # Authorize the local checkout solely for these new, mock-transport runs.
    monkeypatch.setattr(trial, "BASE", trial.code_stamp()["commit"])
    original = trial.frozen_path
    monkeypatch.setattr(trial, "frozen_path", lambda root, seed: original(real_root, seed))
    (scratch.parents[1] / "upstream").symlink_to(real_root / "upstream")
    secret = "synthetic-test-key"
    seen = []

    def install(handler):
        def handle(request):
            assert str(request.url) == SETTINGS.llm.base_url + "/chat/completions"
            assert request.method == "POST" and digest(json.loads(request.content)) == B03_REQUEST
            body = json.loads(request.content)
            assert body["enable_thinking"] is False and body["max_completion_tokens"] == 512
            assert set(json.loads(body["messages"][1]["content"])) == {"question", "evidence"}
            assert "authorization" in request.headers
            seen.append(1)
            return handler()

        monkeypatch.setattr(transport, "_credential", lambda *args: secret)
        monkeypatch.setattr(transport, "_pool", lambda *a, **kw: httpx.MockTransport(handle))

    yield scratch, seen, install
    for file in scratch.rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            assert secret.encode() not in raw and b"synthetic-reasoning" not in raw
            assert b"Authorization" not in raw and b"supporting_facts" not in raw


def reply(answer="synthetic", citations=("S1",), usage=USAGE):
    content = json.dumps({"answer": answer, "citations": citations})
    message = {"role": "assistant", "content": content, "reasoning_content": "synthetic-reasoning"}
    return httpx.Response(200, json={"model": SETTINGS.llm.model, "usage": usage,
                                     "choices": [{"message": message, "finish_reason": "stop"}]})


@pytest.mark.real
def test_first_only_zero_cost_and_offline_replay(smoke, monkeypatch):
    folder, seen, install = smoke
    check = trial.run()
    assert check["input_upper_bound"] <= 2048 and check["context_codepoints"] <= 1200
    assert not folder.exists()
    install(lambda: httpx.Response(429, json={"usage": ZERO}, headers={"Retry-After": "0"})
            if len(seen) == 1 else reply())
    result = trial.run("online", GRANT)
    assert result["verified"] and result["prediction"]["mode"] == "online"
    assert result["prediction"]["valid"] and result["official"]["em"] == 0
    assert result["new_dispatches"] == 2 and result["known_tokens"] == 524
    assert result["nominal_cny"] == pytest.approx((500 * .8 + 10 * .1 + 14 * 2.7) / 1e6)
    assert result["paid_cap_cny"] == 0 and result["actual_bill_cny"] is None
    assert (folder / "online.sqlite").exists() and not (folder / "simulation.sqlite").exists()
    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(trial.BM25Index, "search", pytest.fail)
    for action, grant in (("online", GRANT), ("replay", None)):
        replay = trial.run(action, grant)
        assert replay["new_dispatches"] == 0 and replay["official"] == result["official"]
        assert replay["end_to_end_ns"] == result["end_to_end_ns"]
    (folder / "output/account.json").write_bytes(canonical({"paid_cap_cny": 0}))
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        trial.run("online", GRANT)
    assert len(seen) == 2


@pytest.mark.real
@pytest.mark.parametrize("error", ["FREE_QUOTA_EXHAUSTED", "TIMEOUT", "AUTH_FAILED",
                                    "INVALID_USAGE", "USAGE_OVER_LIMIT", "REDIRECT_DENIED"])
def test_failure_never_redispatched(smoke, error):
    folder, seen, install = smoke

    def fail():
        if error == "TIMEOUT":
            raise httpx.ReadTimeout("synthetic-test-key")
        if error == "INVALID_USAGE":
            return reply(usage=None)
        if error == "USAGE_OVER_LIMIT":
            return reply(usage={"prompt_tokens": 2049, "completion_tokens": 1, "total_tokens": 2050})
        if error == "REDIRECT_DENIED":
            return httpx.Response(307, headers={"location": "https://invalid.invalid"})
        if error == "AUTH_FAILED":
            return httpx.Response(401, json={})
        return httpx.Response(403, json={"code": "AllocationQuota.FreeTierOnly"})

    install(fail)
    result = trial.run("online", GRANT)
    assert result["reason"] == error and result["held_tokens"] >= 2570
    assert result["status"] == "RECONCILIATION_REQUIRED"
    assert trial.run("online", GRANT)["new_dispatches"] == 0
    assert len(seen) == 1 and not (folder / "output").exists()


@pytest.mark.real
@pytest.mark.parametrize("answer,refs,outcome", [("noanswer", [], "abstention"),
                                                 ("bad", ["S1", "S999"], "UNKNOWN_CITATION")])
def test_quality_never_controls_retry(smoke, answer, refs, outcome):
    folder, seen, install = smoke
    install(lambda: reply(answer, refs))
    report = trial.run("online", GRANT)
    assert report["prediction"]["outcome"] == outcome
    assert report["prediction"]["answer"] == answer and len(seen) == 1
    assert report["prediction"]["valid"] is (outcome == "abstention")
    assert trial.run("replay")["new_dispatches"] == 0
    (folder / "online.sqlite").rename(folder / "lost")
    with pytest.raises(DataError, match="MISSING_CALL_LEDGER"):
        trial.run("online", GRANT)
    assert len(seen) == 1


@pytest.mark.real
def test_replay_rejects_changed_inputs_and_resume_never_redispatches(smoke, monkeypatch):
    folder, seen, install = smoke
    install(reply)
    trial.run("online", GRANT)
    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(transport, "_pool", pytest.fail)
    with monkeypatch.context() as patch:
        stamp = trial.code_stamp()
        patch.setattr(trial, "code_stamp", lambda: dict(stamp, code_digest=digest("modified")))
        for args in (("replay",), ("online", GRANT)):
            with pytest.raises(DataError, match="B03_CODE_MISMATCH"):
                trial.run(*args)
    with monkeypatch.context() as patch:
        patch.setattr(config, "SETTINGS", replace(SETTINGS, context=replace(SETTINGS.context, budget=999)))
        with pytest.raises(DataError, match="B03_PROFILE_MISMATCH"):
            trial.run("replay")
    with monkeypatch.context() as patch:
        read = trial.read_json
        patch.setattr(trial, "read_json", lambda p: [] if p.name == "questions.json" else read(p))
        with pytest.raises(DataError, match="FROZEN_FILE_MISMATCH"):
            trial.run("replay")
    assert trial.run("replay")["new_dispatches"] == 0 and len(seen) == 1


@pytest.mark.real
@pytest.mark.parametrize("fault,reason", [
    ("missing", "INCOMPLETE_RUN"), ("truncated", "OUTPUT_MISMATCH"),
    ("manifest", "B03_RUN_MISMATCH"), ("ledger", "INVALID_CALL_CHECKPOINT"),
    ("wal", "RECONCILIATION_REQUIRED"),
])
def test_replay_rejects_damage_without_writes(smoke, monkeypatch, fault, reason):
    folder, seen, install = smoke
    install(reply)
    trial.run("online", GRANT)
    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(trial, "_dispatch", pytest.fail)
    if fault == "missing":
        (folder / "output").rename(folder / "unpublished")
    elif fault == "truncated":
        (folder / "output/official.json").write_bytes(b"{")
    elif fault == "manifest":
        path = folder / "manifest.json"
        path.write_bytes(canonical(dict(trial.read_json(path), lock_sha256=digest("other"))))
    elif fault == "ledger":
        with closing(sqlite3.connect(folder / "online.sqlite")) as db, db:
            db.execute("UPDATE calls SET tokens=0")
    else:
        (folder / "online.sqlite-wal").write_bytes(b"uncheckpointed")

    def snapshot():
        return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(DataError, match=reason):
        trial.run("replay")
    assert snapshot() == before and len(seen) == 1
