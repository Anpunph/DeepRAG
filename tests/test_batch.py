"""Offline B04/B05. Only a synthetic key and HTTPX in-memory transport are installed."""
import asyncio
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import httpx
import pytest

from deeprag.config import (
    B04_RUN, B04_SCOPE, SETTINGS, BatchApproval, TrialApproval, b04_config,
)
from deeprag.data.contracts import DataError, digest
from deeprag.experiments import batch, batch_plan
from deeprag.experiments.batch_score import pair
from deeprag.experiments.ledger import read_json
from deeprag.generation import budget, transport
from deeprag.generation.budget import CallLedger, Usage
from deeprag.generation.qwen import batch_bound, build_request

APPROVAL = BatchApproval(205600, True, True, True)


def test_explicit_authority_and_pair_membership():
    assert SETTINGS.experiment.mode == "mock" and SETTINGS.budget.max_requests == 0
    for auth in (None, TrialApproval(205600, True, True, True),
                 replace(APPROVAL, stop_on_exhaustion=False), replace(APPROVAL, free_tokens=205599)):
        with pytest.raises(DataError):
            batch.run("online", auth)
    cfg = b04_config()
    with pytest.raises(DataError, match="B04_PROFILE_MISMATCH"):
        replace(cfg, budget=replace(cfg.budget, max_requests=81)).validate()
    with pytest.raises(DataError, match="B04_PROFILE_MISMATCH"):
        replace(cfg, llm=replace(cfg.llm, max_tokens=513)).validate()
    rows = [{"sample_id": str(i), "scores": {"em": i % 2}, "layer": "lost"} for i in range(20)]
    alt = [dict(r, scores={"em": i % 4 < 2}) for i, r in enumerate(rows)]
    assert set(pair(rows, alt)["counts"].values()) == {5}
    for bad in (rows[:-1], rows[::-1], [rows[0]] * 20):
        with pytest.raises(DataError, match="PAIR_MEMBERSHIP"):
            pair(rows, bad)


@pytest.fixture(scope="module")
def prepared(real_root):
    assert real_root.resolve() == batch_plan.B03_ROOT
    return batch_plan.preflight()


@pytest.fixture
def local(prepared, tmp_path, monkeypatch):
    # Keep frozen inputs and B03 read-only. Only new, synthetic output is redirected.
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(batch, "B03_ROOT", tmp_path)
    monkeypatch.setattr(budget, "B03_ROOT", tmp_path)
    monkeypatch.setattr(batch, "preflight", lambda: prepared)
    monkeypatch.setattr(batch, "BASE", batch.code_stamp()["commit"])
    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(transport, "_pool", pytest.fail)
    return tmp_path / "runs" / B04_RUN


@pytest.mark.real
def test_dry_run_exact_scope(prepared, local, monkeypatch):
    manifest, plans, requests = prepared
    summary = batch.run("dry-run")
    assert not local.exists() and summary["requests"] == 40 and summary["over"] == 0
    assert summary["byte_over"] == 3 and summary["maximum"] == 2025
    assert summary["planned_tokens"] == 102800 and summary["budget"]["max_total_tokens"] == 205600
    assert len(set(requests.values())) == 40 and digest(list(requests.items())) == B04_SCOPE
    with pytest.raises(DataError, match="PREFLIGHT_FAILED"):
        batch.run("online", APPROVAL, digest("other"))
    for plan in plans:
        for j in plan.jobs:
            body = build_request(j.packed.request, b04_config())
            assert digest(body) == requests[j.key]
            user = json.loads(body["messages"][1]["content"])
            assert set(user) == {"question", "evidence"}
            assert j.key.split("/")[1] not in json.dumps(user)
            assert batch_bound(body) <= 2048
    body["messages"][0]["content"] += "!"
    with pytest.raises(DataError, match="B04_FRAME_CHANGED"):
        batch_bound(body)
    with pytest.raises(DataError, match="INVALID_BATCH_SCOPE"):
        batch._open(local, manifest, plans, dict(list(requests.items())[:-1]), APPROVAL, True)


def new_ledger(prepared, local):
    return batch._open(local, *prepared, APPROVAL, True)


@pytest.mark.real
def test_competing_reservations_and_out_of_order_claims(prepared, local):
    m, plans, requests = prepared
    ledger = new_ledger(prepared, local)
    keys = list(requests)
    with pytest.raises(DataError, match="PROTOCOL_ORDER"):
        ledger.reserve(keys[20], requests[keys[20]])
    with pytest.raises(DataError, match="UNAPPROVED_REQUEST"):
        ledger.reserve(keys[0], requests[keys[1]])

    def reserve(k):
        try:
            return ledger.reserve(k, requests[k])
        except DataError as exc:
            assert exc.code == "LOCAL_RATE_LIMIT"
    with ThreadPoolExecutor(16) as pool:
        claims = [c for c in pool.map(reserve, keys[:20]) if c]
    assert len(claims) == 10
    with pytest.raises(DataError, match="UNAUTHORIZED_DISPATCH"):
        ledger.begin_dispatch(claims[1], claims[0].request_digest)
    for c in reversed(claims):
        ledger.begin_dispatch(c, c.request_digest)
        with pytest.raises(DataError, match="UNAUTHORIZED_DISPATCH"):
            ledger.begin_dispatch(c, c.request_digest)
        kwargs = dict(reason="BAD_RESPONSE", usage=Usage(20, 1, 1, 0), http=200, elapsed_ns=1)
        ledger.finish(c, **kwargs)
        with pytest.raises(DataError, match="DUPLICATE_SETTLEMENT"):
            ledger.finish(c, **kwargs)
    assert sum(e["tokens"] for e in ledger.events()) == 220
    assert all(e["dispatched"] and e["attempt"] == 1 for e in ledger.events())
    resumed = batch._open(local, *prepared, APPROVAL, False)
    assert resumed.events() == ledger.events()
    assert resumed.started == ledger.started
    with pytest.raises(DataError, match="CALL_ALREADY_RECORDED"):
        resumed.reserve(claims[0].sample, claims[0].request_digest)
    with pytest.raises(DataError, match="BATCH_EXISTS"):
        new_ledger(prepared, local)


@pytest.mark.real
def test_deadline_and_unknown_claim(prepared, local, monkeypatch):
    ledger = new_ledger(prepared, local)
    first, second = list(ledger.requests.items())[:2]
    claim = ledger.reserve(*first)
    ledger.deadline = time.monotonic()-1
    with pytest.raises(DataError, match="DEADLINE_EXCEEDED"):
        ledger.begin_dispatch(claim, claim.request_digest)
    with pytest.raises(DataError, match="DEADLINE_EXCEEDED"):
        ledger.reserve(*second)
    resumed = batch._open(local, *prepared, APPROVAL, False)
    assert asyncio.run(batch.dispatch(resumed, prepared[1])) == "RECONCILIATION_REQUIRED"
    assert resumed.events()[0]["tokens"] == 2570


def install(monkeypatch, handler):
    monkeypatch.setattr(transport, "_credential", lambda *args: "synthetic-only")
    monkeypatch.setattr(transport, "_pool", lambda *a, **kw: httpx.MockTransport(handler))


def response(answer="synthetic", refs=None):
    content = json.dumps({"answer": answer, "citations": ["S1"] if refs is None else refs})
    return httpx.Response(200, json={
        "model": SETTINGS.llm.model,
        "usage": {"prompt_tokens": 430, "completion_tokens": 22, "total_tokens": 452},
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]})


@pytest.mark.real
def test_order_retries_ledger_and_offline_pairing(prepared, local, monkeypatch):
    manifest, plans, requests = prepared
    expected = list(requests.values())
    seen = Counter()
    active = peak = 0
    done = []

    async def handle(req):
        nonlocal active, peak
        i = expected.index(digest(json.loads(req.content)))
        if i >= 20:
            assert set(range(20)) <= set(done)
        seen[i] += 1
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(.09 if i == 0 else .01)
        active -= 1
        if i == 1 and seen[i] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
        done.append(i)
        if i == 5:
            return response("noanswer", [])
        if i == 25:
            return response("other", ["S1", "S1", "S900", "S900"])
        return response()

    install(monkeypatch, handle)
    assert not local.exists()
    result = batch.run("online", APPROVAL, digest(manifest))
    assert result["complete"] and result["new_dispatches"] == 41
    assert len(done) == 40 and done[0] != 0 and 1 < peak <= 10
    assert len(seen) == 40 and seen[1] == 2
    assert sum(v["tokens"] for v in result["protocols"].values()) == 40*452
    assert result["protocols"]["Distractor"]["retries"] == 1
    assert result["protocols"]["Pooled"]["failed"] == 1
    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(batch, "chat_session", pytest.fail)
    assert batch.run("resume", APPROVAL, digest(manifest))["new_dispatches"] == 0
    score = batch.run("score")
    replay = batch.run("replay")
    assert score["seal"] == replay["seal"] and score["official"] == replay["official"]
    assert sum(score["paired"].values()) == 20
    for p in plans:
        out = local / p.protocol / "output"
        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_bytes().splitlines()]
        assert [r["sample_id"] for r in rows] == [r["sample_id"] for r in p.rankings]
        metrics = read_json(local / "evaluation" / p.protocol / "metrics.json")
        assert len(metrics["official"]) == 12 and metrics["n"] == sum(metrics["primary"].values()) == 20
        assert metrics["citations"]["invalid"] == (p.protocol == "Pooled")
        assert sum(v["n"] for v in metrics["layers"].values()) == 20
        assert metrics["retrieval"]["at"]["10"]["complete"] == (.9 if p.protocol == "Distractor" else .85)
    (local / "Pooled/output/predictions.jsonl").write_bytes(b"")
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        batch.run("replay")
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        batch.run("resume", APPROVAL, digest(manifest))


@pytest.mark.real
@pytest.mark.parametrize("code", ["quota", "auth", "missing_usage"])
def test_stop_is_global_and_persistent(prepared, local, monkeypatch, code):
    calls = []
    async def blocked(req):
        calls.append(1)
        if code == "quota":
            return httpx.Response(403, json={"code": "AllocationQuota.FreeTierOnly"})
        if code == "auth":
            return httpx.Response(401, json={})
        return httpx.Response(200, json={"model": SETTINGS.llm.model})
    install(monkeypatch, blocked)
    args = (APPROVAL, digest(prepared[0]))
    report = batch.run("online", *args)
    assert not report["complete"] and 1 <= len(calls) <= 10
    assert report["protocols"]["Pooled"]["requests"] == 0
    assert report["protocols"]["Distractor"]["held_tokens"] >= 2570
    assert batch.run("resume", *args)["new_dispatches"] == 0
    scored = batch.run("score")
    assert not scored["complete"] and scored["paired"]["miss/miss"] == 20
    assert scored["seal"] == batch.run("replay")["seal"]
    local.rename(local.with_name("moved"))
    with pytest.raises(DataError, match="BATCH_EXISTS"):
        batch.run("online", *args)


@pytest.mark.real
def test_all_80_claims_and_restart_with_partial_success(prepared, local, monkeypatch):
    ledger = new_ledger(prepared, local)
    jobs = list(ledger.requests.items())
    calls = Counter()
    synthetic = {"mode": "online", "answer": "synthetic", "citations": ["S1"]}
    for key, fingerprint in jobs[:2]:
        claim = ledger.reserve(key, fingerprint)
        ledger.begin_dispatch(claim, fingerprint)
        assert ledger.finish(claim, reason="RATE_LIMIT", usage=Usage(0, 0, 0, 0),
                             retry_delay=0, http=429, elapsed_ns=1)
        if key == jobs[0][0]:
            retry = ledger.reserve(key, fingerprint)
            ledger.begin_dispatch(retry, fingerprint)
            ledger.finish(retry, reason="OK", usage=Usage(430, 0, 22, 0),
                          prediction=synthetic, http=200, elapsed_ns=1)

    async def handler(req):
        fp = digest(json.loads(req.content))
        calls[fp] += 1
        if fp != jobs[1][1] and calls[fp] == 1:
            return httpx.Response(503, headers={"Retry-After": "0"}, json={
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
        return response()

    install(monkeypatch, handler)
    summary = batch.run("resume", APPROVAL, digest(prepared[0]))
    assert summary["complete"] and summary["new_dispatches"] == 77
    assert not calls[jobs[0][1]] and calls[jobs[1][1]] == 1
    assert sum(m["reserved_tokens"] for m in summary["protocols"].values()) == 205600
    assert sum(m["retries"] for m in summary["protocols"].values()) == 40
    events = ledger.events()
    assert len(events) == 80 and sum(e["tokens"] for e in events) == 40*452
    assert all(e["attempt"] == 1 or e["state"] == "success" for e in events)
    assert batch.run("resume", APPROVAL, digest(prepared[0]))["new_dispatches"] == 0


@pytest.mark.real
def test_stop_between_reservation_and_http(prepared, local, monkeypatch):
    ledger = new_ledger(prepared, local)
    stop = asyncio.Event()
    install(monkeypatch, pytest.fail)
    original = ledger.begin_dispatch

    def interrupt(claim, fingerprint):
        original(claim, fingerprint)
        stop.set()

    monkeypatch.setattr(ledger, "begin_dispatch", interrupt)
    async def scenario():
        job = prepared[1][0].jobs[0]
        async with transport.chat_session(ledger.config, ledger=ledger, stop=stop) as send:
            adapter = batch.QwenAdapter(ledger, job.key, job.scope, live=send)
            with pytest.raises(DataError, match="DISPATCH_STOPPED"):
                await adapter.agenerate(job.packed.request, checkpoint=True, stop=stop)

    asyncio.run(scenario())
    event, = ledger.events()
    assert event["dispatched"] == 0 and event["tokens"] == 0 and not event["http_start_ns"]
