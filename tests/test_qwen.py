"""Synthetic A08 generation and per-run B02 budget. No provider, data or real credentials."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import httpx
import pytest

from deeprag.config import SETTINGS, Budget
from deeprag.data.contracts import DataError, canonical, digest
from deeprag.generation import qwen, transport
from deeprag.generation.budget import CallLedger, Usage, charge, upper_bound, usage_of
from deeprag.generation.qwen import QwenAdapter, build_request
from deeprag.generation.offline import QuestionInput, generate, pack
from deeprag.generation.transport import NotSent, Reply
from deeprag.retrieval.chunks import windows

CFG = replace(SETTINGS, budget=Budget(2, 5140, .007))
MANIFEST = digest({"run": "simulation", "source": "synthetic-v1"})
SCOPE = digest({"index": "first", "variant": "original"})
ITEM = QuestionInput("not-on-wire", "Which toy?")
PACKED = pack(ITEM, list(windows("Shop", ("Bear.", "Unseen" * 500))))
REQUEST = PACKED.request
GOOD = '{"answer":"Bear","citations":["S1"]}'
USAGE = {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
         "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 0},
         "completion_tokens_details": {"reasoning_tokens": 23}}
ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_tokens_details": {}}


def response(text=GOOD, finish="stop", usage=USAGE, model=CFG.llm.model):
    message = {"content": text, "role": "assistant", "reasoning_content": "private-thought"}
    return Reply(200, canonical({"choices": [{"message": message, "finish_reason": finish}],
                                 "model": model, "usage": usage}))


@pytest.fixture
def ledger(tmp_path):
    return CallLedger(tmp_path, CFG, MANIFEST, create=True)


def adapter(ledger, send, *, key=ITEM.sample_id, scope=SCOPE):
    return QwenAdapter(ledger, key, scope, simulate=send)


def test_projection_cost_and_recovery(ledger, tmp_path):
    calls = []

    def inspect(payload):
        calls.append(payload)
        data = json.loads(payload)
        assert set(data) == {"model", "enable_thinking", "messages", "stream",
                             "max_completion_tokens", "response_format"}
        assert data["model"] == "qwen3.8-flash" and data["enable_thinking"] is False
        assert data["max_completion_tokens"] == 512 and not data["stream"]
        assert "thinking_budget" not in data
        assert data["response_format"]["type"] == "json_schema"
        schema = data["response_format"]["json_schema"]
        assert schema["strict"] and not schema["schema"]["additionalProperties"]
        assert schema["schema"]["required"] == ["answer", "citations"]
        assert [x["role"] for x in data["messages"]] == ["system", "user"]
        assert json.loads(data["messages"][1]["content"]) == {
            "question": ITEM.question, "evidence": "[Shop]\n[S1] Bear.\n"}
        for field in (b"not-on-wire", b"Unseen", b"supporting_facts", b"sample_id", b"chunk_id",
                      b"document_id", b"reasoning_content", b"API_KEY"):
            assert field not in payload
        return response()

    prediction, result = generate(ITEM, PACKED, adapter(ledger, inspect))
    assert prediction.mode == "simulation" and prediction.answer == "Bear"
    assert prediction.citations == ["S1"] and PACKED.mapping["S1"]["sent_id"] == 0
    assert result.text == GOOD and result.tokens == 130 and result.calls == 0
    row, = ledger.events()
    assert (row["state"], row["http"], row["tokens"]) == ("success", 200, 130)
    assert row["elapsed_ns"] >= 0 and row["amount"] == 1330000
    assert json.loads(row["usage"])["reasoning"] == 23
    for restricted in (b"private-thought", b"not-on-wire", b"Bear", b"Which toy"):
        assert restricted not in ledger.path.read_bytes()
    restored = CallLedger(tmp_path, CFG, MANIFEST)
    with pytest.raises(DataError, match="CALL_ALREADY_RECORDED"):
        adapter(restored, inspect).generate(REQUEST)
    assert len(calls) == 1 and restored.events() == [row]
    with pytest.raises(DataError, match="RUN_EXISTS"):
        CallLedger(tmp_path, CFG, MANIFEST, create=True)


def test_verified_host_path_and_no_redirect(ledger):
    events = []

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == ("https://cn-beijing.maas.qianwenaiapi.com"
                                    "/compatible-mode/v1/chat/completions")
        assert "authorization" not in request.headers
        assert request.content == canonical(build_request(REQUEST, CFG))
        events.append("posted")
        return httpx.Response(307, headers={"location": "https://invalid.invalid/"})

    async def check():
        async with transport.chat_session(CFG, mock=httpx.MockTransport(handle)) as send:
            with pytest.raises(DataError, match="REDIRECT_DENIED"):
                await adapter(ledger, send).agenerate(REQUEST)

    asyncio.run(check())
    for field in ({"base_url": "https://cn-beijing.maas.qianwenaiapi.com:8080/compatible-mode/v1"},
                  {"provider": "other"}, {"model": "other"}):
        with pytest.raises(DataError, match="UNTRUSTED"):
            build_request(REQUEST, replace(CFG, llm=replace(CFG.llm, **field)))
    assert events == ["posted"]


@pytest.mark.parametrize("change", [
    {"context": ""}, {"allowed": ("S1", "S2")}, {"allowed": ("S0",)}, {"context": "X" * 1201},
    {"question": {"answer": "gold"}}, {"schema": "unsafe"}, {"question": ""},
])
def test_unsafe_inputs_never_reserved(ledger, change):
    with pytest.raises(DataError):
        adapter(ledger, pytest.fail).generate(replace(REQUEST, **change))
    assert ledger.events() == []


@pytest.mark.parametrize("text,finish,error", [
    ("not json", "stop", "BAD_RESPONSE"),
    ('{"answer":NaN,"citations":[]}', "stop", "BAD_RESPONSE"),
    (r'{"answer":"\ud800","citations":[]}', "stop", "BAD_RESPONSE"),
    ('{"answer":"X","answer":"Y","citations":[]}', "stop", "BAD_RESPONSE"),
    ('{"answer":"X","citations":[],"gold":1}', "stop", "BAD_RESPONSE"),
    ('{"answer":"X"}', "stop", "MISSING_CITATIONS"),
    ('{"citations":[]}', "stop", "MISSING_ANSWER"),
    ('{"answer":"X","citations":"S1"}', "stop", "BAD_CITATIONS"),
    ('{"answer":"X","citations":["S1","S2"]}', "stop", "UNKNOWN_CITATION"),
    ('{"answer":"X","citations":[true]}', "stop", "UNKNOWN_CITATION"),
    (GOOD, "length", "TRUNCATED"), (GOOD, "content_filter", "REFUSAL"),
])
def test_invalid_outputs_billed_once(ledger, text, finish, error):
    pred, result = generate(ITEM, PACKED, adapter(ledger, lambda b: response(text, finish)))
    assert pred.error == error
    if error in ("UNKNOWN_CITATION", "MISSING_CITATIONS", "BAD_CITATIONS"):
        assert pred.answer == "X" and pred.citations is None
    if finish != "stop":
        assert result.text == "" and pred.answer is None
    event, = ledger.events()
    assert event["reason"] == error and event["state"] == "failed" and event["amount"] == 1330000


@pytest.mark.parametrize("status,reason", [
    (401, "AUTH_FAILED"), (403, "FORBIDDEN"), (429, "RATE_LIMIT"),
    (500, "SERVER_ERROR"), (503, "UNAVAILABLE"),
])
def test_http_without_usage_remains_pending(ledger, status, reason):
    with pytest.raises(DataError, match=reason):
        adapter(ledger, lambda b: Reply(status, b"private-diagnostic")).generate(REQUEST)
    event, = ledger.events()
    assert event["http"] == status and event["reason"] == reason and event["state"] == "pending"
    assert (event["tokens"], event["amount"]) == upper_bound(CFG.llm)
    assert b"private-diagnostic" not in ledger.path.read_bytes()


@pytest.mark.parametrize("outcome,reason", [
    (TimeoutError("sensitive"), "TIMEOUT"), (ConnectionResetError("sensitive"), "TRANSPORT_UNKNOWN"),
    (response(usage=None), "INVALID_USAGE"), (Reply(200, b""), "INVALID_RESPONSE"),
    (response(model="different"), "RESPONSE_MODEL_MISMATCH"),
    (response(usage={**USAGE, "total_tokens": 125}), "INVALID_USAGE"),
    (response(usage={**USAGE, "completion_tokens": 4097, "total_tokens": 4197}), "USAGE_OVER_LIMIT"),
])
def test_unknown_blocks_restart_and_new_dispatch(tmp_path, ledger, outcome, reason):
    def send(body):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with pytest.raises(DataError, match=reason):
        adapter(ledger, send).generate(REQUEST)
    resumed = CallLedger(tmp_path, CFG, MANIFEST)
    row, = resumed.events()
    assert row["state"] == "pending" and row["amount"] >= upper_bound(CFG.llm)[1]
    assert b"sensitive" not in ledger.path.read_bytes()
    with pytest.raises(DataError, match="ALREADY"):
        adapter(resumed, pytest.fail).generate(REQUEST)
    with pytest.raises(DataError, match="RECONCILIATION"):
        adapter(resumed, pytest.fail, key="second").generate(REQUEST)


def test_empty_content_with_usage_is_charged(ledger):
    with pytest.raises(DataError, match="INVALID_CONTENT"):
        adapter(ledger, lambda b: response("")).generate(REQUEST)
    assert ledger.events()[0]["amount"] == 1330000


def test_rate_limited_then_success_same_body(ledger):
    seen = []

    def send(body):
        seen.append(body)
        return Reply(429, canonical({"usage": ZERO}), "0") if len(seen) == 1 else response()

    assert adapter(ledger, send).generate(REQUEST).text == GOOD
    assert len(seen) == 2 and seen[0] == seen[1]
    first, last = ledger.events()
    assert (first["state"], first["amount"], first["reason"]) == ("retry", 0, "RATE_LIMIT")
    assert last["attempt"] == 2 and last["state"] == "success"


def test_connect_retry_exhaustion(ledger, monkeypatch):
    monkeypatch.setattr(qwen.random, "uniform", lambda a, b: 0.0)

    def fail(body):
        raise NotSent

    with pytest.raises(DataError, match="CONNECT_FAILED"):
        adapter(ledger, fail).generate(REQUEST)
    assert [x["state"] for x in ledger.events()] == ["retry", "failed"]
    with pytest.raises(DataError, match="ALREADY"):
        adapter(ledger, pytest.fail).generate(REQUEST)


@pytest.mark.parametrize("budget", [
    Budget(0, 5140, 1), Budget(2, 0, 1), Budget(2, 2569, 1), Budget(2, 2570, .0030477999),
    Budget(2, 2570, 0),
])
def test_no_dispatch_without_full_reservation(tmp_path, budget):
    ledger = CallLedger(tmp_path, replace(CFG, budget=budget), MANIFEST, create=True)
    with pytest.raises(DataError, match="BUDGET_EXHAUSTED"):
        adapter(ledger, pytest.fail).generate(REQUEST)
    assert not ledger.events()


def test_retry_checks_budget_again(tmp_path):
    config = replace(CFG, budget=Budget(1, 2570, .0030478))
    ledger = CallLedger(tmp_path, config, MANIFEST, create=True)
    with pytest.raises(DataError, match="BUDGET_EXHAUSTED"):
        adapter(ledger, lambda b: Reply(503, canonical({"usage": ZERO}), "0")).generate(REQUEST)
    assert len(ledger.events()) == 1


def test_interrupted_retry_and_input_isolation(tmp_path, ledger, monkeypatch):
    async def interrupt(delay):
        raise KeyboardInterrupt

    monkeypatch.setattr(qwen.asyncio, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        adapter(ledger, lambda b: Reply(429, canonical({"usage": ZERO}), "0")).generate(REQUEST)
    with pytest.raises(DataError, match="CALL_RUN_MISMATCH"):
        CallLedger(tmp_path, CFG, digest("other-index"))
    changed = replace(CFG, llm=replace(CFG.llm, max_tokens=256))
    with pytest.raises(DataError, match="CALL_RUN_MISMATCH"):
        CallLedger(tmp_path, changed, MANIFEST)
    restored = CallLedger(tmp_path, CFG, MANIFEST)
    with pytest.raises(DataError, match="CALL_INPUT_CHANGED"):
        adapter(restored, pytest.fail, scope=digest("masked")).generate(REQUEST)
    with pytest.raises(DataError, match="CALL_INPUT_CHANGED"):
        adapter(restored, pytest.fail).generate(replace(REQUEST, question="new"))
    with monkeypatch.context() as patch:
        patch.setattr(qwen, "INSTRUCTIONS", "changed")
        with pytest.raises(DataError, match="CALL_INPUT_CHANGED"):
            adapter(restored, pytest.fail).generate(REQUEST)
    adapter(restored, lambda b: response()).generate(REQUEST)
    assert [x["attempt"] for x in restored.events()] == [1, 2]


def test_parallel_claims_restart_and_single_settlement(tmp_path):
    config = replace(CFG, llm=replace(CFG.llm, concurrency=2), budget=Budget(2, 5140, .004))
    ledger = CallLedger(tmp_path, config, MANIFEST, create=True)
    start = threading.Barrier(2)

    def reserve(key):
        start.wait()
        try:
            return ledger.reserve(key, SCOPE)
        except DataError as error:
            assert error.code == "BUDGET_EXHAUSTED"

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(reserve, ["x", "y"]))
    claim, = [x for x in claims if x]
    resumed = CallLedger(tmp_path, config, MANIFEST)
    assert resumed.events()[0]["state"] == "reserved"
    with pytest.raises(DataError, match="ALREADY"):
        resumed.reserve("xy"[claims.index(claim)], SCOPE)
    ledger.finish(claim, reason="OK", http=200, elapsed_ns=1, usage=usage_of(USAGE))
    with pytest.raises(DataError, match="DUPLICATE_SETTLEMENT"):
        resumed.finish(claim, reason="OK", http=200, elapsed_ns=1, usage=usage_of(ZERO))
    assert resumed.events()[0]["amount"] == 1330000


@pytest.mark.parametrize("limits", [{"rpm": 1}, {"tpm": 2570}, {"concurrency": 1}])
def test_local_rate_and_concurrency(tmp_path, limits):
    cfg = replace(CFG, llm=replace(CFG.llm, **limits))
    ledger = CallLedger(tmp_path, cfg, MANIFEST, create=True)
    claim = ledger.reserve("x", SCOPE)
    if "concurrency" not in limits:
        ledger.finish(claim, reason="OK", http=200, elapsed_ns=1, usage=usage_of(USAGE))
    with pytest.raises(DataError, match="LOCAL_RATE_LIMIT"):
        ledger.reserve("y", SCOPE)


def test_cache_partition_output_includes_reasoning_and_price_bounds():
    usage = usage_of(USAGE)
    assert usage == Usage(60, 40, 30, 23)
    assert charge(CFG.llm, usage) == 1330000
    assert charge(CFG.llm, Usage(800, 0, 100, 0)) == 9100000
    assert upper_bound(CFG.llm) == (2570, 30478000)
    for fields in [{"prompt_tokens": -1}, {"cached_tokens": 20}, {"completion_tokens": True},
                   {"prompt_tokens_details": {"cache_write_tokens": 101}},
                   {"completion_tokens_details": {"reasoning_tokens": 31}}]:
        with pytest.raises(DataError, match="INVALID_USAGE"):
            usage_of({**USAGE, **fields})


def test_no_cross_run_settlement(tmp_path, ledger):
    second = tmp_path / "another"
    second.mkdir()
    other = CallLedger(second, CFG, MANIFEST, create=True)
    claim = ledger.reserve("same", SCOPE)
    other.reserve("same", SCOPE)
    with pytest.raises(DataError, match="CALL_RUN_MISMATCH"):
        other.finish(claim, reason="OK", http=200, elapsed_ns=1, usage=usage_of(USAGE))
    assert other.events()[0]["state"] == "reserved"
