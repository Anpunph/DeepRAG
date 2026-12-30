import asyncio
from dataclasses import replace

import httpx
import pytest

from deeprag.data.contracts import DataError
from deeprag.multihop import Budget, ledger, profile, scope_for
from deeprag.multihop.experiment import experiment, live_profile, preflight
from deeprag.retrieval.dense import DenseIndex
from test_multihop import Fake, example, gold


@pytest.fixture(autouse=True)
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "REGISTRY", tmp_path / "registry")


def inputs(split, protocol, comparison):
    t, r = example(protocol=protocol)
    s = scope_for(split, protocol, t.item.sample_id, r.index.chunks)
    p = replace(profile(), version="p306-mock-v1")
    index = DenseIndex(s.identity, r.index.chunks, r.index.vectors, p.space)
    return ("trial", [(replace(t, scope=s, index=index.version), replace(r, index=index))],
            [t.item.sample_id], comparison, Budget.synthetic(3))


@pytest.mark.parametrize("split,protocol,comparison", [
    ("Smoke", "Distractor", "natural"),
    ("Development", "Distractor", "equal"),
    ("Development", "Pooled", "natural"),
])
def test_pairs(split, protocol, comparison, real_root, monkeypatch):
    from deeprag.multihop import retrieval

    workers = []
    channel = retrieval.Channel

    def open_worker(config):
        workers.append(channel(config))
        return workers[-1]

    monkeypatch.setattr(retrieval, "Channel", open_worker)
    args = inputs(split, protocol, comparison)
    fake = Fake()
    data = asyncio.run(experiment(*args, mock=fake.transport))
    rows = data.data["samples"]
    assert not [r["error"] for r in rows if r["error"]]
    assert rows[0]["result"]["completed"] == 1
    assert rows[1]["result"]["completed"] == 2
    assert rows[1]["result"]["traces"][0]["depth"] == (25 if comparison == "equal" else 50)
    if len(rows) == 3:
        assert rows[2]["result"]["plan"] == rows[1]["result"]["plan"]
        assert rows[2]["result"]["decisions"][0]["source"] == "raw"
    tasks = [d["response_format"]["json_schema"]["name"] for path, d in fake.requests
             if path == "completions"]
    assert tasks.count("answer_citations") == 2 and tasks.count("plan_v2") == 1
    fake.requests.clear()
    assert asyncio.run(experiment(*args, mock=fake.transport)) == data
    assert not fake.requests
    assert len(workers) == 1 and workers[0].process.poll() is not None
    from deeprag.evaluation.multihop import evaluate
    report = evaluate(data, [gold("bridge")], real_root / "upstream/hotpot")
    assert report["paired"]["n"] == 1
    assert len(report["arms"]["e4_" + comparison]["official"]["metrics"]) == 12
    if len(rows) == 3:
        assert report["arms"]["e5_raw"]["official"] is None


def test_gates():
    args = inputs("Smoke", "Pooled", "natural")
    with pytest.raises(DataError, match="ONLINE_NOT_AUTHORIZED"):
        asyncio.run(experiment(*args, deployment=live_profile("fixture-a", "fixture-b")))
    with pytest.raises(DataError, match="MOCK_REQUIRED"):
        asyncio.run(experiment(*args))
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        preflight(*args[:2], [], *args[3:])
    fake = Fake(fail=lambda *_: httpx.Response(500, json={}))
    with pytest.raises(DataError, match="UNKNOWN_USAGE"):
        asyncio.run(experiment(*args, mock=fake.transport))
    with pytest.raises(DataError, match="FROZEN"):
        asyncio.run(experiment(*args, mock=fake.transport))
    assert len(fake.requests) == 1


def test_failed_arm_preserves_denominator(real_root):
    from deeprag.evaluation.multihop import evaluate
    from deeprag.multihop import Bundle

    args = inputs("Smoke", "Pooled", "natural")
    fake = Fake(fail=lambda path, data, n: httpx.Response(
        200, json={"model": data["model"], "usage": {"total_tokens": 4}, "data": []})
        if n == 1 else None)
    data = asyncio.run(experiment(*args, mock=fake.transport))
    scorer = real_root / "upstream/hotpot"
    report = evaluate(data, [gold("bridge")], scorer)
    assert report["arms"]["e4_natural"]["technical_failures"] == 1
    assert report["arms"]["e4_natural"]["official"]["metrics"]["joint_f1"] == 0
    assert report["paired"]["n"] == 1
    broken = Bundle.seal(dict(data.data, samples=data.data["samples"][1:]))
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        evaluate(broken, [gold("bridge")], scorer)


def test_service_projection(monkeypatch):
    from deeprag.config import SETTINGS
    from deeprag.multihop import experiment as module
    from deeprag.multihop.profile import PATHS

    monkeypatch.setattr(module, "_key", lambda s: "fixture-" + s)
    seen = []

    def handle(request):
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={})

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            gateway = module._ExperimentGateway(None, client, None)
            for service, path in PATHS.items():
                url = getattr(SETTINGS, service).base_url + path
                request = httpx.Request("POST", url, json={})
                await gateway._send(request, service)
                assert "authorization" not in request.headers
            with pytest.raises(DataError, match="UNTRUSTED_SERVICE"):
                await gateway._send(request, "llm")

    asyncio.run(exercise())
    assert seen == ["Bearer fixture-" + s for s in PATHS]


@pytest.mark.parametrize("status, body, http_reason, cause, exception", [
    (None, None, None, "TRANSPORT", "ReadTimeout"),
    (503, b"private-detail", "UNAVAILABLE", "RESPONSE_BODY", "JSONDecodeError"),
    (400, b'{"error":{"message":"private-detail"}}', "HTTP_ERROR", "INVALID_USAGE", "DataError"),
    (200, b'{"usage":{}}', None, "INVALID_USAGE", "DataError"),
    (200, b'{"usage":{"prompt_tokens":5000,"completion_tokens":1,"total_tokens":5001}}',
     None, "USAGE_LIMIT", "DataError"),
])
def test_plan_unknown_diagnostics(status, body, http_reason, cause, exception):
    from deeprag.multihop.experiment import _ExperimentGateway
    from test_multihop import approve

    def fail(*args):
        if status is None:
            raise httpx.ReadTimeout("private-detail")
        return httpx.Response(status, content=body)

    pair = example(arm="e5_natural")
    journal = ledger.Journal(approve(pair), pair[0])
    journal.recover()
    root = "a" * 64
    journal.begin("plan", root)
    fake = Fake(fail=fail)
    gateway = _ExperimentGateway(journal, None, fake.transport)
    with pytest.raises(DataError, match="UNKNOWN_USAGE"):
        asyncio.run(gateway.plan(root))
    with pytest.raises(DataError, match="FROZEN"):
        asyncio.run(gateway.plan(root))
    row, = journal.records()
    assert row["state"] == "unknown" and row["cost"] == row["reserved"]
    assert (row["http"], row["http_reason"]) == (status, http_reason)
    assert (row["cause"], row["exception"]) == (cause, exception)
    assert "private-detail" not in repr(row) and len(fake.requests) == 1


def compact_plan(question, kind, subjects, first, second, relation="none"):
    from deeprag.multihop.experiment import _ExperimentGateway
    from test_planning import envelope

    def reply(path, body, n):
        assert body["response_format"]["json_schema"]["name"] == "plan_v2"
        assert path == "completions" and n == 1
        return envelope(dict(kind=kind, subjects=subjects, relation=relation,
                             first=dict(raw=first[0], rewrite=first[1]),
                             second=dict(raw=second[0], rewrite=second[1])))

    trial, resources = example(arm="e5_natural")
    trial = replace(trial, item=replace(trial.item, question=question))
    batch = ledger.Batch.approve("compact", [(trial, resources.index)], Budget.synthetic(1))
    journal = ledger.Journal(batch, trial)
    journal.recover()
    root = "b" * 64
    journal.begin("plan", root)
    gateway = _ExperimentGateway(journal, None, Fake(fail=reply).transport)
    return asyncio.run(gateway.plan(root))


def test_compact_bridge():
    from deeprag.query import QueryContext, next_query

    plan = compact_plan("What is the birthplace of the author of Glass Harbor?", "bridge",
                        ["Glass Harbor"], ["Who is the author of Glass Harbor?", "Glass Harbor's author"],
                        ["Where was {bridge} born?", "{bridge} birthplace"], "author")
    assert plan.valid and plan.steps[1].depends_on == (1,)
    assert next_query(1, None, QueryContext(plan, "local", "e5_natural")).source == "rewrite"


def test_compact_bridge_direction():
    plan = compact_plan("Where was the person who defeated Rowan born?", "bridge", ["Rowan"],
                        ["Who did Rowan defeat?", "Rowan defeated whom?"],
                        ["Where was {bridge} born?", "{bridge} birthplace"], "defeated")
    assert not plan.valid and not next(c for c in plan.steps[0].raw_checks if c.rule == "BRIDGE_ROLE").passed


def test_compact_age():
    plan = compact_plan("Which athlete is younger, Ava or Lee?", "comparison", ["Ava", "Lee"],
                        ["What is athlete Ava's birth date?", "athlete Ava date of birth"],
                        ["What is athlete Lee's birth date?", "athlete Lee date of birth"])
    assert plan.valid and not plan.steps[1].depends_on


@pytest.mark.parametrize("drift", ["not over 40 km before 2011", "over 40 km before 2010",
                                    "not over 40 km after 2010", "not over 41 km before 2010"])
def test_compact_protected_constraints(drift):
    plan = compact_plan("Were Alpha and Beta not over 40 km before 2010?", "comparison",
                        ["Alpha", "Beta"], ["Was Alpha not over 40 km before 2010?", "Alpha " + drift],
                        ["Was Beta not over 40 km before 2010?", "Beta not over 40 km before 2010"])
    assert not plan.valid and all(c.passed for c in plan.steps[0].raw_checks)


def test_compact_simple_duplicate():
    question = "Did River Vale exceed 40 km before 2005?"
    plan = compact_plan(question, "simple", [], [question, question],
                        [question, question.rstrip("?")])
    assert not plan.valid
    assert any(c.rule == "DUPLICATE_QUERY" and not c.passed for c in plan.steps[1].rewrite_checks)


@pytest.mark.parametrize("comparison, raw, rewrite, valid", [
    ("athlete is older", "When was {} born?", "{} birth date", True),
    ("company formed first", "When was {} formed?", "{} formation year", True),
    ("athlete is older", "When was {} born?", "{} younger athlete birth date", False),
])
def test_compact_comparison_lookup(comparison, raw, rewrite, valid):
    def queries(name):
        return raw.format(name), rewrite.format(name)

    plan = compact_plan(f"Which {comparison}, Dara or Nell?", "comparison", ["Dara", "Nell"],
                        queries("Dara"), queries("Nell"))
    assert plan.valid is valid


def test_keyword_search_does_not_authorize_unverified_bridge():
    from deeprag.query import QueryContext, next_query, make_window
    from deeprag.query.bridge import resolve
    from deeprag.retrieval.chunks import windows

    plan = compact_plan("Where was the mentor of Alice born?", "bridge", ["Alice"],
                        ["Who was the mentor of Alice?", "Alice mentor"],
                        ["Where was {bridge} born?", "{bridge} birthplace"], "mentor")
    ctx = QueryContext(plan, "local", "e5_natural")
    assert plan.valid and next_query(1, None, ctx).query == "Alice mentor"
    window = make_window(ctx, windows("Notes", ("Alice met Morgan.",)))
    data = dict(status="found", candidates=[dict(entity="Morgan", relation="mentor", refs=["S1"])])
    result = resolve(plan, window, plan.receipt, data)
    assert not result.entity and result.reason == "UNSUPPORTED_ENTITY"


def test_compact_keywords_keep_comparison_property():
    plan = compact_plan("Are Far Shore and Cloud Walk both adventure films?", "comparison",
                        ["Far Shore", "Cloud Walk"],
                        ["Is Far Shore an adventure movie?", "adventure genre Far Shore"],
                        ["Is Cloud Walk an adventure film?", "Cloud Walk genre adventure"])
    assert all(c.passed for step in plan.steps for c in step.rewrite_checks)


@pytest.mark.parametrize("dimension", ["requests", "tokens", "pairs", "nominal"])
def test_shared_live_budget_and_resume(dimension):
    from dataclasses import asdict
    from deeprag.multihop.experiment import _LiveClient

    budget = Budget.synthetic(3)
    service = "reranker" if dimension == "pairs" else "llm"
    cap = ledger.Cap(1, 20, 5 if service == "reranker" else 0, 0 if service == "reranker" else 10)
    budget = replace(budget, total=replace(budget.total, **{dimension: getattr(cap, dimension)}))
    rows = [dict(trial=i, arm="e5_natural", service=service, reserved=asdict(cap)) for i in range(2)]

    async def exercise():
        async with _LiveClient(budget, 1) as client:
            result = await asyncio.gather(*(client.admit(r, cap) for r in rows), return_exceptions=True)
            assert isinstance(result[0], list) and result[1].code == "BUDGET_" + dimension.upper()
            actual = asdict(replace(cap, tokens=12, nominal=cap.nominal // 2))
            client.account(rows[0], actual, asdict(cap))
            assert client.remaining["total"]["tokens"] == budget.total.tokens - 12
        async with _LiveClient(budget, 1) as resumed:
            resumed.restore(dict(rows[0], state="settled", cost=actual))
            assert client.remaining == resumed.remaining
            with pytest.raises(DataError, match="BUDGET_" + dimension.upper()):
                await resumed.admit(rows[1], cap)

    asyncio.run(exercise())


def test_comparison_attribute_drift_uses_shared_raw():
    from deeprag.query import QueryContext, next_query

    plan = compact_plan("Which city has more people, Pine or Bay?", "comparison", ["Pine", "Bay"],
                        ["What is Pine's population?", "Pine population"],
                        ["What is Bay's population?", "Bay area"])
    ctx = QueryContext(plan, "scope", "e5_natural")
    first = next_query(1, None, ctx)
    second = next_query(2, None, replace(ctx, visited=(first.query,)))
    assert not plan.valid and first.source == second.source == "raw"
    assert second.query == "What is Bay's population?"


def test_resume_across_sample_journals(monkeypatch):
    from deeprag.multihop.experiment import _ExperimentGateway, _LiveClient

    budget = Budget.synthetic(2)
    budget = replace(budget, services={**budget.services, "llm": replace(budget.services["llm"], requests=1)})
    fake = Fake()

    async def send(self, request, service):
        return fake.handle(request)

    monkeypatch.setattr(_ExperimentGateway, "_send", send)

    def journal(name):
        trial, resources = example(name=name)
        batch = ledger.Batch.approve(name, [(trial, resources.index)], budget)
        j = ledger.Journal(batch, trial)
        j.recover()
        j.begin("plan", "root")
        return j

    async def exercise():
        async with _LiveClient(budget, 1) as client:
            await _ExperimentGateway(journal("first"), client, None).plan("root")
        async with _LiveClient(budget, 1) as resumed:
            for row in journal("first").records():
                resumed.restore(row)
            assert resumed.remaining == client.remaining
            with pytest.raises(DataError, match="BUDGET_REQUESTS"):
                await _ExperimentGateway(journal("second"), resumed, None).plan("root")
        assert len(fake.requests) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("mode,depth", [("natural", 50), ("equal", 25)])
def test_e5_v2_fallback_pair(mode, depth, real_root):
    from deeprag.evaluation.multihop import evaluate
    from test_planning import envelope

    def missing(path, body, n):
        if path == "completions" and body["response_format"]["json_schema"]["name"] == "bridge_v1":
            return envelope({"status": "missing", "candidates": []})

    arm = "e5_v2_" + mode
    args = inputs("Development", "Pooled", arm)
    fake = Fake(fail=missing)
    batch = asyncio.run(experiment(*args, mock=fake.transport))
    base, variant = batch.data["samples"]
    assert not base["error"] and not variant["error"]
    assert base["trial"]["arm"] == "e5_" + mode and variant["trial"]["arm"] == arm
    assert args[-1].arms[arm] == args[-1].arms["e5_" + mode]
    old, new = base["result"], variant["result"]
    assert old["completed"] == new["completed"] == 2
    assert [h["depth"] for h in new["traces"]] == [depth, depth]
    assert [h["query"] for h in old["traces"]] == [h["query"] for h in new["traces"]]
    assert new["traces"][1]["query"] == variant["trial"]["item"]["question"]
    assert new["decisions"][1]["source"] == "original"
    assert new["ranking"]["order"] == [k for k, _ in new["traces"][1]["reranked"]]
    assert old["ranking"]["order"] != new["ranking"]["order"]
    assert [p for p, _ in fake.requests].count("rerank") == 4
    assert [p for p, _ in fake.requests].count("embeddings") == 4
    assert [p for p, _ in fake.requests].count("completions") == 6
    report = evaluate(batch, [gold("bridge")], real_root / "upstream/hotpot")
    assert report["paired"]["n"] == 1 and report["arms"][arm]["official"]
    fake.requests.clear()
    assert asyncio.run(experiment(*args, mock=fake.transport)) == batch
    assert not fake.requests


def test_e5_v2_bound_bridge_unchanged_and_requires_own_budget():
    args = inputs("Development", "Distractor", "e5_v2_natural")
    base, variant = asyncio.run(experiment(*args, mock=Fake().transport)).data["samples"]
    a, b = base["result"], variant["result"]
    assert a["executed_depth"] == b["executed_depth"] == 2
    assert a["ranking"]["order"] == b["ranking"]["order"]
    assert a["packed"] == b["packed"]
    del args[-1].arms["e5_v2_natural"]
    with pytest.raises(DataError, match="INVALID_BUDGET"):
        preflight(*args)
