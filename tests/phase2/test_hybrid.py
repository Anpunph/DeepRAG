import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from deeprag.config import hybrid_plan
from deeprag.data.contracts import DataError, digest
from deeprag.experiments.rerank_calls import PoolLedger, PoolTransport
from deeprag.retrieval.bm25 import Hit
from deeprag.retrieval.dense import Binding, sha
from deeprag.retrieval.hybrid import HybridRetriever, fuse, ranking
from deeprag.retrieval.order import RERANK, Parent, validate_order
from deeprag.retrieval.rerank import (
    RerankContext, RerankerAdapter, cache_key, parse, reorder, request_body,
)


def hits(ids):
    return [Hit(k, k, i, 1 / i, "s", "version", "text " + k, (0,))
            for i, k in enumerate(ids, 1)]


def test_rrf():
    a, b = hits("ab"), hits("bc")
    merged = fuse(a, b, 60, 50)
    assert ranking(merged.pool) == [["b", 1 / 62 + 1 / 61], ["a", 1 / 61], ["c", 1 / 62]]
    assert ranking(fuse(hits("ba"), hits("ab"), 60, 1).union)[0][0] == "a"
    assert fuse([], [], 60, 1).pool == []
    assert len(fuse([], b, 60, 50).pool) == 2
    assert fuse([a[0], *a], b, 60, 50) == merged
    assert fuse([a[0], a[0], replace(a[1], rank=3)], b, 60, 50) == merged
    for arg in (dict(text="changed"), dict(corpus_version="other"), dict(document_id="other")):
        with pytest.raises(DataError):
            fuse(a, [replace(b[0], **arg)], 60, 50)
    with pytest.raises(DataError):
        fuse([a[0], replace(a[0], score=7)], b, 60, 1)


@pytest.mark.parametrize("failure", [True, False])
def test_concurrent_lanes(failure):
    async def exercise():
        seen = asyncio.Event()

        async def left(*_):
            await asyncio.wait_for(seen.wait(), 1)
            if failure:
                raise TimeoutError
            return hits("ab")

        async def right(*_):
            seen.set()
            return hits("bc")

        def lane(search):
            return SimpleNamespace(search=search, scope="s", version="version",
                                   catalog={h.chunk_id: h for h in hits("abc")}, dense=None)
        retriever = HybridRetriever(lane(left), lane(right), hybrid_plan())
        ctx = {"bm25": {}, "dense": {}, "trace": {}}
        binding = Binding("s", retriever.version, digest("q"))
        if failure:
            with pytest.raises(DataError, match="CHANNEL_FAILURE"):
                await retriever.search("q", binding, 3, ctx)
            return
        with pytest.raises(DataError, match="INVALID_CHANNEL"):
            await retriever.search("q", binding, 3, ctx)

        async def dense(*_):
            return hits("bca")
        retriever.lanes[1].search = dense
        actual = await retriever.search("q", binding, 3, ctx)
        assert ranking(actual) == ranking(fuse(hits("ab"), hits("bca"), 60, 50).pool)

        async def wrong_document(*_):
            return [replace(hits("a")[0], text="unbound")]
        retriever.lanes[0].search = wrong_document
        with pytest.raises(DataError, match="INVALID_CHANNEL"):
            await retriever.search("q", binding, 3, ctx)
    asyncio.run(exercise())


@pytest.mark.parametrize("bad", [True, -1, 2, 0.5, 0, None])
def test_bad_index(bad):
    with pytest.raises(DataError):
        parse({"results": [{"index": 0, "relevance_score": .1},
                           {"index": bad, "relevance_score": .5}]}, 2)


@pytest.mark.parametrize("bad", [True, "0", float("nan"), float("inf")])
def test_bad_score(bad):
    with pytest.raises(DataError):
        parse({"results": [{"index": 0, "relevance_score": bad}]}, 1)


def test_parent_and_ties():
    merged = fuse(hits("ba"), [], 60, 50)
    pool, parent = merged.pool, merged.parent()
    assert ranking(reorder(pool, [.8, .8], parent)) == [["b", .8], ["a", .8]]
    with pytest.raises(DataError):
        reorder([replace(pool[0], rank=2), pool[1]], [.1, .2], parent)
    with pytest.raises(DataError):
        reorder(pool, [.8, .8], replace(parent, checksum=digest("bad")))
    for rows in ([["b", 1]], [["a", .8], ["b", .8]], [["b", 1], ["b", .9]]):
        with pytest.raises(DataError):
            validate_order(rows, RERANK, parent)
    with pytest.raises(DataError):
        validate_order([], "unknown")
    assert cache_key("q", pool, "v") != cache_key("q", pool[::-1], "v")
    assert cache_key("q", pool, "v") != cache_key("q", pool, "v2")
    assert cache_key("q", pool, "v") != cache_key("q", [replace(pool[0], text="new"), pool[1]], "v")


def test_mock_restore_and_isolation(tmp_path):
    calls = []
    merged = fuse(hits("ba"), [], 60, 50)
    pool, parent = merged.pool, merged.parent()
    key = cache_key("q", pool, "v")
    request = {"count": 2, "cache": key, "payload": sha(request_body("q", pool)), "bound": 100}
    config = hybrid_plan()
    plan = {"requests": [request]}

    async def respond(req):
        calls.append(1)
        assert str(req.url) == "https://api.siliconflow.cn/v1/rerank"
        assert json.loads(req.content) == {"query": "q", "documents": ["text b", "text a"],
                                          "top_n": 2, "model": "BAAI/bge-reranker-v2-m3",
                                          "return_documents": False}
        await asyncio.sleep(.01)
        return httpx.Response(200, json={"meta": {"tokens": {"input_tokens": 9},
                                                 "billed_units": {"input_tokens": 9}},
                                        "results": [{"index": 1, "relevance_score": .9},
                                                    {"index": 0, "relevance_score": .1}]})

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for _ in range(2):
                ledger = PoolLedger(tmp_path, plan, config)
                ctx = RerankContext(config, "v", parent, key, PoolTransport(ledger, client).send)
                run = RerankerAdapter().rerank
                a, b = await asyncio.gather(run("q", pool, 2, ctx), run("q", pool, 2, ctx))
                assert a == b and ranking(a) == [["a", .9], ["b", .1]]
                assert len(ledger.events) == 1 and ledger.events[0]["charged"] == 9
                assert await run("q", [], 2, replace(ctx, parent=Parent((), digest([])))) == []
                for kwargs in ({"namespace": "new"}, {"plan": replace(config, batch_size=1)}):
                    with pytest.raises(DataError):
                        await run("q", pool, 2, replace(ctx, **kwargs))
    asyncio.run(exercise())
    assert len(calls) == 1


@pytest.mark.parametrize("status", [0, 401, 429, 503])
def test_unknown_never_retries(tmp_path, status):
    p = hybrid_plan()
    request = {"count": 1, "cache": "key", "payload": "hash", "bound": 100}
    plan = {"requests": [request]}
    ledger = PoolLedger(tmp_path, plan, p)
    with pytest.raises(DataError):
        ledger.finish(ledger.reserve("key", "hash"), status, {}, 1.)
    assert ledger.halted and ledger.events[0]["charged"] == 100
    with pytest.raises(DataError, match="RECONCILIATION"):
        PoolLedger(tmp_path, plan, p)


def test_retry_only_zero_respects_cooldown_and_budget(tmp_path, monkeypatch):
    from deeprag.experiments import rerank_calls as api
    from deeprag.generation.budget import RateWait

    now = [1000.]
    monkeypatch.setattr(api, "time", SimpleNamespace(time=lambda: now[0]))
    config = replace(hybrid_plan(), max_total_tokens=200, max_requests=3)
    plan = {"requests": [{"cache": k, "count": 1, "payload": k, "bound": 100} for k in "ab"]}
    ledger = PoolLedger(tmp_path, plan, config)
    zero = {"meta": {"tokens": {"input_tokens": 0}}}
    claim = ledger.reserve("a", "a")
    ledger.finish(claim, 429, zero, 1., retry_after="81")
    ledger = PoolLedger(tmp_path, plan, config)
    assert ledger.events[0]["charged"] == 0
    with pytest.raises(RateWait) as pause:
        ledger.reserve("a", "a")
    assert pause.value.seconds >= 81
    now[0] += 82
    claim = ledger.reserve("a", "a")
    assert claim.attempt == 2
    now[0] += 2
    with pytest.raises(RateWait):
        ledger.reserve("b", "b")
    with pytest.raises(DataError, match="RERANK_STOPPED"):
        ledger.finish(claim, 429, zero, 1.)
    with pytest.raises(DataError):
        ledger.reserve("a", "a")


@pytest.mark.parametrize("limit", [dict(max_requests=1), dict(max_total_tokens=199)])
def test_funds_protect_other_pools(tmp_path, limit):
    plan = {"requests": [{"cache": k, "count": 1, "payload": k, "bound": 100} for k in "ab"]}
    ledger = PoolLedger(tmp_path, plan, replace(hybrid_plan(), **limit))
    with pytest.raises(DataError, match="BUDGET"):
        ledger.reserve("a", "a")
    assert not ledger.events


def test_timeout_and_corrupted_journal(tmp_path):
    plan = {"requests": [{"cache": "k", "count": 1, "payload": sha(b"body"), "bound": 100}]}
    ledger = PoolLedger(tmp_path, plan, hybrid_plan())

    async def timeout(req):
        raise httpx.ReadTimeout("unknown")

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout)) as client:
            with pytest.raises(DataError, match="UNKNOWN_USAGE"):
                await PoolTransport(ledger, client).send("k", b"body")

    asyncio.run(exercise())
    assert ledger.halted and ledger.events[0]["charged"] == 100
    assert ledger.events[0]["state"] == "pending"
    ledger.path.write_bytes(ledger.path.read_bytes().replace(b"pending", b"success"))
    with pytest.raises(DataError, match="CHANGED_CHECKPOINT"):
        PoolLedger(tmp_path, plan, hybrid_plan())


def test_model_length_and_configuration_binding(tmp_path, monkeypatch):
    from deeprag.config import CONFIGS
    from deeprag.experiments import hybrid_inputs as inputs
    from deeprag.retrieval import rerank

    pool = fuse(hits("a"), [], 60, 50).pool
    key = cache_key("q", pool, "v1")
    monkeypatch.setattr(rerank, "MODEL", replace(rerank.MODEL, model="other"))
    assert key != cache_key("q", pool, "v1")
    with pytest.raises(DataError):
        parse({"model": "unexpected", "results": []}, 0)
    with pytest.raises(DataError, match="RESULT_COUNT"):
        parse({"results": []}, 1)
    monkeypatch.setattr(inputs, "pair_counter", lambda path: lambda q, d: 508)
    c = SimpleNamespace(query="q", fusion=SimpleNamespace(pool=pool))
    with pytest.raises(DataError, match="UNVERIFIED_PAIR_LENGTH"):
        inputs.requests([c], {"service": {"batch_size": 50}}, tmp_path)
    template = (CONFIGS / "hybrid.yaml").read_text()
    for a, b in [("50", "51"), ("1000000", "1000001"), ("120", "true"), ("rrf_k", "unknown")]:
        (tmp_path / "hybrid.yaml").write_text(template.replace(a, b))
        with pytest.raises(DataError):
            hybrid_plan(tmp_path)


def test_replay_pairing_and_payload():
    from deeprag.experiments.hybrid_inputs import Case
    from deeprag.experiments.hybrid_run import result
    from deeprag.experiments.hybrid_score import match

    fusion = fuse(hits("ab"), hits("bc"), 60, 50)
    pool = fusion.pool
    case = Case("key", "Smoke", "Pooled", "s", "q", fusion, {"pool": ranking(pool)})
    key = cache_key("q", pool, "identity")
    scores = [0.0, 1.0, 1.0]
    event = dict(key=key, scores=scores, state="success", payload=sha(request_body("q", pool)))
    row = dict(count=3, id=case.key, input=digest(case.trace), cache=key)
    expected = result(case, reorder(pool, scores, fusion.parent()), key)

    def verify(r=row, response=event, output=expected):
        plan = {"requests": [r], "config_digest": "identity"}
        asyncio.run(match([case], plan, {"events": [response]}, [output]))
    verify()
    for kwargs in ({"r": dict(row, id="other")}, {"r": dict(row, input=digest("new"))},
                   {"response": dict(event, payload="bad")}, {"response": dict(event, scores=scores[::-1])},
                   {"output": dict(expected, changes=[])}):
        with pytest.raises(DataError):
            verify(**kwargs)


def test_check_config_and_replay_integrity(tmp_path, monkeypatch):
    from deeprag.data.contracts import canonical, write_json
    from deeprag.experiments import hybrid_score as score

    config = score.settings(hybrid_plan())
    stamp = digest({"source": 1})
    plan = dict(config=config, config_digest=digest(config), code=dict(commit="HEAD",
                files={"source": 1}, code_digest=stamp))
    policy = tmp_path / "policy.json"
    monkeypatch.setattr(score, "authorize", lambda _: None)
    monkeypatch.setattr(score, "PLAN", digest(plan))
    monkeypatch.setattr(score, "POLICY", policy)
    monkeypatch.setattr(score, "code_stamp", lambda: {"code_digest": "current"})
    write_json(policy, dict(base="HEAD", producer=stamp, plan=digest(plan),
                            receipt=score.RECEIPT, reader="current"))
    score.check_config(plan)
    changed = dict(config, hybrid=dict(config["hybrid"], top_k=1))
    with pytest.raises(DataError):
        score.check_config(dict(plan, config=changed, config_digest=digest(changed)))
    monkeypatch.setattr(score, "settings", lambda _: changed)
    with pytest.raises(DataError):
        score.check_config(plan)
    monkeypatch.setattr(score, "settings", lambda _: config)
    monkeypatch.setattr(score, "code_stamp", lambda: {"code_digest": "new"})
    with pytest.raises(DataError):
        score.check_config(plan)
    folder = tmp_path / "evaluation"
    folder.mkdir()
    expected = {"metrics.json": {"result": 1}}
    for payload in (None, b"{", b"{}", canonical(expected["metrics.json"])):
        if payload:
            (folder / "metrics.json").write_bytes(payload)
        if payload and payload == canonical(expected["metrics.json"]):
            score._check_replay(folder, expected)
        else:
            with pytest.raises(DataError):
                score._check_replay(folder, expected)


def test_denominators_and_rank_tiers():
    from deeprag.evaluation.hybrid import tier, transition

    assert [tier(r, False) for r in (1, 3, 4, 5, 6, 10, 11, None)] == [
        "1-3", "1-3", "4-5", "4-5", "6-10", "6-10", ">10", "unknown"]
    assert tier(None, True) == "no_match"
    assert transition([False], [True])["loss_rate"] is None
    assert transition([True, True, False, False], [False, True, True, True]) == {
        "before": 2, "after": 3, "improved": 2, "degraded": 1, "net": 1, "loss_rate": .5}


def test_billed_zero_alone_is_unknown():
    from deeprag.experiments.rerank_calls import usage

    with pytest.raises(DataError, match="UNKNOWN_USAGE"):
        usage({"meta": {"billed_units": {"input_tokens": 0}}})


def test_no_online_without_confirmation(monkeypatch):
    import sys
    from deeprag.experiments import hybrid_run

    monkeypatch.setattr(sys, "argv", ["run", "online", "--tokenizer", "not-read"])
    monkeypatch.setattr(hybrid_run, "preflight", lambda *a: pytest.fail("early approval missing"))
    assert hybrid_run.main() == 1
