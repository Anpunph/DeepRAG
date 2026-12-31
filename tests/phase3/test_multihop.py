"""Synthetic traces, genuine rankers/packing and mock provider envelopes only."""
import asyncio
import json
import re
import sqlite3
from copy import deepcopy
from dataclasses import asdict, replace

import httpx
import numpy as np
import pytest

from deeprag.data.contracts import DataError, digest, sample_id
from deeprag.data.models import Document
from deeprag.evaluation.evidence import bind_sources
from deeprag.generation.offline import QuestionInput
from deeprag.multihop import (
    Batch, Budget, Bundle, Cap, Exact, HopContext, HopTrace, Resources, Trial,
    collect, merge, profile, replay, resume, retrieve_hop, run, scope_for, score, validate_merge,
)
from deeprag.multihop import ledger
from deeprag.multihop.calls import Gateway
from deeprag.multihop.ledger import Journal
from deeprag.multihop.retrieval import ScopedBM25
from deeprag.multihop.runner import original
from deeprag.retrieval import embedding
from deeprag.retrieval.bm25 import Hit
from deeprag.retrieval.chunks import windows
from deeprag.retrieval.dense import DenseIndex
from deeprag.retrieval.hybrid import fuse, ranking
from deeprag.retrieval.lite import Lite
from test_planning import BRIDGE, COMPARE, SIMPLE, FACT, candidate, case, envelope, found

QUESTIONS = {"bridge": BRIDGE, "comparison": COMPARE, "simple": SIMPLE}
BOOKS = (("Glass Harbor", FACT), ("Town", "Her birthplace was Lume."),
         ("Lake", "Lake Vela was 23 km long."), ("Archive", "A list of books."))
PEAKS = (("Mount Jade", "Mount Jade was 700 meters high in 1990."),
         ("Mount Ember", "Mount Ember was 900 meters high in 1990."),
         ("Atlas", "A map of the peaks."))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "REGISTRY", tmp_path / "registry")


def example(kind="bridge", arm="e5_natural", protocol="Distractor", *,
            name="one", texts=None, backend=None, chunks=None):
    docs = (PEAKS if kind == "comparison" else BOOKS) if texts is None else texts
    if chunks is None:
        chunks = tuple(windows(title, (sentence,))[0] for title, sentence in docs)
    chunks = tuple(sorted(chunks, key=lambda c: c.chunk_id))
    item = QuestionInput(sample_id(name), QUESTIONS[kind])
    scope = scope_for("Smoke", protocol, item.sample_id, chunks)
    matrix = np.eye(len(chunks), 1024, dtype="<f4")
    index = DenseIndex(scope.identity, chunks, matrix, profile().space)
    trial = Trial(item, scope, arm, index.version, "lite" if backend else "exact")
    res = Resources(index, backend or Exact(), lambda q: len(q.split()) + 2,
                    lambda q, c: len(q.split()) + len(c.split()) + 4)
    return trial, res


def approve(*examples, name="test", budget=None):
    return Batch.approve(name, [(trial, r.index) for trial, r in examples],
                         budget or Budget.synthetic(len(examples)))


class Fake:
    def __init__(self, kind="bridge", plan=None, fail=None):
        self.kind, self.fail = kind, fail
        self.plan = case(kind) if plan is None else plan
        self.requests = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        assert "authorization" not in request.headers
        data = json.loads(request.content)
        path = request.url.path.split("/")[-1]
        self.requests.append((path, data))
        if self.fail:
            response = self.fail(path, data, len(self.requests))
            if response is not None:
                return response
        if path == "embeddings":
            assert set(data) == {"model", "encoding_format", "input"}
            q, = data["input"]
            vec = [0.] * 1024
            vec[sum(map(ord, q)) % 3] = 1.
            return httpx.Response(200, json=dict(model=data["model"], usage={"total_tokens": 4},
                                                 data=[{"index": 0, "embedding": vec}]))
        if path == "rerank":
            assert set(data) == {"model", "query", "documents", "top_n", "return_documents"}
            query = data["query"]
            assert data["top_n"] == len(data["documents"])
            results = []
            for i, text in enumerate(data["documents"]):
                tokens = set(re.findall(r"\w+", query.casefold())) - {"the", "of", "in", "was", "is"}
                overlap = tokens & set(re.findall(r"\w+", text.casefold()))
                value = len(overlap) + 3 * ("birthplace" in overlap)
                results.append(dict(index=i, relevance_score=float(value)))
            return httpx.Response(200, json={"model": data["model"], "results": results[::-1],
                                  "meta": {"tokens": {"input_tokens": 5 * len(results)}}})
        task = data["response_format"]["json_schema"]["name"]
        user = json.loads(data["messages"][1]["content"])
        if task == "plan_v2":
            assert set(user) == {"question"}
            return envelope(self.plan)
        if task == "bridge_v1":
            assert set(user) == {"question", "subject", "target", "relation", "evidence"}
            return envelope(found(candidate()))
        assert task == "answer_citations" and set(user) == {"question", "evidence"}
        assert user["question"] == QUESTIONS[self.kind]
        return envelope({"answer": "Lume" if self.kind == "bridge" else "Mount Ember",
                         "citations": ["S1", "S2"]})


def execute(batch, pair, fake, **kwargs):
    return asyncio.run(run(batch, *pair, fake.transport, **kwargs))


def gold(kind):
    docs = PEAKS if kind == "comparison" else BOOKS
    visible = [Document(title, (sentence,)).visible() for title, sentence in docs]
    row = dict(original_id="one", sample_id=sample_id("one"),
               document_ids=[d["document_id"] for d in visible],
               gold=dict(answer="Mount Ember" if kind == "comparison" else "Lume",
                         supporting_facts=[[title, 0] for title, _ in docs[:2]]))
    return bind_sources([row], visible)[0]


@pytest.mark.parametrize("kind,protocol", [("bridge", "Distractor"), ("comparison", "Pooled")])
def test_flow(kind, protocol, tmp_path, monkeypatch):
    pair = example(kind, protocol=protocol)
    fake = Fake(kind)
    batch = approve(pair)
    output = execute(batch, pair, fake)
    saved = replay(output)
    assert saved["completed"] == 2 and saved["plan_valid"]
    assert saved["executed_depth"] == (2 if kind == "bridge" else 1)
    queries = [t["query"] for t in saved["traces"]]
    assert queries == [d["input"][0] for p, d in fake.requests if p == "embeddings"]
    assert queries == [d["query"] for p, d in fake.requests if p == "rerank"]
    assert all(q != QUESTIONS[kind] for q in queries)
    assert len({t["vector"]["key"] for t in saved["traces"]}) == 2
    if kind == "bridge":
        assert queries == ["The author of Glass Harbor", "Which city is Iris Vale's birthplace?"]
        assert saved["binding"]["entity"] == "Iris Vale"
        assert saved["binding"]["sources"][0]["sent_id"] == 0
    else:
        assert "Mount Ember" in queries[0] and "Mount Jade" in queries[1]
        assert saved["binding"] is None
    assert saved["packed"]["stats"]["used"] <= 1200
    assert "DO_NOT_KEEP" not in str(output.data)
    assert output.data["work"]["channels"] == 4
    assert output.data["work"]["logical_pairs"] == 2 * len(pair[1].index.chunks)
    assert output.data["work"]["real_calls"] == 0
    assert len(fake.requests) == (7 if kind == "bridge" else 6)
    path = tmp_path / "run.json"
    output.save(path)
    monkeypatch.setattr(DenseIndex, "search", pytest.fail)
    monkeypatch.setattr(httpx.MockTransport, "handle_async_request", pytest.fail)
    assert replay(Bundle.load(path, output.checksum)) == saved
    path.write_text("{}")
    with pytest.raises(DataError, match="ARTIFACT_MISMATCH"):
        Bundle.load(path, output.checksum)


@pytest.mark.parametrize("arm,depth,hops", [
    ("e5_equal", 25, 2), ("e5_natural", 50, 2), ("e4_equal", 50, 1), ("e4_natural", 50, 1)])
def test_independent_depth_and_logical_units(arm, depth, hops):
    pair = example("comparison", arm, "Pooled",
                   texts=[(f"Doc {i}", "Mount Jade and Mount Ember in 1990.") for i in range(57)])
    fake = Fake("comparison")
    output = execute(approve(pair), pair, fake)
    saved = replay(output)
    assert len(saved["traces"]) == hops
    for trace in saved["traces"]:
        assert [len(trace[k]) for k in ("bm25", "dense", "pool", "reranked")] == [depth] * 4
        assert len(trace["union"]) >= depth
        assert all(h["rank"] <= depth for lanes in trace["contributions"].values()
                   for h in lanes.values())
    work = output.data["work"]
    assert work["candidates"] == 2 * depth * hops
    assert work["sent_pairs"] == work["logical_pairs"] == depth * hops
    assert len(saved["packed"]["stats"]["retrieved"]) == 10
    assert [d["top_n"] for p, d in fake.requests if p == "rerank"] == [depth] * hops


@pytest.mark.parametrize("kind", ["comparison", "bridge"])
def test_empty_scope_no_hidden_third_hop(kind):
    pair = example(kind, "e5_equal", texts=[])
    fake = Fake(kind)
    result = replay(execute(approve(pair), pair, fake))
    assert result["completed"] == 2 and result["prediction"]["error"] == "EMPTY_CONTEXT"
    assert [p for p, _ in fake.requests] == ["completions", "embeddings", "embeddings"]
    if kind == "bridge":
        assert result["binding"]["reason"] == "EMPTY_WINDOW"
        assert result["decisions"][1]["source"] == "original"
        assert not result["decisions"][1]["dependency_complete"]


@pytest.mark.parametrize("kind,stop", [("simple", None), ("simple", "DUPLICATE_QUERY"),
                                       ("bridge", "PLAN_FAILED")])
def test_fixed_or_protective(kind, stop):
    pair = example(kind)
    data = case(kind)
    if stop == "DUPLICATE_QUERY":
        data["second"].update(raw=SIMPLE, rewrite=SIMPLE)
    elif stop:
        data["second"]["depends_on"] = [2]
    fake = Fake(kind, data)
    result = replay(execute(approve(pair), pair, fake))
    assert result["traces"][0]["query"] == QUESTIONS[kind]
    assert result["stop"] == stop and result["completed"] == (1 if stop else 2)
    assert result["entered"] == result["completed"] and result["planned"] == 2
    assert result["executed_depth"] == 1
    assert sum(p == "embeddings" for p, _ in fake.requests) == result["completed"]
    if stop == "PLAN_FAILED":
        assert result["plan_valid"] is False and result["binding"] is None


def test_cross_arm_packing_and_prompt():
    left, right = example(arm="e4_natural"), example()
    batch = approve(left, right)
    requests = []
    for pair in (left, right):
        fake = Fake()
        execute(batch, pair, fake)
        request = fake.requests[-1][1]
        user = json.loads(request["messages"][1]["content"])
        assert len(user.pop("evidence")) <= 1200 and user == {"question": BRIDGE}
        request["messages"][1]["content"] = user
        requests.append(request)
    assert requests[0] == requests[1]


def test_cache_reuse_still_charges_work_and_separates_scopes():
    one, two = [example(arm="e4_equal", protocol="Pooled", name=n) for n in ("a", "b")]
    other = example(arm="e4_equal", name="c")
    batch = approve(one, two, other)
    fake = Fake()
    results = [execute(batch, pair, fake).data["work"] for pair in (one, two, other)]
    assert [v["cache_hits"] for v in results] == [0, 2, 0]
    assert [v["mock_attempts"] for v in results] == [3, 1, 3]
    assert len({v["logical_pairs"] for v in results}) == 1


@pytest.mark.parametrize("reason", ["QUERY_LIMIT", "PAIR_LIMIT"])
def test_block_long_input_before_dispatch(reason):
    trial, res = example(arm="e4_equal")
    fake = Fake()
    res = (replace(res, count=lambda _: 129) if reason == "QUERY_LIMIT"
           else replace(res, pair_count=lambda *_: 508))
    with pytest.raises(DataError, match=reason):
        execute(approve((trial, res)), (trial, res), fake)
    assert len(fake.requests) == (0 if reason == "QUERY_LIMIT" else 1)


def test_scope_version_derived_query_and_order_rejections():
    pair = example(arm="e4_equal")
    trial, res = pair
    fake = Fake()
    batch = approve(pair)
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        approve((replace(trial, scope=replace(trial.scope, owner="another")), res), name="bad")
    old = DenseIndex(res.index.scope, res.index.chunks, res.index.vectors, embedding.NAMESPACE)
    with pytest.raises(DataError, match="UNPROVEN_SPACE"):
        approve((replace(trial, index=old.version), replace(res, index=old)), name="old")
    j = Journal(batch, trial)
    gate = Gateway(j, fake.transport, lambda _: None)
    q = original(trial)
    j.node("retrieve_1_decision", "parent", asdict(q))
    for decision, scope, number in ((replace(q, query="arbitrary"), trial.scope, 1),
                                    (q, replace(trial.scope, protocol="Pooled"), 1),
                                    (q, trial.scope, 3)):
        with pytest.raises(DataError, match="UNAPPROVED_QUERY"):
            ctx = HopContext(gate, res, number, "parent", ScopedBM25(res.index))
            asyncio.run(retrieve_hop(decision, scope, ctx))
    other = example(name="other")[1]
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        asyncio.run(retrieve_hop(q, trial.scope, HopContext(gate, res, 1, "parent",
                                                             ScopedBM25(other.index))))
    assert not fake.requests


def test_stale_vector_pool_swap_and_incorrect_order():
    pair = example()
    data = execute(approve(pair), pair, Fake()).data["result"]
    a, b = [HopTrace(**row) for row in data["traces"]]
    with pytest.raises(DataError, match="INVALID_HOP"):
        replace(b, vector=a.vector).validate()
    with pytest.raises(DataError, match="PARENT_POOL"):
        replace(a, pool=a.pool[::-1]).validate()
    with pytest.raises(DataError, match="RERANK_ORDER"):
        replace(a, reranked=a.reranked[::-1]).validate()
    with pytest.raises(DataError, match="HOP_ORDER"):
        merge([a, b, a])
    with pytest.raises(DataError, match="MERGE_ORDER"):
        result = merge([a, b])
        validate_merge([a, b], replace(result, order=result.order[::-1]))


def artificial(hop, sequence):
    from deeprag.multihop.retrieval import pool_key
    chunks = {s: windows(s, ("Content",))[0] for s in sequence}
    scope = digest("test")
    query = "query " + str(hop)
    versions = dict(bm25="bm", dense="d", namespace="test")
    items = [Hit(c.document_id, c.chunk_id, i, 10-i, scope, "bm", c.text, c.sentence_ids)
             for i, c in enumerate(chunks.values(), 1)]
    fusion = fuse(items, [], 60, 25)
    vector = dict(query=digest(query), key=embedding.vector_key("query", query, "test"))
    return HopTrace(hop, scope, 25, query, {"query": query}, "root", versions, vector,
                    ranking(items), [], ranking(fusion.union), fusion.contributions,
                    ranking(fusion.pool), pool_key(query, fusion.pool, versions), ranking(items),
                    json.loads(json.dumps({c.chunk_id: c.visible() for c in chunks.values()})),
                    dict(candidates=len(sequence), pairs=len(sequence)))


@pytest.mark.parametrize("one,two,total,delivery", [
    ("ABC", "BDA", "ABCD", "ABDC"), ("A", "BCD", "ABCD", "ABCD"),
    ("", "BA", "BA", "BA"), ("", "", "", ""), ("AB", "AB", "AB", "AB")])
def test_hand_merge(one, two, total, delivery):
    result = merge([artificial(1, one), artificial(2, two)])
    assert "".join(result.catalog[k].document_title for k in result.order) == delivery
    assert "".join(result.catalog[k].document_title for k in result.cumulative) == total
    assert sum(map(len, result.origins.values())) == len(one + two)


def test_conflicting_mapping():
    one, two = artificial(1, "A"), artificial(2, "A")
    next(iter(two.chunks.values()))["sentence_ids"] = [1]
    # A forged source position must conflict with the parent or shared chunk.
    with pytest.raises(DataError, match="PARENT_POOL|CHUNK_CONFLICT"):
        merge([one, two])


class Crash(Exception):
    pass


@pytest.mark.parametrize("stage", ["reserved", "dispatched", "received", "settled", "before_seal"])
def test_recovery_boundaries(stage, tmp_path):
    pair = example()
    fake = Fake()
    batch = approve(pair)
    journal = Journal(batch, pair[0])

    def stop(point):
        if point == stage:
            raise Crash

    with pytest.raises(Crash):
        execute(batch, pair, fake, interrupt=stop)
    restarted = approve(pair)
    assert restarted == batch
    if stage == "dispatched":
        for _ in range(2):
            with pytest.raises(DataError, match="FROZEN"):
                execute(restarted, pair, fake)
        row, = journal.records()
        assert row["state"] == "unknown" and row["reserved"] == row["cost"]
        return
    done = asyncio.run(resume(restarted, *pair, fake.transport))
    assert len(fake.requests) == 7
    assert len({r["op"] for r in journal.records()}) == 7
    done.save(tmp_path / "new-directory" / "result.json")
    assert execute(approve(pair), pair, fake) == done and len(fake.requests) == 7
    assert replay(done)["completed"] == 2


def test_first_hop_settled_recovery_and_clean_equivalence():
    pair = example()
    fake = Fake()
    batch = approve(pair)
    def interrupt(stage):
        if stage == "settled" and len(fake.requests) == 3:
            raise Crash
    with pytest.raises(Crash):
        execute(batch, pair, fake, interrupt=interrupt)
    restored = execute(batch, pair, fake)
    clean = execute(approve(pair, name="fresh"), pair, Fake())
    assert len(fake.requests) == 7
    for k in ("packed", "prediction", "decisions", "answer_request", "binding", "ranking"):
        assert replay(restored)[k] == replay(clean)[k]
    assert restored.data["work"] == clean.data["work"]
    assert replay(restored, with_usage=True)["historical_work"] == clean.data["work"]


def test_run_and_attempt_tampering():
    pair = example()
    batch = approve(pair)
    fake = Fake()
    result = execute(batch, pair, fake)
    result.data["result"]["prediction"]["answer"] = "other"
    with pytest.raises(DataError, match="ARTIFACT_MISMATCH"):
        replay(result)
    with sqlite3.connect(batch.root / "batch.sqlite") as db:
        state = json.loads(db.execute("SELECT state FROM batch").fetchone()[0])
        next(iter(state["calls"].values()))[0]["receipt"].pop("output")
        db.execute("UPDATE batch SET state=?", (json.dumps(state).encode(),))
    with pytest.raises(DataError, match="LEDGER_INTEGRITY"):
        execute(batch, pair, fake)
    assert len(fake.requests) == 7


def test_drift_and_missing_ledger(tmp_path):
    pair = example()
    batch = approve(pair)
    with pytest.raises(DataError, match="BATCH_DRIFT"):
        approve(pair, budget=Budget.synthetic(9))
    wrong = replace(pair[0], item=replace(pair[0].item, question="foreign"))
    with pytest.raises(DataError, match="BATCH_DRIFT"):
        execute(batch, (wrong, pair[1]), Fake())
    (batch.root / "batch.sqlite").rename(tmp_path / "moved")
    with pytest.raises(DataError, match="MISSING_LEDGER"):
        approve(pair)


def test_duplicate_start_and_changed_request():
    pair = example()
    batch = approve(pair)
    j = Journal(batch, pair[0])
    with ledger.exclusive(j.lock), pytest.raises(DataError, match="RUN_BUSY"):
        execute(batch, pair, Fake())
    cap = Cap(1, 90, 0, 0)
    j.reserve("retrieve_1", "embed", "req", "parent", cap, None)
    for body, parent in [("req2", "parent"), ("req", "other")]:
        with pytest.raises(DataError, match="REQUEST_REPLACED"):
            j.reserve("retrieve_1", "embed", body, parent, cap, None)


@pytest.mark.parametrize("dimension", ["requests", "tokens", "pairs", "nominal"])
@pytest.mark.parametrize("level", ["total", "services", "arms"])
def test_joint_caps(level, dimension):
    pair = example()
    budget = Budget.synthetic(1)
    tiny = replace(budget.total, **{dimension: 0})
    if level == "total":
        budget = replace(budget, total=tiny)
    elif level == "services":
        budget.services["llm" if dimension == "nominal" else "reranker"] = tiny
    else:
        budget.arms[pair[0].arm] = tiny
    j = Journal(approve(pair, budget=budget), pair[0])
    with pytest.raises(DataError, match="BUDGET_" + dimension.upper()):
        if dimension == "nominal":
            j.reserve("plan", "plan", "req", "parent", Cap(1, 30, 0, 10), None)
        else:
            j.reserve("retrieve_1", "rerank", "req", "parent", Cap(1, 30, 1, 0), None)
    assert not j.records()


def test_concurrent_arms_one_remaining_request():
    pairs = [example(arm=arm) for arm in ("e4_equal", "e5_equal")]
    budget = Budget.synthetic(2)
    batch = approve(*pairs, budget=replace(budget, total=replace(budget.total, requests=1)))
    journals = [Journal(batch, pair[0]) for pair in pairs]

    async def race():
        return await asyncio.gather(*[
            asyncio.to_thread(j.reserve, "retrieve_1", "embed", "req", "parent",
                              Cap(1, 20, 0, 0), None) for j in journals], return_exceptions=True)

    outcomes = asyncio.run(race())
    assert [e.code for e in outcomes if isinstance(e, DataError)] == ["BUDGET_REQUESTS"]
    assert sum(len(j.records()) for j in journals) == 1


def test_deadline_rechecked_at_dispatch(monkeypatch):
    pair = example()
    batch = approve(pair)
    j = Journal(batch, pair[0])
    row = j.reserve("retrieve_1", "embed", "req", "parent", Cap(1, 20, 0, 0), None)
    monkeypatch.setattr(ledger.time, "time", lambda: batch.deadline)
    with pytest.raises(DataError, match="DEADLINE"):
        j.transition(row, "sent")
    assert j.records()[0]["state"] == "reserved"


@pytest.mark.parametrize("status", [429, 503, 0, 200])
def test_unknown_usage_never_retries(status):
    def fail(*args):
        if status:
            return httpx.Response(status, json={})
        raise httpx.ReadTimeout("simulated")
    pair = example(arm="e4_natural")
    fake = Fake(fail=fail)
    batch = approve(pair)
    with pytest.raises(DataError, match="UNKNOWN_USAGE"):
        execute(batch, pair, fake)
    with pytest.raises(DataError, match="FROZEN"):
        execute(batch, pair, fake)
    assert len(fake.requests) == 1
    row, = Journal(batch, pair[0]).records()
    assert row["cost"] == row["reserved"]


def test_retry_is_an_attempt_not_a_hop():
    def fail(path, data, n):
        if path == "rerank" and n == 2:
            return httpx.Response(429, json={"meta": {"tokens": {"input_tokens": 0}}},
                                  headers={"Retry-After": "1"})
    pair = example(arm="e4_equal")
    fake = Fake(fail=fail)
    batch = approve(pair)
    bundle = execute(batch, pair, fake)
    records = [r for r in bundle.data["attempts"] if r["task"] == "rerank"]
    assert [r["state"] for r in records] == ["retry", "settled"]
    assert records[1]["sent"] >= records[0]["cooldown"]
    assert fake.requests[1] == fake.requests[2]
    work = bundle.data["work"]
    assert work["sent_pairs"] == 2 * work["logical_pairs"] and work["retries"] == 1
    assert replay(bundle)["completed"] == 1


def test_retries_exhausted_without_redispatch():
    fake = Fake(fail=lambda *_: httpx.Response(503, json={"usage": {"total_tokens": 0}}))
    pair = example(arm="e4_equal")
    batch = approve(pair)
    for _ in range(2):
        with pytest.raises(DataError, match="UNAVAILABLE"):
            execute(batch, pair, fake)
    assert len(fake.requests) == 2


def pinned(real_root, resources):
    directory = real_root / "acceptance"
    return Resources.pinned(resources.index, resources.backend,
                            directory / "p201-1uBAJHD4/tokenizer.json",
                            directory / "p204-tJRCwI9G/tokenizer.json")


def test_local_lite_official_and_disconnected_replay(real_root, tmp_path, monkeypatch):
    from deeprag.generation import transport
    from deeprag.experiments.channel import Channel

    monkeypatch.setattr(transport, "_credential", pytest.fail)
    monkeypatch.setattr(transport, "_pool", pytest.fail)
    folder = tmp_path / "synthetic"
    folder.mkdir()
    cases = {}
    with Lite(folder, build=True) as backend:
        for kind, domain in [("bridge", "Distractor"), ("comparison", "Pooled")]:
            trial, res = example(kind, protocol=domain, backend=backend)
            backend.stage(res.index)
            res = pinned(real_root, res)
            pair = replace(trial, meter="pinned"), res
            batch = approve(pair, name=kind)
            result = execute(batch, pair, Fake(kind))
            assert result.data["work"]["native_searches"] == 2
            scored = score(result, gold(kind), real_root / "upstream/hotpot")
            assert len(scored.data["original"]["metrics"]) == 12
            assert scored.data["evaluation"]["diagnostics"]["n"] == 1
            assert scored.data["evaluation"]["evidence"]["visible"] == 2
            cases[kind] = scored
    monkeypatch.setattr(Channel, "__init__", pytest.fail)
    monkeypatch.setattr(Lite, "search", pytest.fail)
    monkeypatch.setattr(httpx.MockTransport, "handle_async_request", pytest.fail)
    for kind, scored in cases.items():
        path = tmp_path / (kind + ".json")
        scored.save(path)
        assert replay(Bundle.load(path, scored.checksum)) == scored.data["evaluation"]
        report = replay(scored, with_usage=True)
        assert report["historical_work"]["tokens"] == scored.data["run"]["work"]["tokens"]
        assert not any(report["replay_work"].values())
        changed = deepcopy(scored.data)
        changed["run"]["result"]["entered"] += 1
        changed["checksum"] = digest(changed["run"])
        with pytest.raises(DataError, match="CONTROL_DRIFT"):
            replay(Bundle.seal(changed))
        changed = deepcopy(scored.data)
        changed["original"]["returncode"] = 1
        with pytest.raises(DataError, match="SCORE_DRIFT"):
            replay(Bundle.seal(changed))


def test_hop_leaders_share_tight_budget():
    from deeprag.generation.offline import QuestionInput, pack

    hits = windows("A", ("first", "x" * 30)) + windows("B", ("second",))
    item = QuestionInput("sample", "Which?")
    packed = pack(item, hits, leaders=tuple(c.chunk_id for c in hits), budget=55)
    assert [r["title"] for r in packed.mapping.values()] == ["A", "B"]
    assert packed.stats["used"] <= 55
    assert packed.stats["skipped"][0]["sent_id"] == 1


def test_sentence_dedup_and_repacked_budget():
    chunks = windows("Story", ("x" * 600, "word", "again", "y" * 610), overlap=2)
    pair = example("simple", chunks=chunks)
    # Synthetic token units, independent of the rendered character count.
    saved = replay(execute(approve(pair), pair, Fake("simple")))
    packed = saved["packed"]
    keys = [(v["document_id"], v["sent_id"]) for v in packed["mapping"].values()]
    assert len(set(keys)) == len(keys) == 3
    assert packed["stats"]["used"] == len(packed["request"]["context"]) <= 1200
    assert any(row["reason"] == "BUDGET" for row in packed["stats"]["skipped"])


def test_bridge_citations_cannot_escape_window():
    def invalid(path, data, n):
        if path == "completions" and n == 7:
            return envelope({"answer": "Lume", "citations": ["S1", "B0123456789abcdef.S1"]})
    pair = example()
    result = replay(execute(approve(pair), pair, Fake(fail=invalid)))
    assert result["prediction"]["answer"] == "Lume"
    assert result["prediction"]["error"] == "UNKNOWN_CITATION"
    assert result["prediction"]["citations"] is None
    assert result["packed"]["mapping"]["S1"]["title"] == "Glass Harbor"


def test_wrong_transport_and_offline_only(tmp_path):
    import shutil
    from deeprag.config import CONFIGS
    pair = example()
    batch = approve(pair)
    with pytest.raises(DataError, match="MOCK_REQUIRED"):
        asyncio.run(run(batch, *pair, None))
    path = shutil.copytree(CONFIGS, tmp_path / "config")
    cfg = path / "multihop.yaml"
    original = cfg.read_text()
    for change in [("mode: mock", "mode: online"), ("e5_equal: 25", "e5_equal: 50"),
                   ("online_requests: 0", "online_requests: 1"),
                   ("paid_cny: 0", "paid_cny: 1")]:
        cfg.write_text(original.replace(*change))
        with pytest.raises(DataError, match="OFFLINE_PROFILE"):
            profile(path)


def test_preserve_shared_index_and_enforce_offline_meter():
    one = example(arm="e4_equal", protocol="Pooled", name="a")
    trial, res = example(arm="e5_equal", protocol="Pooled", name="b")
    index = res.index
    other = DenseIndex(index.scope, index.chunks, index.vectors[::-1], profile().space)
    with pytest.raises(DataError, match="INCONSISTENT_MEMBERS"):
        approve(one, (replace(trial, index=other.version), replace(res, index=other)))
    pair = replace(trial, meter="pinned"), res
    fake = Fake()
    with pytest.raises(DataError, match="WRONG_BACKEND"):
        execute(approve(pair), pair, fake)
    assert not fake.requests


def test_no_round_transfer_or_third_hop():
    pair = example(arm="e5_equal")
    j = Journal(approve(pair), pair[0])
    for step, n, reason in [("retrieve_2", 26, "STEP_BUDGET"),
                            ("retrieve_3", 1, "UNAPPROVED_STEP")]:
        with pytest.raises(DataError, match=reason):
            j.reserve(step, "rerank", "req", "parent", Cap(1, n * 5, n, 0), None)
    with pytest.raises(DataError, match="UNAPPROVED_TASK"):
        j.reserve("plan", "external", "req", "parent", Cap(1, 10, 0, 0), None)
    assert not j.records()


def test_plan_failure_without_known_usage_blocks_other_arm():
    pair = example()
    baseline = example(arm="e4_equal")
    batch = approve(pair, baseline)
    fake = Fake(fail=lambda *_: httpx.Response(429, json={}))
    with pytest.raises(DataError, match="UNKNOWN_USAGE"):
        execute(batch, pair, fake)
    with pytest.raises(DataError, match="FROZEN"):
        execute(batch, baseline, fake)
    assert len(fake.requests) == 1


def test_competing_same_key_in_pool():
    pairs = [example(arm="e4_equal", protocol="Pooled", name=n) for n in ("first", "second")]
    batch = approve(*pairs)
    fake = Fake()

    async def handle(req):
        await asyncio.sleep(.02)
        return fake.handle(req)

    async def together():
        return await asyncio.gather(*(run(batch, *pair, httpx.MockTransport(handle))
                                      for pair in pairs))

    results = asyncio.run(together())
    assert collect(batch, [p[0] for p in pairs[::-1]]) == tuple(results)
    with pytest.raises(DataError, match="INCOMPLETE_BATCH"):
        collect(batch, [pairs[0][0]])
    paths = [path for path, _ in fake.requests]
    assert paths.count("embeddings") == paths.count("rerank") == 1
    assert paths.count("completions") == 2
    assert sum(r.data["work"]["cache_hits"] for r in results) == 2
    assert all(replay(r)["completed"] == 1 for r in results)


def test_retry_still_consumes_global_budget():
    pair = example(arm="e4_equal")
    budget = Budget.synthetic(1)
    batch = approve(pair, budget=replace(budget, total=replace(budget.total, requests=1)))
    fake = Fake(fail=lambda *_: httpx.Response(503, json={"usage": {"total_tokens": 0}}))
    for _ in range(2):
        with pytest.raises(DataError, match="BUDGET_REQUESTS"):
            execute(batch, pair, fake)
    assert len(fake.requests) == 1


def test_orphan_dispatch_freezes_other_arm():
    pair = example()
    second = example(arm="e4_equal")
    batch = approve(pair, second)
    fake = Fake()

    def stop(point):
        if point == "dispatched":
            raise Crash
    with pytest.raises(Crash):
        execute(batch, pair, fake, interrupt=stop)
    with pytest.raises(DataError, match="FROZEN"):
        execute(batch, second, fake)
    assert Journal(batch, pair[0]).records()[0]["state"] == "unknown"


def test_scoped_checkpoint_and_content_only_tampering():
    pair = example()
    data = execute(approve(pair), pair, Fake()).data
    changed = deepcopy(data)
    changed["result"]["window"]["sources"][0]["sent_id"] = 2
    with pytest.raises(DataError, match="BINDING_DRIFT"):
        replay(Bundle.seal(changed))
    changed = deepcopy(data)
    changed["config"]["profile"]["e5_natural"] = 25
    with pytest.raises(DataError, match="VERSION_DRIFT"):
        replay(Bundle.seal(changed))
    changed = deepcopy(data)
    changed["result"]["decisions"][1]["query"] = "not authorized"
    with pytest.raises(DataError, match="TRACE_DRIFT"):
        replay(Bundle.seal(changed))
    changed = deepcopy(data)
    changed["attempts"][0]["receipt"]["output"] = {}
    with pytest.raises(DataError, match="RECEIPT_DRIFT"):
        replay(Bundle.seal(changed))


def test_cache_request_replacement_rejected():
    pair = example(arm="e4_equal", protocol="Pooled")
    other = example(arm="e4_equal", protocol="Pooled", name="other")
    batch = approve(pair, other)
    result = execute(batch, pair, Fake())
    row = next(r for r in result.data["attempts"] if r["task"] == "embed")
    with pytest.raises(DataError, match="CACHE_IDENTITY"):
        Journal(batch, other[0]).reserve("retrieve_1", "embed", digest("changed"),
                                         row["parent"], Cap(**row["reserved"]), row["cache"])


def test_config_drift_blocks_before_recovery(monkeypatch):
    pair = example()
    batch = approve(pair)
    monkeypatch.setattr(ledger, "configuration", lambda: {"changed": True})
    fake = Fake()
    with pytest.raises(DataError, match="BATCH_DRIFT"):
        execute(batch, pair, fake)
    assert not fake.requests


def test_relocating_batch_cannot_reset_budget(tmp_path):
    pair = example()
    batch = approve(pair)
    batch.root.rename(tmp_path / "moved")
    with pytest.raises(DataError, match="MISSING_LEDGER"):
        approve(pair)


def test_interrupt_inside_provider_after_request_read():
    pair = example(arm="e4_equal")
    batch = approve(pair)
    seen = []

    def crash(request):
        seen.append(request.content)
        raise Crash

    transport = httpx.MockTransport(crash)
    with pytest.raises(Crash):
        asyncio.run(run(batch, *pair, transport))
    with pytest.raises(DataError, match="FROZEN"):
        asyncio.run(resume(batch, *pair, transport))
    assert seen == [embedding.payload([BRIDGE])]
    assert Journal(batch, pair[0]).records()[0]["state"] == "unknown"


def test_per_trial_expiry_is_not_extended_by_resume(monkeypatch):
    pair = example(arm="e4_equal")
    batch = approve(pair, budget=Budget.synthetic(1, seconds=900))
    fake = Fake()

    def stop(point):
        if point == "reserved":
            raise Crash
    with pytest.raises(Crash):
        execute(batch, pair, fake, interrupt=stop)
    monkeypatch.setattr(ledger.time, "time", lambda: batch.deadline - 500)
    with pytest.raises(DataError, match="DEADLINE"):
        execute(batch, pair, fake)
    assert not fake.requests
    with pytest.raises(DataError, match="INCOMPLETE_BATCH"):
        collect(batch, [pair[0]])


@pytest.fixture(scope="module")
def portable(tmp_path_factory, offline):
    """Compute once. Each adversarial example below starts from its own copy."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ledger, "REGISTRY", tmp_path_factory.mktemp("sealed") / "registry")
        pair = example()
        return execute(approve(pair), pair, Fake())


def test_disconnected_accounting(portable, monkeypatch):
    monkeypatch.setattr(httpx.MockTransport, "handle_async_request", pytest.fail)
    monkeypatch.setattr(sqlite3, "connect", pytest.fail)
    report = replay(portable, with_usage=True)
    original = report["historical_work"]
    assert original["mock_attempts"] == original["sent_requests"] == 7
    assert original["input_tokens"] == 3 * 450 + 2 * 4 + 8 * 5
    assert original["output_tokens"] == 3 * 135
    assert original["tokens"] == 1803 and original["nominal_units"] == 21735000
    assert not any(report["replay_work"].values())
    assert report == replay(portable, with_usage=True)


@pytest.mark.parametrize("case_id,reason", [
    ("zero", "INVALID_RECEIPT"), ("three", "CONTROL_DRIFT"),
    ("depth", "CONTROL_DRIFT"), ("stop", "CONTROL_DRIFT"),
    ("validity", "CONTROL_DRIFT"), ("completed", "TRACE_DRIFT"),
    ("attempt", "CALL_CONFLICT"), ("retry", "REPLAY_DRIFT"),
    ("cost", "CHARGE_DRIFT"), ("split", "CHARGE_DRIFT"), ("meter", "USAGE_DRIFT"),
    ("vector_usage", "CHARGE_DRIFT"), ("pair_usage", "CHARGE_DRIFT"),
    ("summary", "REPLAY_DRIFT"), ("dispatch", "INVALID_RUN_RECORD"),
    ("lanes", "INVALID_WORK"), ("missing", "RECEIPT_DRIFT"),
    ("absent", "CALL_MISMATCH"), ("duplicate", "CALL_CONFLICT"),
    ("wrong", "INVALID_RECEIPT"), ("parent", "CHECKPOINT_DRIFT"),
    ("checkpoint", "CHECKPOINT_DRIFT"), ("cache", "CACHE_DRIFT"),
])
def test_resealed_inconsistency(portable, case_id, reason, monkeypatch, tmp_path):
    from deeprag.evaluation import hotpot

    d = deepcopy(portable.data)
    rows, result, work = d["attempts"], d["result"], d["work"]
    row = next(r for r in rows if r["task"] == "plan")
    if case_id == "zero":
        for entry in rows:
            entry["cost"] = asdict(Cap(0, 0, 0, 0))
        for name in ("mock_attempts", "sent_requests", "tokens", "input_tokens",
                     "output_tokens", "nominal_units", "sent_pairs"):
            work[name] = 0
    elif case_id == "three":
        result.update(planned=3, entered=3)
    elif case_id == "depth":
        result["executed_depth"] = 1
    elif case_id == "stop":
        result["stop"] = "PLAN_FAILED"
    elif case_id == "validity":
        result["plan_valid"] = False
    elif case_id == "completed":
        result["completed"] = 1
    elif case_id == "attempt":
        row["attempt"] = 77
    elif case_id == "retry":
        work["retries"] += 1
    elif case_id == "summary":
        work["input_tokens"] -= 1
        work["output_tokens"] += 1
    elif case_id == "dispatch":
        row.pop("sent")
    elif case_id == "lanes":
        result["traces"][0]["work"]["native"] = 1
    elif case_id == "missing":
        row.pop("receipt")
    elif case_id == "absent":
        rows.remove(row)
    elif case_id == "duplicate":
        rows.append(deepcopy(row))
    elif case_id == "checkpoint":
        d["checkpoints"].pop("pack")
    elif case_id == "parent":
        d["checkpoints"]["answer"][0] = digest("other")
    elif case_id == "cache":
        row.update(state="cached", origin=dict(parent=row["parent"], attempt=1,
                   settled=row["settled"], reserved=row["reserved"]))
        row["from"] = row["op"]
    else:
        if case_id == "wrong":
            row["receipt"] = next(r for r in rows if r["task"] == "bridge")["receipt"]
        elif case_id == "cost":
            row["receipt"]["cost"]["nominal"] += 1
            row["cost"]["nominal"] += 1
        elif case_id == "split":
            used = row["receipt"]["output"]["usage"]
            used["prompt_tokens"] -= 1
            used["completion_tokens"] += 1
        elif case_id == "meter":
            row["receipt"]["measured"][0] -= 1
        elif case_id == "vector_usage":
            row = next(r for r in rows if r["task"] == "embed")
            row["receipt"]["output"]["usage"]["total_tokens"] += 1
        elif case_id == "pair_usage":
            row = next(r for r in rows if r["task"] == "rerank")
            row["receipt"]["output"]["meta"]["tokens"]["input_tokens"] += 1
        row["receipt_digest"] = digest(row["receipt"])
    bad = Bundle.seal(d)
    monkeypatch.setattr(hotpot, "execute", pytest.fail)
    with pytest.raises(DataError, match=reason):
        replay(bad)
    with pytest.raises(DataError, match=reason):
        score(bad, gold("bridge"), tmp_path)
    portable.verify()


@pytest.mark.parametrize("target", ["control", "parent", "missing"])
def test_resume_and_collect_recheck_sealed_journal(target):
    pair, fake = example(), Fake()
    batch = approve(pair)
    execute(batch, pair, fake)
    trial = pair[0]
    # Simulate a re-hashed journal and result, not a broken outer checksum.
    with batch.transaction(trial) as state:
        node = state["nodes"][trial.key + "/result"]
        if target == "control":
            node["output"]["result"]["entered"] = 3
            node["digest"] = state["seals"][trial.key] = digest(node["output"])
        elif target == "parent":
            state["nodes"][trial.key + "/pack"]["parent"] = digest("wrong")
        else:
            state["nodes"].pop(trial.key + "/retrieve_2_lanes")
    for read in (lambda: asyncio.run(resume(batch, *pair, fake.transport)),
                 lambda: collect(batch, [trial])):
        with pytest.raises(DataError, match="CONTROL_DRIFT|SEAL_CONFLICT"):
            read()
    assert len(fake.requests) == 7


def test_resealed_retry_chain():
    def fail(path, data, n):
        if n == 1:
            raise httpx.ConnectError("not sent")
    pair = example(arm="e4_natural")
    value = execute(approve(pair), pair, Fake(fail=fail))
    original = replay(value, with_usage=True)["historical_work"]
    assert original["mock_attempts"] == 4 and original["sent_requests"] == 3
    assert original["retries"] == 1
    for mode in ("removed", "extra", "orphan", "reason"):
        data = deepcopy(value.data)
        rows = data["attempts"]
        retry = next(r for r in rows if r["state"] == "retry")
        if mode == "removed":
            rows.remove(retry)
        elif mode == "extra":
            rows.append(deepcopy(retry))
        elif mode == "orphan":
            rows.remove(next(r for r in rows if r["attempt"] == 2))
        else:
            retry["receipt"]["reason"] = "UNKNOWN_USAGE"
            retry["receipt_digest"] = digest(retry["receipt"])
        with pytest.raises(DataError, match="CALL_CONFLICT|ORPHAN_RESERVATION|RETRY_DRIFT"):
            replay(Bundle.seal(data))


def test_cached_origin_and_no_double_charge():
    one, two = [example(arm="e4_equal", protocol="Pooled", name=n) for n in ("a", "b")]
    batch, fake = approve(one, two), Fake()
    execute(batch, one, fake)
    result = execute(batch, two, fake)
    report = replay(result, with_usage=True)
    assert report["historical_work"]["tokens"] == 585
    assert report["historical_work"]["cache_hits"] == 2
    assert report["historical_work"]["sent_pairs"] == 0
    assert report["historical_work"]["logical_pairs"] == 4
    for mode in ("self", "cost", "parent"):
        data = deepcopy(result.data)
        row = next(r for r in data["attempts"] if r["state"] == "cached")
        if mode == "self":
            row["from"] = row["op"]
        elif mode == "cost":
            row["cost"]["tokens"] = 1
        else:
            row["origin"]["parent"] = digest("wrong")
        with pytest.raises(DataError, match="CACHE_DRIFT"):
            replay(Bundle.seal(data))


def test_before_seal_invalid_result_cannot_be_published():
    pair, fake = example(), Fake()
    batch = approve(pair)

    def stop(point):
        if point == "before_seal":
            raise Crash

    with pytest.raises(Crash):
        execute(batch, pair, fake, interrupt=stop)
    trial = pair[0]
    with batch.transaction(trial) as state:
        node = state["nodes"][trial.key + "/result"]
        node["output"]["work"]["tokens"] = 0
        node["digest"] = digest(node["output"])
    with pytest.raises(DataError, match="REPLAY_DRIFT"):
        asyncio.run(resume(batch, *pair, fake.transport))
    with pytest.raises(DataError, match="INCOMPLETE_BATCH"):
        collect(batch, [trial])
    assert len(fake.requests) == 7


@pytest.mark.parametrize("stage", ["received", "settled"])
def test_unsealed_lost_attempt_is_not_redispatched(stage):
    pair, fake = example(), Fake()
    batch = approve(pair)

    def stop(point):
        if point == stage and len(fake.requests) == 2:
            raise Crash

    with pytest.raises(Crash):
        execute(batch, pair, fake, interrupt=stop)
    journal = Journal(batch, pair[0])
    with journal.tx() as state:
        del state["calls"][journal.operation("retrieve_1", "embed")]
    with pytest.raises(DataError, match="ATTEMPT_CHECKPOINT_DRIFT"):
        asyncio.run(resume(batch, *pair, fake.transport))
    assert len(fake.requests) == 2


def test_shared_bm25_concurrent_replies():
    from contextlib import closing

    _, res = example(protocol="Pooled", texts=[("A", "violet"), ("B", "amber")])

    async def search(worker):
        return await asyncio.gather(*(asyncio.to_thread(worker.call, dict(question=q, top_k=1))
                                      for q in ("violet", "amber", "violet")))

    with closing(ScopedBM25(res.index)) as worker:
        rows = asyncio.run(search(worker))
        ids = [row["ranking"][0][0] for row in rows]
        assert [res.index.catalog[k].document_title for k in ids] == ["A", "B", "A"]
    assert worker.channel.process.poll() is not None


def test_original_fallback_retains_shared_ranks_and_exclusive_positions():
    first, second = artificial(1, "ABCD"), artificial(2, "BAEF")
    second.decision["source"] = "original"
    traces = [first, second]
    old = merge(traces)
    new = merge(traces, original_fallback=True)

    def titles(ranking):
        return "".join(ranking.catalog[k].document_title for k in ranking.order)

    assert titles(old) == "ABCEDF"
    # C and D remain at positions 3 and 4 of the first list, after E and F on ties.
    assert titles(new) == "BAECFD"
    assert replace(new, order=old.order) == old
    with pytest.raises(DataError, match="MERGE_ORDER"):
        validate_merge(traces, old, original_fallback=True)
    with pytest.raises(DataError, match="MERGE_ORDER"):
        validate_merge(traces, new)
    second.decision["source"] = "rewrite"
    with pytest.raises(DataError, match="INVALID_FALLBACK"):
        merge(traces, original_fallback=True)


def test_original_priority_is_specific_to_e5_v2_and_exact_fallback():
    from deeprag.multihop.runner import delivery

    trial, _ = example(arm="e5_v2_equal")
    a, b = artificial(1, "AB"), artificial(2, "BA")
    b.decision["source"] = "original"
    traces = [a, b]
    legacy = merge(traces).order
    assert delivery(trial, traces)[0]["order"] == legacy  # not the actual question
    trial = replace(trial, item=replace(trial.item, question=b.query))
    assert delivery(trial, traces)[0]["order"] == legacy[::-1]
    for arm in ("e5_equal", "e6_equal"):
        assert delivery(replace(trial, arm=arm), traces)[0]["order"] == legacy
    b.decision["source"] = "rewrite"
    assert delivery(trial, traces)[0]["order"] == legacy
    assert delivery(trial, [a])[0]["order"] == legacy
